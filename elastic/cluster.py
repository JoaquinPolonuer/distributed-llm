"""Stage deployment and lifetime. The only network service needed is sshd."""

import hashlib
import re
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "distributed-llm"
IDENTITY = Path.home() / ".ssh/id_ed25519_distributed_llm"


def ssh_options():
    args = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=8",
            "-oServerAliveInterval=15", "-oServerAliveCountMax=3",
            "-oStrictHostKeyChecking=yes"]
    if IDENTITY.is_file():
        args.extend(["-oIdentitiesOnly=yes", "-i", str(IDENTITY)])
    return args


def validate(host):
    if not re.fullmatch(r"(?:[\w.][\w.-]*@)?[\w][\w.-]*", host, re.ASCII):
        raise ValueError(f"Se esperaba usuario@host o un alias SSH: {host!r}")


def upload_weights(host, folder, data):
    """Resume immutable, partition-specific weight files after a broken SSH session."""
    path = folder / "weights.safetensors"
    size = path.stat().st_size
    remote = f"{REMOTE}/{data}/weights.safetensors"
    part = remote + ".part"
    ssh = ssh_options() + [host]
    query = (f"if test -f {remote}; then echo ready $(stat -f%z {remote}); "
             f"elif test -f {part}; then stat -f%z {part}; else echo 0; fi")
    digest = None
    restart = False
    for attempt in range(5):
        offset = 0
        try:
            status = subprocess.check_output([*ssh, query], text=True).strip()
            if status == f"ready {size}":
                return
            offset = 0 if status.startswith("ready ") else int(status)
            if restart or offset > size:
                offset = 0
            if digest is None:
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
            print(f"{host}  {offset / 2**20:.0f} / {size / 2**20:.0f} MiB", file=sys.stderr)
            with path.open("rb") as f:
                f.seek(offset)
                redirect = ">>" if offset else ">"
                # EOF can mean a disconnected client. Publish only after SHA-256 matches.
                cmd = (f"umask 077 && cat {redirect} {part} && "
                       f'test "$(stat -f%z {part})" = {size} && '
                       f'echo "{digest}  {part}" | LC_ALL=C shasum -a 256 -c - && '
                       f"mv -f {part} {remote}")
                subprocess.run([*ssh, cmd], stdin=f, check=True, stdout=sys.stderr)
            return
        except subprocess.CalledProcessError as exc:
            if exc.returncode == 1 and offset and not restart:
                restart = True
            elif exc.returncode != 255:
                raise
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def deploy(host, folder, *, metadata_only=False):
    validate(host)
    ssh = ssh_options() + [host]
    data = f"stages/{folder.parent.name}/{folder.name}"
    setup = (
        'test "$(uname -sm)" = "Darwin arm64" || exit 1; '
        f"umask 077 && mkdir -p {REMOTE}/elastic {REMOTE}/bin {REMOTE}/{data}"
    )
    subprocess.run([*ssh, setup], check=True)

    def sync(files, dest):
        subprocess.run(["rsync", "-rt", "-e", shlex.join(ssh_options()),
                        *files, f"{host}:{REMOTE}/{dest}"], check=True)

    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Falta uv en la Mac coordinadora")
    sync([Path(uv).resolve()], "bin/uv")
    sync([ROOT / "pyproject.toml", ROOT / "uv.lock"], "")
    sync(sorted((ROOT / "elastic").glob("*.py")), "elastic/")
    subprocess.run([*ssh, f"cd {REMOTE} && ./bin/uv sync --frozen --python 3.12"], check=True)
    if (folder / "header.bin").is_file():
        sync([folder / "stage.json", folder / "header.bin"], f"{data}/")
        if not metadata_only:
            subprocess.run([*ssh, f"cd {REMOTE} && .venv/bin/python -m elastic.hub {data}"],
                           check=True)
    else:
        sync([folder / "stage.json"], f"{data}/")
        upload_weights(host, folder, data)
    # Some M5 systems cannot compile the NAX kernels in this MLX build.
    # Opt in per worker, leaving the host and other processes unchanged.
    compat = ROOT / ".cluster/metal-compat"
    env = ""
    if compat.is_file() and host in compat.read_text().splitlines():
        env = "env MLX_METAL_GPU_ARCH=applegpu_g16g "
        print(f"{host}  Metal compatible sin NAX", file=sys.stderr)
    return [*ssh, f"cd {REMOTE} && exec {env}.venv/bin/python -m elastic.worker {data}"]


class Worker:
    def __init__(self, process, rank, width, last):
        self.process = process
        self.rank = rank
        self.width = width
        self.last = last

    def forward(self, x, position, *, block=None):
        from .wire import BLOCK, receive, send
        if block is not None:
            self.process.stdin.write(BLOCK.pack(position, block))
        send(self.process.stdin, x, self.rank, position)
        rows = 1 if self.last and not block else x.shape[1]
        result = receive(self.process.stdout, self.rank, position, self.width, rows, with_time=True)
        if result is None:
            raise EOFError(f"Se desconectó la etapa {self.rank}")
        hidden, self.compute_ns = result
        return hidden


@contextmanager
def worker(host, path, rank, width, last, mode="single", extra=None, stop=None, ram_extra=False):
    if mode not in ("single", "blocks", "draft"):
        raise ValueError(mode)
    if host == "local":
        command = [sys.executable, "-m", "elastic.worker", str(path.resolve()), mode]
        if extra:
            command.append(str(extra.resolve()))
    else:
        command = deploy(host, path)
        command[-1] += " " + mode
        if extra:
            deploy(host, extra, metadata_only=ram_extra)
            command[-1] += f" stages/{extra.parent.name}/{extra.name}"
    if stop is not None:
        if not extra or not isinstance(stop, int):
            raise ValueError("Para recortar la etapa se requiere una parte adicional y un límite")
        if host == "local":
            command.append(str(stop))
        else:
            command[-1] += f" {stop}"
    with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            ready = p.stdout.readline(256)
            if ready != f"READY {path.parent.name} {rank}\n".encode():
                raise RuntimeError(f"No arrancó la etapa {rank} en {host}: {ready!r}")
            yield Worker(p, rank, width, last)
        finally:
            # A stage that already disconnected makes the buffered close fail.
            for pipe in (p.stdin, p.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
