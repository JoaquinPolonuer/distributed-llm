"""The real engine: the elastic MLX pipeline, started from a placement plan.

Stage 0 runs in this process on the coordinator Mac (it embeds, picks
tokens and holds the LM head). Every other stage is an `elastic.worker`
process, over SSH or local, in `blocks` mode: each request carries the KV
position to keep, so a stage that survives a failover is reused as is and
simply rewinds when the answer is replayed from the committed tokens.

Shards are cut per partition (`elastic.checkpoint.prepare` keys them by the
list of stage sizes), not per Mac. A repair where the drafter takes a lost
range unchanged keeps the sizes, so it reuses the shard folder and
`cluster.worker` only copies it to the new Mac. A repair where a neighbour
absorbs a few layers, or a fresh re-plan, changes the sizes: that writes
new shards and uploads them to every moved Mac, which takes minutes for a
72B. For a demo, run the failover once beforehand so the repair partition
is already cut and copied.

Imports MLX lazily so the rest of the gateway stays importable anywhere.
"""
from __future__ import annotations

import json
import logging
import subprocess
import threading
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from .engine import StageLost
from .membership import Node
from .placement import ModelSpec, Plan

log = logging.getLogger(__name__)


class LocalShards:
    """Partitions of a full MLX checkpoint on this Mac (`elastic.checkpoint`)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.config = json.loads((self.folder / "config.json").read_text())

    def paths(self, sizes: list[int]) -> list[Path]:
        from elastic.checkpoint import prepare
        _, _, paths = prepare(self.folder, len(sizes), sizes)
        return paths

    def ensure_local(self, path: Path) -> None:
        """prepare() already wrote the shard."""

    def total_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.folder.glob("model*.safetensors"))


class HubShards:
    """Byte-range partitions of a pinned Hub model (`elastic.hub`, e.g. qwen72)."""

    def __init__(self, alias: str):
        from elastic.hub import layout
        self.alias = alias
        self.folder, self.config, _, _ = layout(alias, [None] * 3)

    def paths(self, sizes: list[int]) -> list[Path]:
        """Shard manifests only. Remote stages download their bytes on deploy."""
        from elastic.hub import layout
        _, _, _, paths = layout(self.alias, [None] * (len(sizes) - 1), sizes)
        return paths

    def ensure_local(self, path: Path) -> None:
        from elastic.hub import download
        download(path)

    def total_bytes(self) -> int:
        index = json.loads((self.folder / "model.safetensors.index.json").read_text())
        return int(index["metadata"]["total_size"])


def spec_for(name: str, shards, *, drafter_bytes: int = 0, headroom: float = 0.15) -> ModelSpec:
    """Estimate per-layer bytes from the checkpoint size.

    The embedding and LM head are counted as two extra layers' worth on stage 0,
    which is close for Qwen2.5 (vocab 152k) and errs on the safe side.
    """
    layers = shards.config["num_hidden_layers"]
    per_layer = shards.total_bytes() // (layers + 2)
    return ModelSpec(name=name, layers=layers, layer_bytes=per_layer,
                     head_bytes=2 * per_layer, drafter_bytes=drafter_bytes, headroom=headroom)


@dataclass
class _Remote:
    """One running worker process and the stack that will stop it."""
    key: tuple
    node: str
    stack: ExitStack
    handle: object  # elastic.cluster.Worker, or elastic.speculative.Dedicated

    @property
    def process(self) -> subprocess.Popen:
        return self.handle.process

    @property
    def alive(self) -> bool:
        return self.process.poll() is None


@dataclass
class _Local:
    key: tuple
    stack: ExitStack
    stage: object  # elastic.model.Stage


@dataclass
class MlxEngine:
    plan: Plan
    local: _Local
    remotes: list[_Remote]
    drafter: _Remote | None
    k: int
    mode: str
    public_prefix: tuple[int, ...] = ()
    _target: object | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _closed: bool = False

    def _pipeline(self):
        from elastic.speculative import Pipeline

        # The scheduler serializes requests. A new plan always gets a fresh
        # Pipeline, even if all of its workers were handed over by a previous one.
        if self._target is None:
            self._target = Pipeline([self.local.stage, *[r.handle for r in self.remotes]])
            self._target.set_public_prefix(self.public_prefix)
        return self._target

    def prime_public_prefix(self):
        if self.public_prefix:
            self._pipeline().prime_public_prefix()

    def generate(self, prefix, limit, eos, on_step):
        from elastic.speculative import decode

        target = self._pipeline()
        draft = self.drafter.handle if self.drafter else None
        k = self.k if draft is not None else 0
        mode = self.mode if draft is not None else "serial"
        try:
            decode(target, draft, list(prefix), set(eos), limit, k, mode=mode, trace=True,
                   on_step=on_step)
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError, ValueError) as exc:
            lost = self._exited()
            if lost or isinstance(exc, (EOFError, BrokenPipeError, ConnectionResetError)):
                raise StageLost(f"{type(exc).__name__}: {exc}", lost) from exc
            raise

    def _exited(self) -> tuple[str, ...]:
        """Nodes whose worker process ended (SSH session closed or process killed)."""
        everyone = [*self.remotes, *([self.drafter] if self.drafter else [])]
        lost = []
        for remote in everyone:
            try:
                remote.process.wait(timeout=0.5)
                lost.append(remote.node)
            except subprocess.TimeoutExpired:
                pass
        return tuple(lost)

    def abort(self):
        """Kill every worker: blocked reads on their pipes then end with EOF."""
        for remote in [*self.remotes, *([self.drafter] if self.drafter else [])]:
            try:
                remote.process.kill()
            except OSError:
                pass

    def take(self, key: tuple):
        """Hand over a live worker with this key to a new engine, or None."""
        with self._lock:
            for i, remote in enumerate(self.remotes):
                if remote.key == key and remote.alive:
                    return self.remotes.pop(i)
            if self.drafter and self.drafter.key == key and self.drafter.alive:
                remote, self.drafter = self.drafter, None
                return remote
            return None

    def take_local(self, key: tuple):
        with self._lock:
            if self.local is not None and self.local.key == key:
                local, self.local = self.local, None
                return local
            return None

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._target = None
            owned = [*self.remotes, *([self.drafter] if self.drafter else [])]
            self.remotes, self.drafter = [], None
            local, self.local = self.local, None
        for remote in owned:
            remote.stack.close()
        if local is not None:
            local.stack.close()


class MlxFactory:
    def __init__(self, spec: ModelSpec, shards, *, coordinator: str, draft_folder: Path | None = None,
                 k: int = 4, mode: str = "branches", probe_timeout_s: int = 3,
                 public_prefix: tuple[int, ...] = ()):
        self.spec = spec
        self.shards = shards
        self.coordinator = coordinator
        self.draft_folder = Path(draft_folder) if draft_folder else None
        self.k = k
        self.mode = mode
        self.probe_timeout_s = probe_timeout_s
        self.public_prefix = tuple(public_prefix)

    def reachable(self, node: Node) -> bool:
        if node.host == "local":
            return True
        from elastic.cluster import ssh_options, validate
        try:
            validate(node.host)  # never let a reported host become an ssh option
        except ValueError:
            return False
        try:
            # ssh_options() already sets ConnectTimeout; the subprocess timeout bounds the probe.
            result = subprocess.run([*ssh_options(), "--", node.host, "true"],
                                    capture_output=True, timeout=self.probe_timeout_s + 2)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False

    def build(self, plan: Plan, previous: MlxEngine | None = None) -> MlxEngine:
        from elastic.cluster import worker
        from elastic.model import loaded_stage

        if plan.stages[0].node != self.coordinator:
            raise ValueError("La etapa 0 tiene que estar en la coordinadora")
        paths = self.shards.paths(plan.sizes)
        width = self.shards.config["hidden_size"]
        count = len(plan.stages)
        # 1. Take over whatever the previous engine can hand over unchanged.
        # A running stage is reusable when its range, rank and last-ness are
        # unchanged, even if the partition around it changed.
        key0 = ("stage", plan.stages[0].start, plan.stages[0].stop)
        keys = [("stage", s.node, s.host, s.start, s.stop, r, r == count - 1)
                for r, s in enumerate(plan.stages) if r]
        local = previous.take_local(key0) if previous else None
        kept = {key: previous.take(key) for key in keys} if previous else {}
        draft_paths = None
        if plan.drafter and self.draft_folder is not None:
            from elastic.checkpoint import prepare
            _, _, draft_paths = prepare(self.draft_folder, 1)
            draft_key = ("draft", plan.drafter, plan.drafter_host, str(draft_paths[0]))
            kept[draft_key] = previous.take(draft_key) if previous else None
        # 2. Free the rest before loading anything new: memory is the scarce resource.
        if previous is not None:
            previous.close()
        # 3. Start what is missing.
        remotes, drafter = [], None
        pending = None  # the node being started, blamed if starting fails
        try:
            if local is None:
                self.shards.ensure_local(paths[0])
                stack = ExitStack()
                try:
                    stage = stack.enter_context(loaded_stage(paths[0]))
                except BaseException:
                    stack.close()
                    raise
                local = _Local(key0, stack, stage)
            for rank, (stage, key) in enumerate(zip(plan.stages[1:], keys), 1):
                remote = kept.pop(key, None)
                if remote is None:
                    pending = stage.node
                    remote = self._start(key, stage.node, lambda s=stage, r=rank: worker(
                        s.host, paths[r], r, width, r == count - 1, mode="blocks"))
                remotes.append(remote)
            if draft_paths is not None:
                drafter = kept.pop(draft_key, None)
                if drafter is None:
                    pending = plan.drafter
                    drafter = self._drafter(plan, draft_paths, draft_key)
        except BaseException as exc:
            # Whatever went wrong, nothing started here may outlive this call.
            for remote in [*remotes, *(r for r in kept.values() if r is not None)]:
                remote.stack.close()
            if local is not None:
                local.stack.close()
            lost_mac = isinstance(exc, (EOFError, OSError, RuntimeError,
                                        subprocess.CalledProcessError))
            if pending is None or not lost_mac:
                raise  # the coordinator itself failed, or a bug: not a lost Mac
            raise StageLost(f"No se pudo cargar {pending}: {exc}", (pending,)) from exc
        return MlxEngine(plan, local, remotes, drafter, self.k, self.mode, self.public_prefix)

    def _start(self, key, node, open_worker) -> _Remote:
        stack = ExitStack()
        try:
            handle = stack.enter_context(open_worker())
        except BaseException:
            stack.close()
            raise
        return _Remote(key, node, stack, handle)

    def _drafter(self, plan: Plan, paths, key) -> _Remote:
        from elastic.cluster import worker
        from elastic.speculative import Dedicated

        width = json.loads((paths[0] / "stage.json").read_text())["config"]["hidden_size"]
        stack = ExitStack()
        try:
            w = stack.enter_context(worker(plan.drafter_host, paths[0], 0, width, True,
                                           mode="draft"))
        except BaseException:
            stack.close()
            raise
        return _Remote(key, plan.drafter, stack, Dedicated(w))


class MlxTokenizer:
    """The model's chat template and detokenizer, as the gateway needs them."""

    def __init__(self, folder: Path, eos_token_id):
        from mlx_lm.utils import load_tokenizer
        self._tok = load_tokenizer(Path(folder), eos_token_ids=eos_token_id)
        self.eos_ids = frozenset(self._tok.eos_token_ids)

    def encode_chat(self, messages):
        return self._tok.apply_chat_template(messages, tokenize=True, return_dict=False,
                                             add_generation_prompt=True, enable_thinking=False)

    def decode(self, ids):
        return self._tok.decode(ids, skip_special_tokens=True)
