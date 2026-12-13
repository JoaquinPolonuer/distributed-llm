"""Office meter: power and network egress of every Mac, for the answer receipts.

Runs next to `elastic.live` as its own process and appends `power` and
`egress` events to the same JSONL file, so inference never waits for it and
the dashboard still imports nothing from here. Stdlib only.

    uv run --frozen python -m elastic.meter --telemetry .cluster/live.jsonl

Power, per Mac, from the first probe that works:
1. `macmon pipe` (github.com/vladkens/macmon, no sudo): `chip_power` in W.
2. `sudo -n powermetrics`: "Combined Power (CPU + GPU + ANE)" in mW. Needs a
   sudoers rule for powermetrics, because -n never asks for a password.
If neither works the Mac sends nothing and its receipt line says "estimada".

Egress, per Mac, every few seconds: `lsof` lists the internet sockets of the
`python -m elastic.*`, `ssh` and `sshd` processes. Any peer outside private,
loopback or link-local ranges is reported. lsof sees open sockets, not
bytes, and a connection shorter than the interval can slip between checks;
the README says so.
"""
import argparse
import ipaddress
import json
import re
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .cluster import ssh_options, validate
from .live import node_hosts
from .telemetry import EventLog

# Homebrew is not on PATH for non-interactive SSH sessions.
PATH = "PATH=/opt/homebrew/bin:/usr/local/bin:/usr/sbin:/usr/bin:/bin:$PATH"


# -- power probes (strategy) ---------------------------------------------------

@dataclass(frozen=True)
class Probe:
    """A command that streams power samples, and how to read one line of it."""
    name: str
    command: tuple
    parse: object  # line -> watts or None


def parse_macmon(line):
    try:
        sample = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(sample, dict):
        return None
    watts = sample.get("chip_power", sample.get("all_power"))
    # macmon reports 0 where counters are unavailable, such as in a VM.
    return float(watts) if isinstance(watts, (int, float)) and watts > 0 else None


COMBINED = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW")


def parse_powermetrics(line):
    match = COMBINED.search(line)
    return float(match[1]) / 1000 if match else None


def probes(interval_ms=1000):
    return (
        Probe("macmon", ("macmon", "pipe", "-i", str(interval_ms)), parse_macmon),
        Probe("powermetrics", ("sudo", "-n", "powermetrics", "-i", str(interval_ms),
                               "--samplers", "cpu_power,gpu_power,ane_power"),
              parse_powermetrics),
    )


# -- egress --------------------------------------------------------------------

# Processes that carry the cluster's traffic: elastic.live, workers, hub, meter,
# the ssh clients on the coordinator and the sshd sessions on the other Macs.
EGRESS_SCRIPT = ("pids=$(pgrep -d, -f '(python.* -m elastic\\.|^ssh |^sshd: )'); "
                 "if [ -n \"$pids\" ]; then lsof -nP -a -i -p \"$pids\"; fi; true")


def is_lan(host):
    """Private, loopback or link-local address. Names count as outside (lsof -n gives IPs)."""
    host = host.strip("[]").split("%", 1)[0]
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_private or address.is_loopback or address.is_link_local


def parse_lsof(text):
    """(connections with a remote peer, sorted peers outside the LAN) from `lsof -nP -i`."""
    connections, external = 0, set()
    for line in text.splitlines()[1:]:
        arrow = next((field for field in line.split() if "->" in field), None)
        if arrow is None:
            continue  # listening socket or unconnected UDP
        connections += 1
        peer = arrow.split("->", 1)[1]
        host = peer.rsplit(":", 1)[0] if peer.count(":") == 1 or peer.startswith("[") else peer
        if not is_lan(host):
            external.add(peer)
    return connections, sorted(external)


# -- running commands here or on another Mac ------------------------------------

@dataclass(frozen=True)
class Target:
    """One Mac. `host` None means this Mac."""
    node: str
    host: str | None = None

    def argv(self, command):
        """argv for a shell command string, run with Homebrew on PATH."""
        script = f"{PATH}; {command}"
        if self.host is None:
            return ["/bin/sh", "-c", script]
        return [*ssh_options(), self.host, script]


class Meter:
    def __init__(self, log, targets, *, probes=probes(), egress_s=5.0, first_sample_s=8.0,
                 retry_s=5.0, popen=subprocess.Popen, run=subprocess.run, err=sys.stderr):
        self.log = log
        self.targets = targets
        self.probes = probes
        self.egress_s = egress_s
        self.first_sample_s = first_sample_s
        self.retry_s = retry_s
        self.popen = popen
        self.run = run
        self.err = err
        self.stop = threading.Event()

    def watch_power(self, target):
        """Stream power samples from the first probe that produces one.

        A stream that ends after producing samples (the Mac left, SSH dropped)
        is retried. If no probe works at all, the Mac is left to estimates.
        """
        while not self.stop.is_set():
            if not any(self._stream(target, probe) for probe in self.probes):
                print(f"{target.node}: sin medición de energía, el recibo la estima",
                      file=self.err)
                return
            self.stop.wait(self.retry_s)

    def _stream(self, target, probe):
        """True once this probe produced a sample, even if it later stops."""
        # exec: killing the shell must kill the probe and close its output.
        command = "exec " + shlex.join(probe.command) + " 2>/dev/null"
        process = self.popen(target.argv(command), stdout=subprocess.PIPE,
                             stdin=subprocess.DEVNULL, text=True, bufsize=1)
        produced = False
        # A probe that never prints a sample (missing, no sudo, VM) is killed.
        timer = threading.Timer(self.first_sample_s,
                                lambda: produced or process.kill())
        timer.start()
        try:
            for line in process.stdout:
                if self.stop.is_set():
                    break
                watts = probe.parse(line)
                if watts is None:
                    continue
                produced = True
                self.log.emit("power", node=target.node, watts=round(watts, 3),
                              source=probe.name)
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
            process.stdout.close()
            process.wait()
        return produced

    def check_egress(self, target):
        try:
            done = self.run(target.argv(EGRESS_SCRIPT), capture_output=True, text=True,
                            timeout=max(self.egress_s, 5))
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"{target.node}: no se pudo revisar la red ({exc})", file=self.err)
            return
        if done.returncode != 0:
            return  # ssh failed: no check, so the receipt doesn't claim one
        connections, external = parse_lsof(done.stdout)
        self.log.emit("egress", node=target.node, connections=connections,
                      external=external, source="lsof")

    def watch_egress(self):
        while not self.stop.is_set():
            for target in self.targets:
                self.check_egress(target)
            self.stop.wait(self.egress_s)

    def start(self):
        threads = [threading.Thread(target=self.watch_power, args=(t,), daemon=True,
                                    name=f"power-{t.node}") for t in self.targets]
        threads.append(threading.Thread(target=self.watch_egress, daemon=True, name="egress"))
        for thread in threads:
            thread.start()
        return threads


def targets(hosts):
    return [Target("coordinator"), *(Target(n, h) for n, h in node_hosts(hosts).items())]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--telemetry", type=Path, default=Path(".cluster/live.jsonl"))
    p.add_argument("--interval-ms", type=int, default=1000, help="Muestras de energía")
    p.add_argument("--egress-s", type=float, default=5.0, help="Cada cuánto revisar la red")
    args = p.parse_args()
    hosts = [h.strip() for h in Path(".cluster/hosts").read_text().splitlines()
             if h.strip() and not h.strip().startswith("#")]
    for host in hosts:
        validate(host)
    with EventLog(args.telemetry) as log:
        meter = Meter(log, targets(hosts), probes=probes(args.interval_ms),
                      egress_s=args.egress_s)
        meter.start()
        print(f"Midiendo {len(meter.targets)} Macs en {args.telemetry}. Ctrl-C para salir.",
              file=sys.stderr)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
        finally:
            meter.stop.set()


if __name__ == "__main__":
    main()
