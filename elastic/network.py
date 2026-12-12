"""Measure persistent SSH round trips and bulk goodput to the configured Macs."""
import json
import math
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

from .cluster import REMOTE, ssh_options, validate

# Use a single session without SSH compression, like the inference pipe.
# The remote Python process only reads and echoes fixed amounts of test data.
SIZES = (1, 10752, 16384)
TRIALS = 40
BULK = 16 * 2**20
SERVER = f"""
import sys
rx, tx = sys.stdin.buffer, sys.stdout.buffer
for n in {SIZES}:
    for i in range({TRIALS + 3}):
        data = rx.read(n)
        if len(data) != n:
            raise EOFError
        tx.write(data)
        tx.flush()
data = rx.read({BULK})
if len(data) != {BULK}:
    raise EOFError
tx.write(b"!")
tx.flush()
if rx.read(1) == b"!":
    tx.write(data)
    tx.flush()
"""


def probe(host):
    validate(host)
    command = [*ssh_options(), "-oCompression=no", host,
               f"cd {REMOTE} && exec .venv/bin/python -c '{SERVER}'"]
    result = {}
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        for size in SIZES:
            payload = bytes(size)
            samples = []
            for _ in range(TRIALS + 3):
                start = perf_counter()
                p.stdin.write(payload)
                p.stdin.flush()
                reply = p.stdout.read(size)
                samples.append(1000 * (perf_counter() - start))
                if reply != payload:
                    raise IOError("Respuesta incompleta")
            samples = sorted(samples[3:])
            result[size] = dict(median_ms=statistics.median(samples),
                                p95_ms=samples[math.ceil(.95 * len(samples))-1])
        payload = bytes(BULK)
        start = perf_counter()
        p.stdin.write(payload)
        p.stdin.flush()
        if p.stdout.read(1) != b"!":
            raise IOError("Subida incompleta")
        result["up_mbps"] = BULK * 8e-6 / (perf_counter() - start)
        start = perf_counter()
        p.stdin.write(b"!")
        p.stdin.flush()
        data = p.stdout.read(BULK)
        result["down_mbps"] = BULK * 8e-6 / (perf_counter() - start)
        if data != payload:
            raise IOError("Descarga incompleta")
    if p.returncode:
        raise RuntimeError(f"SSH terminó con {p.returncode}")
    return result


if __name__ == "__main__":
    hosts = Path(".cluster/hosts").read_text().splitlines()
    for i, host in enumerate((h for h in hosts if h and not h.startswith("#")), 1):
        print(json.dumps(dict(rank=i, trials=TRIALS, ssh=probe(host))), flush=True)
