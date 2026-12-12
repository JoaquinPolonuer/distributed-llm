import sys
from pathlib import Path
from time import perf_counter_ns

from .model import loaded_stage
from .wire import receive, send


def run(stage):
    meta = stage.meta
    rank = meta["rank"]
    position = 0
    print(f"READY {meta['key']} {rank}", flush=True)
    while True:
        x = receive(sys.stdin.buffer, rank, position, stage.args.hidden_size)
        if x is None:
            break
        start = perf_counter_ns()
        h = stage.forward(x, position)
        compute_ns = perf_counter_ns() - start
        if rank == meta["count"] - 1:
            h = h[:, -1:, :]
        send(sys.stdout.buffer, h, rank, position, compute_ns)
        position += x.shape[1]


if __name__ == "__main__":
    with loaded_stage(Path(sys.argv[1])) as stage:
        run(stage)
