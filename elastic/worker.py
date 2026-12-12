import sys
from pathlib import Path

from .model import Stage
from .wire import receive, send


def run(path):
    stage = Stage(path)
    meta = stage.meta
    rank = meta["rank"]
    position = 0
    print(f"READY {meta['key']} {rank}", flush=True)
    while True:
        x = receive(sys.stdin.buffer, rank, position, stage.args.hidden_size)
        if x is None:
            break
        h = stage.forward(x, position)
        if rank == meta["count"] - 1:
            h = h[:, -1:, :]
        send(sys.stdout.buffer, h, rank, position)
        position += x.shape[1]


if __name__ == "__main__":
    run(Path(sys.argv[1]))
