import sys
from pathlib import Path
from time import perf_counter_ns

from .model import loaded_stage
from .wire import BLOCK, receive, send


def run(stage, mode="single"):
    meta = stage.meta
    rank = meta["rank"]
    position = 0
    print(f"READY {meta['key']} {rank}", flush=True)
    if mode == "draft":
        from .speculative import serve_draft
        return serve_draft(stage, sys.stdin.buffer, sys.stdout.buffer)
    while True:
        block = False
        if mode == "blocks":
            control = sys.stdin.buffer.read(BLOCK.size)
            if not control:
                break
            position, block = BLOCK.unpack(control)
            stage.rewind(position)
        x = receive(sys.stdin.buffer, rank, position, stage.args.hidden_size)
        if x is None:
            break
        start = perf_counter_ns()
        h = stage.forward(x, position)
        compute_ns = perf_counter_ns() - start
        if rank == meta["count"] - 1 and not block:
            h = h[:, -1:, :]
        send(sys.stdout.buffer, h, rank, position, compute_ns)
        position += x.shape[1]


if __name__ == "__main__":
    extra = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    stop = int(sys.argv[4]) if len(sys.argv) > 4 else None
    with loaded_stage(Path(sys.argv[1]), extra, stop) as stage:
        run(stage, sys.argv[2] if len(sys.argv) > 2 else "single")
