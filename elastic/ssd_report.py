"""Aggregate a complete run of elastic.ssd without importing MLX."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(rows):
    groups = defaultdict(list)
    refs = {}
    schedules = set()
    for row in rows:
        schedules.add((tuple(row.get("modes", ("serial", "one", "branches"))),
                       row.get("repeats")))
        if row["mode"] == "greedy":
            if row["prompt_hash"] in refs:
                raise ValueError("Referencia greedy repetida")
            refs[row["prompt_hash"]] = row["ids"]
        else:
            groups[row["mode"]].append(row)
    if len(schedules) != 1:
        raise ValueError("Faltan datos o se mezclaron corridas")
    modes, repeats = schedules.pop()
    if not modes or set(groups) != set(modes) or not refs:
        raise ValueError("Faltan modos o referencias greedy")
    pairs = Counter((r["prompt_hash"], r["trial"]) for r in groups[modes[0]])
    if repeats is not None and set(pairs) != {(p, t) for p in refs for t in range(repeats)}:
        raise ValueError("Faltan repeticiones")
    if set(p for p, _ in pairs) != set(refs) or max(pairs.values()) > 1:
        raise ValueError("Corrida incompleta o repetida")
    if len({r["k"] for group in groups.values() for r in group}) != 1:
        raise ValueError("Las configuraciones deben usar el mismo K")
    results = {}
    for mode, samples in groups.items():
        if Counter((r["prompt_hash"], r["trial"]) for r in samples) != pairs:
            raise ValueError("Faltan consultas comparables")
        if any(r["ids"] != refs[r["prompt_hash"]] for r in samples):
            raise ValueError("Hay diferencias con greedy")
        duration = sum(r["decode_s"] for r in samples)
        tokens = sum(len(r["ids"]) - 1 for r in samples)
        compute = [0.0] * 4
        io = [0.0] * 4
        for row in samples:
            previous = [0.0] * 4
            for lane, kind, start, end in row["events"]:
                if not previous[lane] <= start <= end <= row["decode_s"]:
                    raise ValueError("Intervalos inválidos o superpuestos en la misma Mac")
                previous[lane] = end
                (io if kind == "io" else compute)[lane] += end - start
        results[mode] = dict(
            tps=tokens/duration, mean_s=sum(r["total_s"] for r in samples)/len(samples),
            ready=sum(r["ready_hits"] for r in samples),
            used=sum(r["hits"] for r in samples),
            opportunities=sum(r["opportunities"] for r in samples),
            blocked_s=sum(s["wait_s"] for r in samples for s in r["steps"]),
            compute=[t/duration for t in compute], io=[t/duration for t in io],
            idle=[1-(a+b)/duration for a, b in zip(compute, io)],
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=Path(".cluster/ssd.jsonl"))
    rows = [json.loads(line) for line in parser.parse_args().file.read_text().splitlines()]
    for mode, s in summarize(rows).items():
        idle = " / ".join(f"{x:.1%}" for x in s["idle"])
        print(f"{mode:9} {s['tps']:.2f} tok/s   {s['mean_s']:.2f} s/consulta   "
              f"listas {s['ready']}/{s['opportunities']}   usadas {s['used']}   "
              f"inactividad por Mac {idle}")
