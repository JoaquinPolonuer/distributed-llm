"""Combine matched elastic.ab runs, including runs made in separate sessions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def aggregate(rows):
    groups = defaultdict(list)
    references = {}
    for row in rows:
        if row["target"] != "qwen72" or not row["match"] or not row["same_across_modes"]:
            raise ValueError("Hay otro target o diferencias de tokens en la medición")
        prompt = row["prompt_hash"]
        if row["ids"] != references.setdefault(prompt, row["ids"]):
            raise ValueError(f"Distinta salida para el mismo prompt: {row['prompt']}")
        groups[row["mode"], row["draft"] or "", row["k"]].append(row)

    if not groups:
        raise ValueError("No hay resultados")
    results = {}
    for key, samples in sorted(groups.items()):
        counts = Counter(r["prompt_hash"] for r in samples)
        if counts.keys() != references.keys() or len(set(counts.values())) != 1:
            raise ValueError(f"Faltan consultas o hay distintas repeticiones en {key}")
        if (key[0], "", 0) not in groups:
            raise ValueError(f"Falta el control de {key[0]}")

        def total(field):
            return sum(r[field] for r in samples)

        tokens = sum(len(r["ids"])-1 for r in samples)
        if not tokens:
            raise ValueError("Se necesitan tokens posteriores al primero")
        tps = tokens / total("decode_s")
        proposed = total("proposed")
        results[key] = dict(
            queries=len(samples), tps=tps,
            speedup=tps / results[key[0], "", 0]["tps"] if key[1] else 1,
            seconds=total("total_s") / len(samples),
            acceptance=total("accepted") / proposed if proposed else None,
            draft_ms=1000 * total("draft_s") / tokens,
            verify_ms=1000 * total("verify_s") / tokens,
            transport_ms=1000 * (total("draft_transport_s")+total("target_transport_s")) / tokens,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    results = aggregate(json.loads(line) for file in args.files
                        for line in file.read_text().splitlines() if line.strip())
    print("| Modo | Draft | K | Consultas | tok/s | Factor | s/consulta | Aceptación "
          "| Draft ms/tok | Verif. ms/tok | Transporte incluido ms/tok |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (mode, draft, k), data in results.items():
        acc = data["acceptance"]
        percent = f"{acc:.1%}" if acc is not None else "—"
        print(f"| {mode} | {draft+'B' if draft else 'greedy'} | {k} | {data['queries']} "
              f"| {data['tps']:.2f} | {data['speedup']:.2f}× | {data['seconds']:.2f} "
              f"| {percent} | {data['draft_ms']:.1f} | {data['verify_ms']:.1f} "
              f"| {data['transport_ms']:.1f} |")


if __name__ == "__main__":
    main()
