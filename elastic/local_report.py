"""Validate paired local benchmark logs and print a Markdown comparison."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

LABEL = {
    "solo": "1.5B en un proceso",
    "greedy": "1.5B en tres etapas",
    "serial": "Asistente en serie, K=4",
    "branches": "Hasta cinco ramas, K=4",
    "adaptive": "Ramas adaptativas, K=4",
    "original_route": "Parámetros elegidos, capas originales",
    "mixed": "Mezcla completa",
}


def summarize(rows):
    config, = [r for r in rows if r["phase"] == "setup"]
    selection, = [r for r in rows if r["phase"] == "selection"]
    groups = {name: {} for name in config["methods"]}
    for row in rows:
        if row["phase"] != "test":
            continue
        key = row["prompt"], row["trial"]
        g = groups[row["method"]]
        if key in g or not row["ids"] or not row["match"]:
            raise ValueError(f"Fila duplicada o inválida para {key}")
        g[key] = row
    prompts = {name for name in config["messages"] if not name.startswith("dev_")}
    keys = {(name, rep) for name in prompts for rep in range(config["repeats"])}
    if not keys or any(set(g) != keys for g in groups.values()):
        raise ValueError("Comparación incompleta")
    refs = {name: groups["solo"][name,0]["ids"] for name in prompts}
    results = {}
    for method, group in groups.items():
        if any(r["ids"] != refs[name] for (name,_),r in group.items()):
            raise ValueError(f"Hay diferencias de salida en {method}")
        def total(field):
            return sum(r[field] for r in group.values())
        times = sorted(r["elapsed"]*1000 for r in group.values())
        tokens = sum(len(r["ids"])-1 for r in group.values())
        results[method] = dict(
            avg=mean(times), med=median(times), p95=times[ceil(.95*len(times))-1],
            first=total("first")*1000/len(times), speed=tokens/total("decode") if tokens else 0,
            proposed=total("proposed"), accepted=total("accepted"), hits=total("hits"),
            branches=total("branches"), fallback=total("fallback"), steps=total("steps"),
            wins=sum(groups["mixed"][k]["elapsed"] < r["elapsed"] for k,r in group.items()))
    return config, selection, refs, results


def compare(files):
    base = None
    for file in files:
        cfg, selected, refs, results = summarize([json.loads(line) for line in file.read_text().splitlines()])
        identity = (cfg["messages"], cfg["max_tokens"], cfg["repeats"], selected["policy"], refs)
        if base is not None and base != identity:
            raise ValueError("Cambiaron los prompts, la selección, el límite o las respuestas")
        base = identity
        n = cfg["repeats"] * len(refs)
        print(f"## Espera agregada de {cfg.get('delay_ms', 0):g} ms por pasada\n")
        print(f"{n} consultas por método · {len(results)*n} respuestas iguales al control.\n")
        print("| Método | Media ms | Mediana ms | P95 ms | Primer token ms | tok/s¹ | Aceptados | Aciertos de rama |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for key,s in results.items():
            accepted = f"{s['accepted']}/{s['proposed']}" if s["proposed"] else "—"
            print(f"| {LABEL[key]} | {s['avg']:.1f} | {s['med']:.1f} | {s['p95']:.1f} | "
                  f"{s['first']:.1f} | {s['speed']:.1f} | {accepted} | {s['hits']} |")
        print()
        for key in ("branches","serial","original_route","solo"):
            delta = 100*(results["mixed"]["avg"]/results[key]["avg"]-1)
            print(f"- Frente a «{LABEL[key]}», el tiempo medio de la mezcla varió {delta:+.1f}%. "
                  f"Ganó en {results[key]['wins']}/{n} consultas.")
        print()
    print("¹ Tokens posteriores al primero por segundo de generación acumulada. "
          "La media incluye el procesamiento de la entrada y la interfaz entre procesos.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    compare(parser.parse_args().files)
