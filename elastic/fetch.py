"""Fetch each part on its destination Mac, in parallel across machines."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .cluster import deploy
from .hub import MODELS, download, layout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    hosts = [h.strip() for h in Path(".cluster/hosts").read_text().splitlines()
             if h.strip() and not h.startswith("#")]
    for alias in args.models:
        print(alias, flush=True)
        _, _, _, paths = layout(alias, hosts)
        with ThreadPoolExecutor(len(paths)) as pool:
            jobs = [pool.submit(download, paths[0])]
            jobs.extend(pool.submit(deploy, h, p) for h, p in zip(hosts, paths[1:]))
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
