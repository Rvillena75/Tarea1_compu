"""
kmeans_demo1.py — K-means para distintos k, con threadpool limits.

Uso:
    python kmeans_demo1.py [N_WORKERS]
    python kmeans_demo1.py 4 --threads 1 --n-samples 500000
"""

from __future__ import annotations

import argparse

from kmeans_utils import print_results_table, run_parallel_kmeans, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n_workers", nargs="?", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--n-samples", type=int, default=100_000)
    parser.add_argument("--json-output", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = run_parallel_kmeans(
        n_samples=args.n_samples,
        n_workers=args.n_workers,
        internal_threads=args.threads,
        verbose=not args.quiet,
    )
    print(
        f"Paralelo: {payload['elapsed_seconds']:.2f} s  "
        f"({args.n_workers} workers, {args.threads} thread(s) internos)"
    )
    print_results_table(payload["results"])
    save_json(payload, args.json_output)


if __name__ == "__main__":
    main()
