"""
kmeans_demo0.py — K-means para distintos k, sin threadpool limits.

Uso:
    python kmeans_demo0.py [N_WORKERS]
    python kmeans_demo0.py 4 --n-samples 500000 --json-output results/demo0_n500000_p4.json
"""

from __future__ import annotations

import argparse
import pprint

from kmeans_utils import print_results_table, run_parallel_kmeans, save_json, threadpool_snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n_workers", nargs="?", type=int, default=4)
    parser.add_argument("--n-samples", type=int, default=100_000)
    parser.add_argument("--json-output", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pprint.pprint(threadpool_snapshot())
    payload = run_parallel_kmeans(
        n_samples=args.n_samples,
        n_workers=args.n_workers,
        internal_threads=None,
        verbose=not args.quiet,
    )
    print(f"Paralelo: {payload['elapsed_seconds']:.2f} s  ({args.n_workers} workers)")
    print_results_table(payload["results"])
    save_json(payload, args.json_output)


if __name__ == "__main__":
    main()
