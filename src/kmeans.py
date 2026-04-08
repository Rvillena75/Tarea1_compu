"""
kmeans.py — K-means serial para distintos k.

Uso:
    python kmeans.py
    python kmeans.py --n-samples 500000 --json-output results/serial_n500000.json
"""

from __future__ import annotations

import argparse

from kmeans_utils import print_results_table, run_serial_kmeans, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=100_000)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--json-output", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = run_serial_kmeans(
        n_samples=args.n_samples,
        internal_threads=args.threads,
        verbose=not args.quiet,
    )
    print(f"Tiempo total: {payload['elapsed_seconds']:.2f} s")
    print_results_table(payload["results"])
    save_json(payload, args.json_output)


if __name__ == "__main__":
    main()
