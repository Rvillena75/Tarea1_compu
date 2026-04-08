"""
Utilidades compartidas para la tarea de K-means.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from threadpoolctl import threadpool_info, threadpool_limits

DEFAULT_K_VALUES = tuple(range(1, 17))
DEFAULT_CENTERS = 16
DEFAULT_CLUSTER_STD = 1.5
DEFAULT_DATASET_SEED = 42
DEFAULT_KMEANS_SEED = 0
DEFAULT_N_INIT = 10

_WORKER_X: np.ndarray | None = None


def ensure_parent_dir(path: str | Path) -> None:
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def save_json(payload: dict[str, Any], output_path: str | Path | None) -> None:
    if output_path is None:
        return
    ensure_parent_dir(output_path)
    Path(output_path).write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def build_dataset(
    n_samples: int,
    *,
    centers: int = DEFAULT_CENTERS,
    cluster_std: float = DEFAULT_CLUSTER_STD,
    random_state: int = DEFAULT_DATASET_SEED,
) -> np.ndarray:
    x, _ = make_blobs(
        n_samples=n_samples,
        centers=centers,
        cluster_std=cluster_std,
        random_state=random_state,
    )
    return x


def _set_worker_dataset(x: np.ndarray) -> None:
    global _WORKER_X
    _WORKER_X = x


def _fit_one_k(
    k: int,
    *,
    x: np.ndarray | None = None,
    internal_threads: int | None = None,
    n_init: int = DEFAULT_N_INIT,
    random_state: int = DEFAULT_KMEANS_SEED,
    verbose: bool = True,
) -> tuple[int, float]:
    local_x = x if x is not None else _WORKER_X
    if local_x is None:
        raise RuntimeError("El dataset no fue inicializado en este proceso.")

    if verbose:
        print(f"  k={k} iniciando...", flush=True)

    limits_ctx = (
        threadpool_limits(limits=internal_threads)
        if internal_threads is not None
        else nullcontext()
    )
    with limits_ctx:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
        km.fit(local_x)

    if verbose:
        print(f"  k={k} listo", flush=True)

    return k, float(km.inertia_)


def _worker_fit_one_k(args: tuple[int, int | None, int, int, bool]) -> tuple[int, float]:
    k, internal_threads, n_init, random_state, verbose = args
    return _fit_one_k(
        k,
        internal_threads=internal_threads,
        n_init=n_init,
        random_state=random_state,
        verbose=verbose,
    )


def threadpool_snapshot() -> list[dict[str, Any]]:
    return list(threadpool_info())


def lscpu_info() -> dict[str, str]:
    try:
        completed = subprocess.run(
            ["lscpu"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}

    info: dict[str, str] = {}
    for raw_line in completed.stdout.splitlines():
        if ":" not in raw_line:
            continue
        key, value = raw_line.split(":", 1)
        info[key.strip()] = value.strip()
    return info


def core_summary() -> dict[str, int | str | None]:
    info = lscpu_info()
    physical_cores = None
    logical_cores = os.cpu_count()
    model = info.get("Model name")
    mhz = info.get("CPU max MHz") or info.get("CPU MHz")
    if mhz is None and model is not None:
        match = re.search(r"@\s*([0-9.]+)\s*GHz", model)
        if match is not None:
            mhz = f"{float(match.group(1)) * 1000:.0f}"

    cores_per_socket = info.get("Core(s) per socket")
    sockets = info.get("Socket(s)")
    if cores_per_socket is not None and sockets is not None:
        try:
            physical_cores = int(cores_per_socket) * int(sockets)
        except ValueError:
            physical_cores = None

    return {
        "model_name": model,
        "clock_mhz": mhz,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
    }


def _serialize_results(results: Iterable[tuple[int, float]]) -> list[dict[str, float]]:
    return [
        {"k": int(k), "inertia": float(inertia)}
        for k, inertia in sorted(results, key=lambda item: item[0])
    ]


def run_serial_kmeans(
    *,
    n_samples: int,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
    internal_threads: int | None = None,
    n_init: int = DEFAULT_N_INIT,
    dataset_seed: int = DEFAULT_DATASET_SEED,
    kmeans_seed: int = DEFAULT_KMEANS_SEED,
    verbose: bool = True,
) -> dict[str, Any]:
    x = build_dataset(n_samples, random_state=dataset_seed)
    t0 = time.perf_counter()
    results = [
        _fit_one_k(
            k,
            x=x,
            internal_threads=internal_threads,
            n_init=n_init,
            random_state=kmeans_seed,
            verbose=verbose,
        )
        for k in k_values
    ]
    elapsed_seconds = time.perf_counter() - t0

    return {
        "mode": "serial",
        "n_samples": int(n_samples),
        "n_workers": 1,
        "internal_threads": internal_threads,
        "elapsed_seconds": elapsed_seconds,
        "results": _serialize_results(results),
        "threadpool_info": threadpool_snapshot(),
        "system": core_summary(),
    }


def run_parallel_kmeans(
    *,
    n_samples: int,
    n_workers: int,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
    internal_threads: int | None = None,
    n_init: int = DEFAULT_N_INIT,
    dataset_seed: int = DEFAULT_DATASET_SEED,
    kmeans_seed: int = DEFAULT_KMEANS_SEED,
    verbose: bool = True,
) -> dict[str, Any]:
    if n_workers < 1:
        raise ValueError("n_workers debe ser >= 1")

    x = build_dataset(n_samples, random_state=dataset_seed)
    ctx = get_context()
    start_method = ctx.get_start_method()

    if start_method == "fork":
        _set_worker_dataset(x)
        initializer = None
        initargs: tuple[Any, ...] = ()
    else:
        initializer = _set_worker_dataset
        initargs = (x,)

    job_args = [
        (int(k), internal_threads, n_init, kmeans_seed, verbose)
        for k in k_values
    ]

    t0 = time.perf_counter()
    with ctx.Pool(processes=n_workers, initializer=initializer, initargs=initargs) as pool:
        results = pool.map(_worker_fit_one_k, job_args)
    elapsed_seconds = time.perf_counter() - t0

    return {
        "mode": "parallel",
        "n_samples": int(n_samples),
        "n_workers": int(n_workers),
        "internal_threads": internal_threads,
        "elapsed_seconds": elapsed_seconds,
        "results": _serialize_results(results),
        "threadpool_info": threadpool_snapshot(),
        "multiprocessing_start_method": start_method,
        "system": core_summary(),
    }


def print_results_table(results: list[dict[str, float]]) -> None:
    print()
    print(f"{'k':>3} | {'inertia':>12}")
    print("-" * 18)
    for row in results:
        print(f"{row['k']:>3} | {row['inertia']:>12.1f}")
