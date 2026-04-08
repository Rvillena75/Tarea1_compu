"""
Runner reproducible para la Tarea 1 de Computación de Alto Rendimiento.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

from kmeans_utils import (
    core_summary,
    lscpu_info,
    save_json,
    threadpool_snapshot,
)

SRC_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-values",
        nargs="+",
        type=int,
        default=[10_000, 100_000, 500_000],
    )
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-logical-cores", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "results"),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-demo0", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    ensure_dir(output_path.parent)
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_or_load(
    output_path: Path,
    *,
    force: bool,
    quiet: bool,
    command: list[str],
) -> dict[str, Any]:
    if output_path.exists() and not force:
        if not quiet:
            print(f"[cache] {output_path.name}")
        return load_json(output_path)

    if not quiet:
        print(f"[run] {output_path.name}")
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    env.setdefault("MPLBACKEND", "Agg")
    completed = subprocess.run(
        command + ["--json-output", str(output_path)],
        cwd=SRC_DIR,
        env=env,
        capture_output=quiet,
        text=True,
    )
    if not quiet and completed.stdout:
        print(completed.stdout, end="")
    if completed.returncode != 0:
        stderr = completed.stderr.strip() if completed.stderr else ""
        stdout = completed.stdout.strip() if completed.stdout else ""
        raise RuntimeError(
            "Fallo al ejecutar comando:\n"
            f"{' '.join(command)}\n"
            f"stdout:\n{stdout}\n"
            f"stderr:\n{stderr}"
        )
    return load_json(output_path)


def ideal_time_curve(t1: float, p_values: list[int]) -> list[float]:
    return [t1 / p for p in p_values]


def compute_demo_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_n: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_n.setdefault(int(row["n_samples"]), []).append(row)

    enriched: list[dict[str, Any]] = []
    for n_samples, n_rows in by_n.items():
        baseline = next(row for row in n_rows if int(row["n_workers"]) == 1)
        t1 = float(baseline["elapsed_seconds"])
        for row in sorted(n_rows, key=lambda item: int(item["n_workers"])):
            p = int(row["n_workers"])
            tp = float(row["elapsed_seconds"])
            speedup = t1 / tp
            efficiency = speedup / p
            overhead = p * tp - t1
            enriched.append(
                {
                    **row,
                    "speedup": speedup,
                    "efficiency": efficiency,
                    "overhead_seconds": overhead,
                    "ideal_time_seconds": t1 / p,
                }
            )
    return enriched


def plot_demo_times(
    serial_rows: list[dict[str, Any]],
    demo0_rows: list[dict[str, Any]],
    demo1_rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    for serial_payload in serial_rows:
        n_samples = int(serial_payload["n_samples"])
        serial_time = float(serial_payload["elapsed_seconds"])
        rows0 = sorted(
            [row for row in demo0_rows if int(row["n_samples"]) == n_samples],
            key=lambda item: int(item["n_workers"]),
        )
        rows1 = sorted(
            [row for row in demo1_rows if int(row["n_samples"]) == n_samples],
            key=lambda item: int(item["n_workers"]),
        )
        p_values = [int(row["n_workers"]) for row in rows1]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(
            p_values,
            [serial_time] * len(p_values),
            linestyle="--",
            label="Serial de referencia",
            color="#444444",
        )
        if rows0:
            ax.plot(
                p_values,
                [float(row["elapsed_seconds"]) for row in rows0],
                marker="o",
                label="demo0 sin limits",
                color="#d95f02",
            )
        ax.plot(
            p_values,
            [float(row["elapsed_seconds"]) for row in rows1],
            marker="o",
            label="demo1 con limits",
            color="#1b9e77",
        )
        ax.set_title(f"Tiempos de ejecución vs p (N={n_samples:,})")
        ax.set_xlabel("Workers p")
        ax.set_ylabel("Tiempo [s]")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"times_n{n_samples}.png", dpi=180)
        plt.close(fig)


def plot_speedup_efficiency_overhead(
    demo1_metrics: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    n_values = sorted({int(row["n_samples"]) for row in demo1_metrics})
    for n_samples in n_values:
        rows = sorted(
            [row for row in demo1_metrics if int(row["n_samples"]) == n_samples],
            key=lambda item: int(item["n_workers"]),
        )
        p_values = [int(row["n_workers"]) for row in rows]
        t1 = float(next(row for row in rows if int(row["n_workers"]) == 1)["elapsed_seconds"])

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

        axes[0].plot(
            p_values,
            [float(row["elapsed_seconds"]) for row in rows],
            marker="o",
            color="#1b9e77",
            label="Medido",
        )
        axes[0].plot(
            p_values,
            ideal_time_curve(t1, p_values),
            linestyle="--",
            color="#7570b3",
            label="Ideal",
        )
        axes[0].set_title("T(p)")
        axes[0].set_xlabel("Workers p")
        axes[0].set_ylabel("Tiempo [s]")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(
            p_values,
            [float(row["speedup"]) for row in rows],
            marker="o",
            color="#1b9e77",
            label="Medido",
        )
        axes[1].plot(
            p_values,
            p_values,
            linestyle="--",
            color="#7570b3",
            label="Ideal",
        )
        axes[1].set_title("S(p)")
        axes[1].set_xlabel("Workers p")
        axes[1].set_ylabel("Speedup")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        axes[2].plot(
            p_values,
            [float(row["efficiency"]) for row in rows],
            marker="o",
            color="#1b9e77",
            label="Medido",
        )
        axes[2].plot(
            p_values,
            [1.0] * len(p_values),
            linestyle="--",
            color="#7570b3",
            label="Ideal",
        )
        axes[2].set_title("E(p)")
        axes[2].set_xlabel("Workers p")
        axes[2].set_ylabel("Eficiencia")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()

        fig.suptitle(f"Métricas de escalamiento para N={n_samples:,}", fontsize=13)
        fig.tight_layout()
        fig.savefig(output_dir / f"scaling_n{n_samples}.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(
            p_values,
            [float(row["overhead_seconds"]) for row in rows],
            marker="o",
            color="#e7298a",
        )
        ax.set_title(f"Overhead To(p)=p·T(p)-T(1) para N={n_samples:,}")
        ax.set_xlabel("Workers p")
        ax.set_ylabel("Overhead [s]")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"overhead_n{n_samples}.png", dpi=180)
        plt.close(fig)


def plot_sweep_heatmaps(sweep_rows: list[dict[str, Any]], output_dir: Path) -> None:
    n_values = sorted({int(row["n_samples"]) for row in sweep_rows})
    for n_samples in n_values:
        rows = [row for row in sweep_rows if int(row["n_samples"]) == n_samples]
        max_p = max(int(row["n_workers"]) for row in rows)
        max_t = max(int(row["internal_threads"]) for row in rows)
        matrix = [[math.nan for _ in range(max_t)] for _ in range(max_p)]
        for row in rows:
            p = int(row["n_workers"])
            t = int(row["internal_threads"])
            matrix[p - 1][t - 1] = float(row["elapsed_seconds"])

        fig, ax = plt.subplots(figsize=(10, 6))
        image = ax.imshow(matrix, aspect="auto", cmap="viridis")
        ax.set_title(f"Barrido de tiempos para (p, t), N={n_samples:,}")
        ax.set_xlabel("Threads internos t")
        ax.set_ylabel("Workers p")
        ax.set_xticks(range(max_t))
        ax.set_xticklabels(range(1, max_t + 1))
        ax.set_yticks(range(max_p))
        ax.set_yticklabels(range(1, max_p + 1))
        fig.colorbar(image, ax=ax, label="Tiempo [s]")
        fig.tight_layout()
        fig.savefig(output_dir / f"sweep_n{n_samples}.png", dpi=180)
        plt.close(fig)


def summarize_findings(
    serial_rows: list[dict[str, Any]],
    demo0_rows: list[dict[str, Any]],
    demo1_metrics: list[dict[str, Any]],
    sweep_rows: list[dict[str, Any]],
) -> str:
    system = core_summary()
    threadpools = threadpool_snapshot()
    lines: list[str] = []
    lines.append("# Informe Automatizado - Tarea 1")
    lines.append("")
    lines.append("## Estado")
    lines.append("")
    lines.append("Este informe fue generado automáticamente a partir de los experimentos ejecutados en este computador.")
    lines.append("La comparación solicitada entre dos computadores no puede completarse dentro de este workspace porque sólo hay acceso a una máquina.")
    lines.append("")
    lines.append("## (a) Hardware del computador")
    lines.append("")
    lines.append(f"- CPU: {system.get('model_name')}")
    lines.append(f"- Cores físicos: {system.get('physical_cores')}")
    lines.append(f"- Cores lógicos: {system.get('logical_cores')}")
    lines.append(f"- Frecuencia reportada: {system.get('clock_mhz')}")
    lines.append("")
    lines.append("## (b) Cómo crea workers `multiprocessing.Pool`")
    lines.append("")
    lines.append("- En Linux el método por defecto suele ser `fork`, por lo que el proceso hijo hereda el espacio de direcciones del padre mediante copy-on-write.")
    lines.append("- Bajo `fork`, el arreglo `X` se comparte lógicamente al crear los workers y sólo se copiaría físicamente si algún proceso lo modifica.")
    lines.append("- Bajo `spawn` el arreglo debe serializarse y reenviarse al worker, por lo que el costo de memoria y lanzamiento es mayor.")
    lines.append("")
    lines.append("## (c) Backend de threading observado")
    lines.append("")
    if threadpools:
        for pool in threadpools:
            api = pool.get("user_api")
            internal = pool.get("internal_api")
            prefix = pool.get("prefix")
            threads = pool.get("num_threads")
            lines.append(f"- `{api}` / `{internal}` via `{prefix}` con {threads} threads.")
    else:
        lines.append("- No se detectó backend cargado en el proceso principal antes de los experimentos.")
    lines.append("- `numpy` y `scipy` usan OpenBLAS para BLAS/LAPACK, mientras `scikit-learn` también puede usar OpenMP (`libgomp`) para regiones paralelas.")
    lines.append("- Esto es relevante porque un `Pool` de procesos más threads internos por proceso puede causar oversubscription.")
    lines.append("")
    lines.append("## (d) Efecto de `threadpool_limits` y oversubscription")
    lines.append("")
    for n_samples in sorted({int(row['n_samples']) for row in demo1_metrics}):
        rows1 = [row for row in demo1_metrics if int(row["n_samples"]) == n_samples]
        rows0 = [row for row in demo0_rows if int(row["n_samples"]) == n_samples]
        best_demo1 = min(rows1, key=lambda row: float(row["elapsed_seconds"]))
        baseline1 = next(row for row in rows1 if int(row["n_workers"]) == 1)
        demo0_best = min(rows0, key=lambda row: float(row["elapsed_seconds"])) if rows0 else None
        lines.append(
            f"- N={n_samples:,}: `demo1` pasa de {float(baseline1['elapsed_seconds']):.2f}s con p=1 "
            f"a {float(best_demo1['elapsed_seconds']):.2f}s con p={int(best_demo1['n_workers'])}."
        )
        if demo0_best is not None:
            lines.append(
                f"- N={n_samples:,}: el mejor `demo0` tomó {float(demo0_best['elapsed_seconds']):.2f}s "
                f"con p={int(demo0_best['n_workers'])}, útil para comparar el efecto de limitar threads."
            )
    lines.append("- `threadpool_limits` fuerza un número acotado de threads internos en BLAS/OpenMP por proceso.")
    lines.append("- Sin ese límite, cada worker puede abrir muchos threads internos; si `p * t` excede los cores disponibles se produce oversubscription y aparecen más cambios de contexto, contención de caché y menor throughput.")
    lines.append("")
    lines.append("## (e) Speedup y eficiencia")
    lines.append("")
    for n_samples in sorted({int(row['n_samples']) for row in demo1_metrics}):
        rows = [row for row in demo1_metrics if int(row["n_samples"]) == n_samples]
        best = max(rows, key=lambda row: float(row["speedup"]))
        lines.append(
            f"- N={n_samples:,}: speedup máximo {float(best['speedup']):.2f}x "
            f"con p={int(best['n_workers'])}; eficiencia asociada {float(best['efficiency']):.2f}."
        )
    lines.append("- Los gráficos `scaling_n*.png` comparan T(p), S(p) y E(p) contra la curva ideal.")
    lines.append("")
    lines.append("## (f) Overhead")
    lines.append("")
    for n_samples in sorted({int(row['n_samples']) for row in demo1_metrics}):
        rows = [row for row in demo1_metrics if int(row["n_samples"]) == n_samples]
        avg_overhead = mean(float(row["overhead_seconds"]) for row in rows)
        lines.append(f"- N={n_samples:,}: overhead promedio {avg_overhead:.2f}s.")
    lines.append("- Las principales fuentes de overhead son creación/sincronización de procesos, scheduling del pool, serialización si se usa `spawn`, competencia por memoria y pérdida de localidad.")
    lines.append("")
    lines.append("## (g) Barrido simultáneo de workers y threads")
    lines.append("")
    if sweep_rows:
        for n_samples in sorted({int(row['n_samples']) for row in sweep_rows}):
            rows = [row for row in sweep_rows if int(row["n_samples"]) == n_samples]
            best = min(rows, key=lambda row: float(row["elapsed_seconds"]))
            lines.append(
                f"- N={n_samples:,}: mejor combinación observada (p={int(best['n_workers'])}, "
                f"t={int(best['internal_threads'])}) con {float(best['elapsed_seconds']):.2f}s."
            )
        lines.append("- Los heatmaps `sweep_n*.png` muestran cuándo la suma `p*t` deja de ser conveniente.")
    else:
        lines.append("- El barrido (p, t) fue omitido en esta ejecución.")
    lines.append("")
    lines.append("## (h) Comparación entre dos computadores")
    lines.append("")
    lines.append("- Falta ejecutar este mismo runner en un segundo computador para completar la comparación pedida por el enunciado.")
    lines.append("- El experimento ya queda parametrizado y reproducible; basta copiar el directorio, instalar dependencias y correr el mismo comando.")
    lines.append("")
    lines.append("## Artefactos generados")
    lines.append("")
    lines.append("- `plots/times_n*.png`: comparación serial vs demo0 vs demo1.")
    lines.append("- `plots/scaling_n*.png`: T(p), S(p), E(p) para `demo1`.")
    lines.append("- `plots/overhead_n*.png`: overhead `To(p)=p*T(p)-T(1)`.")
    lines.append("- `plots/sweep_n*.png`: heatmaps de tiempos para el barrido (p, t).")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    raw_dir = output_dir / "raw"
    plot_dir = output_dir / "plots"
    ensure_dir(raw_dir)
    ensure_dir(plot_dir)

    metadata = {
        "generated_from": str(Path(__file__).resolve()),
        "n_values": args.n_values,
        "max_workers": args.max_workers,
        "max_logical_cores": args.max_logical_cores,
        "threadpool_info": threadpool_snapshot(),
        "core_summary": core_summary(),
        "lscpu": lscpu_info(),
    }
    save_json(metadata, output_dir / "metadata.json")

    serial_rows: list[dict[str, Any]] = []
    demo0_rows: list[dict[str, Any]] = []
    demo1_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []

    for n_samples in args.n_values:
        serial_payload = run_or_load(
            raw_dir / f"serial_n{n_samples}.json",
            force=args.force,
            quiet=args.quiet,
            command=[
                sys.executable,
                str(SRC_DIR / "kmeans.py"),
                "--n-samples",
                str(n_samples),
            ] + (["--quiet"] if args.quiet else []),
        )
        serial_rows.append(serial_payload)

        for p in range(1, args.max_workers + 1):
            if not args.skip_demo0:
                demo0_payload = run_or_load(
                    raw_dir / f"parallel_n{n_samples}_p{p}_nolimits.json",
                    force=args.force,
                    quiet=args.quiet,
                    command=[
                        sys.executable,
                        str(SRC_DIR / "kmeans_demo0.py"),
                        str(p),
                        "--n-samples",
                        str(n_samples),
                    ] + (["--quiet"] if args.quiet else []),
                )
                demo0_rows.append(demo0_payload)

            demo1_payload = run_or_load(
                raw_dir / f"parallel_n{n_samples}_p{p}_t1.json",
                force=args.force,
                quiet=args.quiet,
                command=[
                    sys.executable,
                    str(SRC_DIR / "kmeans_demo1.py"),
                    str(p),
                    "--threads",
                    "1",
                    "--n-samples",
                    str(n_samples),
                ] + (["--quiet"] if args.quiet else []),
            )
            demo1_rows.append(demo1_payload)

        if args.skip_sweep:
            continue

        for p in range(1, args.max_logical_cores + 1):
            max_threads = args.max_logical_cores // p
            for t in range(1, max_threads + 1):
                if t == 1 and p <= args.max_workers:
                    sweep_rows.append(
                        load_json(raw_dir / f"parallel_n{n_samples}_p{p}_t1.json")
                    )
                    continue
                sweep_payload = run_or_load(
                    raw_dir / f"parallel_n{n_samples}_p{p}_t{t}.json",
                    force=args.force,
                    quiet=args.quiet,
                    command=[
                        sys.executable,
                        str(SRC_DIR / "kmeans_demo1.py"),
                        str(p),
                        "--threads",
                        str(t),
                        "--n-samples",
                        str(n_samples),
                    ] + (["--quiet"] if args.quiet else []),
                )
                sweep_rows.append(sweep_payload)

    demo1_metrics = compute_demo_metrics(demo1_rows)
    demo0_metrics = compute_demo_metrics(demo0_rows) if demo0_rows else []
    sweep_metrics = compute_demo_metrics(sweep_rows) if sweep_rows else []

    write_csv(
        [
            {
                "n_samples": row["n_samples"],
                "mode": row["mode"],
                "n_workers": row["n_workers"],
                "internal_threads": row["internal_threads"],
                "elapsed_seconds": row["elapsed_seconds"],
            }
            for row in serial_rows
        ],
        output_dir / "serial_summary.csv",
    )
    write_csv(
        [
            {
                "variant": "demo0",
                "n_samples": row["n_samples"],
                "n_workers": row["n_workers"],
                "internal_threads": row["internal_threads"],
                "elapsed_seconds": row["elapsed_seconds"],
                "speedup": row["speedup"],
                "efficiency": row["efficiency"],
                "overhead_seconds": row["overhead_seconds"],
            }
            for row in demo0_metrics
        ]
        + [
            {
                "variant": "demo1",
                "n_samples": row["n_samples"],
                "n_workers": row["n_workers"],
                "internal_threads": row["internal_threads"],
                "elapsed_seconds": row["elapsed_seconds"],
                "speedup": row["speedup"],
                "efficiency": row["efficiency"],
                "overhead_seconds": row["overhead_seconds"],
            }
            for row in demo1_metrics
        ],
        output_dir / "demo_summary.csv",
    )

    if sweep_metrics:
        write_csv(
            [
                {
                    "n_samples": row["n_samples"],
                    "n_workers": row["n_workers"],
                    "internal_threads": row["internal_threads"],
                    "elapsed_seconds": row["elapsed_seconds"],
                    "speedup": row["speedup"],
                    "efficiency": row["efficiency"],
                    "overhead_seconds": row["overhead_seconds"],
                }
                for row in sweep_metrics
            ],
            output_dir / "sweep_summary.csv",
        )

    plot_demo_times(serial_rows, demo0_rows, demo1_rows, plot_dir)
    plot_speedup_efficiency_overhead(demo1_metrics, plot_dir)
    if sweep_rows:
        plot_sweep_heatmaps(sweep_rows, plot_dir)

    report = summarize_findings(serial_rows, demo0_rows, demo1_metrics, sweep_rows)
    (output_dir / "report.md").write_text(report, encoding="utf-8")

    if not args.quiet:
        print(f"Artefactos escritos en: {output_dir}")


if __name__ == "__main__":
    main()
