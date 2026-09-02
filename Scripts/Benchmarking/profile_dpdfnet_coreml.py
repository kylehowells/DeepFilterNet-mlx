#!/usr/bin/env python3
"""Profile DPDFNet Core ML live-hop latency across compute-unit policies."""

from __future__ import annotations

import argparse
import os
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS = Path(
    os.environ.get("DPDFNET_MODEL_ROOT", Path.home() / ".cache/deepfilternet/dpdfnet")
)
DEFAULT_INPUT = os.environ.get("DFN_BENCHMARK_AUDIO")
PROFILES = {
    "DPDFNet-4": "dpdfnet4",
    "DPDFNet-8 48 kHz HR": "dpdfnet8_48khz_hr",
}
COMPUTE_UNITS = ("all", "cpuAndGPU", "cpuAndNeuralEngine", "cpuOnly")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT,
        required=DEFAULT_INPUT is None,
        help="Input WAV (or set DFN_BENCHMARK_AUDIO)",
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODELS)
    parser.add_argument(
        "--binary",
        type=Path,
        default=ROOT / ".build/arm64-apple-macosx/release/deepfilternet-benchmark",
    )
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/benchmark")
    return parser.parse_args()


def profile(args: argparse.Namespace, model_name: str, model_subdir: str, units: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="dpdfnet-coreml-profile-") as temporary:
        command = [
            str(args.binary),
            str(args.input),
            "--model",
            str(args.model_root / "converted-mlx" / model_subdir),
            "--engines",
            "dpdf-coreml-fp32",
            "--coreml-model-dir",
            str(args.model_root / "coreml"),
            "--coreml-compute-units",
            units,
            "--skip-offline",
            "--skip-streaming",
            "--live",
            "--live-duration",
            str(args.duration),
            "--warmup",
            "0",
            "--runs",
            "1",
            "--output-dir",
            temporary,
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        reports = list(Path(temporary).glob("benchmark_*.json"))
        if len(reports) != 1:
            raise RuntimeError(f"Expected one benchmark report, found {len(reports)}")
        live = json.loads(reports[0].read_text())["live_results"][0]
    return {
        "model": model_name,
        "compute_units": units,
        "duration_seconds": args.duration,
        "p50_ms": live["processing_latency_p50_ms"],
        "p95_ms": live["processing_latency_p95_ms"],
        "p99_ms": live["processing_latency_p99_ms"],
        "maximum_ms": live["maximum_processing_latency_ms"],
        "deadline_misses": live["deadline_misses"],
        "total_hops": live["total_hops"],
        "deadline_miss_rate": live["deadline_miss_rate"],
        "command": command,
    }


def write_outputs(args: argparse.Namespace, rows: list[dict]) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "dpdfnet_coreml_compute_units"
    payload = {
        "metric": "paced 10 ms processHop latency by Core ML compute-unit policy",
        "input": str(args.input.resolve()),
        "state_mode": "explicit FP32",
        "results": rows,
    }
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# DPDFNet Core ML compute-unit profile",
        "",
        "All rows use the quality-qualified explicit FP32 graph and paced 10 ms hops.",
        "",
        "| Model | Compute units | p50 | p95 | p99 | Misses |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | `{row['compute_units']}` | {row['p50_ms']:.3f} ms | "
            f"{row['p95_ms']:.3f} ms | {row['p99_ms']:.3f} ms | "
            f"{row['deadline_misses']}/{row['total_hops']} |"
        )
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    colors = ["#1565C0", "#00897B", "#EF6C00", "#6D4C41"]
    for axis, model_name in zip(axes, PROFILES):
        model_rows = [row for row in rows if row["model"] == model_name]
        values = [row["p50_ms"] for row in model_rows]
        bars = axis.bar(COMPUTE_UNITS, values, color=colors)
        axis.bar_label(bars, fmt="%.3f ms", padding=3)
        axis.axhline(10, color="#C62828", linestyle="--", label="10 ms budget")
        axis.set_title(model_name)
        axis.tick_params(axis="x", rotation=18)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Median processHop latency (ms)")
    axes[1].legend()
    fig.suptitle("Core ML Compute-Unit Profiling (Explicit FP32 State)")
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = [
        profile(args, model_name, model_subdir, units)
        for model_name, model_subdir in PROFILES.items()
        for units in COMPUTE_UNITS
    ]
    write_outputs(args, rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
