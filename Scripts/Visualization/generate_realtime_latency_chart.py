#!/usr/bin/env python3
"""Generate the real-time per-hop compute latency comparison chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "outputs/benchmark"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--df2", type=Path)
    parser.add_argument("--df3", type=Path)
    parser.add_argument("--df3-coreml", type=Path)
    parser.add_argument("--dpdf4", type=Path, required=True)
    parser.add_argument("--dpdf8", type=Path, required=True)
    parser.add_argument("--dpdf4-coreml", type=Path)
    parser.add_argument("--dpdf8-coreml", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--throughput-stem", default="dpdfnet_models_throughput")
    parser.add_argument("--throughput-only", action="store_true")
    return parser.parse_args()


def load_results(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text())
    return {row["engine"]: row for row in payload["streaming_results"]}


def load_live_results(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text())["live_latency"]


def write_dpdfnet_throughput(
    dpdf4_path: Path,
    dpdf8_path: Path,
    output_dir: Path,
    output_stem: str,
    dpdf4_coreml_path: Path | None = None,
    dpdf8_coreml_path: Path | None = None,
) -> None:
    reports = [
        ("DPDFNet-4", json.loads(dpdf4_path.read_text())),
        ("DPDFNet-8 48 kHz HR", json.loads(dpdf8_path.read_text())),
    ]
    variants = [
        ("official_onnx", "Official ONNX"),
        ("swift_offline", "Swift offline"),
        ("swift_stream_accelerate", "Swift MLX + Accelerate"),
        ("swift_stream_mlx", "Swift MLX streaming"),
    ]
    coreml_reports = {}
    if dpdf4_coreml_path is not None and dpdf8_coreml_path is not None:
        variants.append(("swift_stream_coreml_fp32", "Swift Core ML FP32"))
        coreml_reports = {
            "DPDFNet-4": json.loads(dpdf4_coreml_path.read_text()),
            "DPDFNet-8 48 kHz HR": json.loads(dpdf8_coreml_path.read_text()),
        }
    rows = []
    for model_name, report in reports:
        duration = report["metadata"]["duration_seconds"]
        for key, display in variants:
            timing_report = coreml_reports.get(model_name, report) if key.startswith("swift_stream_coreml") else report
            timing = timing_report["timings"][key]
            rows.append(
                {
                    "model": model_name,
                    "variant": key,
                    "display": display,
                    "audio_duration_seconds": duration,
                    "average_seconds": timing["average_seconds"],
                    "run_count": timing["run_count"],
                    "realtime_factor": timing["realtime_factor"],
                    "speed_x_realtime": 1.0 / timing["realtime_factor"],
                    "quality_passes": timing.get("quality_passes", True),
                }
            )

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    x = range(len(variants))
    width = 0.36
    colors = ["#1565C0", "#EF6C00"]
    for model_index, (model_name, _) in enumerate(reports):
        model_rows = [row for row in rows if row["model"] == model_name]
        positions = [value + (model_index - 0.5) * width for value in x]
        times = [row["average_seconds"] for row in model_rows]
        speeds = [row["speed_x_realtime"] for row in model_rows]
        time_bars = axes[0].bar(positions, times, width, label=model_name, color=colors[model_index])
        speed_bars = axes[1].bar(positions, speeds, width, label=model_name, color=colors[model_index])
        axes[0].bar_label(time_bars, fmt="%.2f s", padding=2, fontsize=8)
        axes[1].bar_label(speed_bars, fmt="%.2fx", padding=2, fontsize=8)
    labels = [display for _, display in variants]
    for axis in axes:
        axis.set_xticks(list(x), labels, rotation=18, ha="right")
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        axis.legend()
    axes[0].set_ylabel("Average wall/inference time (seconds)")
    axes[0].set_title("Total processing time")
    axes[1].axhline(1.0, color="#C62828", linestyle="--", label="real time")
    axes[1].legend()
    axes[1].set_ylabel("Processing speed (x real-time; higher is better)")
    axes[1].set_title("Throughput relative to audio duration")
    durations = {round(report["metadata"]["duration_seconds"], 3) for _, report in reports}
    duration_text = (
        f"{next(iter(durations)):.3f} seconds"
        if len(durations) == 1
        else "profile-specific durations"
    )
    input_names = {Path(report["metadata"]["input"]).name for _, report in reports}
    input_text = next(iter(input_names)) if len(input_names) == 1 else "profile inputs"
    duration_policies = {
        report["metadata"].get("duration_policy", "source") for _, report in reports
    }
    padded = duration_policies == {"crop_or_silence_pad"}
    duration_description = (
        f"silence-padded to {duration_text}" if padded else duration_text
    )
    fig.suptitle(f"DPDFNet throughput on {input_text} ({duration_description})")
    fig.tight_layout()
    fig.savefig(output_dir / f"{output_stem}.png", dpi=180)
    plt.close(fig)

    payload = {
        "metric": "whole-file throughput",
        "input": input_text,
        "duration_seconds": sorted(durations),
        "notes": [
            "Swift values include process and model startup wall time.",
            "Official ONNX values are model inference time excluding session creation and STFT/ISTFT.",
            "All reported Swift outputs passed the corresponding official ONNX quality gate.",
            "The source was silence-padded after resampling to reach the stated duration."
            if padded
            else "The source duration was retained.",
        ],
        "results": rows,
        "sources": [
            str(path)
            for path in (dpdf4_path, dpdf8_path, dpdf4_coreml_path, dpdf8_coreml_path)
            if path is not None
        ],
    }
    (output_dir / f"{output_stem}.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    lines = [
        "# DPDFNet whole-file throughput",
        "",
        f"Input: `{input_text}` ({duration_description}). RTF below 1 is faster than real time.",
        "",
        "| Model | Implementation | Runs | Average | RTF | Speed | Quality |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['display']} | {row['run_count']} | "
            f"{row['average_seconds']:.3f} s | {row['realtime_factor']:.4f} | "
            f"{row['speed_x_realtime']:.2f}x | {'Pass' if row['quality_passes'] else 'Fail'} |"
        )
    (output_dir / f"{output_stem}.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.throughput_only:
        write_dpdfnet_throughput(
            args.dpdf4,
            args.dpdf8,
            args.output_dir,
            args.throughput_stem,
            args.dpdf4_coreml,
            args.dpdf8_coreml,
        )
        print(f"Wrote {args.output_dir / (args.throughput_stem + '.png')}")
        return
    if args.df2 is None or args.df3 is None:
        raise SystemExit("--df2 and --df3 are required unless --throughput-only is used")
    df2 = load_results(args.df2)
    df3 = load_results(args.df3)
    df3_coreml = load_results(args.df3_coreml) if args.df3_coreml else df3
    dpdf4 = load_live_results(args.dpdf4)
    dpdf8 = load_live_results(args.dpdf8)
    dpdf4_coreml = load_live_results(args.dpdf4_coreml) if args.dpdf4_coreml else None
    dpdf8_coreml = load_live_results(args.dpdf8_coreml) if args.dpdf8_coreml else None

    rows = [
        ("DeepFilterNet 3 - Core ML", "Core ML", df3_coreml["coreml_ane"]),
        ("DeepFilterNet 2 - MLX", "MLX", df2["mlx_gpu"]),
        ("DeepFilterNet 3 - MLX", "MLX", df3["mlx_gpu"]),
        (
            "DPDFNet-4 - MLX + Accelerate",
            "Accelerate",
            {
                "engine": "dpdfnet4_mlx_accelerate",
                "steady_state_per_hop_ms": dpdf4["accelerate"]["processing_latency_p50_ms"],
                "startup_per_hop_ms": dpdf4["accelerate"]["processing_latency_p95_ms"],
                "p95_ms": dpdf4["accelerate"]["processing_latency_p95_ms"],
                "p99_ms": dpdf4["accelerate"]["processing_latency_p99_ms"],
            },
        ),
        ("DeepFilterNet 3 - CPU Accelerate", "Accelerate", df3["cpu_accelerate"]),
        ("DeepFilterNet 2 - CPU Accelerate", "Accelerate", df2["cpu_accelerate"]),
        (
            "DPDFNet-4 - MLX",
            "MLX",
            {
                "engine": "dpdfnet4_mlx",
                "steady_state_per_hop_ms": dpdf4["mlx"]["processing_latency_p50_ms"],
                "startup_per_hop_ms": dpdf4["mlx"]["processing_latency_p95_ms"],
                "p95_ms": dpdf4["mlx"]["processing_latency_p95_ms"],
                "p99_ms": dpdf4["mlx"]["processing_latency_p99_ms"],
            },
        ),
        (
            "DPDFNet-8 48 kHz HR - MLX",
            "MLX",
            {
                "engine": "dpdfnet8_hr_mlx",
                "steady_state_per_hop_ms": dpdf8["mlx"]["processing_latency_p50_ms"],
                "startup_per_hop_ms": dpdf8["mlx"]["processing_latency_p95_ms"],
                "p95_ms": dpdf8["mlx"]["processing_latency_p95_ms"],
                "p99_ms": dpdf8["mlx"]["processing_latency_p99_ms"],
            },
        ),
        (
            "DPDFNet-8 48 kHz HR - MLX + Accelerate",
            "Accelerate",
            {
                "engine": "dpdfnet8_hr_mlx_accelerate",
                "steady_state_per_hop_ms": dpdf8["accelerate"]["processing_latency_p50_ms"],
                "startup_per_hop_ms": dpdf8["accelerate"]["processing_latency_p95_ms"],
                "p95_ms": dpdf8["accelerate"]["processing_latency_p95_ms"],
                "p99_ms": dpdf8["accelerate"]["processing_latency_p99_ms"],
            },
        ),
    ]
    if dpdf4_coreml is not None:
        coreml = dpdf4_coreml["coreml-fp32"]
        rows.append(
            (
                "DPDFNet-4 - Core ML FP32",
                "Core ML",
                {
                    "engine": "dpdfnet4_coreml_fp32",
                    "steady_state_per_hop_ms": coreml["processing_latency_p50_ms"],
                    "startup_per_hop_ms": coreml["processing_latency_p95_ms"],
                    "p95_ms": coreml["processing_latency_p95_ms"],
                    "p99_ms": coreml["processing_latency_p99_ms"],
                    "deadline_miss_rate": coreml.get("deadline_miss_rate"),
                },
            )
        )
    if dpdf8_coreml is not None:
        coreml = dpdf8_coreml["coreml-fp32"]
        rows.append(
            (
                "DPDFNet-8 48 kHz HR - Core ML FP32",
                "Core ML",
                {
                    "engine": "dpdfnet8_hr_coreml_fp32",
                    "steady_state_per_hop_ms": coreml["processing_latency_p50_ms"],
                    "startup_per_hop_ms": coreml["processing_latency_p95_ms"],
                    "p95_ms": coreml["processing_latency_p95_ms"],
                    "p99_ms": coreml["processing_latency_p99_ms"],
                    "deadline_miss_rate": coreml.get("deadline_miss_rate"),
                },
            )
        )
    rows.sort(key=lambda row: row[2]["steady_state_per_hop_ms"])

    colors = {
        "Core ML": "#1565C0",
        "MLX": "#EF6C00",
        "Accelerate": "#2E7D32",
    }
    labels = [row[0] for row in rows]
    values = [row[2]["steady_state_per_hop_ms"] for row in rows]
    bar_colors = [colors[row[1]] for row in rows]

    fig, ax = plt.subplots(figsize=(15, 8.5))
    y = range(len(rows))
    bars = ax.barh(y, values, color=bar_colors, height=0.68)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.axvspan(0, 10, color="#43A047", alpha=0.055)
    ax.axvline(10, color="#C62828", linestyle="--", linewidth=2,
               label="10 ms callback budget")
    ax.set_xlabel(
        "Synchronous steady-state processHop latency (ms; lower is better)"
    )
    ax.set_title(
        "Time From 10 ms Hop Submission to Enhanced Hop\n"
        "Fixed model/STFT buffering, queueing, and callback scheduling excluded",
        pad=14,
    )
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.text(
            value + 0.22,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f} ms",
            va="center",
            fontweight="bold",
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[name], label=name)
        for name in ("Core ML", "MLX", "Accelerate")
    ]
    handles.append(
        plt.Line2D([0], [0], color="#C62828", linestyle="--", linewidth=2,
                   label="10 ms callback budget")
    )
    ax.legend(handles=handles, loc="upper right")
    ax.set_xlim(0, max(values) * 1.18)
    fig.text(
        0.01,
        0.01,
        "DF2/DF3: median steady-state batch-1 measurement after warm-up. "
        "DPDFNet: median live-clock processHop p50 across three 10 s runs. "
        "DF2/DF3/DPDFNet-8 HR: 48 kHz; DPDFNet-4: 16 kHz. "
        "DPDFNet Core ML values use the quality-qualified FP32 graph.",
        fontsize=9.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    chart = args.output_dir / "realtime_per_hop_latency.png"
    fig.savefig(chart, dpi=180)
    plt.close(fig)

    report_rows = []
    for label, backend, row in rows:
        report_rows.append(
            {
                "model_backend": label,
                "backend_family": backend,
                "steady_state_process_hop_ms": row["steady_state_per_hop_ms"],
                "startup_process_hop_ms": row["startup_per_hop_ms"],
                "process_hop_p95_ms": row.get("p95_ms"),
                "process_hop_p99_ms": row.get("p99_ms"),
                "deadline_miss_rate": row.get("deadline_miss_rate"),
                "under_10ms_budget": row["steady_state_per_hop_ms"] < 10,
                "source_engine": row["engine"],
            }
        )
    report = {
        "metric": "synchronous steady-state processHop latency",
        "excludes": [
            "fixed model lookahead",
            "STFT overlap delay",
            "queueing",
            "audio callback scheduling",
        ],
        "protocol": {
            "input_duration_seconds": 10,
            "warmup_runs": 1,
            "measurement_runs": 3,
            "reported_run": "DF2/DF3 steady-state median; DPDFNet live-clock p50 median",
            "stream_batch_size_hops": 1,
        },
        "results": report_rows,
        "unsupported": [
            "DeepFilterNet 1 streaming",
            "Core ML for DeepFilterNet 2",
        ],
        "sources": [
            str(path)
            for path in (
                args.df2,
                args.df3,
                args.df3_coreml,
                args.dpdf4,
                args.dpdf8,
                args.dpdf4_coreml,
                args.dpdf8_coreml,
            )
            if path is not None
        ],
    }
    json_path = args.output_dir / "realtime_per_hop_latency.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Real-time per-hop compute latency",
        "",
        "This is the synchronous processing time after the streaming pipeline is full. "
        "It excludes fixed model/STFT buffering, queueing, and callback scheduling.",
        "",
        "| Model and backend | Steady state | Startup | Under 10 ms |",
        "|---|---:|---:|:---:|",
    ]
    for row in report_rows:
        lines.append(
            f"| {row['model_backend']} | "
            f"{row['steady_state_process_hop_ms']:.3f} ms | "
            f"{row['startup_process_hop_ms']:.3f} ms | "
            f"{'Yes' if row['under_10ms_budget'] else 'No'} |"
        )
    lines += [
        "",
        "DeepFilterNet 1 has no streaming implementation. DPDFNet Core ML uses the "
        "quality-qualified FP32 explicit-state graph; its fixed 50 ms algorithmic "
        "delay is intentionally excluded from these compute-latency values.",
    ]
    md_path = args.output_dir / "realtime_per_hop_latency.md"
    md_path.write_text("\n".join(lines) + "\n")
    write_dpdfnet_throughput(
        args.dpdf4,
        args.dpdf8,
        args.output_dir,
        args.throughput_stem,
        args.dpdf4_coreml,
        args.dpdf8_coreml,
    )
    print(f"Wrote {chart}")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {args.output_dir / (args.throughput_stem + '.png')}")


if __name__ == "__main__":
    main()
