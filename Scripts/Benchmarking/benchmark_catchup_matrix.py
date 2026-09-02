#!/usr/bin/env python3
"""Benchmark catch-up batching, live recovery, and fidelity across runtimes."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = os.environ.get("DFN_BENCHMARK_AUDIO")
DEFAULT_MODEL_ROOT = Path(
    os.environ.get("DFN_MODEL_ROOT", Path.home() / ".cache/deepfilternet/models")
)
DEFAULT_PYTHON = Path(os.environ.get("DFN_PYTHON", sys.executable))


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display: str
    model: Path
    sample_rate: int
    python_model: Path | None


@dataclass(frozen=True)
class RunSpec:
    model: str
    engine: str
    offline: bool
    stream_batches: tuple[int, ...]
    live: bool
    note: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT,
        required=DEFAULT_INPUT is None,
        help="Input WAV (or set DFN_BENCHMARK_AUDIO)",
    )
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--reference-model-root", type=Path,
        default=os.environ.get("DFN_REFERENCE_MODEL_ROOT"),
        help="Extracted official PyTorch model root (or set DFN_REFERENCE_MODEL_ROOT)",
    )
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--live-duration", type=float, default=5.0)
    parser.add_argument("--stall-ms", type=float, default=15.0)
    parser.add_argument("--stall-hop", type=int, default=100)
    parser.add_argument("--quality-duration", type=float, default=10.0)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument(
        "--benchmark-binary",
        type=Path,
        default=ROOT / ".build/arm64-apple-macosx/release/deepfilternet-benchmark",
    )
    parser.add_argument(
        "--swift-binary",
        type=Path,
        default=ROOT / ".build/arm64-apple-macosx/release/deepfilternet-mlx",
    )
    parser.add_argument("--skip-quality", action="store_true")
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--reports-only", action="store_true")
    parser.add_argument("--reuse-quality-outputs", action="store_true")
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def model_specs(args: argparse.Namespace) -> dict[str, ModelSpec]:
    extracted = args.reference_model_root
    model_root = args.model_root
    return {
        "df1": ModelSpec(
            "df1", "DeepFilterNet 1", model_root / "DeepFilterNet-mlx/v1",
            48_000, extracted / "DeepFilterNet" if extracted else None,
        ),
        "df2": ModelSpec(
            "df2", "DeepFilterNet 2", model_root / "DeepFilterNet-mlx/v2",
            48_000, extracted / "DeepFilterNet2" if extracted else None,
        ),
        "df3": ModelSpec(
            "df3", "DeepFilterNet 3", model_root / "DeepFilterNet-mlx/v3",
            48_000, extracted / "DeepFilterNet3" if extracted else None,
        ),
        "dpdf4": ModelSpec(
            "dpdf4", "DPDFNet-4", model_root / "DPDFNet/converted-mlx/dpdfnet4",
            16_000, None,
        ),
        "dpdf8": ModelSpec(
            "dpdf8", "DPDFNet-8 48 kHz HR",
            model_root / "DPDFNet/converted-mlx/dpdfnet8_48khz_hr",
            48_000, None,
        ),
    }


def run_specs(quick: bool) -> list[RunSpec]:
    gpu_batches = (1, 8) if quick else (1, 2, 4, 8)
    return [
        RunSpec("df1", "mlx", True, (), False, "v1 streaming is unsupported"),
        RunSpec("df2", "mlx", True, gpu_batches, True),
        RunSpec("df2", "cpu", False, (1,), True),
        RunSpec("df2", "hybrid", True, gpu_batches, True),
        RunSpec("df3", "mlx", True, gpu_batches, True),
        RunSpec("df3", "cpu", False, (1,), True),
        RunSpec("df3", "hybrid", True, gpu_batches, True),
        RunSpec("df3", "coreml", True, (), True, "stateful 10 ms Core ML graph"),
        RunSpec("dpdf4", "dpdf-mlx", True, (1, 8), True),
        RunSpec("dpdf4", "dpdf-accelerate", False, (1, 8), True),
    ]


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    return np.asarray(audio, dtype=np.float32), int(rate)


def exact_duration_input(source: Path, destination: Path, duration: float) -> None:
    audio, rate = load_mono(source)
    count = int(round(duration * rate))
    repeats = int(math.ceil(count / max(1, len(audio))))
    output = np.tile(audio, repeats)[:count]
    sf.write(destination, output, rate, subtype="FLOAT")


def cropped_input(source: Path, destination: Path, duration: float) -> None:
    audio, rate = load_mono(source)
    if rate != 48_000:
        audio = librosa.resample(audio, orig_sr=rate, target_sr=48_000).astype(np.float32)
        rate = 48_000
    sf.write(destination, audio[: int(duration * rate)], rate, subtype="FLOAT")


def invoke(command: list[str], cwd: Path = ROOT) -> tuple[int, str, float]:
    started = time.perf_counter()
    process = subprocess.run(
        command, cwd=cwd, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return process.returncode, process.stdout, time.perf_counter() - started


def benchmark_once(
    binary: Path,
    input_path: Path,
    model: ModelSpec,
    engine: str,
    *,
    offline: bool = False,
    batches: tuple[int, ...] = (),
    live_mode: str | None = None,
    live_duration: float = 5,
    stall_hop: int = 100,
    stall_ms: float = 15,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="df-catchup-") as temporary:
        command = [
            str(binary), str(input_path), "--model", str(model.model),
            "--engines", engine, "--warmup", "0", "--runs", "1",
            "--output-dir", temporary,
        ]
        if not offline:
            command.append("--skip-offline")
        if not batches:
            command.append("--skip-streaming")
        else:
            command += ["--stream-batch-sizes", ",".join(map(str, batches))]
        if live_mode is not None:
            command += ["--live", "--live-duration", str(live_duration)]
            if live_mode != "steady":
                command += [
                    "--inject-stall-hop", str(stall_hop),
                    "--inject-stall-ms", str(stall_ms),
                ]
            if live_mode == "catch_up":
                command += ["--catch-up", "--max-catch-up-hops", "8"]

        code, output, wall = invoke(command)
        reports = list(Path(temporary).glob("benchmark_*.json"))
        payload = json.loads(reports[0].read_text()) if len(reports) == 1 else {}
        return {
            "exit_code": code,
            "wall_seconds": wall,
            "command": command,
            "console_tail": output[-4000:],
            "payload": payload,
        }


def compatibility_rows() -> list[dict]:
    rows = []
    supported = {
        "df1": {"mlx": "offline only"},
        "df2": {"mlx": "offline + stream", "cpu": "stream", "hybrid": "offline + stream"},
        "df3": {
            "mlx": "offline + stream", "cpu": "stream",
            "hybrid": "offline + stream", "coreml": "offline only",
        },
        "dpdf4": {"dpdf-mlx": "offline + stream", "dpdf-accelerate": "stream"},
        "dpdf8": {},
    }
    for model in supported:
        for engine in ("mlx", "cpu", "hybrid", "coreml", "dpdf-mlx", "dpdf-accelerate"):
            rows.append({
                "model": model,
                "engine": engine,
                "support": supported[model].get(engine, "unsupported"),
            })
    return rows


def waveform_quality(reference: np.ndarray, test: np.ndarray, rate: int) -> dict:
    reference_samples = len(reference)
    test_samples = len(test)
    count = min(len(reference), len(test))
    reference = reference[:count].astype(np.float64)
    test = test[:count].astype(np.float64)
    difference = test - reference
    correlation = float(np.corrcoef(reference, test)[0, 1])
    rmse = float(np.sqrt(np.mean(difference * difference)))
    mae = float(np.mean(np.abs(difference)))
    snr = float(10 * np.log10((np.mean(reference**2) + 1e-20) / (rmse**2 + 1e-20)))
    fft_size = 960 if rate == 48_000 else 320
    ref_stft = librosa.stft(reference.astype(np.float32), n_fft=fft_size,
                            hop_length=fft_size // 2, center=False)
    test_stft = librosa.stft(test.astype(np.float32), n_fft=fft_size,
                             hop_length=fft_size // 2, center=False)
    ref_db = librosa.amplitude_to_db(np.abs(ref_stft) + 1e-8)
    test_db = librosa.amplitude_to_db(np.abs(test_stft) + 1e-8)
    spec_corr = float(np.corrcoef(ref_db.ravel(), test_db.ravel())[0, 1])
    passes = (
        reference_samples == test_samples
        and correlation >= 0.999
        and rmse <= 0.002
        and spec_corr >= 0.995
    )
    return {
        "reference_samples": reference_samples, "test_samples": test_samples,
        "exact_length": reference_samples == test_samples,
        "correlation": correlation, "rmse": rmse, "mae": mae,
        "snr_db": snr, "spectrogram_db_correlation": spec_corr,
        "official_reference_pass": passes,
    }


def swift_quality_output(
    binary: Path, input_path: Path, model: ModelSpec, output: Path,
    *, stream: bool, chunk_ms: int = 10, backend: str | None = None,
) -> dict:
    command = [str(binary), str(input_path), "--model", str(model.model),
               "--output", str(output)]
    if stream:
        command += ["--stream", "--chunk-ms", str(chunk_ms)]
    if backend:
        command += ["--dpdfnet-backend", backend]
    code, console, wall = invoke(command)
    return {"exit_code": code, "wall_seconds": wall, "console_tail": console[-2000:]}


def benchmark_engine_quality_output(
    binary: Path,
    input_path: Path,
    model: ModelSpec,
    engine: str,
    output: Path,
) -> dict:
    output_names = {
        "cpu": "output_cpu_accelerate_batch1.wav",
        "hybrid": "output_hybrid_batch1.wav",
        "coreml": "output_coreml_ane_batch1.wav",
    }
    with tempfile.TemporaryDirectory(prefix="df-quality-engine-") as temporary:
        command = [
            str(binary), str(input_path), "--model", str(model.model),
            "--engines", engine, "--skip-offline", "--skip-streaming",
            "--save-output", "--stream-batch-sizes", "1",
            "--output-dir", temporary,
        ]
        code, console, wall = invoke(command)
        generated = Path(temporary) / output_names[engine]
        if code == 0 and generated.exists():
            output.write_bytes(generated.read_bytes())
        elif code == 0:
            code = 1
            console += f"\nExpected output was not generated: {generated}"
        return {"exit_code": code, "wall_seconds": wall,
                "console_tail": console[-2000:]}


def generate_python_reference(
    python: Path, model: ModelSpec, input_path: Path, output: Path,
) -> dict:
    assert model.python_model is not None
    with tempfile.TemporaryDirectory(prefix="df-python-ref-") as temporary:
        command = [
            str(python), "-m", "df.enhance", "-m", str(model.python_model),
            "--output-dir", temporary, "--no-suffix", str(input_path),
        ]
        code, console, wall = invoke(command)
        generated = Path(temporary) / input_path.name
        if code == 0 and generated.exists():
            output.write_bytes(generated.read_bytes())
        return {"exit_code": code, "wall_seconds": wall, "console_tail": console[-2000:]}


def run_quality(
    args: argparse.Namespace, models: dict[str, ModelSpec], quality_input: Path,
    compare_dir: Path,
) -> list[dict]:
    rows: list[dict] = []
    for key in ("df1", "df2", "df3"):
        model = models[key]
        reference_path = compare_dir / f"catchup_{key}_python.wav"
        status = (
            {"exit_code": 0, "wall_seconds": 0, "console_tail": "reused"}
            if args.reuse_quality_outputs and reference_path.exists()
            else generate_python_reference(args.python, model, quality_input, reference_path)
        )
        if status["exit_code"] != 0:
            rows.append({"model": key, "variant": "python_reference", "status": "failed", **status})
            continue
        reference, reference_rate = load_mono(reference_path)
        variants = [("offline", False, 10)]
        if key != "df1":
            variants += [("stream_batch1", True, 10), ("stream_batch8", True, 80)]
        for name, stream, chunk_ms in variants:
            output = compare_dir / f"catchup_{key}_{name}.wav"
            timing = (
                {"exit_code": 0, "wall_seconds": 0, "console_tail": "reused"}
                if args.reuse_quality_outputs and output.exists()
                else swift_quality_output(
                    args.swift_binary, quality_input, model, output,
                    stream=stream, chunk_ms=chunk_ms,
                )
            )
            if timing["exit_code"] != 0:
                rows.append({"model": key, "variant": name, "status": "failed", **timing})
                continue
            test, rate = load_mono(output)
            if rate != reference_rate:
                rows.append({"model": key, "variant": name, "status": "failed",
                             "error": f"sample rate {rate} != {reference_rate}"})
                continue
            rows.append({"model": key, "variant": name, "status": "ok",
                         "wall_seconds": timing["wall_seconds"],
                         **waveform_quality(reference, test, rate)})

        if key in ("df2", "df3"):
            engines = ("cpu", "hybrid") if key == "df2" else ("cpu", "hybrid", "coreml")
            for engine in engines:
                name = f"{engine}_stream"
                output = compare_dir / f"catchup_{key}_{name}.wav"
                timing = (
                    {"exit_code": 0, "wall_seconds": 0, "console_tail": "reused"}
                    if args.reuse_quality_outputs and output.exists()
                    else benchmark_engine_quality_output(
                        args.benchmark_binary, quality_input, model, engine, output
                    )
                )
                if timing["exit_code"] != 0:
                    rows.append({"model": key, "variant": name,
                                 "status": "failed", **timing})
                    continue
                test, rate = load_mono(output)
                rows.append({"model": key, "variant": name, "status": "ok",
                             "wall_seconds": timing["wall_seconds"],
                             **waveform_quality(reference, test, rate)})

    # DPDFNet-4 uses the official stateful ONNX implementation as reference.
    from benchmark_dpdfnet import official_onnx, prepare_input

    model = models["dpdf4"]
    dpdf_input = compare_dir / "catchup_dpdf4_input_16k.wav"
    audio = prepare_input(quality_input, dpdf_input, 16_000)
    onnx_path = args.model_root / "DPDFNet/models/onnx/dpdfnet4.onnx"
    reference_path = compare_dir / "catchup_dpdf4_onnx.wav"
    if args.reuse_quality_outputs and reference_path.exists():
        reference, _ = load_mono(reference_path)
    else:
        reference, _ = official_onnx(audio, 16_000, onnx_path)
        sf.write(reference_path, reference, 16_000, subtype="FLOAT")
    for backend in ("mlx", "accelerate"):
        for chunk_ms in (10, 80):
            name = f"stream_{backend}_batch{chunk_ms // 10}"
            output = compare_dir / f"catchup_dpdf4_{name}.wav"
            timing = (
                {"exit_code": 0, "wall_seconds": 0, "console_tail": "reused"}
                if args.reuse_quality_outputs and output.exists()
                else swift_quality_output(
                    args.swift_binary, dpdf_input, model, output,
                    stream=True, chunk_ms=chunk_ms, backend=backend,
                )
            )
            if timing["exit_code"] != 0:
                rows.append({"model": "dpdf4", "variant": name,
                             "status": "failed", **timing})
                continue
            test, rate = load_mono(output)
            rows.append({"model": "dpdf4", "variant": name, "status": "ok",
                         "wall_seconds": timing["wall_seconds"],
                         **waveform_quality(reference, test, rate)})
    by_key = {(row.get("model"), row.get("variant")): row for row in rows}
    batch_pairs = [
        ("df2", "stream_batch1", "stream_batch8"),
        ("df3", "stream_batch1", "stream_batch8"),
        ("dpdf4", "stream_mlx_batch1", "stream_mlx_batch8"),
        ("dpdf4", "stream_accelerate_batch1", "stream_accelerate_batch8"),
    ]
    for model_key, single_name, batch_name in batch_pairs:
        single = compare_dir / f"catchup_{model_key}_{single_name}.wav"
        batch = compare_dir / f"catchup_{model_key}_{batch_name}.wav"
        if not single.exists() or not batch.exists():
            continue
        single_audio, single_rate = load_mono(single)
        batch_audio, batch_rate = load_mono(batch)
        count = min(len(single_audio), len(batch_audio))
        maximum_error = float(np.max(np.abs(single_audio[:count] - batch_audio[:count])))
        exact = (
            single_rate == batch_rate
            and len(single_audio) == len(batch_audio)
            and np.array_equal(single_audio, batch_audio)
        )
        for variant in (single_name, batch_name):
            if (model_key, variant) in by_key:
                by_key[(model_key, variant)]["batch_vs_single_exact"] = exact
                by_key[(model_key, variant)]["batch_vs_single_max_abs_error"] = maximum_error
    return rows


def plot_results(throughput: list[dict], live: list[dict], quality: list[dict], benchmark_dir: Path, compare_dir: Path) -> None:
    offline_rows = [row for row in throughput if row["kind"] == "offline"]
    if offline_rows:
        labels = [f"{r['model']}\n{r['engine']}" for r in offline_rows]
        values = [r["total_seconds"] for r in offline_rows]
        fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.3), 6))
        bars = ax.bar(labels, values, color="#4C956C")
        ax.set_ylabel("seconds to process 60 seconds")
        ax.set_title("Offline one-minute file throughput")
        ax.bar_label(bars, fmt="%.3f", padding=2)
        fig.tight_layout()
        fig.savefig(benchmark_dir / "catchup_offline_throughput.png", dpi=180)
        plt.close(fig)

    stream_rows = [row for row in throughput if row["kind"] == "stream"]
    if stream_rows:
        labels = [f"{r['model']}\n{r['engine']}\nbatch {r['batch_size']}" for r in stream_rows]
        values = [r["total_seconds"] for r in stream_rows]
        fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.75), 7))
        bars = ax.bar(labels, values, color="#2878B5")
        ax.axhline(60, color="#C73E1D", linestyle="--", label="real-time boundary")
        ax.set_ylabel("seconds to process 60 seconds")
        ax.set_title("Streaming throughput and catch-up batch size")
        ax.tick_params(axis="x", rotation=55)
        ax.legend()
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(benchmark_dir / "catchup_throughput.png", dpi=180)
        plt.close(fig)

    live_rows = [row for row in live if row.get("status") == "ok"]
    if live_rows:
        labels = [f"{r['model']}\n{r['engine']}\n{r['mode']}" for r in live_rows]
        p99 = [r["processing_latency_p99_ms"] for r in live_rows]
        queue = [r["final_queue_delay_ms"] for r in live_rows]
        x = np.arange(len(labels))
        fig, axes = plt.subplots(2, 1, figsize=(max(13, len(labels) * 0.72), 10), sharex=True)
        axes[0].bar(x, p99, color="#E69F00")
        axes[0].axhline(10, color="#C73E1D", linestyle="--", label="10 ms hop")
        axes[0].set_ylabel("p99 submission latency (ms)")
        axes[0].legend()
        axes[1].bar(x, queue, color="#009E73")
        axes[1].axhline(10, color="#C73E1D", linestyle="--")
        axes[1].set_ylabel("queue remaining at end (ms)")
        axes[1].set_xticks(x, labels, rotation=55, ha="right")
        fig.suptitle("Live-clock latency and recovery")
        fig.tight_layout()
        fig.savefig(benchmark_dir / "catchup_latency_recovery.png", dpi=180)
        plt.close(fig)

    quality_rows = [row for row in quality if row.get("status") == "ok"]
    if quality_rows:
        labels = [f"{r['model']}\n{r['variant']}" for r in quality_rows]
        correlations = [r["correlation"] for r in quality_rows]
        fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.8), 6))
        ax.bar(labels, correlations, color="#6A4C93")
        ax.set_ylim(min(0.98, min(correlations) - 0.002), 1.0001)
        ax.set_ylabel("waveform correlation to official reference")
        ax.tick_params(axis="x", rotation=55)
        ax.set_title("Catch-up output fidelity")
        fig.tight_layout()
        fig.savefig(compare_dir / "catchup_quality.png", dpi=180)
        plt.close(fig)


def write_markdown(payload: dict, benchmark_dir: Path, compare_dir: Path) -> None:
    lines = [
        "# Catch-up batching benchmark", "",
        f"Input: `{payload['metadata']['input']}`", "",
        f"Throughput input duration: **{payload['metadata']['duration_seconds']:.3f} seconds**.", "",
        "## Throughput", "",
        "| Model | Engine | Mode | Batch | Processing | Speed |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in payload["throughput"]:
        batch = row.get("batch_size", "-")
        lines.append(
            f"| {row['model']} | {row['engine']} | {row['kind']} | {batch} | "
            f"{row['total_seconds']:.3f} s | {row['realtime_factor']:.2f}x RT |"
        )
    lines += ["", "## Live clock", "",
              "| Model | Engine | Test | p99 compute | Output p95 | Misses | Final queue | Recovered | Direct callback | Buffered catch-up |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in payload["live"]:
        if row.get("status") != "ok":
            continue
        output = row.get("input_to_output_latency_p95_ms")
        output_text = f"{output:.2f} ms" if output is not None else "none"
        recovered = row.get("recovered_after_stall", "n/a")
        lines.append(
            f"| {row['model']} | {row['engine']} | {row['mode']} | "
            f"{row['processing_latency_p99_ms']:.2f} ms | {output_text} | "
            f"{row['deadline_misses']}/{row['total_hops']} | "
            f"{row['final_queue_delay_ms']:.2f} ms | {recovered} | "
            f"{row.get('is_direct_callback_capable', False)} | "
            f"{row.get('is_catch_up_capable', row['is_live_capable'])} |"
        )
    lines += ["", "## Matrix scope and unsupported paths", "",
              "DPDFNet-8 48 kHz HR is supported and is benchmarked by `benchmark_dpdfnet.py --profile dpdfnet8_hr`; it is not duplicated in this catch-up matrix. "
              "DeepFilterNet v1 has offline MLX inference only. DeepFilterNet3 Core ML uses the stateful one-hop graph and emits audio during capture. "
              "CPU Accelerate and Hybrid support the DF2/DF3 architecture, not DPDFNet.", ""]
    (benchmark_dir / "catchup_benchmark.md").write_text("\n".join(lines))

    qlines = ["# Catch-up fidelity", "",
              "| Model | Variant | Correlation | RMSE | Spectrogram correlation | Official pass | Batch identical |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in payload["quality"]:
        if row.get("status") == "ok":
            qlines.append(
                f"| {row['model']} | {row['variant']} | {row['correlation']:.8f} | "
                f"{row['rmse']:.8f} | {row['spectrogram_db_correlation']:.8f} | "
                f"{row['official_reference_pass']} | {row.get('batch_vs_single_exact', '-')} |"
            )
        else:
            qlines.append(f"| {row['model']} | {row['variant']} | failed | failed | failed | failed | - |")
    (compare_dir / "catchup_quality.md").write_text("\n".join(qlines) + "\n")


def main() -> None:
    args = parse_args()
    models = model_specs(args)
    benchmark_dir = ROOT / "outputs/benchmark"
    compare_dir = ROOT / "outputs/compare"
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    compare_dir.mkdir(parents=True, exist_ok=True)
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    for binary in (args.benchmark_binary, args.swift_binary):
        if not binary.exists():
            raise FileNotFoundError(binary)

    minute_input = benchmark_dir / "catchup_input_60s.wav"
    quality_input = compare_dir / "catchup_input_10s.wav"
    exact_duration_input(args.input, minute_input, args.duration)
    cropped_input(args.input, quality_input, args.quality_duration)

    existing_path = benchmark_dir / "catchup_benchmark.json"
    existing = (
        json.loads(existing_path.read_text())
        if (args.quality_only or args.reports_only) and existing_path.exists() else {}
    )
    throughput: list[dict] = existing.get("throughput", [])
    live: list[dict] = existing.get("live", [])
    failures: list[dict] = existing.get("failures", [])

    def checkpoint() -> None:
        partial = {
            "metadata": {
                "input": str(args.input.resolve()),
                "duration_seconds": args.duration,
                "live_duration_seconds": args.live_duration,
                "injected_stall_ms": args.stall_ms,
                "injected_stall_hop": args.stall_hop,
                "complete": False,
            },
            "compatibility": compatibility_rows(),
            "throughput": throughput,
            "live": live,
            "quality": [],
            "failures": failures,
        }
        (benchmark_dir / "catchup_benchmark.json").write_text(
            json.dumps(partial, indent=2, sort_keys=True)
        )

    for spec in ([] if (args.quality_only or args.reports_only) else run_specs(args.quick)):
        model = models[spec.model]
        print(f"[{model.display}] {spec.engine}: throughput", flush=True)
        result = benchmark_once(
            args.benchmark_binary, minute_input, model, spec.engine,
            offline=spec.offline, batches=spec.stream_batches,
        )
        payload = result["payload"]
        for row in payload.get("offline_results", []):
            throughput.append({
                "model": spec.model, "engine": row["engine"], "kind": "offline",
                "total_seconds": row["total_time_seconds"],
                "realtime_factor": row["realtime_factor"],
            })
        for row in payload.get("streaming_results", []):
            throughput.append({
                "model": spec.model, "engine": row["engine"], "kind": "stream",
                "batch_size": row["batch_size"],
                "batching_amortizes": row["catch_up_batching_supported"],
                "total_seconds": row["total_streaming_time_seconds"],
                "realtime_factor": row["realtime_factor"],
                "steady_per_hop_ms": row["steady_state_per_hop_ms"],
            })
        if result["exit_code"] != 0 or (not payload.get("offline_results") and not payload.get("streaming_results")):
            failures.append({"model": spec.model, "engine": spec.engine,
                             "phase": "throughput", **result})
        checkpoint()

        if not spec.live:
            continue
        for mode in ("steady", "stalled", "catch_up"):
            print(f"[{model.display}] {spec.engine}: live {mode}", flush=True)
            result = benchmark_once(
                args.benchmark_binary, minute_input, model, spec.engine,
                live_mode=mode, live_duration=args.live_duration,
                stall_hop=args.stall_hop, stall_ms=args.stall_ms,
            )
            rows = result["payload"].get("live_results", [])
            if rows:
                live.append({"model": spec.model, "engine_requested": spec.engine,
                             "mode": mode, "status": "ok", **rows[0]})
            else:
                live.append({"model": spec.model, "engine_requested": spec.engine,
                             "mode": mode, "status": "failed"})
                failures.append({"model": spec.model, "engine": spec.engine,
                                 "phase": f"live_{mode}", **result})
            checkpoint()

    if args.reports_only:
        quality = existing.get("quality", [])
    else:
        quality = [] if args.skip_quality else run_quality(
            args, models, quality_input, compare_dir
        )
    for row in live:
        if row.get("status") != "ok":
            continue
        emits_during_capture = row.get("output_hops_during_capture", 0) > 0
        row["is_direct_callback_capable"] = (
            emits_during_capture
            and row.get("processing_latency_p99_ms", math.inf)
            < row.get("hop_interval_ms", 10)
            and row.get("deadline_miss_rate", 1) <= 0.01
        )
        recovered = row.get("recovered_after_stall", True)
        row["is_catch_up_capable"] = (
            emits_during_capture
            and row.get("final_queue_delay_ms", math.inf)
            < row.get("hop_interval_ms", 10)
            and recovered
        )
        row["is_live_capable"] = row["is_catch_up_capable"]
    payload = {
        "metadata": {
            "input": str(args.input.resolve()),
            "duration_seconds": args.duration,
            "live_duration_seconds": args.live_duration,
            "injected_stall_ms": args.stall_ms,
            "injected_stall_hop": args.stall_hop,
            "complete": True,
        },
        "compatibility": compatibility_rows(),
        "throughput": throughput,
        "live": live,
        "quality": quality,
        "failures": failures,
    }
    (benchmark_dir / "catchup_benchmark.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True)
    )
    (compare_dir / "catchup_quality.json").write_text(
        json.dumps({"metadata": payload["metadata"], "quality": quality},
                   indent=2, sort_keys=True)
    )
    write_markdown(payload, benchmark_dir, compare_dir)
    plot_results(throughput, live, quality, benchmark_dir, compare_dir)
    print(f"Wrote {benchmark_dir / 'catchup_benchmark.json'}")


if __name__ == "__main__":
    main()
