#!/usr/bin/env python3
"""Benchmark DPDFNet speed and fidelity against the official streaming ONNX model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = Path(
    os.environ.get("DPDFNET_MODEL_ROOT", Path.home() / ".cache/deepfilternet/dpdfnet")
)
DEFAULT_INPUT = os.environ.get("DFN_BENCHMARK_AUDIO")
DPDFNET4_FIXED_ALGORITHMIC_LATENCY_MS = 50.0

MODEL_PROFILES = {
    "dpdfnet4": {
        "model_subdir": "dpdfnet4",
        "onnx_name": "dpdfnet4.onnx",
        "sample_rate": 16_000,
        "artifact_stem": "dpdfnet",
        "audio_stem": "dpdfnet4",
        "title": "DPDFNet-4",
    },
    "dpdfnet8_hr": {
        "model_subdir": "dpdfnet8_48khz_hr",
        "onnx_name": "dpdfnet8_48khz_hr.onnx",
        "sample_rate": 48_000,
        "artifact_stem": "dpdfnet8_hr",
        "audio_stem": "dpdfnet8_hr",
        "title": "DPDFNet-8 48 kHz HR",
    },
}


@dataclass(frozen=True)
class Variant:
    name: str
    mode: str
    backend: str | None = None


VARIANTS = {
    "swift_offline": Variant("swift_offline", "offline"),
    "swift_stream_accelerate": Variant(
        "swift_stream_accelerate", "stream", "accelerate"
    ),
    "swift_stream_mlx": Variant("swift_stream_mlx", "stream", "mlx"),
    "swift_stream_coreml": Variant("swift_stream_coreml", "coreml", "coreml"),
    "swift_stream_coreml_fp32": Variant(
        "swift_stream_coreml_fp32", "coreml", "coreml-fp32"
    ),
}

QUALITY_GATES = {
    "exact_output_length": True,
    "finite_samples": True,
    "best_lag_samples": 0,
    "minimum_zero_lag_correlation": 0.999,
    "maximum_rmse": 0.002,
    "minimum_linear_gain": 0.995,
    "maximum_linear_gain": 1.005,
    "minimum_spectrogram_db_correlation": 0.995,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    return np.asarray(audio, dtype=np.float32), int(sample_rate)


def vorbis_window(size: int) -> np.ndarray:
    indices = np.arange(size, dtype=np.float64)
    inner = np.sin(0.5 * np.pi * (indices + 0.5) / (size / 2))
    return np.sin(0.5 * np.pi * inner * inner).astype(np.float32)


def prepare_input(source: Path, destination: Path, sample_rate: int) -> np.ndarray:
    audio, source_rate = load_mono(source)
    if source_rate != sample_rate:
        audio = librosa.resample(
            audio, orig_sr=source_rate, target_sr=sample_rate
        ).astype(np.float32)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, audio, sample_rate, subtype="FLOAT")
    return audio


def onnx_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def initial_onnx_state(session: ort.InferenceSession) -> np.ndarray:
    metadata = session.get_modelmeta().custom_metadata_map
    state = np.zeros(int(metadata["state_size"]), dtype=np.float32)
    erb = np.fromstring(metadata["erb_norm_init"], sep=",", dtype=np.float32)
    spec = np.fromstring(metadata["spec_norm_init"], sep=",", dtype=np.float32)
    state[: len(erb)] = erb
    state[len(erb) : len(erb) + len(spec)] = spec
    return state


def official_onnx(
    audio: np.ndarray,
    sample_rate: int,
    model_path: Path,
) -> tuple[np.ndarray, dict[str, float]]:
    session_started = time.perf_counter()
    session = onnx_session(model_path)
    session_seconds = time.perf_counter() - session_started
    metadata = session.get_modelmeta().custom_metadata_map
    fft_size = int(metadata["n_fft"])
    hop_size = int(metadata["hop_length"])
    window = vorbis_window(fft_size)
    spectrum = librosa.stft(
        y=audio,
        n_fft=fft_size,
        hop_length=hop_size,
        win_length=fft_size,
        window=window,
        center=True,
        pad_mode=metadata.get("pad_mode", "reflect"),
    ).T.astype(np.complex64)
    spectrum_ri = np.ascontiguousarray(
        np.stack([spectrum.real, spectrum.imag], axis=-1)[None], dtype=np.float32
    )

    state = initial_onnx_state(session)
    input_spec, input_state = (item.name for item in session.get_inputs())
    output_spec, output_state = (item.name for item in session.get_outputs())
    enhanced_frames: list[np.ndarray] = []
    infer_seconds = 0.0
    for frame in range(spectrum_ri.shape[1]):
        frame_spec = np.ascontiguousarray(spectrum_ri[:, frame : frame + 1])
        started = time.perf_counter()
        enhanced, state = session.run(
            [output_spec, output_state],
            {input_spec: frame_spec, input_state: state},
        )
        infer_seconds += time.perf_counter() - started
        enhanced_frames.append(np.asarray(enhanced, dtype=np.float32))

    enhanced_ri = np.concatenate(enhanced_frames, axis=1)[0]
    enhanced_complex = (
        enhanced_ri[..., 0] + 1j * enhanced_ri[..., 1]
    ).T.astype(np.complex64)
    output = librosa.istft(
        enhanced_complex,
        hop_length=hop_size,
        win_length=fft_size,
        window=window,
        center=True,
    ).astype(np.float32)
    output = np.concatenate(
        [output[2 * fft_size :], np.zeros(2 * fft_size, dtype=np.float32)]
    )
    if len(output) < len(audio):
        output = np.pad(output, (0, len(audio) - len(output)))
    output = output[: len(audio)]
    return output, {
        "session_seconds": session_seconds,
        "inference_seconds": infer_seconds,
        "frames": int(spectrum_ri.shape[1]),
        "mean_per_frame_ms": infer_seconds / spectrum_ri.shape[1] * 1000.0,
        "realtime_factor": infer_seconds / (len(audio) / sample_rate),
    }


def run_swift(
    binary: Path,
    benchmark_binary: Path,
    model_dir: Path,
    coreml_model_root: Path,
    input_path: Path,
    output_path: Path,
    variant: Variant,
) -> dict[str, float | int | str]:
    if variant.mode == "coreml":
        with tempfile.TemporaryDirectory(prefix="dpdfnet-coreml-output-") as temporary:
            command = [
                str(benchmark_binary),
                str(input_path),
                "--model",
                str(model_dir),
                "--engines",
                f"dpdf-{variant.backend}",
                "--coreml-model-dir",
                str(coreml_model_root),
                "--skip-offline",
                "--skip-streaming",
                "--save-output",
                "--warmup",
                "0",
                "--runs",
                "1",
                "--output-dir",
                temporary,
            ]
            started = time.perf_counter()
            process = subprocess.run(command, text=True, capture_output=True)
            wall_seconds = time.perf_counter() - started
            if process.returncode != 0:
                raise RuntimeError(
                    f"{variant.name} failed ({process.returncode}):\n"
                    f"{process.stdout}\n{process.stderr}"
                )
            outputs = list(Path(temporary).glob("output_*.wav"))
            if len(outputs) != 1:
                raise RuntimeError(
                    f"{variant.name} produced {len(outputs)} output WAV files"
                )
            shutil.copyfile(outputs[0], output_path)
            return {
                "wall_seconds": wall_seconds,
                "reported_total_seconds": None,
                "command": command,
            }

    command = [
        str(binary),
        str(input_path),
        "--output",
        str(output_path),
        "--model",
        str(model_dir),
    ]
    if variant.mode == "stream":
        command += [
            "--stream",
            "--chunk-ms",
            "10",
            "--dpdfnet-backend",
            str(variant.backend),
        ]
    started = time.perf_counter()
    process = subprocess.run(command, text=True, capture_output=True)
    wall_seconds = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(
            f"{variant.name} failed ({process.returncode}):\n"
            f"{process.stdout}\n{process.stderr}"
        )
    match = re.search(r"^Time\s*:\s*([0-9.]+)s", process.stdout, re.MULTILINE)
    return {
        "wall_seconds": wall_seconds,
        "reported_total_seconds": float(match.group(1)) if match else math.nan,
        "command": command,
    }


def run_live_latency(
    benchmark_binary: Path,
    model_dir: Path,
    input_path: Path,
    duration_seconds: float,
    run_count: int,
    backend: str,
    coreml_model_root: Path,
) -> dict:
    runs = []
    for _ in range(max(1, run_count)):
        with tempfile.TemporaryDirectory(prefix="dpdfnet-live-") as temporary:
            command = [
                str(benchmark_binary),
                str(input_path),
                "--model",
                str(model_dir),
                "--engines",
                f"dpdf-{backend}",
                "--skip-offline",
                "--skip-streaming",
                "--live",
                "--live-duration",
                str(duration_seconds),
                "--output-dir",
                temporary,
            ]
            if backend.startswith("coreml"):
                command += ["--coreml-model-dir", str(coreml_model_root)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            reports = sorted(Path(temporary).glob("benchmark_*.json"))
            if len(reports) != 1:
                raise RuntimeError(
                    "Live benchmark did not produce exactly one JSON report"
                )
            payload = json.loads(reports[0].read_text())
            if len(payload.get("live_results", [])) != 1:
                raise RuntimeError("Live benchmark did not produce exactly one result")
            runs.append(payload["live_results"][0])

    median_fields = [
        "processing_latency_p50_ms",
        "processing_latency_p95_ms",
        "processing_latency_p99_ms",
        "queue_delay_p95_ms",
        "input_to_output_latency_p50_ms",
        "input_to_output_latency_p95_ms",
        "input_to_output_latency_p99_ms",
        "flush_time_ms",
        "wall_time_seconds",
    ]
    result = {key: statistics.median(run[key] for run in runs) for key in median_fields}
    result.update(
        {
            "engine": f"swift_stream_{backend}",
            "engine_display": (
                "Swift streaming Core ML FP32"
                if backend == "coreml-fp32"
                else (
                    "Swift streaming Core ML"
                    if backend == "coreml"
                    else (
                        "Swift streaming MLX + Accelerate"
                        if backend == "accelerate"
                        else "Swift streaming MLX"
                    )
                )
            ),
            "backend": backend,
            "audio_length_seconds": duration_seconds,
            "hop_interval_ms": runs[0]["hop_interval_ms"],
            "total_hops": sum(run["total_hops"] for run in runs),
            "output_hops_during_capture": sum(
                run["output_hops_during_capture"] for run in runs
            ),
            "output_hops_total": sum(run["output_hops_total"] for run in runs),
            "deadline_misses": sum(run["deadline_misses"] for run in runs),
            "maximum_processing_latency_ms": max(
                run["maximum_processing_latency_ms"] for run in runs
            ),
            "maximum_input_to_output_latency_ms": max(
                run["maximum_input_to_output_latency_ms"] for run in runs
            ),
            "fixed_algorithmic_latency_ms": (
                DPDFNET4_FIXED_ALGORITHMIC_LATENCY_MS
            ),
            "run_count": len(runs),
            "runs": runs,
        }
    )
    result["deadline_miss_rate"] = (
        result["deadline_misses"] / result["total_hops"]
    )
    result["is_live_capable"] = all(run["is_live_capable"] for run in runs)
    return result


def stft(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    fft_size = 512 if sample_rate <= 16_000 else 2048
    return librosa.stft(
        audio,
        n_fft=fft_size,
        hop_length=fft_size // 4,
        win_length=fft_size,
        window="hann",
        center=False,
    )


def aligned(reference: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = min(len(reference), len(test))
    return reference[:count].astype(np.float64), test[:count].astype(np.float64)


def best_lag(reference: np.ndarray, test: np.ndarray, limit: int) -> tuple[int, float]:
    best = (0, -2.0)
    for lag in range(-limit, limit + 1):
        if lag >= 0:
            ref = reference[lag:]
            value = test
        else:
            ref = reference
            value = test[-lag:]
        count = min(len(ref), len(value))
        if count < 2:
            continue
        correlation = float(np.corrcoef(ref[:count], value[:count])[0, 1])
        if correlation > best[1]:
            best = (lag, correlation)
    return best


def frame_rms(audio: np.ndarray, frame: int, hop: int) -> np.ndarray:
    if len(audio) < frame:
        return np.array([np.sqrt(np.mean(audio * audio) + 1e-20)])
    frames = librosa.util.frame(audio, frame_length=frame, hop_length=hop)
    return np.sqrt(np.mean(frames * frames, axis=0) + 1e-20)


def quality_metrics(
    reference: np.ndarray,
    test: np.ndarray,
    sample_rate: int,
) -> dict[str, float | int | bool]:
    ref, value = aligned(reference, test)
    difference = value - ref
    correlation = float(np.corrcoef(ref, value)[0, 1])
    lag, lag_correlation = best_lag(ref, value, sample_rate // 20)
    gain, offset = np.linalg.lstsq(
        np.column_stack([ref, np.ones(len(ref))]), value, rcond=None
    )[0]

    ref_stft = stft(ref.astype(np.float32), sample_rate)
    value_stft = stft(value.astype(np.float32), sample_rate)
    frames = min(ref_stft.shape[1], value_stft.shape[1])
    ref_stft = ref_stft[:, :frames]
    value_stft = value_stft[:, :frames]
    ref_db = librosa.amplitude_to_db(np.abs(ref_stft) + 1e-10, ref=1.0)
    value_db = librosa.amplitude_to_db(np.abs(value_stft) + 1e-10, ref=1.0)
    spectral_delta = value_db - ref_db
    spectral_correlation = float(np.corrcoef(ref_db.ravel(), value_db.ravel())[0, 1])

    magnitude_weight = np.abs(ref_stft)
    phase_delta = np.angle(value_stft * np.conj(ref_stft))
    weighted_phase_mae = float(
        np.sum(np.abs(phase_delta) * magnitude_weight)
        / max(np.sum(magnitude_weight), 1e-20)
    )

    fft_size = (ref_stft.shape[0] - 1) * 2
    frequencies = np.fft.rfftfreq(fft_size, 1.0 / sample_rate)
    edges = np.geomspace(50.0, sample_rate / 2.0, 13)
    band_deltas: list[float] = []
    for low, high in zip(edges[:-1], edges[1:]):
        selection = (frequencies >= low) & (frequencies < high)
        if not np.any(selection):
            continue
        ref_energy = float(np.mean(np.abs(ref_stft[selection]) ** 2) + 1e-20)
        value_energy = float(np.mean(np.abs(value_stft[selection]) ** 2) + 1e-20)
        band_deltas.append(10.0 * math.log10(value_energy / ref_energy))

    rms_ref = frame_rms(ref, sample_rate // 50, sample_rate // 100)
    rms_value = frame_rms(value, sample_rate // 50, sample_rate // 100)
    rms_count = min(len(rms_ref), len(rms_value))
    rms_ref = rms_ref[:rms_count]
    rms_value = rms_value[:rms_count]
    rmse = float(np.sqrt(np.mean(difference * difference)))
    reference_rms = float(np.sqrt(np.mean(ref * ref)))
    snr = float(20.0 * np.log10(reference_rms / max(rmse, 1e-20)))

    metrics: dict[str, float | int | bool] = {
        "reference_samples": len(reference),
        "test_samples": len(test),
        "compared_samples": len(ref),
        "finite": bool(np.all(np.isfinite(value))),
        "zero_lag_correlation": correlation,
        "best_lag_samples": lag,
        "best_lag_correlation": lag_correlation,
        "rmse": rmse,
        "mae": float(np.mean(np.abs(difference))),
        "max_abs_error": float(np.max(np.abs(difference))),
        "mean_error": float(np.mean(difference)),
        "snr_db": snr,
        "reference_rms": reference_rms,
        "test_rms": float(np.sqrt(np.mean(value * value))),
        "linear_gain": float(gain),
        "linear_offset": float(offset),
        "spectrogram_db_correlation": spectral_correlation,
        "spectrogram_db_rmse": float(np.sqrt(np.mean(spectral_delta**2))),
        "spectrogram_db_mae": float(np.mean(np.abs(spectral_delta))),
        "weighted_phase_mae_radians": weighted_phase_mae,
        "frame_rms_correlation": float(np.corrcoef(rms_ref, rms_value)[0, 1]),
        "frame_rms_rmse": float(np.sqrt(np.mean((rms_value - rms_ref) ** 2))),
        "band_energy_db_mean_abs": float(np.mean(np.abs(band_deltas))),
        "band_energy_db_max_abs": float(np.max(np.abs(band_deltas))),
        "clipped_sample_count": int(np.count_nonzero(np.abs(value) >= 0.999999)),
    }
    metrics["passes"] = bool(
        metrics["finite"]
        and len(reference) == len(test)
        and lag == QUALITY_GATES["best_lag_samples"]
        and correlation >= QUALITY_GATES["minimum_zero_lag_correlation"]
        and rmse <= QUALITY_GATES["maximum_rmse"]
        and QUALITY_GATES["minimum_linear_gain"]
        <= gain
        <= QUALITY_GATES["maximum_linear_gain"]
        and spectral_correlation
        >= QUALITY_GATES["minimum_spectrogram_db_correlation"]
    )
    return metrics


def plot_waveform(reference: np.ndarray, test: np.ndarray, sample_rate: int, path: Path, title: str) -> None:
    ref, value = aligned(reference, test)
    count = min(len(ref), sample_rate)
    timeline = np.arange(count) / sample_rate
    figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    axes[0].plot(timeline, ref[:count], label="official ONNX", linewidth=1.1)
    axes[0].plot(timeline, value[:count], label="Swift", linewidth=0.9, alpha=0.8)
    axes[0].set_title(f"{title}: waveform overlay (first second)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[1].plot(timeline, value[:count] - ref[:count], color="#d1495b", linewidth=0.9)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Swift - ONNX")
    axes[1].set_xlabel("Seconds")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_spectrogram(reference: np.ndarray, test: np.ndarray, sample_rate: int, path: Path, title: str) -> None:
    ref, value = aligned(reference, test)
    ref_spec = stft(ref.astype(np.float32), sample_rate)
    value_spec = stft(value.astype(np.float32), sample_rate)
    frames = min(ref_spec.shape[1], value_spec.shape[1])
    ref_db = librosa.amplitude_to_db(np.abs(ref_spec[:, :frames]) + 1e-10, ref=1.0)
    value_db = librosa.amplitude_to_db(np.abs(value_spec[:, :frames]) + 1e-10, ref=1.0)
    extent = [0, len(ref) / sample_rate, 0, sample_rate / 2000]
    figure, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
    for axis, data, heading, limits in [
        (axes[0], ref_db, "Official ONNX", (-100, 0)),
        (axes[1], value_db, "Swift", (-100, 0)),
        (axes[2], value_db - ref_db, "Swift - ONNX (dB)", (-6, 6)),
    ]:
        image = axis.imshow(
            data,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="magma" if heading != "Swift - ONNX (dB)" else "coolwarm",
            vmin=limits[0],
            vmax=limits[1],
        )
        axis.set_ylabel("kHz")
        axis.set_title(heading)
        figure.colorbar(image, ax=axis, pad=0.01)
    axes[-1].set_xlabel("Seconds")
    figure.suptitle(f"{title}: spectrogram fidelity")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_energy(reference: np.ndarray, test: np.ndarray, sample_rate: int, path: Path, title: str) -> None:
    ref, value = aligned(reference, test)
    frame = sample_rate // 50
    hop = sample_rate // 100
    ref_rms = frame_rms(ref, frame, hop)
    value_rms = frame_rms(value, frame, hop)
    count = min(len(ref_rms), len(value_rms))
    timeline = np.arange(count) * hop / sample_rate
    ref_db = 20 * np.log10(ref_rms[:count] + 1e-10)
    value_db = 20 * np.log10(value_rms[:count] + 1e-10)
    figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    axes[0].plot(timeline, ref_db, label="official ONNX")
    axes[0].plot(timeline, value_db, label="Swift", alpha=0.8)
    axes[0].set_ylabel("Frame RMS (dBFS)")
    axes[0].legend()
    axes[0].set_title(f"{title}: energy envelope")
    axes[1].plot(timeline, value_db - ref_db, color="#00798c")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Swift - ONNX (dB)")
    axes[1].set_xlabel("Seconds")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_reports(
    compare_dir: Path,
    benchmark_dir: Path,
    metadata: dict,
    quality: dict[str, dict],
    timings: dict[str, dict],
    live_latency: dict[str, dict] | None,
    artifact_stem: str,
    title: str,
) -> None:
    compare_payload = {"metadata": metadata, "quality": quality}
    benchmark_payload = {
        "metadata": metadata,
        "timings": timings,
        "live_latency": live_latency,
    }
    (compare_dir / f"{artifact_stem}_quality.json").write_text(
        json.dumps(compare_payload, indent=2) + "\n"
    )
    (benchmark_dir / f"{artifact_stem}_benchmark.json").write_text(
        json.dumps(benchmark_payload, indent=2) + "\n"
    )

    quality_lines = [
        f"# {title} Fidelity",
        "",
        f"Input: `{metadata['input']}`",
        f"Reference: `{metadata['onnx_model']}`",
        "",
        "| Variant | Pass | Corr | RMSE | Gain | Spec corr | Spec RMSE dB | Phase MAE rad |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in quality.items():
        quality_lines.append(
            f"| {name} | {values['passes']} | {values['zero_lag_correlation']:.8f} "
            f"| {values['rmse']:.8f} | {values['linear_gain']:.8f} "
            f"| {values['spectrogram_db_correlation']:.8f} "
            f"| {values['spectrogram_db_rmse']:.4f} "
            f"| {values['weighted_phase_mae_radians']:.6f} |"
        )
    (compare_dir / f"{artifact_stem}_quality.md").write_text("\n".join(quality_lines) + "\n")

    timing_lines = [
        f"# {title} Benchmark",
        "",
        "Times include process/model startup for Swift wall-clock measurements. ",
        "ONNX inference time is also reported independently of session creation.",
        "",
        f"Input duration: **{metadata['duration_seconds']:.3f} seconds**.",
        "RTF is runtime / audio duration; values below 1 are faster than real time.",
        "",
        "A Swift timing is valid only when the same output passes the official ONNX fidelity gate.",
        "",
        "| Variant | Quality gate | Runs | Average (s) | Best (s) | RTF | Speed (x real-time) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, values in timings.items():
        quality_pass = values.get("quality_passes", True)
        timing_lines.append(
            f"| {name} | {quality_pass} | {values['run_count']} "
            f"| {values['average_seconds']:.4f} "
            f"| {values['best_seconds']:.4f} | {values['realtime_factor']:.5f} "
            f"| {1.0 / values['realtime_factor']:.2f}x |"
        )
    if live_latency is not None:
        first_latency = next(iter(live_latency.values()))
        timing_lines.extend(
            [
                "",
                "## Real-time latency",
                "",
                f"Each backend was paced as {first_latency['total_hops']} simulated 10 ms microphone-clock hops "
                f"across {first_latency['run_count']} runs. "
                "Compute latency is the synchronous wait for each `processHop` call. "
                "Audio age includes the model's fixed delay, compute time, and queueing.",
                "",
                "| Backend | Metric | p50 | p95 | p99 | Maximum |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for values in live_latency.values():
            name = values["engine_display"]
            timing_lines.extend(
                [
                    f"| {name} | Hop compute latency "
                    f"| {values['processing_latency_p50_ms']:.3f} ms "
                    f"| {values['processing_latency_p95_ms']:.3f} ms "
                    f"| {values['processing_latency_p99_ms']:.3f} ms "
                    f"| {values['maximum_processing_latency_ms']:.3f} ms |",
                    f"| {name} | Capture-to-output audio age "
                    f"| {values['input_to_output_latency_p50_ms']:.3f} ms "
                    f"| {values['input_to_output_latency_p95_ms']:.3f} ms "
                    f"| {values['input_to_output_latency_p99_ms']:.3f} ms "
                    f"| {values['maximum_input_to_output_latency_ms']:.3f} ms |",
                ]
            )
        timing_lines.extend(["", f"Fixed model/DSP delay: **{first_latency['fixed_algorithmic_latency_ms']:.1f} ms**."])
        for values in live_latency.values():
            timing_lines.append(
                f"{values['engine_display']} deadline misses: "
                f"**{values['deadline_misses']}/{values['total_hops']} "
                f"({100.0 * values['deadline_miss_rate']:.2f}%)**; "
                f"queue-delay p95: **{values['queue_delay_p95_ms']:.3f} ms**."
            )
    (benchmark_dir / f"{artifact_stem}_benchmark.md").write_text(
        "\n".join(timing_lines) + "\n"
    )

    names = list(timings)
    averages = [timings[name]["average_seconds"] for name in names]
    figure, axis = plt.subplots(figsize=(13, 7))
    colors = [
        "#577590" if timings[name].get("quality_passes", True) else "#b91c1c"
        for name in names
    ]
    bars = axis.bar(names, averages, color=colors)
    axis.set_ylabel("Seconds (lower is faster)")
    axis.set_title(f"{title} total throughput (red = failed fidelity gate)")
    axis.tick_params(axis="x", rotation=20)
    for bar, value in zip(bars, averages):
        axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom")
    figure.tight_layout()
    figure.savefig(benchmark_dir / f"{artifact_stem}_timing.png", dpi=150)
    plt.close(figure)

    if live_latency is not None:
        percentiles = ["p50", "p95", "p99", "maximum"]
        figure, axes = plt.subplots(1, 2, figsize=(15, 6))
        positions = np.arange(len(percentiles))
        width = 0.8 / len(live_latency)
        colors = ["#00798c", "#edae49"]
        for index, values in enumerate(live_latency.values()):
            offset = (index - (len(live_latency) - 1) / 2) * width
            compute = [
                values["processing_latency_p50_ms"],
                values["processing_latency_p95_ms"],
                values["processing_latency_p99_ms"],
                values["maximum_processing_latency_ms"],
            ]
            output_age = [
                values["input_to_output_latency_p50_ms"],
                values["input_to_output_latency_p95_ms"],
                values["input_to_output_latency_p99_ms"],
                values["maximum_input_to_output_latency_ms"],
            ]
            compute_bars = axes[0].bar(
                positions + offset,
                compute,
                width,
                color=colors[index % len(colors)],
                label=values["engine_display"],
            )
            output_bars = axes[1].bar(
                positions + offset,
                output_age,
                width,
                color=colors[index % len(colors)],
                label=values["engine_display"],
            )
            axes[0].bar_label(compute_bars, fmt="%.1f", padding=2, fontsize=8)
            axes[1].bar_label(output_bars, fmt="%.1f", padding=2, fontsize=8)
        for axis in axes:
            axis.set_xticks(positions, percentiles)
            axis.margins(y=0.15)
        axes[0].axhline(10.0, color="#b91c1c", linestyle="--", label="10 ms deadline")
        axes[0].set_title("Wait for each 10 ms processHop call")
        axes[0].set_ylabel("Milliseconds")
        axes[0].legend()
        axes[1].axhline(
            first_latency["fixed_algorithmic_latency_ms"],
            color="#b91c1c",
            linestyle="--",
            label="Fixed model/DSP delay",
        )
        axes[1].set_title("Age of corresponding audio at output")
        axes[1].set_ylabel("Milliseconds (log scale)")
        axes[1].set_yscale("log")
        axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
        figure.suptitle(
            f"{title} model latency (simulated 10 ms microphone clock)",
            y=0.98,
        )
        figure.tight_layout(rect=[0, 0, 0.86, 0.88])
        figure.savefig(benchmark_dir / f"{artifact_stem}_latency.png", dpi=150)
        plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT,
        required=DEFAULT_INPUT is None,
        help="Input WAV (or set DFN_BENCHMARK_AUDIO)",
    )
    parser.add_argument("--profile", choices=sorted(MODEL_PROFILES), default="dpdfnet4")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--coreml-model-root",
        type=Path,
        help="Core ML root containing dpdfnet4 and dpdfnet8_48khz_hr folders",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=ROOT / ".build/arm64-apple-macosx/release/deepfilternet-mlx",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(VARIANTS),
        default=list(VARIANTS),
    )
    parser.add_argument("--first-run-limit", type=float, default=30.0)
    parser.add_argument(
        "--benchmark-binary",
        type=Path,
        default=ROOT / ".build/arm64-apple-macosx/release/deepfilternet-benchmark",
    )
    parser.add_argument("--live-duration", type=float, default=10.0)
    parser.add_argument("--live-runs", type=int, default=3)
    parser.add_argument(
        "--live-backends",
        nargs="+",
        choices=["mlx", "accelerate", "coreml", "coreml-fp32"],
        default=["mlx", "accelerate", "coreml", "coreml-fp32"],
    )
    parser.add_argument("--skip-live-latency", action="store_true")
    parser.add_argument(
        "--artifact-suffix",
        default="",
        help="Append a suffix to generated filenames without creating a result subdirectory",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        help="Crop or silence-pad the resampled input to an exact duration",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = MODEL_PROFILES[args.profile]
    coreml_model_root = args.coreml_model_root or args.model_root / "coreml"
    suffix = args.artifact_suffix.strip().strip("_")
    artifact_stem = str(profile["artifact_stem"])
    audio_stem = str(profile["audio_stem"])
    if suffix:
        artifact_stem = f"{artifact_stem}_{suffix}"
        audio_stem = f"{audio_stem}_{suffix}"
    compare_dir = ROOT / "outputs/compare"
    benchmark_dir = ROOT / "outputs/benchmark"
    compare_dir.mkdir(parents=True, exist_ok=True)
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    model_dir = args.model_root / "converted-mlx" / profile["model_subdir"]
    onnx_path = args.model_root / "models/onnx" / profile["onnx_name"]
    sample_rate = int(profile["sample_rate"])
    prepared_input = compare_dir / f"{audio_stem}_input_{sample_rate}hz.wav"
    audio = prepare_input(args.input, prepared_input, sample_rate)
    if args.duration_seconds is not None:
        if args.duration_seconds <= 0:
            raise SystemExit("--duration-seconds must be greater than zero")
        target_samples = int(round(args.duration_seconds * sample_rate))
        if len(audio) < target_samples:
            audio = np.pad(audio, (0, target_samples - len(audio)))
        else:
            audio = audio[:target_samples]
        sf.write(prepared_input, audio, sample_rate, subtype="FLOAT")
    duration = len(audio) / sample_rate

    onnx_started = time.perf_counter()
    reference, onnx_stats = official_onnx(audio, sample_rate, onnx_path)
    onnx_wall = time.perf_counter() - onnx_started
    reference_path = compare_dir / f"{audio_stem}_official_onnx.wav"
    sf.write(reference_path, reference, sample_rate, subtype="FLOAT")

    timings: dict[str, dict] = {
        "official_onnx": {
            "samples_seconds": [onnx_stats["inference_seconds"]],
            "run_count": 1,
            "average_seconds": onnx_stats["inference_seconds"],
            "best_seconds": onnx_stats["inference_seconds"],
            "wall_seconds": onnx_wall,
            "realtime_factor": onnx_stats["realtime_factor"],
            "mean_per_frame_ms": onnx_stats["mean_per_frame_ms"],
        }
    }
    quality: dict[str, dict] = {}

    for variant_name in args.variants:
        variant = VARIANTS[variant_name]
        output_path = compare_dir / f"{audio_stem}_{variant.name}.wav"
        samples: list[float] = []
        details: list[dict] = []
        repeat_count = max(1, args.repeats)
        for run_index in range(repeat_count):
            result = run_swift(
                args.binary,
                args.benchmark_binary,
                model_dir,
                coreml_model_root,
                prepared_input,
                output_path,
                variant,
            )
            samples.append(float(result["wall_seconds"]))
            details.append(result)
            if run_index == 0 and samples[0] > args.first_run_limit:
                break
        test, test_rate = load_mono(output_path)
        if test_rate != sample_rate:
            raise RuntimeError(f"Unexpected Swift output sample rate: {test_rate}")
        quality[variant.name] = quality_metrics(reference, test, sample_rate)
        plot_waveform(
            reference,
            test,
            sample_rate,
            compare_dir / f"{audio_stem}_{variant.name}_waveform.png",
            variant.name,
        )
        plot_spectrogram(
            reference,
            test,
            sample_rate,
            compare_dir / f"{audio_stem}_{variant.name}_spectrogram.png",
            variant.name,
        )
        plot_energy(
            reference,
            test,
            sample_rate,
            compare_dir / f"{audio_stem}_{variant.name}_energy.png",
            variant.name,
        )
        timings[variant.name] = {
            "samples_seconds": samples,
            "run_count": len(samples),
            "average_seconds": float(np.mean(samples)),
            "best_seconds": float(np.min(samples)),
            "realtime_factor": float(np.mean(samples) / duration),
            "runs": details,
        }

    live_latency = None
    if not args.skip_live_latency:
        live_latency = {
            backend: run_live_latency(
                args.benchmark_binary,
                model_dir,
                args.input,
                args.live_duration,
                args.live_runs,
                backend,
                coreml_model_root,
            )
            for backend in args.live_backends
        }

    metadata = {
        "input": str(args.input.resolve()),
        "input_sha256": sha256(args.input),
        "profile": args.profile,
        "resampled_input": str(prepared_input.resolve()),
        "resampled_input_sha256": sha256(prepared_input),
        "sample_rate": sample_rate,
        "samples": len(audio),
        "duration_seconds": duration,
        "duration_policy": (
            "crop_or_silence_pad" if args.duration_seconds is not None else "source"
        ),
        "onnx_model": str(onnx_path.resolve()),
        "onnx_sha256": sha256(onnx_path),
        "mlx_model": str((model_dir / "model.safetensors").resolve()),
        "mlx_sha256": sha256(model_dir / "model.safetensors"),
        "coreml_model_root": str(coreml_model_root.resolve()),
        "swift_binary": str(args.binary.resolve()),
        "quality_gates": QUALITY_GATES,
    }
    timings["official_onnx"]["quality_passes"] = True
    for name, values in quality.items():
        timings[name]["quality_passes"] = values["passes"]
    write_reports(
        compare_dir,
        benchmark_dir,
        metadata,
        quality,
        timings,
        live_latency,
        artifact_stem,
        str(profile["title"]),
    )
    print(
        json.dumps(
            {"quality": quality, "timings": timings, "live_latency": live_latency},
            indent=2,
        )
    )
    if not all(values["passes"] for values in quality.values()):
        raise SystemExit("One or more DPDFNet fidelity gates failed")


if __name__ == "__main__":
    main()
