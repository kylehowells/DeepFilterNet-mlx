#!/usr/bin/env python3
"""Convert official CEVA DPDFNet checkpoints to streaming Core ML models.

The exported models consume one 10 ms complex spectrum frame.  The explicit
variant exposes the recurrent state as an input/output pair and runs on older
OS versions.  The resident variant stores that state in MLState, avoiding a
large state tensor transfer on every audio hop.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


DEFAULT_MODEL_ROOT = Path(
    os.environ.get("DPDFNET_MODEL_ROOT", Path.home() / ".cache/deepfilternet/dpdfnet")
)


@dataclass(frozen=True)
class Profile:
    key: str
    title: str
    checkpoint_name: str
    onnx_name: str
    package_stem: str
    sample_rate: int
    fft_size: int
    hop_size: int
    dprnn_blocks: int
    module_name: str
    class_name: str


PROFILES = {
    "dpdfnet4": Profile(
        key="dpdfnet4",
        title="DPDFNet-4",
        checkpoint_name="dpdfnet4.pth",
        onnx_name="dpdfnet4.onnx",
        package_stem="DPDFNet4",
        sample_rate=16_000,
        fft_size=320,
        hop_size=160,
        dprnn_blocks=4,
        module_name="onnx_model.dpdfnet",
        class_name="DPDFNet",
    ),
    "dpdfnet8_48khz_hr": Profile(
        key="dpdfnet8_48khz_hr",
        title="DPDFNet-8 48 kHz HR",
        checkpoint_name="dpdfnet8_48khz_hr.pth",
        onnx_name="dpdfnet8_48khz_hr.onnx",
        package_stem="DPDFNet8-48kHz-HR",
        sample_rate=48_000,
        fft_size=960,
        hop_size=480,
        dprnn_blocks=8,
        module_name="onnx_model.dpdfnet_48khz_hr",
        class_name="DPDFNet48HR",
    ),
}


def install_static_export_forwards() -> None:
    """Replace dynamic/einops forwards with equivalent fixed one-hop forms."""
    from onnx_model import layers

    def dprnn_forward(self, inputs: Tensor, state: Tensor | None = None, offset: int = 0):
        channels = self.hidden_dim
        bins = self.inter_gru.batch_size
        intra = inputs.permute(0, 2, 3, 1).reshape(1, bins, channels)
        intra, _ = self.intra_gru(intra)
        intra = self.ln_intra(self.fc_intra(intra))
        intra = intra.reshape(1, 1, bins, channels).permute(0, 3, 1, 2)
        residual = inputs + intra

        inter = residual.permute(0, 3, 2, 1).reshape(bins, channels)
        if state is None:
            inter = self.inter_gru(inter)
            state_out = None
        else:
            inter, state_out, offset = self.inter_gru(inter, state=state, offset=offset)
        inter = self.ln_inter(self.fc_inter(inter))
        inter = inter.reshape(1, bins, 1, channels).permute(0, 3, 2, 1)
        output = residual + inter
        return output if state is None else (output, state_out, offset)

    def pointwise_forward(self, inputs: Tensor) -> Tensor:
        channels = self.in_channel
        output_channels = self.output_channel
        # DPDFNet streaming has fixed B=T=1; preserving frequency as -1 keeps
        # this valid for both 161-bin and 481-bin profiles.
        projected = self.cnn_fc(inputs.permute(0, 2, 3, 1).reshape(-1, channels))
        return projected.reshape(1, 1, -1, output_channels).permute(0, 3, 1, 2)

    def subpixel_forward(self, inputs: Tensor) -> Tensor:
        output = torch.cat([conv(inputs) for conv in self.convs], dim=1)
        output = output.reshape(
            1, self.fstride, self.out_channels, 1, -1
        ).permute(0, 2, 3, 4, 1)
        return output.reshape(1, self.out_channels, 1, -1)

    def gru_cell_forward(
        self, inputs: Tensor, state: Tensor | None = None, offset: int = 0
    ):
        hidden_size = self.units
        if state is None:
            previous = inputs.new_zeros((self.batch_size, hidden_size))
        else:
            previous = state[offset : offset + self.state_size()].reshape(
                self.batch_size, hidden_size
            )

        input_gates = F.linear(
            inputs, self.grucell.weight_ih, self.grucell.bias_ih
        )
        hidden_gates = F.linear(
            previous, self.grucell.weight_hh, self.grucell.bias_hh
        )
        reset = torch.sigmoid(
            input_gates[:, :hidden_size] + hidden_gates[:, :hidden_size]
        )
        update = torch.sigmoid(
            input_gates[:, hidden_size : 2 * hidden_size]
            + hidden_gates[:, hidden_size : 2 * hidden_size]
        )
        candidate = torch.tanh(
            input_gates[:, 2 * hidden_size : 3 * hidden_size]
            + reset * hidden_gates[:, 2 * hidden_size : 3 * hidden_size]
        )
        output = (1.0 - update) * candidate + update * previous
        if state is None:
            return output
        return output, output.reshape(-1), offset + self.state_size()

    layers.DPRNNBlock.forward = dprnn_forward
    layers.Conv2DPointWiseAsLinear.forward = pointwise_forward
    layers.SubPixelConv2D.forward = subpixel_forward
    layers.GRUCellInternalState.forward = gru_cell_forward


class ExplicitStateWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("wnorm", torch.tensor(float(model.wnorm)))
        self.register_buffer("inv_wnorm", torch.tensor(1.0 / float(model.wnorm)))

    def forward(self, spectrum: Tensor, state_in: Tensor) -> tuple[Tensor, Tensor]:
        enhanced, state_out = self.model(spectrum * self.wnorm, state_in)
        return enhanced * self.inv_wnorm, state_out


class ResidentStateWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("wnorm", torch.tensor(float(model.wnorm)))
        self.register_buffer("inv_wnorm", torch.tensor(1.0 / float(model.wnorm)))
        self.register_buffer("stream_state", model.initial_state(dtype=torch.float32))

    def forward(self, spectrum: Tensor) -> Tensor:
        enhanced, state_out = self.model(spectrum * self.wnorm, self.stream_state)
        # Core ML recognizes in-place buffer mutation as an MLState update.
        self.stream_state.add_(state_out - self.stream_state)
        return enhanced * self.inv_wnorm


def load_model(profile: Profile, checkpoint: Path, source: Path) -> nn.Module:
    sys.path.insert(0, str(source))
    install_static_export_forwards()
    module = __import__(profile.module_name, fromlist=[profile.class_name, "correct_state_dict"])
    model_class = getattr(module, profile.class_name)
    correct_state_dict = getattr(module, "correct_state_dict")
    from onnx_model.layers import convert_grouped_linear_to_einsum

    model = model_class(
        conv_kernel_inp=(3, 3),
        conv_ch=64,
        enc_gru_dim=256,
        erb_dec_gru_dim=256,
        df_dec_gru_dim=256,
        enc_lin_groups=32,
        lin_groups=16,
        upsample_conv_type="subpixel",
        group_linear_type="loop",
        point_wise_type="cnn",
        separable_first_conv=True,
        dprnn_num_blocks=profile.dprnn_blocks,
    )
    try:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(correct_state_dict(state_dict), strict=True)
    convert_grouped_linear_to_einsum(model)
    # The HR source constructs its fixed variance with an integer literal.
    # PyTorch promotes it at runtime, but Core ML correctly rejects sqrt(int32).
    if hasattr(model.erb_norm, "var0"):
        model.erb_norm.var0 = model.erb_norm.var0.to(torch.float32)
    model.eval()
    return model


def trace_wrapper(
    wrapper: nn.Module,
    examples: tuple[Tensor, ...],
    *,
    verify: bool = True,
) -> torch.jit.ScriptModule:
    with torch.inference_mode():
        traced = torch.jit.trace(wrapper.eval(), examples, strict=True, check_trace=False)
        if not verify:
            return traced
        reference = wrapper(*examples)
        actual = traced(*examples)
    reference_tuple = reference if isinstance(reference, tuple) else (reference,)
    actual_tuple = actual if isinstance(actual, tuple) else (actual,)
    maximum_error = max(
        float((expected - received).abs().max())
        for expected, received in zip(reference_tuple, actual_tuple)
    )
    if maximum_error > 1e-6:
        raise RuntimeError(f"Torch trace changed model output (max error {maximum_error})")
    return traced


def metadata(profile: Profile, model: nn.Module, state_mode: str) -> dict[str, str]:
    return {
        "com.deepfilternet.architecture": "DPDFNet",
        "com.deepfilternet.profile": profile.key,
        "com.deepfilternet.streaming": "true",
        "com.deepfilternet.state_mode": state_mode,
        "com.deepfilternet.sample_rate": str(profile.sample_rate),
        "com.deepfilternet.fft_size": str(profile.fft_size),
        "com.deepfilternet.hop_size": str(profile.hop_size),
        "com.deepfilternet.frequency_bins": str(model.freq_bins),
        "com.deepfilternet.state_size": str(model.state_size()),
        "com.deepfilternet.dprnn_blocks": str(profile.dprnn_blocks),
        "com.deepfilternet.conv_lookahead": "2",
        "com.deepfilternet.df_lookahead": str(model.df_lookahead),
    }


def decorate(coreml_model: ct.models.MLModel, profile: Profile, model: nn.Module, mode: str) -> None:
    coreml_model.author = "CEVA / DeepFilterNet-mlx"
    coreml_model.license = "See the official DPDFNet model license"
    coreml_model.short_description = (
        f"{profile.title} stateful 10 ms spectrum transition ({mode} state)"
    )
    for key, value in metadata(profile, model, mode).items():
        coreml_model.user_defined_metadata[key] = value


def convert_explicit(
    profile: Profile,
    model: nn.Module,
    spectrum: Tensor,
    state: Tensor,
    *,
    dtype: type[np.floating] = np.float16,
    precision: ct.precision = ct.precision.FLOAT16,
) -> tuple[ct.models.MLModel, ExplicitStateWrapper]:
    wrapper = ExplicitStateWrapper(model).eval()
    traced = trace_wrapper(wrapper, (spectrum, state))
    converted = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=precision,
        inputs=[
            ct.TensorType(name="spec", shape=tuple(spectrum.shape), dtype=dtype),
            ct.TensorType(name="state_in", shape=tuple(state.shape), dtype=dtype),
        ],
        outputs=[
            ct.TensorType(name="spec_e", dtype=dtype),
            ct.TensorType(name="state_out", dtype=dtype),
        ],
    )
    decorate(converted, profile, model, "explicit")
    return converted, wrapper


def convert_resident(
    profile: Profile, model: nn.Module, spectrum: Tensor, state: Tensor
) -> ct.models.MLModel:
    wrapper = ResidentStateWrapper(model).eval()
    # Tracing executes the graph and therefore advances its registered state.
    # Restore the exact official initial state before Core ML captures it.
    traced = trace_wrapper(wrapper, (spectrum,), verify=False)
    with torch.no_grad():
        traced.stream_state.copy_(state)
    converted = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        inputs=[ct.TensorType(name="spec", shape=tuple(spectrum.shape), dtype=np.float16)],
        states=[
            ct.StateType(
                wrapped_type=ct.TensorType(shape=tuple(state.shape), dtype=np.float16),
                name="stream_state",
            ),
        ],
        outputs=[ct.TensorType(name="spec_e", dtype=np.float16)],
    )
    decorate(converted, profile, model, "resident")
    return converted


def quality_metrics(reference: np.ndarray, test: np.ndarray) -> dict[str, float]:
    reference64 = reference.astype(np.float64).reshape(-1)
    test64 = test.astype(np.float64).reshape(-1)
    difference = test64 - reference64
    correlation = float(np.corrcoef(reference64, test64)[0, 1])
    reference_rms = float(np.sqrt(np.mean(reference64 * reference64)))
    rmse = float(np.sqrt(np.mean(difference * difference)))
    return {
        "correlation": correlation,
        "rmse": rmse,
        "normalized_rmse": rmse / max(reference_rms, 1e-12),
        "maximum_absolute_error": float(np.max(np.abs(difference))),
    }


def validate_models(
    explicit: ct.models.MLModel,
    explicit_fp32: ct.models.MLModel,
    resident: ct.models.MLModel,
    wrapper: ExplicitStateWrapper,
    initial_state: Tensor,
    spectrum_shape: tuple[int, ...],
    frames: int,
) -> dict:
    rng = np.random.default_rng(20260902)
    inputs = [
        rng.normal(0.0, 1.0, spectrum_shape).astype(np.float32)
        for _ in range(frames)
    ]
    torch_state = initial_state.clone()
    explicit_state = initial_state.numpy().astype(np.float16)
    resident_state = resident.make_state()
    resident_state.write_state(
        "stream_state", initial_state.numpy().astype(np.float32, copy=False)
    )
    explicit_outputs: list[np.ndarray] = []
    explicit_fp32_outputs: list[np.ndarray] = []
    resident_outputs: list[np.ndarray] = []
    reference_outputs: list[np.ndarray] = []
    explicit_times: list[float] = []
    explicit_fp32_times: list[float] = []
    resident_times: list[float] = []
    explicit_fp32_state = initial_state.numpy().astype(np.float32)

    for frame in inputs:
        with torch.inference_mode():
            output, torch_state = wrapper(torch.from_numpy(frame), torch_state)
        reference_outputs.append(output.numpy())

        started = time.perf_counter()
        prediction = explicit.predict(
            {"spec": frame.astype(np.float16), "state_in": explicit_state}
        )
        explicit_times.append(time.perf_counter() - started)
        explicit_outputs.append(np.asarray(prediction["spec_e"]))
        explicit_state = np.asarray(prediction["state_out"])

        started = time.perf_counter()
        prediction = explicit_fp32.predict(
            {"spec": frame, "state_in": explicit_fp32_state}
        )
        explicit_fp32_times.append(time.perf_counter() - started)
        explicit_fp32_outputs.append(np.asarray(prediction["spec_e"]))
        explicit_fp32_state = np.asarray(prediction["state_out"])

        started = time.perf_counter()
        prediction = resident.predict(
            {"spec": frame.astype(np.float16)}, state=resident_state
        )
        resident_times.append(time.perf_counter() - started)
        resident_outputs.append(np.asarray(prediction["spec_e"]))

    reference = np.concatenate(reference_outputs, axis=1)
    explicit_output = np.concatenate(explicit_outputs, axis=1)
    explicit_fp32_output = np.concatenate(explicit_fp32_outputs, axis=1)
    resident_output = np.concatenate(resident_outputs, axis=1)
    explicit_state_metrics = quality_metrics(torch_state.numpy(), explicit_state)
    resident_final_state = resident_state.read_state("stream_state")
    resident_state_metrics = quality_metrics(torch_state.numpy(), resident_final_state)
    result = {
        "frames": frames,
        "explicit_output": quality_metrics(reference, explicit_output),
        "explicit_state": explicit_state_metrics,
        "explicit_fp32_output": quality_metrics(reference, explicit_fp32_output),
        "explicit_fp32_state": quality_metrics(torch_state.numpy(), explicit_fp32_state),
        "resident_output": quality_metrics(reference, resident_output),
        "resident_state": resident_state_metrics,
        "explicit_warm_median_ms": float(np.median(explicit_times[2:]) * 1000.0),
        "explicit_fp32_warm_median_ms": float(
            np.median(explicit_fp32_times[2:]) * 1000.0
        ),
        "resident_warm_median_ms": float(np.median(resident_times[2:]) * 1000.0),
    }
    for mode in ("explicit_output", "explicit_fp32_output", "resident_output"):
        # Random spectra can drive the denoiser almost completely to zero, where
        # Pearson correlation is ill-conditioned. Audio-level validation applies
        # the strict correlation gate; conversion rejects material absolute error.
        if result[mode]["rmse"] > 0.002:
            raise RuntimeError(f"{mode} failed conversion quality gate: {result[mode]}")
    return result


def write_initial_state(path: Path, state: Tensor) -> None:
    state.numpy().astype("<f4", copy=False).tofile(path)


def compile_package(package: Path, output_dir: Path) -> Path:
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(package), str(output_dir)],
        check=True,
    )
    compiled = output_dir / f"{package.stem}.mlmodelc"
    if not compiled.exists():
        raise RuntimeError(f"coremlcompiler did not create {compiled}")
    return compiled


def convert_profile(args: argparse.Namespace, profile: Profile) -> None:
    checkpoint = args.checkpoint or args.model_root / "models/checkpoints" / profile.checkpoint_name
    output_dir = args.output or args.model_root / "coreml" / profile.key
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if args.force and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[build] {profile.title} from {checkpoint}")
    model = load_model(profile, checkpoint, args.source)
    spectrum = torch.randn(1, 1, model.freq_bins, 2, dtype=torch.float32)
    initial_state = model.initial_state(dtype=torch.float32)
    if tuple(spectrum.shape) != (1, 1, profile.fft_size // 2 + 1, 2):
        raise RuntimeError(f"Unexpected spectrum shape: {tuple(spectrum.shape)}")

    explicit_path = output_dir / f"{profile.package_stem}-Streaming.mlpackage"
    explicit_fp32_path = output_dir / f"{profile.package_stem}-Streaming-FP32.mlpackage"
    resident_path = output_dir / f"{profile.package_stem}-Streaming-State.mlpackage"
    started = time.perf_counter()
    explicit, wrapper = convert_explicit(profile, model, spectrum, initial_state)
    explicit.save(explicit_path)
    print(f"[saved] {explicit_path} ({time.perf_counter() - started:.1f}s)")

    started = time.perf_counter()
    explicit_fp32, _ = convert_explicit(
        profile,
        model,
        spectrum,
        initial_state,
        dtype=np.float32,
        precision=ct.precision.FLOAT32,
    )
    decorate(explicit_fp32, profile, model, "explicit-fp32")
    explicit_fp32.save(explicit_fp32_path)
    print(f"[saved] {explicit_fp32_path} ({time.perf_counter() - started:.1f}s)")

    started = time.perf_counter()
    resident = convert_resident(profile, model, spectrum, initial_state)
    resident.save(resident_path)
    print(f"[saved] {resident_path} ({time.perf_counter() - started:.1f}s)")
    if not args.skip_compile:
        print(f"[compiled] {compile_package(explicit_path, output_dir)}")
        print(f"[compiled] {compile_package(explicit_fp32_path, output_dir)}")
        print(f"[compiled] {compile_package(resident_path, output_dir)}")

    state_path = output_dir / f"{profile.package_stem}-initial-state-f32.bin"
    write_initial_state(state_path, initial_state)
    report = {
        "profile": profile.key,
        "title": profile.title,
        "sample_rate": profile.sample_rate,
        "fft_size": profile.fft_size,
        "hop_size": profile.hop_size,
        "frequency_bins": model.freq_bins,
        "state_size": model.state_size(),
        "initial_state_file": state_path.name,
        "explicit_model": explicit_path.name,
        "explicit_fp32_model": explicit_fp32_path.name,
        "resident_model": resident_path.name,
        "validation": validate_models(
            explicit,
            explicit_fp32,
            resident,
            wrapper,
            initial_state,
            tuple(spectrum.shape),
            args.validation_frames,
        ),
    }
    report_path = output_dir / "conversion-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"[saved] {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=[*PROFILES, "all"], default="all")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_MODEL_ROOT / "source",
        help="Official CEVA DPDFNet source checkout",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation-frames", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Do not generate deployable .mlmodelc directories with coremlcompiler",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None and args.profile == "all":
        raise ValueError("--checkpoint requires a single --profile")
    if args.output is not None and args.profile == "all":
        raise ValueError("--output requires a single --profile")
    profiles = PROFILES.values() if args.profile == "all" else [PROFILES[args.profile]]
    for profile in profiles:
        convert_profile(args, profile)


if __name__ == "__main__":
    main()
