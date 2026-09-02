#!/usr/bin/env python3
"""Convert official CEVA DPDFNet checkpoints to DeepFilterNet-mlx weights."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file


PROFILES = {
    "dpdfnet4": {
        "model_version": "DPDFNet4",
        "dpdfnet_profile": "16khz",
        "sample_rate": 16_000,
        "fft_size": 320,
        "hop_size": 160,
        "min_nb_erb_freqs": 1,
        "nb_erb": 32,
        "nb_df": 96,
        "dprnn_num_blocks": 4,
        "dprnn_erb_bins": 8,
        "dprnn_df_bins": 48,
        "encoder_erb_strides": [1, 2, 2, 1],
        "decoder_erb_strides": [1, 2, 2],
        "feature_type": "erb",
        "mask_type": "erb",
    },
    "dpdfnet8_48khz_hr": {
        "model_version": "DPDFNet8_48kHz_HR",
        "dpdfnet_profile": "48khz_hr",
        "sample_rate": 48_000,
        "fft_size": 960,
        "hop_size": 480,
        "min_nb_erb_freqs": 2,
        "nb_erb": 481,
        "nb_df": 96,
        "dprnn_num_blocks": 8,
        "dprnn_erb_bins": 40,
        "dprnn_df_bins": 48,
        "encoder_erb_strides": [1, 3, 2, 2],
        "decoder_erb_strides": [2, 2, 3],
        "feature_type": "magnitude_48khz_hr",
        "mask_type": "magnitude",
    },
}

GROUPED_LINEAR_RE = re.compile(r"^(.*)\.layers\.(\d+)\.(weight|bias)$")
GROUPED_CONV_RE = re.compile(r"^(.*)\.convs\.(\d+)\.(weight|bias)$")


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    return {key.removeprefix("model."): value for key, value in checkpoint.items()}


def consolidate_grouped_linears(
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    grouped: dict[tuple[str, str], list[tuple[int, torch.Tensor]]] = {}
    output: dict[str, torch.Tensor] = {}

    for key, value in state.items():
        match = GROUPED_LINEAR_RE.match(key)
        if match:
            prefix, index, kind = match.groups()
            grouped.setdefault((prefix, kind), []).append((int(index), value))
        elif "num_batches_tracked" not in key:
            output[key] = value

    for (prefix, kind), values in grouped.items():
        ordered = [value for _, value in sorted(values)]
        if kind == "weight":
            # PyTorch Linear stores [out, in]; MLX groupedLinear uses [group, in, out].
            output[f"{prefix}.weight"] = torch.stack(
                [value.transpose(0, 1).contiguous() for value in ordered]
            )
        else:
            output[f"{prefix}.bias"] = torch.cat(ordered)
    return output


def consolidate_grouped_convs(
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    grouped: dict[tuple[str, str], list[tuple[int, torch.Tensor]]] = {}
    output: dict[str, torch.Tensor] = {}

    for key, value in state.items():
        match = GROUPED_CONV_RE.match(key)
        if match and not match.group(1).startswith("erb_dec.convt"):
            prefix, index, kind = match.groups()
            grouped.setdefault((prefix, kind), []).append((int(index), value))
        else:
            output[key] = value

    for (prefix, kind), values in grouped.items():
        ordered = [value for _, value in sorted(values)]
        output[f"{prefix}.{kind}"] = torch.cat(ordered, dim=0)
    return output


def validate_profile(state: dict[str, torch.Tensor], profile: str) -> None:
    expected_blocks = PROFILES[profile]["dprnn_num_blocks"]
    block_ids = {
        int(match.group(1))
        for key in state
        if (match := re.match(r"enc\.dprnn_erb\.blocks\.(\d+)\.", key))
    }
    if block_ids != set(range(expected_blocks)):
        raise ValueError(
            f"{profile} expects DPRNN blocks 0...{expected_blocks - 1}, found {sorted(block_ids)}"
        )

    expected_bins = PROFILES[profile]["fft_size"] // 2 + 1
    erb_inv = state.get("mask.erb_inv_fb")
    if erb_inv is None or erb_inv.shape[-1] != expected_bins:
        shape = None if erb_inv is None else tuple(erb_inv.shape)
        raise ValueError(f"{profile} expected mask.erb_inv_fb ending in {expected_bins}, got {shape}")


def load_normalization_metadata(onnx_path: Path) -> dict[str, list[float]]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("--onnx requires onnxruntime") from exc
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    metadata = session.get_modelmeta().custom_metadata_map
    return {
        "magnitude_norm_init": [float(value) for value in metadata["erb_norm_init"].split(",")],
        "spec_norm_init": [float(value) for value in metadata["spec_norm_init"].split(",")],
    }


def convert(
    checkpoint: Path,
    output: Path,
    profile: str,
    onnx_path: Path | None = None,
) -> None:
    raw = load_state_dict(checkpoint)
    validate_profile(raw, profile)
    state = consolidate_grouped_convs(consolidate_grouped_linears(raw))

    config = {
        **PROFILES[profile],
        "df_order": 5,
        "df_lookahead": 2,
        "conv_lookahead": 2,
        "conv_ch": 64,
        "emb_hidden_dim": 256,
        "emb_num_layers": 2,
        "df_hidden_dim": 256,
        "df_num_layers": 2,
        "gru_groups": 1,
        "linear_groups": 16,
        "enc_linear_groups": 32,
        "group_shuffle": False,
        "enc_concat": True,
        "df_gru_skip": "groupedlinear",
        "conv_kernel": [1, 3],
        "convt_kernel": [1, 3],
        "conv_kernel_inp": [3, 3],
        "df_pathway_kernel_size_t": 5,
        "lsnr_max": 35,
        "lsnr_min": -15,
        "decoder_upsample_type": "subpixel",
        "source_checkpoint": checkpoint.name,
        "source_repository": "https://github.com/ceva-ip/DPDFNet",
    }
    if onnx_path is not None:
        config.update(load_normalization_metadata(onnx_path))

    output.mkdir(parents=True, exist_ok=True)
    arrays = {
        key: value.detach().cpu().numpy().astype(np.float32, copy=False)
        for key, value in state.items()
    }
    save_file(arrays, output / "model.safetensors")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    params = sum(int(value.numel()) for value in state.values())
    print(f"Converted {profile}: {len(state)} tensors, {params:,} values")
    print(f"Wrote {output / 'model.safetensors'}")
    print(f"Wrote {output / 'config.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--onnx",
        type=Path,
        help="Official ONNX model used to preserve profile normalization state",
    )
    args = parser.parse_args()
    convert(args.checkpoint, args.output, args.profile, args.onnx)


if __name__ == "__main__":
    main()
