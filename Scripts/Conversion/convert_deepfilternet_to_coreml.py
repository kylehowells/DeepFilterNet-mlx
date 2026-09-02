#!/usr/bin/env python3
"""Export DeepFilterNet3 as a true stateful, one-hop Core ML model.

The exported graph advances each recurrent layer exactly once. Temporal
convolution context is supplied as fixed rolling feature buffers; GRU state is
explicit input/output so the Swift runtime can preserve it across 10 ms calls.
STFT, normalization, lookahead alignment, mask application, deep filtering,
and overlap-add remain in Swift.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from torch import Tensor, nn


class StreamingDeepFilterNet3(nn.Module):
    """One DeepFilterNet3 frame with explicit recurrent state."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.enc = model.enc
        self.erb_dec = model.erb_dec
        self.df_dec = model.df_dec
        self.df_out_transform = model.df_out_transform
        self.lsnr_scale = model.enc.lsnr_scale
        self.lsnr_offset = model.enc.lsnr_offset

    def forward(
        self,
        feat_erb_buf: Tensor,
        feat_spec_buf: Tensor,
        h_enc_in: Tensor,
        h_erb_in: Tensor,
        h_df_in: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        # Encoder convolutions run over bounded causal history. Only the latest
        # frame advances the recurrent layers.
        e0_all = self.enc.erb_conv0(feat_erb_buf)
        e1_all = self.enc.erb_conv1(e0_all)
        e2_all = self.enc.erb_conv2(e1_all)
        e3_all = self.enc.erb_conv3(e2_all)
        c0_all = self.enc.df_conv0(feat_spec_buf)
        c1_all = self.enc.df_conv1(c0_all)

        batch = feat_erb_buf.shape[0]
        e0 = e0_all[:, :, -1:, :]
        e1 = e1_all[:, :, -1:, :]
        e2 = e2_all[:, :, -1:, :]
        e3 = e3_all[:, :, -1:, :]
        c0 = c0_all[:, :, -1:, :]
        c1 = c1_all[:, :, -1:, :]

        cemb = c1.permute(0, 2, 3, 1).reshape(batch, 1, -1)
        cemb = self.enc.df_fc_emb(cemb)
        emb = e3.permute(0, 2, 3, 1).reshape(batch, 1, -1)
        emb = self.enc.combine(emb, cemb)
        emb, h_enc_out = self.enc.emb_gru(emb, h_enc_in)
        lsnr = self.enc.lsnr_fc(emb) * self.lsnr_scale + self.lsnr_offset

        # ERB decoder.
        erb_emb, h_erb_out = self.erb_dec.emb_gru(emb, h_erb_in)
        f8 = e3.shape[3]
        erb_emb = erb_emb.reshape(batch, 1, f8, -1).permute(0, 3, 1, 2)
        d3 = self.erb_dec.convt3(self.erb_dec.conv3p(e3) + erb_emb)
        d2 = self.erb_dec.convt2(self.erb_dec.conv2p(e2) + d3)
        d1 = self.erb_dec.convt1(self.erb_dec.conv1p(e1) + d2)
        erb_mask = self.erb_dec.conv0_out(self.erb_dec.conv0p(e0) + d1)

        # df_convp consumes five causal c0 frames from the same fixed history,
        # while the DF recurrent stack advances only once.
        df_emb, h_df_out = self.df_dec.df_gru(emb, h_df_in)
        if self.df_dec.df_skip is not None:
            df_emb = df_emb + self.df_dec.df_skip(emb)
        c0p = self.df_dec.df_convp(c0_all)[:, :, -1:, :]
        c0p = c0p.permute(0, 2, 3, 1)
        coefs = self.df_dec.df_out(df_emb)
        coefs = coefs.reshape(
            batch, 1, self.df_dec.df_bins, self.df_dec.df_out_ch
        ) + c0p
        df_coefs = self.df_out_transform(coefs)

        return erb_mask, df_coefs, lsnr, h_enc_out, h_erb_out, h_df_out


def load_model(model_dir: Path) -> nn.Module:
    try:
        from df.enhance import init_df
    except ImportError as exc:
        raise RuntimeError(
            "DeepFilterNet's Python package is required. Install the upstream "
            "project or add its DeepFilterNet directory to PYTHONPATH."
        ) from exc

    result = init_df(
        str(model_dir),
        log_level="ERROR",
        log_file=None,
        config_allow_defaults=True,
        epoch="best",
    )
    model = result[0]
    model.eval()
    return model.cpu()


def validate_coreml(
    torch_model: StreamingDeepFilterNet3,
    coreml_model: ct.models.MLModel,
    history_frames: int,
) -> None:
    """Check several nonzero recurrent transitions before accepting an export."""
    rng = np.random.default_rng(4)
    states = [
        np.zeros((1, 1, 256), dtype=np.float32),
        np.zeros((2, 1, 256), dtype=np.float32),
        np.zeros((2, 1, 256), dtype=np.float32),
    ]
    names = ("erb_mask", "df_coefs", "lsnr", "h_enc_out", "h_erb_out", "h_df_out")
    worst_mae = {name: 0.0 for name in names}
    worst_correlation = {name: 1.0 for name in names if name != "lsnr"}

    for _ in range(5):
        erb = (rng.standard_normal((1, 1, history_frames, 32)) * 0.25).astype(np.float32)
        spec = (rng.standard_normal((1, 2, history_frames, 96)) * 0.5).astype(np.float32)
        with torch.inference_mode():
            expected = torch_model(
                torch.from_numpy(erb),
                torch.from_numpy(spec),
                *(torch.from_numpy(state) for state in states),
            )
        actual = coreml_model.predict(
            {
                "feat_erb_buf": erb.astype(np.float16),
                "feat_spec_buf": spec.astype(np.float16),
                "h_enc_in": states[0].astype(np.float16),
                "h_erb_in": states[1].astype(np.float16),
                "h_df_in": states[2].astype(np.float16),
            }
        )
        for name, reference in zip(names, expected):
            reference_array = reference.detach().numpy()
            converted_array = np.asarray(actual[name], dtype=np.float32)
            mae = float(np.mean(np.abs(reference_array - converted_array)))
            worst_mae[name] = max(worst_mae[name], mae)
            if name != "lsnr":
                correlation = float(
                    np.corrcoef(reference_array.ravel(), converted_array.ravel())[0, 1]
                )
                worst_correlation[name] = min(worst_correlation[name], correlation)
        states = [np.asarray(actual[name], dtype=np.float32) for name in names[3:]]

    if worst_mae["lsnr"] > 0.25:
        raise RuntimeError(f"Core ML lsnr parity failed: MAE {worst_mae['lsnr']:.6f}")
    for name in names:
        if name != "lsnr" and (
            worst_mae[name] > 0.01 or worst_correlation[name] < 0.995
        ):
            raise RuntimeError(
                f"Core ML parity failed for {name}: MAE {worst_mae[name]:.6f}, "
                f"correlation {worst_correlation[name]:.6f}"
            )
    print("Validated five nonzero recurrent Core ML transitions against PyTorch")
    for name in names:
        suffix = (
            ""
            if name == "lsnr"
            else f", correlation >= {worst_correlation[name]:.6f}"
        )
        print(f"  {name}: MAE <= {worst_mae[name]:.6f}{suffix}")


def convert(model_dir: Path, output: Path, history_frames: int) -> None:
    model = StreamingDeepFilterNet3(load_model(model_dir)).eval()
    example = (
        torch.zeros(1, 1, history_frames, 32),
        torch.zeros(1, 2, history_frames, 96),
        torch.zeros(1, 1, 256),
        torch.zeros(2, 1, 256),
        torch.zeros(2, 1, 256),
    )

    with torch.inference_mode():
        traced = torch.jit.trace(model, example, strict=True)
        expected = model(*example)
        actual = traced(*example)
        for name, lhs, rhs in zip(
            ("erb_mask", "df_coefs", "lsnr", "h_enc", "h_erb", "h_df"),
            expected,
            actual,
        ):
            if not torch.allclose(lhs, rhs, atol=1e-6, rtol=1e-5):
                raise RuntimeError(f"TorchScript trace mismatch for {name}")

    fp16 = np.float16
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=ct.precision.FLOAT16,
        inputs=[
            ct.TensorType("feat_erb_buf", shape=(1, 1, history_frames, 32), dtype=fp16),
            ct.TensorType("feat_spec_buf", shape=(1, 2, history_frames, 96), dtype=fp16),
            ct.TensorType("h_enc_in", shape=(1, 1, 256), dtype=fp16),
            ct.TensorType("h_erb_in", shape=(2, 1, 256), dtype=fp16),
            ct.TensorType("h_df_in", shape=(2, 1, 256), dtype=fp16),
        ],
        outputs=[
            ct.TensorType(name="erb_mask", dtype=fp16),
            ct.TensorType(name="df_coefs", dtype=fp16),
            ct.TensorType(name="lsnr", dtype=fp16),
            ct.TensorType(name="h_enc_out", dtype=fp16),
            ct.TensorType(name="h_erb_out", dtype=fp16),
            ct.TensorType(name="h_df_out", dtype=fp16),
        ],
    )
    mlmodel.author = "DeepFilterNet-mlx"
    mlmodel.short_description = (
        "DeepFilterNet3 10 ms state transition with explicit recurrent state"
    )
    mlmodel.user_defined_metadata["com.deepfilternet.streaming"] = "true"
    mlmodel.user_defined_metadata["com.deepfilternet.history_frames"] = str(
        history_frames
    )

    validate_coreml(model, mlmodel, history_frames)

    output.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output))
    print(f"Saved stateful per-hop Core ML model to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Upstream DeepFilterNet3 directory containing config.ini and checkpoints/",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .mlpackage",
    )
    parser.add_argument(
        "--history-frames",
        type=int,
        default=10,
        help="Fixed causal convolution context (default: 10)",
    )
    args = parser.parse_args()
    if args.history_frames < 5:
        parser.error("--history-frames must be at least 5")
    convert(args.model_dir, args.output, args.history_frames)


if __name__ == "__main__":
    main()
