import Foundation
import MLX
import MLXFast

public struct DeepFilterNetPerformanceConfig: Sendable {
    public var enableMetalFusedMaskMultiply: Bool
    public var enableMetalFusedErbInvMaskApply: Bool
    public var enableMetalFusedStreamingDeepFilter: Bool
    public var enableMetalFusedOfflineDeepFilter: Bool
    public var enableMetalFusedGRUGates: Bool
    public var enableMetalFusedDPDFDPRNN: Bool
    public var enableAccelerateGRU: Bool
    public var preferCompiledGraphs: Bool
    public var ensureKernelContiguousInputs: Bool
    public var kernelThreadGroupSize: Int

    public init(
        enableMetalFusedMaskMultiply: Bool = true,
        enableMetalFusedErbInvMaskApply: Bool = true,
        enableMetalFusedStreamingDeepFilter: Bool = true,
        enableMetalFusedOfflineDeepFilter: Bool = true,
        enableMetalFusedGRUGates: Bool = true,
        enableMetalFusedDPDFDPRNN: Bool = true,
        enableAccelerateGRU: Bool = true,
        preferCompiledGraphs: Bool = false,
        ensureKernelContiguousInputs: Bool = true,
        kernelThreadGroupSize: Int = 256
    ) {
        self.enableMetalFusedMaskMultiply = enableMetalFusedMaskMultiply
        self.enableMetalFusedErbInvMaskApply = enableMetalFusedErbInvMaskApply
        self.enableMetalFusedStreamingDeepFilter = enableMetalFusedStreamingDeepFilter
        self.enableMetalFusedOfflineDeepFilter = enableMetalFusedOfflineDeepFilter
        self.enableMetalFusedGRUGates = enableMetalFusedGRUGates
        self.enableMetalFusedDPDFDPRNN = enableMetalFusedDPDFDPRNN
        self.enableAccelerateGRU = enableAccelerateGRU
        self.preferCompiledGraphs = preferCompiledGraphs
        self.ensureKernelContiguousInputs = ensureKernelContiguousInputs
        self.kernelThreadGroupSize = max(32, kernelThreadGroupSize)
    }

    public static let throughput = DeepFilterNetPerformanceConfig(
        enableMetalFusedMaskMultiply: true,
        enableMetalFusedErbInvMaskApply: true,
        enableMetalFusedStreamingDeepFilter: true,
        enableMetalFusedOfflineDeepFilter: true,
        enableMetalFusedGRUGates: true,
        enableMetalFusedDPDFDPRNN: true,
        enableAccelerateGRU: true,
        preferCompiledGraphs: true,
        ensureKernelContiguousInputs: true,
        kernelThreadGroupSize: 256
    )

    public static let safe = DeepFilterNetPerformanceConfig(
        enableMetalFusedMaskMultiply: false,
        enableMetalFusedErbInvMaskApply: false,
        enableMetalFusedStreamingDeepFilter: false,
        enableMetalFusedOfflineDeepFilter: false,
        enableMetalFusedGRUGates: false,
        enableMetalFusedDPDFDPRNN: false,
        enableAccelerateGRU: false,
        preferCompiledGraphs: false,
        ensureKernelContiguousInputs: true,
        kernelThreadGroupSize: 128
    )
}

final class DeepFilterNetKernelFusion: @unchecked Sendable {
    static let shared = DeepFilterNetKernelFusion()

    private let maskMultiplyKernelF32: MLXFast.MLXFastKernel
    private let maskMultiplyKernelF16: MLXFast.MLXFastKernel
    private let maskErbInvApplyKernelF32: MLXFast.MLXFastKernel
    private let maskErbInvApplyKernelF16: MLXFast.MLXFastKernel
    private let deepFilterFrameKernelF32: MLXFast.MLXFastKernel
    private let deepFilterFrameKernelF16: MLXFast.MLXFastKernel
    private let deepFilterFramePackedKernelF32: MLXFast.MLXFastKernel
    private let deepFilterFramePackedKernelF16: MLXFast.MLXFastKernel
    private let deepFilterOfflineKernelF32: MLXFast.MLXFastKernel
    private let deepFilterOfflineKernelF16: MLXFast.MLXFastKernel
    private let gruGateKernelF32: MLXFast.MLXFastKernel
    private let gruGateKernelF16: MLXFast.MLXFastKernel
    private let dpdfDPRNNBlockKernelF32: MLXFast.MLXFastKernel
    private let dpdfDPRNNStackKernelF32: MLXFast.MLXFastKernel
    private let dpdfDPRNNStackKernelF16Weights: MLXFast.MLXFastKernel
    private let dpdfDPRNNPairKernelF32: MLXFast.MLXFastKernel
    private let dpdfDPRNNPairKernelF16Weights: MLXFast.MLXFastKernel
    private let dpdfDPRNNPairNHWCKernelF32: MLXFast.MLXFastKernel
    private let dpdfDPRNNPairNHWCKernelF16Weights: MLXFast.MLXFastKernel
    private let dpdfDPRNNPairNHWCKernelF16: MLXFast.MLXFastKernel

    private init() {
        maskMultiplyKernelF32 = MLXFast.metalKernel(
            name: "dfn_mask_multiply_f32",
            inputNames: ["spec", "gains"],
            outputNames: ["out"],
            source: """
                uint idx = thread_position_in_grid.x;
                uint total = spec_shape[0] * spec_shape[1] * spec_shape[2] * spec_shape[3] * spec_shape[4];
                if (idx >= total) return;

                uint gainIdx = idx >> 1;
                out[idx] = spec[idx] * gains[gainIdx];
            """,
            ensureRowContiguous: true
        )

        maskMultiplyKernelF16 = MLXFast.metalKernel(
            name: "dfn_mask_multiply_f16",
            inputNames: ["spec", "gains"],
            outputNames: ["out"],
            source: """
                uint idx = thread_position_in_grid.x;
                uint total = spec_shape[0] * spec_shape[1] * spec_shape[2] * spec_shape[3] * spec_shape[4];
                if (idx >= total) return;

                uint gainIdx = idx >> 1;
                out[idx] = spec[idx] * gains[gainIdx];
            """,
            ensureRowContiguous: true
        )

        maskErbInvApplyKernelF32 = MLXFast.metalKernel(
            name: "dfn_mask_erbinv_apply_f32",
            inputNames: ["spec", "mask", "erbInvFB"],
            outputNames: ["out"],
            source: """
                uint idx = thread_position_in_grid.x;
                uint B = spec_shape[0];
                uint T = spec_shape[2];
                uint F = spec_shape[3];
                uint C = spec_shape[4];
                if (C != 2) return;
                uint total = B * T * F * C;
                if (idx >= total) return;

                uint i = idx;
                uint c = i % C; i /= C;
                uint f = i % F; i /= F;
                uint t = i % T; i /= T;
                uint b = i;

                uint E = mask_shape[3];
                float gain = 0.0f;
                for (uint e = 0; e < E; ++e) {
                    uint maskIdx = (((b * T + t) * E) + e);
                    uint fbIdx = e * F + f;
                    gain += mask[maskIdx] * erbInvFB[fbIdx];
                }

                uint specIdx = ((((b * T + t) * F + f) * C) + c);
                out[specIdx] = spec[specIdx] * gain;
            """,
            ensureRowContiguous: true
        )

        maskErbInvApplyKernelF16 = MLXFast.metalKernel(
            name: "dfn_mask_erbinv_apply_f16",
            inputNames: ["spec", "mask", "erbInvFB"],
            outputNames: ["out"],
            source: """
                uint idx = thread_position_in_grid.x;
                uint B = spec_shape[0];
                uint T = spec_shape[2];
                uint F = spec_shape[3];
                uint C = spec_shape[4];
                if (C != 2) return;
                uint total = B * T * F * C;
                if (idx >= total) return;

                uint i = idx;
                uint c = i % C; i /= C;
                uint f = i % F; i /= F;
                uint t = i % T; i /= T;
                uint b = i;

                uint E = mask_shape[3];
                float gain = 0.0f;
                for (uint e = 0; e < E; ++e) {
                    uint maskIdx = (((b * T + t) * E) + e);
                    uint fbIdx = e * F + f;
                    gain += (float)mask[maskIdx] * (float)erbInvFB[fbIdx];
                }

                uint specIdx = ((((b * T + t) * F + f) * C) + c);
                out[specIdx] = (float)spec[specIdx] * gain;
            """,
            ensureRowContiguous: true
        )

        deepFilterFrameKernelF32 = MLXFast.metalKernel(
            name: "dfn_stream_df_frame_f32",
            inputNames: ["specLow", "coefs"],
            outputNames: ["out"],
            source: """
                uint f = thread_position_in_grid.x;
                uint c = thread_position_in_grid.y;

                uint order = specLow_shape[0];
                uint bins = specLow_shape[1];
                if (f >= bins || c > 1) return;

                float outR = 0.0f;
                float outI = 0.0f;

                for (uint k = 0; k < order; ++k) {
                    uint base = (k * bins + f) * 2;
                    float sr = specLow[base + 0];
                    float si = specLow[base + 1];
                    float cr = coefs[base + 0];
                    float ci = coefs[base + 1];
                    outR += sr * cr - si * ci;
                    outI += sr * ci + si * cr;
                }

                uint outBase = f * 2;
                out[outBase + 0] = outR;
                out[outBase + 1] = outI;
            """,
            ensureRowContiguous: true
        )

        deepFilterFrameKernelF16 = MLXFast.metalKernel(
            name: "dfn_stream_df_frame_f16",
            inputNames: ["specLow", "coefs"],
            outputNames: ["out"],
            source: """
                uint f = thread_position_in_grid.x;
                uint c = thread_position_in_grid.y;

                uint order = specLow_shape[0];
                uint bins = specLow_shape[1];
                if (f >= bins || c > 1) return;

                float outR = 0.0f;
                float outI = 0.0f;

                for (uint k = 0; k < order; ++k) {
                    uint base = (k * bins + f) * 2;
                    float sr = (float)specLow[base + 0];
                    float si = (float)specLow[base + 1];
                    float cr = (float)coefs[base + 0];
                    float ci = (float)coefs[base + 1];
                    outR += sr * cr - si * ci;
                    outI += sr * ci + si * cr;
                }

                uint outBase = f * 2;
                out[outBase + 0] = outR;
                out[outBase + 1] = outI;
            """,
            ensureRowContiguous: true
        )

        deepFilterFramePackedKernelF32 = MLXFast.metalKernel(
            name: "dfn_stream_df_frame_packed_f32",
            inputNames: ["specLow", "coefsPacked"],
            outputNames: ["out"],
            source: """
                uint f = thread_position_in_grid.x;
                uint order = specLow_shape[0];
                uint bins = specLow_shape[1];
                if (f >= bins) return;

                float outR = 0.0f;
                float outI = 0.0f;
                uint coefBase = f * (order * 2);

                for (uint k = 0; k < order; ++k) {
                    uint sBase = (k * bins + f) * 2;
                    uint cBase = coefBase + (k * 2);
                    float sr = specLow[sBase + 0];
                    float si = specLow[sBase + 1];
                    float cr = coefsPacked[cBase + 0];
                    float ci = coefsPacked[cBase + 1];
                    outR += sr * cr - si * ci;
                    outI += sr * ci + si * cr;
                }

                uint outBase = f * 2;
                out[outBase + 0] = outR;
                out[outBase + 1] = outI;
            """,
            ensureRowContiguous: true
        )

        deepFilterFramePackedKernelF16 = MLXFast.metalKernel(
            name: "dfn_stream_df_frame_packed_f16",
            inputNames: ["specLow", "coefsPacked"],
            outputNames: ["out"],
            source: """
                uint f = thread_position_in_grid.x;
                uint order = specLow_shape[0];
                uint bins = specLow_shape[1];
                if (f >= bins) return;

                float outR = 0.0f;
                float outI = 0.0f;
                uint coefBase = f * (order * 2);

                for (uint k = 0; k < order; ++k) {
                    uint sBase = (k * bins + f) * 2;
                    uint cBase = coefBase + (k * 2);
                    float sr = (float)specLow[sBase + 0];
                    float si = (float)specLow[sBase + 1];
                    float cr = (float)coefsPacked[cBase + 0];
                    float ci = (float)coefsPacked[cBase + 1];
                    outR += sr * cr - si * ci;
                    outI += sr * ci + si * cr;
                }

                uint outBase = f * 2;
                out[outBase + 0] = outR;
                out[outBase + 1] = outI;
            """,
            ensureRowContiguous: true
        )

        deepFilterOfflineKernelF32 = MLXFast.metalKernel(
            name: "dfn_offline_df_f32",
            inputNames: ["specLow", "coefs", "padLeft"],
            outputNames: ["out"],
            source: """
                uint f = thread_position_in_grid.x;
                uint t = thread_position_in_grid.y;
                uint b = thread_position_in_grid.z;

                uint B = specLow_shape[0];
                uint T = specLow_shape[1];
                uint F = specLow_shape[2];
                uint K = coefs_shape[1];
                if (b >= B || t >= T || f >= F) return;

                int pad_left = (int)padLeft;
                float outR = 0.0f;
                float outI = 0.0f;

                for (uint k = 0; k < K; ++k) {
                    int srcT = int(t) + int(k) - pad_left;
                    if (srcT < 0 || srcT >= int(T)) continue;

                    uint sBase = (((b * T + uint(srcT)) * F + f) * 2);
                    uint cBase = ((((b * K + k) * T + t) * F + f) * 2);

                    float sr = specLow[sBase + 0];
                    float si = specLow[sBase + 1];
                    float cr = coefs[cBase + 0];
                    float ci = coefs[cBase + 1];

                    outR += sr * cr - si * ci;
                    outI += sr * ci + si * cr;
                }

                uint oBase = (((b * T + t) * F + f) * 2);
                out[oBase + 0] = outR;
                out[oBase + 1] = outI;
            """,
            ensureRowContiguous: true
        )

        deepFilterOfflineKernelF16 = MLXFast.metalKernel(
            name: "dfn_offline_df_f16",
            inputNames: ["specLow", "coefs", "padLeft"],
            outputNames: ["out"],
            source: """
                uint f = thread_position_in_grid.x;
                uint t = thread_position_in_grid.y;
                uint b = thread_position_in_grid.z;

                uint B = specLow_shape[0];
                uint T = specLow_shape[1];
                uint F = specLow_shape[2];
                uint K = coefs_shape[1];
                if (b >= B || t >= T || f >= F) return;

                int pad_left = (int)padLeft;
                float outR = 0.0f;
                float outI = 0.0f;

                for (uint k = 0; k < K; ++k) {
                    int srcT = int(t) + int(k) - pad_left;
                    if (srcT < 0 || srcT >= int(T)) continue;

                    uint sBase = (((b * T + uint(srcT)) * F + f) * 2);
                    uint cBase = ((((b * K + k) * T + t) * F + f) * 2);

                    float sr = (float)specLow[sBase + 0];
                    float si = (float)specLow[sBase + 1];
                    float cr = (float)coefs[cBase + 0];
                    float ci = (float)coefs[cBase + 1];

                    outR += sr * cr - si * ci;
                    outI += sr * ci + si * cr;
                }

                uint oBase = (((b * T + t) * F + f) * 2);
                out[oBase + 0] = outR;
                out[oBase + 1] = outI;
            """,
            ensureRowContiguous: true
        )

        gruGateKernelF32 = MLXFast.metalKernel(
            name: "dfn_gru_gate_step_f32",
            inputNames: ["gx", "gh", "prev"],
            outputNames: ["out"],
            source: """
                uint idx = thread_position_in_grid.x;
                uint bsz = prev_shape[0];
                uint hidden = prev_shape[1];
                uint total = bsz * hidden;
                if (idx >= total) return;

                uint b = idx / hidden;
                uint h = idx - b * hidden;
                uint base3 = b * hidden * 3;

                float xr = gx[base3 + h];
                float xz = gx[base3 + hidden + h];
                float xn = gx[base3 + 2 * hidden + h];
                float hr = gh[base3 + h];
                float hz = gh[base3 + hidden + h];
                float hn = gh[base3 + 2 * hidden + h];
                float prevh = prev[idx];

                float r = 1.0f / (1.0f + exp(-(xr + hr)));
                float z = 1.0f / (1.0f + exp(-(xz + hz)));
                float n = tanh(xn + r * hn);
                out[idx] = (1.0f - z) * n + z * prevh;
            """,
            ensureRowContiguous: true
        )

        gruGateKernelF16 = MLXFast.metalKernel(
            name: "dfn_gru_gate_step_f16",
            inputNames: ["gx", "gh", "prev"],
            outputNames: ["out"],
            source: """
                uint idx = thread_position_in_grid.x;
                uint bsz = prev_shape[0];
                uint hidden = prev_shape[1];
                uint total = bsz * hidden;
                if (idx >= total) return;

                uint b = idx / hidden;
                uint h = idx - b * hidden;
                uint base3 = b * hidden * 3;

                float xr = (float)gx[base3 + h];
                float xz = (float)gx[base3 + hidden + h];
                float xn = (float)gx[base3 + 2 * hidden + h];
                float hr = (float)gh[base3 + h];
                float hz = (float)gh[base3 + hidden + h];
                float hn = (float)gh[base3 + 2 * hidden + h];
                float prevh = (float)prev[idx];

                float r = 1.0f / (1.0f + exp(-(xr + hr)));
                float z = 1.0f / (1.0f + exp(-(xz + hz)));
                float n = tanh(xn + r * hn);
                out[idx] = (1.0f - z) * n + z * prevh;
            """,
            ensureRowContiguous: true
        )


        dpdfDPRNNBlockKernelF32 = MLXFast.metalKernel(
            name: "dfn_dpdf_dprnn_block_f32",
            inputNames: [
                "x",
                "fwih", "fwhh", "fbih", "fbhh",
                "rwih", "rwhh", "rbih", "rbhh",
                "ifc", "ifcb", "ilnw", "ilnb",
                "prev",
                "twih", "twhh", "tbih", "tbhh",
                "tfc", "tfcb", "tlnw", "tlnb",
            ],
            outputNames: ["out", "next"],
            source: """
                uint tid = thread_position_in_threadgroup.x;
                uint channels = x_shape[1];
                uint bins = x_shape[3];
                uint lane = tid & 3;
                uint channel = tid >> 2;
                if (tid >= 256 || channels != 64 || bins > 48) return;

                constexpr uint H = 64;
                constexpr uint G = 192;
                constexpr uint BI = 128;
                threadgroup float hf[H];
                threadgroup float hr[H];
                threadgroup float hi[H];
                threadgroup float tmp[H];
                threadgroup float lnMean;
                threadgroup float lnInvStd;
                threadgroup float seq[48 * BI];

                if (lane == 0) {
                    hf[channel] = 0.0f;
                    hr[channel] = 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Four adjacent SIMD lanes cooperate on each hidden channel.
                for (uint iteration = 0; iteration < bins; ++iteration) {
                    uint fs = iteration;
                    uint rs = bins - 1 - iteration;
                    float fgx0 = 0.0f, fgx1 = 0.0f, fgx2 = 0.0f;
                    float fgh0 = 0.0f, fgh1 = 0.0f, fgh2 = 0.0f;
                    float rgx0 = 0.0f, rgx1 = 0.0f, rgx2 = 0.0f;
                    float rgh0 = 0.0f, rgh1 = 0.0f, rgh2 = 0.0f;
                    for (uint k = lane; k < H; k += 4) {
                        float fxi = x[k * bins + fs];
                        float rxi = x[k * bins + rs];
                        uint w = k * G + channel;
                        fgx0 += fxi * fwih[w];
                        fgx1 += fxi * fwih[w + H];
                        fgx2 += fxi * fwih[w + 2 * H];
                        fgh0 += hf[k] * fwhh[w];
                        fgh1 += hf[k] * fwhh[w + H];
                        fgh2 += hf[k] * fwhh[w + 2 * H];
                        rgx0 += rxi * rwih[w];
                        rgx1 += rxi * rwih[w + H];
                        rgx2 += rxi * rwih[w + 2 * H];
                        rgh0 += hr[k] * rwhh[w];
                        rgh1 += hr[k] * rwhh[w + H];
                        rgh2 += hr[k] * rwhh[w + 2 * H];
                    }
                    fgx0 += simd_shuffle_down(fgx0, 2); fgx0 += simd_shuffle_down(fgx0, 1);
                    fgx1 += simd_shuffle_down(fgx1, 2); fgx1 += simd_shuffle_down(fgx1, 1);
                    fgx2 += simd_shuffle_down(fgx2, 2); fgx2 += simd_shuffle_down(fgx2, 1);
                    fgh0 += simd_shuffle_down(fgh0, 2); fgh0 += simd_shuffle_down(fgh0, 1);
                    fgh1 += simd_shuffle_down(fgh1, 2); fgh1 += simd_shuffle_down(fgh1, 1);
                    fgh2 += simd_shuffle_down(fgh2, 2); fgh2 += simd_shuffle_down(fgh2, 1);
                    rgx0 += simd_shuffle_down(rgx0, 2); rgx0 += simd_shuffle_down(rgx0, 1);
                    rgx1 += simd_shuffle_down(rgx1, 2); rgx1 += simd_shuffle_down(rgx1, 1);
                    rgx2 += simd_shuffle_down(rgx2, 2); rgx2 += simd_shuffle_down(rgx2, 1);
                    rgh0 += simd_shuffle_down(rgh0, 2); rgh0 += simd_shuffle_down(rgh0, 1);
                    rgh1 += simd_shuffle_down(rgh1, 2); rgh1 += simd_shuffle_down(rgh1, 1);
                    rgh2 += simd_shuffle_down(rgh2, 2); rgh2 += simd_shuffle_down(rgh2, 1);
                    float fh = 0.0f, rh = 0.0f;
                    if (lane == 0) {
                        float fr = 1.0f / (1.0f + exp(-(
                            fgx0 + fbih[channel] + fgh0 + fbhh[channel])));
                        float fz = 1.0f / (1.0f + exp(-(
                            fgx1 + fbih[H + channel] + fgh1 + fbhh[H + channel])));
                        float fn = tanh(fgx2 + fbih[2 * H + channel]
                            + fr * (fgh2 + fbhh[2 * H + channel]));
                        fh = (1.0f - fz) * fn + fz * hf[channel];
                        float rr = 1.0f / (1.0f + exp(-(
                            rgx0 + rbih[channel] + rgh0 + rbhh[channel])));
                        float rz = 1.0f / (1.0f + exp(-(
                            rgx1 + rbih[H + channel] + rgh1 + rbhh[H + channel])));
                        float rn = tanh(rgx2 + rbih[2 * H + channel]
                            + rr * (rgh2 + rbhh[2 * H + channel]));
                        rh = (1.0f - rz) * rn + rz * hr[channel];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lane == 0) {
                        hf[channel] = fh;
                        hr[channel] = rh;
                        seq[fs * BI + channel] = fh;
                        seq[rs * BI + H + channel] = rh;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Intra projection, layer norm and residual. Processed bins can
                // reuse the first half of their sequence scratch row.
                for (uint bin = 0; bin < bins; ++bin) {
                    float value = 0.0f;
                    uint row = bin * BI;
                    uint weight = channel * BI;
                    for (uint k = lane; k < BI; k += 4) {
                        value += seq[row + k] * ifc[weight + k];
                    }
                    value += simd_shuffle_down(value, 2);
                    value += simd_shuffle_down(value, 1);
                    if (lane == 0) tmp[channel] = value + ifcb[channel];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0) {
                        float mean = 0.0f;
                        for (uint k = 0; k < H; ++k) mean += tmp[k];
                        mean /= float(H);
                        float variance = 0.0f;
                        for (uint k = 0; k < H; ++k) {
                            float d = tmp[k] - mean;
                            variance += d * d;
                        }
                        lnMean = mean;
                        lnInvStd = rsqrt(variance / float(H) + 1e-5f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lane == 0) {
                        float normalized = (tmp[channel] - lnMean) * lnInvStd;
                        seq[row + channel] = x[channel * bins + bin]
                            + normalized * ilnw[channel] + ilnb[channel];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // One causal inter-frame GRU transition per frequency bin,
                // followed by its projection, norm and second residual.
                for (uint bin = 0; bin < bins; ++bin) {
                    uint row = bin * BI;
                    uint state = bin * H;
                    float gx0 = 0.0f, gx1 = 0.0f, gx2 = 0.0f;
                    float gh0 = 0.0f, gh1 = 0.0f, gh2 = 0.0f;
                    for (uint k = lane; k < H; k += 4) {
                        uint w = k * G + channel;
                        float xi = seq[row + k];
                        float ph = prev[state + k];
                        gx0 += xi * twih[w];
                        gx1 += xi * twih[w + H];
                        gx2 += xi * twih[w + 2 * H];
                        gh0 += ph * twhh[w];
                        gh1 += ph * twhh[w + H];
                        gh2 += ph * twhh[w + 2 * H];
                    }
                    gx0 += simd_shuffle_down(gx0, 2); gx0 += simd_shuffle_down(gx0, 1);
                    gx1 += simd_shuffle_down(gx1, 2); gx1 += simd_shuffle_down(gx1, 1);
                    gx2 += simd_shuffle_down(gx2, 2); gx2 += simd_shuffle_down(gx2, 1);
                    gh0 += simd_shuffle_down(gh0, 2); gh0 += simd_shuffle_down(gh0, 1);
                    gh1 += simd_shuffle_down(gh1, 2); gh1 += simd_shuffle_down(gh1, 1);
                    gh2 += simd_shuffle_down(gh2, 2); gh2 += simd_shuffle_down(gh2, 1);
                    if (lane == 0) {
                        float reset = 1.0f / (1.0f + exp(-(
                            gx0 + tbih[channel] + gh0 + tbhh[channel])));
                        float update = 1.0f / (1.0f + exp(-(
                            gx1 + tbih[H + channel] + gh1 + tbhh[H + channel])));
                        float candidate = tanh(gx2 + tbih[2 * H + channel]
                            + reset * (gh2 + tbhh[2 * H + channel]));
                        float hidden = (1.0f - update) * candidate
                            + update * prev[state + channel];
                        hi[channel] = hidden;
                        next[state + channel] = hidden;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float value = 0.0f;
                    uint weight = channel * H;
                    for (uint k = lane; k < H; k += 4) value += hi[k] * tfc[weight + k];
                    value += simd_shuffle_down(value, 2);
                    value += simd_shuffle_down(value, 1);
                    if (lane == 0) tmp[channel] = value + tfcb[channel];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0) {
                        float mean = 0.0f;
                        for (uint k = 0; k < H; ++k) mean += tmp[k];
                        mean /= float(H);
                        float variance = 0.0f;
                        for (uint k = 0; k < H; ++k) {
                            float d = tmp[k] - mean;
                            variance += d * d;
                        }
                        lnMean = mean;
                        lnInvStd = rsqrt(variance / float(H) + 1e-5f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lane == 0) {
                        float normalized = (tmp[channel] - lnMean) * lnInvStd;
                        out[channel * bins + bin] = seq[row + channel]
                            + normalized * tlnw[channel] + tlnb[channel];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            """,
            ensureRowContiguous: true
        )

        let dpdfDPRNNStackSource = """
                uint tid = thread_position_in_threadgroup.x;
                uint lane = tid & 3;
                uint channel = tid >> 2;
                uint bins = x_shape[3];
                uint blocks = prev_shape[0];
                if (tid >= 256 || x_shape[1] != 64 || bins > 48) return;

                constexpr uint H = 64;
                constexpr uint G = 192;
                constexpr uint BI = 128;
                constexpr uint BS = 87552;
                constexpr uint FWIH = 0;
                constexpr uint FWHH = 12288;
                constexpr uint FBIH = 24576;
                constexpr uint FBHH = 24768;
                constexpr uint RWIH = 24960;
                constexpr uint RWHH = 37248;
                constexpr uint RBIH = 49536;
                constexpr uint RBHH = 49728;
                constexpr uint IFC = 49920;
                constexpr uint IFCB = 58112;
                constexpr uint ILNW = 58176;
                constexpr uint ILNB = 58240;
                constexpr uint TWIH = 58304;
                constexpr uint TWHH = 70592;
                constexpr uint TBIH = 82880;
                constexpr uint TBHH = 83072;
                constexpr uint TFC = 83264;
                constexpr uint TFCB = 87360;
                constexpr uint TLNW = 87424;
                constexpr uint TLNB = 87488;

                threadgroup float hf[2 * H];
                threadgroup float hr[2 * H];
                threadgroup float tmp[H];
                threadgroup float lnMean;
                threadgroup float lnInvStd;
                threadgroup float interHidden[4 * H];
                threadgroup float interTmp[4 * H];
                threadgroup float interMean[4];
                threadgroup float interInvStd[4];
                threadgroup float seq[48 * BI];

                if (lane == 0) {
                    for (uint bin = 0; bin < bins; ++bin) {
                        out[channel * bins + bin] = x[channel * bins + bin];
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

                for (uint block = 0; block < blocks; ++block) {
                    uint wb = block * BS;
                    uint sb = block * bins * H;
                    if (lane == 0) {
                        hf[channel] = 0.0f;
                        hr[channel] = 0.0f;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint iteration = 0; iteration < bins; ++iteration) {
                        uint readSlot = iteration & 1;
                        uint writeSlot = readSlot ^ 1;
                        uint fs = iteration;
                        uint rs = bins - 1 - iteration;
                        float fgx0 = 0.0f, fgx1 = 0.0f, fgx2 = 0.0f;
                        float fgh0 = 0.0f, fgh1 = 0.0f, fgh2 = 0.0f;
                        float rgx0 = 0.0f, rgx1 = 0.0f, rgx2 = 0.0f;
                        float rgh0 = 0.0f, rgh1 = 0.0f, rgh2 = 0.0f;
                        for (uint k = lane; k < H; k += 4) {
                            float fxi = out[k * bins + fs];
                            float rxi = out[k * bins + rs];
                            uint w = k * G + channel;
                            fgx0 += fxi * weights[wb + FWIH + w];
                            fgx1 += fxi * weights[wb + FWIH + w + H];
                            fgx2 += fxi * weights[wb + FWIH + w + 2 * H];
                            fgh0 += hf[readSlot * H + k] * weights[wb + FWHH + w];
                            fgh1 += hf[readSlot * H + k] * weights[wb + FWHH + w + H];
                            fgh2 += hf[readSlot * H + k] * weights[wb + FWHH + w + 2 * H];
                            rgx0 += rxi * weights[wb + RWIH + w];
                            rgx1 += rxi * weights[wb + RWIH + w + H];
                            rgx2 += rxi * weights[wb + RWIH + w + 2 * H];
                            rgh0 += hr[readSlot * H + k] * weights[wb + RWHH + w];
                            rgh1 += hr[readSlot * H + k] * weights[wb + RWHH + w + H];
                            rgh2 += hr[readSlot * H + k] * weights[wb + RWHH + w + 2 * H];
                        }
                        fgx0 += simd_shuffle_down(fgx0, 2); fgx0 += simd_shuffle_down(fgx0, 1);
                        fgx1 += simd_shuffle_down(fgx1, 2); fgx1 += simd_shuffle_down(fgx1, 1);
                        fgx2 += simd_shuffle_down(fgx2, 2); fgx2 += simd_shuffle_down(fgx2, 1);
                        fgh0 += simd_shuffle_down(fgh0, 2); fgh0 += simd_shuffle_down(fgh0, 1);
                        fgh1 += simd_shuffle_down(fgh1, 2); fgh1 += simd_shuffle_down(fgh1, 1);
                        fgh2 += simd_shuffle_down(fgh2, 2); fgh2 += simd_shuffle_down(fgh2, 1);
                        rgx0 += simd_shuffle_down(rgx0, 2); rgx0 += simd_shuffle_down(rgx0, 1);
                        rgx1 += simd_shuffle_down(rgx1, 2); rgx1 += simd_shuffle_down(rgx1, 1);
                        rgx2 += simd_shuffle_down(rgx2, 2); rgx2 += simd_shuffle_down(rgx2, 1);
                        rgh0 += simd_shuffle_down(rgh0, 2); rgh0 += simd_shuffle_down(rgh0, 1);
                        rgh1 += simd_shuffle_down(rgh1, 2); rgh1 += simd_shuffle_down(rgh1, 1);
                        rgh2 += simd_shuffle_down(rgh2, 2); rgh2 += simd_shuffle_down(rgh2, 1);
                        float fh = 0.0f, rh = 0.0f;
                        if (lane == 0) {
                            float fr = 1.0f / (1.0f + exp(-(fgx0 + weights[wb + FBIH + channel]
                                + fgh0 + weights[wb + FBHH + channel])));
                            float fz = 1.0f / (1.0f + exp(-(fgx1 + weights[wb + FBIH + H + channel]
                                + fgh1 + weights[wb + FBHH + H + channel])));
                            float fn = tanh(fgx2 + weights[wb + FBIH + 2 * H + channel]
                                + fr * (fgh2 + weights[wb + FBHH + 2 * H + channel]));
                            fh = (1.0f - fz) * fn + fz * hf[readSlot * H + channel];
                            float rr = 1.0f / (1.0f + exp(-(rgx0 + weights[wb + RBIH + channel]
                                + rgh0 + weights[wb + RBHH + channel])));
                            float rz = 1.0f / (1.0f + exp(-(rgx1 + weights[wb + RBIH + H + channel]
                                + rgh1 + weights[wb + RBHH + H + channel])));
                            float rn = tanh(rgx2 + weights[wb + RBIH + 2 * H + channel]
                                + rr * (rgh2 + weights[wb + RBHH + 2 * H + channel]));
                            rh = (1.0f - rz) * rn + rz * hr[readSlot * H + channel];
                        }
                        if (lane == 0) {
                            hf[writeSlot * H + channel] = fh;
                            hr[writeSlot * H + channel] = rh;
                            seq[fs * BI + channel] = fh;
                            seq[rs * BI + H + channel] = rh;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    for (uint bin = 0; bin < bins; ++bin) {
                        uint row = bin * BI;
                        float value = 0.0f;
                        for (uint k = lane; k < BI; k += 4) {
                            value += seq[row + k] * weights[wb + IFC + channel * BI + k];
                        }
                        value += simd_shuffle_down(value, 2); value += simd_shuffle_down(value, 1);
                        if (lane == 0) tmp[channel] = value + weights[wb + IFCB + channel];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid < 32) {
                            float sum = tmp[tid] + tmp[tid + 32];
                            float sumSq = tmp[tid] * tmp[tid]
                                + tmp[tid + 32] * tmp[tid + 32];
                            sum += simd_shuffle_down(sum, 16);
                            sumSq += simd_shuffle_down(sumSq, 16);
                            sum += simd_shuffle_down(sum, 8);
                            sumSq += simd_shuffle_down(sumSq, 8);
                            sum += simd_shuffle_down(sum, 4);
                            sumSq += simd_shuffle_down(sumSq, 4);
                            sum += simd_shuffle_down(sum, 2);
                            sumSq += simd_shuffle_down(sumSq, 2);
                            sum += simd_shuffle_down(sum, 1);
                            sumSq += simd_shuffle_down(sumSq, 1);
                            if (tid == 0) {
                                float mean = sum / float(H);
                                float variance = max(sumSq / float(H) - mean * mean, 0.0f);
                                lnMean = mean;
                                lnInvStd = rsqrt(variance + 1e-5f);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (lane == 0) {
                            float n = (tmp[channel] - lnMean) * lnInvStd;
                            seq[row + channel] = out[channel * bins + bin]
                                + n * weights[wb + ILNW + channel] + weights[wb + ILNB + channel];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    uint interSlot = tid >> 6;
                    uint interChannel = tid & 63;
                    for (uint binBase = 0; binBase < bins; binBase += 4) {
                        uint bin = binBase + interSlot;
                        bool active = bin < bins;
                        uint row = bin * BI;
                        uint state = sb + bin * H;
                        float gx0 = 0.0f, gx1 = 0.0f, gx2 = 0.0f;
                        float gh0 = 0.0f, gh1 = 0.0f, gh2 = 0.0f;
                        if (active) for (uint k = 0; k < H; ++k) {
                            uint w = k * G + interChannel;
                            float xi = seq[row + k];
                            float ph = prev[state + k];
                            gx0 += xi * weights[wb + TWIH + w];
                            gx1 += xi * weights[wb + TWIH + w + H];
                            gx2 += xi * weights[wb + TWIH + w + 2 * H];
                            gh0 += ph * weights[wb + TWHH + w];
                            gh1 += ph * weights[wb + TWHH + w + H];
                            gh2 += ph * weights[wb + TWHH + w + 2 * H];
                        }
                        if (active) {
                            float reset = 1.0f / (1.0f + exp(-(gx0 + weights[wb + TBIH + interChannel]
                                + gh0 + weights[wb + TBHH + interChannel])));
                            float update = 1.0f / (1.0f + exp(-(gx1 + weights[wb + TBIH + H + interChannel]
                                + gh1 + weights[wb + TBHH + H + interChannel])));
                            float candidate = tanh(gx2 + weights[wb + TBIH + 2 * H + interChannel]
                                + reset * (gh2 + weights[wb + TBHH + 2 * H + interChannel]));
                            float hidden = (1.0f - update) * candidate
                                + update * prev[state + interChannel];
                            interHidden[interSlot * H + interChannel] = hidden;
                            next[state + interChannel] = hidden;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float value = 0.0f;
                        if (active) for (uint k = 0; k < H; ++k) {
                            value += interHidden[interSlot * H + k]
                                * weights[wb + TFC + interChannel * H + k];
                        }
                        if (active) {
                            interTmp[interSlot * H + interChannel] = value
                                + weights[wb + TFCB + interChannel];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if ((tid & 63) < 32) {
                            uint reducer = tid & 31;
                            float a = active ? interTmp[interSlot * H + reducer] : 0.0f;
                            float b = active ? interTmp[interSlot * H + reducer + 32] : 0.0f;
                            float sum = a + b;
                            float sumSq = a * a + b * b;
                            sum += simd_shuffle_down(sum, 16);
                            sumSq += simd_shuffle_down(sumSq, 16);
                            sum += simd_shuffle_down(sum, 8);
                            sumSq += simd_shuffle_down(sumSq, 8);
                            sum += simd_shuffle_down(sum, 4);
                            sumSq += simd_shuffle_down(sumSq, 4);
                            sum += simd_shuffle_down(sum, 2);
                            sumSq += simd_shuffle_down(sumSq, 2);
                            sum += simd_shuffle_down(sum, 1);
                            sumSq += simd_shuffle_down(sumSq, 1);
                            if (reducer == 0 && active) {
                                float mean = sum / float(H);
                                float variance = max(sumSq / float(H) - mean * mean, 0.0f);
                                interMean[interSlot] = mean;
                                interInvStd[interSlot] = rsqrt(variance + 1e-5f);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (active) {
                            float n = (interTmp[interSlot * H + interChannel] - interMean[interSlot])
                                * interInvStd[interSlot];
                            out[interChannel * bins + bin] = seq[row + interChannel]
                                + n * weights[wb + TLNW + interChannel]
                                + weights[wb + TLNB + interChannel];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                }
            """
        dpdfDPRNNStackKernelF32 = MLXFast.metalKernel(
            name: "dfn_dpdf_dprnn_stack_f32",
            inputNames: ["x", "weights", "prev"],
            outputNames: ["out", "next"],
            source: dpdfDPRNNStackSource,
            ensureRowContiguous: true
        )
        dpdfDPRNNStackKernelF16Weights = MLXFast.metalKernel(
            name: "dfn_dpdf_dprnn_stack_f16_weights",
            inputNames: ["x", "weights", "prev"],
            outputNames: ["out", "next"],
            source: dpdfDPRNNStackSource,
            ensureRowContiguous: true
        )

        let pairedSetup = """
                uint branch = threadgroup_position_in_grid.x;
                const device float* xPtr = branch == 0 ? erbX : dfX;
                const device float* weightsPtr = branch == 0 ? erbWeights : dfWeights;
                const device float* prevPtr = branch == 0 ? erbPrev : dfPrev;
                device float* outPtr = branch == 0 ? erbOut : dfOut;
                device float* nextPtr = branch == 0 ? erbNext : dfNext;
                uint bins = branch == 0 ? erbX_shape[3] : dfX_shape[3];
        """
        let pairedSource = dpdfDPRNNStackSource
            .replacingOccurrences(of: "uint bins = x_shape[3];", with: pairedSetup)
            .replacingOccurrences(
                of: "uint blocks = prev_shape[0];",
                with: "uint blocks = branch == 0 ? erbPrev_shape[0] : dfPrev_shape[0];"
            )
            .replacingOccurrences(
                of: "if (tid >= 256 || x_shape[1] != 64 || bins > 48) return;",
                with: "if (tid >= 256 || branch >= 2 || bins > 48) return;"
            )
            .replacingOccurrences(of: "x[", with: "xPtr[")
            .replacingOccurrences(of: "weights[", with: "weightsPtr[")
            .replacingOccurrences(of: "prev[", with: "prevPtr[")
            .replacingOccurrences(of: "out[", with: "outPtr[")
            .replacingOccurrences(of: "next[", with: "nextPtr[")
        dpdfDPRNNPairKernelF32 = MLXFast.metalKernel(
            name: "dfn_dpdf_dprnn_pair_f32",
            inputNames: ["erbX", "erbWeights", "erbPrev", "dfX", "dfWeights", "dfPrev"],
            outputNames: ["erbOut", "erbNext", "dfOut", "dfNext"],
            source: pairedSource,
            ensureRowContiguous: true
        )
        let pairedF16WeightSource = pairedSource.replacingOccurrences(
            of: "const device float* weightsPtr",
            with: "const device half* weightsPtr"
        )
        dpdfDPRNNPairKernelF16Weights = MLXFast.metalKernel(
            name: "dfn_dpdf_dprnn_pair_f16_weights",
            inputNames: ["erbX", "erbWeights", "erbPrev", "dfX", "dfWeights", "dfPrev"],
            outputNames: ["erbOut", "erbNext", "dfOut", "dfNext"],
            source: pairedF16WeightSource,
            ensureRowContiguous: true
        )
        let pairedNHWCSource = pairedSource
            .replacingOccurrences(
                of: "uint bins = branch == 0 ? erbX_shape[3] : dfX_shape[3];",
                with: "uint bins = branch == 0 ? erbX_shape[2] : dfX_shape[2];"
            )
            .replacingOccurrences(
                of: "outPtr[channel * bins + bin] = xPtr[channel * bins + bin];",
                with: "outPtr[bin * H + channel] = xPtr[bin * H + channel];"
            )
            .replacingOccurrences(
                of: "float fxi = outPtr[k * bins + fs];",
                with: "float fxi = outPtr[fs * H + k];"
            )
            .replacingOccurrences(
                of: "float rxi = outPtr[k * bins + rs];",
                with: "float rxi = outPtr[rs * H + k];"
            )
            .replacingOccurrences(
                of: "seq[row + channel] = outPtr[channel * bins + bin]",
                with: "seq[row + channel] = outPtr[bin * H + channel]"
            )
            .replacingOccurrences(
                of: "outPtr[interChannel * bins + bin] = seq[row + interChannel]",
                with: "outPtr[bin * H + interChannel] = seq[row + interChannel]"
            )
        dpdfDPRNNPairNHWCKernelF32 = MLXFast.metalKernel(
            name: "dfn_dpdf_dprnn_pair_nhwc_f32",
            inputNames: ["erbX", "erbWeights", "erbPrev", "dfX", "dfWeights", "dfPrev"],
            outputNames: ["erbOut", "erbNext", "dfOut", "dfNext"],
            source: pairedNHWCSource,
            ensureRowContiguous: true
        )
        dpdfDPRNNPairNHWCKernelF16Weights = MLXFast.metalKernel(
            name: "dfn_dpdf_dprnn_pair_nhwc_f16_weights",
            inputNames: ["erbX", "erbWeights", "erbPrev", "dfX", "dfWeights", "dfPrev"],
            outputNames: ["erbOut", "erbNext", "dfOut", "dfNext"],
            source: pairedNHWCSource.replacingOccurrences(
                of: "const device float* weightsPtr",
                with: "const device half* weightsPtr"
            ),
            ensureRowContiguous: true
        )
        let pairedNHWCF16Source = pairedNHWCSource
            .replacingOccurrences(of: "const device float* xPtr", with: "const device half* xPtr")
            .replacingOccurrences(of: "const device float* weightsPtr", with: "const device half* weightsPtr")
            .replacingOccurrences(of: "const device float* prevPtr", with: "const device half* prevPtr")
            .replacingOccurrences(of: "device float* outPtr", with: "device half* outPtr")
            .replacingOccurrences(of: "device float* nextPtr", with: "device half* nextPtr")
        dpdfDPRNNPairNHWCKernelF16 = MLXFast.metalKernel(
            name: "dfn_dpdf_dprnn_pair_nhwc_f16",
            inputNames: ["erbX", "erbWeights", "erbPrev", "dfX", "dfWeights", "dfPrev"],
            outputNames: ["erbOut", "erbNext", "dfOut", "dfNext"],
            source: pairedNHWCF16Source,
            ensureRowContiguous: true
        )
    }

    func applyMaskMultiply(
        spec: MLXArray,
        gains: MLXArray,
        threadGroupSize: Int,
        ensureContiguous: Bool
    ) -> MLXArray? {
        guard spec.dtype == gains.dtype else {
            return nil
        }
        guard spec.dtype == .float32 || spec.dtype == .float16 else {
            return nil
        }
        guard spec.shape.count == 5, gains.shape.count == 5 else {
            return nil
        }
        guard spec.shape[4] == 2, gains.shape[4] == 1,
              spec.shape[0] == gains.shape[0],
              spec.shape[1] == gains.shape[1],
              spec.shape[2] == gains.shape[2],
              spec.shape[3] == gains.shape[3]
        else {
            return nil
        }

        let kernel = ensureContiguous
            ? (spec.dtype == .float16 ? maskMultiplyKernelF16 : maskMultiplyKernelF32)
            : MLXFast.metalKernel(
                name: spec.dtype == .float16 ? "dfn_mask_multiply_f16_nc" : "dfn_mask_multiply_f32_nc",
                inputNames: ["spec", "gains"],
                outputNames: ["out"],
                source: """
                    uint idx = thread_position_in_grid.x;
                    uint total = spec_shape[0] * spec_shape[1] * spec_shape[2] * spec_shape[3] * spec_shape[4];
                    if (idx >= total) return;
                    uint gainIdx = idx >> 1;
                    out[idx] = spec[idx] * gains[gainIdx];
                """,
                ensureRowContiguous: false
            )

        let tg = max(32, min(threadGroupSize, 1024))
        return kernel(
            [spec, gains],
            grid: (spec.size, 1, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [spec.shape],
            outputDTypes: [spec.dtype]
        )[0]
    }

    func applyMaskErbInv(
        spec: MLXArray,
        mask: MLXArray,
        erbInvFB: MLXArray,
        threadGroupSize: Int
    ) -> MLXArray? {
        guard spec.dtype == mask.dtype, mask.dtype == erbInvFB.dtype else {
            return nil
        }
        guard spec.dtype == .float32 || spec.dtype == .float16 else {
            return nil
        }
        guard spec.shape.count == 5, mask.shape.count == 4, erbInvFB.shape.count == 2 else {
            return nil
        }
        guard spec.shape[1] == 1, mask.shape[1] == 1, spec.shape[4] == 2 else {
            return nil
        }
        let b = spec.shape[0]
        let t = spec.shape[2]
        let f = spec.shape[3]
        let e = mask.shape[3]
        guard mask.shape[0] == b, mask.shape[2] == t else { return nil }
        guard erbInvFB.shape[0] == e, erbInvFB.shape[1] == f else { return nil }

        let tg = max(32, min(threadGroupSize, 1024))
        let kernel = spec.dtype == .float16 ? maskErbInvApplyKernelF16 : maskErbInvApplyKernelF32
        return kernel(
            [spec, mask, erbInvFB],
            grid: (b * t * f * 2, 1, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [spec.shape],
            outputDTypes: [spec.dtype]
        )[0]
    }

    func deepFilterStreamingFrame(
        specLow: MLXArray,
        coefs: MLXArray,
        threadGroupSize: Int,
        ensureContiguous: Bool
    ) -> MLXArray? {
        guard specLow.dtype == coefs.dtype else {
            return nil
        }
        guard specLow.dtype == .float32 || specLow.dtype == .float16 else {
            return nil
        }
        guard specLow.shape == coefs.shape, specLow.shape.count == 3 else {
            return nil
        }
        guard specLow.shape[2] == 2 else {
            return nil
        }

        let bins = specLow.shape[1]
        let tg = max(16, min(threadGroupSize, 256))

        let kernel = ensureContiguous
            ? (specLow.dtype == .float16 ? deepFilterFrameKernelF16 : deepFilterFrameKernelF32)
            : MLXFast.metalKernel(
                name: specLow.dtype == .float16 ? "dfn_stream_df_frame_f16_nc" : "dfn_stream_df_frame_f32_nc",
                inputNames: ["specLow", "coefs"],
                outputNames: ["out"],
                source: """
                    uint f = thread_position_in_grid.x;
                    uint c = thread_position_in_grid.y;
                    uint order = specLow_shape[0];
                    uint bins = specLow_shape[1];
                    if (f >= bins || c > 1) return;

                    float outR = 0.0f;
                    float outI = 0.0f;
                    for (uint k = 0; k < order; ++k) {
                        uint base = (k * bins + f) * 2;
                        float sr = specLow[base + 0];
                        float si = specLow[base + 1];
                        float cr = coefs[base + 0];
                        float ci = coefs[base + 1];
                        outR += sr * cr - si * ci;
                        outI += sr * ci + si * cr;
                    }

                    uint outBase = f * 2;
                    out[outBase + 0] = outR;
                    out[outBase + 1] = outI;
                """,
                ensureRowContiguous: false
            )

        return kernel(
            [specLow, coefs],
            grid: (bins, 2, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[bins, 2]],
            outputDTypes: [specLow.dtype]
        )[0]
    }

    func deepFilterStreamingFramePacked(
        specLow: MLXArray,
        coefsPacked: MLXArray,
        threadGroupSize: Int
    ) -> MLXArray? {
        guard specLow.dtype == coefsPacked.dtype else {
            return nil
        }
        guard specLow.dtype == .float32 || specLow.dtype == .float16 else {
            return nil
        }
        guard specLow.shape.count == 3, coefsPacked.shape.count == 4 else {
            return nil
        }
        guard specLow.shape[2] == 2 else {
            return nil
        }
        let order = specLow.shape[0]
        let bins = specLow.shape[1]
        guard coefsPacked.shape[0] == 1, coefsPacked.shape[1] == 1 else {
            return nil
        }
        guard coefsPacked.shape[2] == bins, coefsPacked.shape[3] == order * 2 else {
            return nil
        }

        let tg = max(32, min(threadGroupSize, 256))
        let kernel = specLow.dtype == .float16 ? deepFilterFramePackedKernelF16 : deepFilterFramePackedKernelF32
        return kernel(
            [specLow, coefsPacked],
            grid: (bins, 1, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[bins, 2]],
            outputDTypes: [specLow.dtype]
        )[0]
    }

    func deepFilterOffline(
        specLow: MLXArray,
        coefs: MLXArray,
        padLeft: Int,
        threadGroupSize: Int,
        ensureContiguous: Bool
    ) -> MLXArray? {
        guard specLow.dtype == coefs.dtype else {
            return nil
        }
        guard specLow.dtype == .float32 || specLow.dtype == .float16 else {
            return nil
        }
        guard specLow.shape.count == 4, coefs.shape.count == 5 else {
            return nil
        }
        guard specLow.shape[0] == coefs.shape[0], specLow.shape[1] == coefs.shape[2], specLow.shape[2] == coefs.shape[3] else {
            return nil
        }
        guard specLow.shape[3] == 2, coefs.shape[4] == 2 else {
            return nil
        }

        let b = specLow.shape[0]
        let t = specLow.shape[1]
        let f = specLow.shape[2]
        let pad = MLXArray(Int32(max(0, padLeft))).asType(specLow.dtype)

        let kernel = ensureContiguous
            ? (specLow.dtype == .float16 ? deepFilterOfflineKernelF16 : deepFilterOfflineKernelF32)
            : MLXFast.metalKernel(
                name: specLow.dtype == .float16 ? "dfn_offline_df_f16_nc" : "dfn_offline_df_f32_nc",
                inputNames: ["specLow", "coefs", "padLeft"],
                outputNames: ["out"],
                source: """
                    uint f = thread_position_in_grid.x;
                    uint t = thread_position_in_grid.y;
                    uint b = thread_position_in_grid.z;
                    uint B = specLow_shape[0];
                    uint T = specLow_shape[1];
                    uint F = specLow_shape[2];
                    uint K = coefs_shape[1];
                    if (b >= B || t >= T || f >= F) return;

                    int pad_left = (int)padLeft;
                    float outR = 0.0f;
                    float outI = 0.0f;
                    for (uint k = 0; k < K; ++k) {
                        int srcT = int(t) + int(k) - pad_left;
                        if (srcT < 0 || srcT >= int(T)) continue;
                        uint sBase = (((b * T + uint(srcT)) * F + f) * 2);
                        uint cBase = ((((b * K + k) * T + t) * F + f) * 2);
                        float sr = specLow[sBase + 0];
                        float si = specLow[sBase + 1];
                        float cr = coefs[cBase + 0];
                        float ci = coefs[cBase + 1];
                        outR += sr * cr - si * ci;
                        outI += sr * ci + si * cr;
                    }

                    uint oBase = (((b * T + t) * F + f) * 2);
                    out[oBase + 0] = outR;
                    out[oBase + 1] = outI;
                """,
                ensureRowContiguous: false
            )

        let tg = max(16, min(threadGroupSize, 256))
        return kernel(
            [specLow, coefs, pad],
            grid: (f, t, b),
            threadGroup: (tg, 1, 1),
            outputShapes: [[b, t, f, 2]],
            outputDTypes: [specLow.dtype]
        )[0]
    }

    func gruGateStep(
        gx: MLXArray,
        gh: MLXArray,
        prev: MLXArray,
        hiddenSize: Int,
        threadGroupSize: Int
    ) -> MLXArray? {
        guard gx.dtype == gh.dtype, gh.dtype == prev.dtype else {
            return nil
        }
        guard gx.dtype == .float32 || gx.dtype == .float16 else {
            return nil
        }
        guard gx.ndim == 2, gh.ndim == 2, prev.ndim == 2 else {
            return nil
        }
        let b = prev.shape[0]
        let h = prev.shape[1]
        guard h == hiddenSize, gx.shape == [b, 3 * h], gh.shape == [b, 3 * h] else {
            return nil
        }

        let total = b * h
        let tg = max(32, min(threadGroupSize, 1024))
        let kernel = gx.dtype == .float16 ? gruGateKernelF16 : gruGateKernelF32
        return kernel(
            [gx, gh, prev],
            grid: (total, 1, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[b, h]],
            outputDTypes: [gx.dtype]
        )[0]
    }

    func dpdfDPRNNBlock(
        input: MLXArray,
        intraForwardWIH: MLXArray,
        intraForwardWHH: MLXArray,
        intraForwardBIH: MLXArray,
        intraForwardBHH: MLXArray,
        intraReverseWIH: MLXArray,
        intraReverseWHH: MLXArray,
        intraReverseBIH: MLXArray,
        intraReverseBHH: MLXArray,
        intraLinearWeight: MLXArray,
        intraLinearBias: MLXArray,
        intraNormWeight: MLXArray,
        intraNormBias: MLXArray,
        previousInterState: MLXArray,
        interWIH: MLXArray,
        interWHH: MLXArray,
        interBIH: MLXArray,
        interBHH: MLXArray,
        interLinearWeight: MLXArray,
        interLinearBias: MLXArray,
        interNormWeight: MLXArray,
        interNormBias: MLXArray
    ) -> (output: MLXArray, state: MLXArray)? {
        guard input.dtype == .float32, input.shape.count == 4 else { return nil }
        let channels = input.shape[1]
        let bins = input.shape[3]
        guard input.shape[0] == 1, input.shape[2] == 1,
              channels == 64, bins > 0, bins <= 48,
              previousInterState.shape == [bins, channels]
        else { return nil }
        let arrays = [
            input,
            intraForwardWIH, intraForwardWHH, intraForwardBIH, intraForwardBHH,
            intraReverseWIH, intraReverseWHH, intraReverseBIH, intraReverseBHH,
            intraLinearWeight, intraLinearBias, intraNormWeight, intraNormBias,
            previousInterState,
            interWIH, interWHH, interBIH, interBHH,
            interLinearWeight, interLinearBias, interNormWeight, interNormBias,
        ]
        guard arrays.allSatisfy({ $0.dtype == .float32 }) else { return nil }
        let outputs = dpdfDPRNNBlockKernelF32(
            arrays,
            grid: (256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [input.shape, [bins, channels]],
            outputDTypes: [.float32, .float32]
        )
        return (outputs[0], outputs[1])
    }

    func dpdfDPRNNStack(
        input: MLXArray,
        packedWeights: MLXArray,
        previousState: MLXArray,
        blockCount: Int
    ) -> (output: MLXArray, state: MLXArray)? {
        guard input.dtype == .float32,
              packedWeights.dtype == .float32 || packedWeights.dtype == .float16,
              previousState.dtype == .float32, input.shape.count == 4,
              input.shape[0] == 1, input.shape[1] == 64, input.shape[2] == 1,
              input.shape[3] > 0, input.shape[3] <= 48,
              packedWeights.shape == [blockCount * 87_552],
              previousState.shape == [blockCount, input.shape[3], 64]
        else { return nil }
        let kernel = packedWeights.dtype == .float16
            ? dpdfDPRNNStackKernelF16Weights
            : dpdfDPRNNStackKernelF32
        let outputs = kernel(
            [input, packedWeights, previousState],
            grid: (256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [input.shape, previousState.shape],
            outputDTypes: [.float32, .float32]
        )
        return (outputs[0], outputs[1])
    }

    func dpdfDPRNNPair(
        erbInput: MLXArray,
        erbWeights: MLXArray,
        erbPreviousState: MLXArray,
        dfInput: MLXArray,
        dfWeights: MLXArray,
        dfPreviousState: MLXArray,
        blockCount: Int
    ) -> (erbOutput: MLXArray, erbState: MLXArray, dfOutput: MLXArray, dfState: MLXArray)? {
        guard erbInput.dtype == .float32, erbPreviousState.dtype == .float32,
              dfInput.dtype == .float32, dfPreviousState.dtype == .float32,
              erbWeights.dtype == dfWeights.dtype,
              erbWeights.dtype == .float32 || erbWeights.dtype == .float16,
              erbInput.shape.count == 4, dfInput.shape.count == 4,
              erbInput.shape[0] == 1, erbInput.shape[1] == 64, erbInput.shape[2] == 1,
              dfInput.shape[0] == 1, dfInput.shape[1] == 64, dfInput.shape[2] == 1,
              erbInput.shape[3] > 0, erbInput.shape[3] <= 48,
              dfInput.shape[3] > 0, dfInput.shape[3] <= 48,
              erbWeights.shape == [blockCount * 87_552],
              dfWeights.shape == [blockCount * 87_552],
              erbPreviousState.shape == [blockCount, erbInput.shape[3], 64],
              dfPreviousState.shape == [blockCount, dfInput.shape[3], 64]
        else { return nil }
        let kernel = erbWeights.dtype == .float16
            ? dpdfDPRNNPairKernelF16Weights
            : dpdfDPRNNPairKernelF32
        let outputs = kernel(
            [erbInput, erbWeights, erbPreviousState, dfInput, dfWeights, dfPreviousState],
            grid: (512, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [
                erbInput.shape, erbPreviousState.shape,
                dfInput.shape, dfPreviousState.shape,
            ],
            outputDTypes: [.float32, .float32, .float32, .float32]
        )
        return (outputs[0], outputs[1], outputs[2], outputs[3])
    }

    func dpdfDPRNNPairNHWC(
        erbInput: MLXArray,
        erbWeights: MLXArray,
        erbPreviousState: MLXArray,
        dfInput: MLXArray,
        dfWeights: MLXArray,
        dfPreviousState: MLXArray,
        blockCount: Int
    ) -> (erbOutput: MLXArray, erbState: MLXArray, dfOutput: MLXArray, dfState: MLXArray)? {
        guard erbInput.dtype == dfInput.dtype,
              erbInput.dtype == .float32 || erbInput.dtype == .float16,
              erbPreviousState.dtype == erbInput.dtype,
              dfPreviousState.dtype == dfInput.dtype,
              erbWeights.dtype == dfWeights.dtype,
              erbWeights.dtype == .float32 || erbWeights.dtype == .float16,
              erbInput.shape.count == 4, dfInput.shape.count == 4,
              erbInput.shape[0] == 1, erbInput.shape[1] == 1, erbInput.shape[3] == 64,
              dfInput.shape[0] == 1, dfInput.shape[1] == 1, dfInput.shape[3] == 64,
              erbInput.shape[2] > 0, erbInput.shape[2] <= 48,
              dfInput.shape[2] > 0, dfInput.shape[2] <= 48,
              erbWeights.shape == [blockCount * 87_552],
              dfWeights.shape == [blockCount * 87_552],
              erbPreviousState.shape == [blockCount, erbInput.shape[2], 64],
              dfPreviousState.shape == [blockCount, dfInput.shape[2], 64]
        else { return nil }
        let kernel: MLXFast.MLXFastKernel
        if erbInput.dtype == .float16 {
            guard erbWeights.dtype == .float16 else { return nil }
            kernel = dpdfDPRNNPairNHWCKernelF16
        } else {
            kernel = erbWeights.dtype == .float16
                ? dpdfDPRNNPairNHWCKernelF16Weights
                : dpdfDPRNNPairNHWCKernelF32
        }
        let outputs = kernel(
            [erbInput, erbWeights, erbPreviousState, dfInput, dfWeights, dfPreviousState],
            grid: (512, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [
                erbInput.shape, erbPreviousState.shape,
                dfInput.shape, dfPreviousState.shape,
            ],
            outputDTypes: [erbInput.dtype, erbInput.dtype, dfInput.dtype, dfInput.dtype]
        )
        return (outputs[0], outputs[1], outputs[2], outputs[3])
    }
}
