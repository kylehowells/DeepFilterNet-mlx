# DeepFilterNet-mlx vs mlx-audio-swift: Implementation Comparison

This document compares the standalone **DeepFilterNet-mlx** repository with the **mlx-audio-swift** integration (in `Sources/MLXAudioSTS/Models/DeepFilterNet/`). Both implement the same DeepFilterNet speech enhancement model and produce bit-identical output, but differ in structure, optimizations, and performance.

---

## Repository Structure

| | mlx-audio-swift | DeepFilterNet-mlx |
|---|---|---|
| **Location** | `Sources/MLXAudioSTS/Models/DeepFilterNet/` | Standalone repository |
| **Files** | 2 files (~3,100 lines total) | 10+ files (~5,000+ lines) |
| **Layout** | Single monolithic model file + config | Split by concern (Model, Forward, Layers, Features, Streaming, Utilities, DSP, KernelFusion) |
| **Integration** | Part of mlx-audio-swift library | Self-contained with own AudioIO, DSP, model loading |
| **CLI** | Shared STS CLI (`mlx-audio-swift-sts`) | Dedicated CLI (`deepfilternet-mlx-cli`) |

**mlx-audio-swift:**
```
Sources/MLXAudioSTS/Models/DeepFilterNet/
├── DeepFilterNetConfig.swift     # Config parsing (~125 lines)
└── DeepFilterNetModel.swift      # Everything else (~2,980 lines)
```

**DeepFilterNet-mlx:**
```
Sources/DeepFilterNetMLX/
├── DeepFilterNetConfig.swift            # Config parsing
├── DeepFilterNetDSP.swift               # Standalone STFT/ISTFT
├── DeepFilterNetModel/
│   ├── DeepFilterNetModel.swift         # Loading, enhance(), init
│   ├── DeepFilterNetTypes.swift         # Errors, streaming config
│   ├── DeepFilterNetModel+Forward.swift # forward(), encode(), decode()
│   ├── DeepFilterNetModel+Layers.swift  # Conv, BatchNorm, GRU
│   ├── DeepFilterNetModel+Features.swift # ERB, DF feature extraction
│   ├── DeepFilterNetModel+Streaming.swift # Streamer, compiled graphs
│   ├── DeepFilterNetStreamingState.swift  # Ring buffers, state
│   └── DeepFilterNetModel+Utilities.swift # Weight caching
├── KernelFusion.swift                   # 8 custom Metal kernels
├── ModelUtils.swift                     # HuggingFace loading
├── AudioIO.swift                        # Audio I/O, resampling
└── FileEnhancement.swift                # File-based wrapper
```

---

## Shared Foundation

Both implementations share the same core, producing **bit-identical output** (confirmed: max diff = 0.0, correlation = 1.0).

### Config

Identical `DeepFilterNetConfig` struct — same fields, same defaults (48kHz, 960 FFT, 480 hop, 32 ERB, 96 DF bins, dfOrder=5), same snake_case JSON decoding.

### Weight Loading

Same approach: load `.safetensors` into a flat `[String: MLXArray]` dictionary, look up by key string (`enc.erb_conv0.conv.weight`, `erb_dec.emb_gru.gru.weight_ih_l0`, etc.). Same on-load weight pre-processing:

```swift
// Both implementations — pre-transpose Conv2d weights on load
conv2dWeightsOHWI[key] = weights[key]!.transposed(axes: [0, 2, 3, 1])

// Both — pre-compute BatchNorm affine
let scale = gamma / sqrt(runningVar + 1e-5)
let bias = beta - runningMean * scale

// Both — pre-transpose GRU weights
gruTransposedWeights[key] = weights[key]!.transposed()
```

### Offline Pipeline

Same sequence: pad → STFT (Vorbis window) → ERB/DF features → encoder → GRU → decoders → mask + deep filter → ISTFT → delay compensation → clip.

### Streaming Pipeline

Same architecture: hop-by-hop processing with `StaticRing` buffer, encoder feature histories, GRU hidden states, overlap-add synthesis, periodic materialization.

### Accelerate GRU Optimization

Both use the same CPU GRU approach:

```swift
// GPU: batch input projection for all timesteps
let gxAll = matmul(input, wihT) + bih   // [T, 3*H] — one dispatch

// CPU: sequential hidden-state loop
for t in 0..<timesteps {
    vDSP_mmul(hPtr, 1, whhTPtr, 1, &hhBuf, 1,
              vDSP_Length(1), vDSP_Length(3 * H), vDSP_Length(H))
    // gate computation + state update
}
```

### V1/V2/V3 Support

Same version detection, same V1-specific grouped GRU/linear paths, same V1 alpha-blending in deep filter.

### Profiling

Same per-stage timers (analysis, features, infer.enc/emb/erb/df, synthesis, materialize), same summary format.

---

## Where DeepFilterNet-mlx Goes Further

### 1. Custom Metal Kernels

`KernelFusion.swift` defines 8 fused Metal compute shaders via `MLXFast.metalKernel`. These collapse multiple MLX operations into single GPU dispatches:

| Kernel | What it fuses | Dispatches |
|--------|--------------|-----------|
| `dfn_mask_multiply` | `spec * gains` (broadcast over real/imag) | 3 → 1 |
| `dfn_mask_erbinv_apply` | ERB inverse matmul + mask multiply | 3 → 1 |
| `dfn_stream_df_frame` | Streaming deep filter complex MAC | 5 → 1 |
| `dfn_stream_df_frame_packed` | Same, packed coefficient layout | 5 → 1 |
| `dfn_offline_df` | Batch offline deep filter | T×5 → 1 |
| `dfn_gru_gate_step` | Full GRU cell (sigmoid+tanh+update) | 15 → 1 |

Each kernel has FP32 and FP16 variants. Example — the fused GRU gate kernel replaces 15 separate dispatches (6 slices, 3 adds, 2 sigmoids, 1 tanh, 2 multiplies, 1 subtract) with a single Metal dispatch:

```metal
kernel void dfn_gru_gate_step_f32(
    device const float *xGates [[buffer(0)]],    // [3H] input gates
    device const float *hGates [[buffer(1)]],    // [3H] hidden gates
    device float *state        [[buffer(2)]],    // [H] hidden state (in/out)
    constant uint &H           [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    float xr = xGates[gid],       hr = hGates[gid];
    float xz = xGates[H + gid],   hz = hGates[H + gid];
    float xn = xGates[2*H + gid], hn = hGates[2*H + gid];

    float r = 1.0f / (1.0f + metal::exp(-(xr + hr)));
    float z = 1.0f / (1.0f + metal::exp(-(xz + hz)));
    float n = metal::precise::tanh(xn + r * hn);

    state[gid] = (1.0f - z) * n + z * state[gid];
}
```

**mlx-audio-swift** uses standard MLX operations for all of these — no custom Metal.

### 2. Compiled Graph Caching

Pre-compiled MLX subgraphs for fixed-shape operations, avoiding repeated Swift-side graph construction:

```swift
// Streaming compiled graphs
compiledAnalysisFeatureStep   // STFT + ERB features + DF features (fused)
compiledSynthesisStep         // iSTFT + overlap-add
compiledStreamErbDecoderStep  // Full ERB decoder (8 conv + BN + relu)
compiledStreamDfConvpStep     // DF pathway conv
compiledStreamInferAssignStep // Deep filter + spectral assignment

// Offline compiled graphs
compiledGRULayerCache         // Per-shape GRU layer caches
compiledErbDecoderCache       // Full ERB decoder (keyed by shape+dtype)
```

Cache keys encode shape and dtype to ensure compiled graphs are reused correctly:

```swift
"gru:{prefix}.{layer}:b{batch}:t{time}:i{input}:h{hidden}:{dtype}"
"erbdec:b{b}:t{t}:f0{...}:f1{...}:f2{...}:f3{...}:{dtype}"
```

**mlx-audio-swift** does not use compiled graphs (an earlier experiment with MLX `compile()` showed no benefit for streaming — see `docs/mlx-compile-streaming-experiment.md` in that repo — but the standalone repo's approach of caching specific fixed-shape subgraphs is different from wrapping the entire inference in `compile()`).

### 3. NHWC Streaming Encoder Path

The 6 encoder convolutions in the streaming path operate entirely in NHWC layout, eliminating 12 transpose operations per hop:

```swift
// mlx-audio-swift: transpose at every conv boundary
func conv2dLayer(_ x: MLXArray, ...) throws -> MLXArray {
    let xNHWC = x.transposed(0, 2, 3, 1)     // BCHW → NHWC
    let y = conv2d(xNHWC, weightOHWI, ...)
    return y.transposed(0, 3, 1, 2)            // NHWC → BCHW
}
// 6 conv layers × 2 transposes = 12 extra dispatches per hop

// DeepFilterNet-mlx: stays in NHWC throughout
struct StreamConvLayer {
    let bnScale: MLXArray       // [1,C,1,1] — BCHW path
    let bnScaleNHWC: MLXArray   // [1,1,1,C] — NHWC path (streaming)
    let bnBias: MLXArray
    let bnBiasNHWC: MLXArray
    ...
}
// Single BCHW→NHWC at entry, stays NHWC for all 6 layers, converts back once
```

### 4. FP16 Inference Support

The standalone repo supports half-precision inference via `--precision fp16`. All Metal kernels have FP16 variants. mlx-audio-swift hardcodes FP32.

### 5. Performance Presets

Toggle all optimizations on/off for debugging:

```swift
enum PerformanceMode {
    case throughput  // Accelerate GRU + Metal kernels + compiled graphs
    case safe        // All optimizations disabled — pure MLX fallback
}
```

### 6. Benchmark Suite

Dedicated `DeepFilterNetBenchmark` target for systematic performance comparison across engine configurations.

### 7. Standalone DSP

`DeepFilterNetDSP.swift` provides self-contained STFT/ISTFT without depending on the mlx-audio-swift library's audio utilities. Includes center-padding, window normalization correction, and output length truncation.

---

## What mlx-audio-swift Has That This Repo Doesn't

| Feature | Description |
|---------|-------------|
| **STS protocol** | Plugs into the mlx-audio-swift model routing system (`STSModel` protocol, factory dispatch) |
| **Unified CLI** | Shares CLI with LFM, MossFormer2, SAMAudio — single `mlx-audio-swift-sts` tool |
| **HuggingFace integration** | Uses the library's shared model downloading infrastructure |
| **Golden-audio regression tests** | Spectral comparison tests (waveform correlation >0.96, spectrogram MAE <4.0 dB) |
| **Config/error/routing tests** | JSON decoding, error handling, factory routing coverage |
| **Env var profiling controls** | `DFN_STREAM_PROFILE`, `DFN_STREAM_MAT_EVERY`, `DFN_STREAM_BYPASS`, etc. |

---

## Performance Comparison

All benchmarks on Apple M1 Max, release builds, DeepFilterNet V3, 48kHz mono audio.

### Offline

| Configuration | 52s Audio | Real-time Factor |
|--------------|----------|-----------------|
| mlx-audio-swift (Accelerate GRU) | 0.55s | 95x |
| DeepFilterNet-mlx (Metal kernels + Accelerate GRU) | 0.55s | 95x |
| DeepFilterNet-mlx (Hybrid: compiled graphs + Accelerate GRU) | 0.47s | 112x |
| Baseline (pre-optimization, no Accelerate) | 1.55s | 33.5x |
| Python reference | 1.22s | 42.6x |

The 0.47s hybrid result comes from compiled graph caching reducing Swift-side graph construction overhead for the ERB decoder and GRU layers. The Metal kernel fusions have less impact offline because operations are already batched across all timesteps.

### Streaming

| Configuration | Per-hop | Real-time Factor |
|--------------|---------|-----------------|
| mlx-audio-swift | ~2.5ms | ~4.0x |
| DeepFilterNet-mlx (Metal kernels + NHWC) | ~2.0ms | ~4.9x |

The ~20% streaming improvement comes from:
- Metal fused GRU gates: 15 → 1 dispatch per GRU step (~3 GRU modules per hop)
- NHWC encoder: eliminates 12 transpose dispatches per hop
- Fused mask/deep-filter kernels: ~8 fewer dispatches per hop
- Compiled subgraphs: reduced graph construction overhead

### Output Quality

| Comparison | Metric |
|-----------|--------|
| DeepFilterNet-mlx vs PyTorch reference | Correlation: 0.9999984 |
| DeepFilterNet-mlx (Hybrid) vs DeepFilterNet-mlx (MLX) | Bit-identical (1.0) |
| DeepFilterNet-mlx vs mlx-audio-swift | Bit-identical (1.0) |

---

## When to Use Which

| Use Case | Recommendation |
|----------|---------------|
| **Integrating into an mlx-audio-swift app** | Use the mlx-audio-swift integration — it plugs into the STS protocol and shares the library's model loading, CLI, and test infrastructure |
| **Maximum performance** | Use DeepFilterNet-mlx — the Metal kernels, compiled graphs, and NHWC path squeeze out ~17-20% more throughput |
| **Standalone speech enhancement tool** | Use DeepFilterNet-mlx — self-contained, dedicated CLI, own audio I/O |
| **Debugging / understanding the model** | Either works; DeepFilterNet-mlx's `safe` mode disables all optimizations for clean debugging |
| **Contributing upstream** | Work in mlx-audio-swift — the integration is what ships in the library |
