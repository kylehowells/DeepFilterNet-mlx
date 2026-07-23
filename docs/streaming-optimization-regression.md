# Streaming Performance: `.throughput` vs `.safe` Regression

Date: 2026-03-24

## Summary

The `.throughput` performance preset (Metal fused kernels + compiled graphs + Accelerate GRU) is **slower** than `.safe` (no optimizations) for hop-by-hop streaming. The optimizations add per-hop dispatch overhead that exceeds their savings at small tensor sizes (480 samples/hop).

## Benchmark Setup

- **Audio:** `noisy_audio_1min.wav` (52.1s, 48kHz mono, 5,212 hops at 480 samples)
- **Model:** DeepFilterNet3 (local)
- **Build:** `swift build -c release`
- **Runs:** 3 per configuration
- **Benchmark tool:** `deepfilternet-benchmark` (per-hop timing via `CFAbsoluteTimeGetCurrent` around `processHop([Float])`, which forces `eval` + host copy every hop via `.asArray(Float.self)`)

## Results

### Standalone Repo (DeepFilterNet-mlx)

| Config | Total | Steady-State Per-Hop | RT Factor |
|--------|-------|---------------------|-----------|
| `.safe` (no optimizations) | **9.78s** | **1.60ms** | **5.3x** |
| `.throughput` (all optimizations) | 14.99s | 2.77ms | 3.5x |

`.throughput` is **1.53x slower** than `.safe` for streaming.

### mlx-audio-swift PR (for reference)

| Config | Total | Notes |
|--------|-------|-------|
| mat=96, `eval(outChunk)` per hop | 12.33s | Keeps data as MLXArray, no host copy per hop |
| mat=512, `eval(outChunk)` per hop | 10.95s | Less frequent materialization allows lazy batching |
| mat=96, force per-stage eval | 18.87s | 4-5 GPU syncs per hop (worst case) |

## `.throughput` Preset

```swift
DeepFilterNetPerformanceConfig(
    enableMetalFusedMaskMultiply: true,
    enableMetalFusedErbInvMaskApply: true,
    enableMetalFusedStreamingDeepFilter: true,
    enableMetalFusedOfflineDeepFilter: true,
    enableMetalFusedGRUGates: true,
    enableAccelerateGRU: true,
    preferCompiledGraphs: true,
    ensureKernelContiguousInputs: true,
    kernelThreadGroupSize: 256
)
```

## `.safe` Preset

```swift
DeepFilterNetPerformanceConfig(
    enableMetalFusedMaskMultiply: false,
    enableMetalFusedErbInvMaskApply: false,
    enableMetalFusedStreamingDeepFilter: false,
    enableMetalFusedOfflineDeepFilter: false,
    enableMetalFusedGRUGates: false,
    enableAccelerateGRU: false,
    preferCompiledGraphs: false,
    ensureKernelContiguousInputs: true,
    kernelThreadGroupSize: 128
)
```

## Analysis

The `.throughput` optimizations were tuned for **offline** batch processing, where they achieve ~112x realtime on the same audio. In offline mode, the model processes the entire file in a single forward pass with large tensors — fused Metal kernels and compiled graphs reduce dispatch overhead significantly at that scale.

In **streaming** mode, each hop processes only 480 samples (10ms at 48kHz). At this tensor size:

- **Metal fused kernels** add per-dispatch overhead (kernel launch, contiguity checks) that exceeds what they save by fusing operations on tiny tensors.
- **Compiled graphs** (`compile()`) add graph management and caching overhead per hop that outweighs the reduced dispatch count.
- **Accelerate GRU** involves GPU→CPU→GPU transfers per hop, which may not amortize well at this scale.

## Next Steps

- Bisect which specific optimizations cause the regression (Metal kernels vs compiled graphs vs Accelerate GRU)
- Consider a `.streaming` preset that disables the overhead-heavy optimizations while keeping any that help at small tensor sizes
- Verify that offline performance is unaffected by any streaming-specific changes
