# DeepFilterNet-mlx

Standalone Swift/MLX implementation of [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) real-time speech enhancement for Apple Silicon.

Supports offline batch processing and stateful per-hop streaming, with custom Metal kernels and Accelerate-optimized GRU for maximum throughput.

## Performance

Benchmarked on Apple Silicon with a 52-second audio file (48kHz, mono):

### Offline

| Configuration | Time | Real-Time Factor | Notes |
|--------------|------|-----------------|-------|
| **Hybrid (recommended)** | **0.47s** | **112x** | Compiled graphs + Accelerate GRU |
| MLX GPU (throughput) | 0.55s | 95x | Metal fused kernels + Accelerate GRU |
| MLX GPU (pre-optimization) | 1.55s | 33.5x | Baseline before Accelerate GRU |
| CoreML + ANE | 29.4s | 1.8x | Batch-only, FP16 |

### Streaming

| Configuration | Per-Hop Latency | Real-Time Factor |
|--------------|----------------|-----------------|
| MLX GPU / Hybrid | ~2.0ms | 4.9x |
| CPU + Accelerate | ~8.0ms | 1.2x |

On an M1 iPad Pro, a wall-clock microphone simulation measured MLX at 5.33ms
p99 compute and 35.90ms p99 capture-to-output latency. CPU + Accelerate measured
8.53ms and 38.74ms respectively. The available Core ML model produced no audio
during capture because its recurrent state is internal and batch-only. See
[docs/live-device-benchmark.md](docs/live-device-benchmark.md) for the full Mac
and iPad results and recommendation.

### Output Quality

| Comparison | Correlation |
|-----------|-------------|
| MLX vs PyTorch reference | 0.9999984 |
| Hybrid vs MLX | 1.0000000 (bit-identical) |
| vs mlx-audio-swift | 1.0000000 (bit-identical) |

The **Hybrid** configuration is the fastest for offline processing. It uses `compile()` for conv blocks and the Accelerate-optimized GRU (batch GPU input projection + CPU `vDSP_mmul` hidden projection), eliminating ~15,000 sequential GPU dispatches across 3 GRU layers. For streaming, MLX GPU and Hybrid perform identically at ~2ms/hop.

See [docs/performance-optimizations.md](docs/performance-optimizations.md) for a detailed breakdown of all optimizations, and [docs/benchmark-report.md](docs/benchmark-report.md) for the full 4-engine benchmark comparison.

## What is implemented

- Full Swift MLX DeepFilterNet runtime (`DeepFilterNet`, `DeepFilterNet2`, `DeepFilterNet3` checkpoints)
- Offline enhancement (`enhance(_:)`) with Accelerate-optimized GRU
- Stateful streaming enhancement (`DeepFilterNetStreamer`) with ~2ms/hop latency
- Local/Hugging Face model loading (`config.json` + `.safetensors`)
- Standalone DSP layer (STFT/ISTFT) without `mlx-audio-swift` dependency
- 8 custom fused Metal kernels via `MLXFast`:
  - GRU gate fusion (sigmoid + tanh + update in one dispatch)
  - ERB mask multiply and ERB inverse mask apply
  - Streaming and offline deep-filter complex multiply-accumulate
- Accelerate-optimized GRU for offline (batch GPU matmul + CPU `vDSP_mmul`)
- Compiled graph caching for analysis, synthesis, and decoder subgraphs
- Pre-computed weight caches (conv OHWI, batch norm affine, GRU transpose)
- NHWC memory layout for streaming encoder (eliminates intermediate transposes)
- Tensor ring buffers for zero-allocation frame history

## Repo layout

| Path | Description |
|------|-------------|
| `Sources/DeepFilterNetMLX` | Core library (model, streaming, DSP, kernels) |
| `Sources/deepfilternet-mlx-cli` | CLI tool for file enhancement |
| `Sources/DeepFilterNetBenchmark` | Benchmark framework with 4 engine implementations |
| `Sources/deepfilternet-benchmark-cli` | Benchmark CLI tool |
| `BenchmarkApp` | XcodeGen-based macOS/iOS live-device benchmark app |
| `Scripts/` | Python utilities (weight conversion, CoreML conversion, benchmark graphs) |
| `Tests/DeepFilterNetMLXTests` | Smoke tests |
| `docs/` | Performance reports and optimization documentation |

## Build

```bash
swift build -c release
```

## CLI usage

```bash
# Offline enhancement (recommended for files)
swift run -c release deepfilternet-mlx /path/to/noisy.wav \
  --output /path/to/enhanced.wav

# Streaming mode (10ms hops)
swift run -c release deepfilternet-mlx /path/to/noisy.wav \
  --stream \
  --output /path/to/enhanced.wav

# Download model from HuggingFace automatically
swift run -c release deepfilternet-mlx /path/to/noisy.wav \
  --model iky1e/DeepFilterNet3-MLX

# Performance presets
--performance throughput   # (default) all optimizations enabled
--performance safe         # disable fused kernels for debugging
```

## Library usage

```swift
import DeepFilterNetMLX
import MLX

// Load model (downloads from HuggingFace if needed)
let model = try await DeepFilterNetModel.fromPretrained("iky1e/DeepFilterNet3-MLX")

// Offline enhancement (fastest for file processing)
model.configurePerformance(.throughput)
let enhanced = try model.enhance(inputAudio)

// Streaming enhancement (for real-time processing)
let streamer = model.createStreamer(config: DeepFilterNetStreamingConfig(
    compensateDelay: true,
    materializeEveryHops: 512
))
for chunk in audioChunks {
    let output = try streamer.processChunk(chunk)
    // output is enhanced audio, one hop at a time
}
let tail = try streamer.flush()
```

Or file-based helper:

```swift
try model.enhanceFile(
    inputURL: inputURL,
    outputURL: outputURL,
    useStreaming: false  // use offline for best speed
)
```

## Benchmarking

The benchmark tool compares 4 engine implementations:

| Engine | Description |
|--------|-------------|
| **MLX GPU** | Production engine with Metal kernels + Accelerate GRU |
| **CPU + Accelerate** | Full neural net reimplemented in Accelerate/vDSP/BLAS |
| **Hybrid** | MLX with `compile()` for conv blocks, Accelerate GRU |
| **CoreML + ANE** | CoreML model on Neural Engine (batch-only) |

```bash
# Build benchmark tool
swift build -c release --product deepfilternet-benchmark

# Run all engines
.build/arm64-apple-macosx/release/deepfilternet-benchmark /path/to/test.wav \
  --engines all --runs 3 --save-output

# Simulate 10 seconds of live 48kHz microphone callbacks. This reports
# processing jitter, deadline misses, queue delay, and capture-to-output latency.
.build/arm64-apple-macosx/release/deepfilternet-benchmark /path/to/test.wav \
  --engines all --skip-offline --skip-streaming --live --live-duration 10

# Run specific engines
.build/arm64-apple-macosx/release/deepfilternet-benchmark /path/to/test.wav \
  --engines mlx,hybrid --runs 3
```

## Model conversion

Pre-converted models are available on HuggingFace (`iky1e/DeepFilterNet3-MLX`). To convert from PyTorch:

```bash
python Scripts/convert_deepfilternet.py \
  --input /path/to/DeepFilterNet/checkpoint_dir \
  --output /path/to/DeepFilterNet3 \
  --name DeepFilterNet3
```

## Notes

- Targets `macOS 14+` and `iOS 17+`
- Always build with `-c release` for Metal library support and performance
- The Accelerate GRU optimization is only used for offline processing; streaming keeps Metal fused GRU gates (CPU transfer overhead per hop exceeds the dispatch savings)

## License

DeepFilterNet-mlx is dual-licensed under either:

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT License](LICENSE-MIT)

at your option. Copyright 2026 Kyle Howells. See [NOTICE](NOTICE).

The DeepFilterNet model and original implementation are separate works,
copyright their respective authors and contributors, and are distributed under
the terms provided by the [original DeepFilterNet project](https://github.com/Rikorose/DeepFilterNet).
