# DeepFilterNet-mlx Performance Roadmap

## Current status

The implementation has achieved strong performance on Apple Silicon:

- **Offline**: 0.47s for 52s audio (112x RT) using Hybrid configuration
- **Streaming**: ~2ms/hop (4.9x RT) with Metal kernel fusions
- **Quality**: 0.9999984 correlation with PyTorch reference

See [performance-optimizations.md](performance-optimizations.md) for details on all implemented optimizations, and [benchmark-report.md](benchmark-report.md) for the full 4-engine comparison.

## Completed optimizations

1. **Pre-computed weight caches** — Conv OHWI, batch norm affine, GRU transpose at model load
2. **NHWC memory layout** — Streaming encoder operates in NHWC throughout, eliminating intermediate transposes
3. **8 custom Metal kernels** — GRU gates, mask multiply, ERB inverse, deep filter (streaming + offline)
4. **Compiled graph caching** — Analysis, synthesis, ERB decoder, DF convp, infer-assign subgraphs
5. **Tensor ring buffers** — Zero-allocation circular buffers for streaming frame history
6. **Accelerate-optimized GRU** — Batch GPU input projection + CPU vDSP hidden projection (offline only)
7. **Materialization interval tuning** — 512 hops (was 96) to reduce eval() overhead
8. **Pre-extracted CPU weight arrays** — StreamGRULayer caches CPU float arrays at init

## Remaining opportunities

### Streaming latency reduction

- **Vectorize CPU conv loops**: The CPU+Accelerate engine uses naive scalar loops for conv2d. Replacing with CBLAS gemm could bring CPU streaming under 1ms/hop, making it the fastest streaming option.
- **End-to-end compiled streaming hop**: Compile the entire processHop() into a single graph, removing all intermediate graph construction overhead.
- **Feature extraction kernel fusion**: Fuse ERB energy + log + EMA update and DF magnitude + EMA + normalization into dedicated Metal kernels.

### Offline throughput

- **Multi-file batch processing**: Process multiple audio files concurrently to better utilize GPU parallelism.
- **FP16 inference path**: Use FP16 for the conv/GRU forward pass with FP32 accumulation for potential 2x throughput.

### Quality and robustness

- **Waveform SNR, SI-SDR, DNSMOS** quality metrics beyond correlation
- **Streaming/offline consistency checks** on same input (currently bit-identical for MLX/Hybrid)

## Benchmark protocol

Use two workloads:

- Offline: 10s / 52s / 2hr clips
- Streaming: 10ms hop size, real-time factor and per-hop latency

Metrics:

- RTF (real-time factor)
- Per-hop latency (startup, steady-state, median)
- Output correlation vs PyTorch reference

Baseline comparisons:

- mlx-audio-swift (Swift MLX reference)
- Python MLX runtime for parity checks
- PyTorch DeepFilterNet reference output
