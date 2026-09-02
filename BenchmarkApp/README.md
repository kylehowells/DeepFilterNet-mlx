# On-device live benchmark

This small iOS app replays a WAV file on a 10 ms microphone clock and compares
MLX GPU, Accelerate CPU, hybrid MLX, and Core ML. It measures compute p50/p95/p99,
callback deadline misses, queueing delay, and capture-to-filtered-output latency.

The model and sample assets are intentionally not committed. The setup script
downloads the published model automatically; provide a benchmark WAV and
generate the project with:

```bash
./prepare_assets.sh --audio /path/to/input.wav
```

Use local model snapshots instead of downloading when needed:

```bash
./prepare_assets.sh \
  --mlx-model-dir /path/to/DeepFilterNet3-MLX \
  --coreml-model-dir /path/to/DeepFilterNet3-CoreML \
  --audio /path/to/input.wav
```

The generated project uses generic bundle identifiers and no development team.
For a physical device, provide signing values while generating it:

```bash
./prepare_assets.sh \
  --bundle-id-prefix com.example \
  --development-team YOUR_TEAM_ID
```

Then run the `DeepFilterNetLiveBenchmark` Release scheme on the physical iOS or
iPadOS device being evaluated. The full machine-readable result is printed
between `DFN_BENCHMARK_JSON_BEGIN` and `DFN_BENCHMARK_JSON_END` in the device
console and saved as `Documents/benchmark-results.json` in the app container.

Before a device run, build and execute the `DeepFilterNetLiveBenchmarkMac`
Release scheme. It uses the same benchmark code and resources in a native macOS
app bundle, avoiding SwiftPM command-line tools' inability to locate MLX's Metal
shader resource bundle.

Core ML uses `DeepFilterNet3-Streaming.mlpackage`, a fixed-shape 10 ms graph with
all three GRU hidden states exposed as inputs and outputs. The app preserves
those states, causal convolution history, normalization state, spectrum
lookahead, and STFT overlap state between callbacks. It therefore emits audio
during capture rather than deferring a whole-sequence prediction to `flush()`.

The measured run uses an eight-hop pre-roll to compile and warm the selected
backend before the microphone clock starts. This models production use, where
the consuming application should prepare the filter before opening an audio
session. Cold setup is not included in callback latency.
