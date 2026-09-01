# Live microphone benchmark: Mac and M1 iPad Pro

## Outcome

Use the MLX streaming engine for live dictation denoising.

On the target M1 iPad Pro, MLX used 5.33 ms at p99 of each 10 ms callback and
delivered filtered audio at 35.90 ms p99. The current CPU + Accelerate engine
used 8.53 ms at p99, leaving only 1.47 ms before the next callback. MLX therefore
leaves substantially more compute headroom for concurrent speech recognition,
while also retaining the best previously measured output agreement with the
PyTorch reference.

The existing Core ML artifact is not a streaming implementation. It accepts a
whole sequence and keeps GRU state internal, so the harness correctly buffers
all input until `flush()`. Calling it independently for every 10 ms hop would
reset recurrent state and would not be an acoustically valid alternative.

## Method

- Release builds on both platforms.
- The same 48 kHz mono WAV was replayed as 1,000 fixed 480-sample callbacks.
- Callbacks retained their original 10 ms wall-clock schedule, so overruns
  appeared as queue delay rather than shifting the simulated microphone clock.
- Eight unmeasured hops warmed model graphs and shaders before capture began.
- Capture-to-output latency includes DeepFilterNet's three-hop compensated
  streaming delay, processing, scheduling jitter, and backlog.
- Core ML used the bundled `DeepFilterNet3.mlmodelc`; MLX, CPU, and Hybrid used
  the same FP32 DeepFilterNet3 MLX weights.

Core ML was configured with `computeUnits = .all`, allowing ANE execution, but
this latency harness did not capture an execution-unit trace proving which
layers Core ML scheduled to the ANE.

## M1 iPad Pro results

Device: iPad Pro 12.9-inch (5th generation), M1.

| Engine | Compute p50 / p95 / p99 | Output p95 / p99 | Missed 10 ms deadlines | Flush | Live output |
|---|---:|---:|---:|---:|---|
| MLX GPU | 4.44 / 5.17 / **5.33 ms** | 35.73 / **35.90 ms** | 1 / 1,000 | 11.16 ms | Yes |
| CPU + Accelerate | 8.37 / 8.50 / **8.53 ms** | 38.68 / **38.74 ms** | 6 / 1,000 | 23.36 ms | Yes |
| Hybrid | 4.42 / 5.12 / **5.28 ms** | 35.71 / **35.83 ms** | 0 / 1,000 | 11.29 ms | Yes |
| Core ML + ANE | 0.005 / 0.029 / 0.037 ms buffering | 10,669.61 / 11,069.21 ms | 0 / 1,000 | 1,178.08 ms | **No** |

Core ML's tiny per-callback number only measures copying audio into its input
buffer. It produced zero of 997 expected in-capture output hops, ran its batch
prediction after the ten-second capture, and returned the entire output at once.

The experimental Hybrid row is effectively another MLX streamer configuration:
its current `processHop` delegates to the MLX streamer, and the extracted CPU GRU
weights are not used by the streaming path. Its 0.05 ms p99 advantage over the
production MLX configuration is too small to establish a separate architecture
choice.

## Mac validation results

Host: M1 Max Mac, 10 CPU cores, 64 GB. This run was completed before any device
execution.

| Engine | Compute p50 / p95 / p99 | Output p95 / p99 | Missed deadlines | Flush | Live output |
|---|---:|---:|---:|---:|---|
| MLX GPU | 3.77 / 5.43 / **6.88 ms** | 37.76 / **38.90 ms** | 5 / 1,000 | 10.35 ms | Yes |
| CPU + Accelerate | 7.87 / 8.30 / **8.85 ms** | 39.09 / **43.24 ms** | 15 / 1,000 | 24.48 ms | Yes |
| Hybrid | 3.93 / 5.42 / **6.14 ms** | 37.87 / **38.43 ms** | 1 / 1,000 | 9.06 ms | Yes |
| Core ML | 0.008 / 0.145 / 1.06 ms buffering | 36,948.31 / 37,347.91 ms | 270 / 1,000 | 27,006.35 ms | **No** |

The Mac Core ML runtime reported an E5 shape-propagation failure and took a much
slower fallback path. That does not change the decision because even the faster
iPad execution remains batch-only.

## Integration recommendation

Integrate the production MLX streamer behind a small audio-enhancement boundary:

1. Load and pre-warm it before dictation starts.
2. Feed 480-sample mono hops from a bounded queue; do not run inference directly
   on the real-time audio callback.
3. Forward each enhanced hop immediately to speech recognition.
4. Keep the raw microphone timestamp attached so end-to-end ASR latency can be
   measured through both stages.

Do not select the current CPU engine just to avoid GPU dispatch. On the iPad it
consumes about 85% of every callback budget versus 53% for MLX, before speech
recognition or other app work is included. Its convolution path also still
contains scalar Swift loops, so this result evaluates the implementation that
exists today rather than the theoretical ceiling of a future BNNS/fully
vectorized CPU port.

Do not integrate the current Core ML artifact into live dictation. Reconsider
Core ML only after converting a genuinely stateful model whose GRU hidden states
are explicit inputs and outputs, then run the same harness on that model.

This benchmark measures latency and scheduling predictability, not energy. A
final product validation should run DeepFilterNet and the intended speech
recognizer concurrently for a sustained thermal/power trace on the iPad. That
test can reveal GPU contention and battery cost, but the present latency data
already makes MLX the safest implementation to integrate first.
