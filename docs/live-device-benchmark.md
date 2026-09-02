# Live microphone benchmark

## Current Core ML result

Core ML now uses a genuine fixed-shape 10 ms state-transition model. Each call
accepts the current rolling feature context and all three GRU hidden states, and
returns one ERB mask, one set of deep-filter coefficients, and updated states.
Swift retains those states together with STFT overlap, normalization state,
spectrum history, and the two-frame model lookahead.

On the current Mac, the September 2 release-readiness run processed the
52.127625-second `Extract-short.wav` input in 1.494 seconds (34.9x real time),
with a 0.264 ms unpaced steady-state median. A separate 1,000-hop wall-clock
simulation produced audio throughout the capture:

| Measurement | Core ML result |
|---|---:|
| Compute p50 / p95 / p99 | 3.561 / 6.338 / 9.046 ms |
| Input-to-output p50 / p95 / p99 | 35.735 / 39.979 / 41.879 ms |
| Maximum compute | 25.816 ms |
| Missed 10 ms deadlines | 50 / 1,000 (5.00%) |
| Output hops during capture | 997 / 1,000 expected before flush |
| Flush | 4.547 ms |

The roughly 36-42 ms input-to-output result includes DeepFilterNet3's fixed
30 ms signal delay, Core ML compute, and scheduling jitter. Core ML was created
with `computeUnits = .all`; this permits Core ML to select CPU, GPU, or ANE, but
does not claim that every operation ran on the ANE.

Live-clock results are sensitive to concurrent host load. An earlier stable run
on the same Mac measured 1.574 / 3.691 / 5.622 ms compute p50 / p95 / p99 and
6 / 1,000 missed deadlines. The unpaced throughput result is reproducible model
execution speed; the paced rows capture end-to-end scheduler behavior and should
be remeasured on each target device.

The end-to-end output matches the official PyTorch CLI at 0.999993 correlation,
0.000165 MAE, 1.000380 RMS ratio, and 48.65 dB signal-to-error ratio. Detailed
metrics and plots are in the
[quality report](../outputs/compare/coreml_streaming_quality.md), and the
[raw benchmark](../outputs/benchmark/coreml_streaming_benchmark.json) is
versioned with the repository.

## Streaming design references

The implementation follows the official DeepFilterNet temporal contract:
causal feature history, two-frame convolution lookahead, five-frame deep-filter
history, and persistent recurrent state. It uses explicit Core ML tensor state
rather than buffering a complete sequence and predicting during `flush()`.

This repository uses explicit tensor states rather than `MLState`, retaining
the macOS 14/iOS 17 deployment targets and making state shape and ownership
visible in both the converter and Swift runtime.

## Method

- Release build on the current Mac.
- Full-file timing used a warmed model and measured the complete input.
- Live timing replayed 1,000 fixed 480-sample callbacks on their original 10 ms
  wall-clock schedule.
- Eight unmeasured hops warmed the graph before live capture.
- Capture-to-output latency includes fixed model delay, processing, scheduling
  jitter, and backlog.
- The source input is stereo 44.1 kHz and 52.127625 seconds long. `AudioIO`
  equal-channel downmixes it and resamples it to the model's 48 kHz input rate.

## Historical M1 iPad measurements

These rows predate the stateful Core ML conversion. They remain useful for MLX
and Accelerate, but the obsolete buffered Core ML row has been removed because
it did not measure streaming inference.

Device: iPad Pro 12.9-inch (5th generation), M1.

| Engine | Compute p50 / p95 / p99 | Output p95 / p99 | Missed 10 ms deadlines | Flush |
|---|---:|---:|---:|---:|
| MLX GPU | 4.44 / 5.17 / 5.33 ms | 35.73 / 35.90 ms | 1 / 1,000 | 11.16 ms |
| CPU + Accelerate | 8.37 / 8.50 / 8.53 ms | 38.68 / 38.74 ms | 6 / 1,000 | 23.36 ms |
| Hybrid | 4.42 / 5.12 / 5.28 ms | 35.71 / 35.83 ms | 0 / 1,000 | 11.29 ms |

No Core ML row is shown for this device because only measured results are
included.
