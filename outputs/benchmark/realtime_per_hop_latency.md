# Real-time per-hop compute latency

This is the synchronous processing time after the streaming pipeline is full. It excludes fixed model/STFT buffering, queueing, and callback scheduling.

| Model and backend | Steady state | Startup | Under 10 ms |
|---|---:|---:|:---:|
| DeepFilterNet 3 - Core ML | 0.264 ms | 0.365 ms | Yes |
| DeepFilterNet 2 - MLX | 2.523 ms | 3.577 ms | Yes |
| DeepFilterNet 3 - MLX | 2.563 ms | 3.410 ms | Yes |
| DPDFNet-4 - Core ML FP32 | 3.686 ms | 4.171 ms | Yes |
| DPDFNet-4 - MLX + Accelerate | 6.038 ms | 10.078 ms | Yes |
| DPDFNet-8 48 kHz HR - Core ML FP32 | 6.326 ms | 7.067 ms | Yes |
| DeepFilterNet 3 - CPU Accelerate | 7.518 ms | 8.699 ms | Yes |
| DeepFilterNet 2 - CPU Accelerate | 7.699 ms | 8.056 ms | Yes |
| DPDFNet-8 48 kHz HR - MLX | 8.145 ms | 11.436 ms | Yes |
| DPDFNet-4 - MLX | 8.798 ms | 13.426 ms | Yes |
| DPDFNet-8 48 kHz HR - MLX + Accelerate | 8.999 ms | 9.401 ms | Yes |

DeepFilterNet 1 has no streaming implementation. DPDFNet Core ML uses the quality-qualified FP32 explicit-state graph; its fixed 50 ms algorithmic delay is intentionally excluded from these compute-latency values.
