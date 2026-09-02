# DPDFNet catch-up stress benchmark

Input: 10.000 seconds on a 10 ms live clock. A 50 ms scheduler stall is injected at hop 100; maximum submission size is six queued hops in this run.

| Model | Backend | p50 | p95 | Misses | Catch-up batches | Recovery | Final queue |
|---|---|---:|---:|---:|---:|---:|---:|
| DPDFNet-4 | Pure MLX | 9.116 ms | 13.827 ms | 557/1000 | 21 | 52.501 ms | 2.305 ms |
| DPDFNet-4 | MLX + Accelerate | 6.078 ms | 9.780 ms | 125/1000 | 2 | 36.093 ms | 0.000 ms |
| DPDFNet-8 48 kHz HR | Pure MLX | 9.380 ms | 16.765 ms | 583/1000 | 28 | 137.187 ms | 0.000 ms |
| DPDFNet-8 48 kHz HR | MLX + Accelerate | 9.034 ms | 9.688 ms | 65/1000 | 11 | 322.990 ms | 0.000 ms |

All paths recovered from the injected stall. Pure MLX advertises graph-level catch-up batching; the hybrid path can consume grouped queued hops but does not amortize its CPU/GPU boundary in the same way.
