# DPDFNet pure-MLX multi-hop tuning

Input: 10.000 seconds. Each batch size uses one warm-up and three measured runs.
Queued hops share one lazy MLX graph evaluation; this is not a single monolithic multi-hop Metal dispatch.

| Model | Hops/eval | Total | Steady per hop | Real-time speed |
|---|---:|---:|---:|---:|
| DPDFNet-4 | 1 | 4.991 s | 4.957 ms | 2.00x |
| DPDFNet-4 | 2 | 4.213 s | 4.174 ms | 2.37x |
| DPDFNet-4 | 4 | 4.070 s | 4.043 ms | 2.46x |
| DPDFNet-4 | 8 | 4.035 s | 4.000 ms | 2.48x |
| DPDFNet-8 48 kHz HR | 1 | 7.915 s | 7.844 ms | 1.26x |
| DPDFNet-8 48 kHz HR | 2 | 7.486 s | 7.377 ms | 1.34x |
| DPDFNet-8 48 kHz HR | 4 | 6.905 s | 6.679 ms | 1.45x |
| DPDFNet-8 48 kHz HR | 8 | 6.837 s | 6.733 ms | 1.46x |

Batching reduces dispatch/synchronization overhead but saturates by four to eight hops. It improves catch-up throughput, not normal one-hop callback latency.
