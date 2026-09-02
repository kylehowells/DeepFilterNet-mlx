# DPDFNet whole-file throughput

Input: `Extract-short.wav` (silence-padded to 60.000 seconds). RTF below 1 is faster than real time.

| Model | Implementation | Runs | Average | RTF | Speed | Quality |
|---|---|---:|---:|---:|---:|:---:|
| DPDFNet-4 | Official ONNX | 1 | 8.719 s | 0.1453 | 6.88x | Pass |
| DPDFNet-4 | Swift offline | 3 | 5.170 s | 0.0862 | 11.60x | Pass |
| DPDFNet-4 | Swift MLX + Accelerate | 3 | 23.796 s | 0.3966 | 2.52x | Pass |
| DPDFNet-4 | Swift MLX streaming | 3 | 23.079 s | 0.3847 | 2.60x | Pass |
| DPDFNet-4 | Swift Core ML FP32 | 3 | 13.953 s | 0.2326 | 4.30x | Pass |
| DPDFNet-8 48 kHz HR | Official ONNX | 1 | 22.464 s | 0.3744 | 2.67x | Pass |
| DPDFNet-8 48 kHz HR | Swift offline | 3 | 11.226 s | 0.1871 | 5.34x | Pass |
| DPDFNet-8 48 kHz HR | Swift MLX + Accelerate | 1 | 47.436 s | 0.7906 | 1.26x | Pass |
| DPDFNet-8 48 kHz HR | Swift MLX streaming | 1 | 40.209 s | 0.6701 | 1.49x | Pass |
| DPDFNet-8 48 kHz HR | Swift Core ML FP32 | 1 | 38.664 s | 0.6444 | 1.55x | Pass |
