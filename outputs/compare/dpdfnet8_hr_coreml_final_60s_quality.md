# DPDFNet-8 48 kHz HR Fidelity

Input: `<test-fixtures>/DeepFilterNet/sample-audio/Extract-short.wav`
Reference: `<model-assets>/DPDFNet/models/onnx/dpdfnet8_48khz_hr.onnx`

| Variant | Pass | Corr | RMSE | Gain | Spec corr | Spec RMSE dB | Phase MAE rad |
|---|---:|---:|---:|---:|---:|---:|---:|
| swift_stream_coreml_fp32 | True | 0.99999966 | 0.00007115 | 1.00002449 | 0.99996813 | 0.0855 | 0.000383 |
