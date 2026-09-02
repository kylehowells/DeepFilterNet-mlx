# DPDFNet-4 Fidelity

Input: `<test-fixtures>/DeepFilterNet/sample-audio/Extract-short.wav`
Reference: `<model-assets>/DPDFNet/models/onnx/dpdfnet4.onnx`

| Variant | Pass | Corr | RMSE | Gain | Spec corr | Spec RMSE dB | Phase MAE rad |
|---|---:|---:|---:|---:|---:|---:|---:|
| swift_stream_coreml_fp32 | True | 0.99999999 | 0.00001004 | 0.99999747 | 0.99999980 | 0.0100 | 0.000018 |
