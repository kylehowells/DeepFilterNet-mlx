# Core ML streaming quality

Compared `coreml_stream_10ms.wav` against `pytorch_cli.wav` on `input_extract_short_48k.wav`.

| Metric | Value |
|---|---:|
| audio_duration_seconds | 52.1276458 |
| compared_duration_seconds | 52.12 |
| sample_rate | 48000 |
| reference_samples | 2502127 |
| coreml_samples | 2501760 |
| correlation | 0.999993282 |
| mae | 0.000164979079 |
| mse | 1.13881512e-07 |
| rmse | 0.000337463338 |
| max_abs_error | 0.00628106296 |
| ser_db | 48.6544609 |
| reference_rms | 0.09140075 |
| coreml_rms | 0.0914354548 |
| rms_ratio | 1.00037968 |
| spectral_complex_mae | 1.5740552e-06 |
| spectrogram_db_mae | 5.86564016 |
| spectrogram_db_p95_abs_error | 31.1672592 |
| spectrogram_db_energy_weighted_mae | 0.0266321562 |
