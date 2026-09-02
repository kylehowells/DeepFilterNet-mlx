# Developer scripts

These tools are for conversion, validation, profiling, and report generation.
They are not required by applications consuming the Swift package.

## Layout

- `Conversion`: PyTorch/ONNX checkpoint conversion to MLX and Core ML.
- `Benchmarking`: fidelity, throughput, catch-up, and live-clock benchmarks.
- `Visualization`: JSON report and chart generation.
- `Reference`: reference-inference helpers.

Run scripts from the repository root. Use `--help` for exact dependencies and
arguments. Scripts do not assume the author's filesystem. External source
checkouts, checkpoints, binaries, and test audio are supplied through command
line options or the documented `DFN_*`/`DPDFNET_*` environment variables.

Generated quality artifacts belong in `outputs/compare`; timing and latency
artifacts belong in `outputs/benchmark`. Each directory versions its canonical
reports and charts while ignoring temporary audio and exploratory runs.
