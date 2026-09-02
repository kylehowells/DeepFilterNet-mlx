# Core ML API

`DeepFilterNetCoreML` is the production stateful Core ML library product. It is
independent of the benchmark target and supports three explicit profiles.

## Models

| Swift variant | Model | Rate / hop | Fixed delay | Default repository |
|---|---|---:|---:|---|
| `.deepFilterNet3` | DeepFilterNet3 | 48 kHz / 480 | 30 ms | [DeepFilterNet3-Streaming-CoreML](https://huggingface.co/iky1e/DeepFilterNet3-Streaming-CoreML) |
| `.dpdfNet4` | DPDFNet-4 | 16 kHz / 160 | 50 ms | [DPDFNet4-CoreML](https://huggingface.co/iky1e/DPDFNet4-CoreML) |
| `.dpdfNet8HighResolution` | DPDFNet-8 48 kHz HR | 48 kHz / 480 | 50 ms | [DPDFNet8-48kHz-HR-CoreML](https://huggingface.co/iky1e/DPDFNet8-48kHz-HR-CoreML) |

Every repository is self-contained and includes its Core ML package, matching
`config.json` and `model.safetensors`, required state data, licenses, conversion
report where applicable, and a SHA-256 manifest.

## Loading

```swift
import DeepFilterNetCoreML

let stream = try await DeepFilterNetCoreMLStreamer.load(
    configuration: .init(
        variant: .deepFilterNet3,
        source: .automatic,
        computeUnits: .all
    )
)
```

`.automatic` first checks conventional locations in the application bundle and
then downloads the variant's public Hugging Face repository. Downloads use
`swift-huggingface` and its standard `HubCache`. A private mirror can be selected
with `.huggingFace(repositoryID:revision:)` and `huggingFaceToken`.

Use `.local(directory)` for an already resolved snapshot. Use
`.bundle(bundle, subdirectory:)` when model assets ship with the application.
No production loader scans developer directories or assumes a Python cache
layout.

## Real-time processing

Prepare the model before starting the audio unit. `load` can download and Core
ML may compile a source package; neither operation belongs on an audio callback.
Once prepared, submit exactly `hopSize` mono `Float` samples per call:

```swift
precondition(input.count == stream.hopSize)
let output = try stream.processHop(input)
```

Startup calls may return fewer samples while fixed model lookahead fills. Append
the result to the playback queue when it is non-empty. Call `flush()` only at
end of stream. `reset()` starts a new independent stream.

`algorithmicDelayMilliseconds` reports fixed model/DSP delay and excludes Core
ML execution time, app jitter buffers, Audio Unit buffers, and device I/O.

## DPDFNet state modes

The public DPDFNet default is `.explicitFP32`. It is the only converted variant
that passes the strict official-output fidelity gate on both DPDFNet profiles.
`.explicit` and `.resident` remain available for controlled device experiments.
Resident state requires macOS 15 or iOS 18.

Core ML compute-unit choices are `.all`, `.cpuAndGPU`,
`.cpuAndNeuralEngine`, and `.cpuOnly`. `.all` is the default; Core ML retains
final placement authority.

## Whole-file processing

`enhance(_:)` processes a complete mono signal through the same stateful path
and returns exactly the input sample count:

```swift
let enhanced: [Float] = try stream.enhance(samples)
```

The caller must resample to `sampleRate` before processing.

## Threading

A streamer owns mutable recurrent and DSP state. Use one instance per audio
stream and serialize calls to `processHop`, `flush`, and `reset`. Do not share
one instance across simultaneous calls.
