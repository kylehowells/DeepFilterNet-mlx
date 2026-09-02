# Integration examples

`CoreMLStreaming.swift` shows the production model-loading API, a serial
10 ms call/video/audio callback wrapper, stream reset/flush handling, and
whole-signal enhancement.

Load the model before opening an Audio Unit or capture session. Model download
and Core ML compilation are setup work and must not run on a real-time callback.
Resample and downmix input before submitting it; each model exposes its required
`sampleRate` and `hopSize`.

Available model variants:

- `.deepFilterNet3`: 48 kHz, 480-sample hops, 30 ms fixed model/DSP delay.
- `.dpdfNet4`: 16 kHz, 160-sample hops, 50 ms fixed model/DSP delay.
- `.dpdfNet8HighResolution`: 48 kHz, 480-sample hops, 50 ms fixed model/DSP delay.

The processing methods are stateful. Use one streamer per audio stream and call
`processHop`, `flush`, and `reset` serially.
