# Bug Report: Audio silenced/corrupted after ~90 seconds on long files

## Summary

When processing audio files longer than approximately 90 seconds, `deepfilternet-mlx` produces valid output for the first ~90 seconds but silences or corrupts the remaining audio. This results in no audible speech content after the 90-second mark.

## Steps to Reproduce

1. Take any WAV file longer than 2 minutes (tested with a 19-minute, 48kHz mono WAV)
2. Run:
   ```bash
   deepfilternet-mlx input.wav -o output.wav
   ```
3. Play back `output.wav` or run through a speech-to-text model

## Expected Behavior

The entire audio file should be denoised with speech preserved throughout.

## Actual Behavior

- First ~90 seconds: audio is correctly denoised, speech is preserved (verified via STT with WER comparable to original)
- After ~90 seconds: audio appears to be silenced/zeroed out. A speech-to-text model produces zero tokens for every 30-second chunk after this point.

## Evidence

Tested by transcribing 30-second chunks with Moonshine Streaming (tiny-fp16):

| Chunk | Time | Original (word count) | Denoised (word count) |
|-------|------|----------------------|----------------------|
| 0 | 0-30s | 94 words | 95 words |
| 1 | 30-60s | 81 words | 79 words |
| 2 | 60-90s | 104 words | 60 words |
| 3 | 90-120s | 112 words | **0 words** |
| 4 | 120-150s | 102 words | **0 words** |
| ... | ... | ... | **0 words** |
| 37 | 1110-1134s | 62 words | **0 words** |

Overall WER compared to a reference transcript:
- Original audio: **21.0%** WER
- Denoised audio: **94.1%** WER (due to all text missing after 90s)

## Audio Statistics

The denoised file has correct overall length and the initial samples show high correlation (0.96) with the original, confirming the issue is time-dependent, not a format/resampling problem.

## Environment

- macOS (Apple Silicon)
- Built from source with `swift build -c release`
- Model: `iky1e/DeepFilterNet3-MLX` (cached)
- Input: 48kHz mono PCM s16le WAV, 19 minutes
- Output: 48kHz mono PCM f32le WAV

## Possible Cause

This may be related to accumulated state in the streaming/offline processing pipeline. Possible areas to investigate:
- Internal buffer overflow or index wrapping after a certain number of frames
- Accumulated floating-point drift in the STFT/ISTFT overlap-add
- The `--materialize-every-hops` parameter (default 512) — MLX graph may grow too large, causing the computation to produce zeros or NaN after many hops

## Suggested Investigation

1. Try processing with `--materialize-every-hops 64` or `--materialize-every-hops 128` to see if more frequent graph materialization prevents the issue
2. Check if the issue occurs at exactly the same time point regardless of audio content
3. Add a diagnostic that prints RMS energy every N seconds of output to detect where silence begins

## Additional Note: Input Sample Rate

Separately, it would be useful for the CLI to detect the input file's sample rate and resample to 48kHz if needed (DeepFilterNet3 operates at 48kHz internally). Currently, passing a 16kHz file produces output but the results are poor since the model processes audio that has no content above 8kHz. A warning or automatic resampling would improve usability.
