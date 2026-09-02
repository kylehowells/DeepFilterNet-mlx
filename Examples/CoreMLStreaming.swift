import DeepFilterNetCoreML

/// Minimal owner for a single real-time enhancement stream.
///
/// Create this before starting capture. Call `process` serially from the same
/// audio-processing context and pass exactly `hopSize` mono samples each time.
final class CallDenoiser {
    let sampleRate: Int
    let hopSize: Int
    let fixedDelayMilliseconds: Double

    private let streamer: DeepFilterNetCoreMLStreamer

    private init(streamer: DeepFilterNetCoreMLStreamer) {
        self.streamer = streamer
        sampleRate = streamer.sampleRate
        hopSize = streamer.hopSize
        fixedDelayMilliseconds = streamer.algorithmicDelayMilliseconds
    }

    static func load(
        variant: DeepFilterNetCoreMLVariant = .deepFilterNet3
    ) async throws -> CallDenoiser {
        let streamer = try await DeepFilterNetCoreMLStreamer.load(
            configuration: .init(variant: variant)
        )
        return CallDenoiser(streamer: streamer)
    }

    func process(_ monoHop: [Float]) throws -> [Float] {
        precondition(monoHop.count == hopSize)
        return try streamer.processHop(monoHop)
    }

    func finish() throws -> [Float] {
        try streamer.flush()
    }

    func reset() {
        streamer.reset()
    }
}

/// Whole-file/sample-array use through the same quality-qualified stateful path.
func enhanceCompleteSignal(
    _ monoSamples: [Float],
    variant: DeepFilterNetCoreMLVariant = .deepFilterNet3
) async throws -> [Float] {
    let streamer = try await DeepFilterNetCoreMLStreamer.load(
        configuration: .init(variant: variant)
    )
    return try streamer.enhance(monoSamples)
}
