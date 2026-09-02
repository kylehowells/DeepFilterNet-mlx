import DeepFilterNetMLX
import Foundation
import MLX

/// Wraps the existing MLX GPU streaming implementation for benchmarking.
public final class MLXStreamingEngine: StreamingEngine {
    public private(set) var engineType: StreamingEngineType = .mlxGPU
    public var supportsOffline: Bool { true }
    public private(set) var supportsCatchUpBatching: Bool = false

    private var streamer: DeepFilterNetModel.DeepFilterNetStreamer?
    private var model: DeepFilterNetModel?
    private let dpdfnetBackend: DPDFNetStreamingBackend

    public init(dpdfnetBackend: DPDFNetStreamingBackend = .accelerate) {
        self.dpdfnetBackend = dpdfnetBackend
    }

    public func prepare(model: DeepFilterNetModel) throws -> Double {
        let t0 = CFAbsoluteTimeGetCurrent()
        if model.modelVersion.hasPrefix("DPDFNet") {
            engineType = dpdfnetBackend == .accelerate
                ? .dpdfnetMLXAccelerate
                : .dpdfnetMLX
        } else {
            engineType = .mlxGPU
        }
        // Pure MLX can build several state-ordered hops into one lazy graph and
        // synchronize once. The Accelerate DPRNN path crosses the CPU/GPU
        // boundary inside every hop, so it cannot amortize those submissions.
        supportsCatchUpBatching = !model.modelVersion.hasPrefix("DPDFNet")
            || dpdfnetBackend == .mlx
        self.model = model
        model.configurePerformance(.throughput)
        if model.supportsStreaming {
            self.streamer = model.createStreamer(config: DeepFilterNetStreamingConfig(
                padEndFrames: 3,
                compensateDelay: true,
                enableStageSkipping: false,
                materializeEveryHops: 96,
                dpdfnetBackend: dpdfnetBackend
            ))
        } else {
            self.streamer = nil
        }
        return CFAbsoluteTimeGetCurrent() - t0
    }

    public func processHop(_ samples: [Float]) throws -> [Float] {
        guard let streamer else {
            throw BenchmarkError.engineNotPrepared
        }
        return try streamer.processChunk(samples)
    }

    public func processHops(_ hops: [[Float]]) throws -> [Float] {
        guard let streamer else {
            throw BenchmarkError.engineNotPrepared
        }
        guard !hops.isEmpty else { return [] }
        let sampleCount = hops.reduce(0) { $0 + $1.count }
        var contiguous = [Float]()
        contiguous.reserveCapacity(sampleCount)
        for hop in hops {
            contiguous.append(contentsOf: hop)
        }
        return try streamer.processChunk(contiguous)
    }

    public func flush() throws -> [Float] {
        guard let streamer else {
            throw BenchmarkError.engineNotPrepared
        }
        return try streamer.flush()
    }

    public func reset() {
        streamer?.reset()
    }

    public func enhanceOffline(_ audio: MLXArray, model: DeepFilterNetModel) throws -> MLXArray {
        model.configurePerformance(.throughput)
        return try model.enhance(audio)
    }
}

public enum BenchmarkError: Error, LocalizedError {
    case engineNotPrepared
    case coreMLModelNotFound(String)
    case unsupportedModelVersion

    public var errorDescription: String? {
        switch self {
        case .engineNotPrepared:
            return "Engine not prepared. Call prepare(model:) first."
        case .coreMLModelNotFound(let path):
            return "CoreML model not found at: \(path)"
        case .unsupportedModelVersion:
            return "This engine does not support the given model version."
        }
    }
}
