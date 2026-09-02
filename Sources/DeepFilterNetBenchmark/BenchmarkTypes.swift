import Foundation

// MARK: - Engine Identification

public enum StreamingEngineType: String, CaseIterable, Sendable {
    case mlxGPU = "mlx_gpu"
    case dpdfnetMLX = "dpdfnet_mlx"
    case dpdfnetMLXAccelerate = "dpdfnet_mlx_accelerate"
    case dpdfnetCoreML = "dpdfnet_coreml"
    case dpdfnetCoreMLExplicit = "dpdfnet_coreml_explicit"
    case dpdfnetCoreMLFP32 = "dpdfnet_coreml_fp32"
    case cpuAccelerate = "cpu_accelerate"
    case hybrid = "hybrid_compile_cpu"
    case coreML = "coreml_ane"

    public var displayName: String {
        switch self {
        case .mlxGPU: return "MLX GPU"
        case .dpdfnetMLX: return "DPDFNet MLX"
        case .dpdfnetMLXAccelerate: return "DPDFNet MLX + Accelerate"
        case .dpdfnetCoreML: return "DPDFNet Core ML"
        case .dpdfnetCoreMLExplicit: return "DPDFNet Core ML (explicit state)"
        case .dpdfnetCoreMLFP32: return "DPDFNet Core ML FP32"
        case .cpuAccelerate: return "CPU + Accelerate"
        case .hybrid: return "Hybrid (compile + CPU GRU)"
        case .coreML: return "DeepFilterNet3 Core ML"
        }
    }
}

// MARK: - Benchmark Results

public struct HopTiming: Sendable {
    public let hopIndex: Int
    public let hopCount: Int
    public let durationSeconds: Double

    public init(hopIndex: Int, hopCount: Int = 1, durationSeconds: Double) {
        self.hopIndex = hopIndex
        self.hopCount = hopCount
        self.durationSeconds = durationSeconds
    }

    public var durationPerHopSeconds: Double {
        durationSeconds / Double(max(1, hopCount))
    }
}

public struct StreamingBenchmarkResult: Sendable {
    public let engineType: StreamingEngineType
    public let audioLengthSeconds: Double
    public let totalHops: Int
    public let batchSize: Int
    public let catchUpBatchingSupported: Bool

    // Timing breakdown
    public let initTimeSeconds: Double
    public let startupTimeSeconds: Double    // First 2 hops
    public let steadyStatePerHopSeconds: Double  // Median of hops 3+
    public let totalStreamingTimeSeconds: Double
    public let perHopTimings: [HopTiming]

    // Derived metrics
    public var realtimeFactor: Double {
        guard totalStreamingTimeSeconds > 0 else { return 0 }
        return audioLengthSeconds / totalStreamingTimeSeconds
    }

    public var startupPerHopMs: Double {
        let startupHopCount = min(totalHops, 2 * max(1, batchSize))
        guard startupHopCount > 0 else { return 0 }
        return (startupTimeSeconds / Double(startupHopCount)) * 1000.0
    }

    public var steadyStatePerHopMs: Double {
        steadyStatePerHopSeconds * 1000.0
    }

    public init(
        engineType: StreamingEngineType,
        audioLengthSeconds: Double,
        totalHops: Int,
        batchSize: Int,
        catchUpBatchingSupported: Bool,
        initTimeSeconds: Double,
        startupTimeSeconds: Double,
        steadyStatePerHopSeconds: Double,
        totalStreamingTimeSeconds: Double,
        perHopTimings: [HopTiming]
    ) {
        self.engineType = engineType
        self.audioLengthSeconds = audioLengthSeconds
        self.totalHops = totalHops
        self.batchSize = batchSize
        self.catchUpBatchingSupported = catchUpBatchingSupported
        self.initTimeSeconds = initTimeSeconds
        self.startupTimeSeconds = startupTimeSeconds
        self.steadyStatePerHopSeconds = steadyStatePerHopSeconds
        self.totalStreamingTimeSeconds = totalStreamingTimeSeconds
        self.perHopTimings = perHopTimings
    }
}

public struct OfflineBenchmarkResult: Sendable {
    public let engineType: StreamingEngineType
    public let audioLengthSeconds: Double
    public let totalTimeSeconds: Double

    public var realtimeFactor: Double {
        guard totalTimeSeconds > 0 else { return 0 }
        return audioLengthSeconds / totalTimeSeconds
    }

    public init(
        engineType: StreamingEngineType,
        audioLengthSeconds: Double,
        totalTimeSeconds: Double
    ) {
        self.engineType = engineType
        self.audioLengthSeconds = audioLengthSeconds
        self.totalTimeSeconds = totalTimeSeconds
    }
}

// MARK: - Live Microphone Simulation

public struct LiveBenchmarkResult: Sendable {
    public let engineType: StreamingEngineType
    public let audioLengthSeconds: Double
    public let hopIntervalSeconds: Double
    public let totalHops: Int
    public let outputHopsDuringCapture: Int
    public let outputHopsTotal: Int
    public let deadlineMisses: Int
    public let catchUpEnabled: Bool
    public let catchUpBatchingSupported: Bool
    public let catchUpBatchCount: Int
    public let maximumCatchUpBatchSize: Int
    public let averageSubmissionBatchSize: Double
    public let processingLatencyP50Seconds: Double
    public let processingLatencyP95Seconds: Double
    public let processingLatencyP99Seconds: Double
    public let maximumProcessingLatencySeconds: Double
    public let queueDelayP95Seconds: Double
    public let maximumQueueDelaySeconds: Double
    public let finalQueueDelaySeconds: Double
    public let injectedStallHop: Int?
    public let injectedStallSeconds: Double
    public let recoveredAfterStall: Bool?
    public let recoveryHopCount: Int?
    public let recoveryTimeSeconds: Double?
    public let inputToOutputLatencyP50Seconds: Double?
    public let inputToOutputLatencyP95Seconds: Double?
    public let inputToOutputLatencyP99Seconds: Double?
    public let maximumInputToOutputLatencySeconds: Double?
    public let flushTimeSeconds: Double
    public let wallTimeSeconds: Double

    public var deadlineMissRate: Double {
        guard totalHops > 0 else { return 0 }
        return Double(deadlineMisses) / Double(totalHops)
    }

    /// Suitable for synchronous work on a 10 ms callback without relying on a
    /// worker queue or extra jitter buffer.
    public var isDirectCallbackCapable: Bool {
        outputHopsDuringCapture > 0
            && processingLatencyP99Seconds < hopIntervalSeconds
            && deadlineMissRate <= 0.01
    }

    /// Suitable for an asynchronous real-time worker with a bounded output
    /// buffer: its queue drains, including after the injected stall when used.
    public var isCatchUpCapable: Bool {
        let recovered = recoveredAfterStall ?? true
        return outputHopsDuringCapture > 0
            && finalQueueDelaySeconds < hopIntervalSeconds
            && recovered
    }

    /// A live engine must emit audio before end-of-stream and finish without a
    /// growing queue. A catch-up run must also recover after its injected stall.
    /// Quality equivalence is evaluated separately.
    public var isLiveCapable: Bool {
        isCatchUpCapable
    }

    public init(
        engineType: StreamingEngineType,
        audioLengthSeconds: Double,
        hopIntervalSeconds: Double,
        totalHops: Int,
        outputHopsDuringCapture: Int,
        outputHopsTotal: Int,
        deadlineMisses: Int,
        catchUpEnabled: Bool,
        catchUpBatchingSupported: Bool,
        catchUpBatchCount: Int,
        maximumCatchUpBatchSize: Int,
        averageSubmissionBatchSize: Double,
        processingLatencyP50Seconds: Double,
        processingLatencyP95Seconds: Double,
        processingLatencyP99Seconds: Double,
        maximumProcessingLatencySeconds: Double,
        queueDelayP95Seconds: Double,
        maximumQueueDelaySeconds: Double,
        finalQueueDelaySeconds: Double,
        injectedStallHop: Int?,
        injectedStallSeconds: Double,
        recoveredAfterStall: Bool?,
        recoveryHopCount: Int?,
        recoveryTimeSeconds: Double?,
        inputToOutputLatencyP50Seconds: Double?,
        inputToOutputLatencyP95Seconds: Double?,
        inputToOutputLatencyP99Seconds: Double?,
        maximumInputToOutputLatencySeconds: Double?,
        flushTimeSeconds: Double,
        wallTimeSeconds: Double
    ) {
        self.engineType = engineType
        self.audioLengthSeconds = audioLengthSeconds
        self.hopIntervalSeconds = hopIntervalSeconds
        self.totalHops = totalHops
        self.outputHopsDuringCapture = outputHopsDuringCapture
        self.outputHopsTotal = outputHopsTotal
        self.deadlineMisses = deadlineMisses
        self.catchUpEnabled = catchUpEnabled
        self.catchUpBatchingSupported = catchUpBatchingSupported
        self.catchUpBatchCount = catchUpBatchCount
        self.maximumCatchUpBatchSize = maximumCatchUpBatchSize
        self.averageSubmissionBatchSize = averageSubmissionBatchSize
        self.processingLatencyP50Seconds = processingLatencyP50Seconds
        self.processingLatencyP95Seconds = processingLatencyP95Seconds
        self.processingLatencyP99Seconds = processingLatencyP99Seconds
        self.maximumProcessingLatencySeconds = maximumProcessingLatencySeconds
        self.queueDelayP95Seconds = queueDelayP95Seconds
        self.maximumQueueDelaySeconds = maximumQueueDelaySeconds
        self.finalQueueDelaySeconds = finalQueueDelaySeconds
        self.injectedStallHop = injectedStallHop
        self.injectedStallSeconds = injectedStallSeconds
        self.recoveredAfterStall = recoveredAfterStall
        self.recoveryHopCount = recoveryHopCount
        self.recoveryTimeSeconds = recoveryTimeSeconds
        self.inputToOutputLatencyP50Seconds = inputToOutputLatencyP50Seconds
        self.inputToOutputLatencyP95Seconds = inputToOutputLatencyP95Seconds
        self.inputToOutputLatencyP99Seconds = inputToOutputLatencyP99Seconds
        self.maximumInputToOutputLatencySeconds = maximumInputToOutputLatencySeconds
        self.flushTimeSeconds = flushTimeSeconds
        self.wallTimeSeconds = wallTimeSeconds
    }
}

public struct BenchmarkSuite: Sendable {
    public let timestamp: String
    public let audioFile: String
    public let audioLengthSeconds: Double
    public let sampleRate: Int
    public let modelVersion: String
    public let offlineResults: [OfflineBenchmarkResult]
    public let streamingResults: [StreamingBenchmarkResult]
    public let liveResults: [LiveBenchmarkResult]

    public init(
        timestamp: String,
        audioFile: String,
        audioLengthSeconds: Double,
        sampleRate: Int,
        modelVersion: String,
        offlineResults: [OfflineBenchmarkResult],
        streamingResults: [StreamingBenchmarkResult],
        liveResults: [LiveBenchmarkResult] = []
    ) {
        self.timestamp = timestamp
        self.audioFile = audioFile
        self.audioLengthSeconds = audioLengthSeconds
        self.sampleRate = sampleRate
        self.modelVersion = modelVersion
        self.offlineResults = offlineResults
        self.streamingResults = streamingResults
        self.liveResults = liveResults
    }
}

// MARK: - JSON Encoding

extension BenchmarkSuite {
    public func toJSON() throws -> Data {
        var dict: [String: Any] = [
            "timestamp": timestamp,
            "audio_file": audioFile,
            "audio_length_seconds": audioLengthSeconds,
            "sample_rate": sampleRate,
            "model_version": modelVersion,
        ]

        var offlineArr = [[String: Any]]()
        for r in offlineResults {
            offlineArr.append([
                "engine": r.engineType.rawValue,
                "engine_display": r.engineType.displayName,
                "audio_length_seconds": r.audioLengthSeconds,
                "total_time_seconds": r.totalTimeSeconds,
                "realtime_factor": r.realtimeFactor,
            ])
        }
        dict["offline_results"] = offlineArr

        var streamArr = [[String: Any]]()
        for r in streamingResults {
            var entry: [String: Any] = [
                "engine": r.engineType.rawValue,
                "engine_display": r.engineType.displayName,
                "audio_length_seconds": r.audioLengthSeconds,
                "total_hops": r.totalHops,
                "batch_size": r.batchSize,
                "catch_up_batching_supported": r.catchUpBatchingSupported,
                "init_time_seconds": r.initTimeSeconds,
                "startup_time_seconds": r.startupTimeSeconds,
                "startup_per_hop_ms": r.startupPerHopMs,
                "steady_state_per_hop_ms": r.steadyStatePerHopMs,
                "total_streaming_time_seconds": r.totalStreamingTimeSeconds,
                "realtime_factor": r.realtimeFactor,
            ]
            let hopTimingsArr = r.perHopTimings.map {
                [
                    "hop": $0.hopIndex,
                    "hop_count": $0.hopCount,
                    "duration_ms": $0.durationSeconds * 1000.0,
                    "duration_per_hop_ms": $0.durationPerHopSeconds * 1000.0,
                ]
            }
            entry["per_hop_timings_ms"] = hopTimingsArr
            streamArr.append(entry)
        }
        dict["streaming_results"] = streamArr

        dict["live_results"] = liveResults.map { r in
            var entry: [String: Any] = [
                "engine": r.engineType.rawValue,
                "engine_display": r.engineType.displayName,
                "audio_length_seconds": r.audioLengthSeconds,
                "hop_interval_ms": r.hopIntervalSeconds * 1000.0,
                "total_hops": r.totalHops,
                "output_hops_during_capture": r.outputHopsDuringCapture,
                "output_hops_total": r.outputHopsTotal,
                "deadline_misses": r.deadlineMisses,
                "deadline_miss_rate": r.deadlineMissRate,
                "catch_up_enabled": r.catchUpEnabled,
                "catch_up_batching_supported": r.catchUpBatchingSupported,
                "catch_up_batch_count": r.catchUpBatchCount,
                "maximum_catch_up_batch_size": r.maximumCatchUpBatchSize,
                "average_submission_batch_size": r.averageSubmissionBatchSize,
                "processing_latency_p50_ms": r.processingLatencyP50Seconds * 1000.0,
                "processing_latency_p95_ms": r.processingLatencyP95Seconds * 1000.0,
                "processing_latency_p99_ms": r.processingLatencyP99Seconds * 1000.0,
                "maximum_processing_latency_ms": r.maximumProcessingLatencySeconds * 1000.0,
                "queue_delay_p95_ms": r.queueDelayP95Seconds * 1000.0,
                "maximum_queue_delay_ms": r.maximumQueueDelaySeconds * 1000.0,
                "final_queue_delay_ms": r.finalQueueDelaySeconds * 1000.0,
                "injected_stall_ms": r.injectedStallSeconds * 1000.0,
                "flush_time_ms": r.flushTimeSeconds * 1000.0,
                "wall_time_seconds": r.wallTimeSeconds,
                "is_direct_callback_capable": r.isDirectCallbackCapable,
                "is_catch_up_capable": r.isCatchUpCapable,
                "is_live_capable": r.isLiveCapable,
            ]
            if let value = r.inputToOutputLatencyP50Seconds { entry["input_to_output_latency_p50_ms"] = value * 1000.0 }
            if let value = r.inputToOutputLatencyP95Seconds { entry["input_to_output_latency_p95_ms"] = value * 1000.0 }
            if let value = r.inputToOutputLatencyP99Seconds { entry["input_to_output_latency_p99_ms"] = value * 1000.0 }
            if let value = r.maximumInputToOutputLatencySeconds { entry["maximum_input_to_output_latency_ms"] = value * 1000.0 }
            if let value = r.injectedStallHop { entry["injected_stall_hop"] = value }
            if let value = r.recoveredAfterStall { entry["recovered_after_stall"] = value }
            if let value = r.recoveryHopCount { entry["recovery_hop_count"] = value }
            if let value = r.recoveryTimeSeconds { entry["recovery_time_ms"] = value * 1000.0 }
            return entry
        }

        return try JSONSerialization.data(withJSONObject: dict, options: [.prettyPrinted, .sortedKeys])
    }
}
