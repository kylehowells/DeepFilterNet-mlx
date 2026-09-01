import Foundation

// MARK: - Engine Identification

public enum StreamingEngineType: String, CaseIterable, Sendable {
    case mlxGPU = "mlx_gpu"
    case cpuAccelerate = "cpu_accelerate"
    case hybrid = "hybrid_compile_cpu"
    case coreML = "coreml_ane"

    public var displayName: String {
        switch self {
        case .mlxGPU: return "MLX GPU"
        case .cpuAccelerate: return "CPU + Accelerate"
        case .hybrid: return "Hybrid (compile + CPU GRU)"
        case .coreML: return "CoreML + ANE"
        }
    }
}

// MARK: - Benchmark Results

public struct HopTiming: Sendable {
    public let hopIndex: Int
    public let durationSeconds: Double

    public init(hopIndex: Int, durationSeconds: Double) {
        self.hopIndex = hopIndex
        self.durationSeconds = durationSeconds
    }
}

public struct StreamingBenchmarkResult: Sendable {
    public let engineType: StreamingEngineType
    public let audioLengthSeconds: Double
    public let totalHops: Int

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
        guard totalHops >= 2 else { return startupTimeSeconds * 1000 }
        return (startupTimeSeconds / 2.0) * 1000.0
    }

    public var steadyStatePerHopMs: Double {
        steadyStatePerHopSeconds * 1000.0
    }

    public init(
        engineType: StreamingEngineType,
        audioLengthSeconds: Double,
        totalHops: Int,
        initTimeSeconds: Double,
        startupTimeSeconds: Double,
        steadyStatePerHopSeconds: Double,
        totalStreamingTimeSeconds: Double,
        perHopTimings: [HopTiming]
    ) {
        self.engineType = engineType
        self.audioLengthSeconds = audioLengthSeconds
        self.totalHops = totalHops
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
    public let processingLatencyP50Seconds: Double
    public let processingLatencyP95Seconds: Double
    public let processingLatencyP99Seconds: Double
    public let queueDelayP95Seconds: Double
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

    /// A live engine must emit audio before end-of-stream and keep its p99 work
    /// below the callback interval. Quality equivalence is evaluated separately.
    public var isLiveCapable: Bool {
        outputHopsDuringCapture > 0 && processingLatencyP99Seconds < hopIntervalSeconds
    }

    public init(
        engineType: StreamingEngineType,
        audioLengthSeconds: Double,
        hopIntervalSeconds: Double,
        totalHops: Int,
        outputHopsDuringCapture: Int,
        outputHopsTotal: Int,
        deadlineMisses: Int,
        processingLatencyP50Seconds: Double,
        processingLatencyP95Seconds: Double,
        processingLatencyP99Seconds: Double,
        queueDelayP95Seconds: Double,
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
        self.processingLatencyP50Seconds = processingLatencyP50Seconds
        self.processingLatencyP95Seconds = processingLatencyP95Seconds
        self.processingLatencyP99Seconds = processingLatencyP99Seconds
        self.queueDelayP95Seconds = queueDelayP95Seconds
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
                "init_time_seconds": r.initTimeSeconds,
                "startup_time_seconds": r.startupTimeSeconds,
                "startup_per_hop_ms": r.startupPerHopMs,
                "steady_state_per_hop_ms": r.steadyStatePerHopMs,
                "total_streaming_time_seconds": r.totalStreamingTimeSeconds,
                "realtime_factor": r.realtimeFactor,
            ]
            let hopTimingsArr = r.perHopTimings.map { ["hop": $0.hopIndex, "duration_ms": $0.durationSeconds * 1000.0] }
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
                "processing_latency_p50_ms": r.processingLatencyP50Seconds * 1000.0,
                "processing_latency_p95_ms": r.processingLatencyP95Seconds * 1000.0,
                "processing_latency_p99_ms": r.processingLatencyP99Seconds * 1000.0,
                "queue_delay_p95_ms": r.queueDelayP95Seconds * 1000.0,
                "flush_time_ms": r.flushTimeSeconds * 1000.0,
                "wall_time_seconds": r.wallTimeSeconds,
                "is_live_capable": r.isLiveCapable,
            ]
            if let value = r.inputToOutputLatencyP50Seconds { entry["input_to_output_latency_p50_ms"] = value * 1000.0 }
            if let value = r.inputToOutputLatencyP95Seconds { entry["input_to_output_latency_p95_ms"] = value * 1000.0 }
            if let value = r.inputToOutputLatencyP99Seconds { entry["input_to_output_latency_p99_ms"] = value * 1000.0 }
            if let value = r.maximumInputToOutputLatencySeconds { entry["maximum_input_to_output_latency_ms"] = value * 1000.0 }
            return entry
        }

        return try JSONSerialization.data(withJSONObject: dict, options: [.prettyPrinted, .sortedKeys])
    }
}
