import DeepFilterNetMLX
import Foundation
import MLX

// MARK: - Benchmark Runner

public final class BenchmarkRunner {
    public let model: DeepFilterNetModel
    public let audioSamples: [Float]
    public let sampleRate: Int
    public let hopSize: Int

    public var audioLengthSeconds: Double {
        Double(audioSamples.count) / Double(sampleRate)
    }

    public init(model: DeepFilterNetModel, audioSamples: [Float], sampleRate: Int) {
        self.model = model
        self.audioSamples = audioSamples
        self.sampleRate = sampleRate
        self.hopSize = model.config.hopSize
    }

    // MARK: - Streaming Benchmark

    public func benchmarkStreaming(
        engine: StreamingEngine,
        warmupRuns: Int = 1,
        measureRuns: Int = 3,
        batchSize: Int = 1,
        verbose: Bool = true
    ) throws -> StreamingBenchmarkResult {
        if verbose {
            print("  [\(engine.engineType.displayName)] Preparing engine...")
        }

        // Prepare (load weights, build state)
        let initTime = try engine.prepare(model: model)
        if verbose {
            print(String(format: "  [\(engine.engineType.displayName)] Init: %.3fs", initTime))
        }

        // Warmup runs
        for w in 0..<warmupRuns {
            if verbose {
                print("  [\(engine.engineType.displayName)] Warmup \(w + 1)/\(warmupRuns)...")
            }
            engine.reset()
            _ = try runStreamingPass(engine: engine, batchSize: batchSize)
        }

        // Measurement runs
        var allTimings = [[HopTiming]]()
        var allTotals = [Double]()

        for r in 0..<measureRuns {
            if verbose {
                print("  [\(engine.engineType.displayName)] Measure \(r + 1)/\(measureRuns)...")
            }
            engine.reset()
            let (timings, totalTime) = try runStreamingPassTimed(
                engine: engine,
                batchSize: batchSize
            )
            allTimings.append(timings)
            allTotals.append(totalTime)
        }

        // Use the median run
        let medianIdx = allTotals.enumerated().sorted { $0.element < $1.element }[measureRuns / 2].offset
        let bestTimings = allTimings[medianIdx]
        let medianTotal = allTotals[medianIdx]

        // Calculate startup time (first 2 output-producing hops)
        let startupHops = bestTimings.prefix(min(2, bestTimings.count))
        let startupTime = startupHops.reduce(0.0) { $0 + $1.durationSeconds }

        // Calculate steady-state (median of hops after the first 2)
        let steadyHops = Array(bestTimings.dropFirst(2))
        let steadyPerHop: Double
        if steadyHops.isEmpty {
            let hopCount = startupHops.reduce(0) { $0 + $1.hopCount }
            steadyPerHop = startupTime / max(1, Double(hopCount))
        } else {
            let sorted = steadyHops.map(\.durationPerHopSeconds).sorted()
            steadyPerHop = sorted[sorted.count / 2]
        }

        let result = StreamingBenchmarkResult(
            engineType: engine.engineType,
            audioLengthSeconds: audioLengthSeconds,
            totalHops: bestTimings.reduce(0) { $0 + $1.hopCount },
            batchSize: max(1, batchSize),
            catchUpBatchingSupported: engine.supportsCatchUpBatching,
            initTimeSeconds: initTime,
            startupTimeSeconds: startupTime,
            steadyStatePerHopSeconds: steadyPerHop,
            totalStreamingTimeSeconds: medianTotal,
            perHopTimings: bestTimings
        )

        if verbose {
            print(String(format: "  [\(engine.engineType.displayName)] Batch: %d, Total: %.3fs, Startup: %.3fms/hop, Steady: %.3fms/hop, RT: %.1fx",
                         result.batchSize,
                         result.totalStreamingTimeSeconds,
                         result.startupPerHopMs,
                         result.steadyStatePerHopMs,
                         result.realtimeFactor))
        }

        return result
    }

    // MARK: - Offline Benchmark

    public func benchmarkOffline(
        engine: StreamingEngine,
        warmupRuns: Int = 1,
        measureRuns: Int = 3,
        verbose: Bool = true
    ) throws -> OfflineBenchmarkResult? {
        guard engine.supportsOffline else {
            if verbose {
                print("  [\(engine.engineType.displayName)] Skipping offline (not supported)")
            }
            return nil
        }

        // Prepare engine (load weights, compile model, etc.)
        let initTime = try engine.prepare(model: model)
        if verbose {
            print(String(format: "  [\(engine.engineType.displayName)] Offline init: %.3fs", initTime))
        }

        let audio = MLXArray(audioSamples)

        // Warmup
        for w in 0..<warmupRuns {
            if verbose {
                print("  [\(engine.engineType.displayName)] Offline warmup \(w + 1)/\(warmupRuns)...")
            }
            let result = try engine.enhanceOffline(audio, model: model)
            eval(result)
        }

        // Measure
        var times = [Double]()
        for r in 0..<measureRuns {
            if verbose {
                print("  [\(engine.engineType.displayName)] Offline measure \(r + 1)/\(measureRuns)...")
            }
            let t0 = CFAbsoluteTimeGetCurrent()
            let result = try engine.enhanceOffline(audio, model: model)
            eval(result)
            times.append(CFAbsoluteTimeGetCurrent() - t0)
        }

        let medianTime = times.sorted()[measureRuns / 2]
        let result = OfflineBenchmarkResult(
            engineType: engine.engineType,
            audioLengthSeconds: audioLengthSeconds,
            totalTimeSeconds: medianTime
        )

        if verbose {
            print(String(format: "  [\(engine.engineType.displayName)] Offline: %.3fs (%.1fx RT)",
                         result.totalTimeSeconds, result.realtimeFactor))
        }

        return result
    }

    // MARK: - Live Microphone Simulation

    /// Feed one hop on the microphone's real wall clock. If processing exceeds
    /// the hop interval, subsequent hops retain their original capture times so
    /// the resulting queue delay and input-to-output latency remain visible.
    public func benchmarkLive(
        engine: StreamingEngine,
        maximumDurationSeconds: Double? = nil,
        warmupHops: Int = 8,
        catchUpEnabled: Bool = false,
        maximumCatchUpHops: Int = 8,
        injectedStallHop: Int? = nil,
        injectedStallSeconds: Double = 0,
        verbose: Bool = true
    ) throws -> LiveBenchmarkResult {
        let availableHops = audioSamples.count / hopSize
        let requestedHops = maximumDurationSeconds.map {
            Int(($0 * Double(sampleRate)) / Double(hopSize))
        } ?? availableHops
        let totalHops = min(availableHops, max(1, requestedHops))
        let hopInterval = Double(hopSize) / Double(sampleRate)

        if verbose {
            print(String(format: "  [%@] Live clock: %d hops at %.3fms", engine.engineType.displayName, totalHops, hopInterval * 1000.0))
        }

        _ = try engine.prepare(model: model)
        if warmupHops > 0 {
            let silence = [Float](repeating: 0, count: hopSize)
            for _ in 0..<warmupHops {
                _ = try engine.processHop(silence)
            }
        }
        engine.reset()

        var processingTimes = [Double]()
        var queueDelays = [Double]()
        var outputLatencies = [Double]()
        var deadlineMisses = 0
        var outputSamplesSeen = 0
        var outputHopsDuringCapture = 0
        var submissionCount = 0
        var submittedHopCount = 0
        var catchUpBatchCount = 0
        var maximumBatchSize = 1
        var finalQueueDelay = 0.0
        var stallWasInjected = false
        var recoveryHopCount: Int?
        var recoveryTime: Double?
        var stallEndTime: Double?

        // Leave enough time for the first scheduled callback to establish a
        // clean time origin after preparation and reset.
        let scheduledStart = CFAbsoluteTimeGetCurrent() + 0.050

        var hopIndex = 0
        while hopIndex < totalHops {
            let captureTime = scheduledStart + Double(hopIndex) * hopInterval
            let now = CFAbsoluteTimeGetCurrent()
            if now < captureTime {
                Thread.sleep(forTimeInterval: captureTime - now)
            }

            if !stallWasInjected,
               injectedStallSeconds > 0,
               let injectedStallHop,
               hopIndex >= injectedStallHop {
                Thread.sleep(forTimeInterval: injectedStallSeconds)
                stallWasInjected = true
                stallEndTime = CFAbsoluteTimeGetCurrent()
            }

            let processingStart = CFAbsoluteTimeGetCurrent()
            let availableHopCount: Int
            if catchUpEnabled {
                let elapsed = max(0, processingStart - scheduledStart)
                let captured = min(
                    totalHops,
                    Int(floor(elapsed / hopInterval)) + 1
                )
                availableHopCount = max(1, captured - hopIndex)
            } else {
                availableHopCount = 1
            }
            let batchCount = min(
                totalHops - hopIndex,
                min(max(1, maximumCatchUpHops), availableHopCount)
            )
            var hops = [[Float]]()
            hops.reserveCapacity(batchCount)
            for batchOffset in 0..<batchCount {
                let inputHop = hopIndex + batchOffset
                let inputCaptureTime = scheduledStart + Double(inputHop) * hopInterval
                queueDelays.append(max(0, processingStart - inputCaptureTime))
                let offset = inputHop * hopSize
                hops.append(Array(audioSamples[offset..<(offset + hopSize)]))
            }
            let output = try engine.processHops(hops)
            let processingEnd = CFAbsoluteTimeGetCurrent()
            let processingTime = processingEnd - processingStart
            processingTimes.append(contentsOf: repeatElement(processingTime, count: batchCount))

            let nextHopIndex = hopIndex + batchCount
            let nextCaptureTime = scheduledStart + Double(nextHopIndex) * hopInterval
            finalQueueDelay = max(0, processingEnd - nextCaptureTime)
            if stallWasInjected,
               recoveryHopCount == nil,
               finalQueueDelay < hopInterval,
               let injectedStallHop {
                recoveryHopCount = max(0, nextHopIndex - injectedStallHop)
                if let stallEndTime {
                    recoveryTime = max(0, processingEnd - stallEndTime)
                }
            }

            for batchOffset in 0..<batchCount {
                let inputHop = hopIndex + batchOffset
                let inputCaptureTime = scheduledStart + Double(inputHop) * hopInterval
                if processingEnd > inputCaptureTime + hopInterval {
                    deadlineMisses += 1
                }
            }
            submissionCount += 1
            submittedHopCount += batchCount
            maximumBatchSize = max(maximumBatchSize, batchCount)
            if batchCount > 1 {
                catchUpBatchCount += 1
            }

            appendOutputLatencies(
                outputSampleCount: output.count,
                outputSamplesSeen: &outputSamplesSeen,
                outputLatencies: &outputLatencies,
                outputTimestamp: processingEnd,
                scheduledStart: scheduledStart,
                totalInputSamples: totalHops * hopSize,
                hopInterval: hopInterval
            )
            outputHopsDuringCapture = outputSamplesSeen / hopSize
            hopIndex += batchCount
        }

        let flushStart = CFAbsoluteTimeGetCurrent()
        let tail = try engine.flush()
        let flushEnd = CFAbsoluteTimeGetCurrent()
        appendOutputLatencies(
            outputSampleCount: tail.count,
            outputSamplesSeen: &outputSamplesSeen,
            outputLatencies: &outputLatencies,
            outputTimestamp: flushEnd,
            scheduledStart: scheduledStart,
            totalInputSamples: totalHops * hopSize,
            hopInterval: hopInterval
        )

        let result = LiveBenchmarkResult(
            engineType: engine.engineType,
            audioLengthSeconds: Double(totalHops * hopSize) / Double(sampleRate),
            hopIntervalSeconds: hopInterval,
            totalHops: totalHops,
            outputHopsDuringCapture: outputHopsDuringCapture,
            outputHopsTotal: min(totalHops, outputSamplesSeen / hopSize),
            deadlineMisses: deadlineMisses,
            catchUpEnabled: catchUpEnabled,
            catchUpBatchingSupported: engine.supportsCatchUpBatching,
            catchUpBatchCount: catchUpBatchCount,
            maximumCatchUpBatchSize: maximumBatchSize,
            averageSubmissionBatchSize: Double(submittedHopCount) / Double(max(1, submissionCount)),
            processingLatencyP50Seconds: percentile(processingTimes, 0.50) ?? 0,
            processingLatencyP95Seconds: percentile(processingTimes, 0.95) ?? 0,
            processingLatencyP99Seconds: percentile(processingTimes, 0.99) ?? 0,
            maximumProcessingLatencySeconds: processingTimes.max() ?? 0,
            queueDelayP95Seconds: percentile(queueDelays, 0.95) ?? 0,
            maximumQueueDelaySeconds: queueDelays.max() ?? 0,
            finalQueueDelaySeconds: finalQueueDelay,
            injectedStallHop: stallWasInjected ? injectedStallHop : nil,
            injectedStallSeconds: stallWasInjected ? injectedStallSeconds : 0,
            recoveredAfterStall: stallWasInjected ? recoveryHopCount != nil : nil,
            recoveryHopCount: recoveryHopCount,
            recoveryTimeSeconds: recoveryTime,
            inputToOutputLatencyP50Seconds: percentile(outputLatencies, 0.50),
            inputToOutputLatencyP95Seconds: percentile(outputLatencies, 0.95),
            inputToOutputLatencyP99Seconds: percentile(outputLatencies, 0.99),
            maximumInputToOutputLatencySeconds: outputLatencies.max(),
            flushTimeSeconds: flushEnd - flushStart,
            wallTimeSeconds: flushEnd - scheduledStart
        )

        if verbose {
            let outputP95 = result.inputToOutputLatencyP95Seconds.map { String(format: "%.3fms", $0 * 1000.0) } ?? "no output"
            let recovery = result.recoveredAfterStall.map { $0 ? "yes" : "no" } ?? "n/a"
            print(String(format: "  [%@] Live: compute p50/p95/p99 %.3f/%.3f/%.3fms, output p95 %@, misses %d/%d, catch-up batches %d (max %d), final queue %.3fms, recovered %@, live %@",
                         engine.engineType.displayName,
                         result.processingLatencyP50Seconds * 1000.0,
                         result.processingLatencyP95Seconds * 1000.0,
                         result.processingLatencyP99Seconds * 1000.0,
                         outputP95,
                         result.deadlineMisses,
                         result.totalHops,
                         result.catchUpBatchCount,
                         result.maximumCatchUpBatchSize,
                         result.finalQueueDelaySeconds * 1000.0,
                         recovery,
                         result.isLiveCapable ? "yes" : "no"))
        }

        return result
    }

    // MARK: - Helpers

    /// Run streaming pass, discard output, return output sample count
    private func runStreamingPass(engine: StreamingEngine, batchSize: Int) throws -> Int {
        var offset = 0
        var totalOut = 0
        let batchSize = max(1, batchSize)
        while offset + hopSize <= audioSamples.count {
            let availableHops = (audioSamples.count - offset) / hopSize
            let currentBatch = min(batchSize, availableHops)
            var hops = [[Float]]()
            hops.reserveCapacity(currentBatch)
            for _ in 0..<currentBatch {
                hops.append(Array(audioSamples[offset..<(offset + hopSize)]))
                offset += hopSize
            }
            let out = try engine.processHops(hops)
            totalOut += out.count
        }
        let tail = try engine.flush()
        totalOut += tail.count
        return totalOut
    }

    /// Run streaming pass with per-hop timing
    private func runStreamingPassTimed(
        engine: StreamingEngine,
        batchSize: Int
    ) throws -> ([HopTiming], Double) {
        var timings = [HopTiming]()
        var offset = 0
        var hopIdx = 0

        let totalStart = CFAbsoluteTimeGetCurrent()

        let batchSize = max(1, batchSize)
        while offset + hopSize <= audioSamples.count {
            let availableHops = (audioSamples.count - offset) / hopSize
            let currentBatch = min(batchSize, availableHops)
            var hops = [[Float]]()
            hops.reserveCapacity(currentBatch)
            for _ in 0..<currentBatch {
                hops.append(Array(audioSamples[offset..<(offset + hopSize)]))
                offset += hopSize
            }
            let t0 = CFAbsoluteTimeGetCurrent()
            let out = try engine.processHops(hops)
            let dt = CFAbsoluteTimeGetCurrent() - t0

            // Only record hops that produce output (skip initial buffering)
            if !out.isEmpty {
                timings.append(HopTiming(
                    hopIndex: hopIdx,
                    hopCount: currentBatch,
                    durationSeconds: dt
                ))
                hopIdx += currentBatch
            }
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        _ = try engine.flush()
        let flushDt = CFAbsoluteTimeGetCurrent() - t0
        if flushDt > 0.0001 {
            timings.append(HopTiming(hopIndex: hopIdx, hopCount: 1, durationSeconds: flushDt))
        }

        let totalTime = CFAbsoluteTimeGetCurrent() - totalStart
        return (timings, totalTime)
    }

    private func appendOutputLatencies(
        outputSampleCount: Int,
        outputSamplesSeen: inout Int,
        outputLatencies: inout [Double],
        outputTimestamp: Double,
        scheduledStart: Double,
        totalInputSamples: Int,
        hopInterval: Double
    ) {
        let previousCompleteHops = outputSamplesSeen / hopSize
        outputSamplesSeen = min(totalInputSamples, outputSamplesSeen + outputSampleCount)
        let completeHops = outputSamplesSeen / hopSize
        guard completeHops > previousCompleteHops else { return }

        for outputHop in previousCompleteHops..<completeHops {
            let captureTimestamp = scheduledStart + Double(outputHop) * hopInterval
            outputLatencies.append(max(0, outputTimestamp - captureTimestamp))
        }
    }

    private func percentile(_ values: [Double], _ quantile: Double) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let position = quantile * Double(sorted.count - 1)
        let lower = Int(floor(position))
        let upper = Int(ceil(position))
        guard lower != upper else { return sorted[lower] }
        let fraction = position - Double(lower)
        return sorted[lower] + (sorted[upper] - sorted[lower]) * fraction
    }
}
