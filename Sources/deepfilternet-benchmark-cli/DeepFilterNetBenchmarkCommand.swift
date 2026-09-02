import ArgumentParser
import DeepFilterNetBenchmark
import DeepFilterNetCoreML
import DeepFilterNetMLX
import Foundation
import MLX

@main
struct BenchmarkCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "deepfilternet-benchmark",
        abstract: "Benchmark DeepFilterNet streaming engines side by side"
    )

    @Argument(help: "Input audio file for benchmarking")
    var input: String

    @Option(name: .shortAndLong, help: "Model repo ID or local directory")
    var model: String = DeepFilterNetModel.defaultRepo

    @Option(name: .long, help: "HuggingFace token")
    var hfToken: String?

    @Option(name: .shortAndLong, help: "Output directory for results")
    var outputDir: String = "benchmark_results"

    @Option(name: .long, help: "Number of warmup runs")
    var warmup: Int = 1

    @Option(name: .long, help: "Number of measurement runs")
    var runs: Int = 3

    @Option(name: .long, help: "Streaming throughput batch sizes in hops (comma-separated)")
    var streamBatchSizes: String = "1"

    @Option(name: .long, help: "Engines to benchmark (comma-separated: mlx,dpdf-mlx,dpdf-accelerate,dpdf-coreml,dpdf-coreml-explicit,dpdf-coreml-fp32,cpu,hybrid,coreml or 'all')")
    var engines: String = "all"

    @Option(name: .long, help: "Directory containing the selected Core ML model assets (defaults to --model directory)")
    var coremlModelDir: String?

    @Option(name: .long, help: "Core ML compute units: all, cpuAndGPU, cpuAndNeuralEngine, cpuOnly")
    var coremlComputeUnits: String = "all"

    @Flag(name: .long, help: "Skip offline benchmarks")
    var skipOffline: Bool = false

    @Flag(name: .long, help: "Skip streaming benchmarks")
    var skipStreaming: Bool = false

    @Flag(name: .long, help: "Verbose output")
    var verbose: Bool = false

    @Flag(name: .long, help: "Save streaming output audio for quality comparison")
    var saveOutput: Bool = false

    @Flag(name: .long, help: "Pace input on a real microphone clock and measure capture-to-output latency")
    var live: Bool = false

    @Option(name: .long, help: "Maximum audio duration for the live-clock benchmark")
    var liveDuration: Double?

    @Flag(name: .long, help: "Batch already-queued hops when the live clock falls behind")
    var catchUp: Bool = false

    @Option(name: .long, help: "Maximum queued hops in one catch-up submission")
    var maxCatchUpHops: Int = 8

    @Option(name: .long, help: "Inject one scheduler stall at this zero-based hop")
    var injectStallHop: Int?

    @Option(name: .long, help: "Duration of the injected scheduler stall in milliseconds")
    var injectStallMs: Double = 0

    mutating func run() async throws {
        let inputURL = URL(fileURLWithPath: input).standardizedFileURL
        guard FileManager.default.fileExists(atPath: inputURL.path) else {
            throw ValidationError("Input file not found: \(inputURL.path)")
        }

        // Create output directory
        let outputDirURL = URL(fileURLWithPath: outputDir).standardizedFileURL
        try FileManager.default.createDirectory(at: outputDirURL, withIntermediateDirectories: true)

        print("=== DeepFilterNet Streaming Engine Benchmark ===")
        print()

        // Load model
        print("Loading model: \(model)")
        let modelRuntime = try await DeepFilterNetModel.fromPretrained(
            model, hfToken: hfToken, precision: .fp32
        )
        print("Model version: \(modelRuntime.modelVersion)")
        print()

        // Load audio
        print("Loading audio: \(inputURL.path)")
        let (sampleRate, audioMLX) = try AudioIO.loadMono(url: inputURL)
        var audioSamples = audioMLX.asType(.float32).asArray(Float.self)

        if sampleRate != modelRuntime.sampleRate {
            print("Resampling from \(sampleRate)Hz to \(modelRuntime.sampleRate)Hz...")
            audioSamples = try AudioIO.resample(audioSamples, from: sampleRate, to: modelRuntime.sampleRate)
        }

        let audioLength = Double(audioSamples.count) / Double(modelRuntime.sampleRate)
        let totalHops = audioSamples.count / modelRuntime.config.hopSize
        print(String(format: "Audio: %.1fs (%d samples, %d hops)", audioLength, audioSamples.count, totalHops))
        print()

        // Determine which engines to run
        let engineNames = engines.lowercased() == "all"
            ? ["mlx", "cpu", "hybrid", "coreml"]
            : engines.lowercased().split(separator: ",").map(String.init)
        let throughputBatchSizes = streamBatchSizes
            .split(separator: ",")
            .compactMap { Int(String($0).trimmingCharacters(in: .whitespaces)) }
            .map { max(1, $0) }
        guard !throughputBatchSizes.isEmpty else {
            throw ValidationError("--stream-batch-sizes must contain at least one positive integer")
        }
        guard let parsedCoreMLComputeUnits = DeepFilterNetCoreMLComputeUnits(
            rawValue: coremlComputeUnits
        ) else {
            throw ValidationError(
                "--coreml-compute-units must be all, cpuAndGPU, cpuAndNeuralEngine, or cpuOnly"
            )
        }
        let requestsCoreML = engineNames.contains {
            $0.trimmingCharacters(in: .whitespaces).contains("coreml")
        }
        let coreMLDirectory: URL
        if let coremlModelDir {
            coreMLDirectory = URL(fileURLWithPath: coremlModelDir).standardizedFileURL
        } else if requestsCoreML {
            let variant: DeepFilterNetCoreMLVariant
            switch modelRuntime.config.dpdfnetProfile {
            case "16khz": variant = .dpdfNet4
            case "48khz_hr": variant = .dpdfNet8HighResolution
            default: variant = .deepFilterNet3
            }
            coreMLDirectory = try await DeepFilterNetCoreMLModelLoader.resolve(
                variant: variant,
                token: hfToken
            )
        } else {
            coreMLDirectory = modelRuntime.modelDirectory
        }

        var engineInstances = [(String, StreamingEngine)]()
        for name in engineNames {
            switch name.trimmingCharacters(in: .whitespaces) {
            case "mlx":
                engineInstances.append(("MLX GPU", MLXStreamingEngine()))
            case "dpdf-mlx":
                engineInstances.append(("DPDFNet MLX", MLXStreamingEngine(dpdfnetBackend: .mlx)))
            case "dpdf-accelerate":
                engineInstances.append(("DPDFNet MLX + Accelerate", MLXStreamingEngine(dpdfnetBackend: .accelerate)))
            case "dpdf-coreml":
                engineInstances.append((
                    "DPDFNet Core ML",
                    DPDFNetCoreMLStreamingEngine(
                        modelDirectory: coreMLDirectory,
                        stateMode: .resident,
                        computeUnits: parsedCoreMLComputeUnits
                    )
                ))
            case "dpdf-coreml-explicit":
                engineInstances.append((
                    "DPDFNet Core ML explicit state",
                    DPDFNetCoreMLStreamingEngine(
                        modelDirectory: coreMLDirectory,
                        stateMode: .explicit,
                        computeUnits: parsedCoreMLComputeUnits
                    )
                ))
            case "dpdf-coreml-fp32":
                engineInstances.append((
                    "DPDFNet Core ML FP32",
                    DPDFNetCoreMLStreamingEngine(
                        modelDirectory: coreMLDirectory,
                        stateMode: .explicitFP32,
                        computeUnits: parsedCoreMLComputeUnits
                    )
                ))
            case "cpu":
                engineInstances.append(("CPU + Accelerate", CPUAccelerateEngine()))
            case "hybrid":
                engineInstances.append(("Hybrid", HybridStreamingEngine()))
            case "coreml":
                engineInstances.append((
                    "DeepFilterNet3 Core ML",
                    CoreMLStreamingEngine(
                        modelDirectory: coreMLDirectory,
                        computeUnits: parsedCoreMLComputeUnits
                    )
                ))
            default:
                print("Unknown engine: \(name), skipping")
            }
        }

        let runner = BenchmarkRunner(
            model: modelRuntime,
            audioSamples: audioSamples,
            sampleRate: modelRuntime.sampleRate
        )

        // Run benchmarks
        var offlineResults = [OfflineBenchmarkResult]()
        var streamingResults = [StreamingBenchmarkResult]()
        var liveResults = [LiveBenchmarkResult]()

        for (displayName, engine) in engineInstances {
            print("--- \(displayName) ---")

            if !skipOffline {
                do {
                    if let result = try runner.benchmarkOffline(
                        engine: engine,
                        warmupRuns: warmup,
                        measureRuns: runs,
                        verbose: verbose
                    ) {
                        offlineResults.append(result)
                    }
                } catch {
                    print("  Offline failed: \(error)")
                }
            }

            if !skipStreaming {
                for batchSize in throughputBatchSizes {
                    do {
                        let result = try runner.benchmarkStreaming(
                            engine: engine,
                            warmupRuns: warmup,
                            measureRuns: runs,
                            batchSize: batchSize,
                            verbose: verbose
                        )
                        streamingResults.append(result)
                    } catch {
                        print("  Streaming batch \(batchSize) failed: \(error)")
                    }
                }
            }

            if live {
                do {
                    let result = try runner.benchmarkLive(
                        engine: engine,
                        maximumDurationSeconds: liveDuration,
                        catchUpEnabled: catchUp,
                        maximumCatchUpHops: max(1, maxCatchUpHops),
                        injectedStallHop: injectStallHop,
                        injectedStallSeconds: max(0, injectStallMs) / 1000.0,
                        verbose: true
                    )
                    liveResults.append(result)
                } catch {
                    print("  Live benchmark failed: \(error)")
                }
            }

            print()
        }

        // Save output audio if requested
        if saveOutput {
            print("Saving streaming output for quality comparison...")
            for (displayName, engine) in engineInstances {
                for batchSize in throughputBatchSizes {
                    engine.reset()
                    do {
                        _ = try engine.prepare(model: modelRuntime)
                        var outputSamples = [Float]()
                        var offset = 0
                        let hopSize = modelRuntime.config.hopSize
                        while offset + hopSize <= audioSamples.count {
                            let available = (audioSamples.count - offset) / hopSize
                            let count = min(batchSize, available)
                            var hops = [[Float]]()
                            hops.reserveCapacity(count)
                            for _ in 0..<count {
                                hops.append(Array(audioSamples[offset..<(offset + hopSize)]))
                                offset += hopSize
                            }
                            outputSamples.append(contentsOf: try engine.processHops(hops))
                        }
                        if offset < audioSamples.count {
                            let remaining = audioSamples.count - offset
                            var finalHop = [Float](repeating: 0, count: hopSize)
                            finalHop.replaceSubrange(
                                0..<remaining,
                                with: audioSamples[offset..<audioSamples.count]
                            )
                            outputSamples.append(contentsOf: try engine.processHop(finalHop))
                        }
                        outputSamples.append(contentsOf: try engine.flush())
                        if outputSamples.count > audioSamples.count {
                            outputSamples.removeLast(outputSamples.count - audioSamples.count)
                        } else if outputSamples.count < audioSamples.count {
                            outputSamples.append(
                                contentsOf: repeatElement(
                                    0, count: audioSamples.count - outputSamples.count
                                )
                            )
                        }

                        let safeName = displayName.lowercased()
                            .replacingOccurrences(of: " ", with: "_")
                            .replacingOccurrences(of: "+", with: "")
                            .replacingOccurrences(of: "__", with: "_")
                        let outURL = outputDirURL.appendingPathComponent("output_\(safeName)_batch\(batchSize).wav")
                        let outMLX = MLXArray(outputSamples)
                        try AudioIO.saveMonoWav(samples: outMLX, sampleRate: Double(modelRuntime.sampleRate), url: outURL)
                        print("  \(displayName) batch \(batchSize) -> \(outURL.path) (\(outputSamples.count) samples)")
                    } catch {
                        print("  \(displayName) batch \(batchSize) output failed: \(error)")
                    }
                }
            }
            print()
        }

        // Generate timestamp
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let timestamp = formatter.string(from: Date())

        // Create suite
        let suite = BenchmarkSuite(
            timestamp: timestamp,
            audioFile: inputURL.lastPathComponent,
            audioLengthSeconds: audioLength,
            sampleRate: modelRuntime.sampleRate,
            modelVersion: modelRuntime.modelVersion,
            offlineResults: offlineResults,
            streamingResults: streamingResults,
            liveResults: liveResults
        )

        // Save JSON results
        let jsonURL = outputDirURL.appendingPathComponent("benchmark_\(timestamp).json")
        let jsonData = try suite.toJSON()
        try jsonData.write(to: jsonURL)
        print("Results saved to: \(jsonURL.path)")

        // Print summary
        printSummary(offlineResults: offlineResults, streamingResults: streamingResults, liveResults: liveResults)

        print()
        print("To generate graphs, run:")
        print("  python Scripts/Visualization/generate_benchmark_graphs.py \(jsonURL.path)")
    }

    func printSummary(offlineResults: [OfflineBenchmarkResult], streamingResults: [StreamingBenchmarkResult], liveResults: [LiveBenchmarkResult]) {
        print()
        print("=== SUMMARY ===")
        print()

        if !offlineResults.isEmpty {
            print("Offline Enhancement:")
            for r in offlineResults {
                let time = String(format: "%.3f", r.totalTimeSeconds)
                let rt = String(format: "%.1f", r.realtimeFactor)
                print("  \(r.engineType.displayName): \(time)s (\(rt)x RT)")
            }
            print()
        }

        if !streamingResults.isEmpty {
            print("Streaming Enhancement:")
            for r in streamingResults {
                let initT = String(format: "%.3f", r.initTimeSeconds)
                let startT = String(format: "%.3f", r.startupPerHopMs)
                let steadyT = String(format: "%.3f", r.steadyStatePerHopMs)
                let totalT = String(format: "%.3f", r.totalStreamingTimeSeconds)
                let rt = String(format: "%.1f", r.realtimeFactor)
                print("  \(r.engineType.displayName):")
                print("    Batch: \(r.batchSize) | Init: \(initT)s | Startup: \(startT)ms/hop | Steady: \(steadyT)ms/hop")
                print("    Total: \(totalT)s | RT: \(rt)x")
            }
            print()

            if let fastest = streamingResults.min(by: { $0.steadyStatePerHopSeconds < $1.steadyStatePerHopSeconds }) {
                let ms = String(format: "%.3f", fastest.steadyStatePerHopMs)
                print("Lowest steady-state latency: \(fastest.engineType.displayName) (\(ms)ms/hop)")
            }
            if let bestRT = streamingResults.max(by: { $0.realtimeFactor < $1.realtimeFactor }) {
                let rt = String(format: "%.1f", bestRT.realtimeFactor)
                print("Best overall throughput: \(bestRT.engineType.displayName) (\(rt)x realtime)")
            }
        }

        if !liveResults.isEmpty {
            print()
            print("Live Microphone Simulation:")
            for r in liveResults {
                let compute = String(format: "%.3f/%.3f/%.3f", r.processingLatencyP50Seconds * 1000.0, r.processingLatencyP95Seconds * 1000.0, r.processingLatencyP99Seconds * 1000.0)
                let output = r.inputToOutputLatencyP95Seconds.map { String(format: "%.3fms", $0 * 1000.0) } ?? "no output"
                let miss = String(format: "%.2f%%", r.deadlineMissRate * 100.0)
                print("  \(r.engineType.displayName): compute p50/p95/p99 \(compute)ms | output p95 \(output) | misses \(miss) | direct \(r.isDirectCallbackCapable ? "yes" : "no") | catch-up \(r.isCatchUpCapable ? "yes" : "no")")
            }
        }
    }
}
