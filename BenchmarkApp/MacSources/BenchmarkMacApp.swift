import AppKit
import DeepFilterNetBenchmark
import DeepFilterNetMLX

@main
final class BenchmarkMacApp: NSObject, NSApplicationDelegate {
    static func main() {
        let application = NSApplication.shared
        let delegate = BenchmarkMacApp()
        application.delegate = delegate
        application.run()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        Task(priority: .userInitiated) {
            do {
                try await self.runBenchmark()
                NSApplication.shared.terminate(nil)
            } catch {
                print("DFN_BENCHMARK_FAILED: \(error)")
                NSApplication.shared.terminate(nil)
            }
        }
    }

    private func runBenchmark() async throws {
        guard let modelDirectory = Bundle.main.url(forResource: "DeepFilterNet3-MLX", withExtension: nil),
              let audioURL = Bundle.main.url(forResource: "input", withExtension: "wav") else {
            throw BenchmarkMacError.missingResources
        }

        let model = try await DeepFilterNetModel.fromPretrained(modelDirectory.path, precision: .fp32)
        let (sampleRate, audio) = try AudioIO.loadMono(url: audioURL, targetSampleRate: model.sampleRate)
        let runner = BenchmarkRunner(
            model: model,
            audioSamples: audio.asType(.float32).asArray(Float.self),
            sampleRate: sampleRate
        )
        guard let resourceDirectory = Bundle.main.resourceURL else {
            throw BenchmarkMacError.missingResources
        }
        let engines: [StreamingEngine] = [
            MLXStreamingEngine(),
            CPUAccelerateEngine(),
            HybridStreamingEngine(),
            CoreMLStreamingEngine(modelDirectory: resourceDirectory),
        ]
        var results = [LiveBenchmarkResult]()

        for engine in engines {
            print("Running \(engine.engineType.displayName)…")
            results.append(try runner.benchmarkLive(engine: engine, maximumDurationSeconds: 10, verbose: true))
        }

        let suite = BenchmarkSuite(
            timestamp: ISO8601DateFormatter().string(from: Date()),
            audioFile: audioURL.lastPathComponent,
            audioLengthSeconds: 10,
            sampleRate: sampleRate,
            modelVersion: model.modelVersion,
            offlineResults: [],
            streamingResults: [],
            liveResults: results
        )
        print("DFN_BENCHMARK_JSON_BEGIN")
        print(String(data: try suite.toJSON(), encoding: .utf8) ?? "{}")
        print("DFN_BENCHMARK_JSON_END")
    }
}

enum BenchmarkMacError: Error {
    case missingResources
}
