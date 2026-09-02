import Darwin
import DeepFilterNetBenchmark
import DeepFilterNetMLX
import UIKit

@main
final class AppDelegate: UIResponder, UIApplicationDelegate {
    var window: UIWindow?

    func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil
    ) -> Bool {
        let controller = BenchmarkViewController()
        let window = UIWindow(frame: UIScreen.main.bounds)
        window.rootViewController = controller
        self.window = window
        window.makeKeyAndVisible()
        controller.start()
        return true
    }
}

final class BenchmarkViewController: UIViewController {
    private let textView = UITextView()

    override func viewDidLoad() {
        super.viewDidLoad()
        self.view.backgroundColor = .systemBackground
        self.textView.isEditable = false
        self.textView.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        self.textView.frame = self.view.bounds.insetBy(dx: 12, dy: 12)
        self.textView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        self.textView.text = "Preparing on-device benchmark…\n"
        self.view.addSubview(self.textView)
    }

    func start() {
        Task(priority: .userInitiated) {
            do {
                try await self.runBenchmark()
            } catch {
                await MainActor.run {
                    self.append("FAILED: \(error)")
                }
                print("DFN_BENCHMARK_FAILED: \(error)")
            }
        }
    }

    private func runBenchmark() async throws {
        guard let modelDirectory = Bundle.main.url(forResource: "DeepFilterNet3-MLX", withExtension: nil),
              let audioURL = Bundle.main.url(forResource: "input", withExtension: "wav") else {
            throw BenchmarkAppError.missingResources
        }

        let model = try await DeepFilterNetModel.fromPretrained(modelDirectory.path, precision: .fp32)
        let (sampleRate, audio) = try AudioIO.loadMono(url: audioURL, targetSampleRate: model.sampleRate)
        let runner = BenchmarkRunner(
            model: model,
            audioSamples: audio.asType(.float32).asArray(Float.self),
            sampleRate: sampleRate
        )
        guard let resourceDirectory = Bundle.main.resourceURL else {
            throw BenchmarkAppError.missingResources
        }
        let engines: [StreamingEngine] = [
            MLXStreamingEngine(),
            CPUAccelerateEngine(),
            HybridStreamingEngine(),
            CoreMLStreamingEngine(modelDirectory: resourceDirectory),
        ]
        var results = [LiveBenchmarkResult]()
        let documentsURL = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let resultsURL = documentsURL.appendingPathComponent("benchmark-results.json")
        let progressURL = documentsURL.appendingPathComponent("benchmark-progress.txt")

        for engine in engines {
            try "Starting \(engine.engineType.displayName)\n".write(to: progressURL, atomically: true, encoding: .utf8)
            await MainActor.run { self.append("Running \(engine.engineType.displayName)…") }
            let result = try runner.benchmarkLive(engine: engine, maximumDurationSeconds: 10, verbose: true)
            results.append(result)
            let checkpoint = BenchmarkSuite(
                timestamp: ISO8601DateFormatter().string(from: Date()),
                audioFile: audioURL.lastPathComponent,
                audioLengthSeconds: 10,
                sampleRate: sampleRate,
                modelVersion: model.modelVersion,
                offlineResults: [],
                streamingResults: [],
                liveResults: results
            )
            try checkpoint.toJSON().write(to: resultsURL, options: .atomic)
            try "Completed \(engine.engineType.displayName)\n".write(to: progressURL, atomically: true, encoding: .utf8)
            await MainActor.run { self.append(self.summary(result)) }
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
        let jsonData = try suite.toJSON()
        let json = String(data: jsonData, encoding: .utf8) ?? "{}"
        try jsonData.write(to: resultsURL, options: .atomic)
        print("DFN_BENCHMARK_JSON_BEGIN")
        print(json)
        print("DFN_BENCHMARK_JSON_END")
        await MainActor.run { self.append("Complete. Results saved to benchmark-results.json.") }
        fflush(stdout)
        exit(EXIT_SUCCESS)
    }

    @MainActor
    private func append(_ line: String) {
        self.textView.text.append("\(line)\n")
    }

    private func summary(_ result: LiveBenchmarkResult) -> String {
        let outputP95 = result.inputToOutputLatencyP95Seconds.map { String(format: "%.2f", $0 * 1000) } ?? "n/a"
        return String(
            format: "%@: compute p99 %.2fms, output p95 %@ms, misses %.2f%%, live %@",
            result.engineType.displayName,
            result.processingLatencyP99Seconds * 1000,
            outputP95,
            result.deadlineMissRate * 100,
            result.isLiveCapable ? "yes" : "no"
        )
    }
}

enum BenchmarkAppError: Error {
    case missingResources
}
