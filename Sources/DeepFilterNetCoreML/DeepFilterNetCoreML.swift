import DeepFilterNetMLX
import Foundation
import HuggingFace

/// Core ML model profiles supported by the production streaming runtime.
public enum DeepFilterNetCoreMLVariant: String, CaseIterable, Sendable {
    /// DeepFilterNet3 at 48 kHz with a 480-sample (10 ms) hop.
    case deepFilterNet3 = "deepfilternet3"
    /// DPDFNet-4 at 16 kHz with a 160-sample (10 ms) hop.
    case dpdfNet4 = "dpdfnet4"
    /// DPDFNet-8 high-resolution at 48 kHz with a 480-sample (10 ms) hop.
    case dpdfNet8HighResolution = "dpdfnet8-48khz-hr"

    /// Default public Hugging Face repository containing the complete runtime assets.
    public var defaultRepositoryID: String {
        switch self {
        case .deepFilterNet3: return "iky1e/DeepFilterNet3-Streaming-CoreML"
        case .dpdfNet4: return "iky1e/DPDFNet4-CoreML"
        case .dpdfNet8HighResolution: return "iky1e/DPDFNet8-48kHz-HR-CoreML"
        }
    }

    /// Required input and output sample rate.
    public var sampleRate: Int {
        switch self {
        case .dpdfNet4: return 16_000
        case .deepFilterNet3, .dpdfNet8HighResolution: return 48_000
        }
    }

    /// Number of mono samples in one 10 ms streaming hop.
    public var hopSize: Int { sampleRate / 100 }

    /// Fixed model and overlap-add delay, excluding inference time and app buffering.
    public var algorithmicDelaySamples: Int {
        switch self {
        case .deepFilterNet3: return 1_440
        case .dpdfNet4: return 800
        case .dpdfNet8HighResolution: return 2_400
        }
    }

    /// Fixed model and overlap-add delay in milliseconds.
    public var algorithmicDelayMilliseconds: Double {
        Double(algorithmicDelaySamples) * 1_000 / Double(sampleRate)
    }

    fileprivate var requiredModelStem: String {
        switch self {
        case .deepFilterNet3: return "DeepFilterNet3-Streaming"
        case .dpdfNet4: return "DPDFNet4-Streaming-FP32"
        case .dpdfNet8HighResolution: return "DPDFNet8-48kHz-HR-Streaming-FP32"
        }
    }

    fileprivate var snapshotFiles: [String] {
        let packageStems: [String]
        switch self {
        case .deepFilterNet3:
            packageStems = ["DeepFilterNet3-Streaming"]
        case .dpdfNet4:
            packageStems = [
                "DPDFNet4-Streaming-FP32",
                "DPDFNet4-Streaming",
                "DPDFNet4-Streaming-State",
            ]
        case .dpdfNet8HighResolution:
            packageStems = [
                "DPDFNet8-48kHz-HR-Streaming-FP32",
                "DPDFNet8-48kHz-HR-Streaming",
                "DPDFNet8-48kHz-HR-Streaming-State",
            ]
        }
        var files = packageStems.flatMap { stem in
            [
                "\(stem).mlpackage/Manifest.json",
                "\(stem).mlpackage/Data/com.apple.CoreML/model.mlmodel",
                "\(stem).mlpackage/Data/com.apple.CoreML/weights/weight.bin",
            ]
        }
        files += ["config.json", "model.safetensors"]
        switch self {
        case .deepFilterNet3:
            files.append("auxiliary.npz")
        case .dpdfNet4:
            files.append("DPDFNet4-initial-state-f32.bin")
        case .dpdfNet8HighResolution:
            files.append("DPDFNet8-48kHz-HR-initial-state-f32.bin")
        }
        return files
    }
}

/// Location used to resolve a complete Core ML model snapshot.
public enum DeepFilterNetCoreMLModelSource {
    /// Prefer app-bundled assets, then download the profile's default Hugging Face repository.
    case automatic
    /// Resolve the complete model snapshot from Hugging Face.
    case huggingFace(repositoryID: String, revision: String = "main")
    /// Load an already downloaded model directory.
    case local(URL)
    /// Load a model directory from an application or framework bundle.
    case bundle(Bundle, subdirectory: String? = nil)
}

/// Model-loading and execution options for ``DeepFilterNetCoreMLStreamer``.
public struct DeepFilterNetCoreMLConfiguration {
    /// Model architecture and audio profile.
    public var variant: DeepFilterNetCoreMLVariant
    /// Bundle, local directory, or Hugging Face source.
    public var source: DeepFilterNetCoreMLModelSource
    /// Compute units Core ML may use.
    public var computeUnits: DeepFilterNetCoreMLComputeUnits
    /// Recurrent-state representation used by DPDFNet profiles.
    public var dpdfNetStateMode: DPDFNetCoreMLStateMode
    /// Optional token for private Hugging Face repositories.
    public var huggingFaceToken: String?
    /// Hugging Face download cache.
    public var cache: HubCache

    /// Creates a model configuration. Defaults select the validated DF3 Core ML stream.
    public init(
        variant: DeepFilterNetCoreMLVariant = .deepFilterNet3,
        source: DeepFilterNetCoreMLModelSource = .automatic,
        computeUnits: DeepFilterNetCoreMLComputeUnits = .all,
        dpdfNetStateMode: DPDFNetCoreMLStateMode = .explicitFP32,
        huggingFaceToken: String? = nil,
        cache: HubCache = .default
    ) {
        self.variant = variant
        self.source = source
        self.computeUnits = computeUnits
        self.dpdfNetStateMode = dpdfNetStateMode
        self.huggingFaceToken = huggingFaceToken
        self.cache = cache
    }
}

/// A fully prepared Core ML speech-enhancement stream.
///
/// Feed exactly one 10 ms mono hop to ``processHop(_:)``. Startup calls can
/// return fewer samples while the model's fixed lookahead fills. Call ``flush()``
/// at end of stream to retrieve delayed output.
public final class DeepFilterNetCoreMLStreamer {
    private enum Runtime {
        case deepFilterNet3(CoreMLStreamingEngine)
        case dpdfNet(DPDFNetCoreMLStreamingEngine)
    }

    /// Loaded model profile.
    public let variant: DeepFilterNetCoreMLVariant
    /// Resolved directory containing model and support assets.
    public let modelDirectory: URL
    /// Required input and output sample rate.
    public let sampleRate: Int
    /// Number of samples accepted by each ``processHop(_:)`` call.
    public let hopSize: Int
    /// Fixed model and overlap-add delay, excluding execution and device buffering.
    public let algorithmicDelaySamples: Int
    /// Fixed model and overlap-add delay in milliseconds.
    public var algorithmicDelayMilliseconds: Double {
        Double(algorithmicDelaySamples) * 1_000 / Double(sampleRate)
    }

    private let runtime: Runtime

    private init(
        variant: DeepFilterNetCoreMLVariant,
        modelDirectory: URL,
        runtime: Runtime
    ) {
        self.variant = variant
        self.modelDirectory = modelDirectory
        self.sampleRate = variant.sampleRate
        self.hopSize = variant.hopSize
        self.algorithmicDelaySamples = variant.algorithmicDelaySamples
        self.runtime = runtime
    }

    /// Downloads (when necessary), loads, compiles, and prepares a streaming model.
    public static func load(
        configuration: DeepFilterNetCoreMLConfiguration = .init()
    ) async throws -> DeepFilterNetCoreMLStreamer {
        let directory = try await DeepFilterNetCoreMLModelLoader.resolve(
            variant: configuration.variant,
            source: configuration.source,
            token: configuration.huggingFaceToken,
            cache: configuration.cache
        )
        let model = try DeepFilterNetModel.fromLocal(directory)

        switch configuration.variant {
        case .deepFilterNet3:
            let engine = CoreMLStreamingEngine(
                modelDirectory: directory,
                computeUnits: configuration.computeUnits
            )
            _ = try engine.prepare(model: model)
            return Self(
                variant: configuration.variant,
                modelDirectory: directory,
                runtime: .deepFilterNet3(engine)
            )
        case .dpdfNet4, .dpdfNet8HighResolution:
            let engine = DPDFNetCoreMLStreamingEngine(
                modelDirectory: directory,
                stateMode: configuration.dpdfNetStateMode,
                computeUnits: configuration.computeUnits
            )
            _ = try engine.prepare(model: model)
            return Self(
                variant: configuration.variant,
                modelDirectory: directory,
                runtime: .dpdfNet(engine)
            )
        }
    }

    /// Processes one 10 ms mono hop. The input count must equal ``hopSize``.
    public func processHop(_ samples: [Float]) throws -> [Float] {
        switch runtime {
        case .deepFilterNet3(let engine): return try engine.processHop(samples)
        case .dpdfNet(let engine): return try engine.processHop(samples)
        }
    }

    /// Returns delayed samples at end of stream.
    public func flush() throws -> [Float] {
        switch runtime {
        case .deepFilterNet3(let engine): return try engine.flush()
        case .dpdfNet(let engine): return try engine.flush()
        }
    }

    /// Clears recurrent and DSP state for a new stream.
    public func reset() {
        switch runtime {
        case .deepFilterNet3(let engine): engine.reset()
        case .dpdfNet(let engine): engine.reset()
        }
    }

    /// Enhances a complete mono signal through the same stateful streaming path.
    public func enhance(_ samples: [Float]) throws -> [Float] {
        reset()
        var output = [Float]()
        output.reserveCapacity(samples.count)
        var offset = 0
        while offset < samples.count {
            let count = min(hopSize, samples.count - offset)
            var hop = [Float](repeating: 0, count: hopSize)
            hop.replaceSubrange(0..<count, with: samples[offset..<(offset + count)])
            output.append(contentsOf: try processHop(hop))
            offset += count
        }
        output.append(contentsOf: try flush())
        if output.count > samples.count { output.removeLast(output.count - samples.count) }
        if output.count < samples.count {
            output.append(contentsOf: repeatElement(0, count: samples.count - output.count))
        }
        return output
    }
}

/// Resolves and validates bundled, local, or Hugging Face Core ML snapshots.
public enum DeepFilterNetCoreMLModelLoader {
    /// Resolves a complete model directory for a profile.
    public static func resolve(
        variant: DeepFilterNetCoreMLVariant,
        source: DeepFilterNetCoreMLModelSource = .automatic,
        token: String? = nil,
        cache: HubCache = .default
    ) async throws -> URL {
        switch source {
        case .local(let directory):
            return try validate(directory: directory, variant: variant)
        case .bundle(let bundle, let subdirectory):
            guard let resourceURL = bundle.resourceURL else {
                throw DeepFilterNetCoreMLLoadingError.bundleHasNoResourceDirectory
            }
            let directory = subdirectory.map { resourceURL.appendingPathComponent($0) }
                ?? resourceURL
            return try validate(directory: directory, variant: variant)
        case .huggingFace(let repositoryID, let revision):
            return try await download(
                variant: variant,
                repositoryID: repositoryID,
                revision: revision,
                token: token,
                cache: cache
            )
        case .automatic:
            if let bundled = try? resolveBundled(variant: variant) { return bundled }
            return try await download(
                variant: variant,
                repositoryID: variant.defaultRepositoryID,
                revision: "main",
                token: token,
                cache: cache
            )
        }
    }

    private static func resolveBundled(variant: DeepFilterNetCoreMLVariant) throws -> URL {
        guard let resourceURL = Bundle.main.resourceURL else {
            throw DeepFilterNetCoreMLLoadingError.bundleHasNoResourceDirectory
        }
        let candidates = [
            resourceURL.appendingPathComponent(variant.rawValue),
            resourceURL.appendingPathComponent("DeepFilterNetModels/").appendingPathComponent(variant.rawValue),
            resourceURL,
        ]
        for candidate in candidates {
            if let valid = try? validate(directory: candidate, variant: variant) { return valid }
        }
        throw DeepFilterNetCoreMLLoadingError.modelNotFound(variant.requiredModelStem)
    }

    private static func download(
        variant: DeepFilterNetCoreMLVariant,
        repositoryID: String,
        revision: String,
        token: String?,
        cache: HubCache
    ) async throws -> URL {
        guard let repoID = Repo.ID(rawValue: repositoryID) else {
            throw DeepFilterNetCoreMLLoadingError.invalidRepositoryID(repositoryID)
        }
        let destination = cache.cacheDirectory
            .appendingPathComponent("deepfilternet-coreml", isDirectory: true)
            .appendingPathComponent(repositoryID.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
            .appendingPathComponent(revision, isDirectory: true)
        if let valid = try? validate(directory: destination, variant: variant) { return valid }

        let client: HubClient
        if let token, !token.isEmpty {
            client = HubClient(host: HubClient.defaultHost, bearerToken: token, cache: cache)
        } else {
            client = HubClient(cache: cache)
        }
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        _ = try await client.downloadSnapshot(
            of: repoID,
            kind: .model,
            to: destination,
            revision: revision,
            matching: variant.snapshotFiles
        )
        return try validate(directory: destination, variant: variant)
    }

    private static func validate(
        directory: URL,
        variant: DeepFilterNetCoreMLVariant
    ) throws -> URL {
        let directory = directory.standardizedFileURL
        let fileManager = FileManager.default
        guard fileManager.fileExists(atPath: directory.path) else {
            throw DeepFilterNetCoreMLLoadingError.directoryNotFound(directory)
        }
        let hasModel = ["mlpackage", "mlmodelc"].contains { ext in
            fileManager.fileExists(
                atPath: directory.appendingPathComponent("\(variant.requiredModelStem).\(ext)").path
            )
        }
        guard hasModel else {
            throw DeepFilterNetCoreMLLoadingError.modelNotFound(variant.requiredModelStem)
        }
        for required in ["config.json", "model.safetensors"] where
            !fileManager.fileExists(atPath: directory.appendingPathComponent(required).path)
        {
            throw DeepFilterNetCoreMLLoadingError.requiredFileMissing(required)
        }
        if variant != .deepFilterNet3 {
            let stateName = variant == .dpdfNet4
                ? "DPDFNet4-initial-state-f32.bin"
                : "DPDFNet8-48kHz-HR-initial-state-f32.bin"
            guard fileManager.fileExists(atPath: directory.appendingPathComponent(stateName).path) else {
                throw DeepFilterNetCoreMLLoadingError.requiredFileMissing(stateName)
            }
        }
        return directory
    }
}

/// Model-resolution and snapshot-validation errors.
public enum DeepFilterNetCoreMLLoadingError: LocalizedError {
    case invalidRepositoryID(String)
    case directoryNotFound(URL)
    case bundleHasNoResourceDirectory
    case modelNotFound(String)
    case requiredFileMissing(String)

    public var errorDescription: String? {
        switch self {
        case .invalidRepositoryID(let id): return "Invalid Hugging Face repository ID: \(id)"
        case .directoryNotFound(let url): return "Model directory does not exist: \(url.path)"
        case .bundleHasNoResourceDirectory: return "The selected bundle has no resource directory"
        case .modelNotFound(let stem): return "Core ML model \(stem).mlpackage or .mlmodelc was not found"
        case .requiredFileMissing(let name): return "Required model file is missing: \(name)"
        }
    }
}
