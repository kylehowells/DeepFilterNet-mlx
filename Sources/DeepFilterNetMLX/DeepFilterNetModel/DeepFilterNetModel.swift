import Foundation
import HuggingFace
import MLX
import MLXNN

public final class DeepFilterNetModel {
    typealias CompiledArrayGraph = @Sendable ([MLXArray]) -> [MLXArray]

    public static let defaultRepo = "iky1e/DeepFilterNet3-MLX"

    public let config: DeepFilterNetConfig
    public let modelDirectory: URL
    public let modelVersion: String
    public let precision: DeepFilterNetPrecision
    public var isV1: Bool { modelVersion.lowercased() == "deepfilternet" }
    public var isDPDFNet: Bool { config.modelType == "dpdfnet" }
    public var supportsStreaming: Bool { !isV1 }
    public var sampleRate: Int { config.sampleRate }
    public var performanceConfig: DeepFilterNetPerformanceConfig

    public let weights: [String: MLXArray]
    public let erbFB: MLXArray
    public let erbInvFB: MLXArray
    public let erbInvFBF32: MLXArray
    public let erbInvFBF16: MLXArray
    public let erbBandWidths: [Int]
    public let vorbisWindow: MLXArray
    public let wnorm: Float
    public let normAlphaValue: Float
    public let inferenceDType: DType
    public let bnScale: [String: MLXArray]
    public let bnBias: [String: MLXArray]
    public let conv2dWeightsOHWI: [String: MLXArray]
    public let convTransposeDenseWeights: [String: MLXArray]
    public let convTransposeGroupWeights: [String: [MLXArray]]
    public let gruTransposedWeights: [String: MLXArray]
    struct V1GroupedLinearPack {
        let weightGIO: MLXArray  // [G, I, O]
        let biasGO: MLXArray  // [G, O]
        let groups: Int
        let inputPerGroup: Int
        let outputPerGroup: Int
    }
    struct V1GroupedGRULayerPack {
        let weightIHGI3H: MLXArray  // [G, I, 3H]
        let weightHHGH3H: MLXArray  // [G, H, 3H]
        let biasIHG3H: MLXArray  // [G, 3H]
        let biasHHG3H: MLXArray  // [G, 3H]
        let inputPerGroup: Int
        let hiddenPerGroup: Int
    }
    struct V1GroupedGRUPack {
        let groups: Int
        let layers: [V1GroupedGRULayerPack]
    }
    let v1GroupedLinearPacks: [String: V1GroupedLinearPack]
    let v1GroupedGRUPacks: [String: V1GroupedGRUPack]
    let j: MLXArray = MLXArray(real: Float(0.0), imaginary: Float(1.0))
    var compiledGRULayerCache: [String: CompiledArrayGraph] = [:]
    var compiledErbDecoderCache: [String: CompiledArrayGraph] = [:]

    init(
        config: DeepFilterNetConfig,
        modelDirectory: URL,
        weights: [String: MLXArray],
        precision: DeepFilterNetPrecision
    ) throws {
        self.config = config
        self.modelDirectory = modelDirectory
        self.modelVersion = config.modelVersion
        self.precision = precision
        self.weights = weights
        self.performanceConfig = .throughput

        guard let erbInvFB = weights["mask.erb_inv_fb"] else {
            throw DeepFilterNetError.missingWeightKey("mask.erb_inv_fb")
        }
        self.erbFB = weights["erb_fb"] ?? MLXArray.zeros([1, 1], type: Float.self)
        self.erbInvFB = erbInvFB
        self.erbInvFBF32 = erbInvFB.asType(.float32)
        self.erbInvFBF16 = erbInvFB.asType(.float16)
        let widthsFromConfig = config.erbWidths
        if let widthsFromConfig, widthsFromConfig.reduce(0, +) == config.freqBins {
            self.erbBandWidths = widthsFromConfig
        } else {
            self.erbBandWidths = Self.libdfErbBandWidths(
                sampleRate: config.sampleRate,
                fftSize: config.fftSize,
                nbBands: config.nbErb,
                minNbFreqs: max(1, config.minNbErbFreqs)
            )
        }
        self.vorbisWindow = Self.vorbisWindow(size: config.fftSize)
        self.wnorm = 1.0 / Float(config.fftSize * config.fftSize) * Float(2 * config.hopSize)
        self.normAlphaValue = Self.computeNormAlpha(hopSize: config.hopSize, sampleRate: config.sampleRate)
        self.inferenceDType =
            weights["enc.erb_conv0.1.weight"]?.dtype
            ?? weights["enc.erb_conv0.sconv.weight"]?.dtype
            ?? weights.values.first?.dtype
            ?? .float32
        let (bnScale, bnBias) = Self.buildBatchNormAffine(weights: weights)
        self.bnScale = bnScale
        self.bnBias = bnBias
        self.conv2dWeightsOHWI = Self.buildConv2dWeightCache(weights: weights)
        self.convTransposeDenseWeights = Self.buildDenseTransposeWeights(
            weights: weights,
            groups: max(1, config.convCh)
        )
        self.convTransposeGroupWeights = [:]
        self.gruTransposedWeights = Self.buildGRUTransposedWeightCache(weights: weights)
        if config.modelVersion.lowercased() == "deepfilternet" {
            self.v1GroupedLinearPacks = Self.buildV1GroupedLinearPacks(
                weights: weights,
                groups: max(1, config.linearGroups)
            )
            self.v1GroupedGRUPacks = Self.buildV1GroupedGRUPacks(
                weights: weights,
                groups: max(1, config.gruGroups),
                prefixes: [
                    "enc.emb_gru.grus",
                    "clc_dec.clc_gru.grus",
                ]
            )
        } else {
            self.v1GroupedLinearPacks = [:]
            self.v1GroupedGRUPacks = [:]
        }
    }

    // MARK: - Loading

    public static func fromPretrained(
        _ modelPathOrRepo: String = defaultRepo,
        hfToken: String? = nil,
        precision: DeepFilterNetPrecision = .fp32,
        cache: HubCache = .default
    ) async throws -> DeepFilterNetModel {
        let local = URL(fileURLWithPath: modelPathOrRepo).standardizedFileURL
        if FileManager.default.fileExists(atPath: local.path) {
            if local.hasDirectoryPath {
                return try fromLocal(local, precision: precision)
            }
            return try fromLocal(local.deletingLastPathComponent(), precision: precision)
        }

        guard let repoID = Repo.ID(rawValue: modelPathOrRepo) else {
            throw DeepFilterNetError.invalidRepoID(modelPathOrRepo)
        }
        let modelDir = try await ModelUtils.resolveOrDownloadModel(
            repoID: repoID,
            requiredExtension: "safetensors",
            hfToken: hfToken,
            cache: cache
        )
        return try fromLocal(modelDir, precision: precision)
    }

    public static func fromLocal(
        _ directory: URL,
        precision: DeepFilterNetPrecision = .fp32
    ) throws -> DeepFilterNetModel {
        let configURL = directory.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw DeepFilterNetError.missingConfig(directory)
        }

        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let configData = try Data(contentsOf: configURL)
        var config = try decoder.decode(DeepFilterNetConfig.self, from: configData)
        if config.modelVersion.isEmpty {
            config.modelVersion = "DeepFilterNet3"
        }

        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension.lowercased() == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard let weightsURL = files.first(where: { $0.lastPathComponent == "model.safetensors" }) ?? files.first else {
            throw DeepFilterNetError.missingWeights(directory)
        }

        let weights = try MLX.loadArrays(url: weightsURL)
        let convertedWeights = convertWeights(weights, to: precision.dtype)
        return try DeepFilterNetModel(
            config: config,
            modelDirectory: directory,
            weights: convertedWeights,
            precision: precision
        )
    }

    // MARK: - Public API

    public func enhance(_ audioInput: MLXArray) throws -> MLXArray {
        guard audioInput.ndim == 1 else {
            throw DeepFilterNetError.invalidAudioShape(audioInput.shape)
        }

        let x = audioInput.asType(.float32)
        let origLen = x.shape[0]
        let padded = MLX.concatenated([
            MLXArray.zeros([config.hopSize], type: Float.self),
            x,
            MLXArray.zeros([config.fftSize], type: Float.self),
        ], axis: 0)

        let specComplex = DeepFilterNetDSP.stft(
            audio: padded,
            fftLen: config.fftSize,
            hopLength: config.hopSize,
            winLen: config.fftSize,
            window: vorbisWindow,
            center: false
        )
        let spec = specComplex * MLXArray(wnorm)
        let specRe = spec.realPart()
        let specIm = spec.imaginaryPart()

        let specMagSq = specRe.square() + specIm.square()
        let featureDB: MLXArray
        if config.featureType == "magnitude_48khz_hr" {
            featureDB = MLXArray(Float(10.0))
                * (MLX.sqrt(specMagSq) + MLXArray(Float(1e-10))).log10()
        } else {
            let erb = erbEnergies(specMagSq)
            featureDB = MLXArray(Float(10.0)) * (erb + MLXArray(Float(1e-10))).log10()
        }
        let featErb2D = isV1
            ? bandMeanNormExact(featureDB)
            : bandMeanNorm(featureDB, initialState: config.magnitudeNormInit)

        let dfRe = specRe[0..., 0..<config.nbDf]
        let dfIm = specIm[0..., 0..<config.nbDf]
        let (dfFeatRe, dfFeatIm) = isV1
            ? bandUnitNormExact(real: dfRe, imag: dfIm)
            : bandUnitNorm(real: dfRe, imag: dfIm, initialState: config.specNormInit)

        let featErb = featErb2D.expandedDimensions(axis: 0).expandedDimensions(axis: 0)
        let featDf = MLX.stacked([dfFeatRe, dfFeatIm], axis: -1)
            .expandedDimensions(axis: 0)
            .expandedDimensions(axis: 0)
        let specIn = MLX.stacked([specRe, specIm], axis: -1)
            .expandedDimensions(axis: 0)
            .expandedDimensions(axis: 0)

        let forwardOut: (MLXArray, MLXArray, MLXArray, MLXArray)
        if isV1 {
            forwardOut = try forwardV1(
                spec: specIn.asType(inferenceDType),
                featErb: featErb.asType(inferenceDType),
                featSpec5D: featDf.asType(inferenceDType)
            )
        } else {
            forwardOut = try forward(
                spec: specIn.asType(inferenceDType),
                featErb: featErb.asType(inferenceDType),
                featSpec5D: featDf.asType(inferenceDType)
            )
        }
        let specEnhanced = forwardOut.0
        // Keep shape handling robust across MLX indexing semantics:
        // expected post-squeeze shape is [T, F, 2] before ISTFT layout conversion.
        var enhTF2 = specEnhanced
            .squeezed(axis: 0)
            .squeezed(axis: 0)
        if enhTF2.ndim == 4, enhTF2.shape[0] == 1 {
            enhTF2 = enhTF2.squeezed(axis: 0)
        }
        var enh = enhTF2[0..., 0..., 0] + j * enhTF2[0..., 0..., 1]
        enh = enh / MLXArray(wnorm)

        var enhReal2D = enh.realPart().squeezed()
        var enhImag2D = enh.imaginaryPart().squeezed()
        if enhReal2D.ndim != 2 || enhImag2D.ndim != 2 {
            // Fallback for unexpected singleton-preserving index behavior.
            // Expected semantic shape is [T, F], so collapse leading dims to recover it.
            let t = spec.shape[2]
            let f = config.freqBins
            enhReal2D = enhReal2D.reshaped([t, f])
            enhImag2D = enhImag2D.reshaped([t, f])
        }
        let enhReal = enhReal2D.transposed(1, 0).expandedDimensions(axis: 0)
        let enhImag = enhImag2D.transposed(1, 0).expandedDimensions(axis: 0)

        var audioOut = DeepFilterNetDSP.istft(
            real: enhReal,
            imag: enhImag,
            fftLen: config.fftSize,
            hopLength: config.hopSize,
            winLen: config.fftSize,
            window: vorbisWindow,
            center: false,
            audioLength: origLen + config.hopSize + config.fftSize
        )

        let delay = config.fftSize - config.hopSize
        let end = min(delay + origLen, audioOut.shape[0])
        audioOut = audioOut[delay..<end]
        audioOut = Self.fitAudioLength(audioOut, target: origLen)
        return MLX.clip(audioOut, min: -1.0, max: 1.0)
    }

    public func configurePerformance(_ config: DeepFilterNetPerformanceConfig) {
        performanceConfig = config
    }

    public func createStreamer(
        config: DeepFilterNetStreamingConfig = DeepFilterNetStreamingConfig()
    ) -> DeepFilterNetStreamer {
        precondition(
            supportsStreaming,
            "DeepFilterNet v1 streaming is not supported in Swift yet. Use enhance(_:) for offline."
        )
        return DeepFilterNetStreamer(model: self, config: config)
    }

    public func enhanceStreaming(
        _ audioInput: MLXArray,
        chunkSamples: Int? = nil,
        config: DeepFilterNetStreamingConfig = DeepFilterNetStreamingConfig()
    ) throws -> MLXArray {
        guard supportsStreaming else {
            throw DeepFilterNetError.streamingNotSupportedForModelVersion(modelVersion)
        }
        guard audioInput.ndim == 1 else {
            throw DeepFilterNetError.invalidAudioShape(audioInput.shape)
        }
        let samples = audioInput.asType(.float32)
        if samples.shape[0] == 0 {
            return MLXArray.zeros([0], type: Float.self)
        }

        let streamer = createStreamer(config: config)
        // Default to true low-latency chunking: one hop (10ms at 48kHz).
        let frameChunk = max(self.config.hopSize, chunkSamples ?? self.config.hopSize)
        var outputChunks = [MLXArray]()
        outputChunks.reserveCapacity(max(1, samples.shape[0] / frameChunk))

        var start = 0
        while start < samples.shape[0] {
            let end = min(start + frameChunk, samples.shape[0])
            let chunk = samples[start..<end]
            let out = try streamer.processChunk(chunk)
            if out.shape[0] > 0 {
                outputChunks.append(out)
            }
            start = end
        }
        let tail = try streamer.flushMLX()
        if tail.shape[0] > 0 {
            outputChunks.append(tail)
        }
        if outputChunks.isEmpty {
            return MLXArray.zeros([0], type: Float.self)
        }
        let output = Self.fitAudioLength(
            MLX.concatenated(outputChunks, axis: 0),
            target: samples.shape[0]
        )
        return MLX.clip(output, min: -1.0, max: 1.0)
    }

    private static func fitAudioLength(_ audio: MLXArray, target: Int) -> MLXArray {
        guard target > 0 else { return MLXArray.zeros([0], type: Float.self) }
        if audio.shape[0] >= target {
            return audio[0..<target]
        }
        return MLX.concatenated([
            audio,
            MLXArray.zeros([target - audio.shape[0]], type: Float.self),
        ], axis: 0)
    }

    public func enhanceStreaming(
        _ audioInput: MLXArray,
        chunkSamples: Int? = nil,
        config: DeepFilterNetStreamingConfig = DeepFilterNetStreamingConfig()
    ) -> AsyncThrowingStream<DeepFilterNetStreamingChunk, Error> {
        AsyncThrowingStream { continuation in
            do {
                guard supportsStreaming else {
                    throw DeepFilterNetError.streamingNotSupportedForModelVersion(modelVersion)
                }
                guard audioInput.ndim == 1 else {
                    throw DeepFilterNetError.invalidAudioShape(audioInput.shape)
                }
                let samples = audioInput.asType(.float32)
                let streamer = createStreamer(config: config)
                // Default to true low-latency chunking: one hop (10ms at 48kHz).
                let frameChunk = max(self.config.hopSize, chunkSamples ?? self.config.hopSize)

                var chunkIndex = 0
                var start = 0
                while start < samples.shape[0] {
                    let end = min(start + frameChunk, samples.shape[0])
                    let chunk = samples[start..<end]
                    let out = try streamer.processChunk(chunk)
                    if out.shape[0] > 0 {
                        continuation.yield(
                            DeepFilterNetStreamingChunk(
                                audio: out,
                                chunkIndex: chunkIndex,
                                isLastChunk: false
                            )
                        )
                        chunkIndex += 1
                    }
                    start = end
                }

                let tail = try streamer.flushMLX()
                if tail.shape[0] > 0 {
                    continuation.yield(
                        DeepFilterNetStreamingChunk(
                            audio: tail,
                            chunkIndex: chunkIndex,
                            isLastChunk: true
                        )
                    )
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
    }

}
