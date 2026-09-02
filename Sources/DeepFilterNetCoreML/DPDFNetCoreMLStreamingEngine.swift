import Accelerate
import CoreML
import DeepFilterNetMLX
import Foundation
import MLX

/// How DPDFNet recurrent state is represented at the Core ML boundary.
public enum DPDFNetCoreMLStateMode: Sendable {
    /// Keep state inside Core ML with `MLState` (macOS 15/iOS 18 or newer).
    case resident
    /// Pass FP16 state explicitly between predictions.
    case explicit
    /// Pass FP32 state explicitly for maximum reference fidelity.
    case explicitFP32
}

/// Core ML compute-unit selection exposed without leaking Core ML implementation types.
public enum DeepFilterNetCoreMLComputeUnits: String, Sendable {
    /// Allow Core ML to select CPU, GPU, or Neural Engine execution.
    case all
    /// Restrict execution to CPU and GPU.
    case cpuAndGPU
    /// Restrict execution to CPU and Neural Engine.
    case cpuAndNeuralEngine
    /// Restrict execution to CPU.
    case cpuOnly

    var coreMLValue: MLComputeUnits {
        switch self {
        case .all: return .all
        case .cpuAndGPU: return .cpuAndGPU
        case .cpuAndNeuralEngine: return .cpuAndNeuralEngine
        case .cpuOnly: return .cpuOnly
        }
    }
}

private struct DPDFNetCoreMLProfile {
    let packageStem: String
    let sampleRate: Int
    let fftSize: Int
    let hopSize: Int
    let stateSize: Int

    static func resolve(model: DeepFilterNetModel) throws -> Self {
        switch model.config.dpdfnetProfile {
        case "16khz":
            return Self(
                packageStem: "DPDFNet4",
                sampleRate: 16_000,
                fftSize: 320,
                hopSize: 160,
                stateSize: 52_592
            )
        case "48khz_hr":
            return Self(
                packageStem: "DPDFNet8-48kHz-HR",
                sampleRate: 48_000,
                fftSize: 960,
                hopSize: 480,
                stateSize: 90_228
            )
        default:
            throw DPDFNetCoreMLError.unsupportedProfile(model.config.dpdfnetProfile)
        }
    }
}

private final class DPDFNetCoreMLInputProvider: NSObject, MLFeatureProvider {
    var spectrum: MLMultiArray
    var state: MLMultiArray?

    init(spectrum: MLMultiArray, state: MLMultiArray? = nil) {
        self.spectrum = spectrum
        self.state = state
    }

    var featureNames: Set<String> {
        state == nil ? ["spec"] : ["spec", "state_in"]
    }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        switch featureName {
        case "spec": return MLFeatureValue(multiArray: spectrum)
        case "state_in": return state.map(MLFeatureValue.init(multiArray:))
        default: return nil
        }
    }
}

@available(macOS 15.0, iOS 18.0, *)
private final class DPDFNetResidentStateBox {
    let state: MLState

    init(state: MLState) {
        self.state = state
    }
}

/// Stateful one-hop Core ML runtime for DPDFNet-4 and DPDFNet-8 48 kHz HR.
///
/// The Core ML graph performs the complete official spectrum transition. This
/// class only supplies streaming STFT/ISTFT and exact delay compensation.
public final class DPDFNetCoreMLStreamingEngine {
    /// Recurrent-state representation selected for this runtime.
    public let stateMode: DPDFNetCoreMLStateMode
    /// Core ML compute units selected when the model was loaded.
    public let computeUnits: DeepFilterNetCoreMLComputeUnits
    /// Whether the engine can enhance a complete signal through ``enhanceOffline(_:model:)``.
    public var supportsOffline: Bool { true }

    private let modelDirectory: URL
    private var profile: DPDFNetCoreMLProfile?
    private var coreMLModel: MLModel?
    private var residentStateBox: AnyObject?
    private var explicitState: MLMultiArray?
    private var initialState = [Float]()
    private var inputSpectrum: MLMultiArray?
    private var inputProvider: DPDFNetCoreMLInputProvider?

    private var fftSize = 0
    private var hopSize = 0
    private var frequencyBins = 0
    private var convLookahead = 0
    private var dfLookahead = 0
    private var window = [Float]()
    private var analysisMemory = [Float]()
    private var synthesisMemory = [Float]()
    private var forwardDFT: OpaquePointer?
    private var inverseDFT: OpaquePointer?
    private var windowedFrame = [Float]()
    private var zeroImaginary = [Float]()
    private var transformReal = [Float]()
    private var transformImaginary = [Float]()
    private var fullSpectrumReal = [Float]()
    private var fullSpectrumImaginary = [Float]()
    private var inverseReal = [Float]()
    private var inverseImaginary = [Float]()
    private var synthesisFrame = [Float]()

    private var inputSamples = 0
    private var outputSamples = 0
    private var delaySamplesToDrop = 0

    /// Creates a DPDFNet Core ML runtime from an already resolved model directory.
    public init(
        modelDirectory: URL,
        stateMode: DPDFNetCoreMLStateMode = .explicitFP32,
        computeUnits: DeepFilterNetCoreMLComputeUnits = .all
    ) {
        self.modelDirectory = modelDirectory.standardizedFileURL
        self.stateMode = stateMode
        self.computeUnits = computeUnits
    }

    deinit {
        if let forwardDFT { vDSP_DFT_DestroySetup(forwardDFT) }
        if let inverseDFT { vDSP_DFT_DestroySetup(inverseDFT) }
    }

    /// Loads the matching profile graph and state, returning initialization time in seconds.
    public func prepare(model: DeepFilterNetModel) throws -> Double {
        let started = CFAbsoluteTimeGetCurrent()
        guard model.isDPDFNet else {
            throw DPDFNetCoreMLError.unsupportedModel(model.modelVersion)
        }
        let profile = try DPDFNetCoreMLProfile.resolve(model: model)
        guard model.config.sampleRate == profile.sampleRate,
              model.config.fftSize == profile.fftSize,
              model.config.hopSize == profile.hopSize
        else {
            throw DPDFNetCoreMLError.profileConfigurationMismatch
        }
        self.profile = profile
        fftSize = profile.fftSize
        hopSize = profile.hopSize
        frequencyBins = fftSize / 2 + 1
        convLookahead = model.config.convLookahead
        dfLookahead = model.config.dfLookahead
        window = model.vorbisWindow.asType(.float32).asArray(Float.self)

        guard let forward = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(fftSize), .FORWARD),
              let inverse = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(fftSize), .INVERSE)
        else {
            throw DPDFNetCoreMLError.fftSetupFailed
        }
        if let forwardDFT { vDSP_DFT_DestroySetup(forwardDFT) }
        if let inverseDFT { vDSP_DFT_DestroySetup(inverseDFT) }
        forwardDFT = forward
        inverseDFT = inverse
        allocateDSPBuffers()

        let directory = modelDirectory
        let stateURL = directory.appendingPathComponent(
            "\(profile.packageStem)-initial-state-f32.bin"
        )
        initialState = try Self.loadFloat32State(stateURL, expectedCount: profile.stateSize)
        coreMLModel = try loadModel(profile: profile, directory: directory)
        inputSpectrum = try MLMultiArray(
            shape: [1, 1, NSNumber(value: frequencyBins), 2],
            dataType: stateMode == .explicitFP32 ? .float32 : .float16
        )
        guard let inputSpectrum else { throw DPDFNetCoreMLError.modelNotLoaded }
        inputProvider = DPDFNetCoreMLInputProvider(spectrum: inputSpectrum)
        try resetCoreMLState()
        resetDSPState()
        return CFAbsoluteTimeGetCurrent() - started
    }

    /// Clears recurrent and overlap-add state for a new independent stream.
    public func reset() {
        resetDSPState()
        try? resetCoreMLState()
    }

    /// Processes one 10 ms mono hop at the selected profile's sample rate.
    ///
    /// Initial calls can return no samples while fixed model lookahead fills.
    public func processHop(_ samples: [Float]) throws -> [Float] {
        guard samples.count == hopSize else {
            throw DPDFNetCoreMLError.invalidHopSize(expected: hopSize, actual: samples.count)
        }
        inputSamples += samples.count
        let output = try autoreleasepool { try processSpectrumHop(samples) }
        outputSamples += output.count
        return output
    }

    /// Returns delayed output at the end of a stream.
    public func flush() throws -> [Float] {
        guard inputSamples > 0 else { return [] }
        let zeroHop = [Float](repeating: 0, count: hopSize)
        var tail = [Float]()
        // Three synthesis padding frames plus the model's four lookahead frames.
        let flushFrames = 3 + convLookahead + dfLookahead
        tail.reserveCapacity(flushFrames * hopSize)
        for _ in 0..<flushFrames {
            tail.append(contentsOf: try autoreleasepool { try processSpectrumHop(zeroHop) })
        }
        let remaining = max(0, inputSamples - outputSamples)
        if tail.count > remaining {
            tail.removeLast(tail.count - remaining)
        }
        outputSamples += tail.count
        return tail
    }

    /// Enhances a complete mono signal and preserves its sample count.
    public func enhanceOffline(_ audio: MLXArray, model: DeepFilterNetModel) throws -> MLXArray {
        reset()
        let samples = audio.asType(.float32).asArray(Float.self)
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
        return MLXArray(output)
    }

    private func loadModel(
        profile: DPDFNetCoreMLProfile,
        directory: URL
    ) throws -> MLModel {
        let suffix: String
        switch stateMode {
        case .resident: suffix = "-Streaming-State"
        case .explicit: suffix = "-Streaming"
        case .explicitFP32: suffix = "-Streaming-FP32"
        }
        let name = profile.packageStem + suffix
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits.coreMLValue
        let compiled = directory.appendingPathComponent(name + ".mlmodelc")
        if FileManager.default.fileExists(atPath: compiled.path) {
            return try MLModel(contentsOf: compiled, configuration: configuration)
        }
        let package = directory.appendingPathComponent(name + ".mlpackage")
        guard FileManager.default.fileExists(atPath: package.path) else {
            throw DPDFNetCoreMLError.modelFileMissing(package.path)
        }
        let compiledURL = try MLModel.compileModel(at: package)
        return try MLModel(contentsOf: compiledURL, configuration: configuration)
    }

    private func resetCoreMLState() throws {
        guard let model = coreMLModel, let inputProvider else { return }
        switch stateMode {
        case .resident:
            guard #available(macOS 15.0, iOS 18.0, *) else {
                throw DPDFNetCoreMLError.residentStateUnavailable
            }
            let state = model.makeState()
            state.withMultiArray(for: "stream_state") { array in
                Self.write(initialState, to: array)
            }
            residentStateBox = DPDFNetResidentStateBox(state: state)
            explicitState = nil
            inputProvider.state = nil
        case .explicit, .explicitFP32:
            let state = try MLMultiArray(
                shape: [NSNumber(value: initialState.count)],
                dataType: stateMode == .explicitFP32 ? .float32 : .float16
            )
            Self.write(initialState, to: state)
            explicitState = state
            inputProvider.state = state
            residentStateBox = nil
        }
    }

    private func processSpectrumHop(_ samples: [Float]) throws -> [Float] {
        guard let model = coreMLModel,
              let inputSpectrum,
              let inputProvider
        else {
            throw DPDFNetCoreMLError.modelNotLoaded
        }
        analyze(samples, destination: inputSpectrum)

        let prediction: MLFeatureProvider
        switch stateMode {
        case .resident:
            guard #available(macOS 15.0, iOS 18.0, *),
                  let box = residentStateBox as? DPDFNetResidentStateBox
            else {
                throw DPDFNetCoreMLError.residentStateUnavailable
            }
            prediction = try model.prediction(from: inputProvider, using: box.state)
        case .explicit, .explicitFP32:
            inputProvider.state = explicitState
            prediction = try model.prediction(from: inputProvider)
            guard let state = prediction.featureValue(for: "state_out")?.multiArrayValue else {
                throw DPDFNetCoreMLError.missingOutput("state_out")
            }
            // Core ML owns this buffer; using it directly avoids a 50K/90K-value copy.
            explicitState = state
        }
        guard let enhanced = prediction.featureValue(for: "spec_e")?.multiArrayValue else {
            throw DPDFNetCoreMLError.missingOutput("spec_e")
        }
        var output = synthesize(enhanced)
        if delaySamplesToDrop > 0 {
            let count = min(delaySamplesToDrop, output.count)
            output.removeFirst(count)
            delaySamplesToDrop -= count
        }
        return output
    }

    private func allocateDSPBuffers() {
        windowedFrame = [Float](repeating: 0, count: fftSize)
        zeroImaginary = [Float](repeating: 0, count: fftSize)
        transformReal = [Float](repeating: 0, count: fftSize)
        transformImaginary = [Float](repeating: 0, count: fftSize)
        fullSpectrumReal = [Float](repeating: 0, count: fftSize)
        fullSpectrumImaginary = [Float](repeating: 0, count: fftSize)
        inverseReal = [Float](repeating: 0, count: fftSize)
        inverseImaginary = [Float](repeating: 0, count: fftSize)
        synthesisFrame = [Float](repeating: 0, count: fftSize)
    }

    private func resetDSPState() {
        let overlap = max(0, fftSize - hopSize)
        analysisMemory = [Float](repeating: 0, count: overlap)
        synthesisMemory = [Float](repeating: 0, count: overlap)
        inputSamples = 0
        outputSamples = 0
        delaySamplesToDrop = overlap + (convLookahead + dfLookahead) * hopSize
    }

    private func analyze(_ hop: [Float], destination: MLMultiArray) {
        let overlap = fftSize - hopSize
        if overlap > 0 {
            analysisMemory.withUnsafeBufferPointer { memory in
                windowedFrame.withUnsafeMutableBufferPointer { frame in
                    frame.baseAddress!.update(from: memory.baseAddress!, count: overlap)
                }
            }
        }
        hop.withUnsafeBufferPointer { source in
            windowedFrame.withUnsafeMutableBufferPointer { frame in
                frame.baseAddress!.advanced(by: overlap).update(
                    from: source.baseAddress!, count: hopSize
                )
            }
        }
        vDSP_vmul(windowedFrame, 1, window, 1, &windowedFrame, 1, vDSP_Length(fftSize))
        vDSP_DFT_Execute(
            forwardDFT!, windowedFrame, zeroImaginary, &transformReal, &transformImaginary
        )
        switch destination.dataType {
        case .float16:
            let pointer = destination.dataPointer.assumingMemoryBound(to: Float16.self)
            for bin in 0..<frequencyBins {
                pointer[bin * 2] = Float16(transformReal[bin])
                pointer[bin * 2 + 1] = Float16(transformImaginary[bin])
            }
        case .float32:
            let pointer = destination.dataPointer.assumingMemoryBound(to: Float.self)
            for bin in 0..<frequencyBins {
                pointer[bin * 2] = transformReal[bin]
                pointer[bin * 2 + 1] = transformImaginary[bin]
            }
        default:
            preconditionFailure("Unsupported Core ML spectrum input type")
        }
        if overlap > hopSize {
            analysisMemory.removeFirst(hopSize)
            analysisMemory.append(contentsOf: hop)
        } else if overlap > 0 {
            analysisMemory = Array(hop.suffix(overlap))
        }
    }

    private func synthesize(_ spectrum: MLMultiArray) -> [Float] {
        fullSpectrumReal.withUnsafeMutableBufferPointer {
            $0.initialize(repeating: 0)
        }
        fullSpectrumImaginary.withUnsafeMutableBufferPointer {
            $0.initialize(repeating: 0)
        }
        switch spectrum.dataType {
        case .float16:
            let pointer = spectrum.dataPointer.assumingMemoryBound(to: Float16.self)
            for bin in 0..<frequencyBins {
                fullSpectrumReal[bin] = Float(pointer[bin * 2])
                fullSpectrumImaginary[bin] = Float(pointer[bin * 2 + 1])
            }
        case .float32:
            let pointer = spectrum.dataPointer.assumingMemoryBound(to: Float.self)
            for bin in 0..<frequencyBins {
                fullSpectrumReal[bin] = pointer[bin * 2]
                fullSpectrumImaginary[bin] = pointer[bin * 2 + 1]
            }
        default:
            preconditionFailure("Unsupported Core ML spectrum type: \(spectrum.dataType)")
        }
        if fftSize / 2 > 1 {
            for bin in 1..<(fftSize / 2) {
                fullSpectrumReal[fftSize - bin] = fullSpectrumReal[bin]
                fullSpectrumImaginary[fftSize - bin] = -fullSpectrumImaginary[bin]
            }
        }
        vDSP_DFT_Execute(
            inverseDFT!, fullSpectrumReal, fullSpectrumImaginary, &inverseReal, &inverseImaginary
        )
        var inverseScale = 1.0 / Float(fftSize)
        vDSP_vsmul(
            inverseReal, 1, &inverseScale, &synthesisFrame, 1, vDSP_Length(fftSize)
        )
        vDSP_vmul(
            synthesisFrame, 1, window, 1, &synthesisFrame, 1, vDSP_Length(fftSize)
        )
        let overlap = min(synthesisMemory.count, synthesisFrame.count)
        if overlap > 0 {
            vDSP_vadd(
                synthesisFrame, 1, synthesisMemory, 1,
                &synthesisFrame, 1, vDSP_Length(overlap)
            )
        }
        let output = Array(synthesisFrame.prefix(hopSize))
        synthesisMemory = Array(synthesisFrame[hopSize..<fftSize])
        return output
    }

    private static func loadFloat32State(_ url: URL, expectedCount: Int) throws -> [Float] {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count == expectedCount * MemoryLayout<Float>.stride else {
            throw DPDFNetCoreMLError.invalidStateFile(
                expectedBytes: expectedCount * MemoryLayout<Float>.stride,
                actualBytes: data.count
            )
        }
        return data.withUnsafeBytes { rawBuffer in
            Array(rawBuffer.bindMemory(to: Float.self))
        }
    }

    private static func write(_ values: [Float], to array: MLMultiArray) {
        precondition(values.count == array.count)
        switch array.dataType {
        case .float16:
            let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
            for index in values.indices { pointer[index] = Float16(values[index]) }
        case .float32:
            values.withUnsafeBufferPointer { source in
                array.dataPointer.assumingMemoryBound(to: Float.self).update(
                    from: source.baseAddress!, count: values.count
                )
            }
        default:
            preconditionFailure("Unsupported Core ML state type: \(array.dataType)")
        }
    }
}

/// Errors reported by the low-level DPDFNet Core ML runtime.
public enum DPDFNetCoreMLError: Error, CustomStringConvertible {
    case unsupportedModel(String)
    case unsupportedProfile(String?)
    case profileConfigurationMismatch
    case fftSetupFailed
    case modelFileMissing(String)
    case modelNotLoaded
    case residentStateUnavailable
    case invalidHopSize(expected: Int, actual: Int)
    case invalidStateFile(expectedBytes: Int, actualBytes: Int)
    case missingOutput(String)

    public var description: String {
        switch self {
        case .unsupportedModel(let version):
            return "DPDFNet Core ML does not support model version \(version)"
        case .unsupportedProfile(let profile):
            return "Unsupported DPDFNet Core ML profile: \(profile ?? "nil")"
        case .profileConfigurationMismatch:
            return "DPDFNet Core ML model/configuration mismatch"
        case .fftSetupFailed:
            return "Failed to create Accelerate DFT setup"
        case .modelFileMissing(let path):
            return "Core ML model not found: \(path)"
        case .modelNotLoaded:
            return "DPDFNet Core ML model is not loaded"
        case .residentStateUnavailable:
            return "Resident Core ML state requires macOS 15 or iOS 18"
        case .invalidHopSize(let expected, let actual):
            return "Expected \(expected) samples, received \(actual)"
        case .invalidStateFile(let expected, let actual):
            return "Initial Core ML state expected \(expected) bytes, found \(actual)"
        case .missingOutput(let name):
            return "Core ML prediction is missing output \(name)"
        }
    }
}
