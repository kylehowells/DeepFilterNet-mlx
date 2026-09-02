import Accelerate
import AVFoundation
import Foundation
import MLX

public enum AudioIOError: Error, LocalizedError {
    case cannotCreateBuffer
    case cannotCreateFormat
    case cannotReadChannelData
    case cannotResample

    public var errorDescription: String? {
        switch self {
        case .cannotCreateBuffer:
            return "Failed to allocate audio buffer."
        case .cannotCreateFormat:
            return "Failed to create audio format."
        case .cannotReadChannelData:
            return "Failed to read float channel data."
        case .cannotResample:
            return "Audio resampling failed."
        }
    }
}

public enum AudioIO {
    /// Loads audio as mono float samples, averaging all source channels.
    ///
    /// When `targetSampleRate` is supplied, AVFoundation resamples the downmixed
    /// signal before the result is returned.
    public static func loadMono(url: URL, targetSampleRate: Int? = nil) throws -> (Int, MLXArray) {
        let (sampleRate, samples) = try loadMonoSamples(
            url: url,
            targetSampleRate: targetSampleRate
        )
        return (sampleRate, MLXArray(samples))
    }

    /// Array-backed implementation kept separate so audio decoding/downmixing
    /// can be tested without initializing an MLX device.
    static func loadMonoSamples(
        url: URL,
        targetSampleRate: Int? = nil
    ) throws -> (Int, [Float]) {
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        var samples = [Float]()
        samples.reserveCapacity(Int(file.length))
        let blockSize: AVAudioFrameCount = 65_536
        let channelCount = Int(format.channelCount)
        while file.framePosition < file.length {
            let remaining = file.length - file.framePosition
            let requested = AVAudioFrameCount(min(Int64(blockSize), remaining))
            guard let buffer = AVAudioPCMBuffer(
                pcmFormat: format,
                frameCapacity: requested
            ) else {
                throw AudioIOError.cannotCreateBuffer
            }
            try file.read(into: buffer, frameCount: requested)
            guard buffer.frameLength > 0 else { break }
            guard let channels = buffer.floatChannelData else {
                throw AudioIOError.cannotReadChannelData
            }
            let frameCount = Int(buffer.frameLength)
            if channelCount == 1 {
                samples.append(contentsOf: UnsafeBufferPointer(
                    start: channels[0],
                    count: frameCount
                ))
            } else {
                samples.append(contentsOf: averageChannels(
                    channels,
                    channelCount: channelCount,
                    frameCount: frameCount
                ))
            }
        }
        let sr = Int(format.sampleRate)

        if let targetSampleRate, targetSampleRate > 0, targetSampleRate != sr {
            let resampled = try resample(samples, from: sr, to: targetSampleRate)
            return (targetSampleRate, resampled)
        }
        return (sr, samples)
    }

    static func averageChannels(
        _ channels: UnsafePointer<UnsafeMutablePointer<Float>>,
        channelCount: Int,
        frameCount: Int
    ) -> [Float] {
        var mono = [Float](repeating: 0, count: frameCount)
        for channelIndex in 0..<channelCount {
            vDSP_vadd(
                mono, 1,
                channels[channelIndex], 1,
                &mono, 1,
                vDSP_Length(frameCount)
            )
        }
        var scale = 1 / Float(channelCount)
        vDSP_vsmul(mono, 1, &scale, &mono, 1, vDSP_Length(frameCount))
        return mono
    }

    public static func saveMonoWav(samples: MLXArray, sampleRate: Double, url: URL) throws {
        let data = samples.asType(.float32).asArray(Float.self)
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        ) else {
            throw AudioIOError.cannotCreateFormat
        }

        let frameCount = AVAudioFrameCount(data.count)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else {
            throw AudioIOError.cannotCreateBuffer
        }
        buffer.frameLength = frameCount

        guard let outputChannel = buffer.floatChannelData?[0] else {
            throw AudioIOError.cannotReadChannelData
        }

        data.withUnsafeBufferPointer { ptr in
            guard let src = ptr.baseAddress else { return }
            memcpy(outputChannel, src, data.count * MemoryLayout<Float>.size)
        }

        let file = try AVAudioFile(
            forWriting: url,
            settings: format.settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: false
        )
        try file.write(from: buffer)
    }

    public static func resample(_ input: [Float], from sourceSampleRate: Int, to targetSampleRate: Int) throws -> [Float] {
        if input.isEmpty || sourceSampleRate == targetSampleRate {
            return input
        }

        guard let inFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(sourceSampleRate),
            channels: 1,
            interleaved: false
        ), let outFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(targetSampleRate),
            channels: 1,
            interleaved: false
        ), let converter = AVAudioConverter(from: inFormat, to: outFormat)
        else {
            throw AudioIOError.cannotResample
        }

        let inFrameCount = AVAudioFrameCount(input.count)
        guard let inputBuffer = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: inFrameCount) else {
            throw AudioIOError.cannotCreateBuffer
        }
        inputBuffer.frameLength = inFrameCount

        input.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            memcpy(inputBuffer.floatChannelData![0], base, input.count * MemoryLayout<Float>.size)
        }

        let ratio = Double(targetSampleRate) / Double(sourceSampleRate)
        let estimatedFrames = max(1, Int(ceil(Double(input.count) * ratio)) + 64)
        guard let outputBuffer = AVAudioPCMBuffer(
            pcmFormat: outFormat,
            frameCapacity: AVAudioFrameCount(estimatedFrames)
        ) else {
            throw AudioIOError.cannotCreateBuffer
        }

        final class InputProvider: @unchecked Sendable {
            let buffer: AVAudioPCMBuffer
            var consumed = false

            init(buffer: AVAudioPCMBuffer) {
                self.buffer = buffer
            }
        }

        let provider = InputProvider(buffer: inputBuffer)
        var conversionError: NSError?
        let status = converter.convert(to: outputBuffer, error: &conversionError) { _, outStatus in
            if provider.consumed {
                outStatus.pointee = .endOfStream
                return nil
            }
            provider.consumed = true
            outStatus.pointee = .haveData
            return provider.buffer
        }

        if conversionError != nil {
            throw AudioIOError.cannotResample
        }
        guard status == .haveData || status == .endOfStream || status == .inputRanDry else {
            throw AudioIOError.cannotResample
        }

        let outCount = Int(outputBuffer.frameLength)
        guard let outData = outputBuffer.floatChannelData?[0], outCount > 0 else {
            return []
        }

        return Array(UnsafeBufferPointer(start: outData, count: outCount))
    }
}
