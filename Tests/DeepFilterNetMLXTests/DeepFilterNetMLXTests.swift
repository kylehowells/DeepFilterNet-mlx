import AVFoundation
import Testing
@testable import DeepFilterNetMLX

@Test("DeepFilterNet config defaults")
func configDefaults() {
    let config = DeepFilterNetConfig()
    #expect(config.sampleRate == 48_000)
    #expect(config.fftSize == 960)
    #expect(config.hopSize == 480)
    #expect(config.nbErb == 32)
    #expect(config.nbDf == 96)
    #expect(config.freqBins == 481)
}

@Test("Performance presets")
func performancePresets() {
    let throughput = DeepFilterNetPerformanceConfig.throughput
    #expect(throughput.enableMetalFusedMaskMultiply)
    #expect(throughput.enableMetalFusedStreamingDeepFilter)

    let safe = DeepFilterNetPerformanceConfig.safe
    #expect(!safe.enableMetalFusedMaskMultiply)
    #expect(!safe.enableMetalFusedStreamingDeepFilter)
}

@Test("AudioIO averages every source channel when loading mono")
func audioDownmix() throws {
    let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: 48_000,
        channels: 2,
        interleaved: false
    )!
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4)!
    buffer.frameLength = 4
    let left: [Float] = [1, -1, 0.5, -0.5]
    let right: [Float] = [-1, 1, 0.5, 0.5]
    left.withUnsafeBufferPointer {
        buffer.floatChannelData![0].update(from: $0.baseAddress!, count: left.count)
    }
    right.withUnsafeBufferPointer {
        buffer.floatChannelData![1].update(from: $0.baseAddress!, count: right.count)
    }
    let actual = AudioIO.averageChannels(
        buffer.floatChannelData!,
        channelCount: 2,
        frameCount: 4
    )
    #expect(actual.count == 4)
    #expect(abs(actual[0]) < 0.0001)
    #expect(abs(actual[1]) < 0.0001)
    #expect(abs(actual[2] - 0.5) < 0.0001)
    #expect(abs(actual[3]) < 0.0001)
}
