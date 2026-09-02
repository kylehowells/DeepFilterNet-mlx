import Foundation
import Testing
@testable import DeepFilterNetCoreML

@Test("Published Core ML profile metadata")
func profileMetadata() {
    #expect(DeepFilterNetCoreMLVariant.deepFilterNet3.sampleRate == 48_000)
    #expect(DeepFilterNetCoreMLVariant.deepFilterNet3.hopSize == 480)
    #expect(DeepFilterNetCoreMLVariant.deepFilterNet3.algorithmicDelayMilliseconds == 30)
    #expect(DeepFilterNetCoreMLVariant.dpdfNet4.sampleRate == 16_000)
    #expect(DeepFilterNetCoreMLVariant.dpdfNet4.hopSize == 160)
    #expect(DeepFilterNetCoreMLVariant.dpdfNet4.algorithmicDelayMilliseconds == 50)
    #expect(DeepFilterNetCoreMLVariant.dpdfNet8HighResolution.sampleRate == 48_000)
    #expect(DeepFilterNetCoreMLVariant.dpdfNet8HighResolution.algorithmicDelayMilliseconds == 50)
}

@Test("Local model resolution validates a complete snapshot")
func localModelResolution() async throws {
    let directory = FileManager.default.temporaryDirectory
        .appendingPathComponent(UUID().uuidString, isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(
        at: directory.appendingPathComponent("DeepFilterNet3-Streaming.mlpackage"),
        withIntermediateDirectories: true
    )
    try Data("{}".utf8).write(to: directory.appendingPathComponent("config.json"))
    try Data([0]).write(to: directory.appendingPathComponent("model.safetensors"))

    let resolved = try await DeepFilterNetCoreMLModelLoader.resolve(
        variant: .deepFilterNet3,
        source: .local(directory)
    )
    #expect(resolved == directory.standardizedFileURL)
}
