import DeepFilterNetCoreML

// Compatibility exports keep existing benchmark clients source-compatible while
// production applications import DeepFilterNetCoreML directly.
public typealias CoreMLStreamingEngine = DeepFilterNetCoreML.CoreMLStreamingEngine
public typealias DPDFNetCoreMLStreamingEngine = DeepFilterNetCoreML.DPDFNetCoreMLStreamingEngine
public typealias DPDFNetCoreMLStateMode = DeepFilterNetCoreML.DPDFNetCoreMLStateMode
public typealias DeepFilterNetCoreMLComputeUnits = DeepFilterNetCoreML.DeepFilterNetCoreMLComputeUnits

extension DeepFilterNetCoreML.CoreMLStreamingEngine: StreamingEngine {
    public var engineType: StreamingEngineType { .coreML }
}

extension DeepFilterNetCoreML.DPDFNetCoreMLStreamingEngine: StreamingEngine {
    public var engineType: StreamingEngineType {
        switch stateMode {
        case .resident: return .dpdfnetCoreML
        case .explicit: return .dpdfnetCoreMLExplicit
        case .explicitFP32: return .dpdfnetCoreMLFP32
        }
    }
}
