import Accelerate
import Foundation
import MLX
import MLXNN

extension DeepFilterNetModel.DeepFilterNetStreamer {
    static func buildStreamDPRNN(
        model: DeepFilterNetModel,
        prefix: String
    ) -> [StreamDPRNNBlock] {
        (0 ..< model.config.dprnnNumBlocks).map { index in
            let block = "\(prefix).blocks.\(index)"
            func gru(_ name: String, suffix: String = "") -> StreamGRULayer {
                let base = "\(block).\(name)"
                return StreamGRULayer(
                    wihT: requireWeight(model, key: "\(base).weight_ih_l0\(suffix)").transposed(),
                    whhT: requireWeight(model, key: "\(base).weight_hh_l0\(suffix)").transposed(),
                    bih: requireWeight(model, key: "\(base).bias_ih_l0\(suffix)"),
                    bhh: requireWeight(model, key: "\(base).bias_hh_l0\(suffix)")
                )
            }
            let intraLinearWeight = requireWeight(model, key: "\(block).fc_intra.weight")
            let intraLinearBias = requireWeight(model, key: "\(block).fc_intra.bias")
            let intraNormWeight = requireWeight(model, key: "\(block).ln_intra.weight")
            let intraNormBias = requireWeight(model, key: "\(block).ln_intra.bias")
            let interLinearWeight = requireWeight(model, key: "\(block).fc_inter.weight")
            let interLinearBias = requireWeight(model, key: "\(block).fc_inter.bias")
            let interNormWeight = requireWeight(model, key: "\(block).ln_inter.weight")
            let interNormBias = requireWeight(model, key: "\(block).ln_inter.bias")
            eval(
                intraLinearWeight, intraLinearBias, intraNormWeight, intraNormBias,
                interLinearWeight, interLinearBias, interNormWeight, interNormBias
            )
            return StreamDPRNNBlock(
                intraForward: gru("intra_gru"),
                intraReverse: gru("intra_gru", suffix: "_reverse"),
                intraLinearWeight: intraLinearWeight,
                intraLinearBias: intraLinearBias,
                intraNormWeight: intraNormWeight,
                intraNormBias: intraNormBias,
                inter: gru("inter_gru"),
                interLinearWeight: interLinearWeight,
                interLinearBias: interLinearBias,
                interNormWeight: interNormWeight,
                interNormBias: interNormBias,
                cpuIntraLinearWeight: intraLinearWeight.asArray(Float.self),
                cpuIntraLinearBias: intraLinearBias.asArray(Float.self),
                cpuIntraNormWeight: intraNormWeight.asArray(Float.self),
                cpuIntraNormBias: intraNormBias.asArray(Float.self),
                cpuInterLinearWeight: interLinearWeight.asArray(Float.self),
                cpuInterLinearBias: interLinearBias.asArray(Float.self),
                cpuInterNormWeight: interNormWeight.asArray(Float.self),
                cpuInterNormBias: interNormBias.asArray(Float.self)
            )
        }
    }

    static func packStreamDPRNNWeights(_ blocks: [StreamDPRNNBlock]) -> MLXArray? {
        guard !blocks.isEmpty else { return nil }
        // DPRNN arithmetic accumulates in FP32 inside the fused kernel. Packing
        // only these recurrent weights as FP16 halves per-hop weight traffic
        // without forcing the surrounding encoder and decoder to half precision.
        let dtype: DType = .float16
        var arrays = [MLXArray]()
        arrays.reserveCapacity(blocks.count * 22)
        for block in blocks {
            arrays.append(contentsOf: [
                block.intraForward.wihT, block.intraForward.whhT,
                block.intraForward.bih, block.intraForward.bhh,
                block.intraReverse.wihT, block.intraReverse.whhT,
                block.intraReverse.bih, block.intraReverse.bhh,
                block.intraLinearWeight, block.intraLinearBias,
                block.intraNormWeight, block.intraNormBias,
                block.inter.wihT, block.inter.whhT,
                block.inter.bih, block.inter.bhh,
                block.interLinearWeight, block.interLinearBias,
                block.interNormWeight, block.interNormBias,
            ].map { $0.asType(dtype).reshaped([-1]) })
        }
        let packed = MLX.concatenated(arrays, axis: 0)
        eval(packed)
        return packed
    }

    func dpdfMaskedHistory(currentIndex: Int) -> MLXArray {
        var frames = [MLXArray]()
        frames.reserveCapacity(dfOrder)
        let first = currentIndex - dfOrder + 1
        for index in first ... currentIndex {
            let frame = dpdfMaskedSpecRing.get(absoluteIndex: index)
                ?? zeroDPDFMaskedSpecFrame
            frames.append(frame[0 ..< nbDf, 0...])
        }
        return MLX.stacked(frames, axis: 0)
    }

    func applyDPRNNStepAccelerate(
        _ input: MLXArray,
        blocks: [StreamDPRNNBlock],
        state: inout [[Float]]
    ) -> MLXArray {
        guard !blocks.isEmpty else { return input }

        eval(input)
        let channels = input.shape[1]
        let bins = input.shape[3]
        let bchw = input.asType(.float32).asArray(Float.self)
        var x = [Float](repeating: 0, count: bins * channels)
        for channel in 0 ..< channels {
            for bin in 0 ..< bins {
                x[bin * channels + channel] = bchw[channel * bins + bin]
            }
        }

        for (index, block) in blocks.enumerated() {
            let intraForward = dprnnGRUSequenceAccelerate(
                x,
                steps: bins,
                layer: block.intraForward,
                reverse: false
            )
            let intraReverse = dprnnGRUSequenceAccelerate(
                x,
                steps: bins,
                layer: block.intraReverse,
                reverse: true
            )
            var intraBi = [Float](repeating: 0, count: bins * channels * 2)
            for bin in 0 ..< bins {
                let destination = bin * channels * 2
                let source = bin * channels
                intraBi.replaceSubrange(
                    destination ..< (destination + channels),
                    with: intraForward[source ..< (source + channels)]
                )
                intraBi.replaceSubrange(
                    (destination + channels) ..< (destination + 2 * channels),
                    with: intraReverse[source ..< (source + channels)]
                )
            }
            var intra = dprnnLinearAccelerate(
                intraBi,
                rows: bins,
                inputSize: channels * 2,
                outputSize: channels,
                weightOI: block.cpuIntraLinearWeight,
                bias: block.cpuIntraLinearBias
            )
            dprnnLayerNormAccelerate(
                &intra,
                rows: bins,
                width: channels,
                weight: block.cpuIntraNormWeight,
                bias: block.cpuIntraNormBias
            )
            vDSP_vadd(x, 1, intra, 1, &x, 1, vDSP_Length(x.count))

            var interState = state[index]
            let gx = dprnnMatmulAccelerate(
                x,
                rows: bins,
                inputSize: channels,
                outputSize: 3 * channels,
                weightIO: block.inter.cpuWIH
            )
            let gh = dprnnMatmulAccelerate(
                interState,
                rows: bins,
                inputSize: channels,
                outputSize: 3 * channels,
                weightIO: block.inter.cpuWHH
            )
            for bin in 0 ..< bins {
                let gateBase = bin * 3 * channels
                let stateBase = bin * channels
                for channel in 0 ..< channels {
                    let reset = 1 / (1 + expf(-(
                        gx[gateBase + channel] + block.inter.cpuBiasIH[channel]
                            + gh[gateBase + channel] + block.inter.cpuBiasHH[channel]
                    )))
                    let update = 1 / (1 + expf(-(
                        gx[gateBase + channels + channel] + block.inter.cpuBiasIH[channels + channel]
                            + gh[gateBase + channels + channel] + block.inter.cpuBiasHH[channels + channel]
                    )))
                    let candidate = tanhf(
                        gx[gateBase + 2 * channels + channel] + block.inter.cpuBiasIH[2 * channels + channel]
                            + reset * (gh[gateBase + 2 * channels + channel] + block.inter.cpuBiasHH[2 * channels + channel])
                    )
                    let previous = interState[stateBase + channel]
                    interState[stateBase + channel] = (1 - update) * candidate + update * previous
                }
            }
            state[index] = interState

            var inter = dprnnLinearAccelerate(
                interState,
                rows: bins,
                inputSize: channels,
                outputSize: channels,
                weightOI: block.cpuInterLinearWeight,
                bias: block.cpuInterLinearBias
            )
            dprnnLayerNormAccelerate(
                &inter,
                rows: bins,
                width: channels,
                weight: block.cpuInterNormWeight,
                bias: block.cpuInterNormBias
            )
            vDSP_vadd(x, 1, inter, 1, &x, 1, vDSP_Length(x.count))
        }

        var outputBCHW = [Float](repeating: 0, count: channels * bins)
        for channel in 0 ..< channels {
            for bin in 0 ..< bins {
                outputBCHW[channel * bins + bin] = x[bin * channels + channel]
            }
        }
        return MLXArray(outputBCHW).reshaped([1, channels, 1, bins]).asType(inferenceDType)
    }

    func applyDPRNNStepSelected(
        _ input: MLXArray,
        blocks: [StreamDPRNNBlock],
        packedWeights: MLXArray?,
        packedState: inout MLXArray?,
        cpuState: inout [[Float]],
        mlxState: inout [MLXArray]?
    ) -> MLXArray {
        switch config.dpdfnetBackend {
        case .accelerate:
            return applyDPRNNStepAccelerate(input, blocks: blocks, state: &cpuState)
        case .mlx:
            if model.performanceConfig.enableMetalFusedDPDFDPRNN {
                if let packedWeights {
                    return applyDPRNNStackFused(
                        input,
                        blocks: blocks,
                        packedWeights: packedWeights,
                        state: &packedState
                    )
                }
                return applyDPRNNStepFused(input, blocks: blocks, state: &mlxState)
            }
            return applyDPRNNStep(input, blocks: blocks, state: &mlxState)
        }
    }

    func applyDPRNNPairFused(
        erbInput: MLXArray,
        dfInput: MLXArray,
        inputsAreNHWC: Bool = false
    ) -> (erb: MLXArray, df: MLXArray)? {
        guard config.dpdfnetBackend == .mlx,
              model.performanceConfig.enableMetalFusedDPDFDPRNN,
              !dprnnErbBlocks.isEmpty,
              dprnnErbBlocks.count == dprnnDfBlocks.count,
              let dprnnErbPackedWeights,
              let dprnnDfPackedWeights
        else { return nil }

        let recurrentDType: DType = inputsAreNHWC && inferenceDType == .float16
            ? .float16
            : .float32
        let erb = erbInput.asType(recurrentDType)
        let df = dfInput.asType(recurrentDType)
        let erbBins = erb.shape[inputsAreNHWC ? 2 : 3]
        let dfBins = df.shape[inputsAreNHWC ? 2 : 3]
        let erbPrevious = dprnnErbPackedState ?? MLXArray.zeros(
            [dprnnErbBlocks.count, erbBins, 64],
            dtype: recurrentDType
        )
        let dfPrevious = dprnnDfPackedState ?? MLXArray.zeros(
            [dprnnDfBlocks.count, dfBins, 64],
            dtype: recurrentDType
        )
        let result = inputsAreNHWC
            ? DeepFilterNetKernelFusion.shared.dpdfDPRNNPairNHWC(
                erbInput: erb,
                erbWeights: dprnnErbPackedWeights,
                erbPreviousState: erbPrevious,
                dfInput: df,
                dfWeights: dprnnDfPackedWeights,
                dfPreviousState: dfPrevious,
                blockCount: dprnnErbBlocks.count
            )
            : DeepFilterNetKernelFusion.shared.dpdfDPRNNPair(
                erbInput: erb,
                erbWeights: dprnnErbPackedWeights,
                erbPreviousState: erbPrevious,
                dfInput: df,
                dfWeights: dprnnDfPackedWeights,
                dfPreviousState: dfPrevious,
                blockCount: dprnnErbBlocks.count
            )
        guard let result else { return nil }

        dprnnErbPackedState = result.erbState
        dprnnDfPackedState = result.dfState
        return (
            result.erbOutput.asType(inferenceDType),
            result.dfOutput.asType(inferenceDType)
        )
    }

    func applyDPRNNStackFused(
        _ input: MLXArray,
        blocks: [StreamDPRNNBlock],
        packedWeights: MLXArray,
        state: inout MLXArray?
    ) -> MLXArray {
        guard !blocks.isEmpty else { return input }
        let x = input.asType(.float32)
        let bins = x.shape[3]
        let previous = state ?? MLXArray.zeros(
            [blocks.count, bins, x.shape[1]],
            dtype: .float32
        )
        guard let result = DeepFilterNetKernelFusion.shared.dpdfDPRNNStack(
            input: x,
            packedWeights: packedWeights,
            previousState: previous,
            blockCount: blocks.count
        ) else {
            var referenceState: [MLXArray]? = nil
            return applyDPRNNStep(input, blocks: blocks, state: &referenceState)
        }
        state = result.state
        return result.output.asType(inferenceDType)
    }

    func applyDPRNNStepFused(
        _ input: MLXArray,
        blocks: [StreamDPRNNBlock],
        state: inout [MLXArray]?
    ) -> MLXArray {
        guard !blocks.isEmpty else { return input }

        var x = input.asType(.float32)
        var nextStates = [MLXArray]()
        nextStates.reserveCapacity(blocks.count)
        for (index, block) in blocks.enumerated() {
            let bins = x.shape[3]
            let channels = x.shape[1]
            let previous = if let state, index < state.count {
                state[index].asType(.float32)
            } else {
                MLXArray.zeros([bins, channels], dtype: .float32)
            }

            guard let result = DeepFilterNetKernelFusion.shared.dpdfDPRNNBlock(
                input: x,
                intraForwardWIH: block.intraForward.wihT,
                intraForwardWHH: block.intraForward.whhT,
                intraForwardBIH: block.intraForward.bih,
                intraForwardBHH: block.intraForward.bhh,
                intraReverseWIH: block.intraReverse.wihT,
                intraReverseWHH: block.intraReverse.whhT,
                intraReverseBIH: block.intraReverse.bih,
                intraReverseBHH: block.intraReverse.bhh,
                intraLinearWeight: block.intraLinearWeight,
                intraLinearBias: block.intraLinearBias,
                intraNormWeight: block.intraNormWeight,
                intraNormBias: block.intraNormBias,
                previousInterState: previous,
                interWIH: block.inter.wihT,
                interWHH: block.inter.whhT,
                interBIH: block.inter.bih,
                interBHH: block.inter.bhh,
                interLinearWeight: block.interLinearWeight,
                interLinearBias: block.interLinearBias,
                interNormWeight: block.interNormWeight,
                interNormBias: block.interNormBias
            ) else {
                // Unsupported shapes use the generic graph without exposing a
                // partially advanced recurrent state.
                var referenceState = state
                return applyDPRNNStep(input, blocks: blocks, state: &referenceState)
            }
            x = result.output
            nextStates.append(result.state)
        }
        state = nextStates
        return x.asType(inferenceDType)
    }

    func dprnnGRUSequenceAccelerate(
        _ input: [Float],
        steps: Int,
        layer: StreamGRULayer,
        reverse: Bool
    ) -> [Float] {
        let hiddenSize = layer.hiddenSize
        var projected = dprnnMatmulAccelerate(
            input,
            rows: steps,
            inputSize: layer.inputSize,
            outputSize: 3 * hiddenSize,
            weightIO: layer.cpuWIH
        )
        for step in 0 ..< steps {
            let base = step * 3 * hiddenSize
            for gate in 0 ..< (3 * hiddenSize) {
                projected[base + gate] += layer.cpuBiasIH[gate]
            }
        }

        var hidden = [Float](repeating: 0, count: hiddenSize)
        var hiddenProjection = [Float](repeating: 0, count: 3 * hiddenSize)
        var output = [Float](repeating: 0, count: steps * hiddenSize)
        for iteration in 0 ..< steps {
            let step = reverse ? steps - 1 - iteration : iteration
            cblas_sgemv(
                CblasRowMajor, CblasTrans,
                Int32(hiddenSize), Int32(3 * hiddenSize),
                1, layer.cpuWHH, Int32(3 * hiddenSize),
                hidden, 1,
                0, &hiddenProjection, 1
            )
            let gateBase = step * 3 * hiddenSize
            let outputBase = step * hiddenSize
            for channel in 0 ..< hiddenSize {
                let reset = 1 / (1 + expf(-(
                    projected[gateBase + channel]
                        + hiddenProjection[channel] + layer.cpuBiasHH[channel]
                )))
                let update = 1 / (1 + expf(-(
                    projected[gateBase + hiddenSize + channel]
                        + hiddenProjection[hiddenSize + channel] + layer.cpuBiasHH[hiddenSize + channel]
                )))
                let candidate = tanhf(
                    projected[gateBase + 2 * hiddenSize + channel]
                        + reset * (hiddenProjection[2 * hiddenSize + channel] + layer.cpuBiasHH[2 * hiddenSize + channel])
                )
                hidden[channel] = (1 - update) * candidate + update * hidden[channel]
                output[outputBase + channel] = hidden[channel]
            }
        }
        return output
    }

    func dprnnMatmulAccelerate(
        _ input: [Float],
        rows: Int,
        inputSize: Int,
        outputSize: Int,
        weightIO: [Float]
    ) -> [Float] {
        var output = [Float](repeating: 0, count: rows * outputSize)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(rows), Int32(outputSize), Int32(inputSize),
            1, input, Int32(inputSize),
            weightIO, Int32(outputSize),
            0, &output, Int32(outputSize)
        )
        return output
    }

    func dprnnLinearAccelerate(
        _ input: [Float],
        rows: Int,
        inputSize: Int,
        outputSize: Int,
        weightOI: [Float],
        bias: [Float]
    ) -> [Float] {
        var output = [Float](repeating: 0, count: rows * outputSize)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            Int32(rows), Int32(outputSize), Int32(inputSize),
            1, input, Int32(inputSize),
            weightOI, Int32(inputSize),
            0, &output, Int32(outputSize)
        )
        for row in 0 ..< rows {
            let base = row * outputSize
            for column in 0 ..< outputSize {
                output[base + column] += bias[column]
            }
        }
        return output
    }

    func dprnnLayerNormAccelerate(
        _ input: inout [Float],
        rows: Int,
        width: Int,
        weight: [Float],
        bias: [Float]
    ) {
        for row in 0 ..< rows {
            let base = row * width
            var mean: Float = 0
            vDSP_meanv(Array(input[base ..< (base + width)]), 1, &mean, vDSP_Length(width))
            var variance: Float = 0
            for column in 0 ..< width {
                let centered = input[base + column] - mean
                variance += centered * centered
            }
            let invStd = 1 / sqrtf(variance / Float(width) + 1e-5)
            for column in 0 ..< width {
                input[base + column] = (input[base + column] - mean) * invStd
                    * weight[column] + bias[column]
            }
        }
    }

    func applyDPRNNStep(
        _ input: MLXArray,
        blocks: [StreamDPRNNBlock],
        state: inout [MLXArray]?
    ) -> MLXArray {
        guard !blocks.isEmpty else { return input }

        var x = input
        var nextStates = [MLXArray]()
        nextStates.reserveCapacity(blocks.count)
        for (index, block) in blocks.enumerated() {
            let b = x.shape[0]
            let c = x.shape[1]
            let t = x.shape[2]
            let f = x.shape[3]

            let intraInput = x.transposed(0, 2, 3, 1).reshaped([b * t, f, c])
            let intraForward = dprnnGRUSequence(
                intraInput,
                layer: block.intraForward,
                reverse: false
            )
            let intraReverse = dprnnGRUSequence(
                intraInput,
                layer: block.intraReverse,
                reverse: true
            )
            var intra = MLX.concatenated([intraForward, intraReverse], axis: 2)
            intra = model.linear(
                intra,
                weight: block.intraLinearWeight,
                bias: block.intraLinearBias
            )
            intra = dprnnLayerNorm(
                intra,
                weight: block.intraNormWeight,
                bias: block.intraNormBias
            )
            intra = intra.reshaped([b, t, f, c]).transposed(0, 3, 1, 2)
            x = x + intra

            let interInput = x.transposed(0, 3, 2, 1).reshaped([b * f, t, c])
            let previous: MLXArray
            if let state, index < state.count {
                previous = state[index]
            } else {
                previous = MLXArray.zeros([b * f, c], dtype: x.dtype)
            }
            let interHidden = gruLayerStep(
                interInput,
                layer: block.inter,
                hiddenSize: c,
                prevState: previous
            )
            nextStates.append(interHidden)

            var inter = interHidden.expandedDimensions(axis: 1)
            inter = model.linear(
                inter,
                weight: block.interLinearWeight,
                bias: block.interLinearBias
            )
            inter = dprnnLayerNorm(
                inter,
                weight: block.interNormWeight,
                bias: block.interNormBias
            )
            inter = inter.reshaped([b, f, t, c]).transposed(0, 3, 2, 1)
            x = x + inter
        }
        state = nextStates
        return x
    }

    func dprnnGRUSequence(
        _ input: MLXArray,
        layer: StreamGRULayer,
        reverse: Bool
    ) -> MLXArray {
        let sequence = reverse ? input[0..., .stride(by: -1), 0...] : input
        let steps = sequence.shape[1]
        let hiddenSize = layer.hiddenSize
        let projected = (MLX.matmul(sequence, layer.wihT) + layer.bih)
        var hidden = MLXArray.zeros([sequence.shape[0], hiddenSize], dtype: sequence.dtype)
        let one = MLXArray(Float(1)).asType(sequence.dtype)
        var outputs = [MLXArray]()
        outputs.reserveCapacity(steps)

        for step in 0 ..< steps {
            let gx = projected[0..., step, 0...]
            let gh = MLX.addMM(layer.bhh, hidden, layer.whhT)
            let reset = sigmoid(
                gx[0..., 0 ..< hiddenSize] + gh[0..., 0 ..< hiddenSize]
            )
            let update = sigmoid(
                gx[0..., hiddenSize ..< (2 * hiddenSize)]
                    + gh[0..., hiddenSize ..< (2 * hiddenSize)]
            )
            let candidate = tanh(
                gx[0..., (2 * hiddenSize)...]
                    + reset * gh[0..., (2 * hiddenSize)...]
            )
            hidden = (one - update) * candidate + update * hidden
            outputs.append(hidden)
        }

        let output = MLX.stacked(outputs, axis: 1)
        return reverse ? output[0..., .stride(by: -1), 0...] : output
    }

    func dprnnLayerNorm(
        _ input: MLXArray,
        weight: MLXArray,
        bias: MLXArray
    ) -> MLXArray {
        let mean = input.mean(axis: -1, keepDims: true)
        let centered = input - mean
        let variance = centered.square().mean(axis: -1, keepDims: true)
        let normalized = centered
            / MLX.sqrt(variance + MLXArray(Float(1e-5)).asType(input.dtype))
        return normalized * weight + bias
    }
}
