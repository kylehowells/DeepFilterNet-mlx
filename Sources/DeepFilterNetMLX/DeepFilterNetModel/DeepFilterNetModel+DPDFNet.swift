import MLX

extension DeepFilterNetModel {
    /// Applies the dual-path recurrent stack used by DPDFNet. Frequency is the
    /// intra sequence (bidirectional); time is the inter sequence (causal).
    func applyDPRNN(_ input: MLXArray, prefix: String) throws -> MLXArray {
        guard config.dprnnNumBlocks > 0 else { return input }

        var x = input
        for block in 0..<config.dprnnNumBlocks {
            let blockPrefix = "\(prefix).blocks.\(block)"
            let b = x.shape[0]
            let c = x.shape[1]
            let t = x.shape[2]
            let f = x.shape[3]

            let intraInput = x.transposed(0, 2, 3, 1).reshaped([b * t, f, c])
            let intraForward = try dpdfGRUSequence(
                intraInput,
                prefix: "\(blockPrefix).intra_gru",
                reverse: false
            )
            let intraReverse = try dpdfGRUSequence(
                intraInput,
                prefix: "\(blockPrefix).intra_gru",
                reverse: true
            )
            var intra = MLX.concatenated([intraForward, intraReverse], axis: 2)
            intra = linear(
                intra,
                weight: try w("\(blockPrefix).fc_intra.weight"),
                bias: try w("\(blockPrefix).fc_intra.bias")
            )
            intra = try dpdfLayerNorm(intra, prefix: "\(blockPrefix).ln_intra")
            intra = intra.reshaped([b, t, f, c]).transposed(0, 3, 1, 2)
            x = x + intra

            let interInput = x.transposed(0, 3, 2, 1).reshaped([b * f, t, c])
            var inter = try dpdfGRUSequence(
                interInput,
                prefix: "\(blockPrefix).inter_gru",
                reverse: false
            )
            inter = linear(
                inter,
                weight: try w("\(blockPrefix).fc_inter.weight"),
                bias: try w("\(blockPrefix).fc_inter.bias")
            )
            inter = try dpdfLayerNorm(inter, prefix: "\(blockPrefix).ln_inter")
            inter = inter.reshaped([b, f, t, c]).transposed(0, 3, 2, 1)
            x = x + inter
        }
        return x
    }

    private func dpdfGRUSequence(
        _ input: MLXArray,
        prefix: String,
        reverse: Bool
    ) throws -> MLXArray {
        let suffix = reverse ? "_reverse" : ""
        let sequence = reverse ? input[0..., .stride(by: -1), 0...] : input
        let hiddenSize = try w("\(prefix).weight_hh_l0\(suffix)").shape[1]
        let wih = try w("\(prefix).weight_ih_l0\(suffix)").transposed()
        let whh = try w("\(prefix).weight_hh_l0\(suffix)").transposed()
        let bih = try w("\(prefix).bias_ih_l0\(suffix)")
        let bhh = try w("\(prefix).bias_hh_l0\(suffix)")

        let batch = sequence.shape[0]
        let steps = sequence.shape[1]
        let projected = (MLX.matmul(sequence.reshaped([-1, sequence.shape[2]]), wih) + bih)
            .reshaped([batch, steps, 3 * hiddenSize])
        var hidden = MLXArray.zeros([batch, hiddenSize], dtype: sequence.dtype)
        let one = MLXArray(Float(1)).asType(sequence.dtype)
        var outputs = [MLXArray]()
        outputs.reserveCapacity(steps)

        for step in 0..<steps {
            let gx = projected[0..., step, 0...]
            let gh = MLX.addMM(bhh, hidden, whh)
            let reset = sigmoid(
                gx[0..., 0..<hiddenSize] + gh[0..., 0..<hiddenSize]
            )
            let update = sigmoid(
                gx[0..., hiddenSize..<(2 * hiddenSize)]
                    + gh[0..., hiddenSize..<(2 * hiddenSize)]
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

    func dpdfLayerNorm(_ input: MLXArray, prefix: String) throws -> MLXArray {
        let mean = input.mean(axis: -1, keepDims: true)
        let centered = input - mean
        let variance = centered.square().mean(axis: -1, keepDims: true)
        let normalized = centered / MLX.sqrt(variance + MLXArray(Float(1e-5)).asType(input.dtype))
        return normalized * (try w("\(prefix).weight")) + (try w("\(prefix).bias"))
    }

    func applySubpixelBlock(_ x: MLXArray, prefix: String, fstride: Int) throws -> MLXArray {
        var phases = [MLXArray]()
        phases.reserveCapacity(fstride)
        for phase in 0..<fstride {
            phases.append(try conv2dLayer(
                x,
                weightKey: "\(prefix).0.convs.\(phase).weight",
                bias: weights["\(prefix).0.convs.\(phase).bias"],
                fstride: 1,
                lookahead: 0
            ))
        }

        let b = phases[0].shape[0]
        let c = phases[0].shape[1]
        let t = phases[0].shape[2]
        let f = phases[0].shape[3]
        var y = MLX.concatenated(phases, axis: 1)
            .reshaped([b, fstride, c, t, f])
            .transposed(0, 2, 3, 4, 1)
            .reshaped([b, c, t, f * fstride])
        y = try conv2dLayer(
            y,
            weightKey: "\(prefix).1.weight",
            bias: nil,
            fstride: 1,
            lookahead: 0
        )
        return try batchNorm(y, prefix: "\(prefix).2")
    }
}
