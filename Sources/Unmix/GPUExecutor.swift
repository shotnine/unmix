import Foundation
import Metal
import MetalPerformanceShadersGraph
import UnmixCore

enum GPUError: LocalizedError {
    case noDevice
    case badValue(String)
    case run(String)

    var errorDescription: String? {
        switch self {
        case .noDevice: return "This device has no Metal GPU."
        case .badValue(let s): return "The network couldn't be built (\(s))."
        case .run(let s): return "The GPU stopped: \(s)"
        }
    }
}

/// Runs an MDX-Net graph on the GPU with MPSGraph, for a fixed number of frames.
final class GPUExecutor: MDXExecutor {
    let graph: MPSGraph
    let device: MTLDevice
    let queue: MTLCommandQueue
    let input: MPSGraphTensor
    let output: MPSGraphTensor
    let shape: [Int]
    let executable: MPSGraphExecutable

    /// frames: the spectrogram width, the model's dimT for separation.
    /// half: run in 16-bit floats (faster, a little less exact).
    init(graph g: MDXGraph, frames: Int, half: Bool = false) throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw GPUError.noDevice
        }
        self.device = device
        self.queue = queue
        let graph = MPSGraph()
        self.graph = graph
        shape = [1, 4, g.dimF, frames]
        let dt: MPSDataType = half ? .float16 : .float32
        input = graph.placeholder(shape: shape.map { NSNumber(value: $0) }, dataType: .float32, name: "input")

        func constant(_ values: [Float], _ shape: [Int]) -> MPSGraphTensor {
            let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
            let t = graph.constant(data, shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
            return half ? graph.cast(t, to: .float16, name: nil) : t
        }

        var values: [String: MPSGraphTensor] = [g.inputName: half ? graph.cast(input, to: dt, name: nil) : input]
        var shapes: [String: [Int]] = [g.inputName: shape]

        for node in g.nodes {
            guard let x = values[node.inputs[0]], let xs = shapes[node.inputs[0]] else {
                throw GPUError.badValue("missing \(node.inputs[0])")
            }
            var y: MPSGraphTensor
            var ys = xs
            switch node.op {
            case let .conv(w, b, s, p, group):
                guard let d = MPSGraphConvolution2DOpDescriptor(
                    strideInX: s[1], strideInY: s[0], dilationRateInX: 1, dilationRateInY: 1, groups: group,
                    paddingLeft: p[1], paddingRight: p[3], paddingTop: p[0], paddingBottom: p[2],
                    paddingStyle: .explicit, dataLayout: .NCHW, weightsLayout: .OIHW) else {
                    throw GPUError.badValue("conv descriptor")
                }
                y = graph.convolution2D(x, weights: constant(w.data, w.shape), descriptor: d, name: nil)
                let o = w.shape[0]
                ys = [xs[0], o, (xs[2] + p[0] + p[2] - w.shape[2]) / s[0] + 1, (xs[3] + p[1] + p[3] - w.shape[3]) / s[1] + 1]
                if let b { y = graph.addition(y, constant(b, [1, o, 1, 1]), name: nil) }
            case let .convTranspose(w, b, s, p, group):
                // ONNX stores (in, out / group, kH, kW): the forward convolution's OIHW weights,
                // seen from the transpose's output.
                guard let d = MPSGraphConvolution2DOpDescriptor(
                    strideInX: s[1], strideInY: s[0], dilationRateInX: 1, dilationRateInY: 1, groups: group,
                    paddingLeft: p[1], paddingRight: p[3], paddingTop: p[0], paddingBottom: p[2],
                    paddingStyle: .explicit, dataLayout: .NCHW, weightsLayout: .OIHW) else {
                    throw GPUError.badValue("convT descriptor")
                }
                let o = w.shape[1] * group
                ys = [xs[0], o, (xs[2] - 1) * s[0] - p[0] - p[2] + w.shape[2], (xs[3] - 1) * s[1] - p[1] - p[3] + w.shape[3]]
                y = graph.convolutionTranspose2D(x, weights: constant(w.data, w.shape),
                                                 outputShape: ys.map { NSNumber(value: $0) }, descriptor: d, name: nil)
                if let b { y = graph.addition(y, constant(b, [1, o, 1, 1]), name: nil) }
            case .relu:
                y = graph.reLU(with: x, name: nil)
            case let .batchNorm(scale, shift):
                let c = scale.count
                y = graph.addition(graph.multiplication(x, constant(scale, [1, c, 1, 1]), name: nil),
                                   constant(shift, [1, c, 1, 1]), name: nil)
            case let .matMul(w):
                let k = w.shape[0], n = w.shape[1]
                guard xs.last == k else { throw GPUError.badValue("matmul \(xs) x \(w.shape)") }
                y = graph.matrixMultiplication(primary: x, secondary: constant(w.data, [1, 1, k, n]), name: nil)
                ys[ys.count - 1] = n
            case .add, .mul:
                guard let z = values[node.inputs[1]], shapes[node.inputs[1]] == xs else {
                    throw GPUError.badValue("elementwise shapes")
                }
                if case .add = node.op { y = graph.addition(x, z, name: nil) }
                else { y = graph.multiplication(x, z, name: nil) }
            case let .transpose(perm):
                y = graph.transpose(x, permutation: perm.map { NSNumber(value: $0) }, name: nil)
                ys = perm.map { xs[$0] }
            }
            values[node.output] = y
            shapes[node.output] = ys
        }
        guard let out = values[g.outputName], shapes[g.outputName] == shape else {
            throw GPUError.badValue("output shape \(shapes[g.outputName] ?? [])")
        }
        output = half ? graph.cast(out, to: .float32, name: nil) : out

        let feeds = [input: MPSGraphShapedType(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)]
        executable = graph.compile(with: MPSGraphDevice(mtlDevice: device), feeds: feeds,
                                   targetTensors: [output], targetOperations: nil, compilationDescriptor: nil)
    }

    func run(_ x: Tensor) throws -> Tensor {
        guard x.shape == shape else { throw GPUError.badValue("input \(x.shape), expected \(shape)") }
        let gd = MPSGraphDevice(mtlDevice: device)
        let data = x.data.withUnsafeBufferPointer { Data(buffer: $0) }
        let td = MPSGraphTensorData(device: gd, data: data, shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        let results = executable.run(with: queue, inputs: [td], results: nil, executionDescriptor: nil)
        guard let r = results.first else { throw GPUError.run("no result") }
        var out = Tensor(zeros: shape)
        out.data.withUnsafeMutableBytes { buf in
            r.mpsndarray().readBytes(buf.baseAddress!, strideBytes: nil)
        }
        return out
    }
}
