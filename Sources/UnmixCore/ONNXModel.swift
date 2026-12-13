import Foundation

/// A minimal reader for the protobuf wire format, enough for ONNX model files.
struct ProtoReader {
    let bytes: UnsafeRawBufferPointer
    var pos: Int
    let end: Int

    init(_ bytes: UnsafeRawBufferPointer, from start: Int = 0, to end: Int? = nil) {
        self.bytes = bytes
        self.pos = start
        self.end = end ?? bytes.count
    }

    var atEnd: Bool { pos >= end }

    mutating func varint() throws -> UInt64 {
        var result: UInt64 = 0
        var shift: UInt64 = 0
        while true {
            guard pos < end, shift < 64 else { throw ONNXError.malformed("varint") }
            let b = bytes[pos]; pos += 1
            result |= UInt64(b & 0x7F) << shift
            if b & 0x80 == 0 { return result }
            shift += 7
        }
    }

    /// Next field: (number, wire type). Nil at the end of the message.
    mutating func field() throws -> (Int, Int)? {
        if atEnd { return nil }
        let key = try varint()
        return (Int(key >> 3), Int(key & 7))
    }

    /// The byte range of a length-delimited field.
    mutating func lengthDelimited() throws -> Range<Int> {
        let n = Int(try varint())
        guard n >= 0, pos + n <= end else { throw ONNXError.malformed("length") }
        defer { pos += n }
        return pos..<(pos + n)
    }

    mutating func fixed32() throws -> UInt32 {
        guard pos + 4 <= end else { throw ONNXError.malformed("fixed32") }
        defer { pos += 4 }
        return bytes.loadUnaligned(fromByteOffset: pos, as: UInt32.self).littleEndian
    }

    mutating func skip(_ wire: Int) throws {
        switch wire {
        case 0: _ = try varint()
        case 1: pos += 8
        case 2: _ = try lengthDelimited()
        case 5: pos += 4
        default: throw ONNXError.malformed("wire type \(wire)")
        }
        if pos > end { throw ONNXError.malformed("skip") }
    }

    func string(_ r: Range<Int>) -> String {
        String(decoding: UnsafeRawBufferPointer(rebasing: bytes[r]), as: UTF8.self)
    }

    func sub(_ r: Range<Int>) -> ProtoReader { ProtoReader(bytes, from: r.lowerBound, to: r.upperBound) }

    /// Repeated int64 that may be packed (wire 2) or not (wire 0).
    mutating func ints(_ wire: Int, into a: inout [Int]) throws {
        if wire == 2 {
            var s = sub(try lengthDelimited())
            while !s.atEnd { a.append(Int(Int64(bitPattern: try s.varint()))) }
        } else {
            a.append(Int(Int64(bitPattern: try varint())))
        }
    }

    mutating func floats(_ wire: Int, into a: inout [Float]) throws {
        if wire == 2 {
            var s = sub(try lengthDelimited())
            while !s.atEnd { a.append(Float(bitPattern: try s.fixed32())) }
        } else {
            a.append(Float(bitPattern: try fixed32()))
        }
    }
}

public enum ONNXError: Error, CustomStringConvertible {
    case malformed(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .malformed(let s): return "The model file is damaged (\(s))."
        case .unsupported(let s): return "This model isn't supported: \(s)."
        }
    }
}

/// A float tensor: shape and row-major values.
public struct Tensor: Sendable {
    public var shape: [Int]
    public var data: [Float]

    public init(shape: [Int], data: [Float]) {
        self.shape = shape
        self.data = data
    }

    public init(zeros shape: [Int]) {
        self.shape = shape
        self.data = [Float](repeating: 0, count: shape.reduce(1, *))
    }

    public var count: Int { data.count }
}

/// One operation of an MDX-Net graph, with its weights resolved.
public enum Op: Sendable {
    case conv(weight: Tensor, bias: [Float]?, stride: [Int], pads: [Int], group: Int)
    /// weight is (inChannels, outChannels / group, kH, kW), as ONNX stores it.
    case convTranspose(weight: Tensor, bias: [Float]?, stride: [Int], pads: [Int], group: Int)
    case relu
    /// Inference batch norm folded into y = x * scale[c] + shift[c].
    case batchNorm(scale: [Float], shift: [Float])
    /// x (..., K) times weight (K, N).
    case matMul(weight: Tensor)
    case add
    case mul
    case transpose(perm: [Int])
}

public struct Node: Sendable {
    public var op: Op
    public var inputs: [String]
    public var output: String
}

/// An MDX-Net ONNX graph, reduced to what the separator needs.
public struct MDXGraph: Sendable {
    public var nodes: [Node]
    public var inputName: String
    public var outputName: String
    /// Input shape without the batch: (4, dimF, dimT).
    public var inputShape: [Int]

    public var dimF: Int { inputShape[1] }
    public var dimT: Int { inputShape[2] }

    public static func load(contentsOf url: URL) throws -> MDXGraph {
        let data = try Data(contentsOf: url, options: .alwaysMapped)
        return try parse(data)
    }

    public static func parse(_ data: Data) throws -> MDXGraph {
        try data.withUnsafeBytes { raw in
            var r = ProtoReader(raw)
            var graphRange: Range<Int>?
            while let (f, w) = try r.field() {
                if f == 7, w == 2 { graphRange = try r.lengthDelimited() } else { try r.skip(w) }
            }
            guard let g = graphRange else { throw ONNXError.malformed("no graph") }
            return try parseGraph(r.sub(g))
        }
    }

    private struct RawNode {
        var opType = ""
        var inputs: [String] = []
        var outputs: [String] = []
        var ints: [String: [Int]] = [:]
        var floats: [String: Float] = [:]
        var intValue: [String: Int] = [:]
    }

    private static func parseGraph(_ reader: ProtoReader) throws -> MDXGraph {
        var r = reader
        var raws: [RawNode] = []
        var initializers: [String: Tensor] = [:]
        var inputs: [(String, [Int])] = []
        var outputs: [String] = []

        while let (f, w) = try r.field() {
            switch (f, w) {
            case (1, 2): raws.append(try parseNode(r.sub(try r.lengthDelimited())))
            case (5, 2):
                let (name, t) = try parseTensor(r.sub(try r.lengthDelimited()))
                initializers[name] = t
            case (11, 2): inputs.append(try parseValueInfo(r.sub(try r.lengthDelimited())))
            case (12, 2): outputs.append(try parseValueInfo(r.sub(try r.lengthDelimited())).0)
            default: try r.skip(w)
            }
        }

        // Older exports list the weights among the inputs too.
        let realInputs = inputs.filter { initializers[$0.0] == nil }
        guard realInputs.count == 1, outputs.count == 1 else { throw ONNXError.unsupported("expected one input and one output") }
        let (inputName, dims) = realInputs[0]
        guard dims.count == 4, dims[1] == 4, dims[2] > 0, dims[3] > 0 else {
            throw ONNXError.unsupported("input shape \(dims) is not an MDX-Net spectrogram")
        }

        func weight(_ name: String) throws -> Tensor {
            guard let t = initializers[name] else { throw ONNXError.unsupported("missing weight \(name)") }
            return t
        }

        var nodes: [Node] = []
        for n in raws {
            guard let out = n.outputs.first else { throw ONNXError.malformed("node without output") }
            let op: Op
            var ins = [n.inputs.first ?? ""]
            switch n.opType {
            case "Conv", "ConvTranspose":
                let wt = try weight(n.inputs[1])
                let bias = n.inputs.count > 2 && !n.inputs[2].isEmpty ? try weight(n.inputs[2]).data : nil
                let stride = n.ints["strides"] ?? [1, 1]
                let pads = n.ints["pads"] ?? [0, 0, 0, 0]
                let dil = n.ints["dilations"] ?? [1, 1]
                let group = n.intValue["group"] ?? 1
                guard wt.shape.count == 4, dil.allSatisfy({ $0 == 1 }), pads.count == 4 else {
                    throw ONNXError.unsupported("\(n.opType) with dilation or a non-2D kernel")
                }
                if n.opType == "ConvTranspose" {
                    if let op = n.ints["output_padding"], op.contains(where: { $0 != 0 }) {
                        throw ONNXError.unsupported("ConvTranspose output padding")
                    }
                    op = .convTranspose(weight: wt, bias: bias, stride: stride, pads: pads, group: group)
                } else {
                    op = .conv(weight: wt, bias: bias, stride: stride, pads: pads, group: group)
                }
            case "Relu":
                op = .relu
            case "BatchNormalization":
                let eps = n.floats["epsilon"] ?? 1e-5
                let g = try weight(n.inputs[1]).data, b = try weight(n.inputs[2]).data
                let m = try weight(n.inputs[3]).data, v = try weight(n.inputs[4]).data
                var scale = [Float](repeating: 0, count: g.count), shift = scale
                for c in 0..<g.count {
                    scale[c] = g[c] / (v[c] + eps).squareRoot()
                    shift[c] = b[c] - m[c] * scale[c]
                }
                op = .batchNorm(scale: scale, shift: shift)
            case "MatMul":
                guard let wt = initializers[n.inputs[1]], wt.shape.count == 2 else {
                    throw ONNXError.unsupported("MatMul of two activations")
                }
                op = .matMul(weight: wt)
            case "Add", "Mul":
                if n.inputs.contains(where: { initializers[$0] != nil }) {
                    throw ONNXError.unsupported("\(n.opType) with a constant")
                }
                op = n.opType == "Add" ? .add : .mul
                ins = n.inputs
            case "Transpose":
                op = .transpose(perm: n.ints["perm"] ?? [])
            default:
                throw ONNXError.unsupported("operation \(n.opType)")
            }
            nodes.append(Node(op: op, inputs: ins, output: out))
        }
        return MDXGraph(nodes: nodes, inputName: inputName, outputName: outputs[0], inputShape: Array(dims.dropFirst()))
    }

    private static func parseNode(_ reader: ProtoReader) throws -> RawNode {
        var r = reader
        var n = RawNode()
        while let (f, w) = try r.field() {
            switch (f, w) {
            case (1, 2): n.inputs.append(r.string(try r.lengthDelimited()))
            case (2, 2): n.outputs.append(r.string(try r.lengthDelimited()))
            case (4, 2): n.opType = r.string(try r.lengthDelimited())
            case (5, 2):
                var a = r.sub(try r.lengthDelimited())
                var name = "", ints: [Int] = [], fl: [Float] = [], i: Int?, fv: Float?
                while let (af, aw) = try a.field() {
                    switch (af, aw) {
                    case (1, 2): name = a.string(try a.lengthDelimited())
                    case (2, 5): fv = Float(bitPattern: try a.fixed32())
                    case (3, 0): i = Int(Int64(bitPattern: try a.varint()))
                    case (7, _): try a.floats(aw, into: &fl)
                    case (8, _): try a.ints(aw, into: &ints)
                    default: try a.skip(aw)
                    }
                }
                if !ints.isEmpty { n.ints[name] = ints }
                if let fv { n.floats[name] = fv }
                if let i { n.intValue[name] = i }
            default: try r.skip(w)
            }
        }
        return n
    }

    private static func parseTensor(_ reader: ProtoReader) throws -> (String, Tensor) {
        var r = reader
        var dims: [Int] = [], name = "", type = 1
        var floatData: [Float] = []
        var raw: Range<Int>?
        while let (f, w) = try r.field() {
            switch (f, w) {
            case (1, _): try r.ints(w, into: &dims)
            case (2, 0): type = Int(try r.varint())
            case (4, _): try r.floats(w, into: &floatData)
            case (8, 2): name = r.string(try r.lengthDelimited())
            case (9, 2): raw = try r.lengthDelimited()
            case (13, 2): throw ONNXError.unsupported("weights in a separate file")
            default: try r.skip(w)
            }
        }
        guard type == 1 else { throw ONNXError.unsupported("weights that aren't 32-bit floats") }
        let count = dims.reduce(1, *)
        var values: [Float]
        if let raw {
            guard raw.count == count * 4 else { throw ONNXError.malformed("weight size of \(name)") }
            values = [Float](repeating: 0, count: count)
            values.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: UnsafeRawBufferPointer(rebasing: r.bytes[raw]))
            }
        } else {
            guard floatData.count == count else { throw ONNXError.malformed("weight size of \(name)") }
            values = floatData
        }
        return (name, Tensor(shape: dims, data: values))
    }

    private static func parseValueInfo(_ reader: ProtoReader) throws -> (String, [Int]) {
        var r = reader
        var name = "", dims: [Int] = []
        while let (f, w) = try r.field() {
            switch (f, w) {
            case (1, 2): name = r.string(try r.lengthDelimited())
            case (2, 2):
                // TypeProto.tensor_type(1).shape(2).dim(1).dim_value(1)
                var t = r.sub(try r.lengthDelimited())
                while let (tf, tw) = try t.field() {
                    guard tf == 1, tw == 2 else { try t.skip(tw); continue }
                    var tt = t.sub(try t.lengthDelimited())
                    while let (sf, sw) = try tt.field() {
                        guard sf == 2, sw == 2 else { try tt.skip(sw); continue }
                        var shape = tt.sub(try tt.lengthDelimited())
                        while let (df, dw) = try shape.field() {
                            guard df == 1, dw == 2 else { try shape.skip(dw); continue }
                            var d = shape.sub(try shape.lengthDelimited())
                            var v = -1
                            while let (vf, vw) = try d.field() {
                                if vf == 1, vw == 0 { v = Int(try d.varint()) } else { try d.skip(vw) }
                            }
                            dims.append(v)
                        }
                    }
                }
            default: try r.skip(w)
            }
        }
        return (name, dims)
    }
}
