import Foundation

/// Runs an MDX-Net network on one spectrogram chunk.
public protocol MDXExecutor: AnyObject {
    /// input and output: (1, 4, dimF, frames)
    func run(_ input: Tensor) throws -> Tensor
}

/// A plain Swift reference implementation of the graph. Slow, but exact and testable
/// anywhere. The app uses it to check the GPU engine on a small input.
public final class CPUExecutor: MDXExecutor {
    public let graph: MDXGraph

    public init(graph: MDXGraph) { self.graph = graph }

    public func run(_ input: Tensor) throws -> Tensor {
        var values: [String: Tensor] = [graph.inputName: input]
        // drop each value after its last use
        var lastUse: [String: Int] = [:]
        for (i, n) in graph.nodes.enumerated() { for x in n.inputs { lastUse[x] = i } }

        for (i, node) in graph.nodes.enumerated() {
            guard let x = values[node.inputs[0]] else { throw ONNXError.malformed("missing value \(node.inputs[0])") }
            let y: Tensor
            switch node.op {
            case let .conv(w, b, s, p, g): y = try Self.conv(x, w, b, s, p, g)
            case let .convTranspose(w, b, s, p, g): y = try Self.convTranspose(x, w, b, s, p, g)
            case .relu: y = Tensor(shape: x.shape, data: x.data.map { max($0, 0) })
            case let .batchNorm(scale, shift): y = try Self.batchNorm(x, scale, shift)
            case let .matMul(w): y = try Self.matMul(x, w)
            case .add, .mul:
                guard let z = values[node.inputs[1]] else { throw ONNXError.malformed("missing value") }
                guard z.shape == x.shape else { throw ONNXError.unsupported("broadcasting \(x.shape) with \(z.shape)") }
                var d = x.data
                if case .add = node.op { for j in 0..<d.count { d[j] += z.data[j] } }
                else { for j in 0..<d.count { d[j] *= z.data[j] } }
                y = Tensor(shape: x.shape, data: d)
            case let .transpose(perm): y = try Self.transpose(x, perm)
            }
            values[node.output] = y
            for v in node.inputs where lastUse[v] == i && v != node.output { values[v] = nil }
        }
        guard let out = values[graph.outputName] else { throw ONNXError.malformed("no output") }
        return out
    }

    static func conv(_ x: Tensor, _ w: Tensor, _ bias: [Float]?, _ s: [Int], _ p: [Int], _ g: Int) throws -> Tensor {
        guard x.shape.count == 4, x.shape[0] == 1 else { throw ONNXError.unsupported("conv input \(x.shape)") }
        let (c, h, wd) = (x.shape[1], x.shape[2], x.shape[3])
        let (o, cg, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3])
        guard cg * g == c else { throw ONNXError.unsupported("conv channels") }
        let oh = (h + p[0] + p[2] - kh) / s[0] + 1
        let ow = (wd + p[1] + p[3] - kw) / s[1] + 1
        var out = [Float](repeating: 0, count: o * oh * ow)
        let og = o / g
        x.data.withUnsafeBufferPointer { xin in
        w.data.withUnsafeBufferPointer { wt in
        out.withUnsafeMutableBufferPointer { y in
            for oc in 0..<o {
                let yb = y.baseAddress! + oc * oh * ow
                if let bias { for i in 0..<(oh * ow) { yb[i] = bias[oc] } }
                let grp = oc / og
                for ci in 0..<cg {
                    let cin = grp * cg + ci
                    let xb = xin.baseAddress! + cin * h * wd
                    for ky in 0..<kh {
                        for kx in 0..<kw {
                            let wv = wt[((oc * cg + ci) * kh + ky) * kw + kx]
                            for oy in 0..<oh {
                                let iy = oy * s[0] + ky - p[0]
                                if iy < 0 || iy >= h { continue }
                                let xr = xb + iy * wd
                                let yr = yb + oy * ow
                                if s[1] == 1 {
                                    let lo = max(0, p[1] - kx), hi = min(ow, wd + p[1] - kx)
                                    if lo < hi {
                                        let off = kx - p[1]
                                        for ox in lo..<hi { yr[ox] += wv * xr[ox + off] }
                                    }
                                } else {
                                    for ox in 0..<ow {
                                        let ix = ox * s[1] + kx - p[1]
                                        if ix >= 0 && ix < wd { yr[ox] += wv * xr[ix] }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }}}
        return Tensor(shape: [1, o, oh, ow], data: out)
    }

    static func convTranspose(_ x: Tensor, _ w: Tensor, _ bias: [Float]?, _ s: [Int], _ p: [Int], _ g: Int) throws -> Tensor {
        guard x.shape.count == 4, x.shape[0] == 1 else { throw ONNXError.unsupported("convT input \(x.shape)") }
        let (c, h, wd) = (x.shape[1], x.shape[2], x.shape[3])
        let (ci, og, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3])
        guard ci == c else { throw ONNXError.unsupported("convT channels") }
        let o = og * g
        let oh = (h - 1) * s[0] - p[0] - p[2] + kh
        let ow = (wd - 1) * s[1] - p[1] - p[3] + kw
        var out = [Float](repeating: 0, count: o * oh * ow)
        let cpg = c / g
        x.data.withUnsafeBufferPointer { xin in
        w.data.withUnsafeBufferPointer { wt in
        out.withUnsafeMutableBufferPointer { y in
            if let bias {
                for oc in 0..<o { for i in 0..<(oh * ow) { y[oc * oh * ow + i] = bias[oc] } }
            }
            for cin in 0..<c {
                let grp = cin / cpg
                let xb = xin.baseAddress! + cin * h * wd
                for oi in 0..<og {
                    let oc = grp * og + oi
                    let yb = y.baseAddress! + oc * oh * ow
                    for ky in 0..<kh {
                        for kx in 0..<kw {
                            let wv = wt[((cin * og + oi) * kh + ky) * kw + kx]
                            for iy in 0..<h {
                                let oy = iy * s[0] + ky - p[0]
                                if oy < 0 || oy >= oh { continue }
                                for ix in 0..<wd {
                                    let ox = ix * s[1] + kx - p[1]
                                    if ox >= 0 && ox < ow { yb[oy * ow + ox] += wv * xb[iy * wd + ix] }
                                }
                            }
                        }
                    }
                }
            }
        }}}
        return Tensor(shape: [1, o, oh, ow], data: out)
    }

    static func batchNorm(_ x: Tensor, _ scale: [Float], _ shift: [Float]) throws -> Tensor {
        guard x.shape.count >= 2, x.shape[1] == scale.count else { throw ONNXError.unsupported("batch norm shape") }
        let inner = x.shape.dropFirst(2).reduce(1, *)
        var d = x.data
        let c = x.shape[1]
        for n in 0..<x.shape[0] {
            for ch in 0..<c {
                let base = (n * c + ch) * inner
                for i in 0..<inner { d[base + i] = d[base + i] * scale[ch] + shift[ch] }
            }
        }
        return Tensor(shape: x.shape, data: d)
    }

    static func matMul(_ x: Tensor, _ w: Tensor) throws -> Tensor {
        let k = w.shape[0], n = w.shape[1]
        guard x.shape.last == k else { throw ONNXError.unsupported("MatMul \(x.shape) x \(w.shape)") }
        let rows = x.count / k
        var out = [Float](repeating: 0, count: rows * n)
        x.data.withUnsafeBufferPointer { xin in
        w.data.withUnsafeBufferPointer { wt in
        out.withUnsafeMutableBufferPointer { y in
            for r in 0..<rows {
                let yr = y.baseAddress! + r * n
                for kk in 0..<k {
                    let a = xin[r * k + kk]
                    if a == 0 { continue }
                    let wr = wt.baseAddress! + kk * n
                    for j in 0..<n { yr[j] += a * wr[j] }
                }
            }
        }}}
        var shape = x.shape
        shape[shape.count - 1] = n
        return Tensor(shape: shape, data: out)
    }

    static func transpose(_ x: Tensor, _ perm: [Int]) throws -> Tensor {
        guard x.shape.count == 4, perm.count == 4 else { throw ONNXError.unsupported("transpose \(perm)") }
        let s = x.shape
        let os = perm.map { s[$0] }
        var strides = [s[1] * s[2] * s[3], s[2] * s[3], s[3], 1]
        strides = perm.map { strides[$0] }
        var out = [Float](repeating: 0, count: x.count)
        var i = 0
        for a in 0..<os[0] { for b in 0..<os[1] { for c in 0..<os[2] {
            let base = a * strides[0] + b * strides[1] + c * strides[2]
            for d in 0..<os[3] { out[i] = x.data[base + d * strides[3]]; i += 1 }
        }}}
        return Tensor(shape: os, data: out)
    }
}
