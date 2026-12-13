import Foundation
#if canImport(Accelerate)
import Accelerate
#endif

/// A mixed-radix complex FFT (radices 2, 3, 4 and 5), after KISS FFT.
/// Sizes are those MDX-Net models use: 4096, 5120, 6144, 7680, 8192, 16384.
public final class FFT: @unchecked Sendable {
    public let n: Int
    private let factors: [(p: Int, m: Int)]
    private let twRe: [Float]
    private let twIm: [Float]
    #if canImport(Accelerate)
    private let setup: vDSP_DFT_Setup?
    /// false: the portable Swift FFT (for checking Accelerate's against it)
    public var useAccelerate = true
    #endif

    public init(_ n: Int) throws {
        self.n = n
        var f: [(Int, Int)] = []
        var rest = n
        for p in [4, 2, 3, 5] {
            while rest % p == 0 && rest > 1 {
                rest /= p
                f.append((p, rest))
            }
        }
        guard rest == 1 else { throw ONNXError.unsupported("an FFT size of \(n)") }
        factors = f
        var re = [Float](repeating: 0, count: n), im = re
        for i in 0..<n {
            let a = -2.0 * Double.pi * Double(i) / Double(n)
            re[i] = Float(cos(a)); im[i] = Float(sin(a))
        }
        twRe = re; twIm = im
        #if canImport(Accelerate)
        setup = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(n), .FORWARD)
        #endif
    }

    deinit {
        #if canImport(Accelerate)
        if let setup { vDSP_DFT_DestroySetup(setup) }
        #endif
    }

    /// Whether the fast Accelerate transform is in use.
    public var isAccelerated: Bool {
        #if canImport(Accelerate)
        return setup != nil && useAccelerate
        #else
        return false
        #endif
    }

    /// Forward transform of (inRe, inIm) into (outRe, outIm). Buffers must hold n values.
    public func forward(_ inRe: UnsafePointer<Float>, _ inIm: UnsafePointer<Float>,
                        _ outRe: UnsafeMutablePointer<Float>, _ outIm: UnsafeMutablePointer<Float>) {
        #if canImport(Accelerate)
        if let setup, useAccelerate {
            vDSP_DFT_Execute(setup, inRe, inIm, outRe, outIm)
            return
        }
        #endif
        twRe.withUnsafeBufferPointer { tr in
            twIm.withUnsafeBufferPointer { ti in
                work(outRe, outIm, inRe, inIm, fstride: 1, level: 0, tr.baseAddress!, ti.baseAddress!)
            }
        }
    }

    private func work(_ oRe: UnsafeMutablePointer<Float>, _ oIm: UnsafeMutablePointer<Float>,
                      _ iRe: UnsafePointer<Float>, _ iIm: UnsafePointer<Float>,
                      fstride: Int, level: Int, _ tr: UnsafePointer<Float>, _ ti: UnsafePointer<Float>) {
        let (p, m) = factors[level]
        if m == 1 {
            for k in 0..<p {
                oRe[k] = iRe[k * fstride]
                oIm[k] = iIm[k * fstride]
            }
        } else {
            for k in 0..<p {
                work(oRe + k * m, oIm + k * m, iRe + k * fstride, iIm + k * fstride,
                     fstride: fstride * p, level: level + 1, tr, ti)
            }
        }
        switch p {
        case 2: butterfly2(oRe, oIm, fstride, m, tr, ti)
        case 4: butterfly4(oRe, oIm, fstride, m, tr, ti)
        default: butterflyGeneric(oRe, oIm, fstride, p, m, tr, ti)
        }
    }

    @inline(__always)
    private func butterfly2(_ re: UnsafeMutablePointer<Float>, _ im: UnsafeMutablePointer<Float>,
                            _ fstride: Int, _ m: Int, _ tr: UnsafePointer<Float>, _ ti: UnsafePointer<Float>) {
        for u in 0..<m {
            let wr = tr[u * fstride], wi = ti[u * fstride]
            let br = re[u + m] * wr - im[u + m] * wi
            let bi = re[u + m] * wi + im[u + m] * wr
            re[u + m] = re[u] - br; im[u + m] = im[u] - bi
            re[u] += br; im[u] += bi
        }
    }

    @inline(__always)
    private func butterfly4(_ re: UnsafeMutablePointer<Float>, _ im: UnsafeMutablePointer<Float>,
                            _ fstride: Int, _ m: Int, _ tr: UnsafePointer<Float>, _ ti: UnsafePointer<Float>) {
        for u in 0..<m {
            let i1 = u * fstride, i2 = 2 * u * fstride, i3 = 3 * u * fstride
            let s0r = re[u + m] * tr[i1] - im[u + m] * ti[i1]
            let s0i = re[u + m] * ti[i1] + im[u + m] * tr[i1]
            let s1r = re[u + 2 * m] * tr[i2] - im[u + 2 * m] * ti[i2]
            let s1i = re[u + 2 * m] * ti[i2] + im[u + 2 * m] * tr[i2]
            let s2r = re[u + 3 * m] * tr[i3] - im[u + 3 * m] * ti[i3]
            let s2i = re[u + 3 * m] * ti[i3] + im[u + 3 * m] * tr[i3]
            let s5r = re[u] - s1r, s5i = im[u] - s1i
            let ar = re[u] + s1r, ai = im[u] + s1i
            let s3r = s0r + s2r, s3i = s0i + s2i
            let s4r = s0r - s2r, s4i = s0i - s2i
            re[u + 2 * m] = ar - s3r; im[u + 2 * m] = ai - s3i
            re[u] = ar + s3r; im[u] = ai + s3i
            // forward transform: multiply s4 by -i
            re[u + m] = s5r + s4i; im[u + m] = s5i - s4r
            re[u + 3 * m] = s5r - s4i; im[u + 3 * m] = s5i + s4r
        }
    }

    private func butterflyGeneric(_ re: UnsafeMutablePointer<Float>, _ im: UnsafeMutablePointer<Float>,
                                  _ fstride: Int, _ p: Int, _ m: Int,
                                  _ tr: UnsafePointer<Float>, _ ti: UnsafePointer<Float>) {
        var sr = [Float](repeating: 0, count: p), si = sr
        for u in 0..<m {
            var k = u
            for q in 0..<p { sr[q] = re[k]; si[q] = im[k]; k += m }
            k = u
            for _ in 0..<p {
                var accR = sr[0], accI = si[0]
                var tw = 0
                for q in 1..<p {
                    tw += fstride * k
                    if tw >= n { tw -= n }
                    accR += sr[q] * tr[tw] - si[q] * ti[tw]
                    accI += sr[q] * ti[tw] + si[q] * tr[tw]
                }
                re[k] = accR; im[k] = accI
                k += m
            }
        }
    }
}

/// The STFT and inverse STFT of torch.stft / torch.istft with center=True, a periodic
/// Hann window and reflect padding, as UVR's MDX-Net code calls them.
public final class STFT: @unchecked Sendable {
    public let nFFT: Int
    public let hop: Int
    public let dimF: Int
    public let window: [Float]
    public let fft: FFT

    public init(nFFT: Int, hop: Int, dimF: Int) throws {
        self.nFFT = nFFT
        self.hop = hop
        self.dimF = dimF
        fft = try FFT(nFFT)
        window = (0..<nFFT).map { Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double($0) / Double(nFFT))) }
    }

    public func frames(for length: Int) -> Int { 1 + length / hop }

    /// Spectrogram of one channel, the first dimF bins: re and im laid out [bin][frame].
    /// `skipBins` low bins are written as zero (UVR zeroes the lowest three).
    public func forward(_ x: UnsafePointer<Float>, count length: Int,
                        re outRe: UnsafeMutablePointer<Float>, im outIm: UnsafeMutablePointer<Float>,
                        skipBins: Int = 0) {
        let pad = nFFT / 2
        let t = frames(for: length)
        // in: (xr, zero), out: (yr, yi)
        var xr = [Float](repeating: 0, count: nFFT), zero = xr, yr = xr, yi = xr
        xr.withUnsafeMutableBufferPointer { xr in
        zero.withUnsafeMutableBufferPointer { zero in
        yr.withUnsafeMutableBufferPointer { yr in
        yi.withUnsafeMutableBufferPointer { yi in
            window.withUnsafeBufferPointer { w in
                for frame in 0..<t {
                    let start = frame * hop - pad
                    for i in 0..<nFFT {
                        var j = start + i
                        if j < 0 { j = -j }
                        if j >= length { j = 2 * (length - 1) - j }
                        xr[i] = x[j] * w[i]
                    }
                    fft.forward(xr.baseAddress!, zero.baseAddress!, yr.baseAddress!, yi.baseAddress!)
                    for b in 0..<dimF {
                        outRe[b * t + frame] = b < skipBins ? 0 : yr[b]
                        outIm[b * t + frame] = b < skipBins ? 0 : yi[b]
                    }
                }
            }
        }}}}
    }

    /// The inverse of `forward` for a spectrogram of dimF bins (the rest zero) and t frames:
    /// hop * (t - 1) samples written to `out`.
    public func inverse(re: UnsafePointer<Float>, im: UnsafePointer<Float>, frames t: Int,
                        into out: UnsafeMutablePointer<Float>) {
        let pad = nFFT / 2
        let total = nFFT + hop * (t - 1)
        var acc = [Float](repeating: 0, count: total), env = acc
        var xr = [Float](repeating: 0, count: nFFT), xi = xr, yr = xr, yi = xr
        let bins = min(dimF, nFFT / 2 + 1)
        acc.withUnsafeMutableBufferPointer { acc in
        env.withUnsafeMutableBufferPointer { env in
        xr.withUnsafeMutableBufferPointer { xr in
        xi.withUnsafeMutableBufferPointer { xi in
        yr.withUnsafeMutableBufferPointer { yr in
        yi.withUnsafeMutableBufferPointer { yi in
            window.withUnsafeBufferPointer { w in
                let scale = 1 / Float(nFFT)
                for frame in 0..<t {
                    // Hermitian spectrum, conjugated so a forward FFT computes the inverse.
                    for i in 0..<nFFT { xr[i] = 0; xi[i] = 0 }
                    for b in 0..<bins {
                        let r = re[b * t + frame]
                        var m = im[b * t + frame]
                        if b == 0 || (nFFT % 2 == 0 && b == nFFT / 2) { m = 0 }
                        xr[b] = r; xi[b] = -m
                        if b > 0 && b < nFFT - b {
                            xr[nFFT - b] = r; xi[nFFT - b] = m
                        }
                    }
                    fft.forward(xr.baseAddress!, xi.baseAddress!, yr.baseAddress!, yi.baseAddress!)
                    let o = frame * hop
                    for i in 0..<nFFT {
                        acc[o + i] += yr[i] * scale * w[i]
                        env[o + i] += w[i] * w[i]
                    }
                }
                let n = hop * (t - 1)
                for i in 0..<n {
                    let e = env[i + pad]
                    out[i] = e > 1e-11 ? acc[i + pad] / e : 0
                }
            }
        }}}}}}
    }
}
