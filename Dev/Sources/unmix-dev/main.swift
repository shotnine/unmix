import Foundation
import UnmixCore

// Usage: unmix-dev <dir>   where <dir> holds models/*.onnx and ref/* from the Python scripts.
let dir = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : ".")
var failures = 0
func check(_ ok: Bool, _ what: String) {
    print(ok ? "ok   " : "FAIL ", what)
    if !ok { failures += 1 }
}
func floats(_ url: URL) -> [Float] {
    let d = try! Data(contentsOf: url)
    return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}
func maxRel(_ a: [Float], _ b: [Float]) -> (Float, Float) {
    var md: Float = 0, mb: Float = 0
    for i in 0..<min(a.count, b.count) { md = max(md, abs(a[i] - b[i])); mb = max(mb, abs(b[i])) }
    return (md, mb)
}

// MD5
check(MD5.hex(Data()) == "d41d8cd98f00b204e9800998ecf8427e", "md5 empty")
check(MD5.hex(Data("The quick brown fox jumps over the lazy dog".utf8)) == "9e107d9d372bb6826bd81d3542a419d6", "md5 fox")

// Model files: hash, parse, run against onnxruntime
for (file, ref) in [("UVR-MDX-NET-Inst_HQ_3.onnx", "hq3"), ("kuielab_a_bass.onnx", "bass")] {
    let url = dir.appendingPathComponent("models/\(file)")
    let t0 = Date()
    let h = try! MD5.uvrModelHash(of: url)
    let model = CatalogModel.named(file)!
    check(h == model.hash, "\(file) hash \(h) (\(String(format: "%.1f", Date().timeIntervalSince(t0)))s)")
    let g = try! MDXGraph.load(contentsOf: url)
    check(g.nodes.count == 178 && g.dimF == model.params.dimF && g.dimT == model.params.dimT,
          "\(file) parsed: \(g.nodes.count) nodes, input \(g.inputShape)")
    let x = floats(dir.appendingPathComponent("ref/\(ref).in"))
    let want = floats(dir.appendingPathComponent("ref/\(ref).out"))
    let t1 = Date()
    let y = try! CPUExecutor(graph: g).run(Tensor(shape: [1, 4, g.dimF, 32], data: x))
    let (d, m) = maxRel(y.data, want)
    check(y.shape == [1, 4, g.dimF, 32] && d < 1e-3 * max(m, 1), "\(file) CPU network matches onnxruntime: max diff \(d) of \(m) (\(String(format: "%.1f", Date().timeIntervalSince(t1)))s)")
}

// FFT against a direct DFT
for n in [4096, 5120, 6144, 7680] {
    let fft = try! FFT(n)
    var re = (0..<n).map { _ in Float.random(in: -1...1) }, im = (0..<n).map { _ in Float.random(in: -1...1) }
    var orr = [Float](repeating: 0, count: n), oi = orr
    fft.forward(&re, &im, &orr, &oi)
    var worst: Double = 0
    for k in [0, 1, 7, n / 3, n / 2, n - 1] {
        var sr = 0.0, si = 0.0
        for j in 0..<n {
            let a = -2 * Double.pi * Double(j * k % n) / Double(n)
            sr += Double(re[j]) * cos(a) - Double(im[j]) * sin(a)
            si += Double(re[j]) * sin(a) + Double(im[j]) * cos(a)
        }
        worst = max(worst, abs(sr - Double(orr[k])), abs(si - Double(oi[k])))
    }
    check(worst < 0.05, "fft \(n) vs DFT, worst \(worst)")
}

// STFT and the demix loop against the Python (torch) reference
let stftIn = dir.appendingPathComponent("ref/stft.in")
if FileManager.default.fileExists(atPath: stftIn.path) {
    let x = floats(stftIn)
    let s = try! STFT(nFFT: 6144, hop: 1024, dimF: 3072)
    let t = s.frames(for: x.count)
    var re = [Float](repeating: 0, count: 3072 * t), im = re
    s.forward(x, count: x.count, re: &re, im: &im, skipBins: 0)
    let want = floats(dir.appendingPathComponent("ref/stft.out")) // (2, 3072, t): re then im
    let (d1, m1) = maxRel(re + im, want)
    check(d1 < 1e-3 * m1, "stft vs torch: max diff \(d1) of \(m1)")
    var back = [Float](repeating: 0, count: 1024 * (t - 1))
    s.inverse(re: want, im: Array(want[(3072 * t)...]), frames: t, into: &back)
    let wantBack = floats(dir.appendingPathComponent("ref/istft.out"))
    let (d2, m2) = maxRel(back, wantBack)
    check(back.count == wantBack.count && d2 < 1e-4 * max(m2, 1), "istft vs torch: max diff \(d2) of \(m2), \(back.count) vs \(wantBack.count)")
}

let mixIn = dir.appendingPathComponent("ref/mix.in")
if FileManager.default.fileExists(atPath: mixIn.path) {
    // A stand-in network (x * 0.5 per bin) so the loop can be checked without the real one.
    final class Half: MDXExecutor {
        func run(_ input: Tensor) throws -> Tensor { Tensor(shape: input.shape, data: input.data.map { $0 * 0.5 }) }
    }
    let x = floats(mixIn)
    let n = x.count / 2
    let mix = StereoAudio(left: Array(x[..<n]), right: Array(x[n...]))
    let p = CatalogModel.named("UVR-MDX-NET-Inst_HQ_3.onnx")!.params
    let sep = try! MDXSeparator(params: p, executor: Half())
    let t0 = Date()
    let r = try! sep.separate(mix)
    let want = floats(dir.appendingPathComponent("ref/mix.out")) // primary L, R, secondary L, R
    let got = r.primary.left + r.primary.right + r.secondary.left + r.secondary.right
    let (d, m) = maxRel(got, want)
    check(got.count == want.count && d < 1e-4 * max(m, 1), "demix loop vs UVR's (torch): max diff \(d) of \(m) (\(String(format: "%.1f", Date().timeIntervalSince(t0)))s for \(n) samples)")
}

print(failures == 0 ? "all passed" : "\(failures) failed")
exit(failures == 0 ? 0 : 1)
