import Foundation
import UnmixCore

/// Checks the GPU network and the fast FFT against the plain Swift versions,
/// which are tested against UVR's own code.
enum EngineCheck {
    struct Line: Identifiable {
        let id = UUID()
        var ok: Bool
        var text: String
    }

    static func run(model: InstalledModel, report: @escaping @Sendable (Line) -> Void) async {
        await Task.detached(priority: .userInitiated) {
            // 1. FFT
            for n in [model.params.nFFT] {
                do {
                    let fast = try FFT(n), plain = try FFT(n)
                    #if canImport(Accelerate)
                    plain.useAccelerate = false
                    #endif
                    var re = (0..<n).map { _ in Float.random(in: -1...1) }, im = [Float](repeating: 0, count: n)
                    var a = re, b = re, c = re, d = re
                    fast.forward(&re, &im, &a, &b)
                    plain.forward(&re, &im, &c, &d)
                    var diff: Float = 0
                    for i in 0..<n { diff = max(diff, abs(a[i] - c[i]), abs(b[i] - d[i])) }
                    report(Line(ok: diff < 1e-2, text: "FFT \(n) (\(fast.isAccelerated ? "Accelerate" : "Swift")): differs by \(String(format: "%.1e", diff))"))
                } catch {
                    report(Line(ok: false, text: "FFT: \(error)"))
                }
            }

            // 2. network on a small input
            do {
                let t0 = Date()
                let graph = try MDXGraph.load(contentsOf: model.url)
                report(Line(ok: true, text: "\(model.name): read \(graph.nodes.count) layers in \(String(format: "%.1f", Date().timeIntervalSince(t0))) s"))
                var x = Tensor(zeros: [1, 4, graph.dimF, 32])
                for i in 0..<x.count { x.data[i] = Float.random(in: -3...3) }
                let t1 = Date()
                let want = try CPUExecutor(graph: graph).run(x)
                report(Line(ok: true, text: "Reference (CPU) run: \(String(format: "%.1f", Date().timeIntervalSince(t1))) s"))
                var peak: Float = 0
                for v in want.data { peak = max(peak, abs(v)) }
                for half in [false, true] {
                    let gpu = try GPUExecutor(graph: graph, frames: 32, half: half)
                    let got = try gpu.run(x)
                    var diff: Float = 0
                    for i in 0..<got.count { diff = max(diff, abs(got.data[i] - want.data[i])) }
                    let rel = diff / max(peak, 1e-6)
                    let limit: Float = half ? 0.05 : 1e-3
                    report(Line(ok: rel < limit, text: "GPU \(half ? "16-bit" : "32-bit"): differs by \(String(format: "%.2g", rel * 100)) % of the peak"))
                }

                // 3. speed at full size
                let full = try GPUExecutor(graph: graph, frames: model.params.dimT, half: false)
                var fx = Tensor(zeros: [1, 4, graph.dimF, model.params.dimT])
                for i in 0..<fx.count { fx.data[i] = Float.random(in: -1...1) }
                _ = try full.run(fx)
                let t2 = Date()
                _ = try full.run(fx)
                let per = Date().timeIntervalSince(t2)
                let chunkSeconds = Double(model.params.hop * (model.params.dimT - 1) - model.params.nFFT) / 44100
                report(Line(ok: true, text: String(format: "GPU: %.2f s per chunk, about %.0f s of work per minute of song", per, per * 60 / chunkSeconds)))
            } catch {
                report(Line(ok: false, text: "Network: \(error.localizedDescription)"))
            }
        }.value
    }
}
