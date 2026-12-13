import Foundation

/// Stereo audio at 44.1 kHz, one array per channel.
public struct StereoAudio: Sendable {
    public var left: [Float]
    public var right: [Float]

    public init(left: [Float], right: [Float]) {
        self.left = left
        self.right = right
    }

    public var count: Int { left.count }
    public static let sampleRate = 44100.0
}

public struct SeparationResult: Sendable {
    /// The stem the model is trained for (its primaryStem), scaled by the model's compensation.
    public var primary: StereoAudio
    /// The rest of the song: the mix, band-limited as the model sees it, minus the primary stem.
    public var secondary: StereoAudio
}

public struct CancelledError: Error { public init() {} }

/// UVR's MDX-Net separation with its default settings: chunks of dimT frames that overlap by
/// nFFT samples, blended with a Hann window, the primary stem scaled by the model's
/// compensation and the secondary stem taken as the matched mix minus the primary.
public final class MDXSeparator: @unchecked Sendable {
    public let params: MDXParams
    public let executor: MDXExecutor
    let stft: STFT

    public init(params: MDXParams, executor: MDXExecutor) throws {
        self.params = params
        self.executor = executor
        stft = try STFT(nFFT: params.nFFT, hop: params.hop, dimF: params.dimF)
    }

    var trim: Int { params.nFFT / 2 }
    var modelChunk: Int { params.hop * (params.dimT - 1) }

    /// Number of network runs `separate` makes for a song of `length` samples.
    public func chunkCount(length: Int) -> Int {
        let (n, step, _) = layout(length: length, chunk: modelChunk, overlap: nil)
        return (n + step - 1) / step
    }

    /// progress: fraction done, 0...1. Return false from `shouldContinue` to stop.
    public func separate(_ mix: StereoAudio,
                         progress: (Double) -> Void = { _ in },
                         shouldContinue: () -> Bool = { true }) throws -> SeparationResult {
        let length = mix.count
        let total = Double(chunkCount(length: length))
        var done = 0.0
        var source = try demix(mix, chunk: modelChunk, overlap: nil, useModel: true) {
            done += 1
            progress(min(done / total, 1) * 0.97)
            return shouldContinue()
        }
        let comp = Float(params.compensate)
        for i in 0..<length { source.left[i] *= comp; source.right[i] *= comp }

        // UVR's "match frequency" mix: the song through the same STFT cut, no network.
        let raw = try demix(mix, chunk: params.hop * 255, overlap: 0.02, useModel: false) { shouldContinue() }
        var rest = raw
        for i in 0..<length {
            rest.left[i] -= source.left[i]
            rest.right[i] -= source.right[i]
        }
        progress(1)
        return SeparationResult(primary: source, secondary: rest)
    }

    /// (padded length, step, padding at the end)
    func layout(length: Int, chunk: Int, overlap: Double?) -> (Int, Int, Int) {
        let gen = chunk - 2 * trim
        let pad = gen + trim - (length % gen)
        let n = trim + length + pad
        let step = overlap.map { Int((1 - $0) * Double(chunk)) } ?? (modelChunk - params.nFFT)
        return (n, step, pad)
    }

    /// UVR's _demix_core. overlap nil means UVR's "Default" (a step of chunk - nFFT).
    func demix(_ mix: StereoAudio, chunk: Int, overlap: Double?, useModel: Bool,
               afterChunk: () -> Bool) throws -> StereoAudio {
        let length = mix.count
        let (n, step, _) = layout(length: length, chunk: chunk, overlap: overlap)
        let trim = self.trim
        let frames = stft.frames(for: chunk)
        let dimF = params.dimF

        // both channels in one buffer each: channel c starts at c * n
        var padded = [Float](repeating: 0, count: 2 * n)
        for i in 0..<length {
            padded[trim + i] = mix.left[i]
            padded[n + trim + i] = mix.right[i]
        }
        var result = [Float](repeating: 0, count: 2 * n)
        var divider = [Float](repeating: 0, count: n)
        var spec = Tensor(zeros: [1, 4, dimF, frames])
        var windows: [Int: [Double]] = [:]
        let plane = dimF * frames
        let stft = self.stft

        var start = 0
        while start < n {
            let end = min(start + chunk, n)
            let actual = end - start
            // the chunk's spectrogram, (L re, L im, R re, R im), both channels at once
            padded.withUnsafeBufferPointer { padded in
                spec.data.withUnsafeMutableBufferPointer { s in
                    let sp = s.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: 2) { ch in
                        var part = [Float](repeating: 0, count: chunk)
                        for i in 0..<actual { part[i] = padded[ch * n + start + i] }
                        stft.forward(part, count: chunk, re: sp + (2 * ch) * plane,
                                     im: sp + (2 * ch + 1) * plane, skipBins: 3)
                    }
                }
            }
            let pred = useModel ? try executor.run(spec) : spec
            guard pred.shape == spec.shape else { throw ONNXError.unsupported("network output \(pred.shape)") }

            var window = windows[actual]
            if window == nil {
                // np.hanning: symmetric
                let w: [Double] = actual == 1 ? [1] : (0..<actual).map {
                    0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(actual - 1))
                }
                windows[actual] = w
                window = w
            }
            let w = window!
            pred.data.withUnsafeBufferPointer { s in
                result.withUnsafeMutableBufferPointer { result in
                    let sp = s.baseAddress!
                    let res = result.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: 2) { ch in
                        var wave = [Float](repeating: 0, count: chunk)
                        stft.inverse(re: sp + (2 * ch) * plane, im: sp + (2 * ch + 1) * plane,
                                     frames: frames, into: &wave)
                        for i in 0..<actual {
                            res[ch * n + start + i] += Float(Double(wave[i]) * w[i])
                        }
                    }
                }
            }
            for i in 0..<actual { divider[start + i] = Float(Double(divider[start + i]) + w[i]) }
            guard afterChunk() else { throw CancelledError() }
            start += step
        }

        var out = StereoAudio(left: [Float](repeating: 0, count: length),
                              right: [Float](repeating: 0, count: length))
        for i in 0..<length {
            let d = divider[trim + i]
            out.left[i] = d > 0 ? result[trim + i] / d : 0
            out.right[i] = d > 0 ? result[n + trim + i] / d : 0
        }
        return out
    }
}
