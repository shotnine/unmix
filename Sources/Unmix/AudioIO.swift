import AVFoundation
import UnmixCore

enum AudioIOError: LocalizedError {
    case noAudio
    case read(String)
    case tooLong

    var errorDescription: String? {
        switch self {
        case .noAudio: return "This file has no sound in it."
        case .read(let s): return "The file couldn't be read: \(s)"
        case .tooLong: return "This file is too long. Use one under 15 minutes."
        }
    }
}

enum AudioIO {
    static let maxSeconds = 15.0 * 60

    /// Any audio or video file, as 44.1 kHz stereo floats.
    static func load(_ url: URL) async throws -> StereoAudio {
        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .audio)
        guard let track = tracks.first else { throw AudioIOError.noAudio }
        let duration = try await asset.load(.duration).seconds
        if duration.isFinite, duration > maxSeconds { throw AudioIOError.tooLong }

        let reader = try AVAssetReader(asset: asset)
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: StereoAudio.sampleRate,
            AVNumberOfChannelsKey: 2,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false,
            AVLinearPCMIsBigEndianKey: false,
        ]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw AudioIOError.read(reader.error?.localizedDescription ?? "unknown") }

        var left: [Float] = [], right: [Float] = []
        if duration.isFinite, duration > 0 {
            let n = Int(duration * StereoAudio.sampleRate) + 4096
            left.reserveCapacity(n); right.reserveCapacity(n)
        }
        while let buffer = output.copyNextSampleBuffer() {
            guard let block = CMSampleBufferGetDataBuffer(buffer) else { continue }
            var length = 0
            var ptr: UnsafeMutablePointer<CChar>?
            guard CMBlockBufferGetDataPointer(block, atOffset: 0, lengthAtOffsetOut: nil, totalLengthOut: &length,
                                              dataPointerOut: &ptr) == kCMBlockBufferNoErr, let ptr else {
                // not contiguous: copy it out
                let total = CMBlockBufferGetDataLength(block)
                var tmp = [Float](repeating: 0, count: total / 4)
                tmp.withUnsafeMutableBytes { _ = CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: total, destination: $0.baseAddress!) }
                for i in stride(from: 0, to: tmp.count - 1, by: 2) { left.append(tmp[i]); right.append(tmp[i + 1]) }
                continue
            }
            let frames = length / 8
            ptr.withMemoryRebound(to: Float.self, capacity: frames * 2) { f in
                for i in 0..<frames { left.append(f[2 * i]); right.append(f[2 * i + 1]) }
            }
            if Double(left.count) > (maxSeconds + 5) * StereoAudio.sampleRate { throw AudioIOError.tooLong }
        }
        if reader.status == .failed { throw AudioIOError.read(reader.error?.localizedDescription ?? "unknown") }
        guard !left.isEmpty else { throw AudioIOError.noAudio }
        return StereoAudio(left: left, right: right)
    }

    enum Format: String, CaseIterable, Identifiable {
        case wav16 = "WAV (16-bit)"
        case wav32 = "WAV (32-bit float)"
        case m4a = "M4A (AAC)"
        var id: String { rawValue }
        var fileExtension: String { self == .m4a ? "m4a" : "wav" }
    }

    static func write(_ audio: StereoAudio, to url: URL, format: Format) throws {
        switch format {
        case .wav16, .wav32: try writeWAV(audio, to: url, float: format == .wav32)
        case .m4a: try writeM4A(audio, to: url)
        }
    }

    /// A plain RIFF WAV. 16-bit is clipped at full scale, as UVR's 16-bit output is.
    static func writeWAV(_ audio: StereoAudio, to url: URL, float: Bool) throws {
        let frames = audio.count
        let bytesPer = float ? 4 : 2
        let dataSize = frames * 2 * bytesPer
        var d = Data(capacity: 44 + dataSize)
        func u32(_ v: UInt32) { var x = v.littleEndian; d.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: UInt16) { var x = v.littleEndian; d.append(Data(bytes: &x, count: 2)) }
        d.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(36 + dataSize))
        d.append(contentsOf: Array("WAVEfmt ".utf8)); u32(16)
        u16(float ? 3 : 1); u16(2); u32(44100); u32(UInt32(44100 * 2 * bytesPer)); u16(UInt16(2 * bytesPer)); u16(UInt16(bytesPer * 8))
        d.append(contentsOf: Array("data".utf8)); u32(UInt32(dataSize))
        if float {
            var buf = [Float](repeating: 0, count: frames * 2)
            for i in 0..<frames { buf[2 * i] = audio.left[i]; buf[2 * i + 1] = audio.right[i] }
            buf.withUnsafeBytes { d.append(contentsOf: $0) }
        } else {
            var buf = [Int16](repeating: 0, count: frames * 2)
            func q(_ x: Float) -> Int16 { Int16(max(-32768, min(32767, (x * 32767).rounded()))) }
            for i in 0..<frames { buf[2 * i] = q(audio.left[i]).littleEndian; buf[2 * i + 1] = q(audio.right[i]).littleEndian }
            buf.withUnsafeBytes { d.append(contentsOf: $0) }
        }
        try d.write(to: url, options: .atomic)
    }

    static func writeM4A(_ audio: StereoAudio, to url: URL) throws {
        try? FileManager.default.removeItem(at: url)
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: 44100,
            AVNumberOfChannelsKey: 2,
            AVEncoderBitRateKey: 256_000,
        ]
        let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        let format = file.processingFormat
        let block = 44100 * 10
        var start = 0
        while start < audio.count {
            let n = min(block, audio.count - start)
            guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else { break }
            buf.frameLength = AVAudioFrameCount(n)
            let l = buf.floatChannelData![0], r = buf.floatChannelData![1]
            for i in 0..<n { l[i] = audio.left[start + i]; r[i] = audio.right[start + i] }
            try file.write(from: buf)
            start += n
        }
    }
}
