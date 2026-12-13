import Foundation

/// MD5, used only to recognise a model file the way UVR does.
public enum MD5 {
    public static func hex(_ data: Data) -> String {
        var s: [UInt32] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476]
        let k: [UInt32] = (0..<64).map { UInt32(truncatingIfNeeded: Int64(abs(sin(Double($0 + 1))) * 4294967296.0)) }
        let r: [UInt32] = [7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
                           5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
                           4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
                           6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21]
        var msg = [UInt8](data)
        let bitLen = UInt64(msg.count) * 8
        msg.append(0x80)
        while msg.count % 64 != 56 { msg.append(0) }
        for i in 0..<8 { msg.append(UInt8((bitLen >> (8 * UInt64(i))) & 0xff)) }
        var m = [UInt32](repeating: 0, count: 16)
        for chunk in stride(from: 0, to: msg.count, by: 64) {
            for i in 0..<16 {
                let b = chunk + i * 4
                m[i] = UInt32(msg[b]) | UInt32(msg[b + 1]) << 8 | UInt32(msg[b + 2]) << 16 | UInt32(msg[b + 3]) << 24
            }
            var a = s[0], b = s[1], c = s[2], d = s[3]
            for i in 0..<64 {
                var f: UInt32, g: Int
                switch i {
                case 0..<16: f = (b & c) | (~b & d); g = i
                case 16..<32: f = (d & b) | (~d & c); g = (5 * i + 1) % 16
                case 32..<48: f = b ^ c ^ d; g = (3 * i + 5) % 16
                default: f = c ^ (b | ~d); g = (7 * i) % 16
                }
                f = f &+ a &+ k[i] &+ m[g]
                a = d; d = c; c = b
                b = b &+ ((f << r[i]) | (f >> (32 - r[i])))
            }
            s[0] = s[0] &+ a; s[1] = s[1] &+ b; s[2] = s[2] &+ c; s[3] = s[3] &+ d
        }
        return s.map { v in (0..<4).map { String(format: "%02x", (v >> (8 * UInt32($0))) & 0xff) }.joined() }.joined()
    }

    /// UVR's model hash: md5 of the last 10,000 KiB of the file, or of the whole file if smaller.
    public static func uvrModelHash(of url: URL) throws -> String {
        let h = try FileHandle(forReadingFrom: url)
        defer { try? h.close() }
        let size = try h.seekToEnd()
        let tail: UInt64 = 10000 * 1024
        try h.seek(toOffset: size > tail ? size - tail : 0)
        return hex(h.readDataToEndOfFile())
    }
}

/// A model the app offers to download. Files come from UVR's public model repository.
public struct CatalogModel: Identifiable, Hashable, Sendable {
    public var id: String { file }
    public var name: String
    public var file: String
    public var bytes: Int
    public var hash: String
    /// What it splits a song into, in plain words.
    public var summary: String
    /// Display names for (primary, secondary) stems.
    public var stems: (String, String)
    public var group: Group

    public enum Group: String, CaseIterable, Sendable {
        case vocals = "Vocals and instrumental"
        case karaoke = "Karaoke"
        case cleanup = "Clean-up"
        case instruments = "Instruments"
    }

    public var params: MDXParams { ModelTable.byHash[hash]! }

    public static func == (a: Self, b: Self) -> Bool { a.file == b.file }
    public func hash(into h: inout Hasher) { h.combine(file) }

    public static let baseURL = URL(string: "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/")!
    public var url: URL { Self.baseURL.appendingPathComponent(file) }

    public static let all: [CatalogModel] = [
        .init(name: "Inst HQ 3", file: "UVR-MDX-NET-Inst_HQ_3.onnx", bytes: 66_759_214,
              hash: "55657dd70583b0fedfba5f67df11d711",
              summary: "Clean instrumental. A good first choice.",
              stems: ("Instrumental", "Vocals"), group: .vocals),
        .init(name: "Kim Vocal 2", file: "Kim_Vocal_2.onnx", bytes: 66_759_214,
              hash: "970b3f9492014d18fefeedfe4773cb42",
              summary: "Clean vocals, for a cappellas.",
              stems: ("Vocals", "Instrumental"), group: .vocals),
        .init(name: "Voc FT", file: "UVR-MDX-NET-Voc_FT.onnx", bytes: 66_762_490,
              hash: "77d07b2667ddf05b9e3175941b4454a0",
              summary: "Vocals, tuned for detail.",
              stems: ("Vocals", "Instrumental"), group: .vocals),
        .init(name: "Inst HQ 5", file: "UVR-MDX-NET-Inst_HQ_5.onnx", bytes: 59_074_342,
              hash: "cb790d0c913647ced70fc6b38f5bea1a",
              summary: "Instrumental, a newer and faster model.",
              stems: ("Instrumental", "Vocals"), group: .vocals),
        .init(name: "Inst HQ 4", file: "UVR-MDX-NET-Inst_HQ_4.onnx", bytes: 59_074_342,
              hash: "0f2a6bc5b49d87d64728ee40e23bceb1",
              summary: "Instrumental, an alternative to HQ 5.",
              stems: ("Instrumental", "Vocals"), group: .vocals),
        .init(name: "Karaoke 2", file: "UVR_MDXNET_KARA_2.onnx", bytes: 52_786_726,
              hash: "1d64a6d2c30f709b8c9b4ce1366d96ee",
              summary: "Removes the lead vocal and keeps the backing vocals.",
              stems: ("Instrumental with backing vocals", "Lead vocals"), group: .karaoke),
        .init(name: "Reverb HQ (FoxJoy)", file: "Reverb_HQ_By_FoxJoy.onnx", bytes: 66_780_123,
              hash: "cd5b2989ad863f116c855db1dfe24e39",
              summary: "Takes the reverb off a vocal. Use it on a vocal stem.",
              stems: ("Reverb", "Dry"), group: .cleanup),
        .init(name: "Crowd HQ 1 (aufr33)", file: "UVR-MDX-NET_Crowd_HQ_1.onnx", bytes: 59_074_342,
              hash: "b02be2d198d4968a121030cf8950b492",
              summary: "Removes crowd noise from live recordings.",
              stems: ("No crowd", "Crowd"), group: .cleanup),
        .init(name: "Drums (kuielab A)", file: "kuielab_a_drums.onnx", bytes: 29_703_204,
              hash: "dc41ede5961d50f277eb846db17f5319",
              summary: "Drums out of the mix.",
              stems: ("Drums", "No drums"), group: .instruments),
        .init(name: "Bass (kuielab A)", file: "kuielab_a_bass.onnx", bytes: 29_703_204,
              hash: "6703e39f36f18aa7855ee1047765621d",
              summary: "Bass out of the mix.",
              stems: ("Bass", "No bass"), group: .instruments),
    ]

    public static func named(_ file: String) -> CatalogModel? { all.first { $0.file == file } }
}

public extension MDXParams {
    /// Display names for a model's two stems, from UVR's stem name.
    var stemNames: (String, String) {
        switch primaryStem {
        case "Vocals": return ("Vocals", "Instrumental")
        case "Instrumental": return isKaraoke ? ("Instrumental with backing vocals", "Lead vocals") : ("Instrumental", "Vocals")
        case "Reverb": return ("Reverb", "Dry")
        case "No Crowd": return ("No crowd", "Crowd")
        case let s: return (s, "No \(s.lowercased())")
        }
    }
}
