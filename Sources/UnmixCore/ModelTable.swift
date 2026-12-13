// MDX-Net model settings, keyed by UVR's model hash (md5 of the file's last 10,000 KiB).
// Generated from Ultimate Vocal Remover's mdx_model_data.json (MIT License, (c) 2022 Ultimate Vocal Remover).

public struct MDXParams: Equatable, Sendable {
    public var nFFT: Int
    public var dimF: Int
    public var dimT: Int
    public var compensate: Double
    public var primaryStem: String
    public var isKaraoke: Bool
    public var hop: Int { 1024 }

    public init(nFFT: Int, dimF: Int, dimT: Int, compensate: Double, primaryStem: String, isKaraoke: Bool = false) {
        self.nFFT = nFFT; self.dimF = dimF; self.dimT = dimT
        self.compensate = compensate; self.primaryStem = primaryStem; self.isKaraoke = isKaraoke
    }
}

public enum ModelTable {
    public static let byHash: [String: MDXParams] = [
        "0ddfc0eb5792638ad5dc27850236c246": .init(nFFT: 6144, dimF: 2048, dimT: 256, compensate: 1.035, primaryStem: "Vocals", isKaraoke: false),
        "0f2a6bc5b49d87d64728ee40e23bceb1": .init(nFFT: 5120, dimF: 2560, dimT: 256, compensate: 1.019, primaryStem: "Instrumental", isKaraoke: false),
        "1c56ec0224f1d559c42fd6fd2a67b154": .init(nFFT: 5120, dimF: 2048, dimT: 256, compensate: 1.025, primaryStem: "Instrumental", isKaraoke: false),
        "1d64a6d2c30f709b8c9b4ce1366d96ee": .init(nFFT: 5120, dimF: 2048, dimT: 256, compensate: 1.065, primaryStem: "Instrumental", isKaraoke: true),
        "203f2a3955221b64df85a41af87cf8f0": .init(nFFT: 6144, dimF: 3072, dimT: 256, compensate: 1.035, primaryStem: "Instrumental", isKaraoke: false),
        "26d308f91f3423a67dc69a6d12a8793d": .init(nFFT: 8192, dimF: 2048, dimT: 512, compensate: 1.035, primaryStem: "Other", isKaraoke: false),
        "291c2049608edb52648b96e27eb80e95": .init(nFFT: 6144, dimF: 3072, dimT: 256, compensate: 1.035, primaryStem: "Instrumental", isKaraoke: false),
        "2cdd429caac38f0194b133884160f2c6": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.045, primaryStem: "Instrumental", isKaraoke: false),
        "2f5501189a2f6db6349916fabe8c90de": .init(nFFT: 6144, dimF: 2048, dimT: 256, compensate: 1.035, primaryStem: "Vocals", isKaraoke: true),
        "398580b6d5d973af3120df54cee6759d": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.75, primaryStem: "Vocals", isKaraoke: false),
        "488b3e6f8bd3717d9d7c428476be2d75": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.035, primaryStem: "Instrumental", isKaraoke: false),
        "4910e7827f335048bdac11fa967772f9": .init(nFFT: 4096, dimF: 2048, dimT: 128, compensate: 1.035, primaryStem: "Drums", isKaraoke: false),
        "53c4baf4d12c3e6c3831bb8f5b532b93": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.043, primaryStem: "Vocals", isKaraoke: false),
        "55657dd70583b0fedfba5f67df11d711": .init(nFFT: 6144, dimF: 3072, dimT: 256, compensate: 1.022, primaryStem: "Instrumental", isKaraoke: false),
        "5d343409ef0df48c7d78cce9f0106781": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.075, primaryStem: "Vocals", isKaraoke: false),
        "5f6483271e1efb9bfb59e4a3e6d4d098": .init(nFFT: 6144, dimF: 2048, dimT: 512, compensate: 1.035, primaryStem: "Vocals", isKaraoke: false),
        "65ab5919372a128e4167f5e01a8fda85": .init(nFFT: 8192, dimF: 2048, dimT: 256, compensate: 1.035, primaryStem: "Other", isKaraoke: false),
        "6703e39f36f18aa7855ee1047765621d": .init(nFFT: 16384, dimF: 2048, dimT: 512, compensate: 1.035, primaryStem: "Bass", isKaraoke: false),
        "6b31de20e84392859a3d09d43f089515": .init(nFFT: 6144, dimF: 2048, dimT: 256, compensate: 1.035, primaryStem: "Vocals", isKaraoke: false),
        "73492b58195c3b52d34590d5474452f6": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.043, primaryStem: "Vocals", isKaraoke: false),
        "77d07b2667ddf05b9e3175941b4454a0": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.021, primaryStem: "Vocals", isKaraoke: false),
        "867595e9de46f6ab699008295df62798": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.03, primaryStem: "Vocals", isKaraoke: false),
        "8a88db95c7fb5dbe6a095ff2ffb428b1": .init(nFFT: 5120, dimF: 2048, dimT: 256, compensate: 1.026, primaryStem: "Instrumental", isKaraoke: false),
        "94ff780b977d3ca07c7a343dab2e25dd": .init(nFFT: 6144, dimF: 3072, dimT: 256, compensate: 1.039, primaryStem: "Instrumental", isKaraoke: false),
        "970b3f9492014d18fefeedfe4773cb42": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.009, primaryStem: "Vocals", isKaraoke: false),
        "a3cd63058945e777505c01d2507daf37": .init(nFFT: 6144, dimF: 2048, dimT: 256, compensate: 1.03, primaryStem: "Vocals", isKaraoke: false),
        "b02be2d198d4968a121030cf8950b492": .init(nFFT: 5120, dimF: 2560, dimT: 256, compensate: 1.02, primaryStem: "No Crowd", isKaraoke: false),
        "b06327a00d5e5fbc7d96e1781bbdb596": .init(nFFT: 6144, dimF: 3072, dimT: 256, compensate: 1.035, primaryStem: "Instrumental", isKaraoke: false),
        "b33d9b3950b6cbf5fe90a32608924700": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.03, primaryStem: "Vocals", isKaraoke: false),
        "b6bccda408a436db8500083ef3491e8b": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.02, primaryStem: "Instrumental", isKaraoke: false),
        "b78da4afc6512f98e4756f5977f5c6b9": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.021, primaryStem: "Instrumental", isKaraoke: false),
        "c3b29bdce8c4fa17ec609e16220330ab": .init(nFFT: 16384, dimF: 2048, dimT: 256, compensate: 1.035, primaryStem: "Bass", isKaraoke: false),
        "cb790d0c913647ced70fc6b38f5bea1a": .init(nFFT: 5120, dimF: 2560, dimT: 256, compensate: 1.01, primaryStem: "Instrumental", isKaraoke: false),
        "cc63408db3d80b4d85b0287d1d7c9632": .init(nFFT: 6144, dimF: 3072, dimT: 256, compensate: 1.033, primaryStem: "Instrumental", isKaraoke: false),
        "cd5b2989ad863f116c855db1dfe24e39": .init(nFFT: 6144, dimF: 3072, dimT: 512, compensate: 1.035, primaryStem: "Reverb", isKaraoke: false),
        "ceed671467c1f64ebdfac8a2490d0d52": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.035, primaryStem: "Instrumental", isKaraoke: false),
        "d2a1376f310e4f7fa37fb9b5774eb701": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.035, primaryStem: "Instrumental", isKaraoke: false),
        "d7bff498db9324db933d913388cba6be": .init(nFFT: 6144, dimF: 2048, dimT: 256, compensate: 1.035, primaryStem: "Vocals", isKaraoke: false),
        "d94058f8c7f1fae4164868ae8ae66b20": .init(nFFT: 6144, dimF: 2048, dimT: 256, compensate: 1.035, primaryStem: "Vocals", isKaraoke: false),
        "dc41ede5961d50f277eb846db17f5319": .init(nFFT: 4096, dimF: 2048, dimT: 512, compensate: 1.035, primaryStem: "Drums", isKaraoke: false),
        "e5572e58abf111f80d8241d2e44e7fa4": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.028, primaryStem: "Instrumental", isKaraoke: false),
        "e7324c873b1f615c35c1967f912db92a": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.03, primaryStem: "Vocals", isKaraoke: false),
        "ead8d05dab12ec571d67549b3aab03fc": .init(nFFT: 6144, dimF: 3072, dimT: 256, compensate: 1.035, primaryStem: "Instrumental", isKaraoke: false),
        "f2df6d6863d8f435436d8b561594ff49": .init(nFFT: 7680, dimF: 3072, dimT: 256, compensate: 1.035, primaryStem: "Instrumental", isKaraoke: false),
    ]
}
