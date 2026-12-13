// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "Unmix",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        // xtool bundles this library product into the iOS app.
        .library(name: "Unmix", targets: ["Unmix"]),
        // Platform-neutral separation engine (also built and tested on Linux by Dev/).
        .library(name: "UnmixCore", targets: ["UnmixCore"]),
    ],
    targets: [
        .target(name: "UnmixCore", swiftSettings: [.unsafeFlags(["-Ounchecked"])]),
        .target(name: "Unmix", dependencies: ["UnmixCore"]),
    ],
    swiftLanguageModes: [.v5]
)
