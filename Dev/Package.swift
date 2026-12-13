// swift-tools-version: 6.0
// Checks Unmix's separation engine on Linux/macOS: cd Dev && swift run -c release unmix-dev <scratch dir>
import PackageDescription

let package = Package(
    name: "unmix-dev",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "..")],
    targets: [
        .executableTarget(
            name: "unmix-dev",
            dependencies: [.product(name: "UnmixCore", package: "unmix")]
        ),
    ],
    swiftLanguageModes: [.v5]
)
