// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MirageKit",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "MirageKit", targets: ["MirageKit"]),
        .executable(name: "mirage-kit", targets: ["MirageCLI"]),
    ],
    targets: [
        .target(
            name: "MirageKit",
            // Pixel loops (tiling, conversion) are ~50x slower unoptimised; keep
            // Debug app builds usable.
            swiftSettings: [.unsafeFlags(["-O"], .when(configuration: .debug))]
        ),
        .executableTarget(name: "MirageCLI", dependencies: ["MirageKit"]),
        .testTarget(
            name: "MirageKitTests",
            dependencies: ["MirageKit"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
