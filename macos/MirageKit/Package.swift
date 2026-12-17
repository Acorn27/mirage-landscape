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
        .target(name: "MirageKit"),
        .executableTarget(name: "MirageCLI", dependencies: ["MirageKit"]),
        .testTarget(
            name: "MirageKitTests",
            dependencies: ["MirageKit"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
