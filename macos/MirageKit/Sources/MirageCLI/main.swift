import Foundation
import MirageKit
import UniformTypeIdentifiers

// Minimal CLI for exercising MirageKit end to end:
//   mirage-kit --models build/coreml -o out.png [--width 3840 --height 2160] [--seed N] [--steps 20] [--no-upscale]

func usage() -> Never {
    print("""
    usage: mirage-kit --models DIR [-o FILE] [--width W] [--height H] [--seed N] [--steps N] [--no-upscale]
    """)
    exit(2)
}

var args = Array(CommandLine.arguments.dropFirst())
var models: String?
var output = "wallpaper.png"
var width = 3840, height = 2160, steps = 20
var seed: UInt64?
var upscale = true

@MainActor func value() -> String {
    if args.isEmpty { usage() }
    return args.removeFirst()
}
func int<T: FixedWidthInteger>(_ s: String) -> T {
    guard let v = T(s) else { usage() }
    return v
}

while !args.isEmpty {
    let a = args.removeFirst()
    switch a {
    case "--models": models = value()
    case "-o", "--output": output = value()
    case "--width": width = int(value())
    case "--height": height = int(value())
    case "--steps": steps = int(value())
    case "--seed": seed = int(value()) as UInt64
    case "--no-upscale": upscale = false
    case "-h", "--help": usage()
    default: print("unknown argument \(a)"); usage()
    }
}
guard let models else { usage() }

do {
    var t0 = Date()
    let generator = try await WallpaperGenerator(modelsDirectory: URL(fileURLWithPath: models))
    print(String(format: "loaded models in %.2fs", Date().timeIntervalSince(t0)))

    t0 = Date()
    let result = try await generator.generate(
        width: width, height: height, seed: seed,
        options: .init(steps: steps, upscale: upscale))
    let total = Date().timeIntervalSince(t0)

    let url = URL(fileURLWithPath: output)
    t0 = Date()
    try result.image.write(to: url, type: url.pathExtension.lowercased() == "heic" ? .heic : .png)
    let save = Date().timeIntervalSince(t0)

    let parts = result.timings.sorted { $0.key < $1.key }
        .map { String(format: "%@ %.2fs", $0.key, $0.value) }.joined(separator: ", ")
    print("seed \(result.seed), canvas \(result.canvas.width)×\(result.canvas.height) → \(result.image.width)×\(result.image.height)")
    print(String(format: "generated in %.2fs (%@), saved in %.2fs → %@", total, parts, save, url.path))
} catch {
    print("error: \(error)")
    exit(1)
}
