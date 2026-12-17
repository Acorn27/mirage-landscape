import Foundation
import Testing
@testable import MirageKit

/// End-to-end parity with PyTorch. Needs `build/coreml` (tools/convert_coreml.py) and
/// `build/fixtures` (tools/export_fixtures.py); skipped when they are missing.
enum Paths {
    static let repo = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
    static let models = repo.appendingPathComponent("build/coreml")
    static let fixtures = repo.appendingPathComponent("build/fixtures")
    static var available: Bool {
        FileManager.default.fileExists(atPath: models.appendingPathComponent("MirageUNet.mlpackage").path)
            && FileManager.default.fileExists(atPath: fixtures.appendingPathComponent("noise_448x256.f32").path)
    }

    static func bytes(_ name: String) throws -> [UInt8] {
        [UInt8](try Data(contentsOf: fixtures.appendingPathComponent(name)))
    }
}

func psnr(_ a: [UInt8], _ b: [UInt8]) -> Double {
    precondition(a.count == b.count)
    var se = 0.0
    for i in 0..<a.count { let d = Double(a[i]) - Double(b[i]); se += d * d }
    let mse = se / Double(a.count)
    return mse == 0 ? .infinity : 10 * log10(255 * 255 / mse)
}

func rgbaFromRGB(_ rgb: [UInt8], width: Int, height: Int) -> RGBAImage {
    var img = RGBAImage(width: width, height: height)
    for i in 0..<(width * height) { for c in 0..<3 { img.pixels[i * 4 + c] = rgb[i * 3 + c] } }
    return img
}

@Suite(.serialized, .enabled(if: Paths.available, "run tools/convert_coreml.py and tools/export_fixtures.py first"))
struct ParityTests {
    static let threshold = 35.0

    @Test func unetTrajectoryMatchesPyTorch() async throws {
        let gen = try await WallpaperGenerator(modelsDirectory: Paths.models)
        let raw = try Data(contentsOf: Paths.fixtures.appendingPathComponent("noise_448x256.f32"))
        let noise = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let img = try await gen.sample(width: 448, height: 256, steps: 20, noise: noise)
        let db = psnr(img.rgbBytes, try Paths.bytes("torch_448x256.rgb"))
        print("UNet trajectory PSNR: \(db) dB")
        #expect(db > Self.threshold)
    }

    @Test func esrganMatchesPyTorch() async throws {
        let gen = try await WallpaperGenerator(modelsDirectory: Paths.models)
        let src = rgbaFromRGB(try Paths.bytes("torch_448x256.rgb"), width: 448, height: 256)
        let up = try await gen.upscale(src)
        #expect(up.width == 1792 && up.height == 1024)
        let db = psnr(up.rgbBytes, try Paths.bytes("torch_up_1792x1024.rgb"))
        print("ESRGAN PSNR: \(db) dB")
        #expect(db > Self.threshold)
    }

    @Test func coverResizeMatchesPIL() throws {
        let src = rgbaFromRGB(try Paths.bytes("torch_up_1792x1024.rgb"), width: 1792, height: 1024)
        let out = try src.coverResized(width: 1280, height: 720)
        let db = psnr(out.rgbBytes, try Paths.bytes("cover_1280x720.rgb"))
        print("Cover-resize PSNR vs PIL Lanczos: \(db) dB")
        #expect(db > Self.threshold)
    }

    @Test func generatesExactSizes() async throws {
        let gen = try await WallpaperGenerator(modelsDirectory: Paths.models)
        for (w, h) in [(3840, 2160), (1080, 1920)] {
            let r = try await gen.generate(width: w, height: h, seed: 1)
            #expect(r.image.width == w && r.image.height == h)
        }
        // Same seed → same image.
        let a = try await gen.generate(width: 1280, height: 720, seed: 7, options: .init(upscale: false))
        let b = try await gen.generate(width: 1280, height: 720, seed: 7, options: .init(upscale: false))
        #expect(a.image == b.image)
    }
}
