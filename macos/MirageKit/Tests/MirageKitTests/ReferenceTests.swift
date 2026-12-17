import Foundation
import Testing
@testable import MirageKit

/// Checks against values exported from the Python pipeline by `tools/export_fixtures.py`.
struct Reference: Decodable {
    struct CanvasCase: Decodable { let w, h, cw, ch: Int }
    struct CoverCase: Decodable { let sw, sh, tw, th, x, y, cw, ch: Int }
    struct Table: Decodable { let timesteps: [Int]; let sigmas: [Double] }
    struct Trajectory: Decodable {
        let steps: Int
        let sample0: [Float]
        let eps: [[Float]]
        let after_each_step: [[Float]]
    }
    let canvas: [CanvasCase]
    let cover: [CoverCase]
    let scheduler: [String: Table]
    let trajectory: Trajectory

    static let shared: Reference = {
        let url = Bundle.module.url(forResource: "reference", withExtension: "json", subdirectory: "Fixtures")!
        return try! JSONDecoder().decode(Reference.self, from: Data(contentsOf: url))
    }()
}

@Suite struct CanvasTests {
    @Test func canvasMatchesPython() {
        for c in Reference.shared.canvas {
            let s = Canvas.size(forTargetWidth: c.w, height: c.h)
            #expect(s.width == c.cw && s.height == c.ch, "\(c.w)×\(c.h)")
        }
    }

    @Test func coverCropMatchesPython() {
        for c in Reference.shared.cover {
            let r = Canvas.coverCrop(srcWidth: c.sw, srcHeight: c.sh, targetWidth: c.tw, targetHeight: c.th)
            #expect(r.x == c.x && r.y == c.y && r.width == c.cw && r.height == c.ch, "\(c.sw)×\(c.sh)→\(c.tw)×\(c.th)")
        }
    }
}

@Suite struct SchedulerTests {
    @Test(arguments: [10, 20, 30])
    func timestepsAndSigmasMatchDiffusers(steps: Int) throws {
        let ref = try #require(Reference.shared.scheduler[String(steps)])
        let s = DPMSolverMultistepScheduler(steps: steps)
        #expect(s.timesteps == ref.timesteps)
        #expect(s.sigmas.count == ref.sigmas.count)
        for (a, b) in zip(s.sigmas, ref.sigmas) {
            #expect(abs(a - b) <= 1e-5 * max(1, abs(b)), "sigma \(a) vs \(b)")
        }
    }

    @Test func trajectoryMatchesDiffusers() {
        let t = Reference.shared.trajectory
        var s = DPMSolverMultistepScheduler(steps: t.steps)
        var x = t.sample0
        for i in 0..<t.steps {
            x = s.step(modelOutput: t.eps[i], sample: x)
            // Fake model outputs drive values up to ~200, so compare relative to scale
            // (float32 rounding ≈ 1e-7 relative per op).
            let ref = t.after_each_step[i]
            let scale = max(1, ref.map(abs).max()!)
            let maxErr = zip(x, ref).map { abs($0 - $1) }.max()!
            #expect(maxErr / scale < 1e-5, "step \(i): max error \(maxErr) at scale \(scale)")
        }
    }
}

@Suite struct UpscalerTests {
    @Test func reflectMatchesNumpy() {
        // np.pad(np.arange(5), 3, mode="reflect") == [3 2 1 0 1 2 3 4 3 2 1 0 1]
        let got = (-3..<10).map { TiledUpscaler.reflect($0, 5) }
        #expect(got == [3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1])
    }

    /// With a nearest-neighbour "model", tiling must reproduce a whole-image
    /// nearest-neighbour 4× exactly: proves the gather/scatter geometry is seamless.
    @Test(arguments: [(256, 448), (300, 500), (224, 224), (230, 690)])
    func tilingIsSeamless(h: Int, w: Int) {
        var rng = SystemRandomNumberGenerator()
        var img = RGBAImage(width: w, height: h)
        for i in 0..<(w * h) { for c in 0..<3 { img.pixels[i * 4 + c] = UInt8.random(in: 0...255, using: &rng) } }

        let t = TiledUpscaler.tile, o = t * 4
        let out = TiledUpscaler.upscale(img) { tile in
            var r = [Float](repeating: 0, count: 3 * o * o)
            for c in 0..<3 { for y in 0..<o { for x in 0..<o {
                r[c * o * o + y * o + x] = tile[c * t * t + (y / 4) * t + x / 4]
            } } }
            return r
        }
        #expect(out.width == w * 4 && out.height == h * 4)
        var mismatches = 0
        for y in 0..<out.height { for x in 0..<out.width {
            let s = ((y / 4) * w + x / 4) * 4, d = (y * out.width + x) * 4
            for c in 0..<3 where out.pixels[d + c] != img.pixels[s + c] { mismatches += 1 }
        } }
        #expect(mismatches == 0)
    }
}

@Suite struct ImageTests {
    @Test func noiseIsDeterministicAndStandardNormal() {
        var a = GaussianNoise(seed: 42), b = GaussianNoise(seed: 42), c = GaussianNoise(seed: 43)
        let x = a.sample(count: 200_001)
        #expect(x == b.sample(count: 200_001))
        #expect(x != c.sample(count: 200_001))
        let mean = x.reduce(0, +) / Float(x.count)
        let variance = x.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Float(x.count)
        #expect(abs(mean) < 0.01)
        #expect(abs(variance - 1) < 0.02)
    }

    @Test func coverResizeProducesExactSize() throws {
        let img = RGBAImage(width: 1792, height: 1024)
        for (w, h) in [(3840, 2160), (3456, 2234), (1080, 1920), (1792, 1024)] {
            let r = try img.coverResized(width: w, height: h)
            #expect(r.width == w && r.height == h)
        }
    }

    @Test func diffusionOutputMapping() {
        let img = RGBAImage(chwSigned: [-1, 0, 1, -2, 2, 0.5], width: 2, height: 1)
        // R plane [-1, 0], G plane [1, -2], B plane [2, 0.5]
        #expect(img.pixels == [0, 255, 255, 255, 128, 0, 191, 255])
    }
}
