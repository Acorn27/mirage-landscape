import CoreML
import Foundation

/// Turns a seed into a wallpaper: DDPM sampling on an aspect-matched canvas →
/// Real-ESRGAN 4× (twice when needed) → centre-crop + Lanczos to the exact size.
/// Mirrors `mirage.pipeline.generate()`.
public actor WallpaperGenerator {
    public struct Options: Sendable {
        public var steps = 20
        public var upscale = true
        public init(steps: Int = 20, upscale: Bool = true) {
            self.steps = steps
            self.upscale = upscale
        }
    }

    public enum Stage: Sendable, Equatable {
        case denoising(step: Int, of: Int)
        case upscaling(pass: Int)
        case resizing
    }

    public struct Result: Sendable {
        public let image: RGBAImage
        public let seed: UInt64
        public let canvas: (width: Int, height: Int)
        public let timings: [String: Double]
    }

    private let unet: MLModel
    private let esrgan: MLModel
    private let schedulerConfig: DPMSolverMultistepScheduler.Config
    public let supportedCanvases: Set<[Int]>   // [width, height]

    /// - Parameters:
    ///   - modelsDirectory: holds `MirageUNet` / `MirageESRGAN` (.mlpackage or .mlmodelc),
    ///     `scheduler_config.json` and `manifest.json` from `tools/convert_coreml.py`.
    ///   - cacheDirectory: where compiled models are kept between launches.
    public init(modelsDirectory: URL, cacheDirectory: URL? = nil) async throws {
        let cache = cacheDirectory ?? FileManager.default
            .urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Mirage/CompiledModels", isDirectory: true)

        let unetURL = try await CoreMLSupport.compiledModelURL(named: "MirageUNet", in: modelsDirectory, cacheDirectory: cache)
        let esrganURL = try await CoreMLSupport.compiledModelURL(named: "MirageESRGAN", in: modelsDirectory, cacheDirectory: cache)

        // Measured on M-series: the UNet is ~30× faster on GPU than on the Neural
        // Engine (see docs/macos-app-plan.md); ESRGAN is fastest with .all.
        let unetConfig = MLModelConfiguration()
        unetConfig.computeUnits = .cpuAndGPU
        let esrganConfig = MLModelConfiguration()
        esrganConfig.computeUnits = .all

        unet = try await MLModel.load(contentsOf: unetURL, configuration: unetConfig)
        esrgan = try await MLModel.load(contentsOf: esrganURL, configuration: esrganConfig)

        let schedURL = modelsDirectory.appendingPathComponent("scheduler_config.json")
        schedulerConfig = (try? JSONDecoder().decode(DPMSolverMultistepScheduler.Config.self,
                                                     from: Data(contentsOf: schedURL)))
            ?? .init()

        struct Manifest: Decodable { let unet_shapes_hw: [[Int]] }
        let manifestURL = modelsDirectory.appendingPathComponent("manifest.json")
        if let m = try? JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL)) {
            supportedCanvases = Set(m.unet_shapes_hw.map { [$0[1], $0[0]] })
        } else {
            supportedCanvases = []
        }
    }

    /// Generate a wallpaper of exactly `width`×`height` pixels.
    /// - Parameter noise: initial latent override (tests); otherwise drawn from `seed`.
    public func generate(width: Int, height: Int, seed: UInt64? = nil, options: Options = .init(),
                         noise: [Float]? = nil,
                         progress: (@Sendable (Stage) -> Void)? = nil) throws -> Result {
        let seed = seed ?? UInt64.random(in: 0...UInt64(UInt32.max))
        var timings: [String: Double] = [:]
        let canvas = Canvas.size(forTargetWidth: width, height: height)

        var rng = GaussianNoise(seed: seed)
        let initial = noise ?? rng.sample(count: 3 * canvas.width * canvas.height)
        var t0 = Date()
        var img = try sample(width: canvas.width, height: canvas.height, steps: options.steps,
                             noise: initial,
                             progress: progress)
        timings["denoise"] = Date().timeIntervalSince(t0)

        if options.upscale {
            t0 = Date()
            progress?(.upscaling(pass: 1))
            img = try upscale(img)
            if img.width < width || img.height < height {
                progress?(.upscaling(pass: 2))
                img = try upscale(img)
            }
            timings["upscale"] = Date().timeIntervalSince(t0)

            t0 = Date()
            progress?(.resizing)
            img = try img.coverResized(width: width, height: height)
            timings["resize"] = Date().timeIntervalSince(t0)
        }
        return Result(image: img, seed: seed, canvas: canvas, timings: timings)
    }

    /// Run the full denoising trajectory on a `width`×`height` canvas.
    public func sample(width: Int, height: Int, steps: Int, noise: [Float],
                       progress: (@Sendable (Stage) -> Void)? = nil) throws -> RGBAImage {
        if !supportedCanvases.isEmpty && !supportedCanvases.contains([width, height]) {
            throw MirageError.unsupportedCanvas(width: width, height: height)
        }
        precondition(noise.count == 3 * width * height)
        var scheduler = DPMSolverMultistepScheduler(config: schedulerConfig, steps: steps)
        var x = noise
        let shape = [1, 3, height, width]
        for (i, t) in scheduler.timesteps.enumerated() {
            progress?(.denoising(step: i + 1, of: steps))
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "sample": MLFeatureValue(multiArray: try CoreMLSupport.multiArray(x, shape: shape)),
                "timestep": MLFeatureValue(multiArray: try CoreMLSupport.multiArray([Float(t)], shape: [1])),
            ])
            let out = try unet.prediction(from: input)
            guard let eps = out.featureValue(for: "noise_pred")?.multiArrayValue else {
                throw MirageError.prediction("UNet produced no noise_pred")
            }
            x = scheduler.step(modelOutput: try CoreMLSupport.floats(eps), sample: x)
        }
        return RGBAImage(chwSigned: x, width: width, height: height)
    }

    /// One Real-ESRGAN 4× pass over fixed 256-px tiles.
    public func upscale(_ img: RGBAImage) throws -> RGBAImage {
        let t = TiledUpscaler.tile
        return try TiledUpscaler.upscale(img) { tile in
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "image": MLFeatureValue(multiArray: try CoreMLSupport.multiArray(tile, shape: [1, 3, t, t])),
            ])
            guard let out = try esrgan.prediction(from: input).featureValue(for: "upscaled")?.multiArrayValue else {
                throw MirageError.prediction("ESRGAN produced no output")
            }
            return try CoreMLSupport.floats(out)
        }
    }
}
