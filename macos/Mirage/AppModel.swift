import AppKit
import MirageKit
import Observation
import UniformTypeIdentifiers

@MainActor
@Observable
final class AppModel {
    enum Status: Equatable {
        case loading
        case ready
        case working(String)
        case failed(String)
    }

    private(set) var status: Status = .loading
    private(set) var lastSeed: UInt64?
    private(set) var currentFiles: [URL] = []

    @ObservationIgnored private var generator: WallpaperGenerator?
    @ObservationIgnored let store = WallpaperStore()

    var isBusy: Bool {
        switch status {
        case .loading, .working: true
        case .ready, .failed: false
        }
    }

    var statusText: String {
        switch status {
        case .loading: "Loading models…"
        case .ready: lastSeed == nil ? "Ready" : "Ready — seed \(lastSeed!)"
        case .working(let s): s
        case .failed(let s): "Error: \(s)"
        }
    }

    init() {
        Pref.registerDefaults()
        let d = UserDefaults.standard
        if let seed = d.object(forKey: Pref.lastSeed) as? NSNumber { lastSeed = seed.uint64Value }
        currentFiles = (d.stringArray(forKey: Pref.currentFiles) ?? [])
            .map { URL(fileURLWithPath: $0) }
            .filter { FileManager.default.fileExists(atPath: $0.path) }
    }

    // MARK: Startup

    func start() async {
        do {
            let dir = try Self.modelsDirectory()
            generator = try await WallpaperGenerator(modelsDirectory: dir)
            status = .ready
        } catch {
            status = .failed(String(describing: error))
            return
        }
        await warmUp()
    }

    /// Models: $MIRAGE_MODELS, else the app bundle, else Application Support.
    static func modelsDirectory() throws -> URL {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let env = ProcessInfo.processInfo.environment["MIRAGE_MODELS"] {
            candidates.append(URL(fileURLWithPath: env))
        }
        if let res = Bundle.main.resourceURL { candidates.append(res.appendingPathComponent("Models")) }
        candidates.append(fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Mirage/Models"))
        for dir in candidates where fm.fileExists(atPath: dir.appendingPathComponent("manifest.json").path) {
            return dir
        }
        throw MirageError.modelNotFound(candidates.map(\.path).joined(separator: ", "))
    }

    /// The first run at each canvas shape compiles GPU kernels (~2 s). Do it now,
    /// in the background, for the displays that are connected.
    private func warmUp() async {
        guard let generator else { return }
        let canvases = Set(Display.all().map {
            let c = Canvas.size(forTargetWidth: $0.pixelSize.width, height: $0.pixelSize.height)
            return PixelSize(width: c.width, height: c.height)
        })
        for c in canvases {
            _ = try? await generator.sample(width: c.width, height: c.height, steps: 1,
                                            noise: [Float](repeating: 0, count: 3 * c.width * c.height))
        }
    }

    // MARK: Generation

    struct Output: Sendable {
        let url: URL
        let size: PixelSize
        let seed: UInt64
        let timings: [String: Double]
    }

    /// Generate one wallpaper per distinct display resolution and (if `apply`) set them.
    @discardableResult
    func generateNow(apply: Bool = true) async -> [Output] {
        guard let generator, !isBusy else { return [] }
        let settings = GenerationSettings.current
        let displays = Display.all()
        var sizes: [PixelSize] = []
        for d in displays where !sizes.contains(d.pixelSize) { sizes.append(d.pixelSize) }

        let baseSeed = UInt64.random(in: 0...UInt64(UInt32.max))
        var outputs: [PixelSize: Output] = [:]
        status = .working("Starting…")

        do {
            for (i, size) in sizes.enumerated() {
                let seed = settings.sameImageOnAllDisplays ? baseSeed : baseSeed &+ UInt64(i)
                let prefix = sizes.count > 1 ? "Display \(i + 1) of \(sizes.count): " : ""
                let result = try await generator.generate(
                    width: size.width, height: size.height, seed: seed,
                    options: .init(steps: settings.steps)
                ) { [weak self] stage in
                    Task { @MainActor in self?.show(stage, prefix: prefix) }
                }
                status = .working(prefix + "Saving…")
                let url = try store.newURL(seed: seed, size: size, format: settings.format)
                let image = result.image
                let type: UTType = settings.format == .heic ? .heic : .png
                try await Task.detached(priority: .userInitiated) {
                    try image.write(to: url, type: type)
                }.value
                outputs[size] = Output(url: url, size: size, seed: seed, timings: result.timings)
            }

            if apply {
                for d in displays {
                    guard let out = outputs[d.pixelSize] else { continue }
                    try NSWorkspace.shared.setDesktopImageURL(out.url, for: d.screen, options: [
                        .imageScaling: NSImageScaling.scaleProportionallyUpOrDown.rawValue,
                        .allowClipping: true,
                    ])
                }
                currentFiles = sizes.compactMap { outputs[$0]?.url }
                lastSeed = baseSeed
                UserDefaults.standard.set(NSNumber(value: baseSeed), forKey: Pref.lastSeed)
                UserDefaults.standard.set(currentFiles.map(\.path), forKey: Pref.currentFiles)
            }

            store.prune(keep: settings.keepCount,
                        protecting: Set(currentFiles).union(outputs.values.map(\.url)))
            status = .ready
        } catch {
            status = .failed(String(describing: error))
        }
        return sizes.compactMap { outputs[$0] }
    }

    private func show(_ stage: WallpaperGenerator.Stage, prefix: String) {
        guard case .working = status else { return }
        switch stage {
        case .denoising(let step, let total): status = .working(prefix + "Dreaming… \(step)/\(total)")
        case .upscaling: status = .working(prefix + "Upscaling…")
        case .resizing: status = .working(prefix + "Finishing…")
        }
    }

    // MARK: Self-test

    /// `Mirage --self-test`: load models, generate for every connected display
    /// without changing the wallpaper, print a report and quit.
    func runSelfTest() async {
        let t0 = Date()
        await start()
        if case .failed(let message) = status {
            print("SELF-TEST FAILED: \(message)")
            exit(1)
        }
        print(String(format: "models loaded + warmed up in %.2fs", Date().timeIntervalSince(t0)))
        for d in Display.all() {
            print("display \(d.id): \(d.pixelSize) (scale \(d.screen.backingScaleFactor))")
        }
        let t1 = Date()
        let outputs = await generateNow(apply: false)
        if case .failed(let message) = status {
            print("SELF-TEST FAILED: \(message)")
            exit(1)
        }
        for o in outputs {
            let t = o.timings.sorted { $0.key < $1.key }.map { String(format: "%@ %.2fs", $0.key, $0.value) }
            print("\(o.size) seed \(o.seed): \(t.joined(separator: ", ")) → \(o.url.path)")
        }
        print(String(format: "SELF-TEST OK in %.2fs (wallpaper not changed)", Date().timeIntervalSince(t1)))
        exit(0)
    }
}
