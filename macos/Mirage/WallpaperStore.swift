import Foundation

/// Generated wallpapers live in ~/Library/Application Support/Mirage/Wallpapers.
/// Every image gets a new file name: macOS caches wallpapers by URL.
struct WallpaperStore {
    let directory: URL

    init(directory: URL? = nil) {
        self.directory = directory ?? FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Mirage/Wallpapers", isDirectory: true)
    }

    func newURL(seed: UInt64, size: PixelSize, format: FileFormat) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        f.locale = Locale(identifier: "en_US_POSIX")
        let name = "mirage-\(f.string(from: Date()))-\(seed)-\(size.width)x\(size.height).\(format.rawValue)"
        return directory.appendingPathComponent(name)
    }

    /// Delete all but the newest `keep` wallpapers, never touching `protected`.
    func prune(keep: Int, protecting protected: Set<URL>) {
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles])
        else { return }
        let protectedPaths = Set(protected.map { $0.standardizedFileURL.path })
        let images = files
            .filter { ["heic", "png"].contains($0.pathExtension.lowercased()) && $0.lastPathComponent.hasPrefix("mirage-") }
            .sorted { modified($0) > modified($1) }
        for url in images.dropFirst(keep) where !protectedPaths.contains(url.standardizedFileURL.path) {
            try? fm.removeItem(at: url)
        }
    }

    private func modified(_ url: URL) -> Date {
        (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
    }
}
