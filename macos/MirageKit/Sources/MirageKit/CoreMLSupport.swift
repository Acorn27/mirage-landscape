import CoreML
import Foundation

enum CoreMLSupport {
    /// Locate `<name>.mlmodelc` (used as-is) or `<name>.mlpackage` (compiled once into
    /// `cacheDirectory`, recompiled when the package is newer than the cache).
    static func compiledModelURL(named name: String, in directory: URL, cacheDirectory: URL) async throws -> URL {
        let fm = FileManager.default
        let compiled = directory.appendingPathComponent("\(name).mlmodelc")
        if fm.fileExists(atPath: compiled.path) { return compiled }

        let package = directory.appendingPathComponent("\(name).mlpackage")
        guard fm.fileExists(atPath: package.path) else {
            throw MirageError.modelNotFound("\(name).mlpackage or .mlmodelc in \(directory.path)")
        }
        let cached = cacheDirectory.appendingPathComponent("\(name).mlmodelc")
        if let cachedDate = modificationDate(cached), let pkgDate = newestModificationDate(package),
           cachedDate >= pkgDate {
            return cached
        }
        try fm.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
        let temp = try await MLModel.compileModel(at: package)
        if fm.fileExists(atPath: cached.path) { try fm.removeItem(at: cached) }
        try fm.moveItem(at: temp, to: cached)
        return cached
    }

    private static func modificationDate(_ url: URL) -> Date? {
        (try? FileManager.default.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date
    }

    private static func newestModificationDate(_ dir: URL) -> Date? {
        guard let e = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: [.contentModificationDateKey])
        else { return modificationDate(dir) }
        var newest = modificationDate(dir)
        for case let url as URL in e {
            if let d = modificationDate(url), d > (newest ?? .distantPast) { newest = d }
        }
        return newest
    }

    static func multiArray(_ values: [Float], shape: [Int]) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        arr.withUnsafeMutableBufferPointer(ofType: Float.self) { buf, strides in
            // Freshly allocated float32 arrays are contiguous.
            precondition(strides.last == 1 && buf.count >= values.count)
            _ = values.withUnsafeBufferPointer { memcpy(buf.baseAddress!, $0.baseAddress!, values.count * 4) }
        }
        return arr
    }

    /// Flatten a 4-D output (any strides, float16 or float32) to contiguous Float.
    static func floats(_ arr: MLMultiArray) throws -> [Float] {
        let shape = arr.shape.map(\.intValue)
        guard shape.count == 4 else { throw MirageError.prediction("expected 4-D output, got \(shape)") }
        let (n, c, h, w) = (shape[0], shape[1], shape[2], shape[3])
        var out = [Float](repeating: 0, count: n * c * h * w)

        // Raw pointer access: Float16's MLShapedArrayScalar conformance needs macOS 15.
        func copy<T>(_ type: T.Type, _ convert: (T) -> Float) {
            let buf = arr.dataPointer.assumingMemoryBound(to: type)
            let s = arr.strides.map(\.intValue)
            var o = 0
            for a in 0..<n { for b in 0..<c { for y in 0..<h {
                let row = a * s[0] + b * s[1] + y * s[2]
                for x in 0..<w { out[o] = convert(buf[row + x * s[3]]); o += 1 }
            } } }
        }
        switch arr.dataType {
        case .float32: copy(Float.self) { $0 }
        case .float16: copy(Float16.self) { Float($0) }
        default: throw MirageError.prediction("unsupported output type \(arr.dataType.rawValue)")
        }
        return out
    }
}
