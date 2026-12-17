/// Geometry shared with the Python reference (`mirage/pipeline.py`).
public enum Canvas {
    public static let base = 256
    public static let multiple = 32
    public static let maxRatio = 3.0

    /// Diffusion canvas (width, height) matching the target aspect, short side 256,
    /// long side rounded to a multiple of 32, ratio capped at 3:1. Mirrors `canvas_size()`.
    public static func size(forTargetWidth width: Int, height: Int) -> (width: Int, height: Int) {
        let ratio = min(Double(max(width, height)) / Double(min(width, height)), maxRatio)
        // Python's round() is round-half-even; `.toNearestOrEven` matches it.
        let long = Int((Double(base) * ratio / Double(multiple)).rounded(.toNearestOrEven)) * multiple
        return width >= height ? (long, base) : (base, long)
    }

    /// Centre crop (x, y, w, h) of a `srcW`×`srcH` image with the target aspect. Mirrors `cover_resize()`.
    public static func coverCrop(srcWidth: Int, srcHeight: Int,
                                 targetWidth: Int, targetHeight: Int) -> (x: Int, y: Int, width: Int, height: Int) {
        let scale = max(Double(targetWidth) / Double(srcWidth), Double(targetHeight) / Double(srcHeight))
        let cw = Int((Double(targetWidth) / scale).rounded(.toNearestOrEven))
        let ch = Int((Double(targetHeight) / scale).rounded(.toNearestOrEven))
        return ((srcWidth - cw) / 2, (srcHeight - ch) / 2, cw, ch)
    }
}
