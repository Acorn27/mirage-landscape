/// Fixed-tile 4× upscaling. Mirrors `tiled_upscale()` in `tools/coreml_common.py`:
/// the image is reflect-padded by `pad` on every side (plus up to a multiple of
/// `core` on the bottom/right), split into `core + 2·pad` tiles, and only each
/// tile's centre is kept.
public enum TiledUpscaler {
    public static let core = 224
    public static let pad = 16
    public static let tile = core + 2 * pad   // 256
    public static let scale = 4

    /// numpy `mode="reflect"` index (mirror without repeating the edge).
    @inline(__always)
    static func reflect(_ i: Int, _ n: Int) -> Int {
        if n == 1 { return 0 }
        let period = 2 * (n - 1)
        var j = abs(i) % period
        if j >= n { j = period - j }
        return j
    }

    /// - Parameter runTile: CHW float tile `[3, tile, tile]` in [0, 1] →
    ///   CHW float `[3, tile·4, tile·4]`. Called once per tile, row-major.
    public static func upscale(_ img: RGBAImage,
                               runTile: ([Float]) throws -> [Float]) rethrows -> RGBAImage {
        let (w, h) = (img.width, img.height)
        let paddedW = w + (-w).mod(core)
        let paddedH = h + (-h).mod(core)
        let outTile = tile * scale
        let plane = tile * tile
        let outPlane = outTile * outTile
        let p = pad * scale, c = core * scale
        let outW = w * scale, outH = h * scale

        var out = RGBAImage(width: outW, height: outH)
        var input = [Float](repeating: 0, count: 3 * plane)

        for ty in stride(from: 0, to: paddedH, by: core) {
            for tx in stride(from: 0, to: paddedW, by: core) {
                // Gather the tile from the virtually padded image.
                for yy in 0..<tile {
                    let sy = reflect(ty + yy - pad, h)
                    for xx in 0..<tile {
                        let sx = reflect(tx + xx - pad, w)
                        let s = (sy * w + sx) * 4
                        let d = yy * tile + xx
                        input[d] = Float(img.pixels[s]) / 255
                        input[plane + d] = Float(img.pixels[s + 1]) / 255
                        input[2 * plane + d] = Float(img.pixels[s + 2]) / 255
                    }
                }
                let res = try runTile(input)
                precondition(res.count == 3 * outPlane, "tile model returned \(res.count) values")

                // Scatter the centre, cropped to the real image bounds.
                let oy0 = ty * scale, ox0 = tx * scale
                for yy in 0..<min(c, outH - oy0) {
                    for xx in 0..<min(c, outW - ox0) {
                        let si = (p + yy) * outTile + (p + xx)
                        let di = ((oy0 + yy) * outW + ox0 + xx) * 4
                        for ch in 0..<3 {
                            let v = min(max(res[ch * outPlane + si], 0), 1)
                            out.pixels[di + ch] = UInt8((v * 255).rounded(.toNearestOrEven))
                        }
                    }
                }
            }
        }
        return out
    }
}

extension Int {
    /// Non-negative modulo (Python `%`).
    func mod(_ m: Int) -> Int { ((self % m) + m) % m }
}
