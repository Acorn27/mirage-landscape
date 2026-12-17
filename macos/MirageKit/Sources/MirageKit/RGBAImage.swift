import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// 8-bit RGBA, interleaved, row-major, tightly packed. Alpha is always 255.
public struct RGBAImage: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public var pixels: [UInt8]

    public init(width: Int, height: Int, pixels: [UInt8]) {
        precondition(pixels.count == width * height * 4)
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    public init(width: Int, height: Int) {
        self.init(width: width, height: height, pixels: [UInt8](repeating: 255, count: width * height * 4))
    }

    /// From a CHW float tensor in [-1, 1] (diffusion output). Mirrors the Python
    /// `(x / 2 + 0.5).clamp(0, 1) * 255` then round.
    public init(chwSigned data: [Float], width: Int, height: Int) {
        precondition(data.count == 3 * width * height)
        let plane = width * height
        var px = [UInt8](repeating: 255, count: plane * 4)
        for i in 0..<plane {
            for c in 0..<3 {
                let v = min(max(data[c * plane + i] / 2 + 0.5, 0), 1)
                px[i * 4 + c] = UInt8((v * 255).rounded(.toNearestOrEven))
            }
        }
        self.init(width: width, height: height, pixels: px)
    }

    /// Interleaved RGB bytes (no alpha), e.g. for comparing against Python fixtures.
    public var rgbBytes: [UInt8] {
        var out = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            out[i * 3] = pixels[i * 4]
            out[i * 3 + 1] = pixels[i * 4 + 1]
            out[i * 3 + 2] = pixels[i * 4 + 2]
        }
        return out
    }

    // MARK: Resize

    /// Centre-crop to the target aspect, then Lanczos-resize (vImage high-quality
    /// resampling). Mirrors `cover_resize()`.
    public func coverResized(width tw: Int, height th: Int) throws -> RGBAImage {
        let crop = Canvas.coverCrop(srcWidth: width, srcHeight: height, targetWidth: tw, targetHeight: th)
        var out = RGBAImage(width: tw, height: th)
        if crop.width == tw && crop.height == th {
            for row in 0..<th {
                let s = ((crop.y + row) * width + crop.x) * 4
                out.pixels.replaceSubrange(row * tw * 4..<(row + 1) * tw * 4, with: pixels[s..<s + tw * 4])
            }
            return out
        }
        var src = pixels
        let rowBytes = width * 4
        let err: vImage_Error = src.withUnsafeMutableBytes { sp in
            out.pixels.withUnsafeMutableBytes { dp in
                var srcBuf = vImage_Buffer(
                    data: sp.baseAddress! + crop.y * rowBytes + crop.x * 4,
                    height: vImagePixelCount(crop.height), width: vImagePixelCount(crop.width),
                    rowBytes: rowBytes)
                var dstBuf = vImage_Buffer(
                    data: dp.baseAddress!, height: vImagePixelCount(th), width: vImagePixelCount(tw),
                    rowBytes: tw * 4)
                return vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageHighQualityResampling))
            }
        }
        guard err == kvImageNoError else { throw MirageError.imageProcessing("vImageScale failed: \(err)") }
        return out
    }

    // MARK: Core Graphics / files

    public func makeCGImage() throws -> CGImage {
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let image = CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4, space: space,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw MirageError.imageProcessing("could not create CGImage") }
        return image
    }

    /// Write as PNG (default) or HEIC, chosen by `type`.
    public func write(to url: URL, type: UTType = .png) throws {
        let cg = try makeCGImage()
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil)
        else { throw MirageError.imageProcessing("cannot write \(url.path)") }
        CGImageDestinationAddImage(dest, cg, nil)
        guard CGImageDestinationFinalize(dest) else {
            throw MirageError.imageProcessing("failed to encode \(url.path)")
        }
    }
}

public enum MirageError: Error, CustomStringConvertible {
    case modelNotFound(String)
    case unsupportedCanvas(width: Int, height: Int)
    case prediction(String)
    case imageProcessing(String)

    public var description: String {
        switch self {
        case .modelNotFound(let s): "model not found: \(s)"
        case .unsupportedCanvas(let w, let h): "the UNet was not converted for a \(w)×\(h) canvas"
        case .prediction(let s): "Core ML prediction failed: \(s)"
        case .imageProcessing(let s): s
        }
    }
}
