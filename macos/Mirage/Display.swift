import AppKit
import CoreGraphics

struct PixelSize: Hashable, Sendable, CustomStringConvertible {
    let width: Int
    let height: Int
    var description: String { "\(width)×\(height)" }
}

/// A connected screen and the resolution its wallpaper should be generated at.
@MainActor
struct Display {
    let screen: NSScreen
    let id: CGDirectDisplayID
    /// The panel's native pixel resolution (largest mode), so wallpapers stay sharp
    /// whichever "looks like" scaling the user picks.
    let pixelSize: PixelSize

    static func all() -> [Display] {
        NSScreen.screens.compactMap { screen in
            guard let id = screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? CGDirectDisplayID
            else { return nil }
            return Display(screen: screen, id: id, pixelSize: nativeSize(of: id, fallback: screen))
        }
    }

    private static func nativeSize(of id: CGDirectDisplayID, fallback screen: NSScreen) -> PixelSize {
        let options = [kCGDisplayShowDuplicateLowResolutionModes: kCFBooleanTrue] as CFDictionary
        if let modes = CGDisplayCopyAllDisplayModes(id, options) as? [CGDisplayMode],
           let best = modes.max(by: { $0.pixelWidth * $0.pixelHeight < $1.pixelWidth * $1.pixelHeight }) {
            return PixelSize(width: best.pixelWidth, height: best.pixelHeight)
        }
        let scale = screen.backingScaleFactor
        return PixelSize(width: Int((screen.frame.width * scale).rounded()),
                         height: Int((screen.frame.height * scale).rounded()))
    }
}
