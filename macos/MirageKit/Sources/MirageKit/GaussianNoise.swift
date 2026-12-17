/// Deterministic standard-normal noise from a 64-bit seed (xoshiro256** + Box–Muller).
/// Seeds are stable across MirageKit versions but do not match PyTorch's RNG.
public struct GaussianNoise: Sendable {
    private var s: (UInt64, UInt64, UInt64, UInt64)

    public init(seed: UInt64) {
        var z = seed
        func splitmix() -> UInt64 {
            z &+= 0x9E37_79B9_7F4A_7C15
            var r = z
            r = (r ^ (r >> 30)) &* 0xBF58_476D_1CE4_E5B9
            r = (r ^ (r >> 27)) &* 0x94D0_49BB_1331_11EB
            return r ^ (r >> 31)
        }
        s = (splitmix(), splitmix(), splitmix(), splitmix())
    }

    private mutating func next() -> UInt64 {
        let result = ((s.1 &* 5) << 7 | (s.1 &* 5) >> 57) &* 9
        let t = s.1 << 17
        s.2 ^= s.0; s.3 ^= s.1; s.1 ^= s.2; s.0 ^= s.3
        s.2 ^= t
        s.3 = (s.3 << 45) | (s.3 >> 19)
        return result
    }

    /// Uniform in (0, 1].
    private mutating func uniform() -> Double {
        (Double(next() >> 11) + 1) * 0x1.0p-53
    }

    public mutating func sample(count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        var i = 0
        while i < count {
            let r = (-2 * Foundation.log(uniform())).squareRoot()
            let theta = 2 * Double.pi * uniform()
            out[i] = Float(r * Foundation.cos(theta))
            if i + 1 < count { out[i + 1] = Float(r * Foundation.sin(theta)) }
            i += 2
        }
        return out
    }
}

import Foundation
