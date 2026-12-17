import Foundation

/// DPM-Solver++ (2nd order, midpoint, epsilon prediction), mirroring
/// `diffusers.DPMSolverMultistepScheduler` 0.37 for Mirage's scheduler config:
/// linear betas, `leading` timestep spacing, `final_sigmas_type = zero`,
/// `lower_order_final = true`, no thresholding.
public struct DPMSolverMultistepScheduler: Sendable {
    public struct Config: Decodable, Sendable {
        public var numTrainTimesteps: Int = 1000
        public var betaStart: Double = 0.0001
        public var betaEnd: Double = 0.02

        enum CodingKeys: String, CodingKey {
            case numTrainTimesteps = "num_train_timesteps"
            case betaStart = "beta_start"
            case betaEnd = "beta_end"
        }

        public init() {}

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            numTrainTimesteps = try c.decodeIfPresent(Int.self, forKey: .numTrainTimesteps) ?? 1000
            betaStart = try c.decodeIfPresent(Double.self, forKey: .betaStart) ?? 0.0001
            betaEnd = try c.decodeIfPresent(Double.self, forKey: .betaEnd) ?? 0.02
        }
    }

    public let timesteps: [Int]
    /// One per timestep plus the final 0.
    public let sigmas: [Double]

    private var previousX0: [Float]? = nil
    private var stepIndex = 0

    public init(config: Config = Config(), steps: Int) {
        precondition(steps > 0)
        let n = config.numTrainTimesteps
        // torch.linspace(beta_start, beta_end, n, dtype=float32), cumulative product.
        var alphasCumprod = [Double](repeating: 0, count: n)
        var acc = 1.0
        for i in 0..<n {
            let beta = Float(config.betaStart + (config.betaEnd - config.betaStart) * Double(i) / Double(n - 1))
            acc *= Double(1 - beta)
            alphasCumprod[i] = acc
        }
        let allSigmas = alphasCumprod.map { ((1 - $0) / $0).squareRoot() }

        // "leading": step_ratio = last_timestep // (steps + 1); drop the trailing 0.
        let ratio = n / (steps + 1)
        timesteps = (1...steps).reversed().map { $0 * ratio }
        sigmas = timesteps.map { allSigmas[$0] } + [0]
    }

    public static func load(configURL: URL, steps: Int) throws -> DPMSolverMultistepScheduler {
        let config = try JSONDecoder().decode(Config.self, from: Data(contentsOf: configURL))
        return DPMSolverMultistepScheduler(config: config, steps: steps)
    }

    /// alpha_t, sigma_t for a VE-style sigma.
    private static func alphaSigma(_ sigma: Double) -> (Double, Double) {
        let alpha = 1 / (sigma * sigma + 1).squareRoot()
        return (alpha, sigma * alpha)
    }

    /// Advance one step. `modelOutput` is predicted noise for `sample` at `timesteps[stepIndex]`.
    public mutating func step(modelOutput eps: [Float], sample: [Float]) -> [Float] {
        precondition(stepIndex < timesteps.count, "scheduler already finished")
        precondition(eps.count == sample.count)

        let (alphaS0, sigmaS0) = Self.alphaSigma(sigmas[stepIndex])
        let (alphaT, sigmaT) = Self.alphaSigma(sigmas[stepIndex + 1])

        // convert_model_output: x0 = (sample - sigma_t * eps) / alpha_t
        let a = Float(1 / alphaS0), b = Float(sigmaS0 / alphaS0)
        var x0 = [Float](repeating: 0, count: sample.count)
        for i in 0..<x0.count { x0[i] = sample[i] * a - eps[i] * b }

        let lambdaT = log(alphaT) - log(sigmaT)      // +inf on the final (sigma = 0) step
        let lambdaS0 = log(alphaS0) - log(sigmaS0)
        let h = lambdaT - lambdaS0
        let expm = exp(-h) - 1                       // → -1 on the final step
        let cSample = Float(sigmaT / sigmaS0)
        let cD0 = Float(-alphaT * expm)

        let isFinal = stepIndex == timesteps.count - 1
        var out = [Float](repeating: 0, count: sample.count)
        if let prev = previousX0, !isFinal {
            let (alphaS1, sigmaS1) = Self.alphaSigma(sigmas[stepIndex - 1])
            let lambdaS1 = log(alphaS1) - log(sigmaS1)
            let r0 = (lambdaS0 - lambdaS1) / h
            // x_t = cS*x - aT(e^-h - 1) D0 - 0.5 aT(e^-h - 1) D1,  D1 = (m0 - m1)/r0
            let cD1 = Float(-0.5 * alphaT * expm / r0)
            for i in 0..<out.count {
                out[i] = cSample * sample[i] + cD0 * x0[i] + cD1 * (x0[i] - prev[i])
            }
        } else {
            for i in 0..<out.count { out[i] = cSample * sample[i] + cD0 * x0[i] }
        }

        previousX0 = x0
        stepIndex += 1
        return out
    }
}
