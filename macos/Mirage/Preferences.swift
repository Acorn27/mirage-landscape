import Foundation

/// UserDefaults keys and defaults, shared by `@AppStorage` in the UI and `AppModel`.
enum Pref {
    static let steps = "steps"
    static let sameImageOnAllDisplays = "sameImageOnAllDisplays"
    static let fileFormat = "fileFormat"
    static let keepCount = "keepCount"
    static let lastSeed = "lastSeed"
    static let currentFiles = "currentFiles"

    static func registerDefaults() {
        UserDefaults.standard.register(defaults: [
            steps: 20,
            sameImageOnAllDisplays: true,
            fileFormat: FileFormat.heic.rawValue,
            keepCount: 30,
        ])
    }
}

enum Quality: Int, CaseIterable, Identifiable {
    case fast = 10, balanced = 20, best = 30
    var id: Int { rawValue }
    var label: String {
        switch self {
        case .fast: "Fast"
        case .balanced: "Balanced"
        case .best: "Best"
        }
    }
}

enum FileFormat: String, CaseIterable, Identifiable {
    case heic, png
    var id: String { rawValue }
    var label: String { rawValue.uppercased() }
}

/// A snapshot of the settings that affect one generation.
struct GenerationSettings {
    let steps: Int
    let sameImageOnAllDisplays: Bool
    let format: FileFormat
    let keepCount: Int

    static var current: GenerationSettings {
        let d = UserDefaults.standard
        return GenerationSettings(
            steps: max(1, d.integer(forKey: Pref.steps)),
            sameImageOnAllDisplays: d.bool(forKey: Pref.sameImageOnAllDisplays),
            format: FileFormat(rawValue: d.string(forKey: Pref.fileFormat) ?? "") ?? .heic,
            keepCount: max(1, d.integer(forKey: Pref.keepCount)))
    }
}
