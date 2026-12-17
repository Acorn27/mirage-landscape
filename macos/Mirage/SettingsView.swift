import AppKit
import ServiceManagement
import SwiftUI

struct SettingsView: View {
    let model: AppModel

    @AppStorage(Pref.steps) private var steps = Quality.balanced.rawValue
    @AppStorage(Pref.sameImageOnAllDisplays) private var sameImage = true
    @AppStorage(Pref.fileFormat) private var format = FileFormat.heic.rawValue
    @AppStorage(Pref.keepCount) private var keepCount = 30

    var body: some View {
        Form {
            Section("Generation") {
                Picker("Quality", selection: $steps) {
                    ForEach(Quality.allCases) { q in Text(q.label).tag(q.rawValue) }
                }
                .pickerStyle(.segmented)
                Toggle("Use the same landscape on every display", isOn: $sameImage)
            }

            Section("Storage") {
                Picker("Format", selection: $format) {
                    ForEach(FileFormat.allCases) { f in Text(f.label).tag(f.rawValue) }
                }
                Stepper("Keep the last \(keepCount) wallpapers", value: $keepCount, in: 5...500, step: 5)
                LabeledContent("Folder") {
                    Button("Open in Finder") {
                        try? FileManager.default.createDirectory(at: model.store.directory,
                                                                 withIntermediateDirectories: true)
                        NSWorkspace.shared.open(model.store.directory)
                    }
                }
            }

            Section("General") {
                LaunchAtLoginToggle()
            }

            Section {
                LabeledContent("Mirage", value: Bundle.main.shortVersion)
                Text("Landscapes are generated entirely on this Mac. Nothing is uploaded.")
                    .foregroundStyle(.secondary)
                    .font(.callout)
            }
        }
        .formStyle(.grouped)
        .frame(width: 460)
        .fixedSize()
    }
}

private struct LaunchAtLoginToggle: View {
    @State private var enabled = SMAppService.mainApp.status == .enabled
    @State private var error: String?

    var body: some View {
        Toggle("Open Mirage at login", isOn: $enabled)
            .onChange(of: enabled) { _, on in
                do {
                    if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
                    error = nil
                } catch {
                    self.error = error.localizedDescription
                    enabled = SMAppService.mainApp.status == .enabled
                }
            }
        if let error {
            Text(error).foregroundStyle(.red).font(.callout)
        }
    }
}

extension Bundle {
    var shortVersion: String {
        (infoDictionary?["CFBundleShortVersionString"] as? String) ?? "–"
    }
}
