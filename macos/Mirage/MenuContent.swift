import AppKit
import SwiftUI

struct MenuContent: View {
    let model: AppModel
    @Environment(\.openSettings) private var openSettings

    var body: some View {
        Text(model.statusText)

        Divider()

        Button("New Wallpaper") {
            Task { await model.generateNow() }
        }
        .keyboardShortcut("n")
        .disabled(model.isBusy)

        if !model.currentFiles.isEmpty {
            Button("Show in Finder") {
                NSWorkspace.shared.activateFileViewerSelecting(model.currentFiles)
            }
        }

        if let seed = model.lastSeed {
            Button("Copy Seed") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(String(seed), forType: .string)
            }
        }

        Divider()

        Button("Settings…") {
            // Menu-bar-only apps aren't active, so bring the Settings window forward.
            NSApp.activate()
            openSettings()
        }
        .keyboardShortcut(",")

        Button("Quit Mirage") { NSApp.terminate(nil) }
            .keyboardShortcut("q")
    }
}
