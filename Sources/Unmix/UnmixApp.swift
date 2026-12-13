import MediaPlayer
import SwiftUI
import UniformTypeIdentifiers
import UnmixCore

@main
struct UnmixApp: App {
    @StateObject private var app = AppModel()
    @StateObject private var models = ModelStore()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            HomeView()
                .environmentObject(app)
                .environmentObject(models)
                .onChange(of: scenePhase) { _, p in app.scenePhaseChanged(p) }
                .onOpenURL { url in Task { await app.pick(url) } }
        }
    }
}

struct HomeView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var models: ModelStore
    @State private var picking = false
    @State private var showLibrary = false
    @State private var showModels = false
    @State private var showSettings = false
    @State private var path: [ResultItem] = []

    var model: InstalledModel? {
        models.installed.first { $0.file == app.selectedModel } ?? models.installed.first
    }

    var body: some View {
        NavigationStack(path: $path) {
            List {
                songSection
                modelSection
                runSection
                resultsSection
            }
            .navigationTitle("Unmix")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button { showSettings = true } label: { Image(systemName: "gearshape") }
                }
            }
            .navigationDestination(for: ResultItem.self) { ResultView(item: $0) }
            .fileImporter(isPresented: $picking, allowedContentTypes: [.audio, .movie, .audiovisualContent]) { r in
                if case .success(let url) = r { Task { await app.pick(url) } }
            }
            .sheet(isPresented: $showLibrary) {
                LibraryPicker { item in
                    showLibrary = false
                    if let item { Task { await app.pick(library: item) } }
                }
                .ignoresSafeArea()
            }
            .sheet(isPresented: $showModels) { ModelsView() }
            .sheet(isPresented: $showSettings) { SettingsView() }
            .alert("Something went wrong", isPresented: Binding(get: { app.error != nil }, set: { if !$0 { app.error = nil } })) {
                Button("OK") { app.error = nil }
            } message: { Text(app.error ?? "") }
            .onChange(of: app.justFinished) { _, item in
                if let item { path = [item]; app.justFinished = nil }
            }
        }
    }

    private var songSection: some View {
        Section("Song") {
            if let song = app.song {
                HStack {
                    Image(systemName: "music.note").foregroundStyle(.secondary)
                    VStack(alignment: .leading) {
                        Text(song.name).lineLimit(2)
                        Text(Self.time(song.seconds)).font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            Menu {
                Button { picking = true } label: { Label("From Files", systemImage: "folder") }
                Button { openLibrary() } label: { Label("From Music Library", systemImage: "music.note.list") }
            } label: {
                Text(app.song == nil ? "Choose a song…" : "Choose another song…")
            }
            .disabled(app.isRunning)
        }
    }

    private var modelSection: some View {
        Section {
            if models.installed.isEmpty {
                Text("Download a model to start. Inst HQ 3 is a good first choice.")
                    .foregroundStyle(.secondary)
            } else {
                Picker("Model", selection: Binding(get: { model?.file ?? "" }, set: { app.selectedModel = $0 })) {
                    ForEach(models.installed) { m in
                        Text(m.name).tag(m.file)
                    }
                }
                .disabled(app.isRunning)
                if let model {
                    Text("\(model.stems.0) and \(model.stems.1)")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            Button("Get models…") { showModels = true }
        } header: { Text("Model") }
    }

    @ViewBuilder private var runSection: some View {
        Section {
            if let phase = app.phase {
                VStack(alignment: .leading, spacing: 8) {
                    switch phase {
                    case .reading: ProgressView("Reading the song…")
                    case .preparing: ProgressView("Loading the model…")
                    case .saving: ProgressView("Saving the stems…")
                    case .separating(let p):
                        ProgressView(value: p) {
                            Text(app.inBackground ? "Paused while Unmix is in the background" : "Separating…")
                        } currentValueLabel: {
                            Text(eta(p))
                        }
                    }
                    Text("Keep Unmix open: iOS doesn't let apps use the GPU in the background.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Button("Cancel", role: .destructive) { app.cancel() }
            } else {
                Button {
                    if let model { app.separate(with: model) }
                } label: {
                    Label("Separate", systemImage: "waveform.path").frame(maxWidth: .infinity)
                }
                .disabled(app.song == nil || model == nil)
            }
        }
    }

    private func openLibrary() {
        Task {
            let status = await withCheckedContinuation { (c: CheckedContinuation<MPMediaLibraryAuthorizationStatus, Never>) in
                MPMediaLibrary.requestAuthorization { c.resume(returning: $0) }
            }
            if status == .authorized { showLibrary = true }
            else { app.error = "Unmix isn't allowed to see your music. Turn on Media & Apple Music in Settings › Unmix." }
        }
    }

    private func eta(_ p: Double) -> String {
        guard let start = app.startedAt, p > 0.03 else { return "\(Int(p * 100)) %" }
        let left = Date().timeIntervalSince(start) / p * (1 - p)
        return "\(Int(p * 100)) % · about \(Self.time(left)) left"
    }

    @ViewBuilder private var resultsSection: some View {
        if !app.results.isEmpty {
            Section("Results") {
                ForEach(app.results) { item in
                    NavigationLink(value: item) {
                        VStack(alignment: .leading) {
                            Text(item.song).lineLimit(1)
                            Text("\(item.model) · \(item.date.formatted(date: .abbreviated, time: .shortened))")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                .onDelete { idx in idx.map { app.results[$0] }.forEach(app.delete) }
            }
        }
    }

    static func time(_ s: Double) -> String {
        let t = Int(s.rounded())
        return String(format: "%d:%02d", t / 60, t % 60)
    }
}

/// The system's song picker. Calls back with nil when cancelled.
struct LibraryPicker: UIViewControllerRepresentable {
    let onPick: (MPMediaItem?) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(onPick: onPick) }

    func makeUIViewController(context: Context) -> MPMediaPickerController {
        let p = MPMediaPickerController(mediaTypes: .music)
        p.allowsPickingMultipleItems = false
        p.showsCloudItems = false
        p.prompt = "Bought and synced songs work. Apple Music songs are copy-protected."
        p.delegate = context.coordinator
        return p
    }

    func updateUIViewController(_ p: MPMediaPickerController, context: Context) {}

    final class Coordinator: NSObject, MPMediaPickerControllerDelegate {
        let onPick: (MPMediaItem?) -> Void
        init(onPick: @escaping (MPMediaItem?) -> Void) { self.onPick = onPick }
        func mediaPicker(_ picker: MPMediaPickerController, didPickMediaItems items: MPMediaItemCollection) { onPick(items.items.first) }
        func mediaPickerDidCancel(_ picker: MPMediaPickerController) { onPick(nil) }
    }
}
