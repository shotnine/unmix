import SwiftUI
import UniformTypeIdentifiers
import UnmixCore

struct ModelsView: View {
    @EnvironmentObject var models: ModelStore
    @EnvironmentObject var app: AppModel
    @Environment(\.dismiss) private var dismiss
    @State private var importing = false

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Text("Models come from Ultimate Vocal Remover's model library and run on this iPhone. Nothing is uploaded.")
                        .font(.callout).foregroundStyle(.secondary)
                }
                ForEach(CatalogModel.Group.allCases, id: \.self) { group in
                    Section(group.rawValue) {
                        ForEach(CatalogModel.all.filter { $0.group == group }) { m in row(m) }
                    }
                }
                let custom = models.installed.filter { $0.catalog == nil }
                if !custom.isEmpty {
                    Section("Imported") {
                        ForEach(custom) { m in
                            HStack {
                                VStack(alignment: .leading) {
                                    Text(m.name)
                                    Text("\(m.stems.0) and \(m.stems.1)").font(.caption).foregroundStyle(.secondary)
                                }
                                Spacer()
                                Button(role: .destructive) { models.delete(m) } label: { Image(systemName: "trash") }
                                    .buttonStyle(.borderless)
                            }
                        }
                    }
                }
                Section {
                    Button("Import an MDX-Net model (.onnx)…") { importing = true }
                } footer: {
                    Text("Unmix recognises the MDX-Net models UVR knows, by the same file check UVR uses.")
                }
            }
            .navigationTitle("Models")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            .fileImporter(isPresented: $importing, allowedContentTypes: [UTType(filenameExtension: "onnx") ?? .data, .data]) { r in
                if case .success(let url) = r {
                    do { try models.importModel(from: url) } catch { models.error = error.localizedDescription }
                }
            }
            .alert("Model", isPresented: Binding(get: { models.error != nil }, set: { if !$0 { models.error = nil } })) {
                Button("OK") { models.error = nil }
            } message: { Text(models.error ?? "") }
        }
    }

    @ViewBuilder private func row(_ m: CatalogModel) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(m.name)
                Text(m.summary).font(.caption).foregroundStyle(.secondary)
                Text(ByteCountFormatter.string(fromByteCount: Int64(m.bytes), countStyle: .file))
                    .font(.caption2).foregroundStyle(.tertiary)
            }
            Spacer()
            if let p = models.downloading[m.file] {
                ProgressView(value: p).frame(width: 60)
                Button { models.cancel(m) } label: { Image(systemName: "xmark.circle") }.buttonStyle(.borderless)
            } else if let inst = models.installed.first(where: { $0.file == m.file }) {
                Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                Menu {
                    Button("Use this model") { app.selectedModel = m.file; dismiss() }
                    Button("Delete", role: .destructive) { models.delete(inst) }
                } label: { Image(systemName: "ellipsis.circle") }
                .disabled(app.isRunning)
            } else {
                Button { models.download(m) } label: { Image(systemName: "arrow.down.circle") }
                    .buttonStyle(.borderless)
            }
        }
    }
}

struct ResultView: View {
    let item: ResultItem
    @EnvironmentObject var app: AppModel
    @StateObject private var player = StemPlayer()
    @State private var savingMix = false
    @State private var savedMix: URL?
    @Environment(\.dismiss) private var dismiss

    var urls: [URL] { item.stems.map { item.url(of: $0, in: app.docs) } }

    var body: some View {
        List {
            Section {
                VStack(spacing: 12) {
                    Slider(value: Binding(get: { player.position }, set: { player.seek(to: $0) }),
                           in: 0...max(player.duration, 0.1))
                    HStack {
                        Text(HomeView.time(player.position)).monospacedDigit()
                        Spacer()
                        Button { player.toggle() } label: {
                            Image(systemName: player.isPlaying ? "pause.circle.fill" : "play.circle.fill").font(.system(size: 44))
                        }
                        .buttonStyle(.plain)
                        Spacer()
                        Text(HomeView.time(player.duration)).monospacedDigit()
                    }
                    .font(.caption).foregroundStyle(.secondary)
                }
            } footer: {
                Text("\(item.model) · \(HomeView.time(item.seconds))" + (item.took.map { " · took \(HomeView.time($0))" } ?? ""))
            }

            ForEach(Array(item.stems.enumerated()), id: \.offset) { i, stem in
                Section(stem.name) {
                    if i < player.volumes.count {
                        HStack {
                            Button {
                                player.muted[i].toggle()
                            } label: {
                                Image(systemName: player.muted[i] ? "speaker.slash.fill" : "speaker.wave.2.fill")
                                    .frame(width: 28)
                            }
                            .buttonStyle(.borderless)
                            Slider(value: $player.volumes[i], in: 0...1)
                            Button("Solo") {
                                for j in player.muted.indices { player.muted[j] = j != i }
                            }
                            .buttonStyle(.borderless)
                        }
                    }
                    ShareLink(item: urls[i]) { Label("Share or save", systemImage: "square.and.arrow.up") }
                    Button {
                        Task { await app.useStem(stem, of: item); dismiss() }
                    } label: { Label("Separate this stem again", systemImage: "arrow.triangle.branch") }
                    .disabled(app.isRunning)
                }
            }

            Section {
                Button {
                    savingMix = true
                    Task {
                        let vols = zip(player.volumes, player.muted).map { $1 ? 0 : $0 }
                        do { savedMix = try await app.saveMix(item, volumes: vols) } catch { app.error = error.localizedDescription }
                        savingMix = false
                    }
                } label: {
                    if savingMix { ProgressView() } else { Label("Save the mix as you hear it", systemImage: "slider.horizontal.3") }
                }
                .disabled(savingMix)
                if let savedMix {
                    ShareLink(item: savedMix) { Label("Share the mix", systemImage: "square.and.arrow.up") }
                }
            } footer: {
                Text("For example, the instrumental with the vocals at 20 %. Every file is also in the Files app, under On My iPhone › Unmix.")
            }
        }
        .navigationTitle(item.song)
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { player.load(urls) }
        .onDisappear { player.shutdown() }
    }
}

struct SettingsView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var models: ModelStore
    @Environment(\.dismiss) private var dismiss
    @State private var checking = false
    @State private var lines: [EngineCheck.Line] = []

    var body: some View {
        NavigationStack {
            Form {
                Section("Saving") {
                    Picker("Format", selection: $app.format) {
                        ForEach(AudioIO.Format.allCases) { Text($0.rawValue).tag($0) }
                    }
                }
                Section {
                    Toggle("Faster GPU maths (16-bit)", isOn: $app.halfPrecision)
                        .disabled(app.isRunning)
                } footer: {
                    Text("Runs the network in 16-bit numbers. It's faster but a little less exact than UVR. Off gives the same result as UVR.")
                }
                Section {
                    Button(checking ? "Checking…" : "Check the engine") { check() }
                        .disabled(checking || app.isRunning || models.installed.isEmpty)
                    ForEach(lines) { l in
                        Label(l.text, systemImage: l.ok ? "checkmark.circle" : "exclamationmark.triangle")
                            .foregroundStyle(l.ok ? Color.primary : Color.orange)
                            .font(.callout)
                    }
                } footer: {
                    Text("Compares the GPU network with a slow exact version on a short test input, and measures the speed. Takes about a minute.")
                }
                Section("About") {
                    Text("Unmix runs the MDX-Net separation of Ultimate Vocal Remover (UVR) on the iPhone. UVR's code is MIT-licensed, © 2022 Ultimate Vocal Remover (Anjok07 and aufr33). Unmix isn't made by or connected with UVR.")
                    Text("MDX-Net by KUIELab and Woosung Choi. Models by the UVR team (Anjok07, aufr33), Kimberley Jensen, FoxJoy and KUIELab, downloaded from UVR's model library. Each model keeps its authors' licence.")
                }
                .font(.footnote)
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
    }

    private func check() {
        guard let model = models.installed.first(where: { $0.file == app.selectedModel }) ?? models.installed.first else { return }
        checking = true
        lines = []
        Task {
            await EngineCheck.run(model: model) { line in
                Task { @MainActor in lines.append(line) }
            }
            checking = false
        }
    }
}
