import AVFoundation
import MediaPlayer
import SwiftUI
import UnmixCore

/// A separation kept in Documents (visible in the Files app under Unmix).
struct ResultItem: Identifiable, Codable, Hashable {
    struct Stem: Codable, Hashable {
        var name: String
        var file: String
    }
    var id: String { folder }
    var folder: String
    var song: String
    var model: String
    var stems: [Stem]
    var date: Date
    var seconds: Double
    var took: Double?

    func url(of stem: Stem, in docs: URL) -> URL {
        docs.appendingPathComponent(folder, isDirectory: true).appendingPathComponent(stem.file)
    }
}

struct PickedSong: Equatable {
    var url: URL
    var name: String
    var seconds: Double
}

/// Lets the separation pause while the app is in the background, where iOS doesn't allow GPU work.
final class RunGate: @unchecked Sendable {
    private let cond = NSCondition()
    private var active = true
    private(set) var generation = 0
    private var cancelled = false

    func setActive(_ a: Bool) {
        cond.lock()
        if active && !a { generation += 1 }
        active = a
        cond.broadcast()
        cond.unlock()
    }

    func cancel() {
        cond.lock(); cancelled = true; cond.broadcast(); cond.unlock()
    }

    var isCancelled: Bool { cond.lock(); defer { cond.unlock() }; return cancelled }

    /// Waits while in the background. Returns the generation to compare after the work.
    func waitActive() -> Int {
        cond.lock(); defer { cond.unlock() }
        while !active && !cancelled { cond.wait() }
        return generation
    }

    func stillValid(_ g: Int) -> Bool {
        cond.lock(); defer { cond.unlock() }
        return active && generation == g
    }
}

/// Re-runs a chunk the system may have interrupted by sending the app to the background.
final class GuardedExecutor: MDXExecutor {
    let inner: MDXExecutor
    let gate: RunGate
    init(_ inner: MDXExecutor, gate: RunGate) { self.inner = inner; self.gate = gate }

    func run(_ input: Tensor) throws -> Tensor {
        while true {
            let g = gate.waitActive()
            if gate.isCancelled { throw CancelledError() }
            let out = try inner.run(input)
            if gate.stillValid(g) { return out }
        }
    }
}

@MainActor
final class AppModel: ObservableObject {
    enum Phase: Equatable {
        case reading, preparing, separating(Double), saving
    }

    @Published var song: PickedSong?
    @Published var selectedModel: String = UserDefaults.standard.string(forKey: "model") ?? "" {
        didSet { UserDefaults.standard.set(selectedModel, forKey: "model") }
    }
    @Published var format: AudioIO.Format = AudioIO.Format(rawValue: UserDefaults.standard.string(forKey: "format") ?? "") ?? .wav16 {
        didSet { UserDefaults.standard.set(format.rawValue, forKey: "format") }
    }
    @Published var halfPrecision: Bool = UserDefaults.standard.bool(forKey: "half") {
        didSet { UserDefaults.standard.set(halfPrecision, forKey: "half"); executorCache = nil }
    }
    @Published var phase: Phase?
    @Published var startedAt: Date?
    @Published var inBackground = false
    @Published var results: [ResultItem] = []
    @Published var error: String?
    @Published var justFinished: ResultItem?

    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    let inbox: URL
    private var gate: RunGate?
    private var executorCache: (key: String, exec: GPUExecutor, graph: MDXGraph)?

    init() {
        inbox = FileManager.default.temporaryDirectory.appendingPathComponent("Songs", isDirectory: true)
        try? FileManager.default.createDirectory(at: inbox, withIntermediateDirectories: true)
        loadResults()
    }

    var isRunning: Bool { phase != nil }

    // MARK: song

    func pick(_ url: URL) async {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        do {
            let dest = inbox.appendingPathComponent(url.lastPathComponent)
            if dest.standardizedFileURL != url.standardizedFileURL {
                try? FileManager.default.removeItem(at: dest)
                try FileManager.default.copyItem(at: url, to: dest)
            }
            // a file sent with "Open in" lands in Documents/Inbox: don't leave it there
            if url.deletingLastPathComponent().lastPathComponent == "Inbox", url.path.hasPrefix(docs.path) {
                try? FileManager.default.removeItem(at: url)
            }
            try await use(dest, name: url.deletingPathExtension().lastPathComponent)
        } catch {
            self.error = error.localizedDescription
        }
    }

    func use(_ url: URL, name: String) async throws {
        let asset = AVURLAsset(url: url)
        guard try await !asset.loadTracks(withMediaType: .audio).isEmpty else { throw AudioIOError.noAudio }
        let seconds = try await asset.load(.duration).seconds
        song = PickedSong(url: url, name: name, seconds: seconds.isFinite ? seconds : 0)
    }

    /// A song from the Music library: bought (iTunes) or synced songs. Apple Music ones are copy-protected.
    /// Read straight from the library, so there's no re-encoding.
    func pick(library item: MPMediaItem) async {
        let title = item.title ?? "Song"
        guard !item.hasProtectedAsset, let url = item.assetURL else {
            error = item.isCloudItem && !item.hasProtectedAsset
                ? "“\(title)” isn't downloaded to this iPhone. Download it in the Music app, then try again."
                : "“\(title)” is copy-protected, so Unmix can't read it. Apple Music subscription songs are protected; songs you bought in the iTunes Store or synced from a computer work."
            return
        }
        do {
            let artist = item.artist.map { "\($0) – " } ?? ""
            try await use(url, name: artist + title)
        } catch {
            self.error = error.localizedDescription
        }
    }

    /// A stem of an earlier result becomes the song to separate (e.g. a vocal into de-reverb).
    func useStem(_ stem: ResultItem.Stem, of item: ResultItem) async {
        do {
            try await use(item.url(of: stem, in: docs), name: "\(item.song) (\(stem.name))")
        } catch {
            self.error = error.localizedDescription
        }
    }

    // MARK: separation

    func separate(with model: InstalledModel) {
        guard let song, !isRunning else { return }
        let gate = RunGate()
        gate.setActive(!inBackground)
        self.gate = gate
        phase = .reading
        startedAt = Date()
        UIApplication.shared.isIdleTimerDisabled = true
        let format = self.format
        let half = halfPrecision
        let cacheKey = "\(model.file)|\(half)"
        let cached = executorCache?.key == cacheKey ? executorCache : nil
        let docs = self.docs

        Task.detached(priority: .userInitiated) {
            do {
                let mix = try await AudioIO.load(song.url)
                await MainActor.run { self.phase = .preparing }
                let exec: GPUExecutor
                if let cached {
                    exec = cached.exec
                } else {
                    let graph = try MDXGraph.load(contentsOf: model.url)
                    guard graph.dimF == model.params.dimF else { throw ONNXError.unsupported("its size doesn't match UVR's settings") }
                    exec = try GPUExecutor(graph: graph, frames: model.params.dimT, half: half)
                    await MainActor.run { self.executorCache = (cacheKey, exec, graph) }
                }
                let sep = try MDXSeparator(params: model.params, executor: GuardedExecutor(exec, gate: gate))
                await MainActor.run { self.phase = .separating(0) }
                let t0 = Date()
                let result = try sep.separate(mix, progress: { p in
                    Task { @MainActor in if self.phase != nil { self.phase = .separating(p) } }
                }, shouldContinue: {
                    _ = gate.waitActive()
                    return !gate.isCancelled
                })
                let took = Date().timeIntervalSince(t0)
                await MainActor.run { self.phase = .saving }
                let item = try Self.save(result, song: song, model: model, format: format, took: took, docs: docs)
                await MainActor.run {
                    self.finish()
                    self.loadResults()
                    self.justFinished = item
                }
            } catch is CancelledError {
                await MainActor.run { self.finish() }
            } catch {
                await MainActor.run {
                    self.finish()
                    self.error = error.localizedDescription
                }
            }
        }
    }

    func cancel() {
        gate?.cancel()
    }

    private func finish() {
        phase = nil
        startedAt = nil
        gate = nil
        UIApplication.shared.isIdleTimerDisabled = false
    }

    func scenePhaseChanged(_ p: ScenePhase) {
        inBackground = p != .active
        gate?.setActive(p == .active)
    }

    nonisolated static func save(_ r: SeparationResult, song: PickedSong, model: InstalledModel,
                                 format: AudioIO.Format, took: Double, docs: URL) throws -> ResultItem {
        let fm = FileManager.default
        let base = safeName("\(song.name) – \(model.name)")
        var folderName = base
        var n = 2
        while fm.fileExists(atPath: docs.appendingPathComponent(folderName).path) {
            folderName = "\(base) \(n)"; n += 1
        }
        let folder = docs.appendingPathComponent(folderName, isDirectory: true)
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let (a, b) = model.stems
        var stems: [ResultItem.Stem] = []
        for (name, audio) in [(a, r.primary), (b, r.secondary)] {
            let file = safeName("\(song.name) (\(name))") + "." + format.fileExtension
            try AudioIO.write(audio, to: folder.appendingPathComponent(file), format: format)
            stems.append(.init(name: name, file: file))
        }
        // Vocals first, then the rest, whatever the model's own order.
        if stems[1].name == "Vocals" || stems[1].name == "Lead vocals" { stems.swapAt(0, 1) }
        let item = ResultItem(folder: folderName, song: song.name, model: model.name, stems: stems, date: Date(),
                              seconds: Double(r.primary.count) / StereoAudio.sampleRate, took: took)
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        try enc.encode(item).write(to: folder.appendingPathComponent(".unmix.json"))
        return item
    }

    nonisolated static func safeName(_ s: String) -> String {
        let bad = CharacterSet(charactersIn: "/\\:?*\"<>|")
        let cleaned = s.components(separatedBy: bad).joined(separator: "-").trimmingCharacters(in: .whitespaces)
        return String(cleaned.prefix(120))
    }

    // MARK: results

    func loadResults() {
        let fm = FileManager.default
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        let folders = (try? fm.contentsOfDirectory(at: docs, includingPropertiesForKeys: nil)) ?? []
        results = folders.compactMap { f in
            guard let d = try? Data(contentsOf: f.appendingPathComponent(".unmix.json")),
                  var item = try? dec.decode(ResultItem.self, from: d) else { return nil }
            item.folder = f.lastPathComponent      // renamed in Files: follow it
            item.stems = item.stems.filter { fm.fileExists(atPath: item.url(of: $0, in: docs).path) }
            return item.stems.isEmpty ? nil : item
        }.sorted { $0.date > $1.date }
    }

    func delete(_ item: ResultItem) {
        try? FileManager.default.removeItem(at: docs.appendingPathComponent(item.folder))
        loadResults()
    }

    /// Writes the stems mixed at the given volumes as a new file in the result's folder.
    func saveMix(_ item: ResultItem, volumes: [Float]) async throws -> URL {
        let docs = self.docs
        let format = self.format
        return try await Task.detached {
            var sum: StereoAudio?
            for (stem, v) in zip(item.stems, volumes) where v > 0 {
                let a = try await AudioIO.load(item.url(of: stem, in: docs))
                if sum == nil {
                    sum = StereoAudio(left: [Float](repeating: 0, count: a.count), right: [Float](repeating: 0, count: a.count))
                }
                let n = min(a.count, sum!.count)
                for i in 0..<n { sum!.left[i] += a.left[i] * v; sum!.right[i] += a.right[i] * v }
            }
            guard let sum else { throw AudioIOError.noAudio }
            let label = zip(item.stems, volumes).filter { $0.1 > 0 }
                .map { $0.1 >= 0.995 ? $0.0.name : "\($0.0.name) \(Int(($0.1 * 100).rounded()))%" }
                .joined(separator: " + ")
            let url = docs.appendingPathComponent(item.folder)
                .appendingPathComponent(AppModel.safeName("\(item.song) (\(label))") + "." + format.fileExtension)
            try AudioIO.write(sum, to: url, format: format)
            return url
        }.value
    }
}
