import Foundation
import UnmixCore

/// A model file on the phone.
struct InstalledModel: Identifiable, Hashable {
    var id: String { file }
    var file: String
    var name: String
    var params: MDXParams
    var catalog: CatalogModel?
    var url: URL

    var stems: (String, String) { catalog?.stems ?? params.stemNames }

    static func == (a: Self, b: Self) -> Bool { a.file == b.file }
    func hash(into h: inout Hasher) { h.combine(file) }
}

enum ModelError: LocalizedError {
    case unknown
    case damaged
    case notONNX

    var errorDescription: String? {
        switch self {
        case .unknown: return "Unmix doesn't know this model's settings. It can use the MDX-Net models UVR lists (.onnx files)."
        case .damaged: return "The download didn't finish properly. Try again."
        case .notONNX: return "Pick an MDX-Net model, a file ending in .onnx."
        }
    }
}

@MainActor
final class ModelStore: NSObject, ObservableObject {
    @Published private(set) var installed: [InstalledModel] = []
    /// file -> fraction downloaded
    @Published private(set) var downloading: [String: Double] = [:]
    @Published var error: String?

    let folder: URL
    private var session: URLSession!
    private var tasks: [Int: CatalogModel] = [:]

    override init() {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        folder = support.appendingPathComponent("Models", isDirectory: true)
        super.init()
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var excluded = folder
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? excluded.setResourceValues(values)
        session = URLSession(configuration: .default, delegate: self, delegateQueue: .main)
        refresh()
    }

    func refresh() {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        var list: [InstalledModel] = []
        let hashes = UserDefaults.standard.dictionary(forKey: "modelHashes") as? [String: String] ?? [:]
        var newHashes: [String: String] = [:]
        for url in files where url.pathExtension.lowercased() == "onnx" {
            let size = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            let key = "\(url.lastPathComponent):\(size)"
            let hash = hashes[key] ?? (try? MD5.uvrModelHash(of: url))
            guard let hash, let params = ModelTable.byHash[hash] else { continue }
            newHashes[key] = hash
            let cat = CatalogModel.all.first { $0.hash == hash }
            list.append(InstalledModel(file: url.lastPathComponent,
                                       name: cat?.name ?? url.deletingPathExtension().lastPathComponent,
                                       params: params, catalog: cat, url: url))
        }
        UserDefaults.standard.set(newHashes, forKey: "modelHashes")
        let order = CatalogModel.all.map(\.file)
        installed = list.sorted {
            (order.firstIndex(of: $0.file) ?? 99, $0.name) < (order.firstIndex(of: $1.file) ?? 99, $1.name)
        }
    }

    func isInstalled(_ m: CatalogModel) -> Bool { installed.contains { $0.file == m.file } }

    func download(_ m: CatalogModel) {
        guard downloading[m.file] == nil else { return }
        let task = session.downloadTask(with: m.url)
        tasks[task.taskIdentifier] = m
        downloading[m.file] = 0
        task.resume()
    }

    func cancel(_ m: CatalogModel) {
        session.getAllTasks { tasks in
            Task { @MainActor in
                for t in tasks where self.tasks[t.taskIdentifier]?.file == m.file { t.cancel() }
                self.downloading[m.file] = nil
            }
        }
    }

    func delete(_ m: InstalledModel) {
        try? FileManager.default.removeItem(at: m.url)
        refresh()
    }

    /// Copies a model file the user picked, if Unmix knows its settings.
    func importModel(from url: URL) throws {
        guard url.pathExtension.lowercased() == "onnx" else { throw ModelError.notONNX }
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let hash = try MD5.uvrModelHash(of: url)
        guard ModelTable.byHash[hash] != nil else { throw ModelError.unknown }
        let dest = folder.appendingPathComponent(url.lastPathComponent)
        try? FileManager.default.removeItem(at: dest)
        try FileManager.default.copyItem(at: url, to: dest)
        refresh()
    }

    fileprivate func finished(_ m: CatalogModel, file: URL?, error: Error?) {
        downloading[m.file] = nil
        if let error {
            if (error as NSError).code != NSURLErrorCancelled { self.error = error.localizedDescription }
            return
        }
        guard let file else { return }
        do {
            let hash = try MD5.uvrModelHash(of: file)
            guard hash == m.hash else { throw ModelError.damaged }
            let dest = folder.appendingPathComponent(m.file)
            try? FileManager.default.removeItem(at: dest)
            try FileManager.default.moveItem(at: file, to: dest)
            refresh()
        } catch {
            self.error = error.localizedDescription
        }
    }
}

extension ModelStore: URLSessionDownloadDelegate {
    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        // The file is removed when this returns: move it somewhere that lasts first.
        let keep = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".onnx")
        let moved = (try? FileManager.default.moveItem(at: location, to: keep)) != nil
        let status = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 200
        let id = downloadTask.taskIdentifier
        MainActor.assumeIsolated {
            guard let m = tasks.removeValue(forKey: id) else { return }
            if status != 200 {
                finished(m, file: nil, error: NSError(domain: "Unmix", code: status,
                                                      userInfo: [NSLocalizedDescriptionKey: "The download failed (HTTP \(status))."]))
            } else {
                finished(m, file: moved ? keep : nil, error: moved ? nil : ModelError.damaged)
            }
        }
    }

    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
                                totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        let id = downloadTask.taskIdentifier
        MainActor.assumeIsolated {
            guard let m = tasks[id] else { return }
            let total = totalBytesExpectedToWrite > 0 ? Double(totalBytesExpectedToWrite) : Double(m.bytes)
            downloading[m.file] = Double(totalBytesWritten) / total
        }
    }

    nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error else { return }
        let id = task.taskIdentifier
        MainActor.assumeIsolated {
            guard let m = tasks.removeValue(forKey: id) else { return }
            finished(m, file: nil, error: error)
        }
    }
}
