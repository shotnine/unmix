import AVFoundation
import Combine

/// Plays a result's stems together, each with its own volume.
@MainActor
final class StemPlayer: ObservableObject {
    @Published private(set) var isPlaying = false
    @Published private(set) var position: Double = 0
    @Published private(set) var duration: Double = 0
    @Published var volumes: [Float] = [] {
        didSet { applyVolumes() }
    }
    @Published var muted: [Bool] = [] {
        didSet { applyVolumes() }
    }
    @Published private(set) var loadError: String?

    private let engine = AVAudioEngine()
    private var nodes: [AVAudioPlayerNode] = []
    private var files: [AVAudioFile] = []
    private var startFrame: AVAudioFramePosition = 0
    private var timer: AnyCancellable?
    private var sampleRate: Double = 44100

    func load(_ urls: [URL]) {
        stop()
        nodes.forEach { engine.detach($0) }
        nodes = []; files = []
        do {
            for url in urls {
                let file = try AVAudioFile(forReading: url)
                let node = AVAudioPlayerNode()
                engine.attach(node)
                engine.connect(node, to: engine.mainMixerNode, format: file.processingFormat)
                nodes.append(node)
                files.append(file)
                sampleRate = file.processingFormat.sampleRate
            }
            duration = Double(files.map { $0.length }.max() ?? 0) / sampleRate
            if volumes.count != nodes.count { volumes = Array(repeating: 1, count: nodes.count) }
            if muted.count != nodes.count { muted = Array(repeating: false, count: nodes.count) }
            applyVolumes()
            try AVAudioSession.sharedInstance().setCategory(.playback)
            try engine.start()
        } catch {
            loadError = error.localizedDescription
        }
    }

    private func applyVolumes() {
        for (i, n) in nodes.enumerated() where i < volumes.count && i < muted.count {
            n.volume = muted[i] ? 0 : volumes[i]
        }
    }

    func toggle() { isPlaying ? pause() : play() }

    func play() {
        guard !nodes.isEmpty else { return }
        if position >= duration - 0.05 { position = 0 }
        try? AVAudioSession.sharedInstance().setActive(true)
        if !engine.isRunning { try? engine.start() }
        startFrame = AVAudioFramePosition(position * sampleRate)
        for (node, file) in zip(nodes, files) {
            node.stop()
            guard startFrame < file.length else { continue }
            node.scheduleSegment(file, startingFrame: startFrame,
                                 frameCount: AVAudioFrameCount(file.length - startFrame), at: nil)
        }
        // start every node on the same render time
        let lead = AVAudioTime(hostTime: mach_absolute_time() + AVAudioTime.hostTime(forSeconds: 0.05))
        nodes.forEach { $0.play(at: lead) }
        isPlaying = true
        timer = Timer.publish(every: 0.1, on: .main, in: .common).autoconnect().sink { [weak self] _ in
            self?.tick()
        }
    }

    func pause() {
        tick()
        nodes.forEach { $0.stop() }
        isPlaying = false
        timer = nil
    }

    func stop() {
        nodes.forEach { $0.stop() }
        isPlaying = false
        timer = nil
    }

    func seek(to t: Double) {
        let wasPlaying = isPlaying
        if wasPlaying { nodes.forEach { $0.stop() } }
        position = max(0, min(t, duration))
        if wasPlaying { play() }
    }

    private func tick() {
        guard isPlaying, let node = nodes.first, let nt = node.lastRenderTime,
              let pt = node.playerTime(forNodeTime: nt) else { return }
        let t = Double(startFrame + pt.sampleTime) / sampleRate
        if t >= 0 { position = min(t, duration) }
        if t >= duration {
            stop()
            position = duration
        }
    }

    func shutdown() {
        stop()
        engine.stop()
    }
}
