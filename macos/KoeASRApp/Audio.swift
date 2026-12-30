import AVFoundation

final class Recording {
    private let engine = AVAudioEngine()
    private let queue = DispatchQueue(label: "dev.koe.asr.audio")
    private var samples = Data()
    private var stopped = false
    private var deadline: DispatchWorkItem?
    private let limit = 120 * 16000 * MemoryLayout<Float>.size

    func start(level: @escaping (CGFloat) -> Void, stop: @escaping () -> Void) throws {
        let input = engine.inputNode
        let source = input.outputFormat(forBus: 0)
        guard source.sampleRate > 0, source.channelCount > 0,
              let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
              let converter = AVAudioConverter(from: source, to: format) else {
            throw CocoaError(.fileReadUnknown)
        }
        input.installTap(onBus: 0, bufferSize: 1024, format: source) { [weak self] buffer, _ in
            guard let self else { return }
            self.queue.sync {
                guard !self.stopped else { return }
                let size = ceil(Double(buffer.frameLength) * 16000 / source.sampleRate) + 64
                guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(size)) else { return }
                var supplied = false
                let status = converter.convert(to: output, error: nil) { _, flag in
                    if supplied {
                        flag.pointee = .noDataNow
                        return nil
                    }
                    supplied = true
                    flag.pointee = .haveData
                    return buffer
                }
                guard status != .error, let floats = output.floatChannelData?[0] else {
                    DispatchQueue.main.async(execute: stop)
                    return
                }
                var peak: Float = 0
                for i in 0..<Int(output.frameLength) {
                    floats[i] = min(1, max(-1, floats[i]))
                    peak = max(peak, abs(floats[i]))
                }
                let count = min(self.limit - self.samples.count, Int(output.frameLength) * 4)
                self.samples.append(UnsafeRawPointer(floats).assumingMemoryBound(to: UInt8.self), count: count)
                let full = self.samples.count == self.limit
                let value = CGFloat(peak)
                DispatchQueue.main.async {
                    level(value)
                    if full { stop() }
                }
            }
        }
        do { try engine.start() } catch {
            input.removeTap(onBus: 0)
            throw error
        }
        let work = DispatchWorkItem(block: stop)
        deadline = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 120, execute: work)
    }

    func finish() -> Data {
        deadline?.cancel()
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        return queue.sync {
            stopped = true
            return samples
        }
    }
}
