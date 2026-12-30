import Cocoa

final class Server {
    let base = URL(string: "http://127.0.0.1:8732")!
    let folder = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/koe-asr/models")
    private let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()
    private var child: Process?
    private var startup: Task<Bool, Never>?

    private var model: String? {
        var paths = [String]()
        if let path = ProcessInfo.processInfo.environment["KOE_ASR_MODEL"] {
            paths.append((path as NSString).expandingTildeInPath)
        }
        for dir in [folder, repo.appendingPathComponent("models")] {
            let name = "cohere-transcribe-2.0-Q8_0.gguf"
            paths.append(dir.appendingPathComponent(name).path)
        }
        return paths.first { FileManager.default.isReadableFile(atPath: $0) }
    }

    private func ping() async -> Bool {
        let request = URLRequest(url: base.appendingPathComponent("ping"), timeoutInterval: 1)
        guard let (data, _) = try? await URLSession.shared.data(for: request) else { return false }
        return data == Data("koe-asr-v1".utf8)
    }

    @MainActor func ensure() async -> Bool {
        if let startup { return await startup.value }
        let attempt = Task { @MainActor in
            if await ping() { return true }
            guard let model else { return false }
            if child?.isRunning != true {
                let process = Process()
                let embedded = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("koe-asr")
                process.executableURL = FileManager.default.isExecutableFile(atPath: embedded.path)
                    ? embedded : repo.appendingPathComponent("build/koe-asr")
                process.arguments = ["serve", "--port", "8732", "--model", model]
                do { try process.run() } catch { return false }
                child = process
            }
            for _ in 0..<80 {
                try? await Task.sleep(nanoseconds: 150_000_000)
                if await ping() { return true }
                if child?.isRunning != true { break }
            }
            return false
        }
        startup = attempt
        defer { startup = nil }
        return await attempt.value
    }

    var error: String { model == nil ? "モデル未配置" : "サーバーを起動できません" }

    func quit() {
        if let child, child.isRunning {
            child.terminate()
            // A long Metal decode may still be handling a request.
            for _ in 0..<40 {
                if !child.isRunning { return }
                Thread.sleep(forTimeInterval: 0.05)
            }
            if child.isRunning { kill(child.processIdentifier, SIGKILL) }
            child.waitUntilExit()
        }
    }

    func transcribe(_ audio: Data, auto: Bool, clean: Bool) async throws -> String {
        var request = URLRequest(url: base.appendingPathComponent("transcribe"), timeoutInterval: 180)
        request.httpMethod = "POST"
        request.httpBody = audio
        request.setValue(base.absoluteString, forHTTPHeaderField: "Origin")
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        request.setValue(auto ? "auto" : "ja", forHTTPHeaderField: "X-Language")
        request.setValue(clean ? "clean" : "verbatim", forHTTPHeaderField: "X-Style")
        request.setValue("off", forHTTPHeaderField: "X-Speakers")
        let (data, response) = try await URLSession.shared.data(for: request)
        struct Result: Decodable { let text: String }
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
        return try JSONDecoder().decode(Result.self, from: data).text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
