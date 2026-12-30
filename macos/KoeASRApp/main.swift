import Cocoa
import Carbon
import AVFoundation
import ApplicationServices

let app = NSApplication.shared
let prefs = UserDefaults.standard
let delegate = Dictation()

final class Dictation: NSObject, NSApplicationDelegate, NSMenuDelegate {
    let status = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    let hud = HUD()
    let server = Server()
    var hotkey: EventHotKeyRef?
    var recording: Recording?
    var processing = false
    var last = ""
    var prompted = false
    var state = "準備中"
    var shortcut: String { prefs.bool(forKey: "control") ? "Control+Space" : "Option+Space" }

    func applicationDidFinishLaunching(_ notification: Notification) {
        prefs.register(defaults: ["paste": true, "restore": true, "clean": true])
        let menu = NSMenu()
        menu.autoenablesItems = false
        menu.delegate = self
        status.menu = menu
        update("準備中")
        var events = [kEventHotKeyPressed, kEventHotKeyReleased].map {
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32($0))
        }
        InstallEventHandler(GetApplicationEventTarget(), { _, event, _ in
            guard let event else { return OSStatus(eventNotHandledErr) }
            delegate.handleKey(GetEventKind(event) == UInt32(kEventHotKeyPressed))
            return noErr
        }, 2, &events, nil, nil)
        bind()
        hud.show("Koe ASR を起動中…", brief: false)
        Task { @MainActor in
            let ready = await server.ensure()
            if !processing && recording == nil { update(ready ? "待機中" : server.error) }
            hud.show(ready ? "Koe ASR 待機中 · メニューバー / " + shortcut : server.error, brief: true)
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        studio()
        return true
    }

    private var held = false
    private var waitingForRelease = false

    func handleKey(_ down: Bool) {
        guard held != down else { return }
        held = down
        if down {
            guard !processing else { return }
            waitingForRelease = recording == nil && prefs.bool(forKey: "hold")
            toggle()
        } else if waitingForRelease {
            waitingForRelease = false
            if recording != nil { stop() }
        }
    }

    func bind() {
        handleKey(false)
        if let hotkey { UnregisterEventHotKey(hotkey) }
        hotkey = nil
        let flags = prefs.bool(forKey: "control") ? controlKey : optionKey
        let id = EventHotKeyID(signature: 0x4B4F4541, id: 1)
        if RegisterEventHotKey(UInt32(kVK_Space), UInt32(flags), id,
                               GetApplicationEventTarget(), 0, &hotkey) != noErr {
            hud.show("ショートカットを登録できません", brief: true)
        }
    }

    func update(_ title: String) {
        state = title
        status.button?.image = waveform(recording != nil ? [12, 16, 12] : processing ? [4, 8, 4] : [6, 18, 12])
        status.button?.toolTip = "Koe ASR · " + title
        if let menu = status.menu, menu.numberOfItems > 1 {
            menu.item(at: 0)?.title = title + " · " + shortcut
            menu.item(at: 1)?.title = toggleTitle
        }
    }

    var toggleTitle: String {
        (recording == nil ? "音声入力を開始" : "音声入力を停止") +
            (prefs.bool(forKey: "control") ? "   ⌃Space" : "   ⌥Space")
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        func item(_ title: String, _ action: Selector?, _ key: String = "", in parent: NSMenu) -> NSMenuItem {
            let result = parent.addItem(withTitle: title, action: action, keyEquivalent: "")
            result.target = self
            result.isEnabled = action != nil
            if !key.isEmpty {
                result.representedObject = key
                result.state = prefs.bool(forKey: key) ? .on : .off
            }
            return result
        }
        _ = item(state + " · " + (hotkey == nil ? "登録失敗" : shortcut), nil, in: menu)
        item(toggleTitle, #selector(toggle), in: menu).isEnabled = !processing
        _ = item("スタジオ Web UI を開く", #selector(studio), in: menu)
        menu.addItem(.separator())
        func choice(_ title: String, _ key: String, _ first: String, _ second: String) {
            let sub = NSMenu()
            let parent = item(title, nil, in: menu)
            parent.submenu = sub
            parent.isEnabled = true
            for (index, text) in [first, second].enumerated() {
                let option = item(text, #selector(change), key, in: sub)
                option.tag = index
                option.state = prefs.bool(forKey: key) == (index == 1) ? .on : .off
            }
        }
        choice("言語", "auto", "日本語", "自動判定")
        _ = item("フィラー除去 (clean)", #selector(change), "clean", in: menu)
        _ = item("自動ペースト", #selector(change), "paste", in: menu)
        _ = item("クリップボードを元に戻す", #selector(change), "restore", in: menu)
        choice("ショートカット", "control", "Option + Space", "Control + Space")
        _ = item("押している間だけ録音", #selector(change), "hold", in: menu)
        menu.addItem(.separator())
        let snippet = last.isEmpty ? "" : " · " + last.prefix(20).replacingOccurrences(of: "\n", with: " ")
        item("直近の認識結果をコピー" + snippet, #selector(copyLast), in: menu).isEnabled = !last.isEmpty
        if state == server.error { _ = item("モデルの配置方法…", #selector(help), in: menu) }
        _ = item("モデルフォルダを開く", #selector(folder), in: menu)
        menu.addItem(.separator())
        _ = item("Koe ASR を終了", #selector(quit), in: menu)
    }

    @objc func change(_ sender: NSMenuItem) {
        guard let key = sender.representedObject as? String else { return }
        let value = ["auto", "control"].contains(key) ? sender.tag == 1 : !prefs.bool(forKey: key)
        prefs.set(value, forKey: key)
        if key == "control" { bind() }
        if key == "paste" && value { _ = trusted() }
    }

    @objc func folder() {
        try? FileManager.default.createDirectory(at: server.folder, withIntermediateDirectories: true)
        NSWorkspace.shared.open(server.folder)
    }

    @objc func help() {
        let alert = NSAlert()
        alert.messageText = server.error
        alert.informativeText = """
        リポジトリで ./scripts/setup.sh --download-models を実行し、
        cohere-transcribe-2.0-Q8_0.gguf を次の場所にコピーしてください。
        ~/Library/Application Support/koe-asr/models/
        配置済みの場合はポート 8732 を確認してください。
        """
        alert.addButton(withTitle: "モデルフォルダを開く")
        alert.addButton(withTitle: "閉じる")
        NSApp.activate(ignoringOtherApps: true)
        if alert.runModal() == .alertFirstButtonReturn { folder() }
    }

    @objc func studio() {
        Task { @MainActor in
            if await server.ensure() {
                NSWorkspace.shared.open(server.base)
                if recording == nil && !processing { update("待機中") }
            } else { help() }
        }
    }

    @objc func toggle() {
        if recording != nil { stop(); return }
        guard !processing else { return }
        let hold = waitingForRelease && held
        processing = true
        update("準備中")
        Task { @MainActor in
            guard await server.ensure() else {
                processing = false
                update(server.error)
                help()
                return
            }
            guard await AVCaptureDevice.requestAccess(for: .audio) else {
                feedback("システム設定でマイクを許可してください")
                return
            }
            if hold && !waitingForRelease {
                processing = false
                update("待機中")
                return
            }
            let take = Recording()
            do {
                try take.start(level: { [weak take] value in
                    if self.recording === take { self.hud.meter(value) }
                }, stop: { [weak take] in
                    if let take, self.recording === take { self.stop() }
                })
                recording = take
                processing = false
                update("録音中…")
                hud.show("録音中", recording: true)
            } catch { feedback("マイクを開始できません") }
        }
    }

    func stop() {
        guard let take = recording else { return }
        recording = nil
        processing = true
        update("変換中…")
        hud.show("変換中...")
        let audio = take.finish()
        guard audio.count >= 1280 else { feedback("録音が短すぎます"); return }
        Task { @MainActor in
            do {
                let text = try await server.transcribe(audio, auto: prefs.bool(forKey: "auto"),
                                                        clean: prefs.bool(forKey: "clean"))
                guard !text.isEmpty else { feedback("音声を認識できませんでした"); return }
                last = text
                paste()
            } catch { feedback("変換に失敗しました") }
        }
    }

    func feedback(_ text: String) {
        processing = false
        update("待機中")
        hud.show(text, brief: true)
    }

    func trusted() -> Bool {
        if AXIsProcessTrusted() { return true }
        if !prompted {
            prompted = true
            let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
            return AXIsProcessTrustedWithOptions([key: true] as CFDictionary)
        }
        return false
    }

    @objc func copyLast() {
        let board = NSPasteboard.general
        board.clearContents()
        board.setString(last, forType: .string)
    }

    func paste() {
        let board = NSPasteboard.general
        let enabled = prefs.bool(forKey: "paste")
        let allowed = enabled && trusted()
        let previous = allowed && prefs.bool(forKey: "restore") ? board.string(forType: .string) : nil
        copyLast()
        guard allowed, let down = CGEvent(keyboardEventSource: nil, virtualKey: 9, keyDown: true),
              let up = CGEvent(keyboardEventSource: nil, virtualKey: 9, keyDown: false) else {
            feedback(enabled ? "コピーしました（アクセシビリティ許可で自動入力）" : "コピーしました")
            return
        }
        let change = board.changeCount
        down.flags = .maskCommand
        up.flags = .maskCommand
        down.post(tap: .cghidEventTap)
        up.post(tap: .cghidEventTap)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
            if let previous, board.changeCount == change {
                board.clearContents()
                board.setString(previous, forType: .string)
            }
        }
        feedback("✓ 入力しました")
    }

    @objc func quit() { NSApp.terminate(nil) }
    func applicationWillTerminate(_ notification: Notification) {
        if let hotkey { UnregisterEventHotKey(hotkey) }
        _ = recording?.finish()
        server.quit()
    }
}

app.delegate = delegate
app.run()
