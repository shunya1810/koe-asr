import http.client
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "koe-asr"


def audio():
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", ""))
        wav.writeframes(bytes(48000 * 4))
    return data.getvalue()


class Commands(unittest.TestCase):
    def test_invalid(self):
        for args in ("serve --port 65536", "serve --threads 0", "serve --threads 11",
                     "transcribe --format xml", "transcribe --language en", "transcribe",
                     "transcribe --backend gpu", "serve --model", "transcribe --api"):
            with self.subTest(args=args):
                self.assertEqual(subprocess.run([CLI, *args.split()], capture_output=True).returncode, 2)

    def test_valid(self):
        result = subprocess.run([CLI, "transcribe", "missing.wav", "second.wav", "--language",
                                 "ja", "--style", "clean", "--format", "json", "--backend", "cpu",
                                 "--timestamps", "--diarize", "--warmup", "--threads", "10"],
                                capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"missing.wav", result.stderr)

    def test_doctor(self):
        self.assertIn(b"afconvert", subprocess.check_output([CLI, "doctor"], cwd="/tmp"))

    def test_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp, "stereo.wav")
            wav.write_bytes(audio())
            m4a = Path(tmp, "Voice Memo.m4a")
            subprocess.check_call(["afconvert", "-f", "m4af", "-d", "aac", wav, m4a])
            for path in (wav, m4a):
                subprocess.check_call([ROOT / "build/test_decode", path])


class Server(unittest.TestCase):
    def start(self, api=False):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        env = dict(os.environ, KOE_ENABLE_API="0", KOE_API_KEY="test")
        proc = subprocess.Popen([CLI, "serve", "--port", str(self.port), *(["--api"] if api else [])],
                                cwd="/tmp", env=env, stderr=subprocess.DEVNULL)
        self.addCleanup(proc.wait, 5)
        self.addCleanup(proc.terminate)
        for _ in range(100):
            self.assertIsNone(proc.poll())
            try:
                if self.request("/ping") == (200, b"koe-asr-v1"):
                    return
            except ConnectionRefusedError:
                pass
            time.sleep(.03)
        self.fail("Server startup failed")

    def request(self, path, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET" if body is None else "POST", path, body, headers or {})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_browser(self):
        self.start()
        for path in ["/", "/ui.css", "/app.js", "/speakers.js", "/mark.svg"]:
            self.assertEqual(self.request(path)[0], 200)
        self.assertIn("models", json.loads(self.request("/health")[1]))
        self.assertEqual(self.request("/v1/models")[0], 404)
        self.assertEqual(self.request("/", {"Host": "evil.test"})[0], 403)
        self.assertEqual(self.request("/", {"Origin": "https://evil.test"})[0], 403)
        self.assertEqual(self.request("/transcribe", {"Content-Type": "application/octet-stream"}, b"x")[0], 403)
        self.assertEqual(self.request("/../sources.json")[0], 404)

    def test_live(self):
        self.start()
        self.assertIn("リアルタイム", self.request("/")[1].decode())
        for path in ("/live.js", "/capture.js"):
            self.assertEqual(self.request(path)[0], 200)
        headers = {"Origin": f"http://127.0.0.1:{self.port}", "Content-Type": "application/octet-stream"}
        for _ in range(2):
            self.assertEqual(self.request("/transcribe", headers, b"x")[0], 400)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for Web Audio tests")
    def test_live_queue(self):
        subprocess.run(["node", ROOT / "tests/live.js"], check=True)

    def test_api(self):
        self.start(True)
        self.assertEqual(self.request("/v1/models")[0], 401)
        headers = {"Authorization": "Bearer test"}
        self.assertEqual(json.loads(self.request("/v1/models", headers)[1])["object"], "list")
        path = "/v1/audio/transcriptions"
        self.assertEqual(self.request(path, {}, b"invalid")[0], 401)
        self.assertEqual(self.request(path, headers, b"invalid")[0], 400)
        headers["Content-Type"] = "multipart/form-data; boundary=a"
        self.assertEqual(self.request(path, headers, b"--a--")[0], 400)


if __name__ == "__main__":
    unittest.main()
