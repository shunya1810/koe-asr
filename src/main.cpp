#include "audio_decode.h"
#include "diarization.h"
#include "engine.h"
#include <charconv>
#include <iostream>
#include <mach-o/dyld.h>
#include <stdexcept>

using namespace std;
static void check(int status) {
    if (!status)
        return;
    uint8_t buf[512]{};
    koe_engine_status_text(status, buf, sizeof(buf) - 1);
    throw runtime_error("Engine error " + to_string(status) + " " + reinterpret_cast<char *>(buf));
}
void Engine::open() {
    if (id)
        return;
    auto file = options.model.string();
    check(koe_engine_open(reinterpret_cast<const uint8_t *>(file.data()), file.size(),
                          options.cpu ? KOE_BACKEND_CPU : KOE_BACKEND_METAL, options.threads, &id, 1));
}
void Engine::close() {
    if (id)
        koe_engine_close(id);
    id = 0;
}
string Engine::run(const vector<float> &pcm, Request req) {
    vector<koe::Turn> turns;
    string extra;
    if (req.speakers) {
        if (!fs::is_regular_file(options.speakers))
            throw runtime_error("Missing Sortformer model");
        if (ram < (24ULL << 30))
            close();
        else
            open();
        auto start = chrono::steady_clock::now();
        int status = koe::diarize(options.speakers.c_str(), options.cpu, pcm, options.threads, turns);
        auto ms =
            chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now() - start).count();
        check(status);
        extra = R"(,"diarize_ms":)" + to_string(ms) + R"(,"speaker_turns":[)";
        for (auto &t : turns) {
            if (extra.back() != '[')
                extra += ',';
            extra += R"({"speaker":)" + to_string(t.speaker) + R"(,"start_ms":)" +
                     to_string(t.start_ms) + R"(,"end_ms":)" + to_string(t.end_ms) + "}";
        }
        extra += "]";
    }
    open();
    bool timed = req.format == KOE_FORMAT_JSON || req.timestamps || req.speakers ||
                 req.format == KOE_FORMAT_SRT || req.format == KOE_FORMAT_VTT;
    int status = koe_engine_run(id, pcm.data(), pcm.size(), req.language, timed, req.style);
    if (status == KOE_ERR_PRESSURE)
        close();
    check(status);
    auto transcript = take_transcript(id);
    if (transcript.language.empty() && req.language == KOE_LANG_JA)
        transcript.language = "ja";
    if (req.format == KOE_FORMAT_TXT && (req.timestamps || req.speakers) &&
        !transcript.segments.empty()) {
        string lines;
        for (const auto &row : transcript.segments) {
            if (req.timestamps)
                lines += "[" + to_string(row.start_ms) + " ms] ";
            if (auto speaker = koe::speaker_at(turns, row.start_ms, row.end_ms))
                lines += "Speaker " + to_string(speaker) + ": ";
            lines += row.text + "\\n";
        }
        return lines;
    }
    transcript.turns = std::move(turns);
    auto result = asr::render(transcript, static_cast<asr::Output>(req.format));
    if (req.format == KOE_FORMAT_JSON && req.speakers)
        result.insert(result.rfind('}'), extra);
    return result;
}
string chip() {
    char name[128]{};
    size_t n = sizeof name;
    return sysctlbyname("machdep.cpu.brand_string", name, &n, nullptr, 0) ? "Apple Silicon" : name;
}
static void doctor(const Options &o) {
    cout << chip() << " | " << (ram >> 30) << " GB | " << cores << " P-cores | macOS ";
    cout.flush();
    system("/usr/bin/sw_vers -productVersion");
    for (auto file : {fs::path("/usr/bin/afconvert"), o.root / "build/koe-asr", o.model, o.speakers})
        cout << file.string() << (fs::exists(file) ? " OK" : " missing") << '\n';
    if (fs::exists(o.root / "models"))
        for (auto &item : fs::directory_iterator(o.root / "models"))
            if (item.path().extension() == ".gguf" && item.is_regular_file())
                cout << item.path().filename().string() << '\n';
    cout << "Recommended: --backend metal --threads " << o.threads << " | "
         << (ram < (24ULL << 30) ? "serial" : "resident") << " diarization\n";
}
static int number(string s, int limit) {
    int n;
    auto end = s.data() + s.size();
    auto value = from_chars(s.data(), end, n);
    if (value.ec != errc{} || value.ptr != end || n < 1 || n > limit)
        throw invalid_argument("Invalid number: " + s);
    return n;
}
int main(int argc, char **argv) try {
    if (argc < 2 || string(argv[1]) == "--help") {
        cout << "koe-asr doctor\nkoe-asr serve [--host HOST] [--port PORT] [--api] [--open]\n"
                "koe-asr transcribe AUDIO... [--language ja|auto] [--style verbatim|clean] [--format "
                "txt|json|srt|vtt] [--timestamps] [--diarize] [--backend metal|cpu] [--warmup]\n"
                "Common: --threads 1..10 --model FILE --diarize-model FILE\n";
        return argc < 2 ? 2 : 0;
    }
    Engine engine;
    auto &o = engine.options;
    char exe[4096];
    uint32_t size = sizeof exe;
    if (_NSGetExecutablePath(exe, &size))
        throw runtime_error("Executable path too long");
    o.root = fs::canonical(exe).parent_path().parent_path();
    o.model = o.root / "models/cohere-transcribe-2.0-Q8_0.gguf";
    o.speakers = o.root / "models/diar_streaming_sortformer_4spk-v2.1-F16.gguf";
    string cmd = argv[1];
    if (cmd == "doctor" && argc == 2) {
        doctor(o);
        return 0;
    }
    bool server = cmd == "serve";
    if (!server && cmd != "transcribe")
        throw invalid_argument("Unknown command");
    Request req;
    vector<string> files;
    bool warm = false;
    for (int i = 2; i < argc; i++) {
        string key = argv[i];
        auto value = [&]() -> string {
            if (++i >= argc || string(argv[i]).find("--") == 0)
                throw invalid_argument("Missing value for " + key);
            return argv[i];
        };
        auto choice = [&](initializer_list<string> names) {
            auto s = value();
            int index = 0;
            for (auto &name : names) {
                if (name == s)
                    return index;
                ++index;
            }
            throw invalid_argument("Invalid " + key + ": " + s);
        };
        if (key == "--threads")
            o.threads = number(value(), 10);
        else if (key == "--model")
            o.model = value();
        else if (key == "--diarize-model")
            o.speakers = value();
        else if (server && key == "--host")
            o.host = value();
        else if (server && key == "--port")
            o.port = number(value(), 65535);
        else if (server && key == "--api")
            o.api = true;
        else if (server && key == "--open")
            o.browser = true;
        else if (server)
            throw invalid_argument("Invalid server option: " + key);
        else if (key == "--language")
            req.language = choice({"auto", "ja"});
        else if (key == "--style")
            req.style = choice({"verbatim", "clean"});
        else if (key == "--format")
            req.format = choice({"txt", "json", "srt", "vtt"});
        else if (key == "--backend")
            o.cpu = choice({"metal", "cpu"});
        else if (key == "--warmup")
            warm = true;
        else if (key == "--timestamps")
            req.timestamps = true;
        else if (key == "--diarize")
            req.speakers = true;
        else if (key[0] == '-')
            throw invalid_argument("Unknown option " + key);
        else
            files.push_back(key);
    }
    if (o.cpu)
        setenv("ASRB_ANE", "0", 1);
    if (files.size() > 1 && (req.format == KOE_FORMAT_SRT || req.format == KOE_FORMAT_VTT))
        throw invalid_argument("Use one audio file per subtitle output");
    if (server) {
        serve(engine);
        return 0;
    }
    if (files.empty())
        throw invalid_argument("Audio required");
    for (auto &path : files) {
        auto wav = asr::decode(path);
        if (warm) {
            engine.run(wav.mono, req);
            warm = false;
        }
        cout << engine.run(wav.mono, req);
    }
    return 0;
} catch (const invalid_argument &e) {
    cerr << e.what() << '\n';
    return 2;
} catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
}
