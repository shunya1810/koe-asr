#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <event2/buffer.h>
#include <event2/event.h>
#include <event2/http.h>
#include <fstream>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <vector>

void respond(evhttp_request *req, int status, const char *type, const void *data, size_t size) {
    auto headers = evhttp_request_get_output_headers(req);
    evhttp_add_header(headers, "Content-Type", type);
    evhttp_add_header(headers, "Cache-Control", "no-store");
    evhttp_add_header(headers, "X-Content-Type-Options", "nosniff");
    evhttp_add_header(headers, "Connection", "close");
    evhttp_add_header(headers, "Referrer-Policy", "no-referrer");
    evhttp_add_header(headers, "Permissions-Policy", "microphone=(self), camera=(), geolocation=()");
    evhttp_add_header(headers, "Content-Security-Policy",
                      "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                      "media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri "
                      "'none'; form-action 'none'");
    evbuffer *body = evhttp_request_get_output_buffer(req);
    if (size && evbuffer_add(body, data, size) != 0) {
        evhttp_send_error(req, 500, nullptr);
        return;
    }
    evhttp_send_reply(req, status, nullptr, body);
}

void fail(evhttp_request *req, int status, const char *reason) {
    respond(req, status, "text/plain; charset=utf-8", reason, std::strlen(reason));
}

#include "audio_decode.h"
#include "engine.h"
#include <csignal>
#include <event2/keyvalq_struct.h>
#include <map>
#include <spawn.h>
#include <string_view>
extern char **environ;
using namespace std;
namespace {
using Http = evhttp_request;
string header(Http *req, const char *name) {
    string value;
    int count = 0;
    auto headers = evhttp_request_get_input_headers(req);
    for (auto h = headers->tqh_first; h; h = h->next.tqe_next) {
        if (!strcasecmp(h->key, name)) {
            if (++count > 1)
                throw invalid_argument("Duplicate header");
            value = h->value;
        }
    }
    return value;
}
void reply(Http *req, const string &data, const char *mime = "application/json") {
    respond(req, 200, mime, data.data(), data.size());
}
constexpr auto modelId = "cohere-transcribe-2.0";
using Fields = map<string, string_view>;
Fields parseForm(string type, string_view body) {
    const string prefix = "multipart/form-data; boundary=";
    if (type.compare(0, prefix.size(), prefix))
        throw invalid_argument("Expected multipart upload");
    string boundary = type.substr(prefix.size());
    if (boundary.size() > 2 && boundary.front() == '"' && boundary.back() == '"')
        boundary = boundary.substr(1, boundary.size() - 2);
    if (boundary.empty() || boundary.size() > 70)
        throw invalid_argument("Invalid boundary");
    string marker = "--" + boundary;
    Fields parts;
    size_t pos = 0;
    while (body.substr(pos, marker.size()) == marker) {
        pos += marker.size();
        if (body.substr(pos, 2) == "--")
            return parts;
        auto end = body.find("\r\n\r\n", pos);
        if (end == string::npos || end - pos > 8192 || parts.size() > 32)
            break;
        auto headers = body.substr(pos, end - pos);
        auto start = headers.find("; name=\"");
        if (start == string::npos)
            break;
        start += 8;
        auto quote = headers.find('"', start);
        if (quote == string::npos)
            break;
        string field(headers.substr(start, quote - start));
        pos = end + 4;
        auto next = body.find("\r\n" + marker, pos);
        if (next == string::npos || !parts.emplace(field, body.substr(pos, next - pos)).second)
            break;
        pos = next + 2;
    }
    throw invalid_argument("Malformed multipart data");
}
void apiRun(Engine &engine, Http *req, string_view body) {
    auto fields = parseForm(header(req, "Content-Type"), body);
    if (fields["file"].empty())
        throw invalid_argument("Expected file");
    if (fields["model"] != modelId && fields["model"] != "whisper-1")
        throw invalid_argument("Unknown model");
    Request opts;
    auto lang = fields["language"];
    if (lang.empty() || lang == "auto")
        opts.language = KOE_LANG_AUTO;
    else if (lang != "ja")
        throw invalid_argument("Unsupported language");
    auto format = fields["response_format"];
    if (format.empty() || format == "json" || format == "verbose_json")
        opts.format = format == "verbose_json" ? KOE_FORMAT_API_VERBOSE : KOE_FORMAT_API_JSON;
    else if (format == "text")
        opts.format = KOE_FORMAT_TXT;
    else if (format == "srt")
        opts.format = KOE_FORMAT_SRT;
    else if (format == "vtt")
        opts.format = KOE_FORMAT_VTT;
    else
        throw invalid_argument("Unsupported response_format");
    asr::TempDir temp;
    auto path = temp.path / "audio";
    ofstream stream(path, ios::binary);
    stream << fields["file"];
    stream.close();
    if (!stream)
        throw runtime_error("Upload failed");
    auto data = asr::decode(path);
    opts.timestamps = format == "verbose_json";
    auto output = engine.run(data.mono, opts);
    if (opts.format == KOE_FORMAT_API_JSON || opts.format == KOE_FORMAT_API_VERBOSE)
        reply(req, output);
    else
        reply(req, output, format == "vtt" ? "text/vtt; charset=utf-8" : "text/plain; charset=utf-8");
}
void route(Http *req, void *context) try {
    auto &engine = *static_cast<Engine *>(context);
    auto &o = engine.options;
    string authority = o.host + ":" + to_string(o.port);
    auto origin = header(req, "Origin");
    if (header(req, "Host") != authority || (!origin.empty() && origin != "http://" + authority))
        return fail(req, 403, "Forbidden");
    string path = evhttp_request_get_uri(req);
    bool get = evhttp_request_get_command(req) == EVHTTP_REQ_GET;
    if (get && path == "/ping")
        return reply(req, "koe-asr-v1", "text/plain");
    if (get && path == "/health") {
        string models = "[";
        if (fs::exists(o.root / "models"))
            for (auto &item : fs::directory_iterator(o.root / "models")) {
                auto name = item.path().filename().string();
                if (item.path().extension() != ".gguf" || !item.is_regular_file() ||
                    name.find_first_of("\"\\\r\n\t") != string::npos)
                    continue;
                if (models.size() > 1)
                    models += ',';
                models += '"' + name + '"';
            }
        return reply(req, R"({"chip":")" + chip() + R"(","ram_gb":)" + to_string(ram >> 30) +
                              R"(,"models":)" + models + R"(],"diarization":)" +
                              (fs::is_regular_file(o.speakers) ? "true" : "false") + R"(,"asr":)" +
                              (fs::is_regular_file(o.model) ? "true" : "false") + "}");
    }
    if (o.api && path.find("/v1/") == 0) {
        auto key = getenv("KOE_API_KEY");
        if (key && *key && header(req, "Authorization") != string("Bearer ") + key)
            return fail(req, 401, "Unauthorized");
        if (get && path == "/v1/models")
            return reply(
                req,
                R"({"object":"list","data":[{"id":"cohere-transcribe-2.0","object":"model","created":0,"owned_by":"local"}]})");
        if (get || path != "/v1/audio/transcriptions")
            return fail(req, 404, "Not found");
    } else if (get) {
        static const map<string, const char *> assets = {
            {"/", "text/html; charset=utf-8"}, {"/ui.css", "text/css"},
            {"/live.js", "text/javascript"}, {"/capture.js", "text/javascript"},
            {"/app.js", "text/javascript"},    {"/speakers.js", "text/javascript"},
            {"/mark.svg", "image/svg+xml"},    {"/example.wav", "audio/wav"}};
        if (!assets.count(path))
            return fail(req, 404, "Not found");
        auto resources = o.root.filename() == "Contents" ? o.root / "Resources" : o.root;
        ifstream f(resources / "web" / (path == "/" ? "index.html" : path.substr(1)), ios::binary);
        if (!f)
            return fail(req, 404, "Missing asset");
        return reply(req, string(istreambuf_iterator<char>(f), {}), assets.at(path));
    } else {
        if (path != "/transcribe")
            return fail(req, 404, "Not found");
        if (origin.empty() || header(req, "Content-Type") != "application/octet-stream")
            return fail(req, 403, "Forbidden");
    }
    auto body = evhttp_request_get_input_buffer(req);
    auto n = evbuffer_get_length(body);
    if (!n)
        return fail(req, 400, "Empty audio");
    auto bytes = evbuffer_pullup(body, -1);
    if (!bytes)
        throw bad_alloc();
    if (path != "/transcribe") {
        apiRun(engine, req, {reinterpret_cast<char *>(bytes), n});
        return;
    }
    if (n % 4 || n < 320 * 4)
        return fail(req, 400, "Invalid PCM");
    vector<float> pcm(n / 4);
    memcpy(pcm.data(), bytes, n);
    for (float x : pcm)
        if (!isfinite(x) || abs(x) > 1)
            return fail(req, 400, "Invalid PCM");
    Request opts;
    opts.format = KOE_FORMAT_JSON;
    opts.timestamps = true;
    opts.speakers = header(req, "X-Speakers") == "auto";
    opts.language = header(req, "X-Language") == "auto" ? KOE_LANG_AUTO : KOE_LANG_JA;
    opts.style = header(req, "X-Style") == "clean" ? KOE_STYLE_CLEAN : KOE_STYLE_VERBATIM;
    reply(req, engine.run(pcm, opts));
} catch (const invalid_argument &e) {
    fail(req, 400, e.what());
} catch (const exception &e) {
    fprintf(stderr, "%s\n", e.what());
    fail(req, 422, "Audio processing failed");
}
void stop(int, short, void *loop) { event_base_loopbreak(static_cast<event_base *>(loop)); }
} // namespace
void serve(Engine &engine) {
    auto &o = engine.options;
    o.api |= getenv("KOE_ENABLE_API") && string(getenv("KOE_ENABLE_API")) == "1";
    if (o.host == "0.0.0.0" || o.host.empty() ||
        o.host.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-") !=
            string::npos)
        throw invalid_argument("Invalid host");
    signal(SIGPIPE, SIG_IGN);
    unique_ptr<event_base, decltype(&event_base_free)> loop(event_base_new(), event_base_free);
    unique_ptr<evhttp, decltype(&evhttp_free)> http(evhttp_new(loop.get()), evhttp_free);
    if (!http || evhttp_bind_socket(http.get(), o.host.c_str(), o.port))
        throw runtime_error("Cannot bind host/port");
    evhttp_set_max_headers_size(http.get(), 16384);
    evhttp_set_max_body_size(http.get(), 16000LL * 7200 * 4);
    evhttp_set_allowed_methods(http.get(), EVHTTP_REQ_GET | EVHTTP_REQ_POST);
    evhttp_set_timeout(http.get(), 300);
    evhttp_set_gencb(http.get(), route, &engine);
    unique_ptr<event, decltype(&event_free)> term(evsignal_new(loop.get(), SIGTERM, stop, loop.get()),
                                                  event_free);
    unique_ptr<event, decltype(&event_free)> interrupt(
        evsignal_new(loop.get(), SIGINT, stop, loop.get()), event_free);
    event_add(term.get(), nullptr);
    event_add(interrupt.get(), nullptr);
    auto url = "http://" + o.host + ":" + to_string(o.port) + "/";
    fprintf(stderr, "%s\n", url.c_str());
    if (o.browser) {
        pid_t child;
        char cmd[] = "/usr/bin/open";
        char *args[] = {cmd, url.data(), nullptr};
        if (!posix_spawn(&child, cmd, nullptr, nullptr, args, environ))
            waitpid(child, nullptr, 0);
    }
    event_base_dispatch(loop.get());
}
