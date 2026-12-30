#include "transcribe_bridge.h"
#include "memory_guard.h"
#include "transcript_format.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <transcribe.h> // real upstream header; test fixture ONLY in explicit test target
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
using Row = asr::TimedText;
struct Result {
    bool valid = false;
    int32_t status = 0;
    double audio_seconds = 0;
    std::string full, language;
    std::vector<Row> segments, words;
    double run_ms = NAN, mel_ms = NAN, encode_ms = NAN, decode_ms = NAN;
};
class Engine {
  public:
    transcribe_model *model = nullptr;
    transcribe_session *session = nullptr;
    std::string backend;
    double open_ms = 0;
    Result result;
#ifdef KOE_MACOS_PRESSURE
    MemoryGuard guard;
#endif
    ~Engine() {
        if (session)
            transcribe_session_free(session);
        if (model)
            transcribe_model_free(model);
    }
    Engine() = default;
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;
};
std::mutex lock;
std::unique_ptr<Engine> engine;
uint64_t active_id = 0, next_id = 1;
bool ready = false;

bool equals(const char *p, const char *q) { return p && std::strcmp(p, q) == 0; }
std::string str(const char *p) { return p ? p : ""; }
bool layout(transcribe_abi_struct kind, size_t size, size_t alignment) {
    return transcribe_abi_struct_size(kind) == size && transcribe_abi_struct_align(kind) == alignment;
}
bool abi_ok() {
    if (!equals(transcribe_version(), TRANSCRIBE_VERSION))
        return false;
#define MATCH(kind, type) layout(kind, sizeof(type), alignof(type))
    return MATCH(TRANSCRIBE_ABI_MODEL_LOAD_PARAMS, transcribe_model_load_params) &&
           MATCH(TRANSCRIBE_ABI_SESSION_PARAMS, transcribe_session_params) &&
           MATCH(TRANSCRIBE_ABI_RUN_PARAMS, transcribe_run_params) &&
           MATCH(TRANSCRIBE_ABI_CAPABILITIES, transcribe_capabilities) &&
           MATCH(TRANSCRIBE_ABI_TIMINGS, transcribe_timings) &&
           MATCH(TRANSCRIBE_ABI_SEGMENT, transcribe_segment) &&
           MATCH(TRANSCRIBE_ABI_WORD, transcribe_word);
#undef MATCH
}
bool correct_model(const Engine &e) {
    // Converter emits the stt.variant key. Reject implicit default identity
    // rather than trusting an architecture alias shared by Nano.
    return equals(transcribe_model_arch_string(e.model), "cohere_v2") &&
           equals(transcribe_model_variant_string(e.model), "cohere-transcribe-2.0") &&
           equals(transcribe_model_meta_val_str(e.model, "stt.variant"), "cohere-transcribe-2.0");
}
Engine *get(uint64_t id) { return engine && id && id == active_id ? engine.get() : nullptr; }
bool has_partial(int32_t rc) {
    return rc == TRANSCRIBE_ERR_ABORTED || rc == TRANSCRIBE_ERR_OUTPUT_TRUNCATED ||
           rc == TRANSCRIBE_ERR_OUTPUT_REPETITION;
}
int64_t copy(const char *s, size_t n, uint8_t *out, size_t out_n) {
    if (n > size_t(INT64_MAX))
        return KOE_ERR_INTERNAL;
    if (out_n == 0)
        return int64_t(n); // length query (empty slice may be non-null)
    if (!out || out_n < n)
        return KOE_ERR_BUFFER;
    if (n)
        std::memcpy(out, s, n);
    return int64_t(n);
}
double measured(float value) { return std::isfinite(value) && value > 0 ? value : NAN; }
bool backend_matches(const Engine &e) {
    const char *name = transcribe_model_backend(e.model);
    // ggml returns a device name for the primary backend on Apple Silicon.
    if (e.backend == "metal")
        return equals(name, "metal") || equals(name, "MTL0");
    return equals(name, "cpu") || equals(name, "CPU");
}
const char *bridge_error(int32_t code) {
    switch (code) {
    case KOE_ERR_PRESSURE:
        return "system memory pressure or swap increase; close session";
    case KOE_ERR_ARGUMENT:
        return "invalid argument";
    case KOE_ERR_HANDLE:
        return "invalid or stale engine handle";
    case KOE_ERR_BUSY:
        return "only one model may be loaded";
    case KOE_ERR_ABI:
        return "upstream ABI version or layout mismatch";
    case KOE_ERR_MODEL:
        return "not the supported full-size cohere_v2 GGUF";
    case KOE_ERR_BACKEND:
        return "requested backend unavailable or fell back";
    case KOE_ERR_BUFFER:
        return "output buffer too small";
    case KOE_ERR_ALLOC:
        return "allocation failure";
    case KOE_ERR_INTERNAL:
        return "bridge internal failure";
    case KOE_ERR_NO_RESULT:
        return "no result or invalid result row";
    case KOE_ERR_WAV:
        return "invalid WAV or read error; expected PCM16 16 kHz mono";
    case KOE_ERR_FORMAT:
        return "cannot render transcript in requested format";
    default:
        return "unknown bridge status";
    }
}
} // namespace
int32_t koe_engine_open(const uint8_t *path, size_t path_n, uint32_t backend, int32_t threads,
                        uint64_t *out, size_t out_n) {
    if (out && out_n)
        *out = 0;
    if (!path || !path_n || path_n > 32768 || !out || out_n != 1 || threads < 0 || threads > 10 ||
        std::memchr(path, 0, path_n) || (backend != KOE_BACKEND_METAL && backend != KOE_BACKEND_CPU))
        return KOE_ERR_ARGUMENT;
    try {
        std::lock_guard<std::mutex> guard(lock);
        if (engine)
            return KOE_ERR_BUSY;
        if (!abi_ok())
            return KOE_ERR_ABI;
        if (!ready) {
            auto rc = transcribe_init_backends_default();
            if (rc != TRANSCRIBE_OK)
                return rc;
            ready = true;
        }
        const bool metal = backend == KOE_BACKEND_METAL;
        const auto requested = metal ? TRANSCRIBE_BACKEND_METAL : TRANSCRIBE_BACKEND_CPU;
        if (!transcribe_backend_available(requested))
            return KOE_ERR_BACKEND;
        auto started = Clock::now();
        auto candidate = std::make_unique<Engine>();
        auto file = std::string(reinterpret_cast<const char *>(path), path_n);

        transcribe_model_load_params mp;
        transcribe_model_load_params_init(&mp);
        mp.backend = requested;
        mp.metadata_only = true;
        auto rc = transcribe_model_load_file(file.c_str(), &mp, &candidate->model);
        if (rc != TRANSCRIBE_OK)
            return rc;
        if (!candidate->model || !correct_model(*candidate))
            return KOE_ERR_MODEL;
        transcribe_model_free(candidate->model);
        candidate->model = nullptr;
        // Validate metadata first; do not leave a second model resident.
        mp.metadata_only = false;
        rc = transcribe_model_load_file(file.c_str(), &mp, &candidate->model);
        if (rc != TRANSCRIBE_OK)
            return rc;
        if (!candidate->model || !correct_model(*candidate))
            return KOE_ERR_MODEL;
        candidate->backend = metal ? "metal" : "cpu";
        if (!backend_matches(*candidate))
            return KOE_ERR_BACKEND;

        transcribe_capabilities caps;
        transcribe_capabilities_init(&caps);
        rc = transcribe_model_get_capabilities(candidate->model, &caps);
        if (rc != TRANSCRIBE_OK)
            return rc;
        if (caps.native_sample_rate != 16000 || !caps.supports_language_detect ||
            caps.max_timestamp_kind < TRANSCRIBE_TIMESTAMPS_WORD ||
            !transcribe_model_supports(candidate->model, TRANSCRIBE_FEATURE_LONG_FORM) ||
            !transcribe_model_supports(candidate->model, TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE))
            return KOE_ERR_MODEL;

        transcribe_session_params sp;
        transcribe_session_params_init(&sp);
        sp.n_threads = threads;
        if (metal)
            sp.kv_type = TRANSCRIBE_KV_TYPE_F16;
        rc = transcribe_session_init(candidate->model, &sp, &candidate->session);
        if (rc != TRANSCRIBE_OK)
            return rc;
        if (!candidate->session)
            return KOE_ERR_INTERNAL;
        if (next_id == 0)
            return KOE_ERR_INTERNAL; // no stale-handle recycling
#ifdef KOE_MACOS_PRESSURE
        transcribe_set_abort_callback(candidate->session, MemoryGuard::poll, &candidate->guard);
#endif
        candidate->open_ms = ms(started);
        engine = std::move(candidate);
        active_id = next_id++;
        *out = active_id;
        return 0;
    } catch (const std::bad_alloc &) {
        return KOE_ERR_ALLOC;
    } catch (...) {
        return KOE_ERR_INTERNAL;
    }
}
int32_t koe_engine_close(uint64_t id) {
    try {
        std::lock_guard<std::mutex> guard(lock);
        if (!get(id))
            return KOE_ERR_HANDLE;
        engine.reset();
        active_id = 0;
        return 0;
    } catch (...) {
        return KOE_ERR_INTERNAL;
    }
}
static int32_t run_locked(Engine *e, const float *pcm, size_t n, uint32_t lang, uint32_t time,
                          uint32_t style) {
    try {
        e->result = Result{}; // failed runs don't expose old transcripts
        if (!pcm || n < 320 || n > size_t(16000) * 7200 || n > size_t(INT32_MAX) || lang > KOE_LANG_JA ||
            time > KOE_TIME_WORD || style > KOE_STYLE_CLEAN)
            return KOE_ERR_ARGUMENT;
        for (size_t i = 0; i < n; ++i)
            if (!std::isfinite(pcm[i]))
                return KOE_ERR_ARGUMENT;
        if (!backend_matches(*e))
            return KOE_ERR_BACKEND;

        transcribe_run_params p;
        transcribe_run_params_init(&p);
        p.task = TRANSCRIBE_TASK_TRANSCRIBE;
        p.language = lang == KOE_LANG_JA ? "ja" : nullptr;
        p.timestamps = time == KOE_TIME_WORD ? TRANSCRIBE_TIMESTAMPS_WORD : TRANSCRIBE_TIMESTAMPS_NONE;
        p.transcript_style = style == KOE_STYLE_CLEAN ? TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN
                                                      : TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM;
        transcribe_reset_timings(e->session);
        const auto started = Clock::now();
#ifdef KOE_MACOS_PRESSURE
        if (MemoryGuard::poll(&e->guard))
            return KOE_ERR_PRESSURE;
#endif
        const auto rc = transcribe_run(e->session, pcm, int(n), &p);
#ifdef KOE_MACOS_PRESSURE
        if (e->guard.stopped)
            return KOE_ERR_PRESSURE;
#endif
        Result r;
        r.run_ms = ms(started);
        if (!backend_matches(*e))
            return KOE_ERR_BACKEND;
        if (rc != TRANSCRIBE_OK && !has_partial(rc))
            return rc;
        r.full = str(transcribe_full_text(e->session));
        r.language = str(transcribe_detected_language(e->session));
        if (time == KOE_TIME_WORD) {
            const int ns = transcribe_n_segments(e->session);
            const int nw = transcribe_n_words(e->session);
            if (ns < 0 || nw < 0)
                return KOE_ERR_INTERNAL;
            // Row counts are checked before indexing. No invented time.
            for (int i = 0; i < ns; ++i) {
                transcribe_segment v;
                transcribe_segment_init(&v);
                auto s = transcribe_get_segment(e->session, i, &v);
                if (s != TRANSCRIBE_OK)
                    return s;
                if (v.t0_ms < 0 || v.t1_ms < v.t0_ms)
                    return KOE_ERR_INTERNAL;
                r.segments.push_back({v.t0_ms, v.t1_ms, str(v.text)});
            }
            for (int i = 0; i < nw; ++i) {
                transcribe_word v;
                transcribe_word_init(&v);
                auto s = transcribe_get_word(e->session, i, &v);
                if (s != TRANSCRIBE_OK)
                    return s;
                if (v.t0_ms < 0 || v.t1_ms < v.t0_ms)
                    return KOE_ERR_INTERNAL;
                r.words.push_back({v.t0_ms, v.t1_ms, str(v.text)});
            }
        }
        transcribe_timings t;
        transcribe_timings_init(&t);
        if (transcribe_get_timings(e->session, &t) == TRANSCRIBE_OK) {
            r.mel_ms = measured(t.mel_ms);
            r.encode_ms = measured(t.encode_ms);
            r.decode_ms = measured(t.decode_ms);
        }
        r.valid = true;
        r.status = rc;
        r.audio_seconds = double(n) / 16000;
        e->result = std::move(r);
        return rc;
    } catch (const std::bad_alloc &) {
        return KOE_ERR_ALLOC;
    } catch (...) {
        return KOE_ERR_INTERNAL;
    }
}
int32_t koe_engine_run(uint64_t id, const float *pcm, size_t n, uint32_t lang, uint32_t time,
                       uint32_t style) {
    try {
        std::lock_guard<std::mutex> guard(lock);
        auto *e = get(id);
        if (!e)
            return KOE_ERR_HANDLE;
        return run_locked(e, pcm, n, lang, time, style);
    } catch (...) {
        return KOE_ERR_INTERNAL;
    }
}
asr::Transcript take_transcript(uint64_t id) {
    std::lock_guard<std::mutex> guard(lock);
    auto *e = get(id);
    if (!e || !e->result.valid)
        throw std::runtime_error("Missing transcript");
    auto &r = e->result;
    r.valid = false;
    asr::Transcript value;
    value.text = std::move(r.full);
    value.language = std::move(r.language);
    value.backend = e->backend;
    value.audio_seconds = r.audio_seconds;
    value.status = r.status;
    value.segments = std::move(r.segments);
    value.words = std::move(r.words);
    value.timings = {e->open_ms, r.run_ms, r.mel_ms, r.encode_ms, r.decode_ms};
    return value;
}

int64_t koe_engine_status_text(int32_t code, uint8_t *out, size_t out_n) {
    try {
        const char *s = code < 0 ? bridge_error(code) : transcribe_status_string(code);
        if (!s)
            return KOE_ERR_INTERNAL;
        return copy(s, std::strlen(s), out, out_n);
    } catch (...) {
        return KOE_ERR_INTERNAL;
    }
}
