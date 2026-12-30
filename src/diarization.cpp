#include "diarization.h"
#include "memory_guard.h"
#include "transcribe_bridge.h"
#include <cstring>
#include <memory>
#include <transcribe.h>
#include <transcribe/diarize.h>
#include <transcribe/sortformer.h>

namespace koe {
namespace {
bool equal(const char *value, const char *expected) {
    return value && std::strcmp(value, expected) == 0;
}
} // namespace

int diarize(const char *path, bool cpu, const std::vector<float> &pcm, int threads,
            std::vector<Turn> &turns) {
    turns.clear();
    if (pcm.size() < 320 || pcm.size() > 16000ull * 7200)
        return KOE_ERR_ARGUMENT;
#ifdef KOE_MACOS_PRESSURE
    MemoryGuard guard;
    if (MemoryGuard::poll(&guard))
        return KOE_ERR_PRESSURE;
#endif
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend = cpu ? TRANSCRIBE_BACKEND_CPU : TRANSCRIBE_BACKEND_METAL;
    transcribe_model *raw = nullptr;
    auto status = transcribe_model_load_file(path, &mp, &raw);
    std::unique_ptr<transcribe_model, decltype(&transcribe_model_free)> model(raw,
                                                                              transcribe_model_free);
    if (status != TRANSCRIBE_OK || !model || !equal(transcribe_model_arch_string(raw), "sortformer") ||
        !equal(transcribe_model_meta_val_str(raw, "stt.variant"),
               "diar_streaming_sortformer_4spk-v2.1") ||
        !(transcribe_model_roles(raw) & TRANSCRIBE_ROLE_DIARIZE))
        return KOE_ERR_MODEL;
    const char *device = transcribe_model_backend(raw);
    if (!cpu && !equal(device, "MTL0") && !equal(device, "metal"))
        return KOE_ERR_BACKEND;

    transcribe_diarize_info info;
    transcribe_diarize_info_init(&info);
    if (transcribe_diarize_get_info(raw, &info) != TRANSCRIBE_OK || info.sample_rate != 16000 ||
        info.max_speakers != 4)
        return KOE_ERR_MODEL;

    transcribe_diarize_session_params sp;
    transcribe_diarize_session_params_init(&sp);
    sp.n_threads = threads;
    transcribe_diarize_session *session = nullptr;
    status = transcribe_diarize_session_init(raw, &sp, &session);
    std::unique_ptr<transcribe_diarize_session, decltype(&transcribe_diarize_session_free)> owner(
        session, transcribe_diarize_session_free);
    if (status != TRANSCRIBE_OK || !session)
        return KOE_ERR_INTERNAL;
#ifdef KOE_MACOS_PRESSURE
    transcribe_diarize_set_abort_callback(session, MemoryGuard::poll, &guard);
#endif
    transcribe_sortformer_diarize_ext extension;
    transcribe_sortformer_diarize_ext_init(&extension);
    extension.preset = TRANSCRIBE_SORTFORMER_PRESET_VERY_HIGH_LATENCY;
    transcribe_diarize_params params;
    transcribe_diarize_params_init(&params);
    params.family = &extension.ext;
    status = transcribe_diarize_run(session, pcm.data(), int(pcm.size()), &params);
#ifdef KOE_MACOS_PRESSURE
    if (guard.stopped)
        return KOE_ERR_PRESSURE;
#endif
    if (status != TRANSCRIBE_OK)
        return status;

    const int count = transcribe_diarize_n_segments(session);
    if (count < 0)
        return KOE_ERR_INTERNAL;
    turns.reserve(count);
    for (int i = 0; i < count; i++) {
        transcribe_speaker_segment segment;
        transcribe_speaker_segment_init(&segment);
        status = transcribe_diarize_get_segment(session, i, &segment);
        if (status != TRANSCRIBE_OK)
            return status;
        if (segment.speaker_id < 1 || segment.speaker_id > 4 || segment.t0_ms < 0 ||
            segment.t1_ms < segment.t0_ms)
            return KOE_ERR_INTERNAL;
        if (segment.t1_ms > segment.t0_ms)
            turns.push_back({segment.t0_ms, segment.t1_ms, segment.speaker_id});
    }
    return 0;
}
} // namespace koe
