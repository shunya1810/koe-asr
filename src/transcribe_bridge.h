#pragma once
#include <stddef.h>
#include <stdint.h>

#include "transcript_format.h"
enum {
    KOE_ERR_ARGUMENT = -1,
    KOE_ERR_HANDLE = -2,
    KOE_ERR_BUSY = -3,
    KOE_ERR_ABI = -4,
    KOE_ERR_MODEL = -5,
    KOE_ERR_BACKEND = -6,
    KOE_ERR_BUFFER = -7,
    KOE_ERR_ALLOC = -8,
    KOE_ERR_INTERNAL = -9,
    KOE_ERR_NO_RESULT = -10,
    KOE_ERR_WAV = -11,
    KOE_ERR_FORMAT = -12,
    KOE_ERR_PRESSURE = -13
};
enum { KOE_BACKEND_METAL = 1, KOE_BACKEND_CPU = 2 };
enum { KOE_LANG_AUTO = 0, KOE_LANG_JA = 1 };
enum { KOE_TIME_NONE = 0, KOE_TIME_WORD = 1 };
enum { KOE_STYLE_VERBATIM = 0, KOE_STYLE_CLEAN = 1 };
enum {
    KOE_FORMAT_TXT = 0,
    KOE_FORMAT_JSON = 1,
    KOE_FORMAT_SRT = 2,
    KOE_FORMAT_VTT = 3,
    KOE_FORMAT_API_JSON = 4,
    KOE_FORMAT_API_VERBOSE = 5
};

/* UTF-8 path is not NUL-terminated. out_handle is a 1-element slice.
 * The model is loaded once, session reusable. Explicit backend checked. */
int32_t koe_engine_open(const uint8_t *path, size_t path_n, uint32_t backend, int32_t threads,
                        uint64_t *out_handle, size_t out_n);
int32_t koe_engine_close(uint64_t handle);
/* PCM: float32 mono 16 kHz. Long-form splitting performed by upstream.
 * After an incomplete run, only partial status (not success) is returned. */
int32_t koe_engine_run(uint64_t handle, const float *pcm, size_t pcm_n, uint32_t language,
                       uint32_t timestamps, uint32_t style);
asr::Transcript take_transcript(uint64_t id);
/* Copy an error message without NUL; negative size/errors if invalid. */
int64_t koe_engine_status_text(int32_t status, uint8_t *out, size_t out_n);
