// arch/sortformer/ane_sortformer.h - CoreML ANE FP16 Sortformer engine (macOS arm64).
//
// INTERNAL to src/arch/sortformer/. Accelerates the repeated steady-state
// streaming chunks (Graph A PreEncode and Graph B 17-layer FastConformer +
// 18-layer Transformer + diarization head) on Apple's Neural Engine with full
// FP16 weights and zero Python at runtime.

#pragma once

#include "../parakeet/weights.h"
#include "weights.h"

#include <memory>
#include <string>
#include <vector>

namespace transcribe::sortformer {

class AneSortformer {
public:
    AneSortformer();
    ~AneSortformer();

    AneSortformer(const AneSortformer &)            = delete;
    AneSortformer & operator=(const AneSortformer &) = delete;

    bool init(const std::string &                      model_path,
              const SortformerHParams &                hp,
              const transcribe::parakeet::ParakeetHParams & chp,
              const transcribe::parakeet::ParakeetWeights & conformer,
              const SortformerWeights &                w);

    // Resets per-recording shape counters so unique boundary chunks never trigger compilation.
    void begin_recording();

    // Runs Graph A (PreEncode) on ANE for mel window [n_mels, M] (row-major [n_mels][M]).
    // Outputs [T_diar, enc_d_model] row-major in out_embs and sets T_diar_out.
    // Returns false when M is not eligible (e.g. first occurrence before steady-state)
    // or on any CoreML error, so the caller falls back cleanly to Metal.
    bool run_pre_encode(const transcribe::parakeet::ParakeetHParams & chp,
                        const transcribe::parakeet::ParakeetPreEncode & pe,
                        const float *                                 mel_window,
                        int                                           M,
                        std::vector<float> &                          out_embs,
                        int &                                         T_diar_out);

    // Runs Graph B (xscale + 17 FastConformer + enc_proj + 18 Transformer + head)
    // on ANE for concat_in [T_concat, enc_d_model] row-major.
    // Outputs [T_concat, max_speakers] row-major in out_preds.
    // Returns false when T_concat is not eligible or on any CoreML error.
    bool run_infer(const SortformerHParams &                     hp,
                   const transcribe::parakeet::ParakeetHParams & chp,
                   const transcribe::parakeet::ParakeetWeights & conformer,
                   const SortformerWeights &                     w,
                   const float *                                 concat_in,
                   int                                           T_concat,
                   std::vector<float> &                          out_preds);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace transcribe::sortformer
