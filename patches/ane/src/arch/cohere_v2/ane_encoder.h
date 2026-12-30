// arch/cohere_v2/ane_encoder.h - CoreML ANE INT8 Conformer encoder (macOS arm64).
//
// INTERNAL to src/arch/cohere_v2/. Runs the 48 Conformer blocks + final norm +
// enc_dec_proj on Apple's Neural Engine via a zero-Python CoreML MLProgram
// compiled once from the loaded GGUF weights and cached on disk.

#pragma once

#include "weights.h"

#include <memory>
#include <string>
#include <vector>

namespace transcribe::cohere_v2 {

class AneEncoder {
public:
    AneEncoder();
    ~AneEncoder();

    AneEncoder(const AneEncoder &)            = delete;
    AneEncoder & operator=(const AneEncoder &) = delete;

    // Configures the ANE encoder for this model (lazy compilation per bucket;
    // does not allocate or compile anything during model load).
    bool init(const std::string & model_path, const HParams & hp, const Weights & w);

    // Returns true if T_full fits in a supported ANE bucket.
    bool supports_length(int T_full) const;

    // Runs all Conformer blocks + enc_final_norm + enc_dec_proj on ANE.
    //   pre_out: [d_model, T_full] channel-fastest float32 from PreEncode.
    //   enc_dec_out: resized to [dec_d_model * T_valid] (channel-fastest per frame).
    //   ctc_src_out: if want_heads, resized to [d_model * T_full] (output after ctc_layer).
    //   wbh_src_out: if want_heads, resized to [d_model * T_valid] (output after wbh_layer).
    // Returns false on any CoreML/ANE error so the caller can fall back to Metal.
    bool run(const Weights &      w,
             const HParams &      hp,
             const float *        pre_out,
             int                  T_full,
             int                  T_valid,
             bool                 want_heads,
             bool                 long_form,
             std::vector<float> & enc_dec_out,
             std::vector<float> & ctc_src_out,
             std::vector<float> & wbh_src_out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace transcribe::cohere_v2
