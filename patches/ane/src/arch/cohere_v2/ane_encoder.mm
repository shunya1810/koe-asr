// arch/cohere_v2/ane_encoder.mm - CoreML ANE INT8 Conformer encoder for Apple Silicon.
//
// Builds 3 CoreML MLProgram stages (layers 0..ctc_layer, ctc_layer+1..wbh_layer,
// wbh_layer+1..enc_n_layers-1 + final_norm + enc_dec_proj) directly from the
// loaded GGUF weights with per-output-channel symmetric INT8 linear weights
// (constexpr_affine_dequantize) and folded BatchNorm / Macaron 0.5 scaling.
// Zero Python at runtime; compiled .mlmodelc directories are cached under
// <model_dir>/.ane_cache/ and reused across runs.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "ane_encoder.h"
#include "encoder.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-log.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <unistd.h>
#include <vector>

namespace transcribe::cohere_v2 {

namespace {

namespace fs = std::filesystem;
using Half   = _Float16;
using Shape  = std::vector<int>;

static constexpr char kAneTag[]       = "cohere_v2.ane";
static constexpr char kCacheVersion[] = "v3";

static constexpr std::array<int, 3> kBuckets = { 160, 384, 448 };

int pick_bucket(int T_full, bool long_form) {
    if (T_full <= 0 || T_full > kBuckets.back()) {
        return 0;
    }
    if (long_form) {
        return kBuckets.back();
    }
    for (int b : kBuckets) {
        if (T_full <= b) {
            return b;
        }
    }
    return 0;
}

void require(bool ok, const char * msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

void check_ml(id obj, NSError * err, const char * what) {
    if (!obj) {
        std::string msg = what;
        if (err) {
            msg += ": ";
            msg += err.localizedDescription.UTF8String;
        }
        throw std::runtime_error(msg);
    }
}

// ---------------------------------------------------------------------------
// Minimal protobuf wire encoder + MILBlob v2 writer
// ---------------------------------------------------------------------------

std::string varint(uint64_t v) {
    std::string r;
    while (v >= 128) {
        r.push_back(static_cast<char>((v & 127) | 128));
        v >>= 7;
    }
    r.push_back(static_cast<char>(v));
    return r;
}

std::string pb_num(int field, uint64_t n) {
    return varint(static_cast<uint64_t>(field) << 3) + varint(n);
}

std::string pb_bytes(int field, const std::string & data) {
    return varint((static_cast<uint64_t>(field) << 3) | 2) + varint(data.size()) + data;
}

std::string pb_entry(int field, const std::string & key, const std::string & val) {
    return pb_bytes(field, pb_bytes(1, key) + pb_bytes(2, val));
}

enum MilType : int {
    kMilBool   = 1,
    kMilString = 2,
    kMilHalf   = 10,
    kMilInt8   = 21,
    kMilInt32  = 23,
};

enum BlobDataType : uint32_t {
    kBlobFloat16 = 1,
    kBlobInt8    = 4,
};

std::string mil_tensor_type(int type, const Shape & dims) {
    std::string b = pb_num(1, type) + pb_num(2, dims.size());
    for (int d : dims) {
        b += pb_bytes(3, pb_bytes(1, pb_num(1, d)));
    }
    return pb_bytes(1, b);
}

std::string mil_named(const std::string & name, int type, const Shape & dims) {
    return pb_bytes(1, name) + pb_bytes(2, mil_tensor_type(type, dims));
}

std::string ml_feature_f16(const std::string & name, const Shape & dims) {
    std::string a;
    for (int d : dims) {
        a += pb_num(1, d);
    }
    // ArrayFeatureType::FLOAT16 = 65552
    return pb_bytes(1, name) + pb_bytes(3, pb_bytes(5, a + pb_num(2, 65552)));
}

struct BlobWriter {
    std::ofstream file;
    uint32_t      count = 0;

    explicit BlobWriter(const fs::path & path) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(path, std::ios::binary);
        file.seekp(64);
    }

    uint64_t add_raw(BlobDataType dtype, const void * data, size_t nbytes) {
        uint64_t pos = (static_cast<uint64_t>(file.tellp()) + 63ULL) & ~63ULL;
        uint32_t hdr[16] = {};
        hdr[0]           = 0xdeadbeefU;
        hdr[1]           = static_cast<uint32_t>(dtype);
        uint64_t sz64    = nbytes;
        uint64_t off64   = pos + 64ULL;
        std::memcpy(&hdr[2], &sz64, sizeof(uint64_t));
        std::memcpy(&hdr[4], &off64, sizeof(uint64_t));
        file.seekp(static_cast<std::streamoff>(pos));
        file.write(reinterpret_cast<const char *>(hdr), 64);
        file.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(nbytes));
        ++count;
        return pos;
    }

    uint64_t add_f16(const std::vector<Half> & v) {
        return add_raw(kBlobFloat16, v.data(), v.size() * sizeof(Half));
    }

    uint64_t add_i8(const std::vector<int8_t> & v) {
        return add_raw(kBlobInt8, v.data(), v.size());
    }

    void finish() {
        uint32_t hdr[16] = {};
        hdr[0]           = count;
        hdr[1]           = 2;  // MILBlob v2
        file.seekp(0);
        file.write(reinterpret_cast<const char *>(hdr), 64);
        file.close();
    }
};

// ---------------------------------------------------------------------------
// GGUF tensor extraction & INT8 quantization helpers
// ---------------------------------------------------------------------------

void read_tensor_f32(const ggml_tensor * t, std::vector<float> & out) {
    require(t != nullptr, "null ggml tensor");
    const int64_t n = ggml_nelements(t);
    out.resize(static_cast<size_t>(n));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(const_cast<ggml_tensor *>(t), out.data(), 0, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(const_cast<ggml_tensor *>(t), raw.data(), 0, raw.size());
    const auto * traits = ggml_get_type_traits(t->type);
    require(traits != nullptr && traits->to_float != nullptr, "unsupported tensor type for ANE dequant");
    traits->to_float(raw.data(), out.data(), n);
}

void read_concat_f32(std::initializer_list<const ggml_tensor *> parts, std::vector<float> & out) {
    out.clear();
    std::vector<float> tmp;
    for (const ggml_tensor * t : parts) {
        read_tensor_f32(t, tmp);
        out.insert(out.end(), tmp.begin(), tmp.end());
    }
}

void quantize_rowwise_i8(const std::vector<float> & w,
                         int                        O,
                         int                        I,
                         float                      mul_scale,
                         std::vector<int8_t> &      q_out,
                         std::vector<Half> &        s_out,
                         std::vector<int8_t> &      zp_out) {
    require(static_cast<size_t>(O) * static_cast<size_t>(I) == w.size(), "weight shape mismatch");
    q_out.resize(w.size());
    s_out.resize(static_cast<size_t>(O));
    zp_out.assign(static_cast<size_t>(O), 0);
    for (int o = 0; o < O; ++o) {
        const float * row     = w.data() + static_cast<size_t>(o) * I;
        float         max_abs = 0.0f;
        for (int i = 0; i < I; ++i) {
            const float a = std::fabs(row[i] * mul_scale);
            if (a > max_abs) {
                max_abs = a;
            }
        }
        float sc   = max_abs > 0.0f ? (max_abs / 127.0f) : 1.0f;
        Half  sc_h = Half(sc);
        float sc_f = static_cast<float>(sc_h);
        if (sc_f <= 0.0f) {
            sc_h = Half(6.103515625e-5f);
            sc_f = static_cast<float>(sc_h);
        }
        s_out[o]         = sc_h;
        const float inv  = mul_scale / sc_f;
        int8_t *    qrow = q_out.data() + static_cast<size_t>(o) * I;
        for (int i = 0; i < I; ++i) {
            int q = static_cast<int>(std::lrintf(row[i] * inv));
            q     = std::clamp(q, -127, 127);
            qrow[i] = static_cast<int8_t>(q);
        }
    }
}

std::vector<Half> to_f16(const std::vector<float> & v, float mul_scale = 1.0f) {
    std::vector<Half> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        float x = v[i] * mul_scale;
        x       = std::clamp(x, -65504.0f, 65504.0f);
        out[i]  = Half(x);
    }
    return out;
}

uint64_t fnv1a_update(uint64_t h, const void * data, size_t n) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::string compute_model_hash(const std::string & model_path, const HParams & hp, const Weights & w) {
    uint64_t h = 14695981039346656037ULL;
    std::error_code ec;
    const auto fname = fs::path(model_path).filename().string();
    h = fnv1a_update(h, fname.data(), fname.size());
    const uint64_t fsz = fs::file_size(model_path, ec);
    h = fnv1a_update(h, &fsz, sizeof(fsz));
    h = fnv1a_update(h, &hp.enc_n_layers, sizeof(hp.enc_n_layers));
    h = fnv1a_update(h, &hp.enc_d_model, sizeof(hp.enc_d_model));
    h = fnv1a_update(h, &hp.enc_d_ff, sizeof(hp.enc_d_ff));
    h = fnv1a_update(h, &hp.ctc_layer, sizeof(hp.ctc_layer));
    h = fnv1a_update(h, &hp.wbh_layer, sizeof(hp.wbh_layer));
    // Sample first block + final norm metadata/bytes so re-quantized files get distinct hashes.
    if (!w.blocks.empty() && w.blocks[0].norm_ff1_w != nullptr) {
        const int ty = static_cast<int>(w.blocks[0].ff1_gate_w->type);
        h = fnv1a_update(h, &ty, sizeof(ty));
        std::vector<float> sample;
        read_tensor_f32(w.blocks[0].norm_ff1_w, sample);
        h = fnv1a_update(h, sample.data(), std::min<size_t>(sample.size(), 64) * sizeof(float));
    }
    if (w.enc_final_norm != nullptr) {
        std::vector<float> sample;
        read_tensor_f32(w.enc_final_norm, sample);
        h = fnv1a_update(h, sample.data(), std::min<size_t>(sample.size(), 64) * sizeof(float));
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// CoreML MLProgram Stage Builder (Conformer blocks l_begin..l_end inclusive)
// ---------------------------------------------------------------------------

struct StageBuilder {
    const Weights & w;
    const HParams & hp;
    BlobWriter      blob;
    int             T;
    int             l_begin;
    int             l_end;
    bool            final_proj;
    bool            use_fp16;
    float           rms_eps;
    int             serial = 0;
    std::string     block;

    // Shared constant names
    std::string c_true;
    std::string c_false;
    std::string c_str_same;
    std::string c_i_0;
    std::string c_i_1;
    std::string c_i_2;
    std::string c_i_3;
    std::string c_v_1_1;
    std::string c_v_0_0_0_0;
    std::string c_v_axis1;
    std::string c_v_perm_0132;
    std::string c_i_groups_d;
    std::string c_h_neg1;
    std::string c_h_one;
    std::string c_h_kq_scale;
    std::string c_h_min_norm;
    std::string c_h_rms_eps;
    std::string c_cos;
    std::string c_sin;

    StageBuilder(const Weights &  weights,
                 const HParams &  hparams,
                 const fs::path & blob_path,
                 int              seq_len,
                 int              first_layer,
                 int              last_layer,
                 bool             do_final_proj,
                 bool             fp16_weights)
        : w(weights),
          hp(hparams),
          blob(blob_path),
          T(seq_len),
          l_begin(first_layer),
          l_end(last_layer),
          final_proj(do_final_proj),
          use_fp16(fp16_weights),
          rms_eps(6.103515625e-5f) {
        block = pb_bytes(2, "y");
    }

    std::string next_name(const char * pfx = "v") {
        return std::string(pfx) + std::to_string(++serial);
    }

    static std::string arg_var(const std::string & name) {
        return pb_bytes(1, pb_bytes(1, name));
    }

    std::string val_imm(int type, const Shape & dims, const std::string & tensor_val) {
        return pb_bytes(2, mil_tensor_type(type, dims)) + pb_bytes(3, pb_bytes(1, tensor_val));
    }

    std::string val_blob(int type, const Shape & dims, uint64_t offset) {
        return pb_bytes(2, mil_tensor_type(type, dims)) +
               pb_bytes(5, pb_bytes(1, "@model_path/weights/weight.bin") + pb_num(2, offset));
    }

    std::string add_const(int type, const Shape & dims, const std::string & val_proto) {
        std::string nm = next_name("c");
        block += pb_bytes(3, pb_bytes(1, "const") + pb_bytes(3, mil_named(nm, type, dims)) +
                                 pb_entry(5, "val", val_proto));
        return nm;
    }

    std::string const_bool(bool v) {
        std::string b(1, v ? '\x01' : '\x00');
        return add_const(kMilBool, {}, val_imm(kMilBool, {}, pb_bytes(3, pb_bytes(1, b))));
    }

    std::string const_str(const std::string & s) {
        return add_const(kMilString, {}, val_imm(kMilString, {}, pb_bytes(4, pb_bytes(1, s))));
    }

    std::string const_i32_scalar(int v) {
        return add_const(kMilInt32, {}, val_imm(kMilInt32, {}, pb_bytes(2, pb_bytes(1, varint(static_cast<uint64_t>(v))))));
    }

    std::string const_i32_vec(const Shape & vals) {
        std::string data;
        for (int x : vals) {
            data += varint(static_cast<uint64_t>(x));
        }
        return add_const(kMilInt32, { static_cast<int>(vals.size()) },
                         val_imm(kMilInt32, { static_cast<int>(vals.size()) }, pb_bytes(2, pb_bytes(1, data))));
    }

    std::string const_f16_scalar(float v) {
        Half h = Half(v);
        std::string raw(reinterpret_cast<const char *>(&h), 2);
        return add_const(kMilHalf, {}, val_imm(kMilHalf, {}, pb_bytes(7, pb_bytes(1, raw))));
    }

    std::string const_f16_blob(const Shape & dims, const std::vector<Half> & data) {
        uint64_t off = blob.add_f16(data);
        return add_const(kMilHalf, dims, val_blob(kMilHalf, dims, off));
    }

    std::string const_i8_dequant(const Shape &               dims,
                                 const std::vector<int8_t> & q,
                                 const std::vector<Half> &   sc,
                                 const std::vector<int8_t> & zp) {
        uint64_t off_q  = blob.add_i8(q);
        uint64_t off_s  = blob.add_f16(sc);
        uint64_t off_zp = blob.add_i8(zp);
        const int O     = dims[0];
        std::string nm  = next_name("w");
        std::string op  = pb_bytes(1, "constexpr_affine_dequantize")
                        + pb_bytes(3, mil_named(nm, kMilHalf, dims))
                        + pb_entry(5, "quantized_data", val_blob(kMilInt8, dims, off_q))
                        + pb_entry(5, "zero_point", val_blob(kMilInt8, { O }, off_zp))
                        + pb_entry(5, "scale", val_blob(kMilHalf, { O }, off_s))
                        + pb_entry(5, "axis", val_imm(kMilInt32, {}, pb_bytes(2, pb_bytes(1, varint(0)))));
        block += pb_bytes(3, op);
        return nm;
    }

    using Inputs = std::initializer_list<std::pair<const char *, std::string>>;

    std::string emit_op(const char * kind, Inputs inputs, const Shape & out_dims, const std::string & forced_name = "") {
        std::string nm   = forced_name.empty() ? next_name("v") : forced_name;
        std::string body = pb_bytes(1, kind);
        for (const auto & kv : inputs) {
            body += pb_entry(2, kv.first, arg_var(kv.second));
        }
        body += pb_bytes(3, mil_named(nm, kMilHalf, out_dims));
        block += pb_bytes(3, body);
        return nm;
    }

    std::vector<std::string> emit_split(const std::string & x, int N, int C_part, int n_splits) {
        std::vector<std::string> outs;
        outs.reserve(static_cast<size_t>(n_splits));
        for (int j = 0; j < n_splits; ++j) {
            outs.push_back(next_name("sp"));
        }
        const std::string & c_ns = (n_splits == 2) ? c_i_2 : c_i_3;
        std::string body = pb_bytes(1, "split")
                         + pb_entry(2, "x", arg_var(x))
                         + pb_entry(2, "axis", arg_var(c_i_1))
                         + pb_entry(2, "num_splits", arg_var(c_ns));
        for (int j = 0; j < n_splits; ++j) {
            body += pb_bytes(3, mil_named(outs[j], kMilHalf, { N, C_part, 1, T }));
        }
        block += pb_bytes(3, body);
        return outs;
    }

    std::string emit_concat2(const std::string & a, const std::string & b, const Shape & out_dims) {
        std::string nm   = next_name("cat");
        std::string list = pb_bytes(1, pb_bytes(1, a)) + pb_bytes(1, pb_bytes(1, b));
        std::string body = pb_bytes(1, "concat")
                         + pb_entry(2, "values", list)
                         + pb_entry(2, "axis", arg_var(c_i_1))
                         + pb_entry(2, "interleave", arg_var(c_false))
                         + pb_bytes(3, mil_named(nm, kMilHalf, out_dims));
        block += pb_bytes(3, body);
        return nm;
    }

    std::string emit_reshape(const std::string & x, const Shape & target) {
        return emit_op("reshape", { { "x", x }, { "shape", const_i32_vec(target) } }, target);
    }

    std::string emit_rms(const std::string & x, const ggml_tensor * norm_w, int N, int C) {
        std::vector<float> wf;
        read_tensor_f32(norm_w, wf);
        std::string cw = const_f16_blob({ 1, C, 1, 1 }, to_f16(wf));
        const Shape s  = { N, C, 1, T };
        const Shape r  = { N, 1, 1, T };
        // Scale-invariant FP16 RMSNorm with 1/mx computed on the reduced [N, 1, 1, T]
        // tensor (C times fewer divisions) and combined scale = (1/mx) * rsqrt(mean(xn^2)).
        std::string ax  = emit_op("abs", { { "x", x } }, s);
        std::string mx  = emit_op("reduce_max", { { "x", ax }, { "axes", c_v_axis1 }, { "keep_dims", c_true } }, r);
        mx              = emit_op("maximum", { { "x", mx }, { "y", c_h_min_norm } }, r);
        std::string imx = emit_op("real_div", { { "x", c_h_one }, { "y", mx } }, r);
        std::string xn  = emit_op("mul", { { "x", x }, { "y", imx } }, s);
        std::string sq  = emit_op("mul", { { "x", xn }, { "y", xn } }, s);
        std::string m   = emit_op("reduce_mean", { { "x", sq }, { "axes", c_v_axis1 }, { "keep_dims", c_true } }, r);
        std::string iv  = emit_op("rsqrt", { { "x", m }, { "epsilon", c_h_rms_eps } }, r);
        std::string sc  = emit_op("mul", { { "x", imx }, { "y", iv } }, r);
        std::string nx  = emit_op("mul", { { "x", x }, { "y", sc } }, s);
        return emit_op("mul", { { "x", nx }, { "y", cw } }, s);
    }

    std::string emit_conv1x1_i8(const std::string &        x,
                                const std::vector<float> & wf,
                                const std::vector<float> * bf,
                                int                        I,
                                int                        O,
                                float                      mul_scale   = 1.0f,
                                const std::string &        forced_name = "") {
        std::string wnm;
        if (use_fp16) {
            wnm = const_f16_blob({ O, I, 1, 1 }, to_f16(wf, mul_scale));
        } else {
            std::vector<int8_t> qw, zp;
            std::vector<Half>   sc;
            quantize_rowwise_i8(wf, O, I, mul_scale, qw, sc, zp);
            wnm = const_i8_dequant({ O, I, 1, 1 }, qw, sc, zp);
        }
        if (bf != nullptr && !bf->empty()) {
            std::string bnm = const_f16_blob({ O }, to_f16(*bf, mul_scale));
            return emit_op("conv",
                           { { "x", x },
                             { "weight", wnm },
                             { "bias", bnm },
                             { "strides", c_v_1_1 },
                             { "pad_type", c_str_same },
                             { "pad", c_v_0_0_0_0 },
                             { "dilations", c_v_1_1 },
                             { "groups", c_i_1 } },
                           { 1, O, 1, T }, forced_name);
        }
        return emit_op("conv",
                       { { "x", x },
                         { "weight", wnm },
                         { "strides", c_v_1_1 },
                         { "pad_type", c_str_same },
                         { "pad", c_v_0_0_0_0 },
                         { "dilations", c_v_1_1 },
                         { "groups", c_i_1 } },
                       { 1, O, 1, T }, forced_name);
    }

    std::string emit_conv1x1_f16(const std::string &        x,
                                 const std::vector<float> & wf,
                                 int                        I,
                                 int                        O,
                                 const std::string &        forced_name = "") {
        std::string wnm = const_f16_blob({ O, I, 1, 1 }, to_f16(wf));
        return emit_op("conv",
                       { { "x", x },
                         { "weight", wnm },
                         { "strides", c_v_1_1 },
                         { "pad_type", c_str_same },
                         { "pad", c_v_0_0_0_0 },
                         { "dilations", c_v_1_1 },
                         { "groups", c_i_1 } },
                       { 1, O, 1, T }, forced_name);
    }

    std::string emit_rope_qk(const std::string & x, const ggml_tensor * qk_norm, int H, int hd) {
        std::string xr  = emit_reshape(x, { H, hd, 1, T });
        xr              = emit_rms(xr, qk_norm, H, hd);
        auto        halves = emit_split(xr, H, hd / 2, 2);
        std::string neg = emit_op("mul", { { "x", halves[1] }, { "y", c_h_neg1 } }, { H, hd / 2, 1, T });
        std::string rot = emit_concat2(neg, halves[0], { H, hd, 1, T });
        const Shape s   = { H, hd, 1, T };
        std::string a   = emit_op("mul", { { "x", xr }, { "y", c_cos } }, s);
        std::string b   = emit_op("mul", { { "x", rot }, { "y", c_sin } }, s);
        std::string out = emit_op("add", { { "x", a }, { "y", b } }, s);
        return emit_reshape(out, { 1, H, hd, T });
    }

    std::string emit_ffn(const std::string & x,
                         const ggml_tensor * norm_w,
                         const ggml_tensor * gate_w,
                         const ggml_tensor * gate_b,
                         const ggml_tensor * up_w,
                         const ggml_tensor * up_b,
                         const ggml_tensor * down_w,
                         const ggml_tensor * down_b,
                         const std::string & forced_add_name = "") {
        const int d    = hp.enc_d_model;
        const int d_ff = hp.enc_d_ff;
        std::string h  = emit_rms(x, norm_w, 1, d);
        std::vector<float> gu_w, gu_b, dw, db;
        read_concat_f32({ gate_w, up_w }, gu_w);
        bool has_gu_b = (gate_b != nullptr && up_b != nullptr);
        if (has_gu_b) {
            read_concat_f32({ gate_b, up_b }, gu_b);
        }
        std::string gu = emit_conv1x1_i8(h, gu_w, has_gu_b ? &gu_b : nullptr, d, 2 * d_ff);
        auto        sp = emit_split(gu, 1, d_ff, 2);
        std::string sg = emit_op("silu", { { "x", sp[0] } }, { 1, d_ff, 1, T });
        std::string sw = emit_op("mul", { { "x", sg }, { "y", sp[1] } }, { 1, d_ff, 1, T });
        read_tensor_f32(down_w, dw);
        bool has_db = (down_b != nullptr);
        if (has_db) {
            read_tensor_f32(down_b, db);
        }
        // Fold Macaron residual scale (0.5) directly into down projection weights & bias.
        std::string f = emit_conv1x1_i8(sw, dw, has_db ? &db : nullptr, d_ff, d, hp.enc_ffn_scale);
        return emit_op("add", { { "x", x }, { "y", f } }, { 1, d, 1, T }, forced_add_name);
    }

    std::string build() {
        const int d  = hp.enc_d_model;
        const int H  = hp.enc_n_heads;
        const int hd = hp.enc_head_dim;
        const int k  = hp.enc_conv_kernel;
        const int D  = hp.dec_d_model;

        // Shared scalar & vector constants.
        c_true        = const_bool(true);
        c_false       = const_bool(false);
        c_str_same    = const_str("same");
        c_i_0         = const_i32_scalar(0);
        c_i_1         = const_i32_scalar(1);
        c_i_2         = const_i32_scalar(2);
        c_i_3         = const_i32_scalar(3);
        c_v_1_1       = const_i32_vec({ 1, 1 });
        c_v_0_0_0_0   = const_i32_vec({ 0, 0, 0, 0 });
        c_v_axis1     = const_i32_vec({ 1 });
        c_v_perm_0132 = const_i32_vec({ 0, 1, 3, 2 });
        c_i_groups_d  = const_i32_scalar(d);
        c_h_neg1      = const_f16_scalar(-1.0f);
        c_h_one       = const_f16_scalar(1.0f);
        c_h_kq_scale  = const_f16_scalar(static_cast<float>(std::pow(static_cast<double>(hd), -0.5)));
        c_h_min_norm  = const_f16_scalar(6.103515625e-5f);
        c_h_rms_eps   = const_f16_scalar(rms_eps);

        // Precompute RoPE cos/sin [1, hd, 1, T].
        std::vector<float> cos_f, sin_f;
        rope_tables(hp.enc_rope_theta, hd, 0, T, cos_f, sin_f);
        std::vector<Half> cos_h(static_cast<size_t>(hd) * T), sin_h(static_cast<size_t>(hd) * T);
        for (int j = 0; j < hd; ++j) {
            for (int t = 0; t < T; ++t) {
                cos_h[static_cast<size_t>(j) * T + t] = Half(cos_f[static_cast<size_t>(t) * hd + j]);
                sin_h[static_cast<size_t>(j) * T + t] = Half(sin_f[static_cast<size_t>(t) * hd + j]);
            }
        }
        c_cos = const_f16_blob({ 1, hd, 1, T }, cos_h);
        c_sin = const_f16_blob({ 1, hd, 1, T }, sin_h);

        std::string x = "x";
        for (int il = l_begin; il <= l_end; ++il) {
            const EncBlock & b = w.blocks[static_cast<size_t>(il)];

            // 1. FF1 (Macaron 0.5 folded)
            x = emit_ffn(x, b.norm_ff1_w, b.ff1_gate_w, b.ff1_gate_b, b.ff1_up_w, b.ff1_up_b, b.ff1_down_w,
                         b.ff1_down_b);

            // 2. Self-Attention with QK-norm + NEOX RoPE + runtime attn_mask ("am")
            {
                std::string h = emit_rms(x, b.norm_attn_w, 1, d);
                std::vector<float> qkv_w;
                read_concat_f32({ b.attn_q_w, b.attn_k_w, b.attn_v_w }, qkv_w);
                std::string qkv = emit_conv1x1_i8(h, qkv_w, nullptr, d, 3 * d);
                auto        sp  = emit_split(qkv, 1, d, 3);
                std::string q   = emit_rope_qk(sp[0], b.attn_q_norm, H, hd);
                std::string k_t = emit_rope_qk(sp[1], b.attn_k_norm, H, hd);
                std::string v_t = emit_reshape(sp[2], { 1, H, hd, T });
                std::string qt  = emit_op("transpose", { { "x", q }, { "perm", c_v_perm_0132 } }, { 1, H, T, hd });
                const Shape scs = { 1, H, T, T };
                std::string mm  = emit_op("matmul",
                                          { { "x", qt },
                                            { "y", k_t },
                                            { "transpose_x", c_false },
                                            { "transpose_y", c_false } },
                                          scs);
                mm = emit_op("mul", { { "x", mm }, { "y", c_h_kq_scale } }, scs);
                mm = emit_op("add", { { "x", mm }, { "y", "am" } }, scs);
                std::string sm = emit_op("softmax", { { "x", mm }, { "axis", c_i_3 } }, scs);
                std::string st = emit_op("transpose", { { "x", sm }, { "perm", c_v_perm_0132 } }, scs);
                std::string o  = emit_op("matmul",
                                         { { "x", v_t },
                                           { "y", st },
                                           { "transpose_x", c_false },
                                           { "transpose_y", c_false } },
                                         { 1, H, hd, T });
                o = emit_reshape(o, { 1, d, 1, T });
                std::vector<float> ow, ob;
                read_tensor_f32(b.attn_out_w, ow);
                const bool has_ob = (b.attn_out_b != nullptr);
                if (has_ob) {
                    read_tensor_f32(b.attn_out_b, ob);
                }
                o = emit_conv1x1_i8(o, ow, has_ob ? &ob : nullptr, d, d);
                x = emit_op("add", { { "x", x }, { "y", o } }, { 1, d, 1, T });
            }

            // 3. Conformer Conv Module (BN folded into FP16 depthwise conv)
            {
                std::string h = emit_rms(x, b.norm_conv_w, 1, d);
                std::vector<float> pw1_w, pw1_b;
                read_tensor_f32(b.conv_pw1_w, pw1_w);
                const bool has_pw1_b = (b.conv_pw1_b != nullptr);
                if (has_pw1_b) {
                    read_tensor_f32(b.conv_pw1_b, pw1_b);
                }
                std::string pw1 = emit_conv1x1_i8(h, pw1_w, has_pw1_b ? &pw1_b : nullptr, d, 2 * d);
                auto        sp  = emit_split(pw1, 1, d, 2);
                std::string sig = emit_op("sigmoid", { { "x", sp[1] } }, { 1, d, 1, T });
                std::string g   = emit_op("mul", { { "x", sp[0] }, { "y", sig } }, { 1, d, 1, T });
                g               = emit_op("mul", { { "x", g }, { "y", "cm" } }, { 1, d, 1, T });

                // Fold BatchNorm (alpha, beta) into depthwise conv weight & bias.
                std::vector<float> dw_w, dw_b, bn_a, bn_b;
                read_tensor_f32(b.conv_dw_w, dw_w);
                if (b.conv_dw_b != nullptr) {
                    read_tensor_f32(b.conv_dw_b, dw_b);
                } else {
                    dw_b.assign(static_cast<size_t>(d), 0.0f);
                }
                read_tensor_f32(b.conv_bn_alpha, bn_a);
                read_tensor_f32(b.conv_bn_beta, bn_b);
                std::vector<float> dw_eff(dw_w.size()), db_eff(static_cast<size_t>(d));
                for (int c = 0; c < d; ++c) {
                    const float a = bn_a[c];
                    for (int j = 0; j < k; ++j) {
                        dw_eff[static_cast<size_t>(c) * k + j] = dw_w[static_cast<size_t>(c) * k + j] * a;
                    }
                    db_eff[c] = dw_b[c] * a + bn_b[c];
                }
                std::string dw_w_nm = const_f16_blob({ d, 1, 1, k }, to_f16(dw_eff));
                std::string dw_b_nm = const_f16_blob({ d }, to_f16(db_eff));
                std::string d_out   = emit_op("conv",
                                              { { "x", g },
                                                { "weight", dw_w_nm },
                                                { "bias", dw_b_nm },
                                                { "strides", c_v_1_1 },
                                                { "pad_type", c_str_same },
                                                { "pad", c_v_0_0_0_0 },
                                                { "dilations", c_v_1_1 },
                                                { "groups", c_i_groups_d } },
                                              { 1, d, 1, T });
                d_out = emit_op("silu", { { "x", d_out } }, { 1, d, 1, T });
                std::vector<float> pw2_w, pw2_b;
                read_tensor_f32(b.conv_pw2_w, pw2_w);
                const bool has_pw2_b = (b.conv_pw2_b != nullptr);
                if (has_pw2_b) {
                    read_tensor_f32(b.conv_pw2_b, pw2_b);
                }
                std::string pw2 = emit_conv1x1_i8(d_out, pw2_w, has_pw2_b ? &pw2_b : nullptr, d, d);
                x               = emit_op("add", { { "x", x }, { "y", pw2 } }, { 1, d, 1, T });
            }

            // 4. FF2 (Macaron 0.5 folded)
            const bool is_stage_out = (il == l_end) && !final_proj;
            x = emit_ffn(x, b.norm_ff2_w, b.ff2_gate_w, b.ff2_gate_b, b.ff2_up_w, b.ff2_up_b, b.ff2_down_w,
                         b.ff2_down_b, is_stage_out ? "y" : "");
        }

        const int out_C = final_proj ? D : d;
        if (final_proj) {
            std::string fin = emit_rms(x, w.enc_final_norm, 1, d);
            std::vector<float> proj_w;
            read_tensor_f32(w.enc_dec_proj, proj_w);
            // Keep enc_dec_proj in FP16 (~2.6 MB) for zero extra projection loss.
            x = emit_conv1x1_f16(fin, proj_w, d, D, "y");
        }

        blob.finish();

        const Shape in_x  = { 1, d, 1, T };
        const Shape in_m  = { 1, 1, 1, T };
        const Shape out_y = { 1, out_C, 1, T };

        std::string fn = pb_bytes(1, mil_named("x", kMilHalf, in_x))
                       + pb_bytes(1, mil_named("am", kMilHalf, in_m))
                       + pb_bytes(1, mil_named("cm", kMilHalf, in_m))
                       + pb_bytes(2, "CoreML7")
                       + pb_entry(3, "CoreML7", block);
        std::string desc = pb_bytes(1, ml_feature_f16("x", in_x))
                         + pb_bytes(1, ml_feature_f16("am", in_m))
                         + pb_bytes(1, ml_feature_f16("cm", in_m))
                         + pb_bytes(10, ml_feature_f16("y", out_y));
        // CoreML spec version 8 + MLProgram (field 502)
        return pb_num(1, 8) + pb_bytes(2, desc) + pb_bytes(502, pb_num(1, 1) + pb_entry(2, "main", fn));
    }
};

struct TempDir {
    fs::path path;
    ~TempDir() {
        std::error_code ec;
        if (!path.empty()) {
            fs::remove_all(path, ec);
        }
    }
};

struct FileLock {
    int fd = -1;
    explicit FileLock(const fs::path & path) {
        fd = ::open(path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd >= 0) {
            ::flock(fd, LOCK_EX);
        }
    }
    ~FileLock() {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
};

NSURL * dir_url(const fs::path & p) {
    return [NSURL fileURLWithFileSystemRepresentation:p.c_str() isDirectory:YES relativeToURL:nil];
}

void write_bytes(const fs::path & p, const std::string & data) {
    std::ofstream f;
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.open(p, std::ios::binary);
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
    f.close();
}

void compile_stage_if_missing(const Weights &  w,
                              const HParams &  hp,
                              const fs::path & cache_dir,
                              const fs::path & final_mlmodelc,
                              int              T,
                              int              l_begin,
                              int              l_end,
                              bool             final_proj,
                              bool             use_fp16) {
    if (fs::exists(final_mlmodelc / "coremldata.bin") || fs::exists(final_mlmodelc / "model.mil")) {
        return;
    }
    @autoreleasepool {
        fs::create_directories(cache_dir);
        FileLock lock(cache_dir / ".lock");
        if (fs::exists(final_mlmodelc / "coremldata.bin") || fs::exists(final_mlmodelc / "model.mil")) {
            return;
        }
        const std::string tag = "tmp_" + std::to_string(::getpid()) + "_" + std::to_string(l_begin);
        TempDir pkg{ cache_dir / (tag + ".mlpackage") };
        fs::path root = pkg.path / "Data/com.apple.CoreML";
        fs::create_directories(root / "weights");

        const int64_t t0 = ggml_time_us();
        StageBuilder builder(w, hp, root / "weights/weight.bin", T, l_begin, l_end, final_proj, use_fp16);
        write_bytes(root / "model.mlmodel", builder.build());
        write_bytes(pkg.path / "Manifest.json",
                    R"({"fileFormatVersion":"1.0.0","rootModelIdentifier":"3367E782-4642-42B4-BB74-2A62AFB6325C","itemInfoEntries":{"3367E782-4642-42B4-BB74-2A62AFB6325C":{"author":"com.apple.CoreML","description":"CoreML Model Specification","name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"},"B52398A8-DA56-4255-A30F-C9E5ABBC814F":{"author":"com.apple.CoreML","description":"CoreML Model Weights","name":"weights","path":"com.apple.CoreML/weights"}}})");

        NSError * err = nil;
        NSURL * compiled_url = [MLModel compileModelAtURL:dir_url(pkg.path) error:&err];
        check_ml(compiled_url, err, "compileModelAtURL");
        TempDir compiled{ compiled_url.path.fileSystemRepresentation };
        std::error_code ec;
        fs::remove_all(pkg.path, ec);
        pkg.path.clear();

        fs::remove_all(final_mlmodelc, ec);
        fs::rename(compiled.path, final_mlmodelc, ec);
        if (ec) {
            fs::copy(compiled.path, final_mlmodelc, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
        } else {
            compiled.path.clear();
        }
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: compiled T=%d layers %d..%d%s in %.1f ms", kAneTag, T, l_begin, l_end,
                final_proj ? "+proj" : "", (ggml_time_us() - t0) / 1000.0);
    }
}

struct LoadedBucket {
    int            T       = 0;
    MLModel *      stages[3] = { nil, nil, nil };
    MLMultiArray * x_in    = nil;  // [1, d_model, 1, T]
    MLMultiArray * am_in   = nil;  // [1, 1, 1, T]
    MLMultiArray * cm_in   = nil;  // [1, 1, 1, T]

    void reset() {
        for (int i = 0; i < 3; ++i) {
            stages[i] = nil;
        }
        x_in  = nil;
        am_in = nil;
        cm_in = nil;
        T     = 0;
    }
};

}  // namespace

struct AneEncoder::Impl {
    std::mutex   mu;
    fs::path     cache_dir;
    bool         enabled   = false;
    bool         use_fp16  = false;
    int          d_model   = 0;
    int          dec_d     = 0;
    int          n_layers  = 0;
    int          ctc_layer = 0;
    int          wbh_layer = 0;
    std::vector<LoadedBucket> cache;  // Small LRU (max 2 buckets) to avoid thrashing on mixed lengths.
    static constexpr size_t   kMaxCachedBuckets = 2;

    LoadedBucket & ensure_bucket(int T, const Weights & w, const HParams & hp) {
        for (size_t i = 0; i < cache.size(); ++i) {
            if (cache[i].T == T && cache[i].stages[0] != nil) {
                if (i + 1 < cache.size()) {
                    LoadedBucket hit = std::move(cache[i]);
                    cache.erase(cache.begin() + static_cast<std::ptrdiff_t>(i));
                    cache.push_back(std::move(hit));
                }
                return cache.back();
            }
        }
        while (cache.size() >= kMaxCachedBuckets) {
            cache.front().reset();
            cache.erase(cache.begin());
        }

        const int ranges[3][2] = {
            { 0, hp.ctc_layer },
            { hp.ctc_layer + 1, hp.wbh_layer },
            { hp.wbh_layer + 1, hp.enc_n_layers - 1 },
        };
        const bool projs[3] = { false, false, true };

        LoadedBucket b;
        @autoreleasepool {
            MLModelConfiguration * cfg = [MLModelConfiguration new];
            cfg.computeUnits           = MLComputeUnitsCPUAndNeuralEngine;
            NSError * err              = nil;
            for (int s = 0; s < 3; ++s) {
                fs::path dst = cache_dir / ("stage" + std::to_string(s) + "_T" + std::to_string(T) + ".mlmodelc");
                compile_stage_if_missing(w, hp, cache_dir, dst, T, ranges[s][0], ranges[s][1], projs[s], use_fp16);
                b.stages[s] = [MLModel modelWithContentsOfURL:dir_url(dst) configuration:cfg error:&err];
                check_ml(b.stages[s], err, "load stage MLModel");
            }
            b.x_in = [[MLMultiArray alloc] initWithShape:@[ @1, @(hp.enc_d_model), @1, @(T) ]
                                                dataType:MLMultiArrayDataTypeFloat16
                                                   error:&err];
            check_ml(b.x_in, err, "alloc x_in");
            b.am_in = [[MLMultiArray alloc] initWithShape:@[ @1, @1, @1, @(T) ]
                                                 dataType:MLMultiArrayDataTypeFloat16
                                                    error:&err];
            check_ml(b.am_in, err, "alloc am_in");
            b.cm_in = [[MLMultiArray alloc] initWithShape:@[ @1, @1, @1, @(T) ]
                                                 dataType:MLMultiArrayDataTypeFloat16
                                                    error:&err];
            check_ml(b.cm_in, err, "alloc cm_in");
            b.T = T;
        }
        cache.push_back(std::move(b));
        return cache.back();
    }
};

AneEncoder::AneEncoder() : impl_(std::make_unique<Impl>()) {}
AneEncoder::~AneEncoder() = default;

bool AneEncoder::init(const std::string & model_path, const HParams & hp, const Weights & w) {
    if (const char * v = std::getenv("ASRB_ANE"); v != nullptr && std::strcmp(v, "0") == 0) {
        return false;
    }
    if (hp.enc_n_layers < 3 || hp.ctc_layer < 0 || hp.ctc_layer >= hp.wbh_layer ||
        hp.wbh_layer >= hp.enc_n_layers - 1) {
        return false;
    }
    impl_->use_fp16 = (std::getenv("ASRB_ANE_FP16") != nullptr && std::strcmp(std::getenv("ASRB_ANE_FP16"), "1") == 0);
    impl_->d_model   = hp.enc_d_model;
    impl_->dec_d     = hp.dec_d_model;
    impl_->n_layers  = hp.enc_n_layers;
    impl_->ctc_layer = hp.ctc_layer;
    impl_->wbh_layer = hp.wbh_layer;

    try {
        const std::string hash = compute_model_hash(model_path, hp, w);
        fs::path base_dir;
        if (const char * cdir = std::getenv("ASRB_ANE_CACHE_DIR"); cdir != nullptr && cdir[0] != '\0') {
            base_dir = fs::path(cdir);
        } else {
            base_dir = fs::path(model_path).parent_path() / ".ane_cache";
        }
        const char * mode_tag = impl_->use_fp16 ? "f16" : "i8";
        impl_->cache_dir = base_dir / (std::string("cohere_v2_") + kCacheVersion + "_" + mode_tag + "_" + hash);
        impl_->enabled   = true;
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: enabled (cache=%s)", kAneTag, impl_->cache_dir.c_str());
        return true;
    } catch (const std::exception & ex) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: init failed (%s); using Metal encoder", kAneTag, ex.what());
        impl_->enabled = false;
        return false;
    }
}

bool AneEncoder::supports_length(int T_full) const {
    return impl_ && impl_->enabled && pick_bucket(T_full, false) > 0;
}

bool AneEncoder::run(const Weights &      w,
                     const HParams &      hp,
                     const float *        pre_out,
                     int                  T_full,
                     int                  T_valid,
                     bool                 want_heads,
                     bool                 long_form,
                     std::vector<float> & enc_dec_out,
                     std::vector<float> & ctc_src_out,
                     std::vector<float> & wbh_src_out) {
    if (!impl_ || !impl_->enabled) {
        return false;
    }
    const int T = pick_bucket(T_full, long_form);
    if (T == 0) {
        return false;
    }
    std::lock_guard<std::mutex> guard(impl_->mu);
    try {
        LoadedBucket & b = impl_->ensure_bucket(T, w, hp);
        @autoreleasepool {
            const int d = hp.enc_d_model;
            const int D = hp.dec_d_model;
            NSError * err = nil;

            // Fill x_in [1, d, 1, T] with cache-friendly 16x16 tiled transpose [T_full, d] -> [d, T].
            Half *    x_ptr    = static_cast<Half *>(b.x_in.dataPointer);
            const int x_c_step = b.x_in.strides[1].intValue;
            const int x_t_step = b.x_in.strides[3].intValue;
            require(x_ptr != nullptr && x_t_step == 1 && x_c_step >= T, "unexpected x_in layout");
            constexpr int kTile = 16;
            for (int c0 = 0; c0 < d; c0 += kTile) {
                const int c1 = std::min(c0 + kTile, d);
                for (int t0 = 0; t0 < T_full; t0 += kTile) {
                    const int t1 = std::min(t0 + kTile, T_full);
                    for (int t = t0; t < t1; ++t) {
                        const float * src = pre_out + static_cast<size_t>(t) * d;
                        for (int c = c0; c < c1; ++c) {
                            x_ptr[static_cast<size_t>(c) * x_c_step + t] = Half(src[c]);
                        }
                    }
                }
                if (T_full < T) {
                    for (int c = c0; c < c1; ++c) {
                        std::memset(x_ptr + static_cast<size_t>(c) * x_c_step + T_full, 0,
                                    static_cast<size_t>(T - T_full) * sizeof(Half));
                    }
                }
            }

            // Fill runtime masks am_in / cm_in [1, 1, 1, T].
            Half * am_ptr = static_cast<Half *>(b.am_in.dataPointer);
            Half * cm_ptr = static_cast<Half *>(b.cm_in.dataPointer);
            const Half neg_inf = Half(-65504.0f);
            const Half zero    = Half(0.0f);
            const Half one     = Half(1.0f);
            for (int t = 0; t < T; ++t) {
                const bool valid = t < T_valid;
                am_ptr[t]        = valid ? zero : neg_inf;
                cm_ptr[t]        = valid ? one : zero;
            }

            auto copy_out = [](MLMultiArray * arr, int C, int T_keep, std::vector<float> & dst) {
                const Half * ptr    = static_cast<const Half *>(arr.dataPointer);
                const int    c_step = arr.strides[1].intValue;
                const int    t_step = arr.strides[3].intValue;
                require(ptr != nullptr && t_step == 1 && c_step >= T_keep, "unexpected ANE output layout");
                dst.resize(static_cast<size_t>(C) * static_cast<size_t>(T_keep));
                constexpr int kOutTile = 16;
                for (int t0 = 0; t0 < T_keep; t0 += kOutTile) {
                    const int t1 = std::min(t0 + kOutTile, T_keep);
                    for (int c0 = 0; c0 < C; c0 += kOutTile) {
                        const int c1 = std::min(c0 + kOutTile, C);
                        for (int c = c0; c < c1; ++c) {
                            const Half * src = ptr + static_cast<size_t>(c) * c_step;
                            for (int t = t0; t < t1; ++t) {
                                const float v = static_cast<float>(src[t]);
                                if (!std::isfinite(v)) {
                                    throw std::runtime_error("non-finite ANE encoder output");
                                }
                                dst[static_cast<size_t>(t) * C + c] = v;
                            }
                        }
                    }
                }
            };

            // Stage 0: layers 0..ctc_layer
            id<MLFeatureProvider> in0 = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{ @"x" : b.x_in, @"am" : b.am_in, @"cm" : b.cm_in }
                             error:&err];
            check_ml(in0, err, "stage0 input");
            id<MLFeatureProvider> out0 = [b.stages[0] predictionFromFeatures:in0 error:&err];
            check_ml(out0, err, "stage0 predict");
            MLMultiArray * y0 = [[out0 featureValueForName:@"y"] multiArrayValue];
            check_ml(y0, err, "stage0 y");
            if (want_heads) {
                copy_out(y0, d, T_full, ctc_src_out);
            }

            // Stage 1: layers ctc_layer+1..wbh_layer (direct zero-copy handoff of y0)
            id<MLFeatureProvider> in1 = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{ @"x" : y0, @"am" : b.am_in, @"cm" : b.cm_in }
                             error:&err];
            check_ml(in1, err, "stage1 input");
            id<MLFeatureProvider> out1 = [b.stages[1] predictionFromFeatures:in1 error:&err];
            check_ml(out1, err, "stage1 predict");
            MLMultiArray * y1 = [[out1 featureValueForName:@"y"] multiArrayValue];
            check_ml(y1, err, "stage1 y");
            if (want_heads) {
                copy_out(y1, d, T_valid, wbh_src_out);
            }

            // Stage 2: layers wbh_layer+1..enc_n_layers-1 + final_norm + enc_dec_proj
            id<MLFeatureProvider> in2 = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{ @"x" : y1, @"am" : b.am_in, @"cm" : b.cm_in }
                             error:&err];
            check_ml(in2, err, "stage2 input");
            id<MLFeatureProvider> out2 = [b.stages[2] predictionFromFeatures:in2 error:&err];
            check_ml(out2, err, "stage2 predict");
            MLMultiArray * y2 = [[out2 featureValueForName:@"y"] multiArrayValue];
            check_ml(y2, err, "stage2 y");
            copy_out(y2, D, T_valid, enc_dec_out);
        }
        return true;
    } catch (const std::exception & ex) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: run failed (%s); falling back to Metal encoder", kAneTag, ex.what());
        impl_->cache.clear();
        return false;
    }
}

}  // namespace transcribe::cohere_v2
