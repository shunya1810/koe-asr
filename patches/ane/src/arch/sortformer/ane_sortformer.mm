// arch/sortformer/ane_sortformer.mm - CoreML ANE FP16 Sortformer engine.
//
// Compiles steady-state streaming shapes (M for Graph A PreEncode, T_concat
// for Graph B FastConformer17 + Transformer18 + diar head) directly from the
// loaded GGUF weights into CoreML MLPrograms cached under <model_dir>/.ane_cache/.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "ane_sortformer.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "transcribe-log.h"

#include <algorithm>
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
#include <unordered_map>
#include <vector>

namespace transcribe::sortformer {

namespace {

namespace fs = std::filesystem;
namespace pk = transcribe::parakeet;
using Half   = _Float16;
using Shape  = std::vector<int>;

static constexpr char kAneTag[]       = "sortformer.ane";
static constexpr char kCacheVersion[] = "v1";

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
    kMilInt32  = 23,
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

    uint64_t add_f16(const std::vector<Half> & v) {
        const size_t nbytes = v.size() * sizeof(Half);
        uint64_t     pos    = (static_cast<uint64_t>(file.tellp()) + 63ULL) & ~63ULL;
        uint32_t     hdr[16] = {};
        hdr[0]               = 0xdeadbeefU;
        hdr[1]               = 1;  // Float16
        uint64_t sz64        = nbytes;
        uint64_t off64       = pos + 64ULL;
        std::memcpy(&hdr[2], &sz64, sizeof(uint64_t));
        std::memcpy(&hdr[4], &off64, sizeof(uint64_t));
        file.seekp(static_cast<std::streamoff>(pos));
        file.write(reinterpret_cast<const char *>(hdr), 64);
        file.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(nbytes));
        ++count;
        return pos;
    }

    void finish() {
        uint32_t hdr[16] = {};
        hdr[0]           = count;
        hdr[1]           = 2;
        file.seekp(0);
        file.write(reinterpret_cast<const char *>(hdr), 64);
        file.close();
    }
};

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
    require(traits != nullptr && traits->to_float != nullptr, "unsupported tensor type");
    traits->to_float(raw.data(), out.data(), n);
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

std::string compute_hash(const std::string & model_path, const SortformerHParams & hp, const pk::ParakeetWeights & cw) {
    uint64_t h = 14695981039346656037ULL;
    std::error_code ec;
    const auto fname = fs::path(model_path).filename().string();
    h                = fnv1a_update(h, fname.data(), fname.size());
    const uint64_t fsz = fs::file_size(model_path, ec);
    h                = fnv1a_update(h, &fsz, sizeof(fsz));
    h                = fnv1a_update(h, &hp.enc_n_layers, sizeof(hp.enc_n_layers));
    h                = fnv1a_update(h, &hp.tf_n_layers, sizeof(hp.tf_n_layers));
    if (!cw.blocks.empty() && cw.blocks[0].norm_ff1_w != nullptr) {
        std::vector<float> s;
        read_tensor_f32(cw.blocks[0].norm_ff1_w, s);
        h = fnv1a_update(h, s.data(), std::min<size_t>(s.size(), 64) * sizeof(float));
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

// Shared MIL helper base
struct MilBase {
    BlobWriter  blob;
    std::string block;
    int         serial = 0;

    std::string c_true;
    std::string c_false;
    std::string c_str_same;
    std::string c_str_custom;
    std::string c_str_const;
    std::string c_i_1;
    std::string c_i_2;
    std::string c_i_3;
    std::string c_v_1_1;
    std::string c_v_2_2;
    std::string c_v_0_0_0_0;
    std::string c_v_1_1_1_1;
    std::string c_v_axis1;
    std::string c_v_perm_0132;
    std::string c_h_one;
    std::string c_h_zero;
    std::string c_h_min_norm;
    std::string c_h_eps;

    explicit MilBase(const fs::path & blob_path) : blob(blob_path) {
        block         = pb_bytes(2, "y");
        c_true        = const_bool(true);
        c_false       = const_bool(false);
        c_str_same    = const_str("same");
        c_str_custom  = const_str("custom");
        c_str_const   = const_str("constant");
        c_i_1         = const_i32_scalar(1);
        c_i_2         = const_i32_scalar(2);
        c_i_3         = const_i32_scalar(3);
        c_v_1_1       = const_i32_vec({ 1, 1 });
        c_v_2_2       = const_i32_vec({ 2, 2 });
        c_v_0_0_0_0   = const_i32_vec({ 0, 0, 0, 0 });
        c_v_1_1_1_1   = const_i32_vec({ 1, 1, 1, 1 });
        c_v_axis1     = const_i32_vec({ 1 });
        c_v_perm_0132 = const_i32_vec({ 0, 1, 3, 2 });
        c_h_one       = const_f16_scalar(1.0f);
        c_h_zero      = const_f16_scalar(0.0f);
        c_h_min_norm  = const_f16_scalar(6.103515625e-5f);
        c_h_eps       = const_f16_scalar(6.103515625e-5f);
    }

    std::string next_name(const char * pfx = "v") {
        return std::string(pfx) + std::to_string(++serial);
    }

    static std::string arg_var(const std::string & name) {
        return pb_bytes(1, pb_bytes(1, name));
    }

    std::string val_imm(int type, const Shape & dims, const std::string & tv) {
        return pb_bytes(2, mil_tensor_type(type, dims)) + pb_bytes(3, pb_bytes(1, tv));
    }

    std::string val_blob(int type, const Shape & dims, uint64_t off) {
        return pb_bytes(2, mil_tensor_type(type, dims)) +
               pb_bytes(5, pb_bytes(1, "@model_path/weights/weight.bin") + pb_num(2, off));
    }

    std::string add_const(int type, const Shape & dims, const std::string & vp) {
        std::string nm = next_name("c");
        block += pb_bytes(3, pb_bytes(1, "const") + pb_bytes(3, mil_named(nm, type, dims)) +
                                 pb_entry(5, "val", vp));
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
        std::string d;
        for (int x : vals) d += varint(static_cast<uint64_t>(x));
        return add_const(kMilInt32, { static_cast<int>(vals.size()) },
                         val_imm(kMilInt32, { static_cast<int>(vals.size()) }, pb_bytes(2, pb_bytes(1, d))));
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

    using Inputs = std::initializer_list<std::pair<const char *, std::string>>;

    std::string emit_op(const char * kind, Inputs inputs, const Shape & out_dims, const std::string & forced = "") {
        std::string nm   = forced.empty() ? next_name("v") : forced;
        std::string body = pb_bytes(1, kind);
        for (const auto & kv : inputs) {
            body += pb_entry(2, kv.first, arg_var(kv.second));
        }
        body += pb_bytes(3, mil_named(nm, kMilHalf, out_dims));
        block += pb_bytes(3, body);
        return nm;
    }

    std::vector<std::string> emit_split2(const std::string & x, int C_half, int T) {
        std::string a = next_name("sp"), b = next_name("sp");
        std::string body = pb_bytes(1, "split")
                         + pb_entry(2, "x", arg_var(x))
                         + pb_entry(2, "axis", arg_var(c_i_1))
                         + pb_entry(2, "num_splits", arg_var(c_i_2))
                         + pb_bytes(3, mil_named(a, kMilHalf, { 1, C_half, 1, T }))
                         + pb_bytes(3, mil_named(b, kMilHalf, { 1, C_half, 1, T }));
        block += pb_bytes(3, body);
        return { a, b };
    }

    std::string emit_reshape(const std::string & x, const Shape & s) {
        return emit_op("reshape", { { "x", x }, { "shape", const_i32_vec(s) } }, s);
    }

    std::string emit_conv1x1(const std::string & x,
                             const ggml_tensor * wt,
                             const ggml_tensor * bt,
                             int                 I,
                             int                 O,
                             int                 T,
                             float               mul_scale = 1.0f,
                             const std::string & forced    = "") {
        std::vector<float> wf;
        read_tensor_f32(wt, wf);
        std::string wnm = const_f16_blob({ O, I, 1, 1 }, to_f16(wf, mul_scale));
        if (bt != nullptr) {
            std::vector<float> bf;
            read_tensor_f32(bt, bf);
            std::string bnm = const_f16_blob({ O }, to_f16(bf, mul_scale));
            return emit_op("conv",
                           { { "x", x },
                             { "weight", wnm },
                             { "bias", bnm },
                             { "strides", c_v_1_1 },
                             { "pad_type", c_str_same },
                             { "pad", c_v_0_0_0_0 },
                             { "dilations", c_v_1_1 },
                             { "groups", c_i_1 } },
                           { 1, O, 1, T }, forced);
        }
        return emit_op("conv",
                       { { "x", x },
                         { "weight", wnm },
                         { "strides", c_v_1_1 },
                         { "pad_type", c_str_same },
                         { "pad", c_v_0_0_0_0 },
                         { "dilations", c_v_1_1 },
                         { "groups", c_i_1 } },
                       { 1, O, 1, T }, forced);
    }

    // Overflow/underflow-safe FP16 LayerNorm along channel axis 1 ([1, C, 1, T]).
    std::string emit_ln(const std::string & x,
                        const ggml_tensor * w_t,
                        const ggml_tensor * b_t,
                        int                 C,
                        int                 T) {
        std::vector<float> wf, bf;
        read_tensor_f32(w_t, wf);
        std::string cw = const_f16_blob({ 1, C, 1, 1 }, to_f16(wf));
        const Shape s  = { 1, C, 1, T };
        const Shape r  = { 1, 1, 1, T };
        std::string mu = emit_op("reduce_mean", { { "x", x }, { "axes", c_v_axis1 }, { "keep_dims", c_true } }, r);
        std::string dx = emit_op("sub", { { "x", x }, { "y", mu } }, s);
        std::string ax = emit_op("abs", { { "x", dx } }, s);
        std::string mx = emit_op("reduce_max", { { "x", ax }, { "axes", c_v_axis1 }, { "keep_dims", c_true } }, r);
        mx             = emit_op("maximum", { { "x", mx }, { "y", c_h_min_norm } }, r);
        std::string im = emit_op("real_div", { { "x", c_h_one }, { "y", mx } }, r);
        std::string xn = emit_op("mul", { { "x", dx }, { "y", im } }, s);
        std::string sq = emit_op("mul", { { "x", xn }, { "y", xn } }, s);
        std::string v  = emit_op("reduce_mean", { { "x", sq }, { "axes", c_v_axis1 }, { "keep_dims", c_true } }, r);
        std::string iv = emit_op("rsqrt", { { "x", v }, { "epsilon", c_h_eps } }, r);
        std::string sc = emit_op("mul", { { "x", im }, { "y", iv } }, r);
        std::string nx = emit_op("mul", { { "x", dx }, { "y", sc } }, s);
        nx             = emit_op("mul", { { "x", nx }, { "y", cw } }, s);
        if (b_t != nullptr) {
            read_tensor_f32(b_t, bf);
            std::string cb = const_f16_blob({ 1, C, 1, 1 }, to_f16(bf));
            nx             = emit_op("add", { { "x", nx }, { "y", cb } }, s);
        }
        return nx;
    }

    std::string finalize_mlmodel(const Shape & in_s, const Shape & out_s) {
        blob.finish();
        std::string fn   = pb_bytes(1, mil_named("x", kMilHalf, in_s)) + pb_bytes(2, "CoreML7") +
                           pb_entry(3, "CoreML7", block);
        std::string desc = pb_bytes(1, ml_feature_f16("x", in_s)) + pb_bytes(10, ml_feature_f16("y", out_s));
        return pb_num(1, 8) + pb_bytes(2, desc) + pb_bytes(502, pb_num(1, 1) + pb_entry(2, "main", fn));
    }
};

// ---------------------------------------------------------------------------
// Graph A: PreEncode builder (mel [1, 1, M, 128] -> [1, 512, 1, T_diar])
// ---------------------------------------------------------------------------

std::string build_pre_encode_mlmodel(const pk::ParakeetHParams &   chp,
                                     const pk::ParakeetPreEncode & pe,
                                     const fs::path &              blob_path,
                                     int                           M,
                                     int &                         T_diar_out) {
    MilBase mb(blob_path);
    const int F0 = chp.fe_num_mels;
    const int C  = chp.enc_subsampling_channels;
    const int D  = chp.enc_d_model;

    auto conv2d = [&](const std::string & x, const ggml_tensor * wt, const ggml_tensor * bt,
                      int OC, int IC, int KH, int KW, int H_out, int W_out,
                      bool stride2, int groups) -> std::string {
        std::vector<float> wf, bf;
        read_tensor_f32(wt, wf);
        read_tensor_f32(bt, bf);
        std::string wnm = mb.const_f16_blob({ OC, IC, KH, KW }, to_f16(wf));
        std::string bnm = mb.const_f16_blob({ OC }, to_f16(bf));
        return mb.emit_op("conv",
                          { { "x", x },
                            { "weight", wnm },
                            { "bias", bnm },
                            { "strides", stride2 ? mb.c_v_2_2 : mb.c_v_1_1 },
                            { "pad_type", stride2 ? mb.c_str_custom : mb.c_str_same },
                            { "pad", stride2 ? mb.c_v_1_1_1_1 : mb.c_v_0_0_0_0 },
                            { "dilations", mb.c_v_1_1 },
                            { "groups", mb.const_i32_scalar(groups) } },
                          { 1, OC, H_out, W_out });
    };

    const int H1 = (M + 2 - 3) / 2 + 1;
    const int W1 = (F0 + 2 - 3) / 2 + 1;
    const int H2 = (H1 + 2 - 3) / 2 + 1;
    const int W2 = (W1 + 2 - 3) / 2 + 1;
    const int H3 = (H2 + 2 - 3) / 2 + 1;
    const int W3 = (W2 + 2 - 3) / 2 + 1;
    T_diar_out   = H3;

    std::string x = "x";  // [1, 1, M, F0]
    x = conv2d(x, pe.conv0_w, pe.conv0_b, C, 1, 3, 3, H1, W1, true, 1);
    x = mb.emit_op("relu", { { "x", x } }, { 1, C, H1, W1 });

    x = conv2d(x, pe.conv2_w, pe.conv2_b, C, 1, 3, 3, H2, W2, true, C);
    x = conv2d(x, pe.conv3_w, pe.conv3_b, C, C, 1, 1, H2, W2, false, 1);
    x = mb.emit_op("relu", { { "x", x } }, { 1, C, H2, W2 });

    x = conv2d(x, pe.conv5_w, pe.conv5_b, C, 1, 3, 3, H3, W3, true, C);
    x = conv2d(x, pe.conv6_w, pe.conv6_b, C, C, 1, 1, H3, W3, false, 1);
    x = mb.emit_op("relu", { { "x", x } }, { 1, C, H3, W3 });

    // [1, C, H3, W3] -> [1, C, W3, H3] -> [1, C*W3, 1, H3]
    x = mb.emit_op("transpose", { { "x", x }, { "perm", mb.c_v_perm_0132 } }, { 1, C, W3, H3 });
    x = mb.emit_reshape(x, { 1, C * W3, 1, H3 });
    x = mb.emit_conv1x1(x, pe.out_w, pe.out_b, C * W3, D, H3, 1.0f, "y");

    return mb.finalize_mlmodel({ 1, 1, M, F0 }, { 1, D, 1, H3 });
}

// ---------------------------------------------------------------------------
// Graph B: FastConformer17 + enc_proj + Transformer18 + DiarHead builder
// ---------------------------------------------------------------------------

std::vector<float> compute_sinusoidal_pos(int pos_len, int d) {
    const int          zero_index = (pos_len - 1) / 2;
    const float        ln_10000   = std::log(10000.0f);
    std::vector<float> div_term(static_cast<size_t>(d / 2));
    for (int kk = 0; kk < d / 2; ++kk) {
        div_term[kk] = std::exp(static_cast<float>(2 * kk) * (-ln_10000 / static_cast<float>(d)));
    }
    std::vector<float> buf(static_cast<size_t>(pos_len) * d, 0.0f);
    for (int i = 0; i < pos_len; ++i) {
        const float pos = static_cast<float>(zero_index - i);
        float *     row = buf.data() + static_cast<size_t>(i) * d;
        for (int kk = 0; kk < d / 2; ++kk) {
            row[2 * kk]     = std::sin(pos * div_term[kk]);
            row[2 * kk + 1] = std::cos(pos * div_term[kk]);
        }
    }
    return buf;
}

std::string build_infer_mlmodel(const SortformerHParams &   hp,
                                const pk::ParakeetHParams & chp,
                                const pk::ParakeetWeights & conformer,
                                const SortformerWeights &   w,
                                const fs::path &            blob_path,
                                int                         T) {
    MilBase mb(blob_path);
    const int ed   = chp.enc_d_model;       // 512
    const int eh   = chp.enc_n_heads;       // 8
    const int ehd  = ed / eh;               // 64
    const int eff  = chp.enc_d_ff;          // 2048
    const int ek   = chp.enc_conv_kernel;   // 31
    const int td   = hp.tf_d_model;         // 192
    const int th   = hp.tf_n_heads;         // 8
    const int thd  = td / th;               // 24
    const int tff  = hp.tf_d_ff;            // 768
    const int nspk = hp.max_speakers;       // 4
    const int P    = 2 * T - 1;

    // Precompute host sinusoidal rel-pos table once (constant for static T).
    const std::vector<float> pos_emb = compute_sinusoidal_pos(P, ed);

    std::string c_xscale     = mb.const_f16_scalar(std::sqrt(static_cast<float>(ed)));
    std::string c_enc_scale  = mb.const_f16_scalar(1.0f / std::sqrt(static_cast<float>(ehd)));
    std::string c_tf_scale   = mb.const_f16_scalar(1.0f / std::sqrt(static_cast<float>(thd)));
    std::string c_groups_ed  = mb.const_i32_scalar(ed);
    std::string c_pad_left1  = mb.const_i32_vec({ 0, 0, 0, 0, 0, 0, 1, 0 });
    std::string c_sl_beg_r1  = mb.const_i32_vec({ 0, 0, 1, 0 });
    std::string c_sl_end_r1  = mb.const_i32_vec({ 1, eh, 2 * T, T });
    std::string c_sl_beg_t   = mb.const_i32_vec({ 0, 0, 0, 0 });
    std::string c_sl_end_t   = mb.const_i32_vec({ 1, eh, T, T });

    // xscaling
    std::string x = mb.emit_op("mul", { { "x", "x" }, { "y", c_xscale } }, { 1, ed, 1, T });

    // ---- 17 FastConformer layers ----
    for (int il = 0; il < chp.enc_n_layers; ++il) {
        const auto & b = conformer.blocks[static_cast<size_t>(il)];

        // 1. Macaron FF1 (0.5 folded into lin2)
        {
            std::string h = mb.emit_ln(x, b.norm_ff1_w, b.norm_ff1_b, ed, T);
            std::string f = mb.emit_conv1x1(h, b.ff1_lin1_w, b.ff1_lin1_b, ed, eff, T);
            f             = mb.emit_op("silu", { { "x", f } }, { 1, eff, 1, T });
            f             = mb.emit_conv1x1(f, b.ff1_lin2_w, b.ff1_lin2_b, eff, ed, T, 0.5f);
            x             = mb.emit_op("add", { { "x", x }, { "y", f } }, { 1, ed, 1, T });
        }

        // 2. Rel-pos MHSA (p_proj = linear_pos(pos_emb) precomputed at compile time in F32!)
        {
            std::string h = mb.emit_ln(x, b.norm_attn_w, b.norm_attn_b, ed, T);
            std::string q = mb.emit_reshape(mb.emit_conv1x1(h, b.attn_q_w, b.attn_q_b, ed, ed, T), { 1, eh, ehd, T });
            std::string k = mb.emit_reshape(mb.emit_conv1x1(h, b.attn_k_w, b.attn_k_b, ed, ed, T), { 1, eh, ehd, T });
            std::string v = mb.emit_reshape(mb.emit_conv1x1(h, b.attn_v_w, b.attn_v_b, ed, ed, T), { 1, eh, ehd, T });

            std::vector<float> pu_f, pv_f;
            read_tensor_f32(b.attn_pos_u, pu_f);
            read_tensor_f32(b.attn_pos_v, pv_f);
            std::string pu  = mb.const_f16_blob({ 1, eh, ehd, 1 }, to_f16(pu_f));
            std::string pv  = mb.const_f16_blob({ 1, eh, ehd, 1 }, to_f16(pv_f));
            std::string q_u = mb.emit_op("add", { { "x", q }, { "y", pu } }, { 1, eh, ehd, T });
            std::string q_v = mb.emit_op("add", { { "x", q }, { "y", pv } }, { 1, eh, ehd, T });

            std::string qut = mb.emit_op("transpose", { { "x", q_u }, { "perm", mb.c_v_perm_0132 } }, { 1, eh, T, ehd });
            std::string qvt = mb.emit_op("transpose", { { "x", q_v }, { "perm", mb.c_v_perm_0132 } }, { 1, eh, T, ehd });

            // Precompute p_const [1, eh, ehd, P] = (pos_emb @ attn_pos_w^T)^T in F32.
            std::vector<float> pw_f;
            read_tensor_f32(b.attn_pos_w, pw_f);  // [ed, ed] row-major [out][in]
            std::vector<Half> p_h(static_cast<size_t>(eh) * ehd * P);
            for (int o = 0; o < ed; ++o) {
                const float * wrow = pw_f.data() + static_cast<size_t>(o) * ed;
                Half *        dst  = p_h.data() + static_cast<size_t>(o) * P;
                for (int t = 0; t < P; ++t) {
                    const float * xrow = pos_emb.data() + static_cast<size_t>(t) * ed;
                    float         acc  = 0.0f;
                    for (int i = 0; i < ed; ++i) {
                        acc += wrow[i] * xrow[i];
                    }
                    dst[t] = Half(std::clamp(acc, -65504.0f, 65504.0f));
                }
            }
            std::string p_const = mb.const_f16_blob({ 1, eh, ehd, P }, p_h);

            std::string ac = mb.emit_op("matmul",
                                        { { "x", qut },
                                          { "y", k },
                                          { "transpose_x", mb.c_false },
                                          { "transpose_y", mb.c_false } },
                                        { 1, eh, T, T });
            std::string bd = mb.emit_op("matmul",
                                        { { "x", qvt },
                                          { "y", p_const },
                                          { "transpose_x", mb.c_false },
                                          { "transpose_y", mb.c_false } },
                                        { 1, eh, T, P });
            // Exact rel_shift: pad left 1 -> reshape [1, eh, 2T, T] -> slice row 1.. -> reshape [1, eh, T, 2T-1] -> slice col 0..T
            bd = mb.emit_op("pad",
                            { { "x", bd },
                              { "pad", c_pad_left1 },
                              { "mode", mb.c_str_const },
                              { "constant_val", mb.c_h_zero } },
                            { 1, eh, T, 2 * T });
            bd = mb.emit_reshape(bd, { 1, eh, 2 * T, T });
            bd = mb.emit_op("slice_by_index",
                            { { "x", bd }, { "begin", c_sl_beg_r1 }, { "end", c_sl_end_r1 } },
                            { 1, eh, P, T });
            bd = mb.emit_reshape(bd, { 1, eh, T, P });
            bd = mb.emit_op("slice_by_index",
                            { { "x", bd }, { "begin", c_sl_beg_t }, { "end", c_sl_end_t } },
                            { 1, eh, T, T });

            std::string sc = mb.emit_op("add", { { "x", ac }, { "y", bd } }, { 1, eh, T, T });
            sc             = mb.emit_op("mul", { { "x", sc }, { "y", c_enc_scale } }, { 1, eh, T, T });
            std::string sm = mb.emit_op("softmax", { { "x", sc }, { "axis", mb.c_i_3 } }, { 1, eh, T, T });
            std::string st = mb.emit_op("transpose", { { "x", sm }, { "perm", mb.c_v_perm_0132 } }, { 1, eh, T, T });
            std::string o  = mb.emit_op("matmul",
                                        { { "x", v },
                                          { "y", st },
                                          { "transpose_x", mb.c_false },
                                          { "transpose_y", mb.c_false } },
                                        { 1, eh, ehd, T });
            o = mb.emit_reshape(o, { 1, ed, 1, T });
            o = mb.emit_conv1x1(o, b.attn_out_w, b.attn_out_b, ed, ed, T);
            x = mb.emit_op("add", { { "x", x }, { "y", o } }, { 1, ed, 1, T });
        }

        // 3. Conformer Conv Module (k=31 depthwise with BN folded!)
        {
            std::string h   = mb.emit_ln(x, b.norm_conv_w, b.norm_conv_b, ed, T);
            std::string pw1 = mb.emit_conv1x1(h, b.conv_pw1_w, b.conv_pw1_b, ed, 2 * ed, T);
            auto        sp  = mb.emit_split2(pw1, ed, T);
            std::string sig = mb.emit_op("sigmoid", { { "x", sp[1] } }, { 1, ed, 1, T });
            std::string g   = mb.emit_op("mul", { { "x", sp[0] }, { "y", sig } }, { 1, ed, 1, T });

            std::vector<float> dw_w, dw_b, bn_s, bn_b;
            read_tensor_f32(b.conv_dw_w, dw_w);
            if (b.conv_dw_b != nullptr) {
                read_tensor_f32(b.conv_dw_b, dw_b);
            } else {
                dw_b.assign(static_cast<size_t>(ed), 0.0f);
            }
            read_tensor_f32(b.conv_bn_fused_scale, bn_s);
            read_tensor_f32(b.conv_bn_fused_bias, bn_b);
            std::vector<float> dw_eff(dw_w.size()), db_eff(static_cast<size_t>(ed));
            for (int c = 0; c < ed; ++c) {
                const float s = bn_s[c];
                for (int j = 0; j < ek; ++j) {
                    dw_eff[static_cast<size_t>(c) * ek + j] = dw_w[static_cast<size_t>(c) * ek + j] * s;
                }
                db_eff[c] = dw_b[c] * s + bn_b[c];
            }
            std::string dw_wnm = mb.const_f16_blob({ ed, 1, 1, ek }, to_f16(dw_eff));
            std::string dw_bnm = mb.const_f16_blob({ ed }, to_f16(db_eff));
            std::string d_out  = mb.emit_op("conv",
                                            { { "x", g },
                                              { "weight", dw_wnm },
                                              { "bias", dw_bnm },
                                              { "strides", mb.c_v_1_1 },
                                              { "pad_type", mb.c_str_same },
                                              { "pad", mb.c_v_0_0_0_0 },
                                              { "dilations", mb.c_v_1_1 },
                                              { "groups", c_groups_ed } },
                                            { 1, ed, 1, T });
            d_out = mb.emit_op("silu", { { "x", d_out } }, { 1, ed, 1, T });
            d_out = mb.emit_conv1x1(d_out, b.conv_pw2_w, b.conv_pw2_b, ed, ed, T);
            x     = mb.emit_op("add", { { "x", x }, { "y", d_out } }, { 1, ed, 1, T });
        }

        // 4. Macaron FF2 + final block LayerNorm
        {
            std::string h = mb.emit_ln(x, b.norm_ff2_w, b.norm_ff2_b, ed, T);
            std::string f = mb.emit_conv1x1(h, b.ff2_lin1_w, b.ff2_lin1_b, ed, eff, T);
            f             = mb.emit_op("silu", { { "x", f } }, { 1, eff, 1, T });
            f             = mb.emit_conv1x1(f, b.ff2_lin2_w, b.ff2_lin2_b, eff, ed, T, 0.5f);
            x             = mb.emit_op("add", { { "x", x }, { "y", f } }, { 1, ed, 1, T });
        }
        x = mb.emit_ln(x, b.norm_out_w, b.norm_out_b, ed, T);
    }

    // ---- Encoder projection (512 -> 192) ----
    std::string t = mb.emit_conv1x1(x, w.enc_proj_w, w.enc_proj_b, ed, td, T);

    // ---- 18 Post-LN Transformer blocks ----
    for (int il = 0; il < hp.tf_n_layers; ++il) {
        const auto & b = w.tf_blocks[static_cast<size_t>(il)];
        std::string  q = mb.emit_reshape(mb.emit_conv1x1(t, b.attn_q_w, b.attn_q_b, td, td, T), { 1, th, thd, T });
        std::string  k = mb.emit_reshape(mb.emit_conv1x1(t, b.attn_k_w, b.attn_k_b, td, td, T), { 1, th, thd, T });
        std::string  v = mb.emit_reshape(mb.emit_conv1x1(t, b.attn_v_w, b.attn_v_b, td, td, T), { 1, th, thd, T });
        std::string qt = mb.emit_op("transpose", { { "x", q }, { "perm", mb.c_v_perm_0132 } }, { 1, th, T, thd });
        std::string sc = mb.emit_op("matmul",
                                    { { "x", qt },
                                      { "y", k },
                                      { "transpose_x", mb.c_false },
                                      { "transpose_y", mb.c_false } },
                                    { 1, th, T, T });
        sc             = mb.emit_op("mul", { { "x", sc }, { "y", c_tf_scale } }, { 1, th, T, T });
        std::string sm = mb.emit_op("softmax", { { "x", sc }, { "axis", mb.c_i_3 } }, { 1, th, T, T });
        std::string st = mb.emit_op("transpose", { { "x", sm }, { "perm", mb.c_v_perm_0132 } }, { 1, th, T, T });
        std::string o  = mb.emit_op("matmul",
                                    { { "x", v },
                                      { "y", st },
                                      { "transpose_x", mb.c_false },
                                      { "transpose_y", mb.c_false } },
                                    { 1, th, thd, T });
        o = mb.emit_reshape(o, { 1, td, 1, T });
        o = mb.emit_conv1x1(o, b.attn_o_w, b.attn_o_b, td, td, T);
        t = mb.emit_op("add", { { "x", o }, { "y", t } }, { 1, td, 1, T });
        t = mb.emit_ln(t, b.norm1_w, b.norm1_b, td, T);

        std::string f = mb.emit_conv1x1(t, b.ff_in_w, b.ff_in_b, td, tff, T);
        f             = mb.emit_op("relu", { { "x", f } }, { 1, tff, 1, T });
        f             = mb.emit_conv1x1(f, b.ff_out_w, b.ff_out_b, tff, td, T);
        t             = mb.emit_op("add", { { "x", f }, { "y", t } }, { 1, td, 1, T });
        t             = mb.emit_ln(t, b.norm2_w, b.norm2_b, td, T);
    }

    // ---- Diarization head ----
    std::string h = mb.emit_op("relu", { { "x", t } }, { 1, td, 1, T });
    h             = mb.emit_conv1x1(h, w.fc1_w, w.fc1_b, td, td, T);
    h             = mb.emit_op("relu", { { "x", h } }, { 1, td, 1, T });
    std::string s = mb.emit_conv1x1(h, w.single_spk_head_w, w.single_spk_head_b, td, nspk, T);
    mb.emit_op("sigmoid", { { "x", s } }, { 1, nspk, 1, T }, "y");

    return mb.finalize_mlmodel({ 1, ed, 1, T }, { 1, nspk, 1, T });
}

struct TempDir {
    fs::path path;
    ~TempDir() {
        std::error_code ec;
        if (!path.empty()) fs::remove_all(path, ec);
    }
};

struct FileLock {
    int fd = -1;
    explicit FileLock(const fs::path & path) {
        fd = ::open(path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd >= 0) ::flock(fd, LOCK_EX);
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

template <typename BuilderFn>
void compile_if_missing(const fs::path & cache_dir, const fs::path & final_dir, const char * label, BuilderFn && fn) {
    if (fs::exists(final_dir / "coremldata.bin") || fs::exists(final_dir / "model.mil")) {
        return;
    }
    @autoreleasepool {
        fs::create_directories(cache_dir);
        FileLock lock(cache_dir / ".lock");
        if (fs::exists(final_dir / "coremldata.bin") || fs::exists(final_dir / "model.mil")) {
            return;
        }
        const std::string tag = std::string("tmp_") + label + "_" + std::to_string(::getpid());
        TempDir           pkg{ cache_dir / (tag + ".mlpackage") };
        fs::path          root = pkg.path / "Data/com.apple.CoreML";
        fs::create_directories(root / "weights");
        const int64_t t0 = ggml_time_us();
        std::string   ml = fn(root / "weights/weight.bin");
        write_bytes(root / "model.mlmodel", ml);
        write_bytes(pkg.path / "Manifest.json",
                    R"({"fileFormatVersion":"1.0.0","rootModelIdentifier":"3367E782-4642-42B4-BB74-2A62AFB6325C","itemInfoEntries":{"3367E782-4642-42B4-BB74-2A62AFB6325C":{"author":"com.apple.CoreML","description":"CoreML Model Specification","name":"model.mlmodel","path":"com.apple.CoreML/model.mlmodel"},"B52398A8-DA56-4255-A30F-C9E5ABBC814F":{"author":"com.apple.CoreML","description":"CoreML Model Weights","name":"weights","path":"com.apple.CoreML/weights"}}})");

        NSError * err          = nil;
        NSURL *   compiled_url = [MLModel compileModelAtURL:dir_url(pkg.path) error:&err];
        check_ml(compiled_url, err, "compileModelAtURL");
        TempDir         compiled{ compiled_url.path.fileSystemRepresentation };
        std::error_code ec;
        fs::remove_all(pkg.path, ec);
        pkg.path.clear();
        fs::remove_all(final_dir, ec);
        fs::rename(compiled.path, final_dir, ec);
        if (ec) {
            fs::copy(compiled.path, final_dir, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
        } else {
            compiled.path.clear();
        }
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: compiled %s in %.1f ms", kAneTag, label,
                (ggml_time_us() - t0) / 1000.0);
    }
}

struct CachedModel {
    int            key    = 0;
    int            T_diar = 0;
    MLModel *      model  = nil;
    MLMultiArray * x_in   = nil;
    void           reset() {
        model  = nil;
        x_in   = nil;
        key    = 0;
        T_diar = 0;
    }
};

}  // namespace

struct AneSortformer::Impl {
    std::mutex                   mu;
    fs::path                     cache_dir;
    bool                         enabled = false;
    std::unordered_map<int, int> seen_M;
    std::unordered_map<int, int> seen_T;
    CachedModel                  pre_model;
    CachedModel                  infer_model;
};

AneSortformer::AneSortformer() : impl_(std::make_unique<Impl>()) {}
AneSortformer::~AneSortformer() = default;

void AneSortformer::begin_recording() {
    if (!impl_) return;
    std::lock_guard<std::mutex> guard(impl_->mu);
    impl_->seen_M.clear();
    impl_->seen_T.clear();
}

bool AneSortformer::init(const std::string &         model_path,
                         const SortformerHParams &   hp,
                         const pk::ParakeetHParams & chp,
                         const pk::ParakeetWeights & conformer,
                         const SortformerWeights &   w) {
    (void) w;
    if (const char * v = std::getenv("ASRB_ANE"); v != nullptr && std::strcmp(v, "0") == 0) {
        return false;
    }
    if (const char * v = std::getenv("ASRB_SORTFORMER_ANE"); v != nullptr && std::strcmp(v, "0") == 0) {
        return false;
    }
    if (chp.enc_n_layers <= 0 || hp.tf_n_layers <= 0 || chp.enc_subsampling_factor != 8) {
        return false;
    }
    try {
        const std::string hash = compute_hash(model_path, hp, conformer);
        fs::path          base_dir;
        if (const char * cdir = std::getenv("ASRB_ANE_CACHE_DIR"); cdir != nullptr && cdir[0] != '\0') {
            base_dir = fs::path(cdir);
        } else {
            base_dir = fs::path(model_path).parent_path() / ".ane_cache";
        }
        impl_->cache_dir = base_dir / (std::string("sortformer_") + kCacheVersion + "_" + hash);
        impl_->enabled   = true;
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: enabled (cache=%s)", kAneTag, impl_->cache_dir.c_str());
        return true;
    } catch (const std::exception & ex) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: init failed (%s)", kAneTag, ex.what());
        impl_->enabled = false;
        return false;
    }
}

bool AneSortformer::run_pre_encode(const pk::ParakeetHParams &   chp,
                                   const pk::ParakeetPreEncode & pe,
                                   const float *                 mel_window,
                                   int                           M,
                                   std::vector<float> &          out_embs,
                                   int &                         T_diar_out) {
    if (!impl_ || !impl_->enabled || M < 16) {
        return false;
    }
    std::lock_guard<std::mutex> guard(impl_->mu);
    const fs::path              dst    = impl_->cache_dir / ("pre_M" + std::to_string(M) + ".mlmodelc");
    const bool                  cached = fs::exists(dst / "coremldata.bin") || fs::exists(dst / "model.mil");
    // Only compile a new shape once we see it repeat (steady-state streaming window),
    // unless it is already cached on disk.
    const int count = ++impl_->seen_M[M];
    if (!cached && count < 2) {
        return false;
    }
    try {
        @autoreleasepool {
            const int F0 = chp.fe_num_mels;
            const int D  = chp.enc_d_model;
            const int H1 = (M + 2 - 3) / 2 + 1;
            const int H2 = (H1 + 2 - 3) / 2 + 1;
            const int H3 = (H2 + 2 - 3) / 2 + 1;
            if (impl_->pre_model.key != M || impl_->pre_model.model == nil) {
                impl_->pre_model.reset();
                int         td_built = 0;
                std::string lbl      = "pre_M" + std::to_string(M);
                compile_if_missing(impl_->cache_dir, dst, lbl.c_str(), [&](const fs::path & bp) {
                    return build_pre_encode_mlmodel(chp, pe, bp, M, td_built);
                });
                MLModelConfiguration * cfg = [MLModelConfiguration new];
                cfg.computeUnits           = MLComputeUnitsCPUAndNeuralEngine;
                NSError * err              = nil;
                impl_->pre_model.model     = [MLModel modelWithContentsOfURL:dir_url(dst) configuration:cfg error:&err];
                check_ml(impl_->pre_model.model, err, "load pre MLModel");
                impl_->pre_model.x_in = [[MLMultiArray alloc] initWithShape:@[ @1, @1, @(M), @(F0) ]
                                                                   dataType:MLMultiArrayDataTypeFloat16
                                                                      error:&err];
                check_ml(impl_->pre_model.x_in, err, "alloc pre x_in");
                impl_->pre_model.key    = M;
                impl_->pre_model.T_diar = H3;
            }

            // mel_window is [n_mels=F0, M] (row-major [f][t]); x_in is [1, 1, M, F0] ([t][f]).
            Half *    x_ptr  = static_cast<Half *>(impl_->pre_model.x_in.dataPointer);
            const int h_step = impl_->pre_model.x_in.strides[2].intValue;
            const int w_step = impl_->pre_model.x_in.strides[3].intValue;
            require(x_ptr != nullptr && w_step == 1 && h_step >= F0, "pre x_in stride");
            constexpr int kTile = 16;
            for (int f0 = 0; f0 < F0; f0 += kTile) {
                const int f1 = std::min(f0 + kTile, F0);
                for (int t0 = 0; t0 < M; t0 += kTile) {
                    const int t1 = std::min(t0 + kTile, M);
                    for (int f = f0; f < f1; ++f) {
                        const float * src = mel_window + static_cast<size_t>(f) * M;
                        for (int t = t0; t < t1; ++t) {
                            x_ptr[static_cast<size_t>(t) * h_step + f] = Half(src[t]);
                        }
                    }
                }
            }

            NSError *             err = nil;
            id<MLFeatureProvider> inp = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{ @"x" : impl_->pre_model.x_in }
                             error:&err];
            check_ml(inp, err, "pre input");
            id<MLFeatureProvider> out = [impl_->pre_model.model predictionFromFeatures:inp error:&err];
            check_ml(out, err, "pre predict");
            MLMultiArray * y      = [[out featureValueForName:@"y"] multiArrayValue];
            const Half *   y_ptr  = static_cast<const Half *>(y.dataPointer);
            const int      c_step = y.strides[1].intValue;
            const int      t_step = y.strides[3].intValue;
            require(y_ptr != nullptr && t_step == 1 && c_step >= H3, "pre y stride");

            T_diar_out = H3;
            out_embs.resize(static_cast<size_t>(H3) * D);
            for (int t0 = 0; t0 < H3; t0 += kTile) {
                const int t1 = std::min(t0 + kTile, H3);
                for (int c0 = 0; c0 < D; c0 += kTile) {
                    const int c1 = std::min(c0 + kTile, D);
                    for (int c = c0; c < c1; ++c) {
                        const Half * src = y_ptr + static_cast<size_t>(c) * c_step;
                        for (int t = t0; t < t1; ++t) {
                            const float v = static_cast<float>(src[t]);
                            if (!std::isfinite(v)) throw std::runtime_error("non-finite pre output");
                            out_embs[static_cast<size_t>(t) * D + c] = v;
                        }
                    }
                }
            }
        }
        return true;
    } catch (const std::exception & ex) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: pre_encode failed (%s); falling back to Metal", kAneTag, ex.what());
        impl_->pre_model.reset();
        return false;
    }
}

bool AneSortformer::run_infer(const SortformerHParams &   hp,
                              const pk::ParakeetHParams & chp,
                              const pk::ParakeetWeights & conformer,
                              const SortformerWeights &   w,
                              const float *               concat_in,
                              int                         T_concat,
                              std::vector<float> &        out_preds) {
    if (!impl_ || !impl_->enabled || T_concat < 4) {
        return false;
    }
    std::lock_guard<std::mutex> guard(impl_->mu);
    const fs::path              dst    = impl_->cache_dir / ("infer_T" + std::to_string(T_concat) + ".mlmodelc");
    const bool                  cached = fs::exists(dst / "coremldata.bin") || fs::exists(dst / "model.mil");
    const int                   count  = ++impl_->seen_T[T_concat];
    if (!cached && count < 2) {
        return false;
    }
    try {
        @autoreleasepool {
            const int ed   = chp.enc_d_model;
            const int nspk = hp.max_speakers;
            if (impl_->infer_model.key != T_concat || impl_->infer_model.model == nil) {
                impl_->infer_model.reset();
                std::string lbl = "infer_T" + std::to_string(T_concat);
                compile_if_missing(impl_->cache_dir, dst, lbl.c_str(), [&](const fs::path & bp) {
                    return build_infer_mlmodel(hp, chp, conformer, w, bp, T_concat);
                });
                MLModelConfiguration * cfg = [MLModelConfiguration new];
                cfg.computeUnits           = MLComputeUnitsCPUAndNeuralEngine;
                NSError * err              = nil;
                impl_->infer_model.model   = [MLModel modelWithContentsOfURL:dir_url(dst) configuration:cfg error:&err];
                check_ml(impl_->infer_model.model, err, "load infer MLModel");
                impl_->infer_model.x_in = [[MLMultiArray alloc] initWithShape:@[ @1, @(ed), @1, @(T_concat) ]
                                                                     dataType:MLMultiArrayDataTypeFloat16
                                                                        error:&err];
                check_ml(impl_->infer_model.x_in, err, "alloc infer x_in");
                impl_->infer_model.key = T_concat;
            }

            // concat_in is [T_concat, ed] row-major -> x_in [1, ed, 1, T_concat]
            Half *    x_ptr  = static_cast<Half *>(impl_->infer_model.x_in.dataPointer);
            const int c_step = impl_->infer_model.x_in.strides[1].intValue;
            const int t_step = impl_->infer_model.x_in.strides[3].intValue;
            require(x_ptr != nullptr && t_step == 1 && c_step >= T_concat, "infer x_in stride");
            constexpr int kTile = 16;
            for (int c0 = 0; c0 < ed; c0 += kTile) {
                const int c1 = std::min(c0 + kTile, ed);
                for (int t0 = 0; t0 < T_concat; t0 += kTile) {
                    const int t1 = std::min(t0 + kTile, T_concat);
                    for (int t = t0; t < t1; ++t) {
                        const float * src = concat_in + static_cast<size_t>(t) * ed;
                        for (int c = c0; c < c1; ++c) {
                            x_ptr[static_cast<size_t>(c) * c_step + t] = Half(src[c]);
                        }
                    }
                }
            }

            NSError *             err = nil;
            id<MLFeatureProvider> inp = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{ @"x" : impl_->infer_model.x_in }
                             error:&err];
            check_ml(inp, err, "infer input");
            id<MLFeatureProvider> out = [impl_->infer_model.model predictionFromFeatures:inp error:&err];
            check_ml(out, err, "infer predict");
            MLMultiArray * y        = [[out featureValueForName:@"y"] multiArrayValue];
            const Half *   y_ptr    = static_cast<const Half *>(y.dataPointer);
            const int      yc_step  = y.strides[1].intValue;
            const int      yt_step  = y.strides[3].intValue;
            require(y_ptr != nullptr && yt_step == 1 && yc_step >= T_concat, "infer y stride");

            out_preds.resize(static_cast<size_t>(T_concat) * nspk);
            for (int t = 0; t < T_concat; ++t) {
                float * dst_row = out_preds.data() + static_cast<size_t>(t) * nspk;
                for (int s = 0; s < nspk; ++s) {
                    const float v = static_cast<float>(y_ptr[static_cast<size_t>(s) * yc_step + t]);
                    if (!std::isfinite(v)) throw std::runtime_error("non-finite infer output");
                    dst_row[s] = v;
                }
            }
        }
        return true;
    } catch (const std::exception & ex) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: infer failed (%s); falling back to Metal", kAneTag, ex.what());
        impl_->infer_model.reset();
        return false;
    }
}

}  // namespace transcribe::sortformer
