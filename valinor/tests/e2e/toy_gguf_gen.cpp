#include "toy_gguf_gen.hpp"

#include "valinor/core/gguf.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/kernels/mamba2.hpp"
#include "valinor/engine/kernels/moe_kernels.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/reference_cpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>

namespace valinor::test_e2e {

namespace {

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::kernels;

constexpr uint32_t kGgufMagicLE    = 0x46554747u; // "GGUF"
constexpr uint32_t kGgufVersion3   = 3u;
constexpr uint32_t kGgufAlignment  = 32u;

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Deterministic well-conditioned pseudo-normal in ~[-2, 2] scaled by `stddev`
float rand_scaled(uint64_t& rng, float stddev) noexcept {
    // Sum of 4 uniforms (Irwin-Hall approximation to Gaussian, std = sqrt(4/12) = 0.57735)
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = static_cast<uint32_t>(splitmix64(rng) >> 40);
        s += (static_cast<float>(u) * (1.0f / 16777216.0f)) - 0.5f;
    }
    return s * (stddev * 1.7320508f);
}

inline void write_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void pack_k4_scales_mins(
    const uint8_t sc[8],
    const uint8_t m[8],
    uint8_t out[12]) noexcept {
    std::memset(out, 0, 12u);
    for (int j = 0; j < 4; ++j) {
        out[j]     = static_cast<uint8_t>(sc[j] & 63u);
        out[j + 4] = static_cast<uint8_t>(m[j] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        out[j + 4]  = static_cast<uint8_t>((sc[j] & 0x0Fu) | ((m[j] & 0x0Fu) << 4));
        out[j - 4] |= static_cast<uint8_t>((sc[j] >> 4) << 6);
        out[j]     |= static_cast<uint8_t>((m[j] >> 4) << 6);
    }
}

void quantize_q4k_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 144u);
    float sub_scales[8]{};
    float sub_mins[8]{};
    float max_sc  = 0.0f;
    float max_min = 0.0f;

    for (int sb = 0; sb < 8; ++sb) {
        float mn = src[sb * 32];
        float mx = src[sb * 32];
        for (int i = 1; i < 32; ++i) {
            mn = std::min(mn, src[sb * 32 + i]);
            mx = std::max(mx, src[sb * 32 + i]);
        }
        const float min_pos = std::max(0.0f, -mn);
        const float span    = std::max(mx + min_pos, 1e-8f);
        sub_scales[sb]      = span / 15.0f;
        sub_mins[sb]        = min_pos;
        max_sc              = std::max(max_sc, sub_scales[sb]);
        max_min             = std::max(max_min, sub_mins[sb]);
    }

    const float d    = (max_sc > 0.0f) ? (max_sc / 63.0f) : 0.0f;
    const float dmin = (max_min > 0.0f) ? (max_min / 63.0f) : 0.0f;
    const uint16_t d_h    = f32_to_f16(d);
    const uint16_t dmin_h = f32_to_f16(dmin);
    const float d_eff     = f16_to_f32(d_h);
    const float dmin_eff  = f16_to_f32(dmin_h);

    write_le16(dst + 0, d_h);
    write_le16(dst + 2, dmin_h);

    uint8_t sc[8]{};
    uint8_t m[8]{};
    for (int sb = 0; sb < 8; ++sb) {
        sc[sb] = (d_eff > 0.0f)
                     ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_scales[sb] / d_eff)), 0, 63))
                     : 0u;
        m[sb]  = (dmin_eff > 0.0f)
                     ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_mins[sb] / dmin_eff)), 0, 63))
                     : 0u;
    }
    pack_k4_scales_mins(sc, m, dst + 4);

    uint8_t* qs = dst + 16;
    for (int g = 0; g < 4; ++g) {
        const float d1 = d_eff * static_cast<float>(sc[2 * g]);
        const float m1 = dmin_eff * static_cast<float>(m[2 * g]);
        const float d2 = d_eff * static_cast<float>(sc[2 * g + 1]);
        const float m2 = dmin_eff * static_cast<float>(m[2 * g + 1]);
        uint8_t* qg = qs + 32 * g;
        for (int l = 0; l < 32; ++l) {
            const float v1 = src[64 * g + l];
            const float v2 = src[64 * g + 32 + l];
            const uint8_t q1 = (d1 > 0.0f)
                                   ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround((v1 + m1) / d1)), 0, 15))
                                   : 0u;
            const uint8_t q2 = (d2 > 0.0f)
                                   ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround((v2 + m2) / d2)), 0, 15))
                                   : 0u;
            qg[l] = static_cast<uint8_t>(q1 | (q2 << 4));
        }
    }
}

void quantize_q5k_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 176u);
    float sub_scales[8]{};
    float sub_mins[8]{};
    float max_sc  = 0.0f;
    float max_min = 0.0f;

    for (int sb = 0; sb < 8; ++sb) {
        float mn = src[sb * 32];
        float mx = src[sb * 32];
        for (int i = 1; i < 32; ++i) {
            mn = std::min(mn, src[sb * 32 + i]);
            mx = std::max(mx, src[sb * 32 + i]);
        }
        const float min_pos = std::max(0.0f, -mn);
        const float span    = std::max(mx + min_pos, 1e-8f);
        sub_scales[sb]      = span / 31.0f;
        sub_mins[sb]        = min_pos;
        max_sc              = std::max(max_sc, sub_scales[sb]);
        max_min             = std::max(max_min, sub_mins[sb]);
    }

    const uint16_t d_h    = f32_to_f16((max_sc > 0.0f) ? (max_sc / 63.0f) : 0.0f);
    const uint16_t dmin_h = f32_to_f16((max_min > 0.0f) ? (max_min / 63.0f) : 0.0f);
    const float d_eff     = f16_to_f32(d_h);
    const float dmin_eff  = f16_to_f32(dmin_h);
    write_le16(dst + 0, d_h);
    write_le16(dst + 2, dmin_h);

    uint8_t sc[8]{};
    uint8_t m[8]{};
    for (int sb = 0; sb < 8; ++sb) {
        sc[sb] = (d_eff > 0.0f)
                     ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_scales[sb] / d_eff)), 0, 63))
                     : 0u;
        m[sb]  = (dmin_eff > 0.0f)
                     ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_mins[sb] / dmin_eff)), 0, 63))
                     : 0u;
    }
    pack_k4_scales_mins(sc, m, dst + 4);

    uint8_t* qh = dst + 16;
    uint8_t* qs = dst + 48;
    for (int g = 0; g < 4; ++g) {
        const float d1 = d_eff * static_cast<float>(sc[2 * g]);
        const float m1 = dmin_eff * static_cast<float>(m[2 * g]);
        const float d2 = d_eff * static_cast<float>(sc[2 * g + 1]);
        const float m2 = dmin_eff * static_cast<float>(m[2 * g + 1]);
        uint8_t* qg = qs + 32 * g;
        for (int l = 0; l < 32; ++l) {
            const uint32_t q1 = (d1 > 0.0f)
                                    ? static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lround((src[64 * g + l] + m1) / d1)), 0, 31))
                                    : 0u;
            const uint32_t q2 = (d2 > 0.0f)
                                    ? static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::lround((src[64 * g + 32 + l] + m2) / d2)), 0, 31))
                                    : 0u;
            qg[l] = static_cast<uint8_t>((q1 & 0x0Fu) | ((q2 & 0x0Fu) << 4));
            if (q1 & 16u) qh[l] |= static_cast<uint8_t>(1u << (2 * g));
            if (q2 & 16u) qh[l] |= static_cast<uint8_t>(1u << (2 * g + 1));
        }
    }
}

void quantize_q6k_block(const float* src, uint8_t* dst) noexcept {
    std::memset(dst, 0, 210u);
    float sub_max[16]{};
    float global_max = 0.0f;
    for (int sb = 0; sb < 16; ++sb) {
        float m = 0.0f;
        for (int i = 0; i < 16; ++i) {
            m = std::max(m, std::fabs(src[sb * 16 + i]));
        }
        sub_max[sb] = m;
        global_max  = std::max(global_max, m);
    }

    const uint16_t d_h   = f32_to_f16((global_max > 0.0f) ? (global_max / (31.0f * 127.0f)) : 0.0f);
    const float    d_eff = f16_to_f32(d_h);
    write_le16(dst + 208, d_h);

    auto* scales = reinterpret_cast<int8_t*>(dst + 192);
    std::array<uint8_t, 256> u6{};
    for (int sb = 0; sb < 16; ++sb) {
        const int sc_i = (d_eff > 0.0f)
                             ? std::clamp<int>(static_cast<int>(std::lround((sub_max[sb] / 31.0f) / d_eff)), 1, 127)
                             : 0;
        scales[sb] = static_cast<int8_t>(sc_i);
        const float step = d_eff * static_cast<float>(sc_i);
        for (int i = 0; i < 16; ++i) {
            const int q = (step > 0.0f)
                              ? std::clamp<int>(static_cast<int>(std::lround(src[sb * 16 + i] / step)) + 32, 0, 63)
                              : 32;
            u6[static_cast<size_t>(sb * 16 + i)] = static_cast<uint8_t>(q);
        }
    }

    uint8_t* ql = dst;
    uint8_t* qh = dst + 128;
    for (int h = 0; h < 2; ++h) {
        uint8_t* ql_p = ql + 64 * h;
        uint8_t* qh_p = qh + 32 * h;
        const int base = 128 * h;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = u6[static_cast<size_t>(base + l + 0)];
            const uint8_t q2 = u6[static_cast<size_t>(base + l + 32)];
            const uint8_t q3 = u6[static_cast<size_t>(base + l + 64)];
            const uint8_t q4 = u6[static_cast<size_t>(base + l + 96)];
            ql_p[l]      = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
            ql_p[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
            qh_p[l]      = static_cast<uint8_t>(((q1 >> 4) & 3u) |
                                                (((q2 >> 4) & 3u) << 2) |
                                                (((q3 >> 4) & 3u) << 4) |
                                                (((q4 >> 4) & 3u) << 6));
        }
    }
}

void quantize_q8_0_block(const float* src, uint8_t* dst) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = std::max(amax, std::fabs(src[i]));
    }
    const uint16_t d_h   = f32_to_f16((amax > 0.0f) ? (amax / 127.0f) : 0.0f);
    const float    d_eff = f16_to_f32(d_h);
    write_le16(dst, d_h);
    auto* qs = reinterpret_cast<int8_t*>(dst + 2);
    for (int i = 0; i < 32; ++i) {
        qs[i] = (d_eff > 0.0f)
                    ? static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(src[i] / d_eff)), -127, 127))
                    : 0;
    }
}

std::vector<uint8_t> quantize_matrix(
    QuantId quant,
    uint32_t rows,
    uint32_t cols,
    const std::vector<float>& weights) {
    const uint64_t row_b = raw_gguf_row_bytes(quant, cols);
    std::vector<uint8_t> out(static_cast<size_t>(row_b * rows), 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* src_row = weights.data() + static_cast<size_t>(r) * cols;
        uint8_t*     dst_row = out.data() + static_cast<size_t>(r) * row_b;
        switch (quant) {
            case QuantId::Q4_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    quantize_q4k_block(src_row + b * 256u, dst_row + b * 144u);
                }
                break;
            case QuantId::Q5_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    quantize_q5k_block(src_row + b * 256u, dst_row + b * 176u);
                }
                break;
            case QuantId::Q6_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    quantize_q6k_block(src_row + b * 256u, dst_row + b * 210u);
                }
                break;
            case QuantId::Q8_0:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    quantize_q8_0_block(src_row + b * 32u, dst_row + b * 34u);
                }
                break;
            case QuantId::BF16:
                for (uint32_t c = 0u; c < cols; ++c) {
                    write_le16(dst_row + c * 2u, f32_to_bf16(src_row[c]));
                }
                break;
            case QuantId::F16:
                for (uint32_t c = 0u; c < cols; ++c) {
                    write_le16(dst_row + c * 2u, f32_to_f16(src_row[c]));
                }
                break;
            default:
                break;
        }
    }
    return out;
}

class BinaryWriter {
public:
    template <typename T>
    void write_le(T v) {
        const size_t pos = buf_.size();
        buf_.resize(pos + sizeof(T));
        std::memcpy(buf_.data() + pos, &v, sizeof(T));
    }

    void write_string(std::string_view s) {
        write_le<uint64_t>(s.size());
        buf_.insert(buf_.end(), s.begin(), s.end());
    }

    void write_kv_string(std::string_view k, std::string_view v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::String));
        write_string(v);
        ++kv_count_;
    }

    void write_kv_u32(std::string_view k, uint32_t v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::Uint32));
        write_le<uint32_t>(v);
        ++kv_count_;
    }

    void write_kv_f32(std::string_view k, float v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::Float32));
        write_le<float>(v);
        ++kv_count_;
    }

    void write_kv_bool(std::string_view k, bool v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::Bool));
        write_le<uint8_t>(v ? 1u : 0u);
        ++kv_count_;
    }

    void write_kv_bool_array(std::string_view k, const std::vector<bool>& vals) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::Array));
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::Bool));
        write_le<uint64_t>(vals.size());
        for (bool b : vals) {
            write_le<uint8_t>(b ? 1u : 0u);
        }
        ++kv_count_;
    }

    void write_kv_u32_array(std::string_view k, const std::vector<uint32_t>& vals) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::Array));
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::Uint32));
        write_le<uint64_t>(vals.size());
        for (uint32_t u : vals) {
            write_le<uint32_t>(u);
        }
        ++kv_count_;
    }

    void write_kv_string_array(std::string_view k, const std::vector<std::string>& vals) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::Array));
        write_le<uint32_t>(static_cast<uint32_t>(GgufValueType::String));
        write_le<uint64_t>(vals.size());
        for (const auto& s : vals) {
            write_string(s);
        }
        ++kv_count_;
    }

    void pad_to(size_t align) {
        const size_t rem = buf_.size() % align;
        if (rem != 0u) {
            buf_.resize(buf_.size() + (align - rem), 0u);
        }
    }

    void append_bytes(std::span<const uint8_t> data) {
        buf_.insert(buf_.end(), data.begin(), data.end());
    }

    std::vector<uint8_t>& bytes() noexcept { return buf_; }
    uint64_t              kv_count() const noexcept { return kv_count_; }

private:
    std::vector<uint8_t> buf_;
    uint64_t             kv_count_ = 0u;
};

struct StagedTensor {
    std::string          name;
    std::vector<uint64_t> dims;
    GgufQuantType        qtype = GgufQuantType::F32;
    std::vector<uint8_t> data;
    uint64_t             rel_offset = 0u;
};

void rmsnorm_f64(const double* x, const float* w, double* out, uint32_t n, double eps) noexcept {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        ss += x[i] * x[i];
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
    for (uint32_t i = 0u; i < n; ++i) {
        out[i] = (x[i] * inv) * static_cast<double>(w ? w[i] : 1.0f);
    }
}

void apply_interleaved_rope_f64(double* vec, uint32_t rope_dim, uint32_t pos, double freq_base) noexcept {
    const uint32_t half = rope_dim / 2u;
    const double log_fb = std::log(freq_base);
    const double inv_rd = -2.0 / static_cast<double>(rope_dim);
    for (uint32_t i = 0u; i < half; ++i) {
        const double inv_freq = std::exp(static_cast<double>(i) * inv_rd * log_fb);
        const double theta    = static_cast<double>(pos) * inv_freq;
        const double c        = std::cos(theta);
        const double s        = std::sin(theta);
        const double x0       = vec[2u * i];
        const double x1       = vec[2u * i + 1u];
        vec[2u * i]           = x0 * c - x1 * s;
        vec[2u * i + 1u]      = x0 * s + x1 * c;
    }
}

void matvec_f64(
    const float* W,
    const double* x,
    double* y,
    uint32_t N,
    uint32_t K,
    bool fp16_wmma_input_rounding = false) noexcept {
    cpu_reference_matvec_f64(
        std::span<const float>(W, static_cast<size_t>(N) * K),
        std::span<const double>(x, K),
        std::span<double>(y, N),
        N, K, fp16_wmma_input_rounding);
}

core::Result<std::vector<float>> load_matrix_f32_cpu(
    const GgufShardedModel& gguf,
    const IFileSystem& io,
    std::string_view name,
    uint32_t expected_rows,
    uint32_t expected_cols) {
    const auto* info = gguf.find_tensor(name);
    if (info == nullptr) {
        return Status::Error(ErrorCode::CorruptFormat, "CPU ref missing tensor: " + std::string(name));
    }
    auto bytes_res = io.read_range(
        gguf.shards[info->shard_index].path, info->file_offset, static_cast<size_t>(info->byte_size));
    if (!bytes_res.ok()) {
        return bytes_res.status();
    }
    const auto& raw = bytes_res.value();

    std::vector<float> out(static_cast<size_t>(expected_rows) * expected_cols, 0.0f);
    if (info->quant_type == GgufQuantType::F32) {
        std::memcpy(out.data(), raw.data(), out.size() * sizeof(float));
        return out;
    }
    const QuantId q = quant_id_from_gguf(info->quant_type);
    const uint64_t row_b = raw_gguf_row_bytes(q, expected_cols);
    for (uint32_t r = 0u; r < expected_rows; ++r) {
        auto row_span = std::span<const uint8_t>(raw.data() + static_cast<size_t>(r) * row_b, static_cast<size_t>(row_b));
        auto dst_span = std::span<float>(out.data() + static_cast<size_t>(r) * expected_cols, expected_cols);
        if (auto st = dequantize_gguf_row_f32(q, row_span, expected_cols, dst_span); !st.ok()) {
            return st;
        }
    }
    return out;
}

} // namespace

core::Status write_toy_muse_gguf(
    const std::filesystem::path& path,
    const ToyMuseConfig& cfg) {
    if (cfg.n_layers == 0u || cfg.hidden_size == 0u || (cfg.hidden_size % 256u) != 0u ||
        cfg.ffn_size == 0u || (cfg.ffn_size % 256u) != 0u ||
        cfg.n_head_q == 0u || cfg.n_head_kv == 0u || (cfg.n_head_q % cfg.n_head_kv) != 0u ||
        cfg.head_dim == 0u || (cfg.head_dim % 32u) != 0u || cfg.vocab_size == 0u) {
        return Status::Error(ErrorCode::InvalidArgument, "invalid ToyMuseConfig dimensions");
    }

    std::vector<bool> swp = cfg.sliding_window_pattern;
    if (swp.size() != cfg.n_layers) {
        swp.assign(cfg.n_layers, false);
        for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
            swp[l] = (cfg.swa_window > 0u) && ((l % 4u) != 3u);
        }
    }

    uint64_t rng = cfg.seed ? cfg.seed : 1ull;
    const uint32_t H     = cfg.hidden_size;
    const uint32_t FFN   = cfg.ffn_size;
    const uint32_t Q_DIM = cfg.n_head_q * cfg.head_dim;
    const uint32_t K_DIM = cfg.n_head_kv * cfg.head_dim;
    const uint32_t V     = cfg.vocab_size;

    std::vector<StagedTensor> tensors;

    auto add_norm = [&](std::string name, uint32_t dim) {
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = {dim};
        t.qtype = GgufQuantType::F32;
        t.data.resize(static_cast<size_t>(dim) * sizeof(float));
        std::vector<float> vals(dim);
        for (uint32_t i = 0u; i < dim; ++i) {
            vals[i] = 1.0f + rand_scaled(rng, 0.08f);
        }
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };

    auto add_mat = [&](std::string name, uint32_t rows, uint32_t cols, QuantId quant, float scale_mult = 1.0f) {
        // Ensure K-quants only used when cols % 256 == 0
        if ((quant == QuantId::Q4_K || quant == QuantId::Q5_K || quant == QuantId::Q6_K) && (cols % 256u) != 0u) {
            quant = QuantId::Q8_0;
        }
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        const float std_w = scale_mult / std::sqrt(static_cast<float>(cols));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = rand_scaled(rng, std_w);
        }
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = {cols, rows}; // GGUF [ne0 = cols, ne1 = rows]
        t.qtype = quant_id_to_gguf(quant);
        t.data  = quantize_matrix(quant, rows, cols, w);
        tensors.push_back(std::move(t));
    };

    const QuantId embd_q = cfg.mixed_quants ? QuantId::Q8_0 : QuantId::Q4_K;
    const QuantId lm_q   = cfg.mixed_quants ? QuantId::Q6_K : QuantId::Q4_K;

    // Embeddings (unit-RMS token vectors with clear separation) & LM Head
    add_mat("token_embd.weight", V, H, embd_q, 1.8f);
    add_mat("output.weight", V, H, lm_q, 2.2f);
    add_norm("output_norm.weight", H);

    // Per-layer weights
    for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        // In mixed_quants mode, deliberately mix all 6 M1 quants across QKVG & SwiGLU to exercise mixed-quant fusion!
        const QuantId q_q  = cfg.mixed_quants ? ((l % 2u == 0u) ? QuantId::Q4_K : QuantId::Q5_K) : QuantId::Q4_K;
        const QuantId q_k  = cfg.mixed_quants ? QuantId::Q8_0 : QuantId::Q4_K;
        const QuantId q_v  = cfg.mixed_quants ? QuantId::BF16 : QuantId::Q4_K;
        const QuantId q_g  = cfg.mixed_quants ? QuantId::F16  : QuantId::Q4_K;
        const QuantId q_o  = cfg.mixed_quants ? ((l % 2u == 0u) ? QuantId::Q6_K : QuantId::Q4_K) : QuantId::Q4_K;
        const QuantId q_fg = cfg.mixed_quants ? QuantId::Q4_K : QuantId::Q4_K;
        const QuantId q_fu = cfg.mixed_quants ? ((l % 2u == 0u) ? QuantId::Q6_K : QuantId::Q5_K) : QuantId::Q4_K;
        const QuantId q_fd = cfg.mixed_quants ? ((l % 2u == 0u) ? QuantId::Q8_0 : QuantId::BF16) : QuantId::Q4_K;

        add_mat(p + "attn_q.weight", Q_DIM, H, q_q, 0.7f);
        add_mat(p + "attn_k.weight", K_DIM, H, q_k, 0.7f);
        add_mat(p + "attn_v.weight", K_DIM, H, q_v, 0.7f);
        add_mat(p + "attn_gate.weight", Q_DIM, H, q_g, 0.7f);
        add_mat(p + "attn_output.weight", H, Q_DIM, q_o, 0.5f);
        add_mat(p + "ffn_gate.weight", FFN, H, q_fg, 0.6f);
        add_mat(p + "ffn_up.weight", FFN, H, q_fu, 0.6f);
        add_mat(p + "ffn_down.weight", H, FFN, q_fd, 0.5f);
        add_norm(p + "attn_norm.weight", H);
        add_norm(p + "ffn_norm.weight", H);
        add_norm(p + "post_attention_norm.weight", H);
        add_norm(p + "post_ffw_norm.weight", H);
        add_norm(p + "attn_q_norm.weight", cfg.head_dim);
        add_norm(p + "attn_k_norm.weight", cfg.head_dim);
    }

    // Compute aligned relative offsets for tensor data section
    uint64_t rel_cursor = 0u;
    for (auto& t : tensors) {
        const uint64_t rem = rel_cursor % kGgufAlignment;
        if (rem != 0u) {
            rel_cursor += (kGgufAlignment - rem);
        }
        t.rel_offset = rel_cursor;
        rel_cursor  += t.data.size();
    }

    // Build KV metadata section
    BinaryWriter kv_writer;
    kv_writer.write_kv_string("general.architecture", "muse-glimmer");
    kv_writer.write_kv_string("general.name", cfg.mixed_quants ? "Toy-Muse-Mixed" : "Toy-Muse-Q4K");
    kv_writer.write_kv_u32("general.alignment", kGgufAlignment);
    kv_writer.write_kv_u32("general.file_type", cfg.mixed_quants ? 15u : 14u);

    kv_writer.write_kv_u32("muse-glimmer.block_count", cfg.n_layers);
    kv_writer.write_kv_u32("muse-glimmer.embedding_length", H);
    kv_writer.write_kv_u32("muse-glimmer.feed_forward_length", FFN);
    kv_writer.write_kv_u32("muse-glimmer.attention.head_count", cfg.n_head_q);
    kv_writer.write_kv_u32("muse-glimmer.attention.head_count_kv", cfg.n_head_kv);
    kv_writer.write_kv_u32("muse-glimmer.attention.key_length", cfg.head_dim);
    kv_writer.write_kv_u32("muse-glimmer.attention.value_length", cfg.head_dim);
    kv_writer.write_kv_u32("muse-glimmer.rope.dimension_count", cfg.head_dim);
    kv_writer.write_kv_f32("muse-glimmer.rope.freq_base", cfg.rope_freq_base);
    kv_writer.write_kv_f32("muse-glimmer.rope.freq_base_swa", cfg.rope_freq_base_swa);
    kv_writer.write_kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", cfg.rms_eps);
    kv_writer.write_kv_u32("muse-glimmer.attention.sliding_window", cfg.swa_window);
    kv_writer.write_kv_bool_array("muse-glimmer.attention.sliding_window_pattern", swp);
    kv_writer.write_kv_f32("muse-glimmer.logit_scale", cfg.logit_scale);
    kv_writer.write_kv_f32("muse-glimmer.final_logit_softcapping", cfg.final_logit_softcap);
    kv_writer.write_kv_u32("muse-glimmer.vocab_size", V);
    kv_writer.write_kv_u32("muse-glimmer.context_length", cfg.context_length);

    if (cfg.loop_metadata.has_value()) {
        kv_writer.write_kv_u32("loop.start", cfg.loop_metadata->loop_start);
        kv_writer.write_kv_u32("loop.end", cfg.loop_metadata->loop_end);
        kv_writer.write_kv_u32("loop.count", cfg.loop_metadata->loop_count);
        if (cfg.loop_metadata->max_loop_count > 0u) {
            kv_writer.write_kv_u32("loop.max_count", cfg.loop_metadata->max_loop_count);
        }
        kv_writer.write_kv_string("loop.kv_mode", loop_kv_mode_name(cfg.loop_metadata->kv_mode));
        if (cfg.loop_metadata->input_mix_alpha > 0.0f) {
            kv_writer.write_kv_f32("loop.input_mix_alpha", cfg.loop_metadata->input_mix_alpha);
        }
    }

    // Minimal clean-room BPE tokenizer metadata
    const std::vector<std::string> vocab_tokens = toy_muse_vocab(V);
    kv_writer.write_kv_string("tokenizer.model", "gpt2");
    kv_writer.write_kv_string("tokenizer.pre", "inkling2");
    kv_writer.write_kv_string_array("tokenizer.tokens", vocab_tokens);
    kv_writer.write_kv_string_array("tokenizer.merges", {"t h", "e r", "i n"});
    kv_writer.write_kv_u32("tokenizer.bos_token_id", 0u);
    kv_writer.write_kv_u32("tokenizer.eos_token_id", 1u);

    // Assemble final GGUF v3 binary
    BinaryWriter file;
    file.write_le<uint32_t>(kGgufMagicLE);
    file.write_le<uint32_t>(kGgufVersion3);
    file.write_le<uint64_t>(tensors.size());
    file.write_le<uint64_t>(kv_writer.kv_count());
    file.append_bytes(kv_writer.bytes());

    for (const auto& t : tensors) {
        file.write_string(t.name);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) {
            file.write_le<uint64_t>(d);
        }
        file.write_le<uint32_t>(static_cast<uint32_t>(t.qtype));
        file.write_le<uint64_t>(t.rel_offset);
    }

    file.pad_to(kGgufAlignment);
    const size_t data_base = file.bytes().size();
    file.bytes().resize(data_base + static_cast<size_t>(rel_cursor), 0u);
    for (const auto& t : tensors) {
        std::memcpy(file.bytes().data() + data_base + t.rel_offset, t.data.data(), t.data.size());
    }

    RealFileSystem io;
    return io.write_all(path, file.bytes());
}

std::vector<std::string> toy_muse_vocab(uint32_t vocab_size) {
    std::vector<std::string> vocab_tokens;
    vocab_tokens.reserve(vocab_size);
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        if (i == 0u) vocab_tokens.emplace_back("<|bos|>");
        else if (i == 1u) vocab_tokens.emplace_back("<|eos|>");
        else if (i < 97u) vocab_tokens.emplace_back(1, static_cast<char>(32 + (i - 2u)));
        else vocab_tokens.emplace_back("tok_" + std::to_string(i));
    }
    return vocab_tokens;
}

core::Status write_toy_dflash2_gguf(
    const std::filesystem::path& path,
    const ToyDFlash2Config& cfg) {
    if (cfg.n_layers == 0u || cfg.hidden_size == 0u || (cfg.hidden_size % 256u) != 0u ||
        cfg.ffn_size == 0u || (cfg.ffn_size % 256u) != 0u ||
        cfg.n_head_q == 0u || cfg.n_head_kv == 0u || (cfg.n_head_q % cfg.n_head_kv) != 0u ||
        cfg.head_dim == 0u || (cfg.head_dim % 32u) != 0u || cfg.vocab_size == 0u ||
        cfg.target_layers.empty() || cfg.conv_group_size == 0u ||
        (cfg.hidden_size % cfg.conv_group_size) != 0u || cfg.selector_rank == 0u) {
        return Status::Error(ErrorCode::InvalidArgument, "invalid ToyDFlash2Config dimensions");
    }

    uint64_t rng = cfg.seed ? cfg.seed : 1ull;
    const uint32_t H      = cfg.hidden_size;
    const uint32_t FFN    = cfg.ffn_size;
    const uint32_t Q_DIM  = cfg.n_head_q * cfg.head_dim;
    const uint32_t K_DIM  = cfg.n_head_kv * cfg.head_dim;
    const uint32_t V      = cfg.vocab_size;
    const uint32_t R      = cfg.selector_rank;
    const uint32_t n_taps = static_cast<uint32_t>(cfg.target_layers.size());
    const uint32_t n_grp  = H / cfg.conv_group_size;

    std::vector<StagedTensor> tensors;

    auto add_norm = [&](std::string name, uint32_t dim) {
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = {dim};
        t.qtype = GgufQuantType::F32;
        t.data.resize(static_cast<size_t>(dim) * sizeof(float));
        std::vector<float> vals(dim);
        for (uint32_t i = 0u; i < dim; ++i) {
            vals[i] = 1.0f + rand_scaled(rng, 0.08f);
        }
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };

    auto add_conv_base = [&](std::string name) {
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = {H, 2u, 2u};
        t.qtype = GgufQuantType::F32;
        std::vector<float> vals(static_cast<size_t>(4u) * H, 0.0f);
        for (uint32_t c = 0u; c < H; ++c) {
            vals[0u * H + c] = 0.85f + rand_scaled(rng, 0.05f); // stream 0, tap 0 (residual cur)
            vals[1u * H + c] = rand_scaled(rng, 0.05f);         // stream 0, tap 1 (residual prev)
            vals[2u * H + c] = 0.35f + rand_scaled(rng, 0.05f); // stream 1, tap 0 (branch cur)
            vals[3u * H + c] = rand_scaled(rng, 0.05f);         // stream 1, tap 1 (branch prev)
        }
        t.data.resize(vals.size() * sizeof(float));
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };

    auto add_mat = [&](std::string name, uint32_t rows, uint32_t cols, QuantId quant, float scale_mult = 1.0f) {
        if ((quant == QuantId::Q4_K || quant == QuantId::Q5_K || quant == QuantId::Q6_K) && (cols % 256u) != 0u) {
            quant = QuantId::Q8_0;
        }
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        const float std_w = scale_mult / std::sqrt(static_cast<float>(cols));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = rand_scaled(rng, std_w);
        }
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = {cols, rows};
        t.qtype = quant_id_to_gguf(quant);
        t.data  = quantize_matrix(quant, rows, cols, w);
        tensors.push_back(std::move(t));
    };

    const QuantId cb_q = cfg.use_q4_0_codebooks
                             ? QuantId::Q4_0
                             : (cfg.use_f16_codebooks ? QuantId::F16 : QuantId::BF16);

    // Context projection, norms, and bilinear selector weights
    add_mat("fc.weight", H, n_taps * H, QuantId::Q4_K, 0.7f);
    add_norm("enc.output_norm.weight", H);
    add_norm("output_norm.weight", H);
    add_mat("selector_hidden.weight", R, H, QuantId::BF16, 0.5f);
    add_mat("selector_predecessor.weight", V, R, cb_q, 0.5f);
    add_mat("selector_successor.weight", V, R, cb_q, 0.5f);

    for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_norm(p + "attn_norm.weight", H);
        add_norm(p + "attn_q_norm.weight", cfg.head_dim);
        add_norm(p + "attn_k_norm.weight", cfg.head_dim);
        add_mat(p + "attn_q.weight", Q_DIM, H, QuantId::Q4_K, 0.7f);
        add_mat(p + "attn_k.weight", K_DIM, H, QuantId::Q4_K, 0.7f);
        add_mat(p + "attn_v.weight", K_DIM, H, QuantId::Q4_K, 0.7f);
        add_mat(p + "attn_output.weight", H, Q_DIM, QuantId::Q4_K, 0.5f);
        add_conv_base(p + "attn_conv_base");
        add_mat(p + "attn_conv_proj.weight", 4u * n_grp, H, QuantId::BF16, 0.2f);

        add_norm(p + "ffn_norm.weight", H);
        add_mat(p + "ffn_gate.weight", FFN, H, QuantId::Q4_K, 0.6f);
        add_mat(p + "ffn_up.weight", FFN, H, QuantId::Q4_K, 0.6f);
        add_mat(p + "ffn_down.weight", H, FFN, QuantId::Q4_K, 0.5f);
        add_conv_base(p + "ffn_conv_base");
        add_mat(p + "ffn_conv_proj.weight", 4u * n_grp, H, QuantId::BF16, 0.2f);
    }

    uint64_t rel_cursor = 0u;
    for (auto& t : tensors) {
        const uint64_t rem = rel_cursor % kGgufAlignment;
        if (rem != 0u) {
            rel_cursor += (kGgufAlignment - rem);
        }
        t.rel_offset = rel_cursor;
        rel_cursor  += t.data.size();
    }

    std::vector<bool> swp(cfg.n_layers, true);
    BinaryWriter kv_writer;
    kv_writer.write_kv_string("general.architecture", "dflash");
    kv_writer.write_kv_string("general.name", "Toy-DFlash2-Q4K");
    kv_writer.write_kv_u32("general.alignment", kGgufAlignment);
    kv_writer.write_kv_u32("general.file_type", 15u);

    kv_writer.write_kv_u32("dflash.block_count", cfg.n_layers);
    kv_writer.write_kv_u32("dflash.embedding_length", H);
    kv_writer.write_kv_u32("dflash.feed_forward_length", FFN);
    kv_writer.write_kv_u32("dflash.attention.head_count", cfg.n_head_q);
    kv_writer.write_kv_u32("dflash.attention.head_count_kv", cfg.n_head_kv);
    kv_writer.write_kv_bool("dflash.attention.causal", cfg.causal);
    kv_writer.write_kv_u32("dflash.attention.key_length", cfg.head_dim);
    kv_writer.write_kv_u32("dflash.attention.value_length", cfg.head_dim);
    kv_writer.write_kv_u32("dflash.attention.sliding_window", cfg.sliding_window);
    kv_writer.write_kv_bool_array("dflash.attention.sliding_window_pattern", swp);
    kv_writer.write_kv_f32("dflash.rope.freq_base", cfg.rope_freq_base);
    kv_writer.write_kv_f32("dflash.attention.layer_norm_rms_epsilon", cfg.rms_eps);
    kv_writer.write_kv_u32("dflash.block_size", cfg.block_size);
    kv_writer.write_kv_u32("dflash.conv_kernel_size", cfg.conv_kernel_size);
    kv_writer.write_kv_u32("dflash.conv_group_size", cfg.conv_group_size);
    kv_writer.write_kv_u32("dflash.selector_rank", R);
    kv_writer.write_kv_u32("dflash.selector_top_k", cfg.selector_top_k);
    kv_writer.write_kv_u32_array("dflash.target_layers", cfg.target_layers);
    kv_writer.write_kv_u32("tokenizer.mask_token_id", cfg.mask_token_id);

    BinaryWriter file;
    file.write_le<uint32_t>(kGgufMagicLE);
    file.write_le<uint32_t>(kGgufVersion3);
    file.write_le<uint64_t>(tensors.size());
    file.write_le<uint64_t>(kv_writer.kv_count());
    file.append_bytes(kv_writer.bytes());

    for (const auto& t : tensors) {
        file.write_string(t.name);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) {
            file.write_le<uint64_t>(d);
        }
        file.write_le<uint32_t>(static_cast<uint32_t>(t.qtype));
        file.write_le<uint64_t>(t.rel_offset);
    }

    file.pad_to(kGgufAlignment);
    const size_t data_base = file.bytes().size();
    file.bytes().resize(data_base + static_cast<size_t>(rel_cursor), 0u);
    for (const auto& t : tensors) {
        std::memcpy(file.bytes().data() + data_base + t.rel_offset, t.data.data(), t.data.size());
    }

    RealFileSystem io;
    return io.write_all(path, file.bytes());
}

core::Result<CpuReferenceOutput> muse_glimmer_cpu_reference_forward(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> tokens,
    const std::optional<engine::LoopConfig>& loop_override,
    engine::kernels::KvDtype kv_k_dtype,
    engine::kernels::KvDtype kv_v_dtype,
    const engine::LoopAdapter* loop_adapter,
    bool fp16_wmma_input_rounding) {
    if (tokens.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "CPU reference requires non-empty tokens");
    }

    RealFileSystem io;
    GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.large_array_threshold  = 1024u;
    opts.validate_tensor_bounds = true;
    auto gguf_res = read_gguf_sharded(gguf_path, opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf    = gguf_res.value();
    const auto  summary = summarize_gguf_model(gguf);

    const uint32_t n_layers = summary.block_count;
    const uint32_t H        = summary.embedding_length;
    const uint32_t FFN      = summary.feed_forward_length;
    const uint32_t n_hq     = summary.head_count;
    const uint32_t n_hkv    = summary.head_count_kv;
    const uint32_t D        = summary.key_length ? summary.key_length : (H / n_hq);
    const uint32_t rope_dim = summary.rope_dimension_count ? summary.rope_dimension_count : D;
    const uint32_t V        = summary.vocab_size;
    const uint32_t swa_win  = summary.sliding_window;
    const double   eps      = summary.rms_norm_eps > 0.0 ? summary.rms_norm_eps : 1e-5;
    const double   fb       = summary.rope_freq_base > 0.0 ? summary.rope_freq_base : 500000.0;
    double         fb_swa   = fb;
    if (const auto* fbs = gguf.find_kv("muse-glimmer.rope.freq_base_swa")) {
        if (auto d = fbs->as_double(); d.has_value() && *d > 0.0) {
            fb_swa = *d;
        }
    }
    const double logit_scale = summary.logit_scale > 0.0 ? summary.logit_scale : 1.0;
    const double softcap     = summary.final_logit_softcap > 0.0 ? summary.final_logit_softcap : 0.0;

    std::vector<bool> swp(n_layers, swa_win > 0u);
    if (const auto* kv_swp = gguf.find_kv("muse-glimmer.attention.sliding_window_pattern")) {
        if (const auto* arr = kv_swp->as_array(); arr != nullptr && arr->elements.size() == n_layers) {
            for (uint32_t l = 0u; l < n_layers; ++l) {
                if (auto b = arr->elements[l].as_bool(); b.has_value()) {
                    swp[l] = *b && (swa_win > 0u);
                }
            }
        }
    }

    LoopConfig lcfg{};
    if (loop_override.has_value()) {
        lcfg = *loop_override;
    } else if (summary.loop.present) {
        lcfg.loop_start      = summary.loop.start;
        lcfg.loop_end        = summary.loop.end;
        lcfg.loop_count      = summary.loop.count;
        lcfg.max_loop_count  = summary.loop.max_count;
        lcfg.input_mix_alpha = summary.loop.has_input_mixing ? summary.loop.input_mixing : 0.0f;
        lcfg.halt_threshold  = summary.loop.halt_threshold;
        if (auto m = parse_loop_kv_mode(summary.loop.kv_mode); m.has_value()) {
            lcfg.kv_mode = *m;
        }
    }
    if (!loop_override.has_value() && loop_adapter != nullptr && loop_adapter->valid()) {
        auto merged = loop_adapter->resolve_loop_config(lcfg, n_layers);
        if (!merged.ok()) {
            return merged.status();
        }
        lcfg = merged.value();
    }
    if (auto st = lcfg.validate(n_layers); !st.ok()) {
        return st;
    }

    struct Step { uint32_t layer; uint32_t iter; uint32_t kv_slot; };
    std::vector<Step> schedule;
    if (!lcfg.is_active()) {
        for (uint32_t l = 0u; l < n_layers; ++l) {
            schedule.push_back({l, 0u, l});
        }
    } else {
        for (uint32_t l = 0u; l < lcfg.loop_start; ++l) {
            schedule.push_back({l, 0u, lcfg.kv_slot_for(l, 0u, n_layers)});
        }
        for (uint32_t it = 0u; it < lcfg.loop_count; ++it) {
            for (uint32_t l = lcfg.loop_start; l < lcfg.loop_end; ++l) {
                schedule.push_back({l, it, lcfg.kv_slot_for(l, it, n_layers)});
            }
        }
        for (uint32_t l = lcfg.loop_end; l < n_layers; ++l) {
            schedule.push_back({l, 0u, lcfg.kv_slot_for(l, 0u, n_layers)});
        }
    }

    // Load all dequantized matrices from GGUF
    auto W_embd_r = load_matrix_f32_cpu(gguf, io, "token_embd.weight", V, H);
    if (!W_embd_r.ok()) return W_embd_r.status();
    const std::string lm_name = gguf.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    auto W_lm_r = load_matrix_f32_cpu(gguf, io, lm_name, V, H);
    if (!W_lm_r.ok()) return W_lm_r.status();
    auto out_norm_r = load_matrix_f32_cpu(gguf, io, "output_norm.weight", 1u, H);
    if (!out_norm_r.ok()) return out_norm_r.status();

    struct LayerW {
        std::vector<float> attn_norm, post_attn_norm, ffn_norm, post_ffw_norm, q_norm, k_norm;
        std::vector<float> Wq, Wk, Wv, Wgate, Wo, Wfg, Wfu, Wfd;
        bool has_gate = false;
    };
    std::vector<LayerW> layers(n_layers);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& lw = layers[l];
        auto r_an  = load_matrix_f32_cpu(gguf, io, p + "attn_norm.weight", 1u, H);
        auto r_pan = load_matrix_f32_cpu(gguf, io, p + "post_attention_norm.weight", 1u, H);
        auto r_fn  = load_matrix_f32_cpu(gguf, io, p + "ffn_norm.weight", 1u, H);
        auto r_pfn = load_matrix_f32_cpu(gguf, io, p + "post_ffw_norm.weight", 1u, H);
        auto r_qn  = load_matrix_f32_cpu(gguf, io, p + "attn_q_norm.weight", 1u, D);
        auto r_kn  = load_matrix_f32_cpu(gguf, io, p + "attn_k_norm.weight", 1u, D);
        auto r_wq  = load_matrix_f32_cpu(gguf, io, p + "attn_q.weight", n_hq * D, H);
        auto r_wk  = load_matrix_f32_cpu(gguf, io, p + "attn_k.weight", n_hkv * D, H);
        auto r_wv  = load_matrix_f32_cpu(gguf, io, p + "attn_v.weight", n_hkv * D, H);
        auto r_wo  = load_matrix_f32_cpu(gguf, io, p + "attn_output.weight", H, n_hq * D);
        auto r_fg  = load_matrix_f32_cpu(gguf, io, p + "ffn_gate.weight", FFN, H);
        auto r_fu  = load_matrix_f32_cpu(gguf, io, p + "ffn_up.weight", FFN, H);
        auto r_fd  = load_matrix_f32_cpu(gguf, io, p + "ffn_down.weight", H, FFN);
        if (!r_an.ok() || !r_pan.ok() || !r_fn.ok() || !r_pfn.ok() || !r_qn.ok() || !r_kn.ok() ||
            !r_wq.ok() || !r_wk.ok() || !r_wv.ok() || !r_wo.ok() || !r_fg.ok() || !r_fu.ok() || !r_fd.ok()) {
            return Status::Error(ErrorCode::CorruptFormat, "CPU ref failed loading layer " + std::to_string(l));
        }
        lw.attn_norm      = std::move(r_an.value());
        lw.post_attn_norm = std::move(r_pan.value());
        lw.ffn_norm       = std::move(r_fn.value());
        lw.post_ffw_norm  = std::move(r_pfn.value());
        lw.q_norm         = std::move(r_qn.value());
        lw.k_norm         = std::move(r_kn.value());
        lw.Wq             = std::move(r_wq.value());
        lw.Wk             = std::move(r_wk.value());
        lw.Wv             = std::move(r_wv.value());
        lw.Wo             = std::move(r_wo.value());
        lw.Wfg            = std::move(r_fg.value());
        lw.Wfu            = std::move(r_fu.value());
        lw.Wfd            = std::move(r_fd.value());
        if (gguf.find_tensor(p + "attn_gate.weight") != nullptr) {
            auto r_wg = load_matrix_f32_cpu(gguf, io, p + "attn_gate.weight", n_hq * D, H);
            if (!r_wg.ok()) return r_wg.status();
            lw.Wgate    = std::move(r_wg.value());
            lw.has_gate = true;
        }
    }

    const uint32_t T          = static_cast<uint32_t>(tokens.size());
    const uint32_t gqa_ratio  = n_hq / n_hkv;
    const double   attn_sc    = 1.0 / std::sqrt(static_cast<double>(D));
    const uint32_t n_kv_slots = lcfg.total_kv_layer_slots(n_layers);

    // Per-kv-slot K/V cache [kv_slot][t * n_hkv * D + h * D + d]
    std::vector<std::vector<double>> k_cache(n_kv_slots, std::vector<double>(static_cast<size_t>(T) * n_hkv * D, 0.0));
    std::vector<std::vector<double>> v_cache(n_kv_slots, std::vector<double>(static_cast<size_t>(T) * n_hkv * D, 0.0));

    // Layer-major chunk evaluation matches GPU prefill(T) identically for BOTH PerIter & Shared KV modes!
    CpuReferenceOutput out{};
    out.all_logits_f32.resize(static_cast<size_t>(T) * V, 0.0f);
    out.argmax_per_pos.resize(T, -1);

    std::vector<std::vector<double>> res_all(T, std::vector<double>(H, 0.0));
    std::vector<std::vector<float>>  loop_entry_all(T, std::vector<float>(H, 0.0f));
    std::vector<float>               loop_res_f32(H, 0.0f);
    std::vector<double>              norm(H), q(n_hq * D), k(n_hkv * D), v(n_hkv * D), gate(n_hq * D);
    std::vector<double>              attn_out(n_hq * D), sub(H), sub_norm(H), ffn_g(FFN), ffn_u(FFN), ffn_h(FFN), logits(V);
    std::vector<std::vector<double>> q_chunk(T, std::vector<double>(n_hq * D, 0.0));
    std::vector<std::vector<double>> gate_chunk(T, std::vector<double>(n_hq * D, 0.0));

    for (uint32_t pos = 0u; pos < T; ++pos) {
        const int32_t tid = tokens[pos];
        if (tid < 0 || static_cast<uint32_t>(tid) >= V) {
            return Status::Error(ErrorCode::InvalidArgument, "CPU ref token ID out of vocab range");
        }
        const float* emb = W_embd_r.value().data() + static_cast<size_t>(tid) * H;
        for (uint32_t i = 0u; i < H; ++i) {
            res_all[pos][i] = static_cast<double>(emb[i]);
        }
        // Muse-Glimmer scaleless embed_norm (weightless RMSNorm on token embeddings before Layer 0)
        rmsnorm_f64(res_all[pos].data(), nullptr, res_all[pos].data(), H, eps);
    }

    for (const auto& step : schedule) {
        const auto&  lw     = layers[step.layer];
        const bool   is_swa = swp[step.layer];
        const double cur_fb = is_swa ? fb_swa : fb;

        // Pass 1 across chunk: loop conditioning + pre-norm + QKV/Gate + RoPE + KV cache write
        for (uint32_t pos = 0u; pos < T; ++pos) {
            auto& res = res_all[pos];

            if (lcfg.loop_end > lcfg.loop_start && step.layer == lcfg.loop_start) {
                if (step.iter == 0u) {
                    for (uint32_t i = 0u; i < H; ++i) {
                        loop_entry_all[pos][i] = static_cast<float>(res[i]);
                    }
                }
                const bool adapter_has = (loop_adapter != nullptr && loop_adapter->has_iter(step.iter));
                const bool adapter_mix =
                    (loop_adapter != nullptr && loop_adapter->valid() && step.iter >= 1u &&
                     loop_adapter->spec().input_mix_alpha > 0.0f);
                const bool scalar_mix = (!adapter_has && !adapter_mix && step.iter >= 1u && lcfg.input_mix_alpha > 0.0f);
                if (adapter_has || adapter_mix) {
                    for (uint32_t i = 0u; i < H; ++i) {
                        loop_res_f32[i] = static_cast<float>(res[i]);
                    }
                    if (auto st = loop_adapter->apply_iter_cpu_f32(
                            step.iter, loop_res_f32, loop_entry_all[pos], 1u, static_cast<float>(eps));
                        !st.ok()) {
                        return st;
                    }
                    for (uint32_t i = 0u; i < H; ++i) {
                        res[i] = static_cast<double>(loop_res_f32[i]);
                    }
                } else if (scalar_mix) {
                    const double a = static_cast<double>(lcfg.input_mix_alpha);
                    for (uint32_t i = 0u; i < H; ++i) {
                        res[i] = (1.0 - a) * res[i] + a * static_cast<double>(loop_entry_all[pos][i]);
                    }
                }
            }

            rmsnorm_f64(res.data(), lw.attn_norm.data(), norm.data(), H, eps);
            matvec_f64(lw.Wq.data(), norm.data(), q_chunk[pos].data(), n_hq * D, H, fp16_wmma_input_rounding);
            matvec_f64(lw.Wk.data(), norm.data(), k.data(), n_hkv * D, H, fp16_wmma_input_rounding);
            matvec_f64(lw.Wv.data(), norm.data(), v.data(), n_hkv * D, H, fp16_wmma_input_rounding);
            if (lw.has_gate) {
                matvec_f64(lw.Wgate.data(), norm.data(), gate_chunk[pos].data(), n_hq * D, H, fp16_wmma_input_rounding);
            }
            if (fp16_wmma_input_rounding) {
                cpu_reference_round_fp16_inplace(q_chunk[pos]);
                cpu_reference_round_fp16_inplace(k);
                cpu_reference_round_fp16_inplace(v);
                if (lw.has_gate) {
                    cpu_reference_round_fp16_inplace(gate_chunk[pos]);
                }
            }

            for (uint32_t h = 0u; h < n_hq; ++h) {
                rmsnorm_f64(q_chunk[pos].data() + h * D, lw.q_norm.data(), q_chunk[pos].data() + h * D, D, eps);
                if (is_swa) {
                    apply_interleaved_rope_f64(q_chunk[pos].data() + h * D, rope_dim, pos, cur_fb);
                }
            }
            if (fp16_wmma_input_rounding) {
                cpu_reference_round_fp16_inplace(q_chunk[pos]);
            }
            for (uint32_t h = 0u; h < n_hkv; ++h) {
                rmsnorm_f64(k.data() + h * D, lw.k_norm.data(), k.data() + h * D, D, eps);
                if (is_swa) {
                    apply_interleaved_rope_f64(k.data() + h * D, rope_dim, pos, cur_fb);
                }
                const size_t off = (static_cast<size_t>(pos) * n_hkv + h) * D;
                if (is_valid_kv_dtype(kv_k_dtype)) {
                    std::vector<float> kf(D), kdq(D);
                    for (uint32_t d = 0u; d < D; ++d) {
                        const float kv_val = static_cast<float>(k[h * D + d]);
                        kf[d] = fp16_wmma_input_rounding ? kv_val : f16_to_f32(f32_to_f16(kv_val));
                    }
                    std::vector<uint8_t> tmp(static_cast<size_t>(kv_block_bytes(kv_k_dtype, 1u, D)), 0u);
                    (void)kv_quantize_vec_cpu(kv_k_dtype, 1u, D, 0u, 0u, 0u, kf, tmp);
                    (void)kv_dequantize_vec_cpu(kv_k_dtype, 1u, D, 0u, 0u, 0u, tmp, kdq);
                    for (uint32_t d = 0u; d < D; ++d) k_cache[step.kv_slot][off + d] = static_cast<double>(kdq[d]);
                } else {
                    std::memcpy(k_cache[step.kv_slot].data() + off, k.data() + h * D, D * sizeof(double));
                }
                if (is_valid_kv_dtype(kv_v_dtype)) {
                    std::vector<float> vf(D), vdq(D);
                    for (uint32_t d = 0u; d < D; ++d) vf[d] = f16_to_f32(f32_to_f16(static_cast<float>(v[h * D + d])));
                    std::vector<uint8_t> tmp(static_cast<size_t>(kv_block_bytes(kv_v_dtype, 1u, D)), 0u);
                    (void)kv_quantize_vec_cpu(kv_v_dtype, 1u, D, 0u, 0u, 0u, vf, tmp);
                    (void)kv_dequantize_vec_cpu(kv_v_dtype, 1u, D, 0u, 0u, 0u, tmp, vdq);
                    for (uint32_t d = 0u; d < D; ++d) v_cache[step.kv_slot][off + d] = static_cast<double>(vdq[d]);
                } else {
                    std::memcpy(v_cache[step.kv_slot].data() + off, v.data() + h * D, D * sizeof(double));
                }
            }
        }

        // Pass 2 across chunk: causal SWA attention + W_o + FFN
        for (uint32_t pos = 0u; pos < T; ++pos) {
            auto& res = res_all[pos];
            const uint32_t kv_start = (is_swa && pos >= swa_win) ? (pos - swa_win + 1u) : 0u;
            const uint32_t kv_end   = pos + 1u;
            std::vector<double> scores(kv_end - kv_start, 0.0);

            for (uint32_t hq = 0u; hq < n_hq; ++hq) {
                const uint32_t hkv = hq / gqa_ratio;
                const double*  qh  = q_chunk[pos].data() + hq * D;
                double max_s = -std::numeric_limits<double>::infinity();
                for (uint32_t p = kv_start; p < kv_end; ++p) {
                    const double* kh = k_cache[step.kv_slot].data() + (static_cast<size_t>(p) * n_hkv + hkv) * D;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) {
                        dot += qh[d] * kh[d];
                    }
                    const double sc = dot * attn_sc;
                    scores[p - kv_start] = sc;
                    if (sc > max_s) max_s = sc;
                }
                double sum_e = 0.0;
                for (double& sc : scores) {
                    sc = std::exp(sc - max_s);
                    sum_e += sc;
                }
                double* oh = attn_out.data() + hq * D;
                std::fill(oh, oh + D, 0.0);
                for (uint32_t p = kv_start; p < kv_end; ++p) {
                    const double w = scores[p - kv_start] / sum_e;
                    const double* vh = v_cache[step.kv_slot].data() + (static_cast<size_t>(p) * n_hkv + hkv) * D;
                    for (uint32_t d = 0u; d < D; ++d) {
                        oh[d] += w * vh[d];
                    }
                }
                if (lw.has_gate) {
                    const double* gh = gate_chunk[pos].data() + hq * D;
                    for (uint32_t d = 0u; d < D; ++d) {
                        const double sig = 1.0 / (1.0 + std::exp(-gh[d]));
                        oh[d] *= sig;
                    }
                }
            }

            matvec_f64(lw.Wo.data(), attn_out.data(), sub.data(), H, n_hq * D, fp16_wmma_input_rounding);
            rmsnorm_f64(sub.data(), lw.post_attn_norm.data(), sub_norm.data(), H, eps);
            for (uint32_t i = 0u; i < H; ++i) {
                res[i] += sub_norm[i];
            }

            rmsnorm_f64(res.data(), lw.ffn_norm.data(), norm.data(), H, eps);
            matvec_f64(lw.Wfg.data(), norm.data(), ffn_g.data(), FFN, H, fp16_wmma_input_rounding);
            matvec_f64(lw.Wfu.data(), norm.data(), ffn_u.data(), FFN, H, fp16_wmma_input_rounding);
            for (uint32_t i = 0u; i < FFN; ++i) {
                const double g = ffn_g[i];
                const double silu = g / (1.0 + std::exp(-g));
                ffn_h[i] = silu * ffn_u[i];
            }
            matvec_f64(lw.Wfd.data(), ffn_h.data(), sub.data(), H, FFN, fp16_wmma_input_rounding);
            rmsnorm_f64(sub.data(), lw.post_ffw_norm.data(), sub_norm.data(), H, eps);
            for (uint32_t i = 0u; i < H; ++i) {
                res[i] += sub_norm[i];
            }
        }
    }

    for (uint32_t pos = 0u; pos < T; ++pos) {
        rmsnorm_f64(res_all[pos].data(), out_norm_r.value().data(), norm.data(), H, eps);
        matvec_f64(W_lm_r.value().data(), norm.data(), logits.data(), V, H, fp16_wmma_input_rounding);

        int32_t best_id = 0;
        float   best_v  = -std::numeric_limits<float>::infinity();
        float*  dst_row = out.all_logits_f32.data() + static_cast<size_t>(pos) * V;
        for (uint32_t v_idx = 0u; v_idx < V; ++v_idx) {
            double x = logits[v_idx] * logit_scale;
            if (softcap > 0.0) {
                x = softcap * std::tanh(x / softcap);
            }
            const float xf = static_cast<float>(x);
            dst_row[v_idx] = xf;
            if (xf > best_v) {
                best_v  = xf;
                best_id = static_cast<int32_t>(v_idx);
            }
        }
        out.argmax_per_pos[pos] = best_id;
    }

    out.last_logits_f32.assign(
        out.all_logits_f32.end() - static_cast<std::ptrdiff_t>(V),
        out.all_logits_f32.end());
    return out;
}

core::Result<std::vector<int32_t>> muse_glimmer_cpu_reference_greedy(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> prompt_tokens,
    uint32_t n_generate,
    std::vector<float>* out_first_step_logits,
    const std::optional<engine::LoopConfig>& loop_override,
    engine::kernels::KvDtype kv_k_dtype,
    engine::kernels::KvDtype kv_v_dtype,
    const engine::LoopAdapter* loop_adapter,
    bool fp16_wmma_input_rounding) {
    if (prompt_tokens.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "CPU greedy reference requires non-empty prompt");
    }

    RealFileSystem io;
    GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.large_array_threshold  = 1024u;
    opts.validate_tensor_bounds = true;
    auto gguf_res = read_gguf_sharded(gguf_path, opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf    = gguf_res.value();
    const auto  summary = summarize_gguf_model(gguf);

    const uint32_t n_layers = summary.block_count;
    const uint32_t H        = summary.embedding_length;
    const uint32_t FFN      = summary.feed_forward_length;
    const uint32_t n_hq     = summary.head_count;
    const uint32_t n_hkv    = summary.head_count_kv;
    const uint32_t D        = summary.key_length ? summary.key_length : (H / n_hq);
    const uint32_t rope_dim = summary.rope_dimension_count ? summary.rope_dimension_count : D;
    const uint32_t V        = summary.vocab_size;
    const uint32_t swa_win  = summary.sliding_window;
    const double   eps      = summary.rms_norm_eps > 0.0 ? summary.rms_norm_eps : 1e-5;
    const double   fb       = summary.rope_freq_base > 0.0 ? summary.rope_freq_base : 500000.0;
    double         fb_swa   = fb;
    if (const auto* fbs = gguf.find_kv("muse-glimmer.rope.freq_base_swa")) {
        if (auto d = fbs->as_double(); d.has_value() && *d > 0.0) {
            fb_swa = *d;
        }
    }
    const double logit_scale = summary.logit_scale > 0.0 ? summary.logit_scale : 1.0;
    const double softcap     = summary.final_logit_softcap > 0.0 ? summary.final_logit_softcap : 0.0;

    std::vector<bool> swp(n_layers, swa_win > 0u);
    if (const auto* kv_swp = gguf.find_kv("muse-glimmer.attention.sliding_window_pattern")) {
        if (const auto* arr = kv_swp->as_array(); arr != nullptr && arr->elements.size() == n_layers) {
            for (uint32_t l = 0u; l < n_layers; ++l) {
                if (auto b = arr->elements[l].as_bool(); b.has_value()) {
                    swp[l] = *b && (swa_win > 0u);
                }
            }
        }
    }

    LoopConfig lcfg{};
    if (loop_override.has_value()) {
        lcfg = *loop_override;
    } else if (summary.loop.present) {
        lcfg.loop_start      = summary.loop.start;
        lcfg.loop_end        = summary.loop.end;
        lcfg.loop_count      = summary.loop.count;
        lcfg.max_loop_count  = summary.loop.max_count;
        lcfg.input_mix_alpha = summary.loop.has_input_mixing ? summary.loop.input_mixing : 0.0f;
        lcfg.halt_threshold  = summary.loop.halt_threshold;
        if (auto m = parse_loop_kv_mode(summary.loop.kv_mode); m.has_value()) {
            lcfg.kv_mode = *m;
        }
    }
    if (!loop_override.has_value() && loop_adapter != nullptr && loop_adapter->valid()) {
        auto merged = loop_adapter->resolve_loop_config(lcfg, n_layers);
        if (!merged.ok()) {
            return merged.status();
        }
        lcfg = merged.value();
    }
    if (auto st = lcfg.validate(n_layers); !st.ok()) {
        return st;
    }

    struct Step { uint32_t layer; uint32_t iter; uint32_t kv_slot; };
    std::vector<Step> schedule;
    if (!lcfg.is_active()) {
        for (uint32_t l = 0u; l < n_layers; ++l) {
            schedule.push_back({l, 0u, l});
        }
    } else {
        for (uint32_t l = 0u; l < lcfg.loop_start; ++l) {
            schedule.push_back({l, 0u, lcfg.kv_slot_for(l, 0u, n_layers)});
        }
        for (uint32_t it = 0u; it < lcfg.loop_count; ++it) {
            for (uint32_t l = lcfg.loop_start; l < lcfg.loop_end; ++l) {
                schedule.push_back({l, it, lcfg.kv_slot_for(l, it, n_layers)});
            }
        }
        for (uint32_t l = lcfg.loop_end; l < n_layers; ++l) {
            schedule.push_back({l, 0u, lcfg.kv_slot_for(l, 0u, n_layers)});
        }
    }

    auto W_embd_r = load_matrix_f32_cpu(gguf, io, "token_embd.weight", V, H);
    if (!W_embd_r.ok()) return W_embd_r.status();
    const std::string lm_name = gguf.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    auto W_lm_r = load_matrix_f32_cpu(gguf, io, lm_name, V, H);
    if (!W_lm_r.ok()) return W_lm_r.status();
    auto out_norm_r = load_matrix_f32_cpu(gguf, io, "output_norm.weight", 1u, H);
    if (!out_norm_r.ok()) return out_norm_r.status();

    struct LayerW {
        std::vector<float> attn_norm, post_attn_norm, ffn_norm, post_ffw_norm, q_norm, k_norm;
        std::vector<float> Wq, Wk, Wv, Wgate, Wo, Wfg, Wfu, Wfd;
        bool has_gate = false;
    };
    std::vector<LayerW> layers(n_layers);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& lw = layers[l];
        auto r_an  = load_matrix_f32_cpu(gguf, io, p + "attn_norm.weight", 1u, H);
        auto r_pan = load_matrix_f32_cpu(gguf, io, p + "post_attention_norm.weight", 1u, H);
        auto r_fn  = load_matrix_f32_cpu(gguf, io, p + "ffn_norm.weight", 1u, H);
        auto r_pfn = load_matrix_f32_cpu(gguf, io, p + "post_ffw_norm.weight", 1u, H);
        auto r_qn  = load_matrix_f32_cpu(gguf, io, p + "attn_q_norm.weight", 1u, D);
        auto r_kn  = load_matrix_f32_cpu(gguf, io, p + "attn_k_norm.weight", 1u, D);
        auto r_wq  = load_matrix_f32_cpu(gguf, io, p + "attn_q.weight", n_hq * D, H);
        auto r_wk  = load_matrix_f32_cpu(gguf, io, p + "attn_k.weight", n_hkv * D, H);
        auto r_wv  = load_matrix_f32_cpu(gguf, io, p + "attn_v.weight", n_hkv * D, H);
        auto r_wo  = load_matrix_f32_cpu(gguf, io, p + "attn_output.weight", H, n_hq * D);
        auto r_fg  = load_matrix_f32_cpu(gguf, io, p + "ffn_gate.weight", FFN, H);
        auto r_fu  = load_matrix_f32_cpu(gguf, io, p + "ffn_up.weight", FFN, H);
        auto r_fd  = load_matrix_f32_cpu(gguf, io, p + "ffn_down.weight", H, FFN);
        if (!r_an.ok() || !r_pan.ok() || !r_fn.ok() || !r_pfn.ok() || !r_qn.ok() || !r_kn.ok() ||
            !r_wq.ok() || !r_wk.ok() || !r_wv.ok() || !r_wo.ok() || !r_fg.ok() || !r_fu.ok() || !r_fd.ok()) {
            return Status::Error(ErrorCode::CorruptFormat, "CPU ref failed loading layer " + std::to_string(l));
        }
        lw.attn_norm      = std::move(r_an.value());
        lw.post_attn_norm = std::move(r_pan.value());
        lw.ffn_norm       = std::move(r_fn.value());
        lw.post_ffw_norm  = std::move(r_pfn.value());
        lw.q_norm         = std::move(r_qn.value());
        lw.k_norm         = std::move(r_kn.value());
        lw.Wq             = std::move(r_wq.value());
        lw.Wk             = std::move(r_wk.value());
        lw.Wv             = std::move(r_wv.value());
        lw.Wo             = std::move(r_wo.value());
        lw.Wfg            = std::move(r_fg.value());
        lw.Wfu            = std::move(r_fu.value());
        lw.Wfd            = std::move(r_fd.value());
        if (gguf.find_tensor(p + "attn_gate.weight") != nullptr) {
            auto r_wg = load_matrix_f32_cpu(gguf, io, p + "attn_gate.weight", n_hq * D, H);
            if (!r_wg.ok()) return r_wg.status();
            lw.Wgate    = std::move(r_wg.value());
            lw.has_gate = true;
        }
    }

    const uint32_t P          = static_cast<uint32_t>(prompt_tokens.size());
    const uint32_t max_len    = P + n_generate;
    const uint32_t gqa_ratio  = n_hq / n_hkv;
    const double   attn_sc    = 1.0 / std::sqrt(static_cast<double>(D));
    const uint32_t n_kv_slots = lcfg.total_kv_layer_slots(n_layers);

    std::vector<std::vector<double>> k_cache(n_kv_slots, std::vector<double>(static_cast<size_t>(max_len) * n_hkv * D, 0.0));
    std::vector<std::vector<double>> v_cache(n_kv_slots, std::vector<double>(static_cast<size_t>(max_len) * n_hkv * D, 0.0));

    std::vector<float>  loop_res_f32(H, 0.0f);
    std::vector<double> norm(H), k(n_hkv * D), v(n_hkv * D), attn_out(n_hq * D), sub(H), sub_norm(H);
    std::vector<double> ffn_g(FFN), ffn_u(FFN), ffn_h(FFN), logits(V);

    auto run_chunk = [&](std::span<const int32_t> chunk, uint32_t start_pos, std::vector<float>* out_last_logits)
        -> core::Result<int32_t> {
        const uint32_t C = static_cast<uint32_t>(chunk.size());
        std::vector<std::vector<double>> res_all(C, std::vector<double>(H, 0.0));
        std::vector<std::vector<float>>  loop_entry_all(C, std::vector<float>(H, 0.0f));
        std::vector<std::vector<double>> q_chunk(C, std::vector<double>(n_hq * D, 0.0));
        std::vector<std::vector<double>> gate_chunk(C, std::vector<double>(n_hq * D, 0.0));

        for (uint32_t ci = 0u; ci < C; ++ci) {
            const int32_t tid = chunk[ci];
            if (tid < 0 || static_cast<uint32_t>(tid) >= V) {
                return Status::Error(ErrorCode::InvalidArgument, "CPU ref token ID out of vocab range");
            }
            const float* emb = W_embd_r.value().data() + static_cast<size_t>(tid) * H;
            for (uint32_t i = 0u; i < H; ++i) {
                res_all[ci][i] = static_cast<double>(emb[i]);
            }
            rmsnorm_f64(res_all[ci].data(), nullptr, res_all[ci].data(), H, eps);
        }

        for (const auto& step : schedule) {
            const auto&  lw     = layers[step.layer];
            const bool   is_swa = swp[step.layer];
            const double cur_fb = is_swa ? fb_swa : fb;

            for (uint32_t ci = 0u; ci < C; ++ci) {
                const uint32_t pos = start_pos + ci;
                auto& res = res_all[ci];

                if (lcfg.loop_end > lcfg.loop_start && step.layer == lcfg.loop_start) {
                    if (step.iter == 0u) {
                        for (uint32_t i = 0u; i < H; ++i) {
                            loop_entry_all[ci][i] = static_cast<float>(res[i]);
                        }
                    }
                    const bool adapter_has = (loop_adapter != nullptr && loop_adapter->has_iter(step.iter));
                    const bool adapter_mix =
                        (loop_adapter != nullptr && loop_adapter->valid() && step.iter >= 1u &&
                         loop_adapter->spec().input_mix_alpha > 0.0f);
                    const bool scalar_mix =
                        (!adapter_has && !adapter_mix && step.iter >= 1u && lcfg.input_mix_alpha > 0.0f);
                    if (adapter_has || adapter_mix) {
                        for (uint32_t i = 0u; i < H; ++i) {
                            loop_res_f32[i] = static_cast<float>(res[i]);
                        }
                        if (auto st = loop_adapter->apply_iter_cpu_f32(
                                step.iter, loop_res_f32, loop_entry_all[ci], 1u, static_cast<float>(eps));
                            !st.ok()) {
                            return st;
                        }
                        for (uint32_t i = 0u; i < H; ++i) {
                            res[i] = static_cast<double>(loop_res_f32[i]);
                        }
                    } else if (scalar_mix) {
                        const double a = static_cast<double>(lcfg.input_mix_alpha);
                        for (uint32_t i = 0u; i < H; ++i) {
                            res[i] = (1.0 - a) * res[i] + a * static_cast<double>(loop_entry_all[ci][i]);
                        }
                    }
                }

                rmsnorm_f64(res.data(), lw.attn_norm.data(), norm.data(), H, eps);
                matvec_f64(lw.Wq.data(), norm.data(), q_chunk[ci].data(), n_hq * D, H, fp16_wmma_input_rounding);
                matvec_f64(lw.Wk.data(), norm.data(), k.data(), n_hkv * D, H, fp16_wmma_input_rounding);
                matvec_f64(lw.Wv.data(), norm.data(), v.data(), n_hkv * D, H, fp16_wmma_input_rounding);
                if (lw.has_gate) {
                    matvec_f64(lw.Wgate.data(), norm.data(), gate_chunk[ci].data(), n_hq * D, H, fp16_wmma_input_rounding);
                }
                if (fp16_wmma_input_rounding) {
                    cpu_reference_round_fp16_inplace(q_chunk[ci]);
                    cpu_reference_round_fp16_inplace(k);
                    cpu_reference_round_fp16_inplace(v);
                    if (lw.has_gate) {
                        cpu_reference_round_fp16_inplace(gate_chunk[ci]);
                    }
                }
                for (uint32_t h = 0u; h < n_hq; ++h) {
                    rmsnorm_f64(q_chunk[ci].data() + h * D, lw.q_norm.data(), q_chunk[ci].data() + h * D, D, eps);
                    if (is_swa) {
                        apply_interleaved_rope_f64(q_chunk[ci].data() + h * D, rope_dim, pos, cur_fb);
                    }
                }
                if (fp16_wmma_input_rounding) {
                    cpu_reference_round_fp16_inplace(q_chunk[ci]);
                }
                for (uint32_t h = 0u; h < n_hkv; ++h) {
                    rmsnorm_f64(k.data() + h * D, lw.k_norm.data(), k.data() + h * D, D, eps);
                    if (is_swa) {
                        apply_interleaved_rope_f64(k.data() + h * D, rope_dim, pos, cur_fb);
                    }
                    const size_t off = (static_cast<size_t>(pos) * n_hkv + h) * D;
                    if (is_valid_kv_dtype(kv_k_dtype)) {
                        std::vector<float> kf(D), kdq(D);
                        for (uint32_t d = 0u; d < D; ++d) {
                            const float kv_val = static_cast<float>(k[h * D + d]);
                            kf[d] = fp16_wmma_input_rounding ? kv_val : f16_to_f32(f32_to_f16(kv_val));
                        }
                        std::vector<uint8_t> tmp(static_cast<size_t>(kv_block_bytes(kv_k_dtype, 1u, D)), 0u);
                        (void)kv_quantize_vec_cpu(kv_k_dtype, 1u, D, 0u, 0u, 0u, kf, tmp);
                        (void)kv_dequantize_vec_cpu(kv_k_dtype, 1u, D, 0u, 0u, 0u, tmp, kdq);
                        for (uint32_t d = 0u; d < D; ++d) k_cache[step.kv_slot][off + d] = static_cast<double>(kdq[d]);
                    } else {
                        std::memcpy(k_cache[step.kv_slot].data() + off, k.data() + h * D, D * sizeof(double));
                    }
                    if (is_valid_kv_dtype(kv_v_dtype)) {
                        std::vector<float> vf(D), vdq(D);
                        for (uint32_t d = 0u; d < D; ++d) vf[d] = f16_to_f32(f32_to_f16(static_cast<float>(v[h * D + d])));
                        std::vector<uint8_t> tmp(static_cast<size_t>(kv_block_bytes(kv_v_dtype, 1u, D)), 0u);
                        (void)kv_quantize_vec_cpu(kv_v_dtype, 1u, D, 0u, 0u, 0u, vf, tmp);
                        (void)kv_dequantize_vec_cpu(kv_v_dtype, 1u, D, 0u, 0u, 0u, tmp, vdq);
                        for (uint32_t d = 0u; d < D; ++d) v_cache[step.kv_slot][off + d] = static_cast<double>(vdq[d]);
                    } else {
                        std::memcpy(v_cache[step.kv_slot].data() + off, v.data() + h * D, D * sizeof(double));
                    }
                }
            }

            for (uint32_t ci = 0u; ci < C; ++ci) {
                const uint32_t pos = start_pos + ci;
                auto& res = res_all[ci];
                const uint32_t kv_start = (is_swa && pos >= swa_win) ? (pos - swa_win + 1u) : 0u;
                const uint32_t kv_end   = pos + 1u;
                std::vector<double> scores(kv_end - kv_start, 0.0);

                for (uint32_t hq = 0u; hq < n_hq; ++hq) {
                    const uint32_t hkv = hq / gqa_ratio;
                    const double*  qh  = q_chunk[ci].data() + hq * D;
                    double max_s = -std::numeric_limits<double>::infinity();
                    for (uint32_t p = kv_start; p < kv_end; ++p) {
                        const double* kh = k_cache[step.kv_slot].data() + (static_cast<size_t>(p) * n_hkv + hkv) * D;
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < D; ++d) {
                            dot += qh[d] * kh[d];
                        }
                        const double sc = dot * attn_sc;
                        scores[p - kv_start] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    double sum_e = 0.0;
                    for (double& sc : scores) {
                        sc = std::exp(sc - max_s);
                        sum_e += sc;
                    }
                    double* oh = attn_out.data() + hq * D;
                    std::fill(oh, oh + D, 0.0);
                    for (uint32_t p = kv_start; p < kv_end; ++p) {
                        const double w = scores[p - kv_start] / sum_e;
                        const double* vh = v_cache[step.kv_slot].data() + (static_cast<size_t>(p) * n_hkv + hkv) * D;
                        for (uint32_t d = 0u; d < D; ++d) {
                            oh[d] += w * vh[d];
                        }
                    }
                    if (lw.has_gate) {
                        const double* gh = gate_chunk[ci].data() + hq * D;
                        for (uint32_t d = 0u; d < D; ++d) {
                            const double sig = 1.0 / (1.0 + std::exp(-gh[d]));
                            oh[d] *= sig;
                        }
                    }
                }

                matvec_f64(lw.Wo.data(), attn_out.data(), sub.data(), H, n_hq * D, fp16_wmma_input_rounding);
                rmsnorm_f64(sub.data(), lw.post_attn_norm.data(), sub_norm.data(), H, eps);
                for (uint32_t i = 0u; i < H; ++i) {
                    res[i] += sub_norm[i];
                }

                rmsnorm_f64(res.data(), lw.ffn_norm.data(), norm.data(), H, eps);
                matvec_f64(lw.Wfg.data(), norm.data(), ffn_g.data(), FFN, H, fp16_wmma_input_rounding);
                matvec_f64(lw.Wfu.data(), norm.data(), ffn_u.data(), FFN, H, fp16_wmma_input_rounding);
                for (uint32_t i = 0u; i < FFN; ++i) {
                    const double g = ffn_g[i];
                    const double silu = g / (1.0 + std::exp(-g));
                    ffn_h[i] = silu * ffn_u[i];
                }
                matvec_f64(lw.Wfd.data(), ffn_h.data(), sub.data(), H, FFN, fp16_wmma_input_rounding);
                rmsnorm_f64(sub.data(), lw.post_ffw_norm.data(), sub_norm.data(), H, eps);
                for (uint32_t i = 0u; i < H; ++i) {
                    res[i] += sub_norm[i];
                }
            }
        }

        rmsnorm_f64(res_all.back().data(), out_norm_r.value().data(), norm.data(), H, eps);
        matvec_f64(W_lm_r.value().data(), norm.data(), logits.data(), V, H, fp16_wmma_input_rounding);
        int32_t best_id = 0;
        float   best_v  = -std::numeric_limits<float>::infinity();
        if (out_last_logits != nullptr) {
            out_last_logits->resize(V);
        }
        for (uint32_t v_idx = 0u; v_idx < V; ++v_idx) {
            double x = logits[v_idx] * logit_scale;
            if (softcap > 0.0) {
                x = softcap * std::tanh(x / softcap);
            }
            const float xf = static_cast<float>(x);
            if (out_last_logits != nullptr) {
                (*out_last_logits)[v_idx] = xf;
            }
            if (xf > best_v) {
                best_v  = xf;
                best_id = static_cast<int32_t>(v_idx);
            }
        }
        return best_id;
    };

    std::vector<int32_t> generated;
    generated.reserve(n_generate);
    if (n_generate == 0u) {
        return generated;
    }

    // Step 0: layer-major prefill of entire prompt (matches GPU prefill(prompt) for both PerIter & Shared!)
    auto pre_tok = run_chunk(prompt_tokens, 0u, out_first_step_logits);
    if (!pre_tok.ok()) {
        return pre_tok.status();
    }
    int32_t cur_tok = pre_tok.value();
    generated.push_back(cur_tok);

    // Steps 1..n_generate-1: autoregressive single-token decode steps (matches GPU decode_step!)
    for (uint32_t step = 1u; step < n_generate; ++step) {
        auto dec_tok = run_chunk(std::span<const int32_t>(&cur_tok, 1u), P + step - 1u, nullptr);
        if (!dec_tok.ok()) {
            return dec_tok.status();
        }
        cur_tok = dec_tok.value();
        generated.push_back(cur_tok);
    }
    return generated;
}

core::Status write_toy_standard_dense_gguf(
    const std::filesystem::path& path,
    const ToyStandardDenseConfig& cfg) {
    if (cfg.n_layers == 0u || cfg.hidden_size == 0u || (cfg.hidden_size % 32u) != 0u ||
        cfg.ffn_size == 0u || (cfg.ffn_size % 32u) != 0u ||
        cfg.n_head_q == 0u || cfg.n_head_kv == 0u || (cfg.n_head_q % cfg.n_head_kv) != 0u ||
        cfg.head_dim == 0u || (cfg.head_dim % 32u) != 0u || cfg.vocab_size == 0u) {
        return Status::Error(ErrorCode::InvalidArgument, "invalid ToyStandardDenseConfig dimensions");
    }

    uint64_t rng = cfg.seed ? cfg.seed : 1ull;
    const uint32_t H     = cfg.hidden_size;
    const uint32_t FFN   = cfg.ffn_size;
    const uint32_t Q_DIM = cfg.n_head_q * cfg.head_dim;
    const uint32_t K_DIM = cfg.n_head_kv * cfg.head_dim;
    const uint32_t V     = cfg.vocab_size;

    std::vector<StagedTensor> tensors;
    auto add_f32_1d = [&](std::string name, uint32_t dim, float base_v, float noise_std) {
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = {dim};
        t.qtype = GgufQuantType::F32;
        std::vector<float> vals(dim);
        for (uint32_t i = 0u; i < dim; ++i) {
            vals[i] = base_v + rand_scaled(rng, noise_std);
        }
        t.data.resize(static_cast<size_t>(dim) * sizeof(float));
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };
    auto add_mat = [&](std::string name, uint32_t rows, uint32_t cols, QuantId quant, float scale_mult = 1.0f) {
        if ((quant == QuantId::Q4_K || quant == QuantId::Q5_K || quant == QuantId::Q6_K) && (cols % 256u) != 0u) {
            quant = QuantId::Q8_0;
        }
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        const float std_w = scale_mult / std::sqrt(static_cast<float>(cols));
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = rand_scaled(rng, std_w);
        }
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = {cols, rows};
        t.qtype = quant_id_to_gguf(quant);
        t.data  = quantize_matrix(quant, rows, cols, w);
        tensors.push_back(std::move(t));
    };

    const QuantId main_q = ((H % 256u) == 0u) ? QuantId::Q4_K : QuantId::Q8_0;
    add_mat("token_embd.weight", V, H, QuantId::Q8_0, 1.8f);
    if (!cfg.tied_embeddings) {
        add_mat("output.weight", V, H, (H % 256u == 0u) ? QuantId::Q6_K : QuantId::Q8_0, 2.0f);
    }
    add_f32_1d("output_norm.weight", H, 1.0f, 0.08f);
    if (cfg.with_rope_freqs) {
        add_f32_1d("rope_freqs.weight", cfg.head_dim / 2u, 1.0f, 0.05f);
    }

    for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32_1d(p + "attn_norm.weight", H, 1.0f, 0.08f);
        add_mat(p + "attn_q.weight", Q_DIM, H, main_q, 0.8f);
        add_mat(p + "attn_k.weight", K_DIM, H, main_q, 0.8f);
        add_mat(p + "attn_v.weight", K_DIM, H, main_q, 0.8f);
        add_mat(p + "attn_output.weight", H, Q_DIM, QuantId::Q8_0, 0.6f);
        if (cfg.with_qkv_bias) {
            add_f32_1d(p + "attn_q.bias", Q_DIM, 0.0f, 0.15f);
            add_f32_1d(p + "attn_k.bias", K_DIM, 0.0f, 0.15f);
            add_f32_1d(p + "attn_v.bias", K_DIM, 0.0f, 0.15f);
        }
        if (cfg.with_qk_norm) {
            add_f32_1d(p + "attn_q_norm.weight", cfg.head_dim, 1.0f, 0.08f);
            add_f32_1d(p + "attn_k_norm.weight", cfg.head_dim, 1.0f, 0.08f);
        }
        add_f32_1d(p + "ffn_norm.weight", H, 1.0f, 0.08f);
        add_mat(p + "ffn_gate.weight", FFN, H, main_q, 0.8f);
        add_mat(p + "ffn_up.weight", FFN, H, main_q, 0.8f);
        add_mat(p + "ffn_down.weight", H, FFN, (FFN % 256u == 0u) ? main_q : QuantId::Q8_0, 0.6f);
    }

    uint64_t rel_cursor = 0u;
    for (auto& t : tensors) {
        t.rel_offset = rel_cursor;
        rel_cursor   = ((rel_cursor + t.data.size() + kGgufAlignment - 1u) / kGgufAlignment) * kGgufAlignment;
    }

    BinaryWriter kv;
    const std::string& arch = cfg.architecture;
    kv.write_kv_string("general.architecture", arch);
    kv.write_kv_string("general.name", "Toy-" + arch);
    kv.write_kv_u32("general.alignment", kGgufAlignment);
    kv.write_kv_u32(arch + ".block_count", cfg.n_layers);
    kv.write_kv_u32(arch + ".embedding_length", H);
    kv.write_kv_u32(arch + ".feed_forward_length", FFN);
    kv.write_kv_u32(arch + ".attention.head_count", cfg.n_head_q);
    kv.write_kv_u32(arch + ".attention.head_count_kv", cfg.n_head_kv);
    kv.write_kv_u32(arch + ".attention.key_length", cfg.head_dim);
    kv.write_kv_u32(arch + ".attention.value_length", cfg.head_dim);
    kv.write_kv_u32(arch + ".rope.dimension_count", cfg.head_dim);
    kv.write_kv_f32(arch + ".rope.freq_base", cfg.rope_freq_base);
    kv.write_kv_f32(arch + ".attention.layer_norm_rms_epsilon", cfg.rms_eps);
    kv.write_kv_u32(arch + ".context_length", cfg.context_length);

    const std::vector<std::string> vocab_tokens = toy_muse_vocab(V);
    kv.write_kv_string("tokenizer.model", "gpt2");
    kv.write_kv_string("tokenizer.pre", arch == "qwen2" ? "qwen2" : "llama-bpe");
    kv.write_kv_string_array("tokenizer.tokens", vocab_tokens);
    kv.write_kv_string_array("tokenizer.merges", {"t h", "e r"});
    kv.write_kv_u32("tokenizer.bos_token_id", 0u);
    kv.write_kv_u32("tokenizer.eos_token_id", 1u);

    BinaryWriter file;
    file.write_le<uint32_t>(kGgufMagicLE);
    file.write_le<uint32_t>(kGgufVersion3);
    file.write_le<uint64_t>(tensors.size());
    file.write_le<uint64_t>(kv.kv_count());
    file.append_bytes(kv.bytes());
    for (const auto& t : tensors) {
        file.write_string(t.name);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) file.write_le<uint64_t>(d);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.qtype));
        file.write_le<uint64_t>(t.rel_offset);
    }
    file.pad_to(kGgufAlignment);
    const size_t data_base = file.bytes().size();
    file.bytes().resize(data_base + static_cast<size_t>(rel_cursor), 0u);
    for (const auto& t : tensors) {
        std::memcpy(file.bytes().data() + data_base + t.rel_offset, t.data.data(), t.data.size());
    }
    RealFileSystem io;
    return io.write_all(path, file.bytes());
}

core::Status write_toy_muse_mmproj_gguf(
    const std::filesystem::path& path,
    const ToyMuseMmprojConfig& cfg) {
    uint64_t rng = cfg.seed ? cfg.seed : 1ull;
    const uint32_t D     = cfg.hidden_size;
    const uint32_t FFN   = cfg.ffn_size;
    const uint32_t P     = cfg.patch_size;
    const uint32_t M     = cfg.spatial_merge_size;
    const uint32_t mm_in = D * M * M;

    std::vector<StagedTensor> tensors;
    auto add_f32_tensor = [&](std::string name, std::vector<uint64_t> dims, float base_v, float noise_std) {
        uint64_t n = 1u;
        for (uint64_t d : dims) n *= d;
        std::vector<float> vals(static_cast<size_t>(n));
        for (size_t i = 0u; i < vals.size(); ++i) vals[i] = base_v + rand_scaled(rng, noise_std);
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = std::move(dims);
        t.qtype = GgufQuantType::F32;
        t.data.resize(vals.size() * sizeof(float));
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };
    auto add_q8 = [&](std::string name, uint32_t rows, uint32_t cols, float scale_mult = 0.7f) {
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        const float std_w = scale_mult / std::sqrt(static_cast<float>(cols));
        for (size_t i = 0u; i < w.size(); ++i) w[i] = rand_scaled(rng, std_w);
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = {cols, rows};
        t.qtype = GgufQuantType::Q8_0;
        t.data  = quantize_matrix(QuantId::Q8_0, rows, cols, w);
        tensors.push_back(std::move(t));
    };

    add_f32_tensor("v.patch_embd.weight", {P, P, 3u, D}, 0.0f, 0.05f);
    add_f32_tensor("v.patch_embd.weight.1", {P, P, 3u, D}, 0.0f, 0.03f);
    add_f32_tensor("v.position_embd.weight", {D, static_cast<uint64_t>(cfg.pos_emb_side) * cfg.pos_emb_side}, 0.0f, 0.04f);
    add_f32_tensor("v.pre_ln.weight", {D}, 1.0f, 0.05f);
    add_f32_tensor("v.pre_ln.bias", {D}, 0.0f, 0.02f);
    add_f32_tensor("v.post_ln.weight", {D}, 1.0f, 0.05f);
    add_f32_tensor("v.post_ln.bias", {D}, 0.0f, 0.02f);

    for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add_f32_tensor(p + "ln1.weight", {D}, 1.0f, 0.05f);
        add_f32_tensor(p + "ln1.bias", {D}, 0.0f, 0.02f);
        add_f32_tensor(p + "ln2.weight", {D}, 1.0f, 0.05f);
        add_f32_tensor(p + "ln2.bias", {D}, 0.0f, 0.02f);
        add_q8(p + "attn_q.weight", D, D);
        add_q8(p + "attn_k.weight", D, D);
        add_q8(p + "attn_v.weight", D, D);
        add_q8(p + "attn_out.weight", D, D);
        add_f32_tensor(p + "attn_q.bias", {D}, 0.0f, 0.03f);
        add_f32_tensor(p + "attn_k.bias", {D}, 0.0f, 0.03f);
        add_f32_tensor(p + "attn_v.bias", {D}, 0.0f, 0.03f);
        add_f32_tensor(p + "attn_out.bias", {D}, 0.0f, 0.03f);
        add_q8(p + "ffn_up.weight", FFN, D);
        add_q8(p + "ffn_down.weight", D, FFN);
        add_f32_tensor(p + "ffn_up.bias", {FFN}, 0.0f, 0.03f);
        add_f32_tensor(p + "ffn_down.bias", {D}, 0.0f, 0.03f);
    }

    add_q8("mm.0.weight", cfg.mm0_out, mm_in);
    add_q8("mm.1.weight", cfg.mm1_out, cfg.mm0_out);
    add_q8("mm.2.weight", cfg.projection_dim, cfg.mm1_out);

    uint64_t rel_cursor = 0u;
    for (auto& t : tensors) {
        t.rel_offset = rel_cursor;
        rel_cursor   = ((rel_cursor + t.data.size() + kGgufAlignment - 1u) / kGgufAlignment) * kGgufAlignment;
    }

    BinaryWriter kv;
    kv.write_kv_string("general.architecture", "clip");
    kv.write_kv_string("general.type", "mmproj");
    kv.write_kv_string("clip.vision.projector_type", "muse-glimmer-1.5");
    kv.write_kv_u32("clip.vision.block_count", cfg.n_layers);
    kv.write_kv_u32("clip.vision.embedding_length", D);
    kv.write_kv_u32("clip.vision.feed_forward_length", FFN);
    kv.write_kv_u32("clip.vision.attention.head_count", cfg.n_heads);
    kv.write_kv_u32("clip.vision.patch_size", P);
    kv.write_kv_u32("clip.vision.image_size", cfg.image_size);
    kv.write_kv_u32("clip.vision.spatial_merge_size", M);
    kv.write_kv_u32("clip.vision.projection_dim", cfg.projection_dim);
    kv.write_kv_f32("clip.vision.attention.layer_norm_epsilon", cfg.layer_norm_eps);

    BinaryWriter file;
    file.write_le<uint32_t>(kGgufMagicLE);
    file.write_le<uint32_t>(kGgufVersion3);
    file.write_le<uint64_t>(tensors.size());
    file.write_le<uint64_t>(kv.kv_count());
    file.append_bytes(kv.bytes());
    for (const auto& t : tensors) {
        file.write_string(t.name);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) file.write_le<uint64_t>(d);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.qtype));
        file.write_le<uint64_t>(t.rel_offset);
    }
    file.pad_to(kGgufAlignment);
    const size_t data_base = file.bytes().size();
    file.bytes().resize(data_base + static_cast<size_t>(rel_cursor), 0u);
    for (const auto& t : tensors) {
        std::memcpy(file.bytes().data() + data_base + t.rel_offset, t.data.data(), t.data.size());
    }
    RealFileSystem io;
    return io.write_all(path, file.bytes());
}

core::Status write_toy_cascade3_gguf(
    const std::filesystem::path& path,
    const ToyCascade3Config& cfg) {
    const uint32_t H = cfg.hidden_size;
    const uint32_t V = cfg.vocab_size;
    const uint32_t d_inner = cfg.ssm_n_heads * cfg.ssm_head_dim;
    const uint32_t conv_dim = d_inner + 2u * cfg.ssm_n_groups * cfg.ssm_d_state;
    const uint32_t proj_dim = 2u * d_inner + 2u * cfg.ssm_n_groups * cfg.ssm_d_state + cfg.ssm_n_heads;
    const uint32_t q_dim = cfg.attn_n_head_q * cfg.attn_head_dim;
    const uint32_t kv_dim = cfg.attn_n_head_kv * cfg.attn_head_dim;

    if (H == 0u || (H % 64u) != 0u || V == 0u || cfg.ssm_n_heads == 0u || cfg.ssm_head_dim == 0u ||
        cfg.ssm_n_groups == 0u || (cfg.ssm_n_heads % cfg.ssm_n_groups) != 0u ||
        cfg.moe_n_experts == 0u || cfg.moe_top_k == 0u || cfg.moe_top_k > cfg.moe_n_experts ||
        cfg.moe_expert_ffn == 0u || (cfg.moe_expert_ffn % 64u) != 0u ||
        cfg.attn_n_head_q == 0u || cfg.attn_n_head_kv == 0u || (cfg.attn_n_head_q % cfg.attn_n_head_kv) != 0u) {
        return Status::Error(ErrorCode::InvalidArgument, "invalid ToyCascade3Config dimensions");
    }

    uint64_t rng = cfg.seed ? cfg.seed : 1ull;
    std::vector<StagedTensor> tensors;

    auto make_dims = [&](std::initializer_list<uint64_t> base) {
        std::vector<uint64_t> d(base);
        if (cfg.use_4d_dims) {
            while (d.size() < 4u) d.push_back(1u);
        }
        return d;
    };

    auto add_f32_1d = [&](std::string name, uint32_t dim, float base_v, float noise_std) {
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = make_dims({dim});
        t.qtype = GgufQuantType::F32;
        std::vector<float> vals(dim);
        for (uint32_t i = 0u; i < dim; ++i) vals[i] = base_v + rand_scaled(rng, noise_std);
        t.data.resize(vals.size() * sizeof(float));
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };

    auto add_f32_2d = [&](std::string name, uint32_t rows, uint32_t cols, float scale_mult) {
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = make_dims({cols, rows});
        t.qtype = GgufQuantType::F32;
        std::vector<float> vals(static_cast<size_t>(rows) * cols);
        const float s = scale_mult / std::sqrt(static_cast<float>(cols));
        for (size_t i = 0u; i < vals.size(); ++i) vals[i] = rand_scaled(rng, s);
        t.data.resize(vals.size() * sizeof(float));
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };

    auto add_mat = [&](std::string name, uint32_t rows, uint32_t cols, QuantId q, float scale_mult = 1.0f) {
        if ((q == QuantId::Q4_K || q == QuantId::Q5_K || q == QuantId::Q6_K) && (cols % 256u) != 0u) {
            q = QuantId::Q8_0;
        }
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        const float std_w = scale_mult / std::sqrt(static_cast<float>(cols));
        for (size_t i = 0u; i < w.size(); ++i) w[i] = rand_scaled(rng, std_w);
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = make_dims({cols, rows});
        t.qtype = quant_id_to_gguf(q);
        t.data  = quantize_matrix(q, rows, cols, w);
        tensors.push_back(std::move(t));
    };

    auto add_exps_3d = [&](std::string name, uint32_t n_exp, uint32_t rows, uint32_t cols, QuantId q, float scale_mult) {
        StagedTensor t{};
        t.name  = std::move(name);
        t.dims  = make_dims({cols, rows, n_exp});
        t.qtype = quant_id_to_gguf(q);
        const float std_w = scale_mult / std::sqrt(static_cast<float>(cols));
        for (uint32_t e = 0u; e < n_exp; ++e) {
            std::vector<float> w(static_cast<size_t>(rows) * cols);
            for (size_t i = 0u; i < w.size(); ++i) w[i] = rand_scaled(rng, std_w);
            auto enc = quantize_matrix(q, rows, cols, w);
            t.data.insert(t.data.end(), enc.begin(), enc.end());
        }
        tensors.push_back(std::move(t));
    };

    // Embeddings & LM Head
    add_mat("token_embd.weight", V, H, QuantId::Q8_0, 1.8f);
    add_mat("output.weight", V, H, cfg.mixed_quants ? QuantId::Q6_K : QuantId::Q8_0, 2.0f);
    add_f32_1d("output_norm.weight", H, 1.0f, 0.08f);

    // Layer 0: Mamba-2
    add_f32_1d("blk.0.attn_norm.weight", H, 1.0f, 0.08f);
    add_mat("blk.0.ssm_in.weight", proj_dim, H, cfg.mixed_quants ? QuantId::Q4_0 : QuantId::Q8_0, 0.7f);
    add_mat("blk.0.ssm_out.weight", H, d_inner, cfg.mixed_quants ? QuantId::BF16 : QuantId::Q8_0, 0.6f);
    add_f32_2d("blk.0.ssm_conv1d.weight", conv_dim, cfg.ssm_d_conv, 0.5f);
    add_f32_1d("blk.0.ssm_conv1d.bias", conv_dim, 0.0f, 0.05f);
    add_f32_1d("blk.0.ssm_dt.bias", cfg.ssm_n_heads, 0.2f, 0.1f);
    add_f32_1d("blk.0.ssm_a", cfg.ssm_n_heads, -1.2f, 0.4f); // Strictly negative A < 0
    add_f32_1d("blk.0.ssm_d", cfg.ssm_n_heads, 1.0f, 0.1f);
    add_f32_1d("blk.0.ssm_norm.weight", d_inner, 1.0f, 0.08f);

    // Layer 1: MoE (routed + shared expert with independent up/down quants)
    add_f32_1d("blk.1.attn_norm.weight", H, 1.0f, 0.08f);
    add_f32_2d("blk.1.ffn_gate_inp.weight", cfg.moe_n_experts, H, 1.0f);
    add_f32_1d("blk.1.exp_probs_b.bias", cfg.moe_n_experts, 0.0f, 0.15f);
    const QuantId exp_up_q = cfg.mixed_quants ? QuantId::Q4_0 : QuantId::Q8_0;
    const QuantId exp_dn_q = cfg.mixed_quants ? QuantId::Q8_0 : QuantId::Q8_0;
    add_exps_3d("blk.1.ffn_up_exps.weight", cfg.moe_n_experts, cfg.moe_expert_ffn, H, exp_up_q, 0.6f);
    add_exps_3d("blk.1.ffn_down_exps.weight", cfg.moe_n_experts, H, cfg.moe_expert_ffn, exp_dn_q, 0.5f);
    if (cfg.moe_shared_ffn > 0u) {
        add_mat("blk.1.ffn_up_shexp.weight", cfg.moe_shared_ffn, H, cfg.mixed_quants ? QuantId::F16 : QuantId::Q8_0, 0.6f);
        add_mat("blk.1.ffn_down_shexp.weight", H, cfg.moe_shared_ffn, cfg.mixed_quants ? QuantId::BF16 : QuantId::Q8_0, 0.5f);
    }

    // Layer 2: NoPE GQA Attention
    add_f32_1d("blk.2.attn_norm.weight", H, 1.0f, 0.08f);
    add_mat("blk.2.attn_q.weight", q_dim, H, cfg.mixed_quants ? QuantId::Q4_0 : QuantId::Q8_0, 0.7f);
    add_mat("blk.2.attn_k.weight", kv_dim, H, cfg.mixed_quants ? QuantId::BF16 : QuantId::Q8_0, 0.7f);
    add_mat("blk.2.attn_v.weight", kv_dim, H, cfg.mixed_quants ? QuantId::F16  : QuantId::Q8_0, 0.7f);
    add_mat("blk.2.attn_output.weight", H, q_dim, QuantId::Q8_0, 0.6f);

    uint64_t rel_cursor = 0u;
    for (auto& t : tensors) {
        const uint64_t rem = rel_cursor % kGgufAlignment;
        if (rem != 0u) rel_cursor += (kGgufAlignment - rem);
        t.rel_offset = rel_cursor;
        rel_cursor  += t.data.size();
    }

    BinaryWriter kv;
    kv.write_kv_string("general.architecture", "nemotron_h_moe");
    kv.write_kv_string("general.name", cfg.mixed_quants ? "Toy-Cascade3-Mixed" : "Toy-Cascade3-Q8");
    kv.write_kv_u32("general.alignment", kGgufAlignment);
    kv.write_kv_u32("nemotron_h_moe.block_count", 3u);
    kv.write_kv_u32("nemotron_h_moe.embedding_length", H);
    kv.write_kv_u32_array("nemotron_h_moe.feed_forward_length", {0u, cfg.moe_shared_ffn, 0u});
    kv.write_kv_u32("nemotron_h_moe.attention.head_count", cfg.attn_n_head_q);
    kv.write_kv_u32_array("nemotron_h_moe.attention.head_count_kv", {0u, 0u, cfg.attn_n_head_kv});
    kv.write_kv_u32("nemotron_h_moe.attention.key_length", cfg.attn_head_dim);
    kv.write_kv_u32("nemotron_h_moe.attention.value_length", cfg.attn_head_dim);
    kv.write_kv_u32("nemotron_h_moe.rope.dimension_count", cfg.attn_head_dim);
    kv.write_kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", cfg.rms_eps);
    kv.write_kv_u32("nemotron_h_moe.context_length", cfg.context_length);
    kv.write_kv_u32("nemotron_h_moe.vocab_size", V);
    kv.write_kv_u32("nemotron_h_moe.expert_count", cfg.moe_n_experts);
    kv.write_kv_u32("nemotron_h_moe.expert_used_count", cfg.moe_top_k);
    kv.write_kv_u32("nemotron_h_moe.expert_feed_forward_length", cfg.moe_expert_ffn);
    kv.write_kv_u32("nemotron_h_moe.expert_shared_feed_forward_length", cfg.moe_shared_ffn);
    kv.write_kv_bool("nemotron_h_moe.expert_weights_norm", true);
    kv.write_kv_f32("nemotron_h_moe.expert_weights_scale", cfg.moe_weight_scale);
    kv.write_kv_u32("nemotron_h_moe.ssm.conv_kernel", cfg.ssm_d_conv);
    kv.write_kv_u32("nemotron_h_moe.ssm.state_size", cfg.ssm_d_state);
    kv.write_kv_u32("nemotron_h_moe.ssm.group_count", cfg.ssm_n_groups);
    kv.write_kv_u32("nemotron_h_moe.ssm.inner_size", d_inner);
    kv.write_kv_u32("nemotron_h_moe.ssm.time_step_rank", cfg.ssm_n_heads);

    const std::vector<std::string> vocab_tokens = toy_muse_vocab(V);
    kv.write_kv_string("tokenizer.model", "gpt2");
    kv.write_kv_string("tokenizer.pre", "llama-bpe");
    kv.write_kv_string_array("tokenizer.tokens", vocab_tokens);
    kv.write_kv_string_array("tokenizer.merges", {"t h", "e r"});
    kv.write_kv_u32("tokenizer.bos_token_id", 0u);
    kv.write_kv_u32("tokenizer.eos_token_id", 1u);

    BinaryWriter file;
    file.write_le<uint32_t>(kGgufMagicLE);
    file.write_le<uint32_t>(kGgufVersion3);
    file.write_le<uint64_t>(tensors.size());
    file.write_le<uint64_t>(kv.kv_count());
    file.append_bytes(kv.bytes());
    for (const auto& t : tensors) {
        file.write_string(t.name);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) file.write_le<uint64_t>(d);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.qtype));
        file.write_le<uint64_t>(t.rel_offset);
    }
    file.pad_to(kGgufAlignment);
    const size_t data_base = file.bytes().size();
    file.bytes().resize(data_base + static_cast<size_t>(rel_cursor), 0u);
    for (const auto& t : tensors) {
        std::memcpy(file.bytes().data() + data_base + t.rel_offset, t.data.data(), t.data.size());
    }
    RealFileSystem io;
    return io.write_all(path, file.bytes());
}

core::Result<CpuReferenceOutput> nemotron_h_moe_cpu_reference_forward(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> tokens) {
    if (tokens.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "CPU ref requires non-empty tokens");
    }
    RealFileSystem io;
    GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.large_array_threshold  = 1024u;
    opts.validate_tensor_bounds = true;
    auto gguf_res = read_gguf_sharded(gguf_path, opts, &io);
    if (!gguf_res.ok()) return gguf_res.status();
    const auto& gguf = gguf_res.value();
    const auto  sum  = summarize_gguf_model(gguf);

    const uint32_t T        = static_cast<uint32_t>(tokens.size());
    const uint32_t n_layers = sum.block_count;
    const uint32_t H        = sum.embedding_length;
    const uint32_t V        = sum.vocab_size;
    const double   eps      = (sum.rms_norm_eps > 0.0) ? sum.rms_norm_eps : 1e-5;

    auto W_embd_r = load_matrix_f32_cpu(gguf, io, "token_embd.weight", V, H);
    if (!W_embd_r.ok()) return W_embd_r.status();
    const std::string lm_name = gguf.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    auto W_lm_r = load_matrix_f32_cpu(gguf, io, lm_name, V, H);
    if (!W_lm_r.ok()) return W_lm_r.status();
    auto out_norm_r = load_matrix_f32_cpu(gguf, io, "output_norm.weight", 1u, H);
    if (!out_norm_r.ok()) return out_norm_r.status();

    std::vector<std::vector<double>> res_all(T, std::vector<double>(H, 0.0));
    for (uint32_t t = 0u; t < T; ++t) {
        const uint32_t tid = static_cast<uint32_t>(tokens[t]);
        if (tid >= V) return Status::Error(ErrorCode::InvalidArgument, "CPU ref token out of range");
        for (uint32_t i = 0u; i < H; ++i) {
            res_all[t][i] = static_cast<double>(W_embd_r.value()[static_cast<size_t>(tid) * H + i]);
        }
    }

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto an_r = load_matrix_f32_cpu(gguf, io, p + "attn_norm.weight", 1u, H);
        if (!an_r.ok()) return an_r.status();

        std::vector<std::vector<double>> norm_all(T, std::vector<double>(H, 0.0));
        std::vector<uint16_t> norm_f16(static_cast<size_t>(T) * H, 0u);
        for (uint32_t t = 0u; t < T; ++t) {
            rmsnorm_f64(res_all[t].data(), an_r.value().data(), norm_all[t].data(), H, eps);
            for (uint32_t i = 0u; i < H; ++i) {
                norm_f16[static_cast<size_t>(t) * H + i] = f32_to_f16(static_cast<float>(norm_all[t][i]));
            }
        }

        if (gguf.find_tensor(p + "ssm_in.weight") != nullptr) {
            Mamba2Config mcfg{};
            mcfg.d_model          = H;
            mcfg.n_heads          = sum.ssm_time_step_rank;
            mcfg.head_dim         = sum.ssm_inner_size / std::max(1u, sum.ssm_time_step_rank);
            mcfg.d_state          = sum.ssm_state_size;
            mcfg.n_groups         = sum.ssm_group_count;
            mcfg.d_conv           = sum.ssm_conv_kernel;
            mcfg.rms_eps          = static_cast<float>(eps);
            mcfg.norm_before_gate = false;
            const uint32_t proj_dim = mcfg.proj_dim();
            const uint32_t conv_dim = mcfg.conv_dim();
            const uint32_t d_inner  = mcfg.d_inner();

            auto win_r   = load_matrix_f32_cpu(gguf, io, p + "ssm_in.weight", proj_dim, H);
            auto wout_r  = load_matrix_f32_cpu(gguf, io, p + "ssm_out.weight", H, d_inner);
            auto cw_r    = load_matrix_f32_cpu(gguf, io, p + "ssm_conv1d.weight", conv_dim, mcfg.d_conv);
            auto cb_r    = load_matrix_f32_cpu(gguf, io, p + "ssm_conv1d.bias", 1u, conv_dim);
            auto a_r     = load_matrix_f32_cpu(gguf, io, p + "ssm_a", 1u, mcfg.n_heads);
            auto d_r     = load_matrix_f32_cpu(gguf, io, p + "ssm_d", 1u, mcfg.n_heads);
            auto dtb_r   = load_matrix_f32_cpu(gguf, io, p + "ssm_dt.bias", 1u, mcfg.n_heads);
            auto snw_r   = load_matrix_f32_cpu(gguf, io, p + "ssm_norm.weight", 1u, d_inner);
            if (!win_r.ok() || !wout_r.ok() || !cw_r.ok() || !cb_r.ok() ||
                !a_r.ok() || !d_r.ok() || !dtb_r.ok() || !snw_r.ok()) {
                return Status::Error(ErrorCode::CorruptFormat, "CPU ref missing Mamba2 tensors");
            }

            std::vector<uint16_t> proj_f16(static_cast<size_t>(T) * proj_dim, 0u);
            std::vector<double> tmp_p(proj_dim, 0.0);
            for (uint32_t t = 0u; t < T; ++t) {
                matvec_f64(win_r.value().data(), norm_all[t].data(), tmp_p.data(), proj_dim, H);
                for (uint32_t i = 0u; i < proj_dim; ++i) {
                    proj_f16[static_cast<size_t>(t) * proj_dim + i] = f32_to_f16(static_cast<float>(tmp_p[i]));
                }
            }
            std::vector<float> conv_st(static_cast<size_t>(mcfg.conv_state_elems()), 0.0f);
            std::vector<float> ssm_st(static_cast<size_t>(mcfg.ssm_state_elems()), 0.0f);
            std::vector<uint16_t> y_norm_f16(static_cast<size_t>(T) * d_inner, 0u);
            if (auto st = mamba2_reference_cpu(
                    mcfg, proj_f16, cw_r.value(), cb_r.value(), a_r.value(), d_r.value(),
                    dtb_r.value(), snw_r.value(), conv_st, ssm_st, y_norm_f16, T); !st.ok()) {
                return st;
            }
            std::vector<double> yn_d(d_inner, 0.0);
            std::vector<double> delta(H, 0.0);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t i = 0u; i < d_inner; ++i) {
                    yn_d[i] = static_cast<double>(f16_to_f32(y_norm_f16[static_cast<size_t>(t) * d_inner + i]));
                }
                matvec_f64(wout_r.value().data(), yn_d.data(), delta.data(), H, d_inner);
                for (uint32_t i = 0u; i < H; ++i) res_all[t][i] += delta[i];
            }
        } else if (gguf.find_tensor(p + "ffn_up_exps.weight") != nullptr) {
            const uint32_t E = sum.expert_count;
            const uint32_t K = sum.expert_used_count;
            const uint32_t Ne = sum.expert_feed_forward_length;
            const uint32_t Ns = sum.expert_shared_feed_forward_length;

            auto rw_r = load_matrix_f32_cpu(gguf, io, p + "ffn_gate_inp.weight", E, H);
            if (!rw_r.ok()) return rw_r.status();
            std::vector<float> rb;
            if (gguf.find_tensor(p + "exp_probs_b.bias") != nullptr) {
                auto rb_r = load_matrix_f32_cpu(gguf, io, p + "exp_probs_b.bias", 1u, E);
                if (!rb_r.ok()) return rb_r.status();
                rb = std::move(rb_r.value());
            }

            MoeRouterConfig rcfg{};
            rcfg.hidden_size       = H;
            rcfg.n_experts         = E;
            rcfg.top_k             = K;
            rcfg.activation        = MoeRouterActivation::Sigmoid;
            rcfg.normalize_weights = sum.expert_weights_norm;
            rcfg.weight_scale      = (sum.expert_weights_scale > 0.0f) ? sum.expert_weights_scale : 1.0f;

            std::vector<int32_t> topk_ids(static_cast<size_t>(T) * K, 0);
            std::vector<float>   topk_w(static_cast<size_t>(T) * K, 0.0f);
            if (auto st = moe_router_reference_cpu(rcfg, norm_f16, rw_r.value(), rb, T, topk_ids, topk_w); !st.ok()) {
                return st;
            }

            auto up_all_r = load_matrix_f32_cpu(gguf, io, p + "ffn_up_exps.weight", E * Ne, H);
            auto dn_all_r = load_matrix_f32_cpu(gguf, io, p + "ffn_down_exps.weight", E * H, Ne);
            if (!up_all_r.ok() || !dn_all_r.ok()) return Status::Error(ErrorCode::CorruptFormat, "CPU ref missing MoE exps");

            std::vector<float> sh_up, sh_dn;
            if (Ns > 0u && gguf.find_tensor(p + "ffn_up_shexp.weight") != nullptr) {
                auto su_r = load_matrix_f32_cpu(gguf, io, p + "ffn_up_shexp.weight", Ns, H);
                auto sd_r = load_matrix_f32_cpu(gguf, io, p + "ffn_down_shexp.weight", H, Ns);
                if (!su_r.ok() || !sd_r.ok()) return Status::Error(ErrorCode::CorruptFormat, "CPU ref missing shexp");
                sh_up = std::move(su_r.value());
                sh_dn = std::move(sd_r.value());
            }

            std::vector<double> inter(Ne, 0.0), delta(H, 0.0), sh_inter(Ns, 0.0);
            for (uint32_t t = 0u; t < T; ++t) {
                std::vector<double> acc(H, 0.0);
                if (!sh_up.empty()) {
                    matvec_f64(sh_up.data(), norm_all[t].data(), sh_inter.data(), Ns, H);
                    for (uint32_t i = 0u; i < Ns; ++i) {
                        const double v = (sh_inter[i] > 0.0) ? sh_inter[i] : 0.0;
                        sh_inter[i] = v * v;
                    }
                    matvec_f64(sh_dn.data(), sh_inter.data(), delta.data(), H, Ns);
                    for (uint32_t i = 0u; i < H; ++i) acc[i] += delta[i];
                }
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint32_t eid = static_cast<uint32_t>(topk_ids[static_cast<size_t>(t) * K + k]);
                    const double   w   = static_cast<double>(topk_w[static_cast<size_t>(t) * K + k]);
                    const float* w_up = up_all_r.value().data() + static_cast<size_t>(eid) * Ne * H;
                    const float* w_dn = dn_all_r.value().data() + static_cast<size_t>(eid) * H * Ne;
                    matvec_f64(w_up, norm_all[t].data(), inter.data(), Ne, H);
                    for (uint32_t i = 0u; i < Ne; ++i) {
                        const double v = (inter[i] > 0.0) ? inter[i] : 0.0;
                        inter[i] = v * v;
                    }
                    matvec_f64(w_dn, inter.data(), delta.data(), H, Ne);
                    for (uint32_t i = 0u; i < H; ++i) acc[i] += w * delta[i];
                }
                for (uint32_t i = 0u; i < H; ++i) res_all[t][i] += acc[i];
            }
        } else {
            const uint32_t n_hq  = sum.head_count;
            const uint32_t n_hkv = sum.head_count_kv;
            const uint32_t D     = sum.key_length ? sum.key_length : (H / n_hq);
            const uint32_t gqa   = n_hq / n_hkv;
            const double   sc    = 1.0 / std::sqrt(static_cast<double>(D));

            auto wq_r = load_matrix_f32_cpu(gguf, io, p + "attn_q.weight", n_hq * D, H);
            auto wk_r = load_matrix_f32_cpu(gguf, io, p + "attn_k.weight", n_hkv * D, H);
            auto wv_r = load_matrix_f32_cpu(gguf, io, p + "attn_v.weight", n_hkv * D, H);
            auto wo_r = load_matrix_f32_cpu(gguf, io, p + "attn_output.weight", H, n_hq * D);
            if (!wq_r.ok() || !wk_r.ok() || !wv_r.ok() || !wo_r.ok()) {
                return Status::Error(ErrorCode::CorruptFormat, "CPU ref missing Attn tensors");
            }

            std::vector<std::vector<double>> Q(T, std::vector<double>(n_hq * D, 0.0));
            std::vector<std::vector<double>> K(T, std::vector<double>(n_hkv * D, 0.0));
            std::vector<std::vector<double>> Val(T, std::vector<double>(n_hkv * D, 0.0));
            for (uint32_t t = 0u; t < T; ++t) {
                matvec_f64(wq_r.value().data(), norm_all[t].data(), Q[t].data(), n_hq * D, H);
                matvec_f64(wk_r.value().data(), norm_all[t].data(), K[t].data(), n_hkv * D, H);
                matvec_f64(wv_r.value().data(), norm_all[t].data(), Val[t].data(), n_hkv * D, H);
            }
            std::vector<double> aout(n_hq * D, 0.0), delta(H, 0.0);
            for (uint32_t t = 0u; t < T; ++t) {
                std::vector<double> scores(t + 1u, 0.0);
                for (uint32_t hq = 0u; hq < n_hq; ++hq) {
                    const uint32_t hkv = hq / gqa;
                    const double*  qh  = Q[t].data() + hq * D;
                    double max_s = -std::numeric_limits<double>::infinity();
                    for (uint32_t s = 0u; s <= t; ++s) {
                        const double* kh = K[s].data() + hkv * D;
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < D; ++d) dot += qh[d] * kh[d];
                        scores[s] = dot * sc;
                        if (scores[s] > max_s) max_s = scores[s];
                    }
                    double sum_e = 0.0;
                    for (uint32_t s = 0u; s <= t; ++s) {
                        scores[s] = std::exp(scores[s] - max_s);
                        sum_e += scores[s];
                    }
                    double* oh = aout.data() + hq * D;
                    std::fill(oh, oh + D, 0.0);
                    for (uint32_t s = 0u; s <= t; ++s) {
                        const double  w  = scores[s] / sum_e;
                        const double* vh = Val[s].data() + hkv * D;
                        for (uint32_t d = 0u; d < D; ++d) oh[d] += w * vh[d];
                    }
                }
                matvec_f64(wo_r.value().data(), aout.data(), delta.data(), H, n_hq * D);
                for (uint32_t i = 0u; i < H; ++i) res_all[t][i] += delta[i];
            }
        }
    }

    CpuReferenceOutput out{};
    out.all_logits_f32.resize(static_cast<size_t>(T) * V, 0.0f);
    out.argmax_per_pos.resize(T, 0);
    std::vector<double> norm(H, 0.0), logits(V, 0.0);
    for (uint32_t t = 0u; t < T; ++t) {
        rmsnorm_f64(res_all[t].data(), out_norm_r.value().data(), norm.data(), H, eps);
        matvec_f64(W_lm_r.value().data(), norm.data(), logits.data(), V, H);
        int32_t best_id = 0;
        float   best_v  = -std::numeric_limits<float>::infinity();
        float*  dst     = out.all_logits_f32.data() + static_cast<size_t>(t) * V;
        for (uint32_t v = 0u; v < V; ++v) {
            const float xf = static_cast<float>(logits[v]);
            dst[v] = xf;
            if (xf > best_v) {
                best_v  = xf;
                best_id = static_cast<int32_t>(v);
            }
        }
        out.argmax_per_pos[t] = best_id;
    }
    out.last_logits_f32.assign(
        out.all_logits_f32.end() - static_cast<std::ptrdiff_t>(V),
        out.all_logits_f32.end());
    return out;
}

core::Result<std::vector<int32_t>> nemotron_h_moe_cpu_reference_greedy(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> prompt_tokens,
    uint32_t n_generate,
    std::vector<float>* out_first_step_logits) {
    std::vector<int32_t> seq(prompt_tokens.begin(), prompt_tokens.end());
    std::vector<int32_t> gen;
    gen.reserve(n_generate);
    for (uint32_t s = 0u; s < n_generate; ++s) {
        auto r = nemotron_h_moe_cpu_reference_forward(gguf_path, seq);
        if (!r.ok()) return r.status();
        if (s == 0u && out_first_step_logits != nullptr) {
            *out_first_step_logits = r.value().last_logits_f32;
        }
        const int32_t tok = r.value().argmax_per_pos.back();
        gen.push_back(tok);
        seq.push_back(tok);
    }
    return gen;
}

} // namespace valinor::test_e2e
