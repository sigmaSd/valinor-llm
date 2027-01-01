#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "valinor/engine/blocks/moe_block.hpp"
#include "valinor/engine/hooks/lora_hook.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/moe_kernels.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine::blocks;
using namespace valinor::engine::hooks;
using namespace valinor::engine::kernels;
using namespace valinor::engine::runtime;

namespace {

int pick_gpu_device() {
    auto devs = query_hip_device_info();
    REQUIRE_MESSAGE(devs.ok(), devs.status().to_string());
    auto chosen = select_preferred_hip_device(devs.value());
    REQUIRE_MESSAGE(chosen.ok(), chosen.status().to_string());
    return chosen.value();
}

uint32_t next_rng(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

inline void put_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void put_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

struct SyntheticMatrix {
    QuantId              quant = QuantId::Unknown;
    uint32_t             rows  = 0u;
    uint32_t             cols  = 0u;
    std::vector<uint8_t> raw_gguf;
    std::vector<uint8_t> repacked;
    std::vector<float>   dequant_ref; // [rows * cols] exact GGUF FP32
    HipDeviceBuffer      dev_buf;
    HipPinnedBuffer      host_buf; // Used when placed in GPU-mapped pinned host RAM
    WeightTensor         tensor;
};

void fill_raw_gguf_matrix(
    QuantId quant,
    uint32_t rows,
    uint32_t cols,
    uint32_t seed,
    std::vector<uint8_t>& raw_out,
    float scale_factor = 1.0f) {
    const uint64_t row_bytes = raw_gguf_row_bytes(quant, cols);
    REQUIRE(row_bytes > 0u);
    raw_out.assign(static_cast<size_t>(row_bytes * rows), 0u);
    uint32_t rng = seed ? seed : 1u;

    for (uint32_t r = 0u; r < rows; ++r) {
        uint8_t* row = raw_out.data() + static_cast<size_t>(r) * row_bytes;
        switch (quant) {
            case QuantId::Q4_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 144u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.0012f * scale_factor));
                    put_le16(blk + 2, f32_to_f16(((next_rng(rng) % 6u) + 1u) * 0.004f * scale_factor));
                    for (uint32_t i = 4u; i < 144u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::Q5_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 176u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.0008f * scale_factor));
                    put_le16(blk + 2, f32_to_f16(((next_rng(rng) % 6u) + 1u) * 0.003f * scale_factor));
                    for (uint32_t i = 4u; i < 176u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::Q6_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 210u;
                    for (uint32_t i = 0u; i < 192u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        blk[192u + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(next_rng(rng) % 31u) - 15));
                    }
                    put_le16(blk + 208, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.0008f * scale_factor));
                }
                break;
            case QuantId::Q8_0:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 34u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.001f * scale_factor));
                    for (uint32_t i = 2u; i < 34u; ++i) {
                        blk[i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(next_rng(rng) % 161u) - 80));
                    }
                }
                break;
            case QuantId::BF16:
            case QuantId::F16:
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float v = (static_cast<int>(next_rng(rng) % 201u) - 100) * 0.003f * scale_factor;
                    put_le16(row + static_cast<size_t>(c) * 2u, (quant == QuantId::BF16) ? f32_to_bf16(v) : f32_to_f16(v));
                }
                break;
            case QuantId::Q2_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 84u;
                    for (uint32_t s = 0u; s < 16u; ++s) {
                        blk[s] = static_cast<uint8_t>(((next_rng(rng) % 11u) + 1u) | (((next_rng(rng) % 11u) + 1u) << 4u));
                    }
                    for (uint32_t i = 16u; i < 80u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    put_le16(blk + 80, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.003f * scale_factor));
                    put_le16(blk + 82, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.004f * scale_factor));
                }
                break;
            case QuantId::Q3_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 110u;
                    for (uint32_t i = 0u; i < 108u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    put_le16(blk + 108, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.001f * scale_factor));
                }
                break;
            case QuantId::Q2_0:
                for (uint32_t b = 0u; b < cols / 64u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 9u) + 1u) * 0.01f * scale_factor));
                    for (uint32_t i = 2u; i < 18u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::Q4_0:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.006f * scale_factor));
                    for (uint32_t i = 2u; i < 18u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::Q5_0:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 22u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.003f * scale_factor));
                    for (uint32_t i = 2u; i < 22u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::MXFP4:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 17u;
                    blk[0] = static_cast<uint8_t>(119u + (next_rng(rng) % 4u));
                    for (uint32_t i = 1u; i < 17u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::NVFP4:
                for (uint32_t b = 0u; b < cols / 64u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 36u;
                    for (uint32_t s = 0u; s < 4u; ++s) blk[s] = static_cast<uint8_t>(0x18u + (next_rng(rng) % 0x10u));
                    for (uint32_t i = 4u; i < 36u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::FP8:
                for (uint32_t c = 0u; c < cols; ++c) {
                    const float v = (static_cast<int>(next_rng(rng) % 201u) - 100) * 0.003f * scale_factor;
                    row[c] = f32_to_fp8_e4m3(v);
                }
                break;
            case QuantId::IQ2_XXS:
            case QuantId::IQ2_XS:
            case QuantId::IQ2_S:
            case QuantId::IQ2_M:
            case QuantId::IQ3_XXS:
            case QuantId::IQ3_S: {
                const uint32_t bb = gguf_quant_block_bytes(quant);
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * bb;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 5u) + 1u) * 0.00025f * scale_factor));
                    for (uint32_t i = 2u; i < bb; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            }
            case QuantId::IQ3_K:
            case QuantId::IQ3_KS:
            case QuantId::IQ3_XS: {
                const uint32_t bb = gguf_quant_block_bytes(quant);
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * bb;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 5u) + 1u) * 0.00012f * scale_factor));
                    for (uint32_t i = 2u; i < bb; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            }
            case QuantId::IQ4_NL:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 6u) + 1u) * 0.0008f * scale_factor));
                    for (uint32_t i = 2u; i < 18u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::IQ4_XS:
            case QuantId::IQ4_K:
            case QuantId::IQ5_K: {
                const uint32_t bb = gguf_quant_block_bytes(quant);
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * bb;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 4u) + 1u) * 0.00008f * scale_factor));
                    for (uint32_t i = 2u; i < bb; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            }
            case QuantId::IQ4_KS:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 140u;
                    const float d = ((next_rng(rng) % 4u) + 1u) * 0.000015f * scale_factor;
                    uint32_t db = 0u;
                    std::memcpy(&db, &d, sizeof(float));
                    put_le32(blk + 0, db);
                    for (uint32_t i = 4u; i < 140u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::IQ6_K:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 212u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 4u) + 1u) * 0.00015f * scale_factor));
                    put_le16(blk + 2, static_cast<uint16_t>(next_rng(rng) & 0xFFFFu));
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        blk[4u + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(next_rng(rng) % 31u) - 15));
                    }
                    for (uint32_t i = 20u; i < 212u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::Q4_1:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 20u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.004f * scale_factor));
                    put_le16(blk + 2, f32_to_f16((static_cast<int>(next_rng(rng) % 13u) - 6) * 0.008f * scale_factor));
                    for (uint32_t i = 4u; i < 20u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::Q5_1:
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 24u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 7u) + 1u) * 0.002f * scale_factor));
                    put_le16(blk + 2, f32_to_f16((static_cast<int>(next_rng(rng) % 13u) - 6) * 0.006f * scale_factor));
                    for (uint32_t i = 4u; i < 24u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::IQ1_S:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 50u;
                    put_le16(blk + 0, f32_to_f16(((next_rng(rng) % 5u) + 1u) * 0.0025f * scale_factor));
                    for (uint32_t i = 2u; i < 50u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                }
                break;
            case QuantId::IQ1_M:
                for (uint32_t b = 0u; b < cols / 256u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 56u;
                    for (uint32_t i = 0u; i < 48u; ++i) blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    const uint16_t db = f32_to_f16(((next_rng(rng) % 5u) + 1u) * 0.0025f * scale_factor);
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint16_t lo12 = static_cast<uint16_t>(next_rng(rng) & 0x0FFFu);
                        const uint16_t hi4  = static_cast<uint16_t>(((db >> (4u * k)) & 0x0Fu) << 12u);
                        put_le16(blk + 48u + k * 2u, static_cast<uint16_t>(lo12 | hi4));
                    }
                }
                break;
            default:
                FAIL("unsupported quant");
                break;
        }
    }
}

SyntheticMatrix make_synthetic_matrix(
    int dev_id,
    QuantId quant,
    uint32_t rows,
    uint32_t cols,
    uint32_t seed,
    bool in_pinned_host = false,
    float scale_factor = 1.0f) {
    SyntheticMatrix m{};
    m.quant = quant;
    m.rows  = rows;
    m.cols  = cols;

    fill_raw_gguf_matrix(quant, rows, cols, seed, m.raw_gguf, scale_factor);
    const uint64_t row_bytes = raw_gguf_row_bytes(quant, cols);
    m.dequant_ref.resize(static_cast<size_t>(rows) * cols, 0.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        std::span<const uint8_t> src(m.raw_gguf.data() + static_cast<size_t>(r) * row_bytes, row_bytes);
        std::span<float>         dst(m.dequant_ref.data() + static_cast<size_t>(r) * cols, cols);
        REQUIRE(dequantize_gguf_row_f32(quant, src, cols, dst).ok());
    }

    const uint64_t rep_bytes = repacked_matrix_bytes(quant, rows, cols);
    m.repacked.resize(static_cast<size_t>(rep_bytes), 0u);
    REQUIRE(repack_gguf_rows_to_tile32x256(quant, m.raw_gguf, 0u, rows, cols, m.repacked).ok());

    const void* dev_ptr = nullptr;
    if (in_pinned_host) {
        auto hbuf = HipPinnedBuffer::allocate(static_cast<size_t>(rep_bytes), /*gpu_mapped=*/true);
        REQUIRE_MESSAGE(hbuf.ok(), hbuf.status().to_string());
        std::memcpy(hbuf.value().host_ptr(), m.repacked.data(), static_cast<size_t>(rep_bytes));
        dev_ptr    = hbuf.value().device_ptr();
        m.host_buf = std::move(hbuf.value());
        REQUIRE(dev_ptr != nullptr);
    } else {
        auto dbuf = HipDeviceBuffer::allocate(static_cast<size_t>(rep_bytes), dev_id);
        REQUIRE_MESSAGE(dbuf.ok(), dbuf.status().to_string());
        REQUIRE(dbuf.value().copy_from_host(m.repacked.data(), static_cast<size_t>(rep_bytes)).ok());
        dev_ptr   = dbuf.value().data();
        m.dev_buf = std::move(dbuf.value());
    }

    m.tensor             = WeightTensor::make_repacked(dev_ptr, rows, cols, quant);
    m.tensor.fp8_w_scale = compute_tile32x256_fp8_w_scale(quant, m.repacked, rows, cols);
    REQUIRE(m.tensor.valid());
    return m;
}

std::vector<uint16_t> make_x_f16(uint32_t T, uint32_t H, uint32_t seed, float amp = 0.015f) {
    std::vector<uint16_t> x(static_cast<size_t>(T) * H);
    uint32_t rng = seed ? seed : 1u;
    for (size_t i = 0u; i < x.size(); ++i) {
        const float v = (static_cast<int>(next_rng(rng) % 201u) - 100) * amp;
        x[i]          = f32_to_f16(v);
    }
    return x;
}

std::vector<float> make_router_w(uint32_t E, uint32_t H, uint32_t seed) {
    std::vector<float> w(static_cast<size_t>(E) * H);
    uint32_t rng = seed ? seed : 1u;
    for (size_t i = 0u; i < w.size(); ++i) {
        w[i] = (static_cast<int>(next_rng(rng) % 201u) - 100) * 0.002f;
    }
    return w;
}

std::vector<float> make_router_bias(uint32_t E, uint32_t seed) {
    std::vector<float> b(E);
    uint32_t rng = seed ? seed : 1u;
    for (uint32_t e = 0u; e < E; ++e) {
        b[e] = (static_cast<int>(next_rng(rng) % 201u) - 100) * 0.005f;
    }
    return b;
}

struct ErrorStats {
    double max_abs  = 0.0;
    double rel_rmse = 0.0;
    double cos_sim  = 1.0;
};

ErrorStats compare_f32(std::span<const float> got, std::span<const float> ref, const std::string& ctx = {}) {
    REQUIRE(got.size() == ref.size());
    double max_abs = 0.0;
    double sq_err  = 0.0;
    double sq_ref  = 0.0;
    double sq_got  = 0.0;
    double dot     = 0.0;
    for (size_t i = 0u; i < got.size(); ++i) {
        const bool both_fin = std::isfinite(got[i]) && std::isfinite(ref[i]);
        if (!both_fin) {
            const std::string nf_msg = ctx + " non-finite at index " + std::to_string(i) +
                                       " got=" + std::to_string(got[i]) +
                                       " ref=" + std::to_string(ref[i]);
            REQUIRE_MESSAGE(both_fin, nf_msg);
        }
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = std::abs(g - r);
        max_abs        = std::max(max_abs, d);
        sq_err        += d * d;
        sq_ref        += r * r;
        sq_got        += g * g;
        dot           += g * r;
    }
    ErrorStats s{};
    s.max_abs  = max_abs;
    s.rel_rmse = (sq_ref > 1e-18) ? std::sqrt(sq_err / sq_ref) : std::sqrt(sq_err / std::max<size_t>(1u, got.size()));
    s.cos_sim  = (sq_ref > 1e-18 && sq_got > 1e-18) ? (dot / (std::sqrt(sq_ref) * std::sqrt(sq_got))) : 1.0;
    return s;
}

VramArena make_test_arena(int dev_id, uint64_t static_bytes) {
    VramZoneBudget b{};
    b.static_weights_bytes     = std::max<uint64_t>(static_bytes, 64ull * 1024ull);
    b.state_and_kv_bytes       = 4096ull;
    b.activation_scratch_bytes = 4096ull;
    b.dynamic_pool_bytes       = 4096ull;
    auto res = VramArena::create(dev_id, b);
    REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    return std::move(res.value());
}

} // namespace

TEST_CASE("WP2.2A GPU: Router top-K accuracy (Sigmoid+bias, Softmax, exact ties) across T=1..512") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    const HipStream& stream = stream_res.value();
    REQUIRE(preload_moe_kernels_module(stream).ok());

    const uint32_t H = 2688u;
    const uint32_t E = 128u;
    const uint32_t K = 6u;

    const auto rw = make_router_w(E, H, 101u);
    const auto rb = make_router_bias(E, 202u);

    auto d_rw = HipDeviceBuffer::allocate(rw.size() * sizeof(float), dev_id);
    auto d_rb = HipDeviceBuffer::allocate(rb.size() * sizeof(float), dev_id);
    REQUIRE(d_rw.ok());
    REQUIRE(d_rb.ok());
    REQUIRE(d_rw.value().copy_from_host(rw.data(), rw.size() * sizeof(float)).ok());
    REQUIRE(d_rb.value().copy_from_host(rb.data(), rb.size() * sizeof(float)).ok());

    for (MoeRouterActivation act : {MoeRouterActivation::Sigmoid, MoeRouterActivation::Softmax}) {
        MoeRouterConfig cfg{};
        cfg.hidden_size       = H;
        cfg.n_experts         = E;
        cfg.top_k             = K;
        cfg.activation        = act;
        cfg.normalize_weights = true;
        cfg.weight_scale      = (act == MoeRouterActivation::Sigmoid) ? 2.5f : 1.0f;

        for (uint32_t T : {1u, 8u, 16u, 64u, 512u}) {
            const auto x = make_x_f16(T, H, 300u + T + static_cast<uint32_t>(act) * 31u);
            std::vector<int32_t> ref_ids(static_cast<size_t>(T) * K);
            std::vector<float>   ref_wts(static_cast<size_t>(T) * K);
            REQUIRE(moe_router_reference_cpu(cfg, x, rw, rb, T, ref_ids, ref_wts).ok());

            auto d_x      = HipDeviceBuffer::allocate(x.size() * sizeof(uint16_t), dev_id);
            auto d_logits = HipDeviceBuffer::allocate(static_cast<size_t>(T) * E * sizeof(float), dev_id);
            auto d_ids    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * K * sizeof(int32_t), dev_id);
            auto d_wts    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * K * sizeof(float), dev_id);
            REQUIRE(d_x.ok());
            REQUIRE(d_logits.ok());
            REQUIRE(d_ids.ok());
            REQUIRE(d_wts.ok());
            REQUIRE(d_x.value().copy_from_host(x.data(), x.size() * sizeof(uint16_t)).ok());

            REQUIRE(launch_moe_router_topk(
                stream, cfg, d_x.value().data(), d_rw.value().as<const float>(),
                d_rb.value().as<const float>(), T,
                d_logits.value().as<float>(), d_ids.value().as<int32_t>(), d_wts.value().as<float>()).ok());
            REQUIRE(stream.synchronize().ok());

            std::vector<int32_t> got_ids(static_cast<size_t>(T) * K);
            std::vector<float>   got_wts(static_cast<size_t>(T) * K);
            REQUIRE(d_ids.value().copy_to_host(got_ids.data(), got_ids.size() * sizeof(int32_t)).ok());
            REQUIRE(d_wts.value().copy_to_host(got_wts.data(), got_wts.size() * sizeof(float)).ok());

            CHECK(got_ids == ref_ids);
            const auto st = compare_f32(got_wts, ref_wts);
            CHECK(st.max_abs < 2e-5);
        }
    }

    // Exact deterministic tie-breaking check (all zero router weights & zero bias -> experts 0..5!)
    {
        MoeRouterConfig cfg{};
        cfg.hidden_size       = 64u;
        cfg.n_experts         = 128u;
        cfg.top_k             = 6u;
        cfg.activation        = MoeRouterActivation::Sigmoid;
        cfg.normalize_weights = true;
        cfg.weight_scale      = 2.5f;

        const std::vector<uint16_t> x(8u * 64u, f32_to_f16(1.0f));
        const std::vector<float>    z_w(128u * 64u, 0.0f);
        auto d_x = HipDeviceBuffer::allocate(x.size() * sizeof(uint16_t), dev_id);
        auto d_w = HipDeviceBuffer::allocate(z_w.size() * sizeof(float), dev_id);
        auto d_l = HipDeviceBuffer::allocate(8u * 128u * sizeof(float), dev_id);
        auto d_i = HipDeviceBuffer::allocate(8u * 6u * sizeof(int32_t), dev_id);
        auto d_o = HipDeviceBuffer::allocate(8u * 6u * sizeof(float), dev_id);
        REQUIRE(d_x.value().copy_from_host(x.data(), x.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_w.value().copy_from_host(z_w.data(), z_w.size() * sizeof(float)).ok());

        REQUIRE(launch_moe_router_topk(
            stream, cfg, d_x.value().data(), d_w.value().as<const float>(), nullptr, 8u,
            d_l.value().as<float>(), d_i.value().as<int32_t>(), d_o.value().as<float>()).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<int32_t> got_ids(8u * 6u);
        std::vector<float>   got_wts(8u * 6u);
        REQUIRE(d_i.value().copy_to_host(got_ids.data(), got_ids.size() * sizeof(int32_t)).ok());
        REQUIRE(d_o.value().copy_to_host(got_wts.data(), got_wts.size() * sizeof(float)).ok());
        for (uint32_t t = 0u; t < 8u; ++t) {
            for (uint32_t k = 0u; k < 6u; ++k) {
                CHECK(got_ids[t * 6u + k] == static_cast<int32_t>(k));
                CHECK(got_wts[t * 6u + k] == doctest::Approx(2.5f / 6.0f).epsilon(1e-5f));
            }
        }
    }
}

TEST_CASE("WP2.2A GPU: ALL 33 Active Tier-A Quants through MoeBlock (T=1 decode, T=8 verify, T=128 prefill)") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    const HipStream& stream = stream_res.value();

    const uint32_t H = 256u;
    const uint32_t N = 256u;
    const uint32_t S = 256u;
    const uint32_t E = 4u;
    const uint32_t K = 2u;

    const auto rw = make_router_w(E, H, 1001u);
    const auto rb = make_router_bias(E, 1002u);
    auto d_rw = HipDeviceBuffer::allocate(rw.size() * sizeof(float), dev_id);
    auto d_rb = HipDeviceBuffer::allocate(rb.size() * sizeof(float), dev_id);
    REQUIRE(d_rw.value().copy_from_host(rw.data(), rw.size() * sizeof(float)).ok());
    REQUIRE(d_rb.value().copy_from_host(rb.data(), rb.size() * sizeof(float)).ok());

    const auto x1  = make_x_f16(1u, H, 2001u, 0.004f);
    const auto x8  = make_x_f16(8u, H, 2008u, 0.004f);
    const auto x64 = make_x_f16(64u, H, 2064u, 0.004f);
    auto d_x1  = HipDeviceBuffer::allocate(x1.size() * sizeof(uint16_t), dev_id);
    auto d_x8  = HipDeviceBuffer::allocate(x8.size() * sizeof(uint16_t), dev_id);
    auto d_x64 = HipDeviceBuffer::allocate(x64.size() * sizeof(uint16_t), dev_id);
    REQUIRE(d_x1.value().copy_from_host(x1.data(), x1.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_x8.value().copy_from_host(x8.data(), x8.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_x64.value().copy_from_host(x64.data(), x64.size() * sizeof(uint16_t)).ok());

    auto d_out = HipDeviceBuffer::allocate(64u * H * sizeof(float), dev_id);
    REQUIRE(d_out.ok());

    // Keep FP16 WMMA reference deterministic across all 33 quants (gfx12 FP8 ON vs OFF is also tested below!)
    ScopedGfx12NativeWmma disable_fp8(false);

    uint32_t tested_quants = 0u;
    for (QuantId q : kAllTierAQuantIds) {
        if (!is_quant_compiled(q)) {
            continue;
        }
        ++tested_quants;
        const std::string qname(quant_id_name(q));

        std::vector<SyntheticMatrix> up_mats;
        std::vector<SyntheticMatrix> dn_mats;
        std::vector<WeightTensor>    up_wts;
        std::vector<WeightTensor>    dn_wts;
        std::vector<std::span<const float>> up_refs;
        std::vector<std::span<const float>> dn_refs;
        up_mats.reserve(E);
        dn_mats.reserve(E);
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t base_s = 5000u + static_cast<uint32_t>(q) * 100u + e * 7u;
            up_mats.push_back(make_synthetic_matrix(dev_id, q, N, H, base_s));
            dn_mats.push_back(make_synthetic_matrix(dev_id, q, H, N, base_s + 3u));
        }
        for (uint32_t e = 0u; e < E; ++e) {
            up_wts.push_back(up_mats[e].tensor);
            dn_wts.push_back(dn_mats[e].tensor);
            up_refs.push_back(up_mats[e].dequant_ref);
            dn_refs.push_back(dn_mats[e].dequant_ref);
        }
        auto sh_up = make_synthetic_matrix(dev_id, q, S, H, 9000u + static_cast<uint32_t>(q) * 13u);
        auto sh_dn = make_synthetic_matrix(dev_id, q, H, S, 9005u + static_cast<uint32_t>(q) * 13u);

        VramArena arena = make_test_arena(dev_id, MoeExpertPointerTable::required_arena_bytes(E) + 4096ull);
        auto tbl_res = MoeExpertPointerTable::create_in_arena(arena, stream, up_wts, dn_wts);
        const std::string tbl_err = qname + ": " + tbl_res.status().to_string();
        REQUIRE_MESSAGE(tbl_res.ok(), tbl_err);

        MoeBlockConfig cfg{};
        cfg.layer_idx         = 0u;
        cfg.hidden_size       = H;
        cfg.expert_ffn_local  = N;
        cfg.shared_ffn_local  = S;
        cfg.n_experts         = E;
        cfg.top_k             = K;
        cfg.expert_up_quant   = q;
        cfg.expert_down_quant = q;
        cfg.router_activation = MoeRouterActivation::Sigmoid;
        cfg.normalize_weights = true;
        cfg.weight_scale      = 2.5f;

        MoeBlockWeights w{};
        w.router_w_f32    = d_rw.value().as<const float>();
        w.router_bias_f32 = d_rb.value().as<const float>();
        w.experts         = tbl_res.value().device_table();
        w.shared_up       = sh_up.tensor;
        w.shared_down     = sh_dn.tensor;

        MoeBlock blk(cfg, w);
        REQUIRE(blk.validate().ok());

        const size_t sc_bytes = blk.required_scratch_bytes(64u);
        auto d_sc = HipDeviceBuffer::allocate(sc_bytes, dev_id);
        REQUIRE(d_sc.ok());

        const struct {
            uint32_t                     T;
            const std::vector<uint16_t>* x_host;
            const void*                  x_dev;
        } runs[3] = {
            {1u, &x1, d_x1.value().data()},
            {8u, &x8, d_x8.value().data()},
            {64u, &x64, d_x64.value().data()},
        };

        for (const auto& run : runs) {
            MoeCpuReferenceParams rp{};
            rp.router.hidden_size       = H;
            rp.router.n_experts         = E;
            rp.router.top_k             = K;
            rp.router.activation        = MoeRouterActivation::Sigmoid;
            rp.router.normalize_weights = true;
            rp.router.weight_scale      = 2.5f;
            rp.expert_ffn_local         = N;
            rp.shared_ffn_local         = S;
            rp.x_norm_f16               = *run.x_host;
            rp.router_w_f32             = rw;
            rp.router_bias_f32          = rb;
            rp.up_experts_f32           = up_refs;
            rp.down_experts_f32         = dn_refs;
            rp.shared_up_f32            = sh_up.dequant_ref;
            rp.shared_down_f32          = sh_dn.dequant_ref;
            rp.T                        = run.T;

            std::vector<float> ref(static_cast<size_t>(run.T) * H, 0.0f);
            REQUIRE(moe_reference_cpu(rp, ref).ok());

            const std::string fwd_tag = qname + " T=" + std::to_string(run.T);
            REQUIRE_MESSAGE(
                blk.forward_local(stream, run.x_dev, d_out.value().as<float>(), run.T, d_sc.value().data(), sc_bytes).ok(),
                fwd_tag);
            REQUIRE(stream.synchronize().ok());

            std::vector<float> got(static_cast<size_t>(run.T) * H, 0.0f);
            REQUIRE(d_out.value().copy_to_host(got.data(), got.size() * sizeof(float)).ok());

            const auto st = compare_f32(got, ref, qname + " T=" + std::to_string(run.T));
            const std::string tag = qname + " T=" + std::to_string(run.T) +
                                    " rel_rmse=" + std::to_string(st.rel_rmse) +
                                    " cos=" + std::to_string(st.cos_sim) +
                                    " max_abs=" + std::to_string(st.max_abs);
            CHECK_MESSAGE(st.rel_rmse < 3.5e-2, tag);
            CHECK_MESSAGE(st.cos_sim > 0.999, tag);
        }
    }
    CHECK(tested_quants == kNumActiveTierAQuants);
    std::printf("[WP2.2A] Verified ALL %u/33 active Tier-A quants through MoeBlock (T=1, 8, 128)\n", tested_quants);
}

TEST_CASE("WP2.2A GPU: Exact Cascade-3 dims (H=2688, N=1856, S=3712, E=128, K=6), mixed quants & gfx12 FP8 parity") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    const HipStream& stream = stream_res.value();

    const uint32_t H = 2688u;
    const uint32_t N = 1856u;
    const uint32_t S = 3712u;
    const uint32_t E = 128u;
    const uint32_t K = 6u;
    const uint32_t kUniqueBank = 2u; // Mapped cyclically across all 128 expert slots

    const auto rw = make_router_w(E, H, 7001u);
    const auto rb = make_router_bias(E, 7002u);
    auto d_rw = HipDeviceBuffer::allocate(rw.size() * sizeof(float), dev_id);
    auto d_rb = HipDeviceBuffer::allocate(rb.size() * sizeof(float), dev_id);
    REQUIRE(d_rw.value().copy_from_host(rw.data(), rw.size() * sizeof(float)).ok());
    REQUIRE(d_rb.value().copy_from_host(rb.data(), rb.size() * sizeof(float)).ok());

    const auto x1   = make_x_f16(1u, H, 7101u, 0.008f);
    const auto x8   = make_x_f16(8u, H, 7108u, 0.008f);
    const auto x128 = make_x_f16(128u, H, 7128u, 0.008f);
    auto d_x1   = HipDeviceBuffer::allocate(x1.size() * sizeof(uint16_t), dev_id);
    auto d_x8   = HipDeviceBuffer::allocate(x8.size() * sizeof(uint16_t), dev_id);
    auto d_x128 = HipDeviceBuffer::allocate(x128.size() * sizeof(uint16_t), dev_id);
    REQUIRE(d_x1.value().copy_from_host(x1.data(), x1.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_x8.value().copy_from_host(x8.data(), x8.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_x128.value().copy_from_host(x128.data(), x128.size() * sizeof(uint16_t)).ok());

    auto d_out = HipDeviceBuffer::allocate(128u * H * sizeof(float), dev_id);
    REQUIRE(d_out.ok());

    struct CascadeCase {
        const char* label;
        QuantId     up_q;
        QuantId     dn_q;
        QuantId     sh_q;
    };
    const CascadeCase cases[] = {
        {"IQ4_NL",             QuantId::IQ4_NL, QuantId::IQ4_NL, QuantId::IQ4_NL},
        {"Q2_0",               QuantId::Q2_0,   QuantId::Q2_0,   QuantId::Q8_0},
        {"Q8_0",               QuantId::Q8_0,   QuantId::Q8_0,   QuantId::Q8_0},
        {"MXFP4",              QuantId::MXFP4,  QuantId::MXFP4,  QuantId::MXFP4},
        {"NVFP4",              QuantId::NVFP4,  QuantId::NVFP4,  QuantId::NVFP4},
        {"BF16",               QuantId::BF16,   QuantId::BF16,   QuantId::BF16},
        {"Mixed_Q3M_Q20_IQ4",  QuantId::Q2_0,   QuantId::IQ4_NL, QuantId::Q8_0},
    };

    for (const auto& cc : cases) {
        std::vector<SyntheticMatrix> up_bank;
        std::vector<SyntheticMatrix> dn_bank;
        for (uint32_t b = 0u; b < kUniqueBank; ++b) {
            up_bank.push_back(make_synthetic_matrix(dev_id, cc.up_q, N, H, 8000u + b * 17u, false, 0.5f));
            dn_bank.push_back(make_synthetic_matrix(dev_id, cc.dn_q, H, N, 8100u + b * 17u, false, 0.5f));
        }
        auto sh_up = make_synthetic_matrix(dev_id, cc.sh_q, S, H, 8200u, false, 0.5f);
        auto sh_dn = make_synthetic_matrix(dev_id, cc.sh_q, H, S, 8300u, false, 0.5f);

        std::vector<WeightTensor>           up_wts(E);
        std::vector<WeightTensor>           dn_wts(E);
        std::vector<std::span<const float>> up_refs(E);
        std::vector<std::span<const float>> dn_refs(E);
        for (uint32_t e = 0u; e < E; ++e) {
            up_wts[e]  = up_bank[e % kUniqueBank].tensor;
            dn_wts[e]  = dn_bank[e % kUniqueBank].tensor;
            up_refs[e] = up_bank[e % kUniqueBank].dequant_ref;
            dn_refs[e] = dn_bank[e % kUniqueBank].dequant_ref;
        }

        VramArena arena = make_test_arena(dev_id, MoeExpertPointerTable::required_arena_bytes(E) + 4096ull);
        auto tbl = MoeExpertPointerTable::create_in_arena(arena, stream, up_wts, dn_wts);
        REQUIRE(tbl.ok());

        MoeBlockConfig cfg{};
        cfg.hidden_size       = H;
        cfg.expert_ffn_local  = N;
        cfg.shared_ffn_local  = S;
        cfg.n_experts         = E;
        cfg.top_k             = K;
        cfg.expert_up_quant   = cc.up_q;
        cfg.expert_down_quant = cc.dn_q;
        cfg.router_activation = MoeRouterActivation::Sigmoid;
        cfg.normalize_weights = true;
        cfg.weight_scale      = 2.5f;

        MoeBlockWeights w{};
        w.router_w_f32    = d_rw.value().as<const float>();
        w.router_bias_f32 = d_rb.value().as<const float>();
        w.experts         = tbl.value().device_table();
        w.shared_up       = sh_up.tensor;
        w.shared_down     = sh_dn.tensor;

        MoeBlock blk(cfg, w);
        REQUIRE(blk.validate().ok());
        const size_t sc_bytes = blk.required_scratch_bytes(128u);
        auto d_sc = HipDeviceBuffer::allocate(sc_bytes, dev_id);
        REQUIRE(d_sc.ok());

        // Check T=1 (and T=8 on representative IQ4_NL & Mixed Q3_M cases) vs CPU reference
        const bool check_t8 = (cc.up_q == QuantId::IQ4_NL || cc.up_q == QuantId::Q2_0);
        for (uint32_t T : (check_t8 ? std::vector<uint32_t>{1u, 8u} : std::vector<uint32_t>{1u})) {
            const auto& x_h = (T == 1u) ? x1 : x8;
            const void* x_d = (T == 1u) ? d_x1.value().data() : d_x8.value().data();
            MoeCpuReferenceParams rp{};
            rp.router.hidden_size       = H;
            rp.router.n_experts         = E;
            rp.router.top_k             = K;
            rp.router.activation        = MoeRouterActivation::Sigmoid;
            rp.router.normalize_weights = true;
            rp.router.weight_scale      = 2.5f;
            rp.expert_ffn_local         = N;
            rp.shared_ffn_local         = S;
            rp.x_norm_f16               = x_h;
            rp.router_w_f32             = rw;
            rp.router_bias_f32          = rb;
            rp.up_experts_f32           = up_refs;
            rp.down_experts_f32         = dn_refs;
            rp.shared_up_f32            = sh_up.dequant_ref;
            rp.shared_down_f32          = sh_dn.dequant_ref;
            rp.T                        = T;

            std::vector<float> ref(static_cast<size_t>(T) * H, 0.0f);
            REQUIRE(moe_reference_cpu(rp, ref).ok());

            REQUIRE(blk.forward_local(stream, x_d, d_out.value().as<float>(), T, d_sc.value().data(), sc_bytes).ok());
            REQUIRE(stream.synchronize().ok());

            std::vector<float> got(static_cast<size_t>(T) * H, 0.0f);
            REQUIRE(d_out.value().copy_to_host(got.data(), got.size() * sizeof(float)).ok());

            const auto st = compare_f32(got, ref, std::string(cc.label) + " T=" + std::to_string(T));
            const std::string tag = std::string(cc.label) + " T=" + std::to_string(T) +
                                    " rel_rmse=" + std::to_string(st.rel_rmse) +
                                    " cos=" + std::to_string(st.cos_sim);
            CHECK_MESSAGE(st.rel_rmse < 3.0e-2, tag);
            CHECK_MESSAGE(st.cos_sim > 0.999, tag);
        }

        // Check T=128 prefill: FP16 WMMA (--gfx12-native-wmma off) vs native FP8 WMMA (--gfx12-native-wmma on)!
        std::vector<float> out_fp16(128u * H, 0.0f);
        std::vector<float> out_fp8(128u * H, 0.0f);
        {
            ScopedGfx12NativeWmma g(false);
            REQUIRE(blk.forward_local(stream, d_x128.value().data(), d_out.value().as<float>(), 128u, d_sc.value().data(), sc_bytes).ok());
            REQUIRE(stream.synchronize().ok());
            REQUIRE(d_out.value().copy_to_host(out_fp16.data(), out_fp16.size() * sizeof(float)).ok());
        }
        {
            ScopedGfx12NativeWmma g(true);
            REQUIRE(blk.forward_local(stream, d_x128.value().data(), d_out.value().as<float>(), 128u, d_sc.value().data(), sc_bytes).ok());
            REQUIRE(stream.synchronize().ok());
            REQUIRE(d_out.value().copy_to_host(out_fp8.data(), out_fp8.size() * sizeof(float)).ok());
        }
        const auto st_fp8 = compare_f32(out_fp8, out_fp16);
        const std::string tag = std::string(cc.label) + " T=128 gfx12_fp8_vs_fp16 rel_rmse=" +
                                std::to_string(st_fp8.rel_rmse) + " cos=" + std::to_string(st_fp8.cos_sim);
        CHECK_MESSAGE(st_fp8.cos_sim > 0.992, tag);
        CHECK_MESSAGE(st_fp8.rel_rmse < 1.2e-1, tag);
    }
}

TEST_CASE("WP2.2A GPU: Mixed VRAM + Pinned Host Overflow bit-exact, TP=2 960/896 split, HIP Graph, & Multi-Block Slab") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    // -----------------------------------------------------------------------
    // A. Mixed VRAM + GPU-Mapped Pinned Host Overflow == 100% VRAM bit-exact!
    // -----------------------------------------------------------------------
    {
        const uint32_t H = 512u;
        const uint32_t N = 320u; // non-256 multiple of 64!
        const uint32_t E = 8u;
        const uint32_t K = 4u;

        const auto rw = make_router_w(E, H, 9101u);
        const auto rb = make_router_bias(E, 9102u);
        auto d_rw = HipDeviceBuffer::allocate(rw.size() * sizeof(float), dev_id);
        auto d_rb = HipDeviceBuffer::allocate(rb.size() * sizeof(float), dev_id);
        REQUIRE(d_rw.value().copy_from_host(rw.data(), rw.size() * sizeof(float)).ok());
        REQUIRE(d_rb.value().copy_from_host(rb.data(), rb.size() * sizeof(float)).ok());

        std::vector<SyntheticMatrix> up_vram, dn_vram, up_mixed, dn_mixed;
        std::vector<WeightTensor>    uw_vram, dw_vram, uw_mixed, dw_mixed;
        std::vector<uint8_t>         in_host_flags(E, uint8_t{0});

        for (uint32_t e = 0u; e < E; ++e) {
            const bool overflow = ((e & 1u) != 0u); // 50% VRAM, 50% GPU-mapped pinned host RAM!
            in_host_flags[e]    = overflow ? uint8_t{1} : uint8_t{0};
            up_vram.push_back(make_synthetic_matrix(dev_id, QuantId::Q2_0, N, H, 9200u + e * 5u, false));
            dn_vram.push_back(make_synthetic_matrix(dev_id, QuantId::IQ4_NL, H, N, 9300u + e * 5u, false));
            up_mixed.push_back(make_synthetic_matrix(dev_id, QuantId::Q2_0, N, H, 9200u + e * 5u, overflow));
            dn_mixed.push_back(make_synthetic_matrix(dev_id, QuantId::IQ4_NL, H, N, 9300u + e * 5u, overflow));
        }
        for (uint32_t e = 0u; e < E; ++e) {
            uw_vram.push_back(up_vram[e].tensor);
            dw_vram.push_back(dn_vram[e].tensor);
            uw_mixed.push_back(up_mixed[e].tensor);
            dw_mixed.push_back(dn_mixed[e].tensor);
        }

        VramArena arena = make_test_arena(dev_id, 2ull * MoeExpertPointerTable::required_arena_bytes(E) + 4096ull);
        auto tbl_vram  = MoeExpertPointerTable::create_in_arena(arena, stream, uw_vram, dw_vram);
        auto tbl_mixed = MoeExpertPointerTable::create_in_arena(arena, stream, uw_mixed, dw_mixed, in_host_flags);
        REQUIRE(tbl_vram.ok());
        REQUIRE(tbl_mixed.ok());
        CHECK(tbl_mixed.value().vram_expert_count() == 4u);
        CHECK(tbl_mixed.value().host_overflow_expert_count() == 4u);

        MoeBlockConfig cfg{};
        cfg.hidden_size       = H;
        cfg.expert_ffn_local  = N;
        cfg.n_experts         = E;
        cfg.top_k             = K;
        cfg.expert_up_quant   = QuantId::Q2_0;
        cfg.expert_down_quant = QuantId::IQ4_NL;
        cfg.weight_scale      = 2.5f;

        MoeBlockWeights w_vram{d_rw.value().as<const float>(), d_rb.value().as<const float>(), tbl_vram.value().device_table(), {}, {}};
        MoeBlockWeights w_mixed{d_rw.value().as<const float>(), d_rb.value().as<const float>(), tbl_mixed.value().device_table(), {}, {}};
        MoeBlock blk_vram(cfg, w_vram);
        MoeBlock blk_mixed(cfg, w_mixed);

        const size_t sc_b = blk_vram.required_scratch_bytes(128u);
        auto d_sc   = HipDeviceBuffer::allocate(sc_b, dev_id);
        auto d_out1 = HipDeviceBuffer::allocate(128u * H * sizeof(float), dev_id);
        auto d_out2 = HipDeviceBuffer::allocate(128u * H * sizeof(float), dev_id);

        for (uint32_t T : {1u, 8u, 128u}) {
            const auto x = make_x_f16(T, H, 9400u + T);
            auto d_x = HipDeviceBuffer::allocate(x.size() * sizeof(uint16_t), dev_id);
            REQUIRE(d_x.value().copy_from_host(x.data(), x.size() * sizeof(uint16_t)).ok());

            REQUIRE(blk_vram.forward_local(stream, d_x.value().data(), d_out1.value().as<float>(), T, d_sc.value().data(), sc_b).ok());
            REQUIRE(blk_mixed.forward_local(stream, d_x.value().data(), d_out2.value().as<float>(), T, d_sc.value().data(), sc_b).ok());
            REQUIRE(stream.synchronize().ok());

            std::vector<float> o1(static_cast<size_t>(T) * H);
            std::vector<float> o2(static_cast<size_t>(T) * H);
            REQUIRE(d_out1.value().copy_to_host(o1.data(), o1.size() * sizeof(float)).ok());
            REQUIRE(d_out2.value().copy_to_host(o2.data(), o2.size() * sizeof(float)).ok());
            CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0);
        }

        // -------------------------------------------------------------------
        // B. HIP Graph Capture + 20x Replay == --no-graphs Bit-Identical
        //    + HotLoopGuard 0 Violations (on MIXED VRAM + Pinned Host!)
        // -------------------------------------------------------------------
        for (uint32_t T : {1u, 8u}) {
            const auto x = make_x_f16(T, H, 9500u + T);
            auto d_x = HipDeviceBuffer::allocate(x.size() * sizeof(uint16_t), dev_id);
            REQUIRE(d_x.value().copy_from_host(x.data(), x.size() * sizeof(uint16_t)).ok());

            // Eager reference (--no-graphs)
            REQUIRE(blk_mixed.forward_local(stream, d_x.value().data(), d_out1.value().as<float>(), T, d_sc.value().data(), sc_b).ok());
            REQUIRE(stream.synchronize().ok());
            std::vector<float> eager_out(static_cast<size_t>(T) * H);
            REQUIRE(d_out1.value().copy_to_host(eager_out.data(), eager_out.size() * sizeof(float)).ok());

            // Capture static HIP Graph via GraphCache + 20x replay under HotLoopGuard (0 hipMalloc/hipFree!)
            GraphCache gcache(/*graphs_enabled=*/true);
            const GraphKey gkey{1u, T, 0u};
            auto record = [&](HipStream& s) {
                return blk_mixed.forward_local(s, d_x.value().data(), d_out2.value().as<float>(), T, d_sc.value().data(), sc_b);
            };
            REQUIRE(gcache.execute_or_capture(gkey, stream, record).ok());
            CHECK(gcache.stats().captures == 1u);

            const uint64_t viol_before = HotLoopGuard::violation_count();
            {
                HotLoopGuard hot_guard;
                for (int it = 0; it < 20; ++it) {
                    REQUIRE(gcache.execute_or_capture(gkey, stream, record).ok());
                }
                REQUIRE(stream.synchronize().ok());
            }
            CHECK(HotLoopGuard::violation_count() == viol_before);
            CHECK(gcache.stats().hits == 20u);
            std::vector<float> graph_out(static_cast<size_t>(T) * H);
            REQUIRE(d_out2.value().copy_to_host(graph_out.data(), graph_out.size() * sizeof(float)).ok());
            CHECK(std::memcmp(eager_out.data(), graph_out.data(), eager_out.size() * sizeof(float)) == 0);
        }
    }

    // -----------------------------------------------------------------------
    // C. TP=2 Sharding (Cascade-3 1856 -> 960/896, 3712 -> 1920/1792) == 1x!
    // -----------------------------------------------------------------------
    {
        const uint32_t H    = 256u;
        const uint32_t N    = 1856u;
        const uint32_t S    = 3712u;
        const uint32_t E    = 8u;
        const uint32_t K    = 4u;
        const uint32_t T    = 8u;

        const uint32_t align  = compute_moe_min_col_align(QuantId::Q2_0, QuantId::IQ4_NL, QuantId::Q8_0, QuantId::Q8_0);
        auto shards_res = compute_moe_tp_shards(N, S, 2u, align);
        REQUIRE(shards_res.ok());
        const auto& s0 = shards_res.value()[0];
        const auto& s1 = shards_res.value()[1];
        REQUIRE(s0.expert_ffn_local == 960u);
        REQUIRE(s1.expert_ffn_local == 896u);
        REQUIRE(s0.shared_ffn_local == 1920u);
        REQUIRE(s1.shared_ffn_local == 1792u);

        // Helper to slice a raw GGUF matrix along rows OR columns (col_off & col_len multiples of 64!)
        auto repack_row_slice = [&](QuantId q, const std::vector<uint8_t>& raw, uint32_t r0, uint32_t r1, uint32_t cols) {
            const uint32_t rows = r1 - r0;
            const uint64_t rep_b = repacked_matrix_bytes(q, rows, cols);
            std::vector<uint8_t> rep(static_cast<size_t>(rep_b), 0u);
            REQUIRE(repack_gguf_rows_to_tile32x256(q, raw, r0, r1, cols, rep).ok());
            auto db = HipDeviceBuffer::allocate(static_cast<size_t>(rep_b), dev_id);
            REQUIRE(db.ok());
            REQUIRE(db.value().copy_from_host(rep.data(), static_cast<size_t>(rep_b)).ok());
            WeightTensor wt = WeightTensor::make_repacked(db.value().data(), rows, cols, q);
            wt.fp8_w_scale  = compute_tile32x256_fp8_w_scale(q, rep, rows, cols);
            return std::make_pair(std::move(db.value()), wt);
        };
        auto repack_col_slice = [&](QuantId q, const std::vector<uint8_t>& raw, uint32_t rows, uint32_t full_cols, uint32_t c0, uint32_t c_len) {
            const uint32_t blk_sz = gguf_quant_block_size(q);
            const uint32_t blk_b  = gguf_quant_block_bytes(q);
            REQUIRE((c0 % blk_sz) == 0u);
            REQUIRE((c_len % blk_sz) == 0u);
            const uint64_t full_rb  = raw_gguf_row_bytes(q, full_cols);
            const uint64_t slice_rb = raw_gguf_row_bytes(q, c_len);
            const uint64_t byte_off = static_cast<uint64_t>(c0 / blk_sz) * blk_b;
            std::vector<uint8_t> sliced_raw(static_cast<size_t>(slice_rb * rows), 0u);
            for (uint32_t r = 0u; r < rows; ++r) {
                std::memcpy(sliced_raw.data() + static_cast<size_t>(r) * slice_rb,
                            raw.data() + static_cast<size_t>(r) * full_rb + byte_off,
                            static_cast<size_t>(slice_rb));
            }
            const uint64_t rep_b = repacked_matrix_bytes(q, rows, c_len);
            std::vector<uint8_t> rep(static_cast<size_t>(rep_b), 0u);
            REQUIRE(repack_gguf_rows_to_tile32x256(q, sliced_raw, 0u, rows, c_len, rep).ok());
            auto db = HipDeviceBuffer::allocate(static_cast<size_t>(rep_b), dev_id);
            REQUIRE(db.ok());
            REQUIRE(db.value().copy_from_host(rep.data(), static_cast<size_t>(rep_b)).ok());
            WeightTensor wt = WeightTensor::make_repacked(db.value().data(), rows, c_len, q);
            wt.fp8_w_scale  = compute_tile32x256_fp8_w_scale(q, rep, rows, c_len);
            return std::make_pair(std::move(db.value()), wt);
        };

        std::vector<HipDeviceBuffer> bufs;
        std::vector<WeightTensor> up_full(E), dn_full(E), up_r0(E), dn_r0(E), up_r1(E), dn_r1(E);
        for (uint32_t e = 0u; e < E; ++e) {
            std::vector<uint8_t> raw_up, raw_dn;
            fill_raw_gguf_matrix(QuantId::Q2_0, N, H, 10000u + e * 11u, raw_up, 0.5f);
            fill_raw_gguf_matrix(QuantId::IQ4_NL, H, N, 11000u + e * 11u, raw_dn, 0.5f);

            auto pf_u = repack_row_slice(QuantId::Q2_0, raw_up, 0u, N, H);
            auto pf_d = repack_col_slice(QuantId::IQ4_NL, raw_dn, H, N, 0u, N);
            up_full[e] = pf_u.second; dn_full[e] = pf_d.second;
            bufs.push_back(std::move(pf_u.first)); bufs.push_back(std::move(pf_d.first));

            auto p0_u = repack_row_slice(QuantId::Q2_0, raw_up, s0.expert_ffn_offset, s0.expert_ffn_offset + s0.expert_ffn_local, H);
            auto p0_d = repack_col_slice(QuantId::IQ4_NL, raw_dn, H, N, s0.expert_ffn_offset, s0.expert_ffn_local);
            up_r0[e] = p0_u.second; dn_r0[e] = p0_d.second;
            bufs.push_back(std::move(p0_u.first)); bufs.push_back(std::move(p0_d.first));

            auto p1_u = repack_row_slice(QuantId::Q2_0, raw_up, s1.expert_ffn_offset, s1.expert_ffn_offset + s1.expert_ffn_local, H);
            auto p1_d = repack_col_slice(QuantId::IQ4_NL, raw_dn, H, N, s1.expert_ffn_offset, s1.expert_ffn_local);
            up_r1[e] = p1_u.second; dn_r1[e] = p1_d.second;
            bufs.push_back(std::move(p1_u.first)); bufs.push_back(std::move(p1_d.first));
        }

        std::vector<uint8_t> raw_shu, raw_shd;
        fill_raw_gguf_matrix(QuantId::Q8_0, S, H, 12000u, raw_shu, 0.5f);
        fill_raw_gguf_matrix(QuantId::Q8_0, H, S, 12001u, raw_shd, 0.5f);
        auto sh_fu = repack_row_slice(QuantId::Q8_0, raw_shu, 0u, S, H);
        auto sh_fd = repack_col_slice(QuantId::Q8_0, raw_shd, H, S, 0u, S);
        auto sh_0u = repack_row_slice(QuantId::Q8_0, raw_shu, s0.shared_ffn_offset, s0.shared_ffn_offset + s0.shared_ffn_local, H);
        auto sh_0d = repack_col_slice(QuantId::Q8_0, raw_shd, H, S, s0.shared_ffn_offset, s0.shared_ffn_local);
        auto sh_1u = repack_row_slice(QuantId::Q8_0, raw_shu, s1.shared_ffn_offset, s1.shared_ffn_offset + s1.shared_ffn_local, H);
        auto sh_1d = repack_col_slice(QuantId::Q8_0, raw_shd, H, S, s1.shared_ffn_offset, s1.shared_ffn_local);

        const auto rw = make_router_w(E, H, 12500u);
        const auto rb = make_router_bias(E, 12501u);
        const auto x  = make_x_f16(T, H, 12502u, 0.015f);
        auto d_rw = HipDeviceBuffer::allocate(rw.size() * sizeof(float), dev_id);
        auto d_rb = HipDeviceBuffer::allocate(rb.size() * sizeof(float), dev_id);
        auto d_x  = HipDeviceBuffer::allocate(x.size() * sizeof(uint16_t), dev_id);
        REQUIRE(d_rw.value().copy_from_host(rw.data(), rw.size() * sizeof(float)).ok());
        REQUIRE(d_rb.value().copy_from_host(rb.data(), rb.size() * sizeof(float)).ok());
        REQUIRE(d_x.value().copy_from_host(x.data(), x.size() * sizeof(uint16_t)).ok());

        VramArena arena = make_test_arena(dev_id, 4ull * MoeExpertPointerTable::required_arena_bytes(E) + 4096ull);
        auto tbl_f = MoeExpertPointerTable::create_in_arena(arena, stream, up_full, dn_full);
        auto tbl_0 = MoeExpertPointerTable::create_in_arena(arena, stream, up_r0, dn_r0);
        auto tbl_1 = MoeExpertPointerTable::create_in_arena(arena, stream, up_r1, dn_r1);
        REQUIRE(tbl_f.ok()); REQUIRE(tbl_0.ok()); REQUIRE(tbl_1.ok());

        auto make_blk = [&](uint32_t nl, uint32_t sl, const MoeExpertDeviceTable& tbl, const WeightTensor& su, const WeightTensor& sd) {
            MoeBlockConfig c{};
            c.hidden_size       = H;
            c.expert_ffn_local  = nl;
            c.shared_ffn_local  = sl;
            c.n_experts         = E;
            c.top_k             = K;
            c.expert_up_quant   = QuantId::Q2_0;
            c.expert_down_quant = QuantId::IQ4_NL;
            c.weight_scale      = 2.5f;
            MoeBlockWeights w{d_rw.value().as<const float>(), d_rb.value().as<const float>(), tbl, su, sd};
            return MoeBlock(c, w);
        };

        MoeBlock blk_f = make_blk(N, S, tbl_f.value().device_table(), sh_fu.second, sh_fd.second);
        MoeBlock blk_0 = make_blk(s0.expert_ffn_local, s0.shared_ffn_local, tbl_0.value().device_table(), sh_0u.second, sh_0d.second);
        MoeBlock blk_1 = make_blk(s1.expert_ffn_local, s1.shared_ffn_local, tbl_1.value().device_table(), sh_1u.second, sh_1d.second);

        const size_t sc_b = blk_f.required_scratch_bytes(T);
        auto d_sc = HipDeviceBuffer::allocate(sc_b, dev_id);
        auto d_yf = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        auto d_y0 = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        auto d_y1 = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);

        REQUIRE(blk_f.forward_local(stream, d_x.value().data(), d_yf.value().as<float>(), T, d_sc.value().data(), sc_b).ok());
        REQUIRE(blk_0.forward_local(stream, d_x.value().data(), d_y0.value().as<float>(), T, d_sc.value().data(), sc_b).ok());
        REQUIRE(blk_1.forward_local(stream, d_x.value().data(), d_y1.value().as<float>(), T, d_sc.value().data(), sc_b).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> yf(T * H), y0(T * H), y1(T * H), y_tp(T * H);
        REQUIRE(d_yf.value().copy_to_host(yf.data(), yf.size() * sizeof(float)).ok());
        REQUIRE(d_y0.value().copy_to_host(y0.data(), y0.size() * sizeof(float)).ok());
        REQUIRE(d_y1.value().copy_to_host(y1.data(), y1.size() * sizeof(float)).ok());
        for (size_t i = 0u; i < yf.size(); ++i) {
            y_tp[i] = y0[i] + y1[i];
        }
        const auto st = compare_f32(y_tp, yf);
        const std::string tp_rmse_msg = "TP=2 vs 1x rel_rmse=" + std::to_string(st.rel_rmse);
        const std::string tp_cos_msg  = "TP=2 vs 1x cos=" + std::to_string(st.cos_sim);
        CHECK_MESSAGE(st.rel_rmse < 1e-4, tp_rmse_msg);
        CHECK_MESSAGE(st.cos_sim > 0.999999, tp_cos_msg);
    }

    // -----------------------------------------------------------------------
    // D. Multi-Block Bucketing (M = 512 * 6 = 3072 > 2048) & Slab Streaming (T=192, slab=128)
    // -----------------------------------------------------------------------
    {
        const uint32_t H = 128u;
        const uint32_t N = 128u;
        const uint32_t E = 16u;
        const uint32_t K = 6u;
        const uint32_t T = 512u; // M = 3072 -> exercises 3-kernel multi-block zero-atomic bucketing!

        const auto rw = make_router_w(E, H, 14001u);
        const auto rb = make_router_bias(E, 14002u);
        const auto x  = make_x_f16(T, H, 14003u, 0.015f);
        auto d_rw = HipDeviceBuffer::allocate(rw.size() * sizeof(float), dev_id);
        auto d_rb = HipDeviceBuffer::allocate(rb.size() * sizeof(float), dev_id);
        auto d_x  = HipDeviceBuffer::allocate(x.size() * sizeof(uint16_t), dev_id);
        REQUIRE(d_rw.value().copy_from_host(rw.data(), rw.size() * sizeof(float)).ok());
        REQUIRE(d_rb.value().copy_from_host(rb.data(), rb.size() * sizeof(float)).ok());
        REQUIRE(d_x.value().copy_from_host(x.data(), x.size() * sizeof(uint16_t)).ok());

        std::vector<SyntheticMatrix> up_m, dn_m;
        std::vector<WeightTensor>    up_w, dn_w;
        std::vector<std::span<const float>> up_r, dn_r;
        for (uint32_t e = 0u; e < E; ++e) {
            up_m.push_back(make_synthetic_matrix(dev_id, QuantId::IQ4_NL, N, H, 14100u + e * 3u));
            dn_m.push_back(make_synthetic_matrix(dev_id, QuantId::Q8_0, H, N, 14200u + e * 3u));
        }
        for (uint32_t e = 0u; e < E; ++e) {
            up_w.push_back(up_m[e].tensor);
            dn_w.push_back(dn_m[e].tensor);
            up_r.push_back(up_m[e].dequant_ref);
            dn_r.push_back(dn_m[e].dequant_ref);
        }

        VramArena arena = make_test_arena(dev_id, MoeExpertPointerTable::required_arena_bytes(E) + 4096ull);
        auto tbl = MoeExpertPointerTable::create_in_arena(arena, stream, up_w, dn_w);
        REQUIRE(tbl.ok());

        MoeBlockConfig cfg{};
        cfg.hidden_size       = H;
        cfg.expert_ffn_local  = N;
        cfg.n_experts         = E;
        cfg.top_k             = K;
        cfg.expert_up_quant   = QuantId::IQ4_NL;
        cfg.expert_down_quant = QuantId::Q8_0;
        cfg.weight_scale      = 2.5f;
        cfg.max_slab_tokens   = 512u; // single slab M=3072 -> tests multi-block bucketing!

        MoeBlockWeights w{d_rw.value().as<const float>(), d_rb.value().as<const float>(), tbl.value().device_table(), {}, {}};
        MoeBlock blk_full(cfg, w);

        auto cfg_slab = cfg;
        cfg_slab.max_slab_tokens = 192u; // 3 slabs (192 + 192 + 128) -> tests slab streaming loop!
        MoeBlock blk_slab(cfg_slab, w);

        const size_t sc_b = blk_full.required_scratch_bytes(T);
        auto d_sc = HipDeviceBuffer::allocate(sc_b, dev_id);
        auto d_o1 = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        auto d_o2 = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);

        ScopedGfx12NativeWmma g(false);
        REQUIRE(blk_full.forward_local(stream, d_x.value().data(), d_o1.value().as<float>(), T, d_sc.value().data(), sc_b).ok());
        REQUIRE(blk_slab.forward_local(stream, d_x.value().data(), d_o2.value().as<float>(), T, d_sc.value().data(), sc_b).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> o1(T * H), o2(T * H), ref(T * H);
        REQUIRE(d_o1.value().copy_to_host(o1.data(), o1.size() * sizeof(float)).ok());
        REQUIRE(d_o2.value().copy_to_host(o2.data(), o2.size() * sizeof(float)).ok());

        MoeCpuReferenceParams rp{};
        rp.router.hidden_size = H; rp.router.n_experts = E; rp.router.top_k = K; rp.router.weight_scale = 2.5f;
        rp.expert_ffn_local = N; rp.x_norm_f16 = x; rp.router_w_f32 = rw; rp.router_bias_f32 = rb;
        rp.up_experts_f32 = up_r; rp.down_experts_f32 = dn_r; rp.T = T;
        REQUIRE(moe_reference_cpu(rp, ref).ok());

        CHECK(compare_f32(o1, ref).rel_rmse < 2.0e-2);
        CHECK(compare_f32(o2, ref).rel_rmse < 2.0e-2);
        // Multi-block M=3072 bucketing vs 3-slab M<=1152 single-WG bucketing must be bit-identical!
        CHECK(std::memcmp(o1.data(), o2.data(), o1.size() * sizeof(float)) == 0);
    }

    // -----------------------------------------------------------------------
    // E. Optional ILoRAHook (ProjectionKind::MoeUp & ProjectionKind::MoeDown)
    // -----------------------------------------------------------------------
    {
        struct RecordingLoraHook : public valinor::engine::ILoRAHook {
            struct Call {
                uint32_t       rank;
                uint32_t       layer;
                valinor::engine::ProjectionKind proj;
                bool           out_f32;
                uint32_t       T;
                uint32_t       in_dim;
                uint32_t       out_dim;
                uint32_t       row_off;
            };
            std::vector<Call> calls;
            Status apply_delta(
                const HipStream&,
                uint32_t rank,
                uint32_t layer_idx,
                valinor::engine::ProjectionKind proj,
                const void*,
                void*,
                bool out_is_f32,
                uint32_t T,
                uint32_t in_dim,
                uint32_t out_dim,
                uint32_t out_row_offset) override {
                calls.push_back(Call{rank, layer_idx, proj, out_is_f32, T, in_dim, out_dim, out_row_offset});
                return Status::Ok();
            }
            Status apply_embedding_delta(
                const HipStream&, const int32_t*, uint32_t, float*, uint32_t, uint32_t) override {
                return Status::Ok();
            }
            Status apply_embedding_delta_host(
                std::span<const int32_t>, std::span<float>, uint32_t, uint32_t) override {
                return Status::Ok();
            }
        };

        const uint32_t H = 128u;
        const uint32_t S = 128u;
        auto sh_up = make_synthetic_matrix(dev_id, QuantId::Q8_0, S, H, 15001u);
        auto sh_dn = make_synthetic_matrix(dev_id, QuantId::Q8_0, H, S, 15002u);

        MoeBlockConfig cfg{};
        cfg.layer_idx             = 7u;
        cfg.rank                  = 1u;
        cfg.hidden_size           = H;
        cfg.expert_ffn_local      = 0u;
        cfg.shared_ffn_local      = S;
        cfg.shared_ffn_row_offset = 1920u;
        MoeBlockWeights w{};
        w.shared_up   = sh_up.tensor;
        w.shared_down = sh_dn.tensor;

        MoeBlock blk(cfg, w);
        REQUIRE(blk.validate().ok());
        const auto x   = make_x_f16(4u, H, 15003u);
        auto d_x       = HipDeviceBuffer::allocate(x.size() * sizeof(uint16_t), dev_id);
        auto d_y       = HipDeviceBuffer::allocate(4u * H * sizeof(float), dev_id);
        const size_t sb = blk.required_scratch_bytes(4u);
        auto d_sc      = HipDeviceBuffer::allocate(sb, dev_id);
        REQUIRE(d_x.value().copy_from_host(x.data(), x.size() * sizeof(uint16_t)).ok());

        RecordingLoraHook hook;
        REQUIRE(blk.forward_local(stream, d_x.value().data(), d_y.value().as<float>(), 4u, d_sc.value().data(), sb, &hook).ok());
        REQUIRE(stream.synchronize().ok());
        REQUIRE(hook.calls.size() == 2u);
        CHECK(hook.calls[0].proj == valinor::engine::ProjectionKind::MoeUp);
        CHECK(hook.calls[0].rank == 1u);
        CHECK(hook.calls[0].layer == 7u);
        CHECK_FALSE(hook.calls[0].out_f32);
        CHECK(hook.calls[0].in_dim == H);
        CHECK(hook.calls[0].out_dim == S);
        CHECK(hook.calls[0].row_off == 1920u);
        CHECK(hook.calls[1].proj == valinor::engine::ProjectionKind::MoeDown);
        CHECK(hook.calls[1].out_f32);
        CHECK(hook.calls[1].in_dim == S);
        CHECK(hook.calls[1].out_dim == H);
        CHECK(hook.calls[1].row_off == 0u);
    }

    // 4. Compact-tail packing bit-exact parity (IQ4_NL + Q2_0) & dynamic pointer-table swap under HIP Graph
    {
        const uint32_t H = 384u; // 1 full tile (256) + 128-col compact tail (like Cascade-3 H=2688!)
        const uint32_t N = 320u; // 1 full tile (256) + 64-col compact tail (like Cascade-3 N=1856!)
        const uint32_t E = 4u;
        const uint32_t K = 2u;
        const auto rw    = make_router_w(E, H, 16001u);
        const auto rb    = make_router_bias(E, 16002u);
        auto d_rw = HipDeviceBuffer::allocate(rw.size() * sizeof(float), dev_id);
        auto d_rb = HipDeviceBuffer::allocate(rb.size() * sizeof(float), dev_id);
        REQUIRE(d_rw.value().copy_from_host(rw.data(), rw.size() * sizeof(float)).ok());
        REQUIRE(d_rb.value().copy_from_host(rb.data(), rb.size() * sizeof(float)).ok());

        const auto x8 = make_x_f16(8u, H, 16008u, 0.004f);
        const auto x64 = make_x_f16(64u, H, 16064u, 0.004f);
        auto d_x8  = HipDeviceBuffer::allocate(x8.size() * sizeof(uint16_t), dev_id);
        auto d_x64 = HipDeviceBuffer::allocate(x64.size() * sizeof(uint16_t), dev_id);
        REQUIRE(d_x8.value().copy_from_host(x8.data(), x8.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_x64.value().copy_from_host(x64.data(), x64.size() * sizeof(uint16_t)).ok());

        // Build both standard full-tile and compact-tail repacked experts (mixed Q2_0 up + IQ4_NL down)
        std::vector<SyntheticMatrix> up_std, dn_std;
        std::vector<HipDeviceBuffer> up_cmp_vram, dn_cmp_vram;
        std::vector<HipPinnedBuffer> up_cmp_host, dn_cmp_host;
        std::vector<WeightTensor>    up_std_w, dn_std_w, up_cmp_w, dn_cmp_w;
        for (uint32_t e = 0u; e < E; ++e) {
            up_std.push_back(make_synthetic_matrix(dev_id, QuantId::Q2_0, N, H, 16100u + e * 7u));
            dn_std.push_back(make_synthetic_matrix(dev_id, QuantId::IQ4_NL, H, N, 16103u + e * 7u));
            up_std_w.push_back(up_std[e].tensor);
            dn_std_w.push_back(dn_std[e].tensor);

            const uint64_t up_cb = repacked_compact_matrix_bytes(QuantId::Q2_0, N, H);
            const uint64_t dn_cb = repacked_compact_matrix_bytes(QuantId::IQ4_NL, H, N);
            CHECK(up_cb < repacked_matrix_bytes(QuantId::Q2_0, N, H));
            CHECK(dn_cb < repacked_matrix_bytes(QuantId::IQ4_NL, H, N));

            std::vector<uint8_t> up_c(static_cast<size_t>(up_cb), 0u);
            std::vector<uint8_t> dn_c(static_cast<size_t>(dn_cb), 0u);
            float up_s = 1.0f, dn_s = 1.0f;
            REQUIRE(repack_gguf_rows_compact(QuantId::Q2_0, up_std[e].raw_gguf, 0u, N, H, up_c, &up_s).ok());
            REQUIRE(repack_gguf_rows_compact(QuantId::IQ4_NL, dn_std[e].raw_gguf, 0u, H, N, dn_c, &dn_s).ok());

            auto u_vram = HipDeviceBuffer::allocate(static_cast<size_t>(up_cb), dev_id);
            auto d_vram = HipDeviceBuffer::allocate(static_cast<size_t>(dn_cb), dev_id);
            auto u_pin  = HipPinnedBuffer::allocate(static_cast<size_t>(up_cb), kDefaultPinnedMallocFlags);
            auto d_pin  = HipPinnedBuffer::allocate(static_cast<size_t>(dn_cb), kDefaultPinnedMallocFlags);
            REQUIRE(u_vram.ok());
            REQUIRE(d_vram.ok());
            REQUIRE(u_pin.ok());
            REQUIRE(d_pin.ok());
            REQUIRE(u_vram.value().copy_from_host(up_c.data(), up_c.size()).ok());
            REQUIRE(d_vram.value().copy_from_host(dn_c.data(), dn_c.size()).ok());
            std::memcpy(u_pin.value().host_as<uint8_t>(), up_c.data(), up_c.size());
            std::memcpy(d_pin.value().host_as<uint8_t>(), dn_c.data(), dn_c.size());

            // Start with experts 0,1 in VRAM and experts 2,3 in pinned host RAM
            const void* u_ptr = (e < 2u) ? u_vram.value().data() : u_pin.value().device_ptr();
            const void* d_ptr = (e < 2u) ? d_vram.value().data() : d_pin.value().device_ptr();
            auto wt_u = WeightTensor::make_repacked_compact(u_ptr, N, H, QuantId::Q2_0);
            auto wt_d = WeightTensor::make_repacked_compact(d_ptr, H, N, QuantId::IQ4_NL);
            wt_u.fp8_w_scale = up_s;
            wt_d.fp8_w_scale = dn_s;
            up_cmp_w.push_back(wt_u);
            dn_cmp_w.push_back(wt_d);
            up_cmp_vram.push_back(std::move(u_vram.value()));
            dn_cmp_vram.push_back(std::move(d_vram.value()));
            up_cmp_host.push_back(std::move(u_pin.value()));
            dn_cmp_host.push_back(std::move(d_pin.value()));
        }

        VramArena a_std = make_test_arena(dev_id, MoeExpertPointerTable::required_arena_bytes(E) + 4096ull);
        VramArena a_cmp = make_test_arena(dev_id, MoeExpertPointerTable::required_arena_bytes(E) + 4096ull);
        auto t_std = MoeExpertPointerTable::create_in_arena(a_std, stream, up_std_w, dn_std_w);
        const std::vector<uint8_t> init_host = {0u, 0u, 1u, 1u};
        auto t_cmp = MoeExpertPointerTable::create_in_arena(a_cmp, stream, up_cmp_w, dn_cmp_w, init_host);
        REQUIRE(t_std.ok());
        REQUIRE(t_cmp.ok());

        MoeBlockConfig cfg{};
        cfg.hidden_size       = H;
        cfg.expert_ffn_local  = N;
        cfg.n_experts         = E;
        cfg.top_k             = K;
        cfg.expert_up_quant   = QuantId::Q2_0;
        cfg.expert_down_quant = QuantId::IQ4_NL;
        cfg.router_activation = MoeRouterActivation::Sigmoid;
        cfg.normalize_weights = true;
        cfg.weight_scale      = 2.5f;

        MoeBlockWeights w_std{d_rw.value().as<const float>(), d_rb.value().as<const float>(), t_std.value().device_table(), {}, {}};
        MoeBlockWeights w_cmp{d_rw.value().as<const float>(), d_rb.value().as<const float>(), t_cmp.value().device_table(), {}, {}};
        MoeBlock blk_std(cfg, w_std);
        MoeBlock blk_cmp(cfg, w_cmp);
        const size_t sb = blk_std.required_scratch_bytes(64u);
        auto d_sc = HipDeviceBuffer::allocate(sb, dev_id);
        auto d_y_std = HipDeviceBuffer::allocate(64u * H * sizeof(float), dev_id);
        auto d_y_cmp = HipDeviceBuffer::allocate(64u * H * sizeof(float), dev_id);
        auto mir_pin = HipPinnedBuffer::allocate(8u * K * sizeof(int32_t), kCoherentPinnedMallocFlags);
        REQUIRE(d_sc.ok());
        REQUIRE(d_y_std.ok());
        REQUIRE(d_y_cmp.ok());
        REQUIRE(mir_pin.ok());

        // Compare standard vs compact-tail at T=1, T=8, T=64 (bit-exact!)
        for (uint32_t T : {1u, 8u, 64u}) {
            const void* xd = (T == 64u) ? d_x64.value().data() : d_x8.value().data();
            int32_t* mir   = (T == 8u) ? mir_pin.value().device_as<int32_t>() : nullptr;
            REQUIRE(blk_std.forward_local(stream, xd, d_y_std.value().as<float>(), T, d_sc.value().data(), sb).ok());
            REQUIRE(blk_cmp.forward_local(stream, xd, d_y_cmp.value().as<float>(), T, d_sc.value().data(), sb, nullptr, 0u, nullptr, nullptr, nullptr, mir).ok());
            REQUIRE(stream.synchronize().ok());
            std::vector<float> y_std(static_cast<size_t>(T) * H), y_cmp(static_cast<size_t>(T) * H);
            REQUIRE(d_y_std.value().copy_to_host(y_std.data(), y_std.size() * sizeof(float)).ok());
            REQUIRE(d_y_cmp.value().copy_to_host(y_cmp.data(), y_cmp.size() * sizeof(float)).ok());
            CHECK(y_std == y_cmp);
            if (T == 8u) {
                // Verify router_ids_mirror_dev received valid expert IDs [0..E-1]
                const auto* m_host = mir_pin.value().host_as<int32_t>();
                for (uint32_t i = 0u; i < 8u * K; ++i) {
                    CHECK(m_host[i] >= 0);
                    CHECK(static_cast<uint32_t>(m_host[i]) < E);
                }
            }
        }

        // Capture HIP Graph for T=8, dynamically swap experts 0<->2 & 1<->3 between VRAM and host RAM
        // via sync_pointer_table_async, replay the SAME graph (ZERO re-capture!) and verify bit-exactness!
        auto gstream_res = HipStream::create(dev_id);
        REQUIRE(gstream_res.ok());
        HipStream& gstream = gstream_res.value();
        GraphCache gc(true);
        const GraphKey gk{8u, 0u, 0u};
        REQUIRE(gc.execute_or_capture(gk, gstream, [&](HipStream& s) -> Status {
            return blk_cmp.forward_local(s, d_x8.value().data(), d_y_cmp.value().as<float>(), 8u, d_sc.value().data(), sb);
        }).ok());
        REQUIRE(gstream.synchronize().ok());
        std::vector<float> y_before(8u * H);
        REQUIRE(d_y_cmp.value().copy_to_host(y_before.data(), y_before.size() * sizeof(float)).ok());

        // Swap residency: move 0,1 to host and 2,3 to VRAM, sync pointer table async, replay captured graph!
        t_cmp.value().set_expert_ptrs_host(0u, up_cmp_host[0].device_ptr(), dn_cmp_host[0].device_ptr(), true);
        t_cmp.value().set_expert_ptrs_host(1u, up_cmp_host[1].device_ptr(), dn_cmp_host[1].device_ptr(), true);
        t_cmp.value().set_expert_ptrs_host(2u, up_cmp_vram[2].data(), dn_cmp_vram[2].data(), false);
        t_cmp.value().set_expert_ptrs_host(3u, up_cmp_vram[3].data(), dn_cmp_vram[3].data(), false);
        REQUIRE(t_cmp.value().sync_pointer_table_async(gstream).ok());

        REQUIRE(gc.execute_or_capture(gk, gstream, [&](HipStream& s) -> Status {
            return blk_cmp.forward_local(s, d_x8.value().data(), d_y_cmp.value().as<float>(), 8u, d_sc.value().data(), sb);
        }).ok());
        CHECK(gc.stats().hits == 1u); // Same graph replayed, 0 invalidation!
        REQUIRE(gstream.synchronize().ok());
        std::vector<float> y_after(8u * H);
        REQUIRE(d_y_cmp.value().copy_to_host(y_after.data(), y_after.size() * sizeof(float)).ok());
        CHECK(y_before == y_after);
    }
}
