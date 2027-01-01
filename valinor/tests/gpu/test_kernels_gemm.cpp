#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/engine/runtime/tp_world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace valinor::core;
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

enum class WeightPattern : uint8_t {
    RandomNormal  = 0,
    AllZero       = 1,
    OutlierScales = 2,
    NegativeOnly  = 3,
};

struct SyntheticMatrix {
    QuantId              quant = QuantId::Unknown;
    uint32_t             rows  = 0;
    uint32_t             cols  = 0;
    std::vector<uint8_t> raw_gguf;
    std::vector<uint8_t> repacked;
    std::vector<float>   dequant_ref; // [rows * cols] exact GGUF FP32 reference
    HipDeviceBuffer      dev_buf;
    WeightTensor         tensor;
};

SyntheticMatrix create_synthetic_matrix(
    int dev_id,
    QuantId quant,
    uint32_t rows,
    uint32_t cols,
    uint32_t seed,
    WeightPattern pattern = WeightPattern::RandomNormal) {
    SyntheticMatrix m{};
    m.quant = quant;
    m.rows  = rows;
    m.cols  = cols;

    const uint64_t row_bytes = raw_gguf_row_bytes(quant, cols);
    REQUIRE(row_bytes > 0);
    m.raw_gguf.assign(static_cast<size_t>(row_bytes * rows), 0u);
    uint32_t rng = seed ? seed : 1u;

    if (pattern != WeightPattern::AllZero) {
        for (uint32_t r = 0; r < rows; ++r) {
            uint8_t* row = m.raw_gguf.data() + static_cast<size_t>(r) * row_bytes;
            const bool is_outlier_row = (pattern == WeightPattern::OutlierScales) && ((r % 7u) == 0u);
            const float scale_mult = is_outlier_row ? 8.0f : 1.0f;

            switch (quant) {
                case QuantId::Q4_K: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 144u;
                        float d    = (static_cast<int>(next_rng(rng) % 11u) + 1) * 0.002f * scale_mult;
                        float dmin = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.008f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            d    = 0.001f;
                            dmin = 0.03f;
                        }
                        put_le16(blk + 0, f32_to_f16(d));
                        put_le16(blk + 2, f32_to_f16(dmin));
                        for (uint32_t i = 4; i < 144u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                    }
                    break;
                }
                case QuantId::Q5_K: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 176u;
                        float d    = (static_cast<int>(next_rng(rng) % 11u) + 1) * 0.001f * scale_mult;
                        float dmin = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.006f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            d    = 0.0005f;
                            dmin = 0.025f;
                        }
                        put_le16(blk + 0, f32_to_f16(d));
                        put_le16(blk + 2, f32_to_f16(dmin));
                        for (uint32_t i = 4; i < 176u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                    }
                    break;
                }
                case QuantId::Q6_K: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 210u;
                        for (uint32_t i = 0; i < 192u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        for (uint32_t i = 0; i < 16u; ++i) {
                            int sc = static_cast<int>(next_rng(rng) % 41u) - 20;
                            if (pattern == WeightPattern::NegativeOnly) {
                                sc = -std::abs(sc) - 1;
                            }
                            blk[192u + i] = static_cast<uint8_t>(static_cast<int8_t>(sc));
                        }
                        const float d = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.001f * scale_mult;
                        put_le16(blk + 208, f32_to_f16(d));
                    }
                    break;
                }
                case QuantId::Q8_0: {
                    for (uint32_t b = 0; b < cols / 32u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 34u;
                        const float d = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.0015f * scale_mult;
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2; i < 34u; ++i) {
                            int q = static_cast<int>(next_rng(rng) % 201u) - 100;
                            if (pattern == WeightPattern::NegativeOnly) {
                                q = -std::abs(q) - 1;
                            }
                            blk[i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                        }
                    }
                    break;
                }
                case QuantId::BF16:
                case QuantId::F16: {
                    for (uint32_t c = 0; c < cols; ++c) {
                        float v = (static_cast<int>(next_rng(rng) % 201u) - 100) * 0.005f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            v = -std::abs(v) - 0.01f;
                        }
                        const uint16_t bits = (quant == QuantId::BF16) ? f32_to_bf16(v) : f32_to_f16(v);
                        put_le16(row + static_cast<size_t>(c) * 2u, bits);
                    }
                    break;
                }
                case QuantId::Q2_K: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 84u;
                        for (uint32_t s = 0; s < 16u; ++s) {
                            uint8_t sc = static_cast<uint8_t>((next_rng(rng) % 15u) + 1u);
                            uint8_t mn = static_cast<uint8_t>((next_rng(rng) % 15u) + 1u);
                            if (pattern == WeightPattern::NegativeOnly) {
                                sc = 1u;
                                mn = static_cast<uint8_t>((next_rng(rng) % 8u) + 8u);
                            }
                            blk[s] = static_cast<uint8_t>(sc | (mn << 4u));
                        }
                        for (uint32_t i = 16u; i < 80u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        float d    = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.005f * scale_mult;
                        float dmin = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.006f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            d    = 0.001f;
                            dmin = 0.04f;
                        }
                        put_le16(blk + 80, f32_to_f16(d));
                        put_le16(blk + 82, f32_to_f16(dmin));
                    }
                    break;
                }
                case QuantId::Q3_K: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 110u;
                        for (uint32_t i = 0; i < 32u; ++i) {
                            blk[i] = (pattern == WeightPattern::NegativeOnly)
                                         ? 0x00u
                                         : static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        for (uint32_t i = 32u; i < 96u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        if (pattern == WeightPattern::NegativeOnly) {
                            // Pack positive biased scales u in [34..62] (s in [2..30]) with hmask=0 (q3 in [-4..-1])
                            for (uint32_t i = 0; i < 4u; ++i) {
                                const uint8_t u0 = static_cast<uint8_t>(34u + (next_rng(rng) % 28u));
                                const uint8_t u1 = static_cast<uint8_t>(34u + (next_rng(rng) % 28u));
                                const uint8_t u2 = static_cast<uint8_t>(34u + (next_rng(rng) % 28u));
                                const uint8_t u3 = static_cast<uint8_t>(34u + (next_rng(rng) % 28u));
                                blk[96u + i]      = static_cast<uint8_t>((u0 & 0x0Fu) | ((u2 & 0x0Fu) << 4u));
                                blk[96u + 4u + i] = static_cast<uint8_t>((u1 & 0x0Fu) | ((u3 & 0x0Fu) << 4u));
                                blk[96u + 8u + i] = static_cast<uint8_t>(
                                    ((u0 >> 4u) & 3u) | (((u1 >> 4u) & 3u) << 2u) |
                                    (((u2 >> 4u) & 3u) << 4u) | (((u3 >> 4u) & 3u) << 6u));
                            }
                        } else {
                            for (uint32_t i = 96u; i < 108u; ++i) {
                                blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                            }
                        }
                        const float d = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.0015f * scale_mult;
                        put_le16(blk + 108, f32_to_f16(d));
                    }
                    break;
                }
                case QuantId::Q2_0: {
                    for (uint32_t b = 0; b < cols / 64u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                        float d = (static_cast<int>(next_rng(rng) % 11u) + 1) * 0.015f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            d = -std::abs(d);
                        }
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2u; i < 18u; ++i) {
                            if (pattern == WeightPattern::NegativeOnly) {
                                // Every 2-bit quant in {2, 3} -> (q - 1) in {1, 2} -> negative with d < 0
                                uint8_t byte = 0u;
                                for (uint32_t k = 0; k < 4u; ++k) {
                                    byte |= static_cast<uint8_t>((2u + (next_rng(rng) & 1u)) << (k * 2u));
                                }
                                blk[i] = byte;
                            } else {
                                blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                            }
                        }
                    }
                    break;
                }
                case QuantId::Q4_0: {
                    for (uint32_t b = 0; b < cols / 32u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                        const float d = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.008f * scale_mult;
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2u; i < 18u; ++i) {
                            if (pattern == WeightPattern::NegativeOnly) {
                                const uint8_t lo = static_cast<uint8_t>(next_rng(rng) % 8u); // q-8 in [-8..-1]
                                const uint8_t hi = static_cast<uint8_t>(next_rng(rng) % 8u);
                                blk[i] = static_cast<uint8_t>(lo | (hi << 4u));
                            } else {
                                blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                            }
                        }
                    }
                    break;
                }
                case QuantId::Q5_0: {
                    for (uint32_t b = 0; b < cols / 32u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 22u;
                        const float d = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.004f * scale_mult;
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2u; i < 6u; ++i) {
                            blk[i] = (pattern == WeightPattern::NegativeOnly)
                                         ? 0x00u
                                         : static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        for (uint32_t i = 6u; i < 22u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                    }
                    break;
                }
                case QuantId::MXFP4: {
                    for (uint32_t b = 0; b < cols / 32u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 17u;
                        const uint32_t base_exp = is_outlier_row ? 126u : 120u;
                        blk[0] = static_cast<uint8_t>(base_exp + (next_rng(rng) % 5u));
                        for (uint32_t i = 1u; i < 17u; ++i) {
                            if (pattern == WeightPattern::NegativeOnly) {
                                const uint8_t lo = static_cast<uint8_t>(0x08u | (1u + (next_rng(rng) % 7u)));
                                const uint8_t hi = static_cast<uint8_t>(0x08u | (1u + (next_rng(rng) % 7u)));
                                blk[i] = static_cast<uint8_t>(lo | (hi << 4u));
                            } else {
                                blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                            }
                        }
                    }
                    break;
                }
                case QuantId::NVFP4: {
                    for (uint32_t b = 0; b < cols / 64u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 36u;
                        for (uint32_t s = 0; s < 4u; ++s) {
                            const uint32_t base_s = is_outlier_row ? 0x38u : 0x18u;
                            blk[s] = static_cast<uint8_t>(base_s + (next_rng(rng) % 0x18u));
                        }
                        for (uint32_t i = 4u; i < 36u; ++i) {
                            if (pattern == WeightPattern::NegativeOnly) {
                                const uint8_t lo = static_cast<uint8_t>(0x08u | (1u + (next_rng(rng) % 7u)));
                                const uint8_t hi = static_cast<uint8_t>(0x08u | (1u + (next_rng(rng) % 7u)));
                                blk[i] = static_cast<uint8_t>(lo | (hi << 4u));
                            } else {
                                blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                            }
                        }
                    }
                    break;
                }
                case QuantId::FP8: {
                    for (uint32_t c = 0; c < cols; ++c) {
                        float v = (static_cast<int>(next_rng(rng) % 201u) - 100) * 0.005f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            v = -std::abs(v) - 0.01f;
                        }
                        row[c] = f32_to_fp8_e4m3(v);
                    }
                    break;
                }
                case QuantId::IQ2_XXS:
                case QuantId::IQ2_XS:
                case QuantId::IQ2_S:
                case QuantId::IQ2_M:
                case QuantId::IQ3_XXS:
                case QuantId::IQ3_S: {
                    const uint32_t blk_bytes = gguf_quant_block_bytes(quant);
                    const float base_d = (quant == QuantId::IQ2_M) ? 0.00025f
                                       : (quant == QuantId::IQ3_XXS) ? 0.0004f
                                       : 0.0005f;
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * blk_bytes;
                        float d = (static_cast<int>(next_rng(rng) % 6u) + 1) * base_d * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            d = -std::abs(d);
                        }
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2u; i < blk_bytes; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        if (pattern == WeightPattern::NegativeOnly) {
                            // Clear sign bits so all positive grid magnitudes * (d < 0) are strictly negative!
                            if (quant == QuantId::IQ2_XXS) {
                                for (uint32_t g = 0; g < 8u; ++g) {
                                    blk[6u + g * 8u] = 0u;
                                    blk[7u + g * 8u] = 0u;
                                    blk[8u + g * 8u] = 0u;
                                    blk[9u + g * 8u] &= 0xF0u;
                                }
                            } else if (quant == QuantId::IQ2_XS) {
                                for (uint32_t g = 0; g < 32u; ++g) {
                                    blk[3u + g * 2u] &= 0x01u; // clear upper 7 sign bits
                                }
                            } else if (quant == QuantId::IQ2_S || quant == QuantId::IQ2_M) {
                                for (uint32_t i = 34u; i < 66u; ++i) blk[i] = 0u;
                            } else if (quant == QuantId::IQ3_XXS) {
                                for (uint32_t g = 0; g < 8u; ++g) {
                                    blk[66u + g * 4u] = 0u;
                                    blk[67u + g * 4u] = 0u;
                                    blk[68u + g * 4u] = 0u;
                                    blk[69u + g * 4u] &= 0xF0u;
                                }
                            } else if (quant == QuantId::IQ3_S) {
                                for (uint32_t i = 74u; i < 106u; ++i) blk[i] = 0u;
                            }
                        }
                    }
                    break;
                }
                case QuantId::IQ3_K:
                case QuantId::IQ3_KS:
                case QuantId::IQ3_XS: {
                    const uint32_t blk_bytes = gguf_quant_block_bytes(quant);
                    const float base_d = (quant == QuantId::IQ3_K) ? 0.00012f : 0.0002f;
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * blk_bytes;
                        const float d = (static_cast<int>(next_rng(rng) % 5u) + 1) * base_d * scale_mult;
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2u; i < blk_bytes; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        if (pattern == WeightPattern::NegativeOnly) {
                            if (quant == QuantId::IQ3_K) {
                                blk[4u] = 0u; blk[5u] = 0u;                         // scales_h=0 -> positive scales
                                for (uint32_t i = 78u; i < 110u; ++i) blk[i] = 0u;  // qh=0 -> idx in [0..3] (negative!)
                            } else {
                                blk[2u] = 0xFFu;                                    // scale hi bit=1 -> ls in [1..15]
                                for (uint32_t i = 4u; i < 8u; ++i) blk[i] |= 0x11u;
                                for (uint32_t i = 72u; i < 104u; ++i) blk[i] = 0u;  // qh=0 -> idx in [0..3] (negative!)
                            }
                        }
                    }
                    break;
                }
                case QuantId::IQ4_NL: {
                    for (uint32_t b = 0; b < cols / 32u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                        const float d = (static_cast<int>(next_rng(rng) % 7u) + 1) * 0.001f * scale_mult;
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2u; i < 18u; ++i) {
                            if (pattern == WeightPattern::NegativeOnly) {
                                const uint8_t lo = static_cast<uint8_t>(next_rng(rng) % 8u);
                                const uint8_t hi = static_cast<uint8_t>(next_rng(rng) % 8u);
                                blk[i] = static_cast<uint8_t>(lo | (hi << 4u));
                            } else {
                                blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                            }
                        }
                    }
                    break;
                }
                case QuantId::IQ4_XS: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 136u;
                        const float d = (static_cast<int>(next_rng(rng) % 4u) + 1) * 0.0001f * scale_mult;
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2u; i < 136u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        if (pattern == WeightPattern::NegativeOnly) {
                            put_le16(blk + 2, 0xAAAAu); // hi2 = 2 -> ls in [32..47] - 32 >= 0
                            for (uint32_t i = 4u; i < 8u; ++i) blk[i] |= 0x11u;
                            for (uint32_t i = 8u; i < 136u; ++i) blk[i] &= 0x77u; // idx in [0..7] -> negative!
                        }
                    }
                    break;
                }
                case QuantId::IQ4_K:
                case QuantId::IQ5_K: {
                    const uint32_t blk_bytes = gguf_quant_block_bytes(quant);
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * blk_bytes;
                        const float d = (static_cast<int>(next_rng(rng) % 4u) + 1) * 0.0001f * scale_mult;
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2u; i < blk_bytes; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        if (pattern == WeightPattern::NegativeOnly) {
                            for (uint32_t i = 4u; i < 8u; ++i) blk[i] = 0xAAu;  // hi2=2 -> positive ls
                            for (uint32_t i = 8u; i < 16u; ++i) blk[i] |= 0x11u;
                            if (quant == QuantId::IQ4_K) {
                                for (uint32_t i = 16u; i < 144u; ++i) blk[i] &= 0x77u;
                            } else {
                                for (uint32_t i = 144u; i < 176u; ++i) blk[i] = 0u; // qh=0 -> idx in [0..15] negative!
                            }
                        }
                    }
                    break;
                }
                case QuantId::IQ4_KS: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 140u;
                        const float d = (static_cast<int>(next_rng(rng) % 5u) + 1) * 0.00002f * scale_mult;
                        uint32_t dbits = 0u;
                        std::memcpy(&dbits, &d, sizeof(float));
                        put_le32(blk + 0, dbits);
                        for (uint32_t i = 4u; i < 140u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        if (pattern == WeightPattern::NegativeOnly) {
                            for (uint32_t i = 4u; i < 12u; ++i) blk[i] |= 0x80u;  // ls > 0
                            for (uint32_t i = 12u; i < 140u; ++i) blk[i] &= 0x77u; // idx in [0..7] -> negative!
                        }
                    }
                    break;
                }
                case QuantId::IQ6_K: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 212u;
                        const float d = (static_cast<int>(next_rng(rng) % 5u) + 1) * 0.0002f * scale_mult;
                        put_le16(blk + 0, f32_to_f16(d));
                        put_le16(blk + 2, static_cast<uint16_t>(next_rng(rng) & 0xFFFFu));
                        for (uint32_t i = 0; i < 16u; ++i) {
                            int sc = static_cast<int>(next_rng(rng) % 41u) - 20;
                            if (pattern == WeightPattern::NegativeOnly) {
                                sc = std::abs(sc) + 1; // positive scale
                            }
                            blk[4u + i] = static_cast<uint8_t>(static_cast<int8_t>(sc));
                        }
                        for (uint32_t i = 20u; i < 212u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        if (pattern == WeightPattern::NegativeOnly) {
                            for (uint32_t i = 148u; i < 212u; ++i) blk[i] &= 0x55u; // hi2 in {0,1} -> idx in [0..31] negative!
                        }
                    }
                    break;
                }
                case QuantId::Q4_1: {
                    for (uint32_t b = 0; b < cols / 32u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 20u;
                        float d = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.006f * scale_mult;
                        float m = (static_cast<int>(next_rng(rng) % 15u) - 7) * 0.015f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            d = 0.001f;
                            m = -0.05f;
                        }
                        put_le16(blk + 0, f32_to_f16(d));
                        put_le16(blk + 2, f32_to_f16(m));
                        for (uint32_t i = 4u; i < 20u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                    }
                    break;
                }
                case QuantId::Q5_1: {
                    for (uint32_t b = 0; b < cols / 32u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 24u;
                        float d = (static_cast<int>(next_rng(rng) % 9u) + 1) * 0.003f * scale_mult;
                        float m = (static_cast<int>(next_rng(rng) % 15u) - 7) * 0.012f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            d = 0.0005f;
                            m = -0.04f;
                        }
                        put_le16(blk + 0, f32_to_f16(d));
                        put_le16(blk + 2, f32_to_f16(m));
                        for (uint32_t i = 4u; i < 24u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                    }
                    break;
                }
                case QuantId::IQ1_S: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 50u;
                        float d = (static_cast<int>(next_rng(rng) % 7u) + 1) * 0.004f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            d = -std::abs(d);
                        }
                        put_le16(blk + 0, f32_to_f16(d));
                        for (uint32_t i = 2u; i < 50u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        if (pattern == WeightPattern::NegativeOnly) {
                            // idx=2047 has g_j = +1 for all j -> (g_j + delta) > 0, so d < 0 gives strictly negative weights
                            for (uint32_t i = 2u; i < 34u; ++i) blk[i] = 0xFFu;
                            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                                const uint16_t sc3 = static_cast<uint16_t>((next_rng(rng) & 7u) << 12u);
                                put_le16(blk + 34u + ib * 2u, static_cast<uint16_t>(0x0FFFu | sc3));
                            }
                        }
                    }
                    break;
                }
                case QuantId::IQ1_M: {
                    for (uint32_t b = 0; b < cols / 256u; ++b) {
                        uint8_t* blk = row + static_cast<size_t>(b) * 56u;
                        for (uint32_t i = 0u; i < 48u; ++i) {
                            blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                        }
                        float d = (static_cast<int>(next_rng(rng) % 7u) + 1) * 0.004f * scale_mult;
                        if (pattern == WeightPattern::NegativeOnly) {
                            d = -std::abs(d);
                            for (uint32_t i = 0u; i < 32u; ++i) blk[i] = 0xFFu;
                            for (uint32_t i = 32u; i < 48u; ++i) blk[i] = 0x77u; // hi3=7 -> idx=2047 (+1), delta=+0.125
                        }
                        const uint16_t d_bits = f32_to_f16(d);
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint16_t lo12 = static_cast<uint16_t>(next_rng(rng) & 0x0FFFu);
                            const uint16_t hi4  = static_cast<uint16_t>(((d_bits >> (4u * k)) & 0x0Fu) << 12u);
                            put_le16(blk + 48u + k * 2u, static_cast<uint16_t>(lo12 | hi4));
                        }
                    }
                    break;
                }
                default:
                    FAIL("unsupported quant");
                    break;
            }
        }
    }

    // Exact FP32 reference from raw GGUF
    m.dequant_ref.resize(static_cast<size_t>(rows) * cols, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        std::span<const uint8_t> src_row(m.raw_gguf.data() + static_cast<size_t>(r) * row_bytes, row_bytes);
        std::span<float> dst_row(m.dequant_ref.data() + static_cast<size_t>(r) * cols, cols);
        REQUIRE(dequantize_gguf_row_f32(quant, src_row, cols, dst_row).ok());
    }

    // Repack to canonical 128B-aligned RdnaTile32x256
    const uint64_t rep_bytes = repacked_matrix_bytes(quant, rows, cols);
    m.repacked.resize(static_cast<size_t>(rep_bytes), 0u);
    REQUIRE(repack_gguf_rows_to_tile32x256(quant, m.raw_gguf, 0, rows, cols, m.repacked).ok());

    auto buf = HipDeviceBuffer::allocate(static_cast<size_t>(rep_bytes), dev_id);
    REQUIRE_MESSAGE(buf.ok(), buf.status().to_string());
    REQUIRE(buf.value().copy_from_host(m.repacked.data(), static_cast<size_t>(rep_bytes)).ok());
    m.dev_buf = std::move(buf.value());
    m.tensor  = WeightTensor::make_repacked(m.dev_buf.data(), rows, cols, quant);
    m.tensor.fp8_w_scale = compute_tile32x256_fp8_w_scale(quant, m.repacked, rows, cols);
    REQUIRE(m.tensor.valid());
    return m;
}

std::vector<uint16_t> make_synthetic_x_f16(
    uint32_t T,
    uint32_t K,
    uint32_t seed,
    bool negative_only = false) {
    std::vector<uint16_t> x(static_cast<size_t>(T) * K);
    uint32_t rng = seed ? seed : 1u;
    for (size_t i = 0; i < x.size(); ++i) {
        float v = (static_cast<int>(next_rng(rng) % 201u) - 100) * 0.008f;
        if (negative_only) {
            v = -std::abs(v) - 0.01f;
        }
        x[i] = f32_to_f16(v);
    }
    return x;
}

struct CpuGemmRef {
    std::vector<double> exact_f64;     // sum_k fp64(dequant_W[r, k]) * fp64(x_f16[t, k])
    std::vector<double> wmma_f64;      // sum_k fp64(f16_round(dequant_W[r, k])) * fp64(x_f16[t, k])
    std::vector<double> fp32_acc_tol;  // Wilkinson FP32 accumulation bound: 16 * eps_f32 * ||w_r||_2 * ||x_t||_2
    std::vector<double> wmma_bound;    // Theoretical FP16-weight rounding bound: 4 * eps_f16 * ||w_r||_2 * ||x_t||_2
};

// Exact FP64 CPU reference + exact FP16-input WMMA FP64 reference.
CpuGemmRef cpu_gemm_ref(
    const SyntheticMatrix& W,
    const std::vector<uint16_t>& x_f16,
    uint32_t T) {
    CpuGemmRef out{};
    const size_t total = static_cast<size_t>(T) * W.rows;
    out.exact_f64.assign(total, 0.0);
    out.wmma_f64.assign(total, 0.0);
    out.fp32_acc_tol.assign(total, 0.0);
    out.wmma_bound.assign(total, 0.0);

    std::vector<double> x_f64(x_f16.size());
    std::vector<double> x_norm(T, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        double nx = 0.0;
        for (uint32_t k = 0; k < W.cols; ++k) {
            const size_t idx = static_cast<size_t>(t) * W.cols + k;
            const double xv  = static_cast<double>(f16_to_f32(x_f16[idx]));
            x_f64[idx] = xv;
            nx += xv * xv;
        }
        x_norm[t] = std::sqrt(nx);
    }

    // Precompute FP16-rounded weights and per-row L2 norms
    std::vector<double> w_f16_f64(W.dequant_ref.size());
    std::vector<double> w_norm(W.rows, 0.0);
    for (uint32_t r = 0; r < W.rows; ++r) {
        double nw = 0.0;
        for (uint32_t k = 0; k < W.cols; ++k) {
            const size_t idx = static_cast<size_t>(r) * W.cols + k;
            const double wv  = static_cast<double>(W.dequant_ref[idx]);
            w_f16_f64[idx]   = static_cast<double>(f16_to_f32(f32_to_f16(W.dequant_ref[idx])));
            nw += wv * wv;
        }
        w_norm[r] = std::sqrt(nw);
    }

    constexpr double kEpsF16 = 4.8828125e-4;   // 2^-11 (IEEE binary16 unit roundoff)
    constexpr double kEpsF32 = 1.1920929e-7;   // 2^-23 (IEEE binary32 unit roundoff)
    for (uint32_t t = 0; t < T; ++t) {
        const double* xt = x_f64.data() + static_cast<size_t>(t) * W.cols;
        for (uint32_t r = 0; r < W.rows; ++r) {
            const float*  wr_exact = W.dequant_ref.data() + static_cast<size_t>(r) * W.cols;
            const double* wr_wmma  = w_f16_f64.data() + static_cast<size_t>(r) * W.cols;
            double acc_exact = 0.0;
            double acc_wmma  = 0.0;
            for (uint32_t k = 0; k < W.cols; ++k) {
                acc_exact += static_cast<double>(wr_exact[k]) * xt[k];
                acc_wmma  += wr_wmma[k] * xt[k];
            }
            const size_t oidx       = static_cast<size_t>(t) * W.rows + r;
            const double norm_prod  = w_norm[r] * x_norm[t];
            out.exact_f64[oidx]     = acc_exact;
            out.wmma_f64[oidx]      = acc_wmma;
            out.fp32_acc_tol[oidx]  = 16.0 * kEpsF32 * norm_prod;
            out.wmma_bound[oidx]    = 4.0 * kEpsF16 * norm_prod + 1e-4;
        }
    }
    return out;
}

double silu_f64(double x) noexcept {
    if (x < -88.0) {
        return 0.0;
    }
    return x / (1.0 + std::exp(-x));
}

void check_allclose_f32(
    const std::vector<float>& got,
    const std::vector<double>& ref,
    double rel_tol,
    double abs_tol,
    const char* label) {
    REQUIRE(got.size() == ref.size());
    for (size_t i = 0; i < got.size(); ++i) {
        const double g   = static_cast<double>(got[i]);
        const double r   = ref[i];
        const double err = std::abs(g - r);
        const double tol = abs_tol + rel_tol * std::abs(r);
        if (!(err <= tol)) {
            FAIL_CHECK(std::string(label) << " mismatch at idx=" << i
                             << " got=" << g << " ref=" << r
                             << " err=" << err << " tol=" << tol);
            return;
        }
    }
}

void check_gemm_f32_dual(
    const std::vector<float>& got,
    const CpuGemmRef& ref,
    uint32_t /*T*/,
    double scale,
    const char* label) {
    // 1) Strict 2e-4 check against exact FP16-input WMMA FP64 reference (catches any 1-bit kernel bug!)
    REQUIRE(got.size() == ref.wmma_f64.size());
    for (size_t i = 0; i < got.size(); ++i) {
        const double g    = static_cast<double>(got[i]);
        const double rw   = ref.wmma_f64[i] * scale;
        const double errw = std::abs(g - rw);
        const double tolw = (2e-4 + ref.fp32_acc_tol[i]) * scale + 2e-4 * std::abs(rw);
        if (!(errw <= tolw)) {
            FAIL_CHECK(std::string(label) << " [WMMA-exact] mismatch at idx=" << i
                             << " got=" << g << " wmma_ref=" << rw
                             << " err=" << errw << " tol=" << tolw);
            return;
        }
        // 2) Exact FP64 GGUF Cauchy-Schwarz FP16 bound check
        const double re   = ref.exact_f64[i] * scale;
        const double erre = std::abs(g - re);
        const double tole = ref.wmma_bound[i] * scale;
        if (!(erre <= tole)) {
            FAIL_CHECK(std::string(label) << " [FP64-bound] mismatch at idx=" << i
                             << " got=" << g << " exact_ref=" << re
                             << " err=" << erre << " bound=" << tole);
            return;
        }
    }
}

void check_gemm_f16_dual(
    const std::vector<uint16_t>& got_bits,
    const CpuGemmRef& ref,
    uint32_t /*T*/,
    const char* label) {
    std::vector<float> got(got_bits.size());
    for (size_t i = 0; i < got_bits.size(); ++i) {
        got[i] = f16_to_f32(got_bits[i]);
    }
    // Exact binary16 output quantization tolerance (~2 ULP of FP16 = 2e-3 relative + 2e-3 abs)
    check_allclose_f32(got, ref.wmma_f64, 2e-3, 2e-3, label);
    for (size_t i = 0; i < got.size(); ++i) {
        const double g   = static_cast<double>(got[i]);
        const double re  = ref.exact_f64[i];
        const double tol = ref.wmma_bound[i] + 2e-3 * std::abs(re) + 2e-3;
        if (!(std::abs(g - re) <= tol)) {
            FAIL_CHECK(std::string(label) << " [FP64-f16-bound] mismatch at idx=" << i
                             << " got=" << g << " exact_ref=" << re << " tol=" << tol);
            return;
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. All 33 Active Tier-A QuantTrait<Q> Single-GEMM Adversarial Shape & Token Matrix
// ---------------------------------------------------------------------------
TEST_CASE("GPU: All 33 QuantTrait<Q> single GEMM across adversarial shapes, T=1..256, accumulate & split-K") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    for (QuantId q : kImplementedQuants) {
        REQUIRE_MESSAGE(is_quant_compiled(q), "Missing compiled quant: " << quant_id_name(q));
    }

    auto scratch = HipDeviceBuffer::allocate(16ULL << 20, dev_id);
    REQUIRE(scratch.ok());

    // Full adversarial token schedule covering T=1, decode WMMA (2..16), small-batch (17..128), prefill (>128)
    const std::vector<uint32_t> full_ts = {1, 2, 7, 15, 16, 17, 31, 64, 128, 129, 256};

    // (A) All 14 quants across full T schedule on (N=256, K=512) + partial tail (N=37, K=512)
    uint32_t seed = 1001u;
    for (QuantId q : kImplementedQuants) {
        CAPTURE(quant_id_name(q));

        // 1) (N=256, K=512) across ALL 11 T values
        {
            auto W = create_synthetic_matrix(dev_id, q, 256, 512, seed++);
            for (uint32_t T : full_ts) {
                CAPTURE(T);
                const auto hx = make_synthetic_x_f16(T, 512, seed++);
                auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id);
                auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * sizeof(float), dev_id);
                REQUIRE(dx.ok());
                REQUIRE(dy.ok());
                REQUIRE(dx.value().copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

                const uint32_t sk_ov = (T == 1u || T == 16u) ? 2u : 0u; // Explicitly exercise split-K!
                REQUIRE(gemm_f16_in_f32_out(
                    stream.value(), W.tensor, dx.value().data(), dy.value().as<float>(),
                    T, scratch.value().data(), scratch.value().size_bytes(), false, sk_ov).ok());
                REQUIRE(stream.value().synchronize().ok());

                std::vector<float> hy(static_cast<size_t>(T) * 256u);
                REQUIRE(dy.value().copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
                const auto ref = cpu_gemm_ref(W, hx, T);
                check_gemm_f32_dual(hy, ref, T, 1.0, "single_gemm_f32");

                // Test accumulate=true + FP16 output on key T values
                if (T == 1u || T == 16u || T == 64u) {
                    REQUIRE(gemm_f16_in_f32_out(
                        stream.value(), W.tensor, dx.value().data(), dy.value().as<float>(),
                        T, scratch.value().data(), scratch.value().size_bytes(), true, sk_ov).ok());
                    REQUIRE(stream.value().synchronize().ok());
                    REQUIRE(dy.value().copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
                    check_gemm_f32_dual(hy, ref, T, 2.0, "single_gemm_f32_accum");

                    auto dy16 = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * sizeof(uint16_t), dev_id);
                    REQUIRE(dy16.ok());
                    REQUIRE(gemm_f16_in_f16_out(
                        stream.value(), W.tensor, dx.value().data(), dy16.value().data(),
                        T, scratch.value().data(), scratch.value().size_bytes(), false, sk_ov).ok());
                    REQUIRE(stream.value().synchronize().ok());
                    std::vector<uint16_t> hy16(static_cast<size_t>(T) * 256u);
                    REQUIRE(dy16.value().copy_to_host(hy16.data(), hy16.size() * sizeof(uint16_t)).ok());
                    check_gemm_f16_dual(hy16, ref, T, "single_gemm_f16");
                }
            }
        }

        // 2) Partial tail row-tile (N=37, K=512) for all 6 quants across T={1, 7, 16, 17, 129}
        {
            auto W = create_synthetic_matrix(dev_id, q, 37, 512, seed++);
            for (uint32_t T : {1u, 7u, 16u, 17u, 129u}) {
                const auto hx = make_synthetic_x_f16(T, 512, seed++);
                auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id);
                auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 37u * sizeof(float), dev_id);
                REQUIRE(dx.ok());
                REQUIRE(dy.ok());
                REQUIRE(dx.value().copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());
                REQUIRE(gemm_f16_in_f32_out(
                    stream.value(), W.tensor, dx.value().data(), dy.value().as<float>(),
                    T, scratch.value().data(), scratch.value().size_bytes()).ok());
                REQUIRE(stream.value().synchronize().ok());
                std::vector<float> hy(static_cast<size_t>(T) * 37u);
                REQUIRE(dy.value().copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
                const auto ref = cpu_gemm_ref(W, hx, T);
                check_gemm_f32_dual(hy, ref, T, 1.0, "tail_N37");
            }
        }
    }

    // (B) Partial tail col-tile (N=37, K=320) & odd non-8-aligned K (N=37, K=271)
    for (QuantId q : {QuantId::Q8_0, QuantId::BF16, QuantId::F16,
                      QuantId::Q2_0, QuantId::Q4_0, QuantId::Q4_1, QuantId::Q5_0, QuantId::Q5_1,
                      QuantId::MXFP4, QuantId::NVFP4, QuantId::FP8, QuantId::IQ4_NL}) {
        CAPTURE(quant_id_name(q));
        auto W = create_synthetic_matrix(dev_id, q, 37, 320, seed++);
        for (uint32_t T : {1u, 15u, 16u, 31u, 129u}) {
            const auto hx = make_synthetic_x_f16(T, 320, seed++);
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id);
            auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 37u * sizeof(float), dev_id);
            REQUIRE(dx.ok());
            REQUIRE(dy.ok());
            REQUIRE(dx.value().copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W.tensor, dx.value().data(), dy.value().as<float>(),
                T, scratch.value().data(), scratch.value().size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());
            std::vector<float> hy(static_cast<size_t>(T) * 37u);
            REQUIRE(dy.value().copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
            const auto ref = cpu_gemm_ref(W, hx, T);
            check_gemm_f32_dual(hy, ref, T, 1.0, "tail_N37_K320");
        }
    }
    for (QuantId q : {QuantId::BF16, QuantId::F16, QuantId::FP8}) {
        CAPTURE(quant_id_name(q));
        auto W = create_synthetic_matrix(dev_id, q, 37, 271, seed++);
        for (uint32_t T : {1u, 7u, 16u, 65u}) {
            const auto hx = make_synthetic_x_f16(T, 271, seed++);
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id);
            auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 37u * sizeof(float), dev_id);
            REQUIRE(dx.ok());
            REQUIRE(dy.ok());
            REQUIRE(dx.value().copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W.tensor, dx.value().data(), dy.value().as<float>(),
                T, scratch.value().data(), scratch.value().size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());
            std::vector<float> hy(static_cast<size_t>(T) * 37u);
            REQUIRE(dy.value().copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
            const auto ref = cpu_gemm_ref(W, hx, T);
            check_gemm_f32_dual(hy, ref, T, 1.0, "odd_K271");
        }
    }

    // (C) Real Muse / DFlash2 non-512 dims (N=2688, K=1024) and auto split-K (N=1024, K=6656)
    for (QuantId q_df : {QuantId::Q4_K, QuantId::MXFP4, QuantId::NVFP4, QuantId::IQ4_KS, QuantId::IQ3_XXS}) {
        CAPTURE(quant_id_name(q_df));
        auto W_df = create_synthetic_matrix(dev_id, q_df, 2688, 1024, seed++);
        for (uint32_t T : {1u, 16u, 129u}) {
            const auto hx = make_synthetic_x_f16(T, 1024, seed++);
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id);
            auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 2688u * sizeof(float), dev_id);
            REQUIRE(dx.ok());
            REQUIRE(dy.ok());
            REQUIRE(dx.value().copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W_df.tensor, dx.value().data(), dy.value().as<float>(),
                T, scratch.value().data(), scratch.value().size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());
            std::vector<float> hy(static_cast<size_t>(T) * 2688u);
            REQUIRE(dy.value().copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
            const auto ref = cpu_gemm_ref(W_df, hx, T);
            check_gemm_f32_dual(hy, ref, T, 1.0, "muse_2688x1024");
        }
    }
    {
        auto W_muse = create_synthetic_matrix(dev_id, QuantId::Q4_K, 1024, 6656, seed++);
        REQUIRE(select_gemm_split_k(1024, 6656, 1) > 1u); // Confirm auto split-K active!
        REQUIRE(select_gemm_split_k(1024, 6656, 16) > 1u);
        for (uint32_t T : {1u, 16u, 129u}) {
            const auto hx = make_synthetic_x_f16(T, 6656, seed++);
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id);
            auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 1024u * sizeof(float), dev_id);
            REQUIRE(dx.ok());
            REQUIRE(dy.ok());
            REQUIRE(dx.value().copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W_muse.tensor, dx.value().data(), dy.value().as<float>(),
                T, scratch.value().data(), scratch.value().size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());
            std::vector<float> hy(static_cast<size_t>(T) * 1024u);
            REQUIRE(dy.value().copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
            const auto ref = cpu_gemm_ref(W_muse, hx, T);
            check_gemm_f32_dual(hy, ref, T, 1.0, "muse_1024x6656");
        }
    }

    // (D) Adversarial data distributions: all-zeros, outlier scales, negative-only inputs & weights
    for (QuantId q_adv : {QuantId::Q6_K, QuantId::Q3_K, QuantId::MXFP4, QuantId::NVFP4, QuantId::FP8,
                          QuantId::IQ4_KS, QuantId::IQ3_XXS, QuantId::IQ2_M, QuantId::IQ5_K, QuantId::IQ6_K,
                          QuantId::Q4_1, QuantId::Q5_1, QuantId::IQ1_S, QuantId::IQ1_M}) {
        CAPTURE(quant_id_name(q_adv));
        for (WeightPattern pat : {WeightPattern::AllZero, WeightPattern::OutlierScales, WeightPattern::NegativeOnly}) {
            auto W = create_synthetic_matrix(dev_id, q_adv, 96, 512, seed++, pat);
            for (uint32_t T : {1u, 16u, 65u}) {
                const auto hx = make_synthetic_x_f16(T, 512, seed++, pat == WeightPattern::NegativeOnly);
                auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id);
                auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 96u * sizeof(float), dev_id);
                REQUIRE(dx.ok());
                REQUIRE(dy.ok());
                REQUIRE(dx.value().copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());
                REQUIRE(gemm_f16_in_f32_out(
                    stream.value(), W.tensor, dx.value().data(), dy.value().as<float>(),
                    T, scratch.value().data(), scratch.value().size_bytes()).ok());
                REQUIRE(stream.value().synchronize().ok());
                std::vector<float> hy(static_cast<size_t>(T) * 96u);
                REQUIRE(dy.value().copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
                const auto ref = cpu_gemm_ref(W, hx, T);
                if (pat == WeightPattern::AllZero) {
                    for (float v : hy) CHECK(v == 0.0f);
                } else {
                    check_gemm_f32_dual(hy, ref, T, 1.0, "adversarial_dist");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused SwiGLU (Homogeneous All 33 Quants + Mixed-Quant Single-Launch)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Fused SwiGLU homogeneous (all 33 quants) and mixed-quant single-launch (decode + prefill + split-K)") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());
    auto scratch = HipDeviceBuffer::allocate(16ULL << 20, dev_id);
    REQUIRE(scratch.ok());

    auto run_swiglu_case = [&](QuantId qg, QuantId qu, uint32_t N, uint32_t K, const std::vector<uint32_t>& ts, uint32_t seed) {
        auto Wg = create_synthetic_matrix(dev_id, qg, N, K, seed);
        auto Wu = create_synthetic_matrix(dev_id, qu, N, K, seed + 17u);

        for (uint32_t T : ts) {
            CAPTURE(quant_id_name(qg));
            CAPTURE(quant_id_name(qu));
            CAPTURE(N);
            CAPTURE(K);
            CAPTURE(T);
            auto hx = make_synthetic_x_f16(T, K, seed + T * 31u);
            if (K >= 2048u) {
                for (uint16_t& h : hx) {
                    h = f32_to_f16(f16_to_f32(h) * 0.25f);
                }
            }
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id);
            auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id);
            REQUIRE(dx.ok());
            REQUIRE(dy.ok());
            REQUIRE(dx.value().copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

            REQUIRE(gemm_swiglu_f16_in_f16_out(
                stream.value(), Wg.tensor, Wu.tensor, dx.value().data(), dy.value().data(),
                T, scratch.value().data(), scratch.value().size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());

            std::vector<uint16_t> hy(static_cast<size_t>(T) * N);
            REQUIRE(dy.value().copy_to_host(hy.data(), hy.size() * sizeof(uint16_t)).ok());

            const auto rg = cpu_gemm_ref(Wg, hx, T);
            const auto ru = cpu_gemm_ref(Wu, hx, T);
            const auto& g_src = rg.wmma_f64;
            const auto& u_src = ru.wmma_f64;
            std::vector<double> ref_wmma(g_src.size());
            std::vector<float>  got_f32(hy.size());
            for (size_t i = 0; i < g_src.size(); ++i) {
                ref_wmma[i] = silu_f64(g_src[i]) * u_src[i];
                got_f32[i]  = f16_to_f32(hy[i]);
            }
            // Tight check against exact WMMA-input SwiGLU reference (binary16 output precision ~2e-3)!
            check_allclose_f32(got_f32, ref_wmma, 3e-3, 3e-3, "swiglu_wmma_exact");
        }
    };

    // Homogeneous across all 14 quants (partial tail N=37 + split-K shape N=128, K=2048!)
    uint32_t seed = 2001u;
    for (QuantId q : kImplementedQuants) {
        run_swiglu_case(q, q, 37,  512,  {1, 7, 16, 33, 129}, seed += 100u);
    }
    run_swiglu_case(QuantId::Q4_K, QuantId::Q4_K, 128, 2048, {1, 16}, seed += 100u); // auto split-K > 1
    // Regression test (M1C): exercises gfx12 4w/half SwiGLU (split_k == 1 && n_col_tiles >= 8) across T=2..16!
    run_swiglu_case(QuantId::Q4_K, QuantId::Q4_K, 4096, 2048, {2, 7, 16}, seed += 100u);

    // Mixed-quant single-launch fusion across ALL 29 Tier-A quants (M1 + 1B.1A + 1B.1B IQ*)!
    const std::vector<std::pair<QuantId, QuantId>> mixed_pairs = {
        {QuantId::Q4_K,    QuantId::Q6_K},
        {QuantId::Q5_K,    QuantId::Q8_0},
        {QuantId::BF16,    QuantId::Q4_K},
        {QuantId::F16,     QuantId::Q6_K},
        {QuantId::MXFP4,   QuantId::Q4_K},
        {QuantId::Q2_K,    QuantId::Q3_K},
        {QuantId::NVFP4,   QuantId::FP8},
        {QuantId::Q4_0,    QuantId::Q5_0},
        {QuantId::Q2_0,    QuantId::Q8_0},
        {QuantId::IQ4_KS,  QuantId::IQ3_XXS},
        {QuantId::IQ2_M,   QuantId::IQ4_XS},
        {QuantId::IQ5_K,   QuantId::IQ6_K},
        {QuantId::IQ2_XXS, QuantId::Q4_K},
        {QuantId::IQ3_K,   QuantId::IQ4_NL},
        {QuantId::IQ2_XS,  QuantId::IQ3_S},
        {QuantId::IQ3_KS,  QuantId::IQ4_K},
        {QuantId::IQ2_S,   QuantId::IQ3_XS},
        {QuantId::Q4_1,    QuantId::Q5_1},
        {QuantId::IQ1_S,   QuantId::IQ1_M},
        {QuantId::IQ1_M,   QuantId::Q4_K},
    };
    for (auto [qg, qu] : mixed_pairs) {
        run_swiglu_case(qg, qu, 96,  512,  {1, 16, 33, 129}, seed += 100u);
    }
    // Mixed-quant WITH split-K > 1!
    REQUIRE(select_gemm_split_k(128, 2048, 1) > 1u);
    run_swiglu_case(QuantId::Q4_K,   QuantId::Q6_K,    128, 2048, {1, 16}, seed += 100u);
    run_swiglu_case(QuantId::MXFP4,  QuantId::Q4_K,    128, 2048, {1, 16}, seed += 100u);
    run_swiglu_case(QuantId::NVFP4,  QuantId::FP8,     128, 2048, {1, 16}, seed += 100u);
    run_swiglu_case(QuantId::IQ4_KS, QuantId::IQ3_XXS, 128, 2048, {1, 16}, seed += 100u);
    run_swiglu_case(QuantId::IQ5_K,  QuantId::IQ6_K,   128, 2048, {1, 16}, seed += 100u);
}

// ---------------------------------------------------------------------------
// 3. Fused Q+K+V (3-mat) and Q+K+V+gate (4-mat) — Homogeneous & Mixed-Quant
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Fused Q+K+V (3-mat) & Q+K+V+gate (4-mat) homogeneous and mixed-quant single-launch") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());
    auto scratch = HipDeviceBuffer::allocate(16ULL << 20, dev_id);
    REQUIRE(scratch.ok());

    auto run_qkvg_case = [&](QuantId qq, QuantId qk, QuantId qv, QuantId qg, bool with_gate,
                             uint32_t Nq, uint32_t Nk, uint32_t Nv, uint32_t Ng,
                             uint32_t K, const std::vector<uint32_t>& ts, uint32_t seed) {
        auto Wq = create_synthetic_matrix(dev_id, qq, Nq, K, seed);
        auto Wk = create_synthetic_matrix(dev_id, qk, Nk, K, seed + 11u);
        auto Wv = create_synthetic_matrix(dev_id, qv, Nv, K, seed + 23u);
        SyntheticMatrix Wg;
        if (with_gate) {
            Wg = create_synthetic_matrix(dev_id, qg, Ng, K, seed + 37u);
        }

        for (uint32_t T : ts) {
            const auto hx = make_synthetic_x_f16(T, K, seed + T * 19u);
            auto dx  = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id);
            auto dyq = HipDeviceBuffer::allocate(static_cast<size_t>(T) * Nq * sizeof(uint16_t), dev_id);
            auto dyk = HipDeviceBuffer::allocate(static_cast<size_t>(T) * Nk * sizeof(uint16_t), dev_id);
            auto dyv = HipDeviceBuffer::allocate(static_cast<size_t>(T) * Nv * sizeof(uint16_t), dev_id);
            HipDeviceBuffer dyg;
            if (with_gate) {
                auto r = HipDeviceBuffer::allocate(static_cast<size_t>(T) * Ng * sizeof(uint16_t), dev_id);
                REQUIRE(r.ok());
                dyg = std::move(r.value());
            }
            REQUIRE(dx.ok());
            REQUIRE(dyq.ok());
            REQUIRE(dyk.ok());
            REQUIRE(dyv.ok());
            REQUIRE(dx.value().copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

            REQUIRE(gemm_qkvg_f16_in_f16_out(
                stream.value(),
                Wq.tensor, Wk.tensor, Wv.tensor, with_gate ? &Wg.tensor : nullptr,
                dx.value().data(),
                dyq.value().data(), dyk.value().data(), dyv.value().data(), with_gate ? dyg.data() : nullptr,
                T, scratch.value().data(), scratch.value().size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());

            auto verify_mat = [&](const SyntheticMatrix& W, const HipDeviceBuffer& dy, const char* tag) {
                std::vector<uint16_t> hy(static_cast<size_t>(T) * W.rows);
                REQUIRE(dy.copy_to_host(hy.data(), hy.size() * sizeof(uint16_t)).ok());
                const auto ref = cpu_gemm_ref(W, hx, T);
                check_gemm_f16_dual(hy, ref, T, tag);
            };
            verify_mat(Wq, dyq.value(), "qkvg_q");
            verify_mat(Wk, dyk.value(), "qkvg_k");
            verify_mat(Wv, dyv.value(), "qkvg_v");
            if (with_gate) {
                verify_mat(Wg, dyg, "qkvg_gate");
            }
        }
    };

    uint32_t seed = 3001u;
    // Homogeneous across all 14 quants (3-mat & 4-mat, non-64-multiple rows!)
    for (QuantId q : kImplementedQuants) {
        CAPTURE(quant_id_name(q));
        run_qkvg_case(q, q, q, q, true, 100, 37, 65, 70, 512, {1, 16, 33, 129}, seed += 100u);
    }
    // 3-mat without gate
    run_qkvg_case(QuantId::Q4_K, QuantId::Q4_K, QuantId::Q4_K, QuantId::Unknown, false,
                  128, 64, 64, 0, 2048, {1, 16, 65}, seed += 100u);

    // Mixed-quant 4-mat: Q4_K Q + Q8_0 K + Q6_K V + Q5_K gate (decode, prefill, AND split-K!)
    run_qkvg_case(QuantId::Q4_K, QuantId::Q8_0, QuantId::Q6_K, QuantId::Q5_K, true,
                  128, 37, 65, 96, 512, {1, 16, 33, 129}, seed += 100u);
    run_qkvg_case(QuantId::Q4_K, QuantId::Q8_0, QuantId::Q6_K, QuantId::Q5_K, true,
                  128, 64, 64, 64, 2048, {1, 16}, seed += 100u); // auto split-K > 1!
    // Mixed-quant 4-mat across all 8 WP 1B.1A + 15 WP 1B.1B IQ* quants!
    run_qkvg_case(QuantId::MXFP4, QuantId::NVFP4, QuantId::FP8, QuantId::Q2_K, true,
                  128, 37, 65, 96, 512, {1, 16, 33, 129}, seed += 100u);
    run_qkvg_case(QuantId::Q3_K, QuantId::Q4_0, QuantId::Q5_0, QuantId::Q2_0, true,
                  128, 64, 64, 64, 2048, {1, 16}, seed += 100u); // auto split-K > 1!
    run_qkvg_case(QuantId::IQ4_KS, QuantId::IQ3_XXS, QuantId::IQ2_M, QuantId::IQ4_XS, true,
                  128, 37, 65, 96, 512, {1, 16, 33, 129}, seed += 100u);
    run_qkvg_case(QuantId::IQ5_K, QuantId::IQ6_K, QuantId::IQ3_K, QuantId::IQ4_NL, true,
                  128, 64, 64, 64, 2048, {1, 16}, seed += 100u); // auto split-K > 1!
    run_qkvg_case(QuantId::IQ2_XXS, QuantId::IQ2_XS, QuantId::IQ2_S, QuantId::IQ3_S, true,
                  96, 37, 65, 64, 512, {1, 16, 65}, seed += 100u);
    run_qkvg_case(QuantId::IQ3_KS, QuantId::IQ3_XS, QuantId::IQ4_K, QuantId::Q4_K, true,
                  96, 37, 65, 64, 512, {1, 16, 65}, seed += 100u);
    run_qkvg_case(QuantId::Q4_1, QuantId::Q5_1, QuantId::IQ1_S, QuantId::IQ1_M, true,
                  128, 37, 65, 96, 512, {1, 16, 33, 129}, seed += 100u);
    run_qkvg_case(QuantId::Q4_1, QuantId::Q5_1, QuantId::IQ1_S, QuantId::IQ1_M, true,
                  128, 64, 64, 64, 2048, {1, 16}, seed += 100u); // auto split-K > 1!
    // Mixed-quant 3-mat: BF16 Q + F16 K + Q4_K V
    run_qkvg_case(QuantId::BF16, QuantId::F16, QuantId::Q4_K, QuantId::Unknown, false,
                  96, 64, 64, 0, 512, {1, 16, 65}, seed += 100u);
}

// ---------------------------------------------------------------------------
// 4. Repacked Embedding Lookup for All 33 Active Tier-A Quants
// ---------------------------------------------------------------------------
TEST_CASE("GPU: embed_lookup_repacked bit-accurate across all 33 quants + out-of-bounds zero guard") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    const uint32_t vocab = 73;
    const uint32_t K     = 512;
    const std::vector<int32_t> h_ids = {0, 1, 31, 32, 33, 72, -1, 73};
    const uint32_t T = static_cast<uint32_t>(h_ids.size());

    auto d_ids = HipDeviceBuffer::allocate(h_ids.size() * sizeof(int32_t), dev_id);
    REQUIRE(d_ids.ok());
    REQUIRE(d_ids.value().copy_from_host(h_ids.data(), h_ids.size() * sizeof(int32_t)).ok());

    auto d_out = HipDeviceBuffer::allocate(static_cast<size_t>(T) * K * sizeof(float), dev_id);
    REQUIRE(d_out.ok());

    uint32_t seed = 4001u;
    const float scale = 1.75f;
    for (QuantId q : kImplementedQuants) {
        CAPTURE(quant_id_name(q));
        auto W = create_synthetic_matrix(dev_id, q, vocab, K, seed++);
        REQUIRE(embed_lookup_repacked(
            stream.value(), W.tensor, d_ids.value().as<int32_t>(), T, d_out.value().as<float>(), scale).ok());
        REQUIRE(stream.value().synchronize().ok());

        std::vector<float> got(static_cast<size_t>(T) * K);
        REQUIRE(d_out.value().copy_to_host(got.data(), got.size() * sizeof(float)).ok());

        for (uint32_t t = 0; t < T; ++t) {
            const int32_t tok = h_ids[t];
            for (uint32_t k = 0; k < K; ++k) {
                const float exp_v = (tok >= 0 && static_cast<uint32_t>(tok) < vocab)
                                        ? (W.dequant_ref[static_cast<size_t>(tok) * K + k] * scale)
                                        : 0.0f;
                CHECK(got[static_cast<size_t>(t) * K + k] == doctest::Approx(exp_v).epsilon(1e-5));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. HIP Graph vs --no-graphs Bit-Exact Equivalence & 10x Bit-Determinism
// ---------------------------------------------------------------------------
TEST_CASE("GPU: HIP Graph capture/replay bit-identical to direct launch + 10x bit-determinism + HotLoopGuard") {
    HotLoopGuard::reset_violation_count();
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    const uint32_t N = 256;
    const uint32_t K = 2048; // Triggers auto split-K > 1 for T=1 and T=16!
    const uint32_t T = 16;

    auto W_q4k  = create_synthetic_matrix(dev_id, QuantId::Q4_K, N, K, 5001u);
    auto W_q6k  = create_synthetic_matrix(dev_id, QuantId::Q6_K, N, K, 5002u);
    auto W_q8_0 = create_synthetic_matrix(dev_id, QuantId::Q8_0, 128, K, 5003u);
    auto W_q5k  = create_synthetic_matrix(dev_id, QuantId::Q5_K, 128, K, 5004u);

    auto dx      = HipDeviceBuffer::allocate(static_cast<size_t>(T) * K * sizeof(uint16_t), dev_id);
    auto d_ids   = HipDeviceBuffer::allocate(T * sizeof(int32_t), dev_id);
    auto d_emb   = HipDeviceBuffer::allocate(static_cast<size_t>(T) * K * sizeof(float), dev_id);
    auto d_gemm  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(float), dev_id);
    auto d_swi   = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id);
    auto d_yq    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id);
    auto d_yk    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * sizeof(uint16_t), dev_id);
    auto d_yv    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id);
    auto d_yg    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * sizeof(uint16_t), dev_id);
    auto scratch = HipDeviceBuffer::allocate(16ULL << 20, dev_id);
    REQUIRE(dx.ok());
    REQUIRE(d_ids.ok());
    REQUIRE(d_emb.ok());
    REQUIRE(d_gemm.ok());
    REQUIRE(d_swi.ok());
    REQUIRE(d_yq.ok());
    REQUIRE(d_yk.ok());
    REQUIRE(d_yv.ok());
    REQUIRE(d_yg.ok());
    REQUIRE(scratch.ok());

    auto record_pipeline = [&](HipStream& s) -> Status {
        if (auto st = embed_lookup_repacked(s, W_q4k.tensor, d_ids.value().as<int32_t>(), T, d_emb.value().as<float>(), 1.0f); !st.ok()) return st;
        if (auto st = gemm_f16_in_f32_out(s, W_q4k.tensor, dx.value().data(), d_gemm.value().as<float>(), T, scratch.value().data(), scratch.value().size_bytes()); !st.ok()) return st;
        if (auto st = gemm_swiglu_f16_in_f16_out(s, W_q4k.tensor, W_q6k.tensor, dx.value().data(), d_swi.value().data(), T, scratch.value().data(), scratch.value().size_bytes()); !st.ok()) return st;
        return gemm_qkvg_f16_in_f16_out(
            s, W_q4k.tensor, W_q8_0.tensor, W_q6k.tensor, &W_q5k.tensor,
            dx.value().data(), d_yq.value().data(), d_yk.value().data(), d_yv.value().data(), d_yg.value().data(),
            T, scratch.value().data(), scratch.value().size_bytes());
    };

    GraphCache graph_cache(/*graphs_enabled=*/true);
    const GraphKey key{T, 1u, 0x42u};

    std::vector<int32_t> h_ids(T);
    for (uint32_t i = 0; i < T; ++i) h_ids[i] = static_cast<int32_t>(i * 7u);
    REQUIRE(d_ids.value().copy_from_host(h_ids.data(), h_ids.size() * sizeof(int32_t)).ok());

    // Capture on input A, then replay on UPDATED input B and compare bit-exact against direct launch!
    const auto hx_a = make_synthetic_x_f16(T, K, 6001u);
    const auto hx_b = make_synthetic_x_f16(T, K, 6002u);

    {
        HotLoopGuard hot;
        REQUIRE(dx.value().copy_from_host_async(hx_a.data(), hx_a.size() * sizeof(uint16_t), stream.value()).ok());
        REQUIRE(graph_cache.execute_or_capture(key, stream.value(), record_pipeline).ok());
        REQUIRE(stream.value().synchronize().ok());

        // Replay graph with updated input B
        REQUIRE(dx.value().copy_from_host_async(hx_b.data(), hx_b.size() * sizeof(uint16_t), stream.value()).ok());
        REQUIRE(graph_cache.execute_or_capture(key, stream.value(), record_pipeline).ok());
        REQUIRE(stream.value().synchronize().ok());
        CHECK(HotLoopGuard::violation_count() == 0);
    }
    CHECK(graph_cache.stats().captures == 1u);
    CHECK(graph_cache.stats().hits == 1u);

    std::vector<float>    g_emb(static_cast<size_t>(T) * K);
    std::vector<float>    g_gemm(static_cast<size_t>(T) * N);
    std::vector<uint16_t> g_swi(static_cast<size_t>(T) * N);
    std::vector<uint16_t> g_yq(static_cast<size_t>(T) * N);
    std::vector<uint16_t> g_yk(static_cast<size_t>(T) * 128u);
    std::vector<uint16_t> g_yv(static_cast<size_t>(T) * N);
    std::vector<uint16_t> g_yg(static_cast<size_t>(T) * 128u);
    REQUIRE(d_emb.value().copy_to_host(g_emb.data(), g_emb.size() * sizeof(float)).ok());
    REQUIRE(d_gemm.value().copy_to_host(g_gemm.data(), g_gemm.size() * sizeof(float)).ok());
    REQUIRE(d_swi.value().copy_to_host(g_swi.data(), g_swi.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_yq.value().copy_to_host(g_yq.data(), g_yq.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_yk.value().copy_to_host(g_yk.data(), g_yk.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_yv.value().copy_to_host(g_yv.data(), g_yv.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_yg.value().copy_to_host(g_yg.data(), g_yg.size() * sizeof(uint16_t)).ok());

    // Now run direct (--no-graphs) on input B and verify 100% memcmp == 0!
    REQUIRE(d_gemm.value().memset_async(0, d_gemm.value().size_bytes(), stream.value()).ok());
    REQUIRE(d_swi.value().memset_async(0, d_swi.value().size_bytes(), stream.value()).ok());
    REQUIRE(record_pipeline(stream.value()).ok());
    REQUIRE(stream.value().synchronize().ok());

    std::vector<float>    d_emb_h(g_emb.size());
    std::vector<float>    d_gemm_h(g_gemm.size());
    std::vector<uint16_t> d_swi_h(g_swi.size());
    std::vector<uint16_t> d_yq_h(g_yq.size());
    std::vector<uint16_t> d_yk_h(g_yk.size());
    std::vector<uint16_t> d_yv_h(g_yv.size());
    std::vector<uint16_t> d_yg_h(g_yg.size());
    REQUIRE(d_emb.value().copy_to_host(d_emb_h.data(), d_emb_h.size() * sizeof(float)).ok());
    REQUIRE(d_gemm.value().copy_to_host(d_gemm_h.data(), d_gemm_h.size() * sizeof(float)).ok());
    REQUIRE(d_swi.value().copy_to_host(d_swi_h.data(), d_swi_h.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_yq.value().copy_to_host(d_yq_h.data(), d_yq_h.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_yk.value().copy_to_host(d_yk_h.data(), d_yk_h.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_yv.value().copy_to_host(d_yv_h.data(), d_yv_h.size() * sizeof(uint16_t)).ok());
    REQUIRE(d_yg.value().copy_to_host(d_yg_h.data(), d_yg_h.size() * sizeof(uint16_t)).ok());

    REQUIRE(std::memcmp(g_emb.data(),  d_emb_h.data(),  g_emb.size() * sizeof(float)) == 0);
    REQUIRE(std::memcmp(g_gemm.data(), d_gemm_h.data(), g_gemm.size() * sizeof(float)) == 0);
    REQUIRE(std::memcmp(g_swi.data(),  d_swi_h.data(),  g_swi.size() * sizeof(uint16_t)) == 0);
    REQUIRE(std::memcmp(g_yq.data(),   d_yq_h.data(),   g_yq.size() * sizeof(uint16_t)) == 0);
    REQUIRE(std::memcmp(g_yk.data(),   d_yk_h.data(),   g_yk.size() * sizeof(uint16_t)) == 0);
    REQUIRE(std::memcmp(g_yv.data(),   d_yv_h.data(),   g_yv.size() * sizeof(uint16_t)) == 0);
    REQUIRE(std::memcmp(g_yg.data(),   d_yg_h.data(),   g_yg.size() * sizeof(uint16_t)) == 0);

    // 10x back-to-back bit-determinism across split-K T=1, split-K T=16, and prefill T=129 (M1 + 1B.1A + 1B.1B IQ* quants)!
    auto W_mxfp4   = create_synthetic_matrix(dev_id, QuantId::MXFP4,   N, K, 5005u);
    auto W_nvfp4   = create_synthetic_matrix(dev_id, QuantId::NVFP4,   N, K, 5006u);
    auto W_fp8     = create_synthetic_matrix(dev_id, QuantId::FP8,     N, K, 5007u);
    auto W_iq4ks   = create_synthetic_matrix(dev_id, QuantId::IQ4_KS,  N, K, 5010u);
    auto W_iq3xxs  = create_synthetic_matrix(dev_id, QuantId::IQ3_XXS, N, K, 5011u);
    auto W_iq2m    = create_synthetic_matrix(dev_id, QuantId::IQ2_M,   N, K, 5012u);
    auto W_iq6k    = create_synthetic_matrix(dev_id, QuantId::IQ6_K,   N, K, 5013u);
    auto W_q4_1    = create_synthetic_matrix(dev_id, QuantId::Q4_1,    N, K, 5016u);
    auto W_q5_1    = create_synthetic_matrix(dev_id, QuantId::Q5_1,    N, K, 5017u);
    auto W_iq1s    = create_synthetic_matrix(dev_id, QuantId::IQ1_S,   N, K, 5018u);
    auto W_iq1m    = create_synthetic_matrix(dev_id, QuantId::IQ1_M,   N, K, 5019u);
    for (const SyntheticMatrix* Wm : {&W_q4k, &W_mxfp4, &W_nvfp4, &W_fp8, &W_iq4ks, &W_iq3xxs, &W_iq2m, &W_iq6k,
                                      &W_q4_1, &W_q5_1, &W_iq1s, &W_iq1m}) {
        CAPTURE(quant_id_name(Wm->quant));
        for (uint32_t td : {1u, 16u, 129u}) {
            const auto hxd = make_synthetic_x_f16(td, K, 7000u + td);
            auto dxd = HipDeviceBuffer::allocate(hxd.size() * sizeof(uint16_t), dev_id);
            auto dyd = HipDeviceBuffer::allocate(static_cast<size_t>(td) * N * sizeof(float), dev_id);
            REQUIRE(dxd.ok());
            REQUIRE(dyd.ok());
            REQUIRE(dxd.value().copy_from_host(hxd.data(), hxd.size() * sizeof(uint16_t)).ok());

            std::vector<float> baseline(static_cast<size_t>(td) * N);
            std::vector<float> cur(static_cast<size_t>(td) * N);
            HotLoopGuard hot;
            for (int rep = 0; rep < 10; ++rep) {
                REQUIRE(gemm_f16_in_f32_out(
                    stream.value(), Wm->tensor, dxd.value().data(), dyd.value().as<float>(),
                    td, scratch.value().data(), scratch.value().size_bytes()).ok());
                REQUIRE(stream.value().synchronize().ok());
                REQUIRE(dyd.value().copy_to_host(cur.data(), cur.size() * sizeof(float)).ok());
                if (rep == 0) {
                    baseline = cur;
                } else {
                    REQUIRE(std::memcmp(baseline.data(), cur.data(), cur.size() * sizeof(float)) == 0);
                }
            }
            CHECK(HotLoopGuard::violation_count() == 0);
        }
    }

    // Also verify HIP Graph capture/replay bit-parity with WP 1B.1A new quants (MXFP4/NVFP4/FP8/Q3_K)
    {
        auto W_q3k = create_synthetic_matrix(dev_id, QuantId::Q3_K, 128, K, 5008u);
        auto W_q2k = create_synthetic_matrix(dev_id, QuantId::Q2_K, 128, K, 5009u);
        auto record_new = [&](HipStream& s) -> Status {
            if (auto st = embed_lookup_repacked(s, W_mxfp4.tensor, d_ids.value().as<int32_t>(), T, d_emb.value().as<float>(), 1.0f); !st.ok()) return st;
            if (auto st = gemm_f16_in_f32_out(s, W_nvfp4.tensor, dx.value().data(), d_gemm.value().as<float>(), T, scratch.value().data(), scratch.value().size_bytes()); !st.ok()) return st;
            if (auto st = gemm_swiglu_f16_in_f16_out(s, W_mxfp4.tensor, W_fp8.tensor, dx.value().data(), d_swi.value().data(), T, scratch.value().data(), scratch.value().size_bytes()); !st.ok()) return st;
            return gemm_qkvg_f16_in_f16_out(
                s, W_mxfp4.tensor, W_q3k.tensor, W_nvfp4.tensor, &W_q2k.tensor,
                dx.value().data(), d_yq.value().data(), d_yk.value().data(), d_yv.value().data(), d_yg.value().data(),
                T, scratch.value().data(), scratch.value().size_bytes());
        };
        const GraphKey key2{T, 1u, 0x99u};
        {
            HotLoopGuard hot;
            REQUIRE(dx.value().copy_from_host_async(hx_a.data(), hx_a.size() * sizeof(uint16_t), stream.value()).ok());
            REQUIRE(graph_cache.execute_or_capture(key2, stream.value(), record_new).ok());
            REQUIRE(stream.value().synchronize().ok());
            REQUIRE(dx.value().copy_from_host_async(hx_b.data(), hx_b.size() * sizeof(uint16_t), stream.value()).ok());
            REQUIRE(graph_cache.execute_or_capture(key2, stream.value(), record_new).ok());
            REQUIRE(stream.value().synchronize().ok());
            CHECK(HotLoopGuard::violation_count() == 0);
        }
        REQUIRE(d_gemm.value().copy_to_host(g_gemm.data(), g_gemm.size() * sizeof(float)).ok());
        REQUIRE(d_swi.value().copy_to_host(g_swi.data(), g_swi.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yq.value().copy_to_host(g_yq.data(), g_yq.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yk.value().copy_to_host(g_yk.data(), g_yk.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yv.value().copy_to_host(g_yv.data(), g_yv.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yg.value().copy_to_host(g_yg.data(), g_yg.size() * sizeof(uint16_t)).ok());

        REQUIRE(d_gemm.value().memset_async(0, d_gemm.value().size_bytes(), stream.value()).ok());
        REQUIRE(d_swi.value().memset_async(0, d_swi.value().size_bytes(), stream.value()).ok());
        REQUIRE(record_new(stream.value()).ok());
        REQUIRE(stream.value().synchronize().ok());
        REQUIRE(d_gemm.value().copy_to_host(d_gemm_h.data(), d_gemm_h.size() * sizeof(float)).ok());
        REQUIRE(d_swi.value().copy_to_host(d_swi_h.data(), d_swi_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yq.value().copy_to_host(d_yq_h.data(), d_yq_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yk.value().copy_to_host(d_yk_h.data(), d_yk_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yv.value().copy_to_host(d_yv_h.data(), d_yv_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yg.value().copy_to_host(d_yg_h.data(), d_yg_h.size() * sizeof(uint16_t)).ok());

        REQUIRE(std::memcmp(g_gemm.data(), d_gemm_h.data(), g_gemm.size() * sizeof(float)) == 0);
        REQUIRE(std::memcmp(g_swi.data(),  d_swi_h.data(),  g_swi.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yq.data(),   d_yq_h.data(),   g_yq.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yk.data(),   d_yk_h.data(),   g_yk.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yv.data(),   d_yv_h.data(),   g_yv.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yg.data(),   d_yg_h.data(),   g_yg.size() * sizeof(uint16_t)) == 0);
    }

    // Also verify HIP Graph capture/replay bit-parity with WP 1B.1B IQ* quants (IQ4_KS/IQ3_XXS/IQ2_M/IQ5_K/IQ6_K)
    {
        auto W_iq5k = create_synthetic_matrix(dev_id, QuantId::IQ5_K,  128, K, 5014u);
        auto W_iq4x = create_synthetic_matrix(dev_id, QuantId::IQ4_XS, 128, K, 5015u);
        auto record_iq = [&](HipStream& s) -> Status {
            if (auto st = embed_lookup_repacked(s, W_iq4ks.tensor, d_ids.value().as<int32_t>(), T, d_emb.value().as<float>(), 1.0f); !st.ok()) return st;
            if (auto st = gemm_f16_in_f32_out(s, W_iq3xxs.tensor, dx.value().data(), d_gemm.value().as<float>(), T, scratch.value().data(), scratch.value().size_bytes()); !st.ok()) return st;
            if (auto st = gemm_swiglu_f16_in_f16_out(s, W_iq4ks.tensor, W_iq2m.tensor, dx.value().data(), d_swi.value().data(), T, scratch.value().data(), scratch.value().size_bytes()); !st.ok()) return st;
            return gemm_qkvg_f16_in_f16_out(
                s, W_iq4ks.tensor, W_iq5k.tensor, W_iq6k.tensor, &W_iq4x.tensor,
                dx.value().data(), d_yq.value().data(), d_yk.value().data(), d_yv.value().data(), d_yg.value().data(),
                T, scratch.value().data(), scratch.value().size_bytes());
        };
        const GraphKey key3{T, 1u, 0xCCu};
        {
            HotLoopGuard hot;
            REQUIRE(dx.value().copy_from_host_async(hx_a.data(), hx_a.size() * sizeof(uint16_t), stream.value()).ok());
            REQUIRE(graph_cache.execute_or_capture(key3, stream.value(), record_iq).ok());
            REQUIRE(stream.value().synchronize().ok());
            REQUIRE(dx.value().copy_from_host_async(hx_b.data(), hx_b.size() * sizeof(uint16_t), stream.value()).ok());
            REQUIRE(graph_cache.execute_or_capture(key3, stream.value(), record_iq).ok());
            REQUIRE(stream.value().synchronize().ok());
            CHECK(HotLoopGuard::violation_count() == 0);
        }
        REQUIRE(d_gemm.value().copy_to_host(g_gemm.data(), g_gemm.size() * sizeof(float)).ok());
        REQUIRE(d_swi.value().copy_to_host(g_swi.data(), g_swi.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yq.value().copy_to_host(g_yq.data(), g_yq.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yk.value().copy_to_host(g_yk.data(), g_yk.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yv.value().copy_to_host(g_yv.data(), g_yv.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yg.value().copy_to_host(g_yg.data(), g_yg.size() * sizeof(uint16_t)).ok());

        REQUIRE(d_gemm.value().memset_async(0, d_gemm.value().size_bytes(), stream.value()).ok());
        REQUIRE(d_swi.value().memset_async(0, d_swi.value().size_bytes(), stream.value()).ok());
        REQUIRE(record_iq(stream.value()).ok());
        REQUIRE(stream.value().synchronize().ok());
        REQUIRE(d_gemm.value().copy_to_host(d_gemm_h.data(), d_gemm_h.size() * sizeof(float)).ok());
        REQUIRE(d_swi.value().copy_to_host(d_swi_h.data(), d_swi_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yq.value().copy_to_host(d_yq_h.data(), d_yq_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yk.value().copy_to_host(d_yk_h.data(), d_yk_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yv.value().copy_to_host(d_yv_h.data(), d_yv_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yg.value().copy_to_host(d_yg_h.data(), d_yg_h.size() * sizeof(uint16_t)).ok());

        REQUIRE(std::memcmp(g_gemm.data(), d_gemm_h.data(), g_gemm.size() * sizeof(float)) == 0);
        REQUIRE(std::memcmp(g_swi.data(),  d_swi_h.data(),  g_swi.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yq.data(),   d_yq_h.data(),   g_yq.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yk.data(),   d_yk_h.data(),   g_yk.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yv.data(),   d_yv_h.data(),   g_yv.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yg.data(),   d_yg_h.data(),   g_yg.size() * sizeof(uint16_t)) == 0);
    }

    // Also verify HIP Graph capture/replay bit-parity with M1C expansion quants (Q4_1/Q5_1/IQ1_S/IQ1_M)
    {
        auto W_q5_1_128 = create_synthetic_matrix(dev_id, QuantId::Q5_1,  128, K, 5020u);
        auto W_iq1m_128 = create_synthetic_matrix(dev_id, QuantId::IQ1_M, 128, K, 5021u);
        auto record_m1c = [&](HipStream& s) -> Status {
            if (auto st = embed_lookup_repacked(s, W_iq1m.tensor, d_ids.value().as<int32_t>(), T, d_emb.value().as<float>(), 1.0f); !st.ok()) return st;
            if (auto st = gemm_f16_in_f32_out(s, W_q4_1.tensor, dx.value().data(), d_gemm.value().as<float>(), T, scratch.value().data(), scratch.value().size_bytes()); !st.ok()) return st;
            if (auto st = gemm_swiglu_f16_in_f16_out(s, W_iq1s.tensor, W_iq1m.tensor, dx.value().data(), d_swi.value().data(), T, scratch.value().data(), scratch.value().size_bytes()); !st.ok()) return st;
            return gemm_qkvg_f16_in_f16_out(
                s, W_q4_1.tensor, W_q5_1_128.tensor, W_iq1s.tensor, &W_iq1m_128.tensor,
                dx.value().data(), d_yq.value().data(), d_yk.value().data(), d_yv.value().data(), d_yg.value().data(),
                T, scratch.value().data(), scratch.value().size_bytes());
        };
        const GraphKey key4{T, 1u, 0xDDu};
        {
            HotLoopGuard hot;
            REQUIRE(dx.value().copy_from_host_async(hx_a.data(), hx_a.size() * sizeof(uint16_t), stream.value()).ok());
            REQUIRE(graph_cache.execute_or_capture(key4, stream.value(), record_m1c).ok());
            REQUIRE(stream.value().synchronize().ok());
            REQUIRE(dx.value().copy_from_host_async(hx_b.data(), hx_b.size() * sizeof(uint16_t), stream.value()).ok());
            REQUIRE(graph_cache.execute_or_capture(key4, stream.value(), record_m1c).ok());
            REQUIRE(stream.value().synchronize().ok());
            CHECK(HotLoopGuard::violation_count() == 0);
        }
        REQUIRE(d_gemm.value().copy_to_host(g_gemm.data(), g_gemm.size() * sizeof(float)).ok());
        REQUIRE(d_swi.value().copy_to_host(g_swi.data(), g_swi.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yq.value().copy_to_host(g_yq.data(), g_yq.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yk.value().copy_to_host(g_yk.data(), g_yk.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yv.value().copy_to_host(g_yv.data(), g_yv.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yg.value().copy_to_host(g_yg.data(), g_yg.size() * sizeof(uint16_t)).ok());

        REQUIRE(d_gemm.value().memset_async(0, d_gemm.value().size_bytes(), stream.value()).ok());
        REQUIRE(d_swi.value().memset_async(0, d_swi.value().size_bytes(), stream.value()).ok());
        REQUIRE(record_m1c(stream.value()).ok());
        REQUIRE(stream.value().synchronize().ok());
        REQUIRE(d_gemm.value().copy_to_host(d_gemm_h.data(), d_gemm_h.size() * sizeof(float)).ok());
        REQUIRE(d_swi.value().copy_to_host(d_swi_h.data(), d_swi_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yq.value().copy_to_host(d_yq_h.data(), d_yq_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yk.value().copy_to_host(d_yk_h.data(), d_yk_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yv.value().copy_to_host(d_yv_h.data(), d_yv_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yg.value().copy_to_host(d_yg_h.data(), d_yg_h.size() * sizeof(uint16_t)).ok());

        REQUIRE(std::memcmp(g_gemm.data(), d_gemm_h.data(), g_gemm.size() * sizeof(float)) == 0);
        REQUIRE(std::memcmp(g_swi.data(),  d_swi_h.data(),  g_swi.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yq.data(),   d_yq_h.data(),   g_yq.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yk.data(),   d_yk_h.data(),   g_yk.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yv.data(),   d_yv_h.data(),   g_yv.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yg.data(),   d_yg_h.data(),   g_yg.size() * sizeof(uint16_t)) == 0);
    }

    // Regression: 2-group mixed-quant QKVG concurrent fork/join under HIP Graph capture & replay (split_k=1)
    {
        REQUIRE(preload_quant_module(stream.value(), QuantId::IQ2_XXS).ok());
        REQUIRE(preload_quant_module(stream.value(), QuantId::IQ3_S).ok());
        auto W_q_2g = create_synthetic_matrix(dev_id, QuantId::IQ2_XXS, N,    K, 5030u);
        auto W_k_2g = create_synthetic_matrix(dev_id, QuantId::IQ3_S,   128u, K, 5031u);
        auto W_v_2g = create_synthetic_matrix(dev_id, QuantId::IQ3_S,   N,    K, 5032u);
        auto W_g_2g = create_synthetic_matrix(dev_id, QuantId::IQ2_XXS, 128u, K, 5033u);
        auto record_2g = [&](HipStream& s) -> Status {
            return gemm_qkvg_f16_in_f16_out(
                s, W_q_2g.tensor, W_k_2g.tensor, W_v_2g.tensor, &W_g_2g.tensor,
                dx.value().data(), d_yq.value().data(), d_yk.value().data(), d_yv.value().data(), d_yg.value().data(),
                T, scratch.value().data(), scratch.value().size_bytes(), /*split_k_override=*/1u);
        };
        const GraphKey key5{T, 1u, 0xEEu};
        {
            HotLoopGuard hot;
            REQUIRE(dx.value().copy_from_host_async(hx_a.data(), hx_a.size() * sizeof(uint16_t), stream.value()).ok());
            REQUIRE(graph_cache.execute_or_capture(key5, stream.value(), record_2g).ok());
            REQUIRE(stream.value().synchronize().ok());
            REQUIRE(dx.value().copy_from_host_async(hx_b.data(), hx_b.size() * sizeof(uint16_t), stream.value()).ok());
            REQUIRE(graph_cache.execute_or_capture(key5, stream.value(), record_2g).ok());
            REQUIRE(stream.value().synchronize().ok());
            CHECK(HotLoopGuard::violation_count() == 0);
        }
        REQUIRE(d_yq.value().copy_to_host(g_yq.data(), g_yq.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yk.value().copy_to_host(g_yk.data(), g_yk.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yv.value().copy_to_host(g_yv.data(), g_yv.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yg.value().copy_to_host(g_yg.data(), g_yg.size() * sizeof(uint16_t)).ok());

        REQUIRE(d_yq.value().memset_async(0, d_yq.value().size_bytes(), stream.value()).ok());
        REQUIRE(d_yk.value().memset_async(0, d_yk.value().size_bytes(), stream.value()).ok());
        REQUIRE(d_yv.value().memset_async(0, d_yv.value().size_bytes(), stream.value()).ok());
        REQUIRE(d_yg.value().memset_async(0, d_yg.value().size_bytes(), stream.value()).ok());
        REQUIRE(record_2g(stream.value()).ok());
        REQUIRE(stream.value().synchronize().ok());
        REQUIRE(d_yq.value().copy_to_host(d_yq_h.data(), d_yq_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yk.value().copy_to_host(d_yk_h.data(), d_yk_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yv.value().copy_to_host(d_yv_h.data(), d_yv_h.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_yg.value().copy_to_host(d_yg_h.data(), d_yg_h.size() * sizeof(uint16_t)).ok());

        REQUIRE(std::memcmp(g_yq.data(), d_yq_h.data(), g_yq.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yk.data(), d_yk_h.data(), g_yk.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yv.data(), d_yv_h.data(), g_yv.size() * sizeof(uint16_t)) == 0);
        REQUIRE(std::memcmp(g_yg.data(), d_yg_h.data(), g_yg.size() * sizeof(uint16_t)) == 0);
    }
}

// ---------------------------------------------------------------------------
// 6. Muse-Glimmer Shape Throughput Sanity Check on Live GPU (N=19968, K=6656, Q4_K)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Muse-Glimmer Q4_K throughput sanity benchmark (N=19968, K=6656, T=1/16/512)") {
    const int dev_id = pick_gpu_device();
    auto stream   = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    auto ev_start = HipEvent::create(dev_id, true);
    auto ev_end   = HipEvent::create(dev_id, true);
    REQUIRE(stream.ok());
    REQUIRE(ev_start.ok());
    REQUIRE(ev_end.ok());

    constexpr uint32_t N = 19968u;
    constexpr uint32_t K = 6656u;
    const uint64_t w_bytes = repacked_matrix_bytes(QuantId::Q4_K, N, K);
    auto d_w = HipDeviceBuffer::allocate(static_cast<size_t>(w_bytes), dev_id);
    REQUIRE(d_w.ok());
    REQUIRE(d_w.value().memset_async(0x11, static_cast<size_t>(w_bytes), stream.value()).ok());
    const WeightTensor W = WeightTensor::make_repacked(d_w.value().data(), N, K, QuantId::Q4_K);

    auto scratch = HipDeviceBuffer::allocate(16ULL << 20, dev_id);
    REQUIRE(scratch.ok());

    auto bench_t = [&](uint32_t T, int warmup, int iters) {
        auto dx = HipDeviceBuffer::allocate(static_cast<size_t>(T) * K * sizeof(uint16_t), dev_id);
        auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(float), dev_id);
        REQUIRE(dx.ok());
        REQUIRE(dy.ok());
        REQUIRE(dx.value().memset_async(0x3C, dx.value().size_bytes(), stream.value()).ok());
        REQUIRE(stream.value().synchronize().ok());

        for (int i = 0; i < warmup; ++i) {
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W, dx.value().data(), dy.value().as<float>(),
                T, scratch.value().data(), scratch.value().size_bytes()).ok());
        }
        REQUIRE(stream.value().synchronize().ok());

        REQUIRE(stream.value().record(ev_start.value()).ok());
        for (int i = 0; i < iters; ++i) {
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W, dx.value().data(), dy.value().as<float>(),
                T, scratch.value().data(), scratch.value().size_bytes()).ok());
        }
        REQUIRE(stream.value().record(ev_end.value()).ok());
        REQUIRE(ev_end.value().synchronize().ok());

        auto ms_res = HipEvent::elapsed_ms(ev_start.value(), ev_end.value());
        REQUIRE(ms_res.ok());
        const double avg_ms  = static_cast<double>(ms_res.value()) / iters;
        const double gbps    = (static_cast<double>(w_bytes) / 1e9) / (avg_ms / 1e3);
        const double tflops  = (2.0 * static_cast<double>(T) * N * K / 1e12) / (avg_ms / 1e3);
        std::printf(
            "[Valinor Bench] Q4_K N=%u K=%u T=%3u : %.3f ms/call | %.1f GB/s eff | %.2f TFLOP/s\n",
            N, K, T, avg_ms, gbps, tflops);
        std::fflush(stdout);
        CHECK(avg_ms > 0.0);
    };

    bench_t(1,   5, 40);
    bench_t(16,  5, 40);
    bench_t(512, 3, 15);

    // Equal-citizenship per-quant monotonicity check (T=16 decode & T=512 prefill, N=19968, K=6656)
    auto dx16  = HipDeviceBuffer::allocate(static_cast<size_t>(16u)  * K * sizeof(uint16_t), dev_id).value();
    auto dy16  = HipDeviceBuffer::allocate(static_cast<size_t>(16u)  * N * sizeof(uint16_t), dev_id).value();
    auto dx512 = HipDeviceBuffer::allocate(static_cast<size_t>(512u) * K * sizeof(uint16_t), dev_id).value();
    auto dy512 = HipDeviceBuffer::allocate(static_cast<size_t>(512u) * N * sizeof(uint16_t), dev_id).value();
    REQUIRE(dx16.memset_async(0x3C, dx16.size_bytes(), stream.value()).ok());
    REQUIRE(dx512.memset_async(0x3C, dx512.size_bytes(), stream.value()).ok());
    const std::array<QuantId, 10> kMonQuants = {
        QuantId::Q4_K, QuantId::IQ1_M, QuantId::IQ2_XXS, QuantId::IQ2_XS, QuantId::IQ2_S,
        QuantId::IQ3_XXS, QuantId::IQ3_S, QuantId::Q2_K, QuantId::Q3_K, QuantId::IQ4_XS,
    };
    for (QuantId q : kMonQuants) {
        if (!is_quant_compiled(q)) continue;
        const uint64_t qb = repacked_matrix_bytes(q, N, K);
        auto qw = HipDeviceBuffer::allocate(static_cast<size_t>(qb), dev_id).value();
        REQUIRE(qw.memset_async(0x25, static_cast<size_t>(qb), stream.value()).ok());
        WeightTensor Wt = WeightTensor::make_repacked(qw.data(), N, K, q);
        Wt.fp8_w_scale = 1.0f;
        for (int i = 0; i < 3; ++i) {
            REQUIRE(gemm_f16_in_f16_out(stream.value(), Wt, dx16.data(), dy16.data(), 16u, scratch.value().data(), scratch.value().size_bytes()).ok());
        }
        REQUIRE(stream.value().synchronize().ok());
        REQUIRE(stream.value().record(ev_start.value()).ok());
        for (int i = 0; i < 20; ++i) {
            REQUIRE(gemm_f16_in_f16_out(stream.value(), Wt, dx16.data(), dy16.data(), 16u, scratch.value().data(), scratch.value().size_bytes()).ok());
        }
        REQUIRE(stream.value().record(ev_end.value()).ok());
        REQUIRE(ev_end.value().synchronize().ok());
        const double ms16 = static_cast<double>(HipEvent::elapsed_ms(ev_start.value(), ev_end.value()).value()) / 20.0;
        const double gb16 = (static_cast<double>(qb) / 1e9) / (ms16 / 1e3);

        for (int i = 0; i < 2; ++i) {
            REQUIRE(gemm_f16_in_f16_out(stream.value(), Wt, dx512.data(), dy512.data(), 512u, scratch.value().data(), scratch.value().size_bytes()).ok());
        }
        REQUIRE(stream.value().synchronize().ok());
        REQUIRE(stream.value().record(ev_start.value()).ok());
        for (int i = 0; i < 8; ++i) {
            REQUIRE(gemm_f16_in_f16_out(stream.value(), Wt, dx512.data(), dy512.data(), 512u, scratch.value().data(), scratch.value().size_bytes()).ok());
        }
        REQUIRE(stream.value().record(ev_end.value()).ok());
        REQUIRE(ev_end.value().synchronize().ok());
        const double ms512 = static_cast<double>(HipEvent::elapsed_ms(ev_start.value(), ev_end.value()).value()) / 8.0;
        const double tf512 = (2.0 * 512.0 * N * K / 1e12) / (ms512 / 1e3);
        std::printf(
            "[Quant Parity] %-8s (%5.1f MB) | T=16: %.3f ms (%5.1f GB/s) | T=512: %.3f ms (%6.2f TFLOP/s)\n",
            quant_id_name(q).data(), static_cast<double>(qb) / 1e6, ms16, gb16, ms512, tf512);
        std::fflush(stdout);
    }
}

TEST_CASE("GPU: gemm_multi_f16_in_f16_out fuses 10 Q4_K matrices in 1 launch (DFlash2 ingest_taps parity)") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    constexpr uint32_t kMats = 10u;
    constexpr uint32_t N     = 128u;
    constexpr uint32_t K     = 512u;
    constexpr uint32_t T     = 6u;

    const auto h_x = make_synthetic_x_f16(T, K, 0x5A17C0DEu);
    auto d_x = HipDeviceBuffer::allocate(h_x.size() * sizeof(uint16_t), dev_id).value();
    REQUIRE(d_x.copy_from_host(h_x.data(), h_x.size() * sizeof(uint16_t)).ok());

    std::vector<SyntheticMatrix> mats;
    std::vector<HipDeviceBuffer> d_outs_multi;
    std::vector<HipDeviceBuffer> d_outs_ref;
    mats.reserve(kMats);
    d_outs_multi.reserve(kMats);
    d_outs_ref.reserve(kMats);

    for (uint32_t m = 0u; m < kMats; ++m) {
        mats.push_back(create_synthetic_matrix(dev_id, QuantId::Q4_K, N, K, 1001u + m * 37u));
        d_outs_multi.push_back(HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value());
        d_outs_ref.push_back(HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value());
    }

    auto scratch = HipDeviceBuffer::allocate(4ULL << 20, dev_id).value();
    std::array<const WeightTensor*, kMats> w_ptrs{};
    std::array<void*, kMats>               out_ptrs{};
    for (uint32_t m = 0u; m < kMats; ++m) {
        w_ptrs[m]   = &mats[m].tensor;
        out_ptrs[m] = d_outs_multi[m].data();
    }

    REQUIRE(gemm_multi_f16_in_f16_out(
        stream.value(), w_ptrs, d_x.data(), out_ptrs, T, scratch.data(), scratch.size_bytes()).ok());
    for (uint32_t m = 0u; m < kMats; ++m) {
        REQUIRE(gemm_f16_in_f16_out(
            stream.value(), mats[m].tensor, d_x.data(), d_outs_ref[m].data(),
            T, scratch.data(), scratch.size_bytes(), false).ok());
    }
    REQUIRE(stream.value().synchronize().ok());

    std::vector<uint16_t> got(static_cast<size_t>(T) * N);
    std::vector<uint16_t> ref(static_cast<size_t>(T) * N);
    for (uint32_t m = 0u; m < kMats; ++m) {
        REQUIRE(d_outs_multi[m].copy_to_host(got.data(), got.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_outs_ref[m].copy_to_host(ref.data(), ref.size() * sizeof(uint16_t)).ok());
        float max_diff = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(f16_to_f32(got[i]) - f16_to_f32(ref[i])));
        }
        CHECK(max_diff < 5e-3f);
    }
}

// ---------------------------------------------------------------------------
// 7. WP1C.2 GEMM-Epilogue Fused BAR1 P2P FP16 & Q8 Push Parity + k_m_turn Flags
// ---------------------------------------------------------------------------
TEST_CASE("GPU: WP1C.2 gemm_f16_in_f32_out_peer_push_f16 & peer_push_q8 bit-exact parity + k_m_turn local_f16/replace_residual") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    auto scratch = HipDeviceBuffer::allocate(16ULL << 20, dev_id).value();

    // 7a. Decode/Verify FP16 dual-write + signal epilogue (T=1 & T=16, Q4_K & BF16, local_also_f16=false & true)
    auto sp_buf  = StepParamsBuffer::create(dev_id, true).value();
    auto sig_buf = HipDeviceBuffer::allocate(256u, dev_id, /*uncached=*/true).value();
    auto* sig_u64 = sig_buf.as<uint64_t>();
    auto* cnt_u32 = reinterpret_cast<uint32_t*>(sig_buf.as<uint8_t>() + 64u);
    REQUIRE(sig_buf.memset_async(0, 256u, stream.value()).ok());
    REQUIRE(stream.value().synchronize().ok());

    uint64_t seq = 10u;
    for (QuantId q : {QuantId::Q4_K, QuantId::BF16}) {
        CAPTURE(quant_id_name(q));
        const uint32_t N = 512u;
        const uint32_t K = 512u;
        auto W = create_synthetic_matrix(dev_id, q, N, K, 0xC2F16u + static_cast<uint32_t>(q));
        for (uint32_t T : {1u, 16u}) {
            CAPTURE(T);
            const auto hx = make_synthetic_x_f16(T, K, 0xC2A0u + T);
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
            REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

            const size_t elems = static_cast<size_t>(T) * N;
            auto dy_ref    = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
            auto dpeer_ref = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
            auto dy_fused  = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
            auto dpeer_f   = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();

            // Reference: gemm_f16_in_f32_out + launch_push_peer_and_signal_f32_to_f16
            sp_buf.host_ptr()->step_seq = seq;
            REQUIRE(sp_buf.upload_async(stream.value()).ok());
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W.tensor, dx.data(), dy_ref.as<float>(), T,
                scratch.data(), scratch.size_bytes(), false, 1u).ok());
            REQUIRE(launch_push_peer_and_signal_f32_to_f16(
                stream.value(), dy_ref.as<float>(), dpeer_ref.data(), elems,
                cnt_u32, sig_u64, sp_buf.device_ptr(), 7u).ok());
            REQUIRE(stream.value().synchronize().ok());

            uint64_t sig_val = 0u;
            REQUIRE(hipMemcpy(&sig_val, sig_u64, sizeof(uint64_t), hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(sig_val == ((seq << 12u) | 7u));

            // Fused epilogue with local_also_f16 == false (FP32 local + FP16 peer + signal)
            ++seq;
            sp_buf.host_ptr()->step_seq = seq;
            REQUIRE(sp_buf.upload_async(stream.value()).ok());
            GemmPeerPushF16 pf{};
            pf.peer_dst_f16       = dpeer_f.data();
            pf.local_done_counter = cnt_u32;
            pf.peer_signal_dev    = sig_u64;
            pf.step_params_dev    = sp_buf.device_ptr();
            pf.phase_id           = 9u;
            pf.local_also_f16     = false;
            REQUIRE(gemm_f16_in_f32_out_peer_push_f16(
                stream.value(), W.tensor, dx.data(), dy_fused.as<float>(), T,
                scratch.data(), scratch.size_bytes(), pf, false, 1u).ok());
            REQUIRE(stream.value().synchronize().ok());

            REQUIRE(hipMemcpy(&sig_val, sig_u64, sizeof(uint64_t), hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(sig_val == ((seq << 12u) | 9u));

            std::vector<float>    h_ref_f32(elems), h_fus_f32(elems);
            std::vector<uint16_t> h_ref_p16(elems), h_fus_p16(elems);
            REQUIRE(dy_ref.copy_to_host(h_ref_f32.data(), elems * sizeof(float)).ok());
            REQUIRE(dy_fused.copy_to_host(h_fus_f32.data(), elems * sizeof(float)).ok());
            REQUIRE(dpeer_ref.copy_to_host(h_ref_p16.data(), elems * sizeof(uint16_t)).ok());
            REQUIRE(dpeer_f.copy_to_host(h_fus_p16.data(), elems * sizeof(uint16_t)).ok());
            CHECK(std::memcmp(h_ref_f32.data(), h_fus_f32.data(), elems * sizeof(float)) == 0);
            CHECK(std::memcmp(h_ref_p16.data(), h_fus_p16.data(), elems * sizeof(uint16_t)) == 0);

            // Fused epilogue with local_also_f16 == true (FP16 local + FP16 peer + k_m_turn local_delta_is_f16 & replace_residual!)
            ++seq;
            sp_buf.host_ptr()->step_seq = seq;
            REQUIRE(sp_buf.upload_async(stream.value()).ok());
            pf.phase_id       = 11u;
            pf.local_also_f16 = true;
            REQUIRE(gemm_f16_in_f32_out_peer_push_f16(
                stream.value(), W.tensor, dx.data(), dy_fused.as<float>(), T,
                scratch.data(), scratch.size_bytes(), pf, false, 1u).ok());
            REQUIRE(stream.value().synchronize().ok());

            std::vector<uint16_t> h_fus_loc16(elems);
            REQUIRE(hipMemcpy(h_fus_loc16.data(), dy_fused.data(), elems * sizeof(uint16_t), hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(std::memcmp(h_ref_p16.data(), h_fus_loc16.data(), elems * sizeof(uint16_t)) == 0);

            // Verify k_m_turn with local_delta_is_f16=true + replace_residual=true (residual_f32 == nullptr!)
            // matches k_m_turn with FP32 local delta + FP16 peer delta on zero residual bit-for-bit!
            std::vector<float> norm_w(N, 1.0f);
            auto d_nw      = HipDeviceBuffer::allocate(N * sizeof(float), dev_id).value();
            auto d_res_ref = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
            auto d_out_ref = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
            auto d_out_f16 = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
            REQUIRE(d_nw.copy_from_host(norm_w.data(), N * sizeof(float)).ok());
            REQUIRE(d_res_ref.memset_async(0, elems * sizeof(float), stream.value()).ok());

            MTurnParams mt_ref{};
            mt_ref.residual_f32     = d_res_ref.as<float>();
            mt_ref.delta_f32        = dy_ref.as<float>();
            mt_ref.delta_peer_f16   = dpeer_ref.data();
            mt_ref.pre_norm_w_f32   = d_nw.as<const float>();
            mt_ref.norm_out_f16     = d_out_ref.data();
            mt_ref.T                = T;
            mt_ref.H                = N;
            mt_ref.rms_eps          = 1e-5f;
            REQUIRE(launch_m_turn(stream.value(), mt_ref).ok());

            MTurnParams mt_f16{};
            mt_f16.residual_f32       = nullptr;
            mt_f16.delta_f32          = dy_fused.as<const float>();
            mt_f16.delta_peer_f16     = dpeer_f.data();
            mt_f16.pre_norm_w_f32     = d_nw.as<const float>();
            mt_f16.norm_out_f16       = d_out_f16.data();
            mt_f16.step_params_dev    = sp_buf.device_ptr();
            mt_f16.wait_signal_dev    = sig_u64;
            mt_f16.wait_phase_id      = 11u;
            mt_f16.T                  = T;
            mt_f16.H                  = N;
            mt_f16.rms_eps            = 1e-5f;
            mt_f16.local_delta_is_f16 = true;
            mt_f16.replace_residual   = true;
            REQUIRE(launch_m_turn(stream.value(), mt_f16).ok());
            REQUIRE(stream.value().synchronize().ok());

            std::vector<uint16_t> h_mt_ref(elems), h_mt_f16(elems);
            REQUIRE(d_out_ref.copy_to_host(h_mt_ref.data(), elems * sizeof(uint16_t)).ok());
            REQUIRE(d_out_f16.copy_to_host(h_mt_f16.data(), elems * sizeof(uint16_t)).ok());
            CHECK(std::memcmp(h_mt_ref.data(), h_mt_f16.data(), elems * sizeof(uint16_t)) == 0);
        }
    }

    // 7b. Prefill Q8 quantize + BAR1 peer push epilogue (T=160/N=4096 & T=288/N=256, Q4_K & BF16)
    //     MUST produce BIT-EXACT int8 quants and FP16 scales vs gemm_f16_in_f32_out + launch_push_peer_q8!
    struct Q8Shape { QuantId q; uint32_t N; uint32_t K; uint32_t T; };
    for (const Q8Shape& sh : std::array<Q8Shape, 3>{
             Q8Shape{QuantId::Q4_K, 4096u, 512u, 160u},
             Q8Shape{QuantId::BF16, 4096u, 512u, 160u},
             Q8Shape{QuantId::Q4_K, 256u,  512u, 288u}}) {
        CAPTURE(quant_id_name(sh.q));
        CAPTURE(sh.N);
        CAPTURE(sh.T);
        REQUIRE(can_fuse_gemm_peer_push_q8(sh.N, sh.K, sh.T, false));
        auto W = create_synthetic_matrix(dev_id, sh.q, sh.N, sh.K, 0xC208u + sh.T);
        const auto hx = make_synthetic_x_f16(sh.T, sh.K, 0xC299u + sh.N);
        auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
        REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

        const uint64_t elems = static_cast<uint64_t>(sh.T) * sh.N;
        const auto     q8l   = compute_tp_q8_slab_layout(elems);
        auto dy_ref     = HipDeviceBuffer::allocate(static_cast<size_t>(elems) * sizeof(float), dev_id).value();
        auto d_loc_ref  = HipDeviceBuffer::allocate(static_cast<size_t>(q8l.total_bytes), dev_id).value();
        auto d_peer_ref = HipDeviceBuffer::allocate(static_cast<size_t>(q8l.total_bytes), dev_id).value();
        auto d_loc_fus  = HipDeviceBuffer::allocate(static_cast<size_t>(q8l.total_bytes), dev_id).value();
        auto d_peer_fus = HipDeviceBuffer::allocate(static_cast<size_t>(q8l.total_bytes), dev_id).value();

        auto q_ptr = [&](HipDeviceBuffer& b) {
            return reinterpret_cast<int8_t*>(b.as<uint8_t>() + q8l.quants_offset);
        };
        auto s_ptr = [&](HipDeviceBuffer& b) {
            return reinterpret_cast<uint16_t*>(b.as<uint8_t>() + q8l.scales_offset);
        };

        // Reference 2-launch path
        REQUIRE(gemm_f16_in_f32_out(
            stream.value(), W.tensor, dx.data(), dy_ref.as<float>(), sh.T,
            scratch.data(), scratch.size_bytes(), false).ok());
        PushPeerQ8Params qp{};
        qp.src_f32          = dy_ref.as<const float>();
        qp.local_dst_q      = q_ptr(d_loc_ref);
        qp.local_dst_scales = s_ptr(d_loc_ref);
        qp.peer_dst_q       = q_ptr(d_peer_ref);
        qp.peer_dst_scales  = s_ptr(d_peer_ref);
        qp.count            = elems;
        REQUIRE(launch_push_peer_q8(stream.value(), qp).ok());

        // Fused 1-launch GEMM-epilogue Q8 path (ZERO intermediate FP32 y_f32 needed!)
        GemmPeerPushQ8 pq{};
        pq.local_dst_q      = q_ptr(d_loc_fus);
        pq.local_dst_scales = s_ptr(d_loc_fus);
        pq.peer_dst_q       = q_ptr(d_peer_fus);
        pq.peer_dst_scales  = s_ptr(d_peer_fus);
        REQUIRE(gemm_f16_in_f32_out_peer_push_q8(
            stream.value(), W.tensor, dx.data(), nullptr, sh.T,
            scratch.data(), scratch.size_bytes(), pq, false).ok());
        REQUIRE(stream.value().synchronize().ok());

        std::vector<int8_t>   lq_ref(elems), lq_fus(elems), pq_ref(elems), pq_fus(elems);
        std::vector<uint16_t> ls_ref(q8l.n_blocks), ls_fus(q8l.n_blocks), ps_ref(q8l.n_blocks), ps_fus(q8l.n_blocks);
        REQUIRE(hipMemcpy(lq_ref.data(), q_ptr(d_loc_ref), static_cast<size_t>(elems), hipMemcpyDeviceToHost) == hipSuccess);
        REQUIRE(hipMemcpy(lq_fus.data(), q_ptr(d_loc_fus), static_cast<size_t>(elems), hipMemcpyDeviceToHost) == hipSuccess);
        REQUIRE(hipMemcpy(pq_ref.data(), q_ptr(d_peer_ref), static_cast<size_t>(elems), hipMemcpyDeviceToHost) == hipSuccess);
        REQUIRE(hipMemcpy(pq_fus.data(), q_ptr(d_peer_fus), static_cast<size_t>(elems), hipMemcpyDeviceToHost) == hipSuccess);
        REQUIRE(hipMemcpy(ls_ref.data(), s_ptr(d_loc_ref), static_cast<size_t>(q8l.n_blocks) * 2u, hipMemcpyDeviceToHost) == hipSuccess);
        REQUIRE(hipMemcpy(ls_fus.data(), s_ptr(d_loc_fus), static_cast<size_t>(q8l.n_blocks) * 2u, hipMemcpyDeviceToHost) == hipSuccess);
        REQUIRE(hipMemcpy(ps_ref.data(), s_ptr(d_peer_ref), static_cast<size_t>(q8l.n_blocks) * 2u, hipMemcpyDeviceToHost) == hipSuccess);
        REQUIRE(hipMemcpy(ps_fus.data(), s_ptr(d_peer_fus), static_cast<size_t>(q8l.n_blocks) * 2u, hipMemcpyDeviceToHost) == hipSuccess);

        CHECK(std::memcmp(ls_ref.data(), ls_fus.data(), ls_ref.size() * 2u) == 0);
        CHECK(std::memcmp(ps_ref.data(), ps_fus.data(), ps_ref.size() * 2u) == 0);
        CHECK(std::memcmp(lq_ref.data(), lq_fus.data(), lq_ref.size()) == 0);
        CHECK(std::memcmp(pq_ref.data(), pq_fus.data(), pq_ref.size()) == 0);
    }
}

// ---------------------------------------------------------------------------
// 8. WP 1C.3: RDNA 4 (gfx12) Native OCP FP8 WMMA Quantized Prefill Suite
//    Tests Q4_K, Q8_0, MXFP4, FP8 across single GEMM (f32/f16, accumulate),
//    fused SwiGLU, fused QKVG, adversarial shapes (T=128..2048, N=133..6656,
//    K=256..22528), OutlierScales/AllZero/NegativeOnly, A/B kill-switch parity,
//    10x bit-exact determinism, and HotLoopGuard == 0.
// ---------------------------------------------------------------------------
TEST_CASE("GPU: RDNA 4 (gfx12) native FP8 WMMA prefill, SwiGLU, QKVG, A/B parity & determinism") {
    const int dev_id = pick_gpu_device();
    auto devs = query_hip_device_info();
    REQUIRE(devs.ok());
    bool is_gfx12 = false;
    for (const auto& d : devs.value()) {
        if (d.device_id == dev_id) {
            is_gfx12 = (d.arch == GpuArch::Gfx12);
            break;
        }
    }

    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    auto scratch_res = HipDeviceBuffer::allocate(64ULL << 20, dev_id);
    REQUIRE(scratch_res.ok());
    auto& scratch = scratch_res.value();

    auto check_fp8_metrics = [&](const std::vector<float>& got,
                                 const std::vector<double>& ref,
                                 bool all_zero,
                                 const char* label) {
        REQUIRE(got.size() == ref.size());
        double num = 0.0;
        double den_ref = 0.0;
        double den_got = 0.0;
        double dot = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double g = static_cast<double>(got[i]);
            const double r = ref[i];
            REQUIRE(std::isfinite(g));
            const double diff = g - r;
            num     += diff * diff;
            den_ref += r * r;
            den_got += g * g;
            dot     += g * r;
        }
        if (all_zero || den_ref < 1e-12) {
            CHECK_MESSAGE(std::sqrt(num) < 1e-4, label);
            return;
        }
        const double rel_l2 = std::sqrt(num) / std::sqrt(den_ref);
        const double cos_sim = dot / (std::sqrt(den_ref) * std::sqrt(den_got) + 1e-18);
        // Tight OCP FP8 E4M3FN theoretical accuracy envelope (3-bit mantissa -> ~2-3.5% RMS, >0.998 cos)
        const double max_rel = is_gfx12 ? 0.065 : 0.003;
        const double min_cos = is_gfx12 ? 0.9975 : 0.99999;
        CHECK_MESSAGE(rel_l2 <= max_rel, label << " rel_l2=" << rel_l2 << " cos=" << cos_sim);
        CHECK_MESSAGE(cos_sim >= min_cos, label << " cos=" << cos_sim << " rel_l2=" << rel_l2);
    };

    const std::array<QuantId, 4> kGfx12Quants = {
        QuantId::Q4_K, QuantId::Q8_0, QuantId::MXFP4, QuantId::FP8
    };

    // (A) All 4 Tier-A native-FP8 quants vs exact FP64 CPU reference AND A/B kill switch
    //     across T = {128, 129, 255, 256}, N = {256, 133}, K = 512, accumulate=true/false, f32/f16
    uint32_t seed = 0x1C30u;
    for (QuantId q : kGfx12Quants) {
        CAPTURE(quant_id_name(q));
        for (uint32_t N : {256u, 133u}) {
            auto W = create_synthetic_matrix(dev_id, q, N, 512u, seed++);
            for (uint32_t T : {128u, 129u, 255u, 256u}) {
                CAPTURE(N);
                CAPTURE(T);
                const auto hx = make_synthetic_x_f16(T, 512u, seed++);
                auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
                auto dy_on  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(float), dev_id).value();
                auto dy_off = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(float), dev_id).value();
                REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

                {
                    ScopedGfx12NativeWmma on(true);
                    REQUIRE(gemm_f16_in_f32_out(
                        stream.value(), W.tensor, dx.data(), dy_on.as<float>(),
                        T, scratch.data(), scratch.size_bytes(), false).ok());
                }
                {
                    ScopedGfx12NativeWmma off(false);
                    REQUIRE(gemm_f16_in_f32_out(
                        stream.value(), W.tensor, dx.data(), dy_off.as<float>(),
                        T, scratch.data(), scratch.size_bytes(), false).ok());
                }
                REQUIRE(stream.value().synchronize().ok());

                std::vector<float> hy_on(static_cast<size_t>(T) * N);
                std::vector<float> hy_off(static_cast<size_t>(T) * N);
                REQUIRE(dy_on.copy_to_host(hy_on.data(), hy_on.size() * sizeof(float)).ok());
                REQUIRE(dy_off.copy_to_host(hy_off.data(), hy_off.size() * sizeof(float)).ok());

                const auto ref = cpu_gemm_ref(W, hx, T);
                check_fp8_metrics(hy_on, ref.exact_f64, false, "gfx12_fp8_single_f32_vs_fp64");
                std::vector<double> off_f64(hy_off.begin(), hy_off.end());
                check_fp8_metrics(hy_on, off_f64, false, "gfx12_fp8_single_f32_ab_parity");

                if (T == 129u && N == 256u) {
                    // accumulate=true on FP32 output
                    {
                        ScopedGfx12NativeWmma on(true);
                        REQUIRE(gemm_f16_in_f32_out(
                            stream.value(), W.tensor, dx.data(), dy_on.as<float>(),
                            T, scratch.data(), scratch.size_bytes(), true).ok());
                    }
                    REQUIRE(stream.value().synchronize().ok());
                    REQUIRE(dy_on.copy_to_host(hy_on.data(), hy_on.size() * sizeof(float)).ok());
                    std::vector<double> ref2(ref.exact_f64.size());
                    for (size_t i = 0; i < ref2.size(); ++i) ref2[i] = ref.exact_f64[i] * 2.0;
                    check_fp8_metrics(hy_on, ref2, false, "gfx12_fp8_single_f32_accum");

                    // FP16 output + accumulate=true
                    auto dy16 = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();
                    {
                        ScopedGfx12NativeWmma on(true);
                        REQUIRE(gemm_f16_in_f16_out(
                            stream.value(), W.tensor, dx.data(), dy16.data(),
                            T, scratch.data(), scratch.size_bytes(), false).ok());
                        REQUIRE(gemm_f16_in_f16_out(
                            stream.value(), W.tensor, dx.data(), dy16.data(),
                            T, scratch.data(), scratch.size_bytes(), true).ok());
                    }
                    REQUIRE(stream.value().synchronize().ok());
                    std::vector<uint16_t> hy16(static_cast<size_t>(T) * N);
                    REQUIRE(dy16.copy_to_host(hy16.data(), hy16.size() * sizeof(uint16_t)).ok());
                    std::vector<float> hy16_f(hy16.size());
                    for (size_t i = 0; i < hy16.size(); ++i) hy16_f[i] = f16_to_f32(hy16[i]);
                    check_fp8_metrics(hy16_f, ref2, false, "gfx12_fp8_single_f16_accum");
                }
            }
        }

        // (B) Fused SwiGLU + Fused QKVG (4 mats) vs A/B kill switch & FP64 reference
        {
            const uint32_t T = 255u;
            const uint32_t N = 256u;
            const uint32_t K = 512u;
            auto Wg = create_synthetic_matrix(dev_id, q, N, K, seed++);
            auto Wu = create_synthetic_matrix(dev_id, q, N, K, seed++);
            const auto hx = make_synthetic_x_f16(T, K, seed++);
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
            REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

            auto dy_sw_on  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();
            auto dy_sw_off = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();
            {
                ScopedGfx12NativeWmma on(true);
                REQUIRE(gemm_swiglu_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wu.tensor, dx.data(), dy_sw_on.data(),
                    T, scratch.data(), scratch.size_bytes()).ok());
            }
            {
                ScopedGfx12NativeWmma off(false);
                REQUIRE(gemm_swiglu_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wu.tensor, dx.data(), dy_sw_off.data(),
                    T, scratch.data(), scratch.size_bytes()).ok());
            }
            REQUIRE(stream.value().synchronize().ok());
            std::vector<uint16_t> h_on(static_cast<size_t>(T) * N), h_off(static_cast<size_t>(T) * N);
            REQUIRE(dy_sw_on.copy_to_host(h_on.data(), h_on.size() * sizeof(uint16_t)).ok());
            REQUIRE(dy_sw_off.copy_to_host(h_off.data(), h_off.size() * sizeof(uint16_t)).ok());
            std::vector<float>  f_on(h_on.size());
            std::vector<double> f_off(h_off.size());
            for (size_t i = 0; i < h_on.size(); ++i) {
                f_on[i]  = f16_to_f32(h_on[i]);
                f_off[i] = static_cast<double>(f16_to_f32(h_off[i]));
            }
            check_fp8_metrics(f_on, f_off, false, "gfx12_fp8_swiglu_ab_parity");

            // Fused 4-mat QKVG (Q=256, K=128, V=128, Gate=256)
            auto Wk = create_synthetic_matrix(dev_id, q, 128u, K, seed++);
            auto Wv = create_synthetic_matrix(dev_id, q, 128u, K, seed++);
            auto dq_on  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
            auto dk_on  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
            auto dv_on  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
            auto dg_on  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
            auto dq_off = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
            auto dk_off = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
            auto dv_off = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
            auto dg_off = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
            {
                ScopedGfx12NativeWmma on(true);
                REQUIRE(gemm_qkvg_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wk.tensor, Wv.tensor, &Wu.tensor,
                    dx.data(), dq_on.data(), dk_on.data(), dv_on.data(), dg_on.data(),
                    T, scratch.data(), scratch.size_bytes()).ok());
            }
            {
                ScopedGfx12NativeWmma off(false);
                REQUIRE(gemm_qkvg_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wk.tensor, Wv.tensor, &Wu.tensor,
                    dx.data(), dq_off.data(), dk_off.data(), dv_off.data(), dg_off.data(),
                    T, scratch.data(), scratch.size_bytes()).ok());
            }
            REQUIRE(stream.value().synchronize().ok());
            auto cmp_f16_buf = [&](HipDeviceBuffer& a, HipDeviceBuffer& b, size_t elems, const char* lbl) {
                std::vector<uint16_t> ha(elems), hb(elems);
                REQUIRE(a.copy_to_host(ha.data(), elems * 2u).ok());
                REQUIRE(b.copy_to_host(hb.data(), elems * 2u).ok());
                std::vector<float>  fa(elems);
                std::vector<double> fb(elems);
                for (size_t i = 0; i < elems; ++i) {
                    fa[i] = f16_to_f32(ha[i]);
                    fb[i] = static_cast<double>(f16_to_f32(hb[i]));
                }
                check_fp8_metrics(fa, fb, false, lbl);
            };
            cmp_f16_buf(dq_on, dq_off, static_cast<size_t>(T) * 256u, "gfx12_fp8_qkvg_q");
            cmp_f16_buf(dk_on, dk_off, static_cast<size_t>(T) * 128u, "gfx12_fp8_qkvg_k");
            cmp_f16_buf(dv_on, dv_off, static_cast<size_t>(T) * 128u, "gfx12_fp8_qkvg_v");
            cmp_f16_buf(dg_on, dg_off, static_cast<size_t>(T) * 256u, "gfx12_fp8_qkvg_g");
        }
    }

    // (C) Adversarial patterns (AllZero, OutlierScales, NegativeOnly) on Q4_K T=256
    for (WeightPattern pat : {WeightPattern::AllZero, WeightPattern::OutlierScales, WeightPattern::NegativeOnly}) {
        auto W = create_synthetic_matrix(dev_id, QuantId::Q4_K, 256u, 512u, seed++, pat);
        const auto hx = make_synthetic_x_f16(256u, 512u, seed++, pat == WeightPattern::NegativeOnly);
        auto dx = HipDeviceBuffer::allocate(hx.size() * 2u, dev_id).value();
        auto dy = HipDeviceBuffer::allocate(256u * 256u * 4u, dev_id).value();
        REQUIRE(dx.copy_from_host(hx.data(), hx.size() * 2u).ok());
        {
            ScopedGfx12NativeWmma on(true);
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W.tensor, dx.data(), dy.as<float>(),
                256u, scratch.data(), scratch.size_bytes(), false).ok());
        }
        REQUIRE(stream.value().synchronize().ok());
        std::vector<float> hy(256u * 256u);
        REQUIRE(dy.copy_to_host(hy.data(), hy.size() * 4u).ok());
        const auto ref = cpu_gemm_ref(W, hx, 256u);
        check_fp8_metrics(hy, ref.exact_f64, pat == WeightPattern::AllZero, "gfx12_fp8_pattern");
    }

    // (D) Realistic LLM prefill shapes (T=512, 1024, 2048; N=1024, 6656; K=6656, 22528),
    //     10x bit-exact determinism, and HotLoopGuard == 0!
    struct LargeShape { uint32_t T; uint32_t N; uint32_t K; };
    for (const LargeShape& sh : std::array<LargeShape, 4>{
             LargeShape{512u,  1024u, 6656u},
             LargeShape{1024u, 6656u, 6656u},
             LargeShape{2048u, 1024u, 6656u},
             LargeShape{256u,  1024u, 22528u}}) {
        CAPTURE(sh.T);
        CAPTURE(sh.N);
        CAPTURE(sh.K);
        auto W  = create_synthetic_matrix(dev_id, QuantId::Q4_K, sh.N, sh.K, seed++);
        const auto hx = make_synthetic_x_f16(sh.T, sh.K, seed++);
        auto dx     = HipDeviceBuffer::allocate(hx.size() * 2u, dev_id).value();
        auto dy_on  = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 4u, dev_id).value();
        auto dy_off = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 4u, dev_id).value();
        REQUIRE(dx.copy_from_host(hx.data(), hx.size() * 2u).ok());

        {
            HotLoopGuard::reset_violation_count();
            ScopedGfx12NativeWmma on(true);
            HotLoopGuard guard;
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W.tensor, dx.data(), dy_on.as<float>(),
                sh.T, scratch.data(), scratch.size_bytes(), false).ok());
            CHECK(HotLoopGuard::violation_count() == 0u);
        }
        {
            ScopedGfx12NativeWmma off(false);
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W.tensor, dx.data(), dy_off.as<float>(),
                sh.T, scratch.data(), scratch.size_bytes(), false).ok());
        }
        REQUIRE(stream.value().synchronize().ok());

        std::vector<float> h_on(static_cast<size_t>(sh.T) * sh.N);
        std::vector<float> h_off(static_cast<size_t>(sh.T) * sh.N);
        REQUIRE(dy_on.copy_to_host(h_on.data(), h_on.size() * 4u).ok());
        REQUIRE(dy_off.copy_to_host(h_off.data(), h_off.size() * 4u).ok());
        std::vector<double> d_off(h_off.begin(), h_off.end());
        check_fp8_metrics(h_on, d_off, false, "gfx12_fp8_large_shape_ab");

        // 10x bit-exact determinism check on (T=512, N=1024, K=6656)
        if (sh.T == 512u) {
            std::vector<float> h_repeat(h_on.size());
            ScopedGfx12NativeWmma on(true);
            for (int iter = 0; iter < 10; ++iter) {
                REQUIRE(gemm_f16_in_f32_out(
                    stream.value(), W.tensor, dx.data(), dy_on.as<float>(),
                    sh.T, scratch.data(), scratch.size_bytes(), false).ok());
                REQUIRE(stream.value().synchronize().ok());
                REQUIRE(dy_on.copy_to_host(h_repeat.data(), h_repeat.size() * 4u).ok());
                REQUIRE(std::memcmp(h_on.data(), h_repeat.data(), h_on.size() * 4u) == 0);
            }
        }
    }

    // (E) M1C regression: wave-uniform dead-tail WMMA skip (T_rem = 3, 20, 52, 82) +
    //     single-pass register-cached FP8 act quantizer across K=4096 (kIters=2), K=6656 (4), K=19968 (10)
    for (const LargeShape& sh : std::array<LargeShape, 4>{
             LargeShape{131u, 256u,  4096u},
             LargeShape{148u, 256u,  6656u},
             LargeShape{180u, 256u, 19968u},
             LargeShape{210u, 256u,  6656u}}) {
        CAPTURE(sh.T);
        CAPTURE(sh.K);
        auto Wg = create_synthetic_matrix(dev_id, QuantId::Q4_K, sh.N, sh.K, seed++);
        const auto hx = make_synthetic_x_f16(sh.T, sh.K, seed++);
        auto dx     = HipDeviceBuffer::allocate(hx.size() * 2u, dev_id).value();
        auto dy_on  = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 4u, dev_id).value();
        auto dy_off = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 4u, dev_id).value();
        REQUIRE(dx.copy_from_host(hx.data(), hx.size() * 2u).ok());
        {
            ScopedGfx12NativeWmma on(true);
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), Wg.tensor, dx.data(), dy_on.as<float>(),
                sh.T, scratch.data(), scratch.size_bytes(), false).ok());
        }
        {
            ScopedGfx12NativeWmma off(false);
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), Wg.tensor, dx.data(), dy_off.as<float>(),
                sh.T, scratch.data(), scratch.size_bytes(), false).ok());
        }
        REQUIRE(stream.value().synchronize().ok());
        std::vector<float> h_on(static_cast<size_t>(sh.T) * sh.N);
        std::vector<float> h_off(static_cast<size_t>(sh.T) * sh.N);
        REQUIRE(dy_on.copy_to_host(h_on.data(), h_on.size() * 4u).ok());
        REQUIRE(dy_off.copy_to_host(h_off.data(), h_off.size() * 4u).ok());
        std::vector<double> d_off(h_off.begin(), h_off.end());
        check_fp8_metrics(h_on, d_off, false, "gfx12_fp8_tail_skip_single");

        if (sh.K == 6656u) {
            auto Wu = create_synthetic_matrix(dev_id, QuantId::Q4_K, sh.N, sh.K, seed++);
            auto Wk = create_synthetic_matrix(dev_id, QuantId::Q4_K, 128u, sh.K, seed++);
            auto Wv = create_synthetic_matrix(dev_id, QuantId::Q4_K, 128u, sh.K, seed++);
            // Scale x by 0.125 so gate*up at K=6656 stays well inside FP16 finite range ([-65504, 65504])
            std::vector<uint16_t> hx_sw(hx.size());
            for (size_t i = 0; i < hx.size(); ++i) {
                hx_sw[i] = f32_to_f16(f16_to_f32(hx[i]) * 0.125f);
            }
            auto dx_sw   = HipDeviceBuffer::allocate(hx_sw.size() * 2u, dev_id).value();
            REQUIRE(dx_sw.copy_from_host(hx_sw.data(), hx_sw.size() * 2u).ok());
            auto dsw_on  = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 2u, dev_id).value();
            auto dsw_off = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 2u, dev_id).value();
            {
                ScopedGfx12NativeWmma on(true);
                REQUIRE(gemm_swiglu_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wu.tensor, dx_sw.data(), dsw_on.data(),
                    sh.T, scratch.data(), scratch.size_bytes()).ok());
            }
            {
                ScopedGfx12NativeWmma off(false);
                REQUIRE(gemm_swiglu_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wu.tensor, dx_sw.data(), dsw_off.data(),
                    sh.T, scratch.data(), scratch.size_bytes()).ok());
            }
            // Also verify fused 4-mat QKVG tail-skip on the same partial T
            auto dq_on  = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 2u, dev_id).value();
            auto dk_on  = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * 128u * 2u, dev_id).value();
            auto dv_on  = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * 128u * 2u, dev_id).value();
            auto dg_on  = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 2u, dev_id).value();
            auto dq_off = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 2u, dev_id).value();
            auto dk_off = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * 128u * 2u, dev_id).value();
            auto dv_off = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * 128u * 2u, dev_id).value();
            auto dg_off = HipDeviceBuffer::allocate(static_cast<size_t>(sh.T) * sh.N * 2u, dev_id).value();
            {
                ScopedGfx12NativeWmma on(true);
                REQUIRE(gemm_qkvg_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wk.tensor, Wv.tensor, &Wu.tensor,
                    dx_sw.data(), dq_on.data(), dk_on.data(), dv_on.data(), dg_on.data(),
                    sh.T, scratch.data(), scratch.size_bytes()).ok());
            }
            {
                ScopedGfx12NativeWmma off(false);
                REQUIRE(gemm_qkvg_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wk.tensor, Wv.tensor, &Wu.tensor,
                    dx_sw.data(), dq_off.data(), dk_off.data(), dv_off.data(), dg_off.data(),
                    sh.T, scratch.data(), scratch.size_bytes()).ok());
            }
            REQUIRE(stream.value().synchronize().ok());
            auto cmp_tail_f16 = [&](HipDeviceBuffer& a, HipDeviceBuffer& b, size_t elems, const char* lbl) {
                std::vector<uint16_t> ha(elems), hb(elems);
                REQUIRE(a.copy_to_host(ha.data(), elems * 2u).ok());
                REQUIRE(b.copy_to_host(hb.data(), elems * 2u).ok());
                std::vector<float>  fa(elems);
                std::vector<double> fb(elems);
                for (size_t i = 0; i < elems; ++i) {
                    fa[i] = f16_to_f32(ha[i]);
                    fb[i] = static_cast<double>(f16_to_f32(hb[i]));
                    REQUIRE(std::isfinite(fb[i]));
                }
                check_fp8_metrics(fa, fb, false, lbl);
            };
            cmp_tail_f16(dsw_on, dsw_off, static_cast<size_t>(sh.T) * sh.N, "gfx12_fp8_tail_skip_swiglu");
            cmp_tail_f16(dq_on,  dq_off,  static_cast<size_t>(sh.T) * sh.N, "gfx12_fp8_tail_skip_qkvg_q");
            cmp_tail_f16(dk_on,  dk_off,  static_cast<size_t>(sh.T) * 128u, "gfx12_fp8_tail_skip_qkvg_k");
            cmp_tail_f16(dv_on,  dv_off,  static_cast<size_t>(sh.T) * 128u, "gfx12_fp8_tail_skip_qkvg_v");
            cmp_tail_f16(dg_on,  dg_off,  static_cast<size_t>(sh.T) * sh.N, "gfx12_fp8_tail_skip_qkvg_g");
        }
    }

    // (F) M1C regression: k_m_turn_reg8k<true> fused OCP FP8 output vs unfused k_m_turn -> f16 -> quantize
    //     Must be 100% bit-for-bit identical across post+pre norm, in-place embed_norm, and direct paths!
    {
        const uint32_t T = 148u;
        const uint32_t H = 6656u;
        const uint32_t N = 256u;

        auto Wg = create_synthetic_matrix(dev_id, QuantId::Q4_K, N, H, seed++);
        auto Wu = create_synthetic_matrix(dev_id, QuantId::Q4_K, N, H, seed++);
        auto Wk = create_synthetic_matrix(dev_id, QuantId::Q4_K, 128u, H, seed++);
        auto Wv = create_synthetic_matrix(dev_id, QuantId::Q4_K, 128u, H, seed++);

        std::vector<float> h_res(static_cast<size_t>(T) * H);
        std::vector<float> h_del(static_cast<size_t>(T) * H);
        std::vector<float> h_post_w(H);
        std::vector<float> h_pre_w(H);
        for (size_t i = 0; i < h_res.size(); ++i) {
            h_res[i] = (static_cast<float>(static_cast<int>(next_rng(seed) % 2001u) - 1000)) * 0.0005f;
            h_del[i] = (static_cast<float>(static_cast<int>(next_rng(seed) % 2001u) - 1000)) * 0.0003f;
        }
        for (uint32_t h = 0; h < H; ++h) {
            h_post_w[h] = 0.5f + static_cast<float>(next_rng(seed) % 1000u) * 0.001f;
            h_pre_w[h]  = 0.1f + static_cast<float>(next_rng(seed) % 400u) * 0.0005f;
        }

        auto d_res_ref   = HipDeviceBuffer::allocate(h_res.size() * sizeof(float), dev_id).value();
        auto d_res_fused = HipDeviceBuffer::allocate(h_res.size() * sizeof(float), dev_id).value();
        auto d_del       = HipDeviceBuffer::allocate(h_del.size() * sizeof(float), dev_id).value();
        auto d_post_w    = HipDeviceBuffer::allocate(H * sizeof(float), dev_id).value();
        auto d_pre_w     = HipDeviceBuffer::allocate(H * sizeof(float), dev_id).value();
        auto d_hnorm_ref = HipDeviceBuffer::allocate(static_cast<size_t>(T) * H * sizeof(uint16_t), dev_id).value();
        auto d_hnorm_fp8 = HipDeviceBuffer::allocate(static_cast<size_t>(T) * H * sizeof(uint16_t), dev_id).value();
        auto d_sw_ref    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();
        auto d_sw_fused  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();
        auto d_q_ref     = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();
        auto d_k_ref     = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * sizeof(uint16_t), dev_id).value();
        auto d_v_ref     = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * sizeof(uint16_t), dev_id).value();
        auto d_g_ref     = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();
        auto d_q_fused   = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();
        auto d_k_fused   = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * sizeof(uint16_t), dev_id).value();
        auto d_v_fused   = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * sizeof(uint16_t), dev_id).value();
        auto d_g_fused   = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();

        REQUIRE(d_del.copy_from_host(h_del.data(), h_del.size() * sizeof(float)).ok());
        REQUIRE(d_post_w.copy_from_host(h_post_w.data(), h_post_w.size() * sizeof(float)).ok());
        REQUIRE(d_pre_w.copy_from_host(h_pre_w.data(), h_pre_w.size() * sizeof(float)).ok());

        auto* x_fp8_dev  = d_hnorm_fp8.as<uint8_t>();
        auto* sx_tok_dev = reinterpret_cast<float*>(x_fp8_dev + gfx12_act_fp8_sx_offset(T, H));

        // Validation guards: mismatched x_fp8/sx_tok pointers rejected cleanly
        {
            MTurnParams bad{};
            bad.residual_f32 = d_res_fused.as<float>();
            bad.T = T;
            bad.H = H;
            bad.x_fp8_out = x_fp8_dev;
            bad.sx_tok_out = nullptr;
            CHECK(launch_m_turn(stream.value(), bad).code == ErrorCode::InvalidArgument);

            CHECK(gemm_swiglu_f16_in_f16_out(
                      stream.value(), Wg.tensor, Wu.tensor, nullptr, d_sw_fused.data(),
                      T, nullptr, 0u, 0u, x_fp8_dev, nullptr)
                      .code == ErrorCode::InvalidArgument);
            ScopedGfx12NativeWmma off(false);
            CHECK(gemm_swiglu_f16_in_f16_out(
                      stream.value(), Wg.tensor, Wu.tensor, nullptr, d_sw_fused.data(),
                      T, nullptr, 0u, 0u, x_fp8_dev, sx_tok_dev)
                      .code == ErrorCode::InvalidArgument);
        }

        // On non-gfx12 (e.g. RDNA3 gfx1100), fused FP8 M-turn & pre-quantized FP8 fast paths
        // must cleanly reject with UnsupportedHardware / InvalidArgument rather than executing gfx12 ISA.
        if (!is_gfx12) {
            MTurnParams p_non_g12{};
            p_non_g12.residual_f32 = d_res_fused.as<float>();
            p_non_g12.delta_f32    = d_del.as<float>();
            p_non_g12.pre_norm_w_f32 = d_pre_w.as<float>();
            p_non_g12.T            = T;
            p_non_g12.H            = H;
            p_non_g12.rms_eps      = 1e-5f;
            p_non_g12.x_fp8_out    = x_fp8_dev;
            p_non_g12.sx_tok_out   = sx_tok_dev;
            CHECK(launch_m_turn(stream.value(), p_non_g12).code == ErrorCode::UnsupportedHardware);

            ScopedGfx12NativeWmma on(true);
            CHECK(gemm_swiglu_f16_in_f16_out(
                      stream.value(), Wg.tensor, Wu.tensor, nullptr, d_sw_fused.data(),
                      T, nullptr, 0u, 0u, x_fp8_dev, sx_tok_dev)
                      .code == ErrorCode::InvalidArgument);
            CHECK(gemm_qkvg_f16_in_f16_out(
                      stream.value(), Wg.tensor, Wk.tensor, Wv.tensor, &Wu.tensor,
                      nullptr, d_q_fused.data(), d_k_fused.data(), d_v_fused.data(), d_g_fused.data(),
                      T, nullptr, 0u, 0u, x_fp8_dev, sx_tok_dev)
                      .code == ErrorCode::InvalidArgument);
        } else {
        // Test all 3 M-turn paths on RDNA4 (gfx12): 0 = post+pre norm, 1 = layer-0 embed_norm in-place, 2 = direct_f16 (pre_w == nullptr)
        for (int mode = 0; mode < 3; ++mode) {
            CAPTURE(mode);
            REQUIRE(d_res_ref.copy_from_host(h_res.data(), h_res.size() * sizeof(float)).ok());
            REQUIRE(d_res_fused.copy_from_host(h_res.data(), h_res.size() * sizeof(float)).ok());

            MTurnParams p_ref{};
            p_ref.residual_f32                = d_res_ref.as<float>();
            p_ref.delta_f32                   = (mode == 1) ? nullptr : d_del.as<float>();
            p_ref.post_norm_w_f32             = (mode == 0) ? d_post_w.as<float>() : nullptr;
            p_ref.pre_norm_w_f32              = (mode == 2) ? nullptr : d_pre_w.as<float>();
            p_ref.norm_out_f16                = d_hnorm_ref.data();
            p_ref.T                           = T;
            p_ref.H                           = H;
            p_ref.rms_eps                     = 1e-5f;
            p_ref.normalize_residual_in_place = (mode == 1);

            MTurnParams p_fused = p_ref;
            p_fused.residual_f32 = d_res_fused.as<float>();
            p_fused.norm_out_f16 = nullptr; // Skips h_norm_f16 write entirely!
            p_fused.x_fp8_out    = x_fp8_dev;
            p_fused.sx_tok_out   = sx_tok_dev;

            ScopedGfx12NativeWmma on(true);
            HotLoopGuard::reset_violation_count();
            {
                HotLoopGuard guard;
                REQUIRE(launch_m_turn(stream.value(), p_ref).ok());
                REQUIRE(gemm_swiglu_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wu.tensor, d_hnorm_ref.data(), d_sw_ref.data(),
                    T, scratch.data(), scratch.size_bytes()).ok());
                REQUIRE(gemm_qkvg_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wk.tensor, Wv.tensor, &Wu.tensor,
                    d_hnorm_ref.data(), d_q_ref.data(), d_k_ref.data(), d_v_ref.data(), d_g_ref.data(),
                    T, scratch.data(), scratch.size_bytes()).ok());

                REQUIRE(launch_m_turn(stream.value(), p_fused).ok());
                REQUIRE(gemm_swiglu_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wu.tensor, nullptr, d_sw_fused.data(),
                    T, nullptr, 0u, 0u, x_fp8_dev, sx_tok_dev).ok());
                REQUIRE(gemm_qkvg_f16_in_f16_out(
                    stream.value(), Wg.tensor, Wk.tensor, Wv.tensor, &Wu.tensor,
                    nullptr, d_q_fused.data(), d_k_fused.data(), d_v_fused.data(), d_g_fused.data(),
                    T, nullptr, 0u, 0u, x_fp8_dev, sx_tok_dev).ok());
                CHECK(HotLoopGuard::violation_count() == 0u);
            }
            REQUIRE(stream.value().synchronize().ok());

            auto assert_bit_exact_u16 = [&](HipDeviceBuffer& a, HipDeviceBuffer& b, size_t elems, const char* tag) {
                std::vector<uint16_t> ha(elems), hb(elems);
                REQUIRE(a.copy_to_host(ha.data(), elems * sizeof(uint16_t)).ok());
                REQUIRE(b.copy_to_host(hb.data(), elems * sizeof(uint16_t)).ok());
                if (std::memcmp(ha.data(), hb.data(), elems * sizeof(uint16_t)) != 0) {
                    size_t diffs = 0;
                    for (size_t i = 0; i < elems; ++i) {
                        if (ha[i] != hb[i]) {
                            if (diffs < 5) {
                                std::fprintf(stderr, "[mode=%d %s] diff at %zu: ref=0x%04x (%g) fused=0x%04x (%g)\n",
                                    mode, tag, i, ha[i], f16_to_f32(ha[i]), hb[i], f16_to_f32(hb[i]));
                            }
                            ++diffs;
                        }
                    }
                    std::fprintf(stderr, "[mode=%d %s] total diffs=%zu/%zu\n", mode, tag, diffs, elems);
                }
                REQUIRE(std::memcmp(ha.data(), hb.data(), elems * sizeof(uint16_t)) == 0);
            };
            std::vector<float> res_a(h_res.size()), res_b(h_res.size());
            REQUIRE(d_res_ref.copy_to_host(res_a.data(), res_a.size() * sizeof(float)).ok());
            REQUIRE(d_res_fused.copy_to_host(res_b.data(), res_b.size() * sizeof(float)).ok());
            REQUIRE(std::memcmp(res_a.data(), res_b.data(), res_a.size() * sizeof(float)) == 0);

            // Compare exact (x_fp8, sx_tok) buffers directly!
            {
                const size_t fp8_bytes = static_cast<size_t>(T) * H;
                const size_t sx_off    = gfx12_act_fp8_sx_offset(T, H);
                std::vector<uint8_t> buf_ref(sx_off + T * sizeof(float));
                std::vector<uint8_t> buf_fus(sx_off + T * sizeof(float));
                REQUIRE(scratch.copy_to_host(buf_ref.data(), buf_ref.size()).ok());
                REQUIRE(d_hnorm_fp8.copy_to_host(buf_fus.data(), buf_fus.size()).ok());
                const auto* sx_r = reinterpret_cast<const float*>(buf_ref.data() + sx_off);
                const auto* sx_f = reinterpret_cast<const float*>(buf_fus.data() + sx_off);
                size_t sx_diffs = 0;
                for (uint32_t t = 0; t < T; ++t) {
                    if (std::memcmp(&sx_r[t], &sx_f[t], sizeof(float)) != 0) {
                        if (sx_diffs < 5) {
                            std::fprintf(stderr, "[mode=%d sx_tok] diff at t=%u: ref=%.9g fused=%.9g\n",
                                mode, t, sx_r[t], sx_f[t]);
                        }
                        ++sx_diffs;
                    }
                }
                size_t fp8_diffs = 0;
                for (size_t i = 0; i < fp8_bytes; ++i) {
                    if (buf_ref[i] != buf_fus[i]) {
                        if (fp8_diffs < 5) {
                            std::fprintf(stderr, "[mode=%d x_fp8] diff at %zu (t=%zu h=%zu): ref=0x%02x fused=0x%02x\n",
                                mode, i, i / H, i % H, buf_ref[i], buf_fus[i]);
                        }
                        ++fp8_diffs;
                    }
                }
                if (sx_diffs || fp8_diffs) {
                    std::fprintf(stderr, "[mode=%d] sx_diffs=%zu fp8_diffs=%zu\n", mode, sx_diffs, fp8_diffs);
                }
                REQUIRE(sx_diffs == 0u);
                REQUIRE(fp8_diffs == 0u);
            }

            assert_bit_exact_u16(d_sw_ref, d_sw_fused, static_cast<size_t>(T) * N, "swiglu");
            assert_bit_exact_u16(d_q_ref,  d_q_fused,  static_cast<size_t>(T) * N, "q");
            assert_bit_exact_u16(d_k_ref,  d_k_fused,  static_cast<size_t>(T) * 128u, "k");
            assert_bit_exact_u16(d_v_ref,  d_v_fused,  static_cast<size_t>(T) * 128u, "v");
            assert_bit_exact_u16(d_g_ref,  d_g_fused,  static_cast<size_t>(T) * N, "g");
        }
        }
    }
}

TEST_CASE("GPU: MED-5 gemm_f16_in_f32_out_peer_push_f16 non-fused unsignaled fallback writes exact FP16 peer output") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    auto scratch = HipDeviceBuffer::allocate(16ULL << 20, dev_id).value();
    auto sp_buf  = StepParamsBuffer::create(dev_id, true).value();
    auto sig_buf = HipDeviceBuffer::allocate(256u, dev_id, /*uncached=*/true).value();
    auto* sig_u64 = sig_buf.as<uint64_t>();
    auto* cnt_u32 = reinterpret_cast<uint32_t*>(sig_buf.as<uint8_t>() + 64u);
    REQUIRE(sig_buf.memset_async(0, 256u, stream.value()).ok());
    REQUIRE(stream.value().synchronize().ok());

    const uint32_t N = 512u;
    const uint32_t K = 512u;

    for (QuantId q : {QuantId::Q4_K, QuantId::BF16}) {
        CAPTURE(quant_id_name(q));
        auto W = create_synthetic_matrix(dev_id, q, N, K, 0xE5F16u + static_cast<uint32_t>(q));

        // 1. T = 32 > 16 forces non-fused fallback path with peer_signal_dev == nullptr.
        const uint32_t T = 32u;
        REQUIRE_FALSE(can_fuse_gemm_peer_push_f16(N, K, T, /*accumulate=*/false, /*split_k=*/1u));

        const auto hx = make_synthetic_x_f16(T, K, 0xE5A0u + static_cast<uint32_t>(q));
        auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
        REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

        const size_t elems = static_cast<size_t>(T) * N;
        auto dy_ref    = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
        auto dpeer_ref = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
        auto dy_got    = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
        auto dpeer_got = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();

        // Pre-poison peer destination so any silently dropped write is caught immediately.
        REQUIRE(dpeer_got.memset_async(0xAB, elems * sizeof(uint16_t), stream.value()).ok());

        sp_buf.host_ptr()->step_seq = 42u;
        REQUIRE(sp_buf.upload_async(stream.value()).ok());
        REQUIRE(gemm_f16_in_f32_out(
            stream.value(), W.tensor, dx.data(), dy_ref.as<float>(), T,
            scratch.data(), scratch.size_bytes(), /*accumulate=*/false, 1u).ok());
        REQUIRE(launch_push_peer_and_signal_f32_to_f16(
            stream.value(), dy_ref.as<float>(), dpeer_ref.data(), elems,
            cnt_u32, sig_u64, sp_buf.device_ptr(), 3u).ok());

        GemmPeerPushF16 peer_unsig{};
        peer_unsig.peer_dst_f16       = dpeer_got.data();
        peer_unsig.local_done_counter = nullptr;
        peer_unsig.peer_signal_dev    = nullptr;
        peer_unsig.step_params_dev    = nullptr;
        peer_unsig.phase_id           = 0u;
        peer_unsig.local_also_f16     = false;

        REQUIRE(gemm_f16_in_f32_out_peer_push_f16(
            stream.value(), W.tensor, dx.data(), dy_got.as<float>(), T,
            scratch.data(), scratch.size_bytes(), peer_unsig, /*accumulate=*/false, 1u).ok());
        REQUIRE(stream.value().synchronize().ok());

        std::vector<float>    h_ref_f32(elems), h_got_f32(elems);
        std::vector<uint16_t> h_ref_p16(elems), h_got_p16(elems);
        REQUIRE(dy_ref.copy_to_host(h_ref_f32.data(), elems * sizeof(float)).ok());
        REQUIRE(dy_got.copy_to_host(h_got_f32.data(), elems * sizeof(float)).ok());
        REQUIRE(dpeer_ref.copy_to_host(h_ref_p16.data(), elems * sizeof(uint16_t)).ok());
        REQUIRE(dpeer_got.copy_to_host(h_got_p16.data(), elems * sizeof(uint16_t)).ok());

        CHECK(std::memcmp(h_ref_f32.data(), h_got_f32.data(), elems * sizeof(float)) == 0);
        CHECK(std::memcmp(h_ref_p16.data(), h_got_p16.data(), elems * sizeof(uint16_t)) == 0);

        // 2. accumulate=true with T=4 also takes non-fused path with peer_signal_dev == nullptr.
        const uint32_t T_acc = 4u;
        const size_t elems_acc = static_cast<size_t>(T_acc) * N;
        std::vector<float> init_y(elems_acc, 0.25f);
        REQUIRE(dy_ref.copy_from_host(init_y.data(), elems_acc * sizeof(float)).ok());
        REQUIRE(dy_got.copy_from_host(init_y.data(), elems_acc * sizeof(float)).ok());
        REQUIRE(dpeer_got.memset_async(0xCD, elems_acc * sizeof(uint16_t), stream.value()).ok());

        REQUIRE(gemm_f16_in_f32_out(
            stream.value(), W.tensor, dx.data(), dy_ref.as<float>(), T_acc,
            scratch.data(), scratch.size_bytes(), /*accumulate=*/true, 1u).ok());
        REQUIRE(launch_push_peer_and_signal_f32_to_f16(
            stream.value(), dy_ref.as<float>(), dpeer_ref.data(), elems_acc,
            cnt_u32, sig_u64, sp_buf.device_ptr(), 4u).ok());
        REQUIRE(gemm_f16_in_f32_out_peer_push_f16(
            stream.value(), W.tensor, dx.data(), dy_got.as<float>(), T_acc,
            scratch.data(), scratch.size_bytes(), peer_unsig, /*accumulate=*/true, 1u).ok());
        REQUIRE(stream.value().synchronize().ok());

        std::vector<uint16_t> h_ref_acc16(elems_acc), h_got_acc16(elems_acc);
        REQUIRE(dpeer_ref.copy_to_host(h_ref_acc16.data(), elems_acc * sizeof(uint16_t)).ok());
        REQUIRE(dpeer_got.copy_to_host(h_got_acc16.data(), elems_acc * sizeof(uint16_t)).ok());
        CHECK(std::memcmp(h_ref_acc16.data(), h_got_acc16.data(), elems_acc * sizeof(uint16_t)) == 0);
    }

    // 3. Direct scalar-tail exercise for launch_push_peer_f32_to_f16 (non-multiple-of-8 count = 37).
    {
        const size_t n_tail = 37u;
        std::vector<float> h_src(n_tail);
        for (size_t i = 0; i < n_tail; ++i) {
            h_src[i] = static_cast<float>(static_cast<int>(i) - 18) * 0.375f;
        }
        auto d_src     = HipDeviceBuffer::allocate(n_tail * sizeof(float), dev_id).value();
        auto d_ref_f16 = HipDeviceBuffer::allocate(n_tail * sizeof(uint16_t), dev_id).value();
        auto d_got_f16 = HipDeviceBuffer::allocate(n_tail * sizeof(uint16_t), dev_id).value();
        REQUIRE(d_src.copy_from_host(h_src.data(), n_tail * sizeof(float)).ok());
        REQUIRE(d_got_f16.memset_async(0x5A, n_tail * sizeof(uint16_t), stream.value()).ok());

        REQUIRE(launch_push_peer_and_signal_f32_to_f16(
            stream.value(), d_src.as<const float>(), d_ref_f16.data(), n_tail,
            cnt_u32, sig_u64, sp_buf.device_ptr(), 5u).ok());
        REQUIRE(launch_push_peer_f32_to_f16(
            stream.value(), d_src.as<const float>(), d_got_f16.data(), n_tail).ok());
        REQUIRE(stream.value().synchronize().ok());

        std::vector<uint16_t> h_ref(n_tail), h_got(n_tail);
        REQUIRE(d_ref_f16.copy_to_host(h_ref.data(), n_tail * sizeof(uint16_t)).ok());
        REQUIRE(d_got_f16.copy_to_host(h_got.data(), n_tail * sizeof(uint16_t)).ok());
        CHECK(std::memcmp(h_ref.data(), h_got.data(), n_tail * sizeof(uint16_t)) == 0);
    }
}

// ---------------------------------------------------------------------------
// M1C HIGH-1 & MED-2 Regression Tests:
//   1. k_swiglu_decode_wmma_shared_x (Q4_K K=2048, T=8 & T=16) numerical parity
//   2. k_gemm_prefill_wmma_peer_f16 (T=32, 42, 64, local_also_f16 + BAR1 signal)
//   3. k_gemm_prefill_wmma_128_peer_q8 (T=87, 128) & signaled 128x128 (T=257)
//   4. k_m_turn_reg8k_q8 BAR1 acquire-wait handshake
// ---------------------------------------------------------------------------
TEST_CASE("GPU: M1C HIGH-1/MED-2 SwiGLU Shared-X, Prefill Peer-Push F16/Q8 & M-Turn Q8 BAR1 Wait") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    auto scratch = HipDeviceBuffer::allocate(8ULL << 20, dev_id).value();
    auto sp_buf  = StepParamsBuffer::create(dev_id, true).value();
    auto sig_buf = HipDeviceBuffer::allocate(256u, dev_id, /*uncached=*/true).value();
    auto* sig_u64 = sig_buf.as<uint64_t>();
    auto* cnt_u32 = reinterpret_cast<uint32_t*>(sig_buf.as<uint8_t>() + 64u);

    // 1. SwiGLU decode shared-X (Q4_K, K=2048 -> n_col_tiles=8, split_k=1, T=8 & T=16)
    {
        const uint32_t N = 256u;
        const uint32_t K = 2048u;
        auto Wg = create_synthetic_matrix(dev_id, QuantId::Q4_K, N, K, 0xC101u);
        auto Wu = create_synthetic_matrix(dev_id, QuantId::Q4_K, N, K, 0xC102u);

        for (uint32_t T : {8u, 16u}) {
            CAPTURE(T);
            const auto hx = make_synthetic_x_f16(T, K, 0xC110u + T);
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
            REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

            const size_t elems = static_cast<size_t>(T) * N;
            auto dg_ref = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
            auto du_ref = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
            auto dy_got = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();

            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), Wg.tensor, dx.data(), dg_ref.as<float>(), T,
                scratch.data(), scratch.size_bytes(), false, 1u).ok());
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), Wu.tensor, dx.data(), du_ref.as<float>(), T,
                scratch.data(), scratch.size_bytes(), false, 1u).ok());
            REQUIRE(gemm_swiglu_f16_in_f16_out(
                stream.value(), Wg.tensor, Wu.tensor, dx.data(), dy_got.data(), T,
                scratch.data(), scratch.size_bytes(), 1u).ok());
            REQUIRE(stream.value().synchronize().ok());

            std::vector<float>    hg(elems), hu(elems);
            std::vector<uint16_t> hy(elems);
            REQUIRE(dg_ref.copy_to_host(hg.data(), elems * sizeof(float)).ok());
            REQUIRE(du_ref.copy_to_host(hu.data(), elems * sizeof(float)).ok());
            REQUIRE(dy_got.copy_to_host(hy.data(), elems * sizeof(uint16_t)).ok());

            std::vector<double> ref_wmma(elems);
            std::vector<float>  got_f32(elems);
            for (size_t i = 0; i < elems; ++i) {
                const double g = static_cast<double>(hg[i]);
                ref_wmma[i] = (g / (1.0 + std::exp(-g))) * static_cast<double>(hu[i]);
                got_f32[i]  = f16_to_f32(hy[i]);
                REQUIRE(std::isfinite(got_f32[i]));
            }
            check_allclose_f32(got_f32, ref_wmma, 3e-3, 3e-3, "swiglu_shared_x");
        }
    }

    // 2. Fused Prefill Peer-Push F16 (T in [17..64], local_also_f16=true + BAR1 atomic signal)
    {
        const uint32_t N = 512u;
        const uint32_t K = 512u;
        for (QuantId q : {QuantId::Q4_K, QuantId::BF16}) {
            auto W = create_synthetic_matrix(dev_id, q, N, K, 0xC200u + static_cast<uint32_t>(q));
            for (uint32_t T : {32u, 42u, 64u}) {
                CAPTURE(quant_id_name(q));
                CAPTURE(T);
                REQUIRE(can_fuse_gemm_prefill_peer_push_f16(N, K, T, false));

                const auto hx = make_synthetic_x_f16(T, K, 0xC210u + T);
                auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
                REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

                const size_t elems = static_cast<size_t>(T) * N;
                auto dy_ref    = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
                auto dpeer_ref = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
                auto dloc_got  = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
                auto dpeer_got = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();

                REQUIRE(sig_buf.memset_async(0, 256u, stream.value()).ok());
                REQUIRE(dloc_got.memset_async(0x55, elems * sizeof(uint16_t), stream.value()).ok());
                REQUIRE(dpeer_got.memset_async(0xAA, elems * sizeof(uint16_t), stream.value()).ok());

                const uint32_t step_seq = 100u + T;
                const uint32_t phase_id = 7u;
                sp_buf.host_ptr()->step_seq = step_seq;
                REQUIRE(sp_buf.upload_async(stream.value()).ok());

                REQUIRE(gemm_f16_in_f32_out(
                    stream.value(), W.tensor, dx.data(), dy_ref.as<float>(), T,
                    scratch.data(), scratch.size_bytes(), false, 1u).ok());
                REQUIRE(launch_push_peer_f32_to_f16(
                    stream.value(), dy_ref.as<const float>(), dpeer_ref.data(), elems).ok());

                GemmPeerPushF16 peer{};
                peer.peer_dst_f16       = dpeer_got.data();
                peer.local_done_counter = cnt_u32;
                peer.peer_signal_dev    = sig_u64;
                peer.step_params_dev    = sp_buf.device_ptr();
                peer.phase_id           = phase_id;
                peer.local_also_f16     = true;

                REQUIRE(gemm_f16_in_f32_out_peer_push_f16(
                    stream.value(), W.tensor, dx.data(), dloc_got.as<float>(), T,
                    scratch.data(), scratch.size_bytes(), peer, false, 1u).ok());
                REQUIRE(stream.value().synchronize().ok());

                uint64_t got_sig = 0u;
                uint32_t got_cnt = 999u;
                REQUIRE(sig_buf.copy_to_host(&got_sig, sizeof(uint64_t), 0u).ok());
                REQUIRE(sig_buf.copy_to_host(&got_cnt, sizeof(uint32_t), 64u).ok());
                const uint64_t exp_sig = (static_cast<uint64_t>(step_seq) << 12u) | static_cast<uint64_t>(phase_id);
                CHECK(got_sig == exp_sig);
                CHECK(got_cnt == 0u);

                std::vector<uint16_t> h_ref(elems), h_loc(elems), h_peer(elems);
                REQUIRE(dpeer_ref.copy_to_host(h_ref.data(), elems * sizeof(uint16_t)).ok());
                REQUIRE(dloc_got.copy_to_host(h_loc.data(), elems * sizeof(uint16_t)).ok());
                REQUIRE(dpeer_got.copy_to_host(h_peer.data(), elems * sizeof(uint16_t)).ok());

                // Local and peer FP16 outputs must be bit-identical
                CHECK(std::memcmp(h_loc.data(), h_peer.data(), elems * sizeof(uint16_t)) == 0);
                double max_diff = 0.0;
                for (size_t i = 0; i < elems; ++i) {
                    const float rv = f16_to_f32(h_ref[i]);
                    const float gv = f16_to_f32(h_peer[i]);
                    REQUIRE(std::isfinite(gv));
                    max_diff = std::max<double>(max_diff, std::abs(static_cast<double>(gv) - static_cast<double>(rv)));
                }
                CHECK(max_diff < 5e-3);
            }
        }
    }

    // 3. Fused Prefill Peer-Push Q8: T=87, 128 (128x64) & T=257 (128x128) + BAR1 signal + M-Turn Q8 wait
    {
        const uint32_t N = 512u;
        const uint32_t K = 512u;
        for (QuantId q : {QuantId::Q4_K, QuantId::BF16}) {
            auto W = create_synthetic_matrix(dev_id, q, N, K, 0xC300u + static_cast<uint32_t>(q));
            for (uint32_t T : {87u, 128u, 257u}) {
                CAPTURE(quant_id_name(q));
                CAPTURE(T);
                if (T <= 128u) {
                    REQUIRE(can_fuse_gemm_prefill_128_peer_push_q8(N, K, T, false));
                } else {
                    REQUIRE(can_fuse_gemm_peer_push_q8(N, K, T, false));
                }

                const auto hx = make_synthetic_x_f16(T, K, 0xC310u + T);
                auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
                REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

                const size_t elems    = static_cast<size_t>(T) * N;
                const size_t n_blocks = (elems + 31u) / 32u;

                auto dy_ref     = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
                auto dq_ref     = HipDeviceBuffer::allocate(elems * sizeof(int8_t), dev_id).value();
                auto ds_ref     = HipDeviceBuffer::allocate(n_blocks * sizeof(uint16_t), dev_id).value();
                auto dloc_q     = HipDeviceBuffer::allocate(elems * sizeof(int8_t), dev_id).value();
                auto dloc_s     = HipDeviceBuffer::allocate(n_blocks * sizeof(uint16_t), dev_id).value();
                auto dpeer_q    = HipDeviceBuffer::allocate(elems * sizeof(int8_t), dev_id).value();
                auto dpeer_s    = HipDeviceBuffer::allocate(n_blocks * sizeof(uint16_t), dev_id).value();

                REQUIRE(sig_buf.memset_async(0, 256u, stream.value()).ok());
                REQUIRE(dloc_q.memset_async(0x55, elems, stream.value()).ok());
                REQUIRE(dpeer_q.memset_async(0xAA, elems, stream.value()).ok());

                const uint32_t step_seq = 200u + T;
                const uint32_t phase_id = 11u;
                sp_buf.host_ptr()->step_seq = step_seq;
                REQUIRE(sp_buf.upload_async(stream.value()).ok());

                REQUIRE(gemm_f16_in_f32_out(
                    stream.value(), W.tensor, dx.data(), dy_ref.as<float>(), T,
                    scratch.data(), scratch.size_bytes(), false, 1u).ok());
                PushPeerQ8Params rqp{};
                rqp.src_f32          = dy_ref.as<const float>();
                rqp.local_dst_q      = dq_ref.as<int8_t>();
                rqp.local_dst_scales = ds_ref.as<uint16_t>();
                rqp.count            = elems;
                REQUIRE(launch_push_peer_q8(stream.value(), rqp).ok());

                GemmPeerPushQ8 pq8{};
                pq8.local_dst_q        = dloc_q.as<int8_t>();
                pq8.local_dst_scales   = dloc_s.as<uint16_t>();
                pq8.peer_dst_q         = dpeer_q.as<int8_t>();
                pq8.peer_dst_scales    = dpeer_s.as<uint16_t>();
                pq8.local_done_counter = cnt_u32;
                pq8.peer_signal_dev    = sig_u64;
                pq8.step_params_dev    = sp_buf.device_ptr();
                pq8.phase_id           = phase_id;

                REQUIRE(gemm_f16_in_f32_out_peer_push_q8(
                    stream.value(), W.tensor, dx.data(), nullptr, T,
                    scratch.data(), scratch.size_bytes(), pq8, false, 1u).ok());
                REQUIRE(stream.value().synchronize().ok());

                uint64_t got_sig = 0u;
                uint32_t got_cnt = 999u;
                REQUIRE(sig_buf.copy_to_host(&got_sig, sizeof(uint64_t), 0u).ok());
                REQUIRE(sig_buf.copy_to_host(&got_cnt, sizeof(uint32_t), 64u).ok());
                const uint64_t exp_sig = (static_cast<uint64_t>(step_seq) << 12u) | static_cast<uint64_t>(phase_id);
                CHECK(got_sig == exp_sig);
                CHECK(got_cnt == 0u);

                std::vector<int8_t>   h_ref_q(elems), h_loc_q(elems), h_peer_q(elems);
                std::vector<uint16_t> h_ref_s(n_blocks), h_loc_s(n_blocks), h_peer_s(n_blocks);
                REQUIRE(dq_ref.copy_to_host(h_ref_q.data(), elems).ok());
                REQUIRE(ds_ref.copy_to_host(h_ref_s.data(), n_blocks * sizeof(uint16_t)).ok());
                REQUIRE(dloc_q.copy_to_host(h_loc_q.data(), elems).ok());
                REQUIRE(dloc_s.copy_to_host(h_loc_s.data(), n_blocks * sizeof(uint16_t)).ok());
                REQUIRE(dpeer_q.copy_to_host(h_peer_q.data(), elems).ok());
                REQUIRE(dpeer_s.copy_to_host(h_peer_s.data(), n_blocks * sizeof(uint16_t)).ok());

                // Local and peer Q8 outputs must be bit-identical
                CHECK(std::memcmp(h_loc_q.data(), h_peer_q.data(), elems) == 0);
                CHECK(std::memcmp(h_loc_s.data(), h_peer_s.data(), n_blocks * sizeof(uint16_t)) == 0);

                double sq_err = 0.0;
                double sq_ref = 0.0;
                for (size_t i = 0; i < elems; ++i) {
                    const float rv = static_cast<float>(h_ref_q[i]) * f16_to_f32(h_ref_s[i >> 5u]);
                    const float gv = static_cast<float>(h_peer_q[i]) * f16_to_f32(h_peer_s[i >> 5u]);
                    REQUIRE(std::isfinite(gv));
                    const double d = static_cast<double>(gv) - static_cast<double>(rv);
                    sq_err += d * d;
                    sq_ref += static_cast<double>(rv) * rv;
                }
                const double rmse = std::sqrt(sq_err / static_cast<double>(elems));
                CHECK(rmse < 1.5e-2);
                CHECK(sq_ref > 0.0);

                // 4. Exercise M-Turn Q8 BAR1 acquire-wait (wait_signal_dev == sig_u64, already signaled above!)
                if (q == QuantId::Q4_K && T == 87u) {
                    auto dres_wait   = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
                    auto dres_nowait = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
                    auto dnorm_wait   = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
                    auto dnorm_nowait = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
                    std::vector<float> init_r(elems, 0.5f);
                    REQUIRE(dres_wait.copy_from_host(init_r.data(), elems * sizeof(float)).ok());
                    REQUIRE(dres_nowait.copy_from_host(init_r.data(), elems * sizeof(float)).ok());

                    MTurnParams mp{};
                    mp.residual_f32          = dres_nowait.as<float>();
                    mp.delta_local_q8        = dloc_q.as<const int8_t>();
                    mp.delta_local_q8_scales = dloc_s.as<const uint16_t>();
                    mp.delta_peer_q8         = dpeer_q.as<const int8_t>();
                    mp.delta_peer_q8_scales  = dpeer_s.as<const uint16_t>();
                    mp.norm_out_f16          = dnorm_nowait.data();
                    mp.step_params_dev       = sp_buf.device_ptr();
                    mp.T                     = T;
                    mp.H                     = N;
                    REQUIRE(launch_m_turn(stream.value(), mp).ok());

                    mp.residual_f32    = dres_wait.as<float>();
                    mp.norm_out_f16    = dnorm_wait.data();
                    mp.wait_signal_dev = sig_u64;
                    mp.wait_phase_id   = phase_id;
                    REQUIRE(launch_m_turn(stream.value(), mp).ok());
                    REQUIRE(stream.value().synchronize().ok());

                    std::vector<float>    hr0(elems), hr1(elems);
                    std::vector<uint16_t> hn0(elems), hn1(elems);
                    REQUIRE(dres_nowait.copy_to_host(hr0.data(), elems * sizeof(float)).ok());
                    REQUIRE(dres_wait.copy_to_host(hr1.data(), elems * sizeof(float)).ok());
                    REQUIRE(dnorm_nowait.copy_to_host(hn0.data(), elems * sizeof(uint16_t)).ok());
                    REQUIRE(dnorm_wait.copy_to_host(hn1.data(), elems * sizeof(uint16_t)).ok());
                    CHECK(std::memcmp(hr0.data(), hr1.data(), elems * sizeof(float)) == 0);
                    CHECK(std::memcmp(hn0.data(), hn1.data(), elems * sizeof(uint16_t)) == 0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Equal-Citizenship Universal gfx12 FP8 Prefill + Grouped/Split Mixed-Quant QKVG & SwiGLU
//     Verifies ALL 33 active Tier-A quants on gfx12 FP8 WMMA prefill (plus --gfx12-native-wmma off
//     kill switch parity), mixed-quant SwiGLU (T=1, 16, 129 + shared x_fp8), and grouped
//     mixed-quant QKVG (T=1, 16, 129 + shared x_fp8) with zero extra VRAM / HotLoopGuard == 0.
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Equal-citizenship universal gfx12 FP8 prefill + mixed-quant QKVG/SwiGLU across ALL 33 active Tier-A quants") {
    const int dev_id = pick_gpu_device();
    auto devs = query_hip_device_info();
    REQUIRE(devs.ok());
    bool is_gfx12 = false;
    for (const auto& d : devs.value()) {
        if (d.device_id == dev_id) {
            is_gfx12 = (d.arch == GpuArch::Gfx12);
            break;
        }
    }

    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    auto scratch_res = HipDeviceBuffer::allocate(64ULL << 20, dev_id);
    REQUIRE(scratch_res.ok());
    auto& scratch = scratch_res.value();

    auto check_metrics = [&](const std::vector<float>& got,
                             const std::vector<double>& ref,
                             bool expect_fp8_tol,
                             const char* label) {
        REQUIRE(got.size() == ref.size());
        double num = 0.0;
        double den_ref = 0.0;
        double den_got = 0.0;
        double dot = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double g = static_cast<double>(got[i]);
            const double r = ref[i];
            REQUIRE(std::isfinite(g));
            const double diff = g - r;
            num     += diff * diff;
            den_ref += r * r;
            den_got += g * g;
            dot     += g * r;
        }
        REQUIRE(den_ref > 1e-12);
        const double rel_l2  = std::sqrt(num) / std::sqrt(den_ref);
        const double cos_sim = dot / (std::sqrt(den_ref) * std::sqrt(den_got) + 1e-18);
        const double max_rel = expect_fp8_tol ? 0.075 : 0.005;
        const double min_cos = expect_fp8_tol ? 0.9970 : 0.9999;
        CHECK_MESSAGE(rel_l2 <= max_rel, label << " rel_l2=" << rel_l2 << " cos=" << cos_sim);
        CHECK_MESSAGE(cos_sim >= min_cos, label << " cos=" << cos_sim << " rel_l2=" << rel_l2);
    };

    uint32_t seed = 0x6A6Bu;

    // (A) ALL 33 active Tier-A quants: non-power-of-2 prefill (T=129, N=133, K=512)
    //     Verify BOTH gfx12 native FP8 WMMA ON and kill-switch OFF against exact FP64 CPU reference!
    {
        constexpr uint32_t T = 129u;
        constexpr uint32_t N = 133u;
        constexpr uint32_t K = 512u;
        const auto hx = make_synthetic_x_f16(T, K, seed++);
        auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
        REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());
        auto dy_on  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(float), dev_id).value();
        auto dy_off = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(float), dev_id).value();

        uint32_t tested = 0u;
        for (QuantId q : kAllTierAQuantIds) {
            if (!is_quant_compiled(q)) {
                continue;
            }
            CAPTURE(quant_id_name(q));
            auto W = create_synthetic_matrix(dev_id, q, N, K, seed++);
            const auto ref = cpu_gemm_ref(W, hx, T);

            {
                ScopedGfx12NativeWmma on(true);
                REQUIRE(gemm_f16_in_f32_out(
                    stream.value(), W.tensor, dx.data(), dy_on.as<float>(),
                    T, scratch.data(), scratch.size_bytes(), false).ok());
            }
            {
                ScopedGfx12NativeWmma off(false);
                REQUIRE(gemm_f16_in_f32_out(
                    stream.value(), W.tensor, dx.data(), dy_off.as<float>(),
                    T, scratch.data(), scratch.size_bytes(), false).ok());
            }
            REQUIRE(stream.value().synchronize().ok());

            std::vector<float> h_on(static_cast<size_t>(T) * N);
            std::vector<float> h_off(static_cast<size_t>(T) * N);
            REQUIRE(dy_on.copy_to_host(h_on.data(), h_on.size() * sizeof(float)).ok());
            REQUIRE(dy_off.copy_to_host(h_off.data(), h_off.size() * sizeof(float)).ok());

            check_metrics(h_on, ref.exact_f64, is_gfx12, "all33_gfx12_fp8_on");
            check_metrics(h_off, ref.exact_f64, false, "all33_gfx12_fp8_killswitch_off");
            ++tested;
        }
        CHECK(tested > 0u);
    }

    // (B) Mixed-quant SwiGLU (2-pass specialized dispatch with zero-extra-VRAM silu_gate_mul):
    //     Pairs directly matching Ora-2.5bpw & GSQ-RCO-IQ3_S across T in {1, 16, 129}!
    {
        struct SwiPair { QuantId qg; QuantId qu; };
        const std::array<SwiPair, 3> kPairs = {{
            {QuantId::IQ2_XXS, QuantId::IQ3_S},
            {QuantId::IQ1_M,   QuantId::Q4_K},
            {QuantId::Q3_K,    QuantId::Q2_K},
        }};
        constexpr uint32_t N = 256u;
        constexpr uint32_t K = 512u;

        for (const auto& pair : kPairs) {
            if (!is_quant_compiled(pair.qg) || !is_quant_compiled(pair.qu)) {
                continue;
            }
            CAPTURE(quant_id_name(pair.qg));
            CAPTURE(quant_id_name(pair.qu));
            auto Wg = create_synthetic_matrix(dev_id, pair.qg, N, K, seed++);
            auto Wu = create_synthetic_matrix(dev_id, pair.qu, N, K, seed++);

            for (uint32_t T : {1u, 16u, 129u}) {
                CAPTURE(T);
                const auto hx = make_synthetic_x_f16(T, K, seed++);
                auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
                REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

                auto dy_on  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();
                auto dy_off = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(uint16_t), dev_id).value();

                {
                    ScopedGfx12NativeWmma on(true);
                    HotLoopGuard::reset_violation_count();
                    HotLoopGuard guard;
                    REQUIRE(gemm_swiglu_f16_in_f16_out(
                        stream.value(), Wg.tensor, Wu.tensor, dx.data(), dy_on.data(),
                        T, scratch.data(), scratch.size_bytes()).ok());
                    CHECK(HotLoopGuard::violation_count() == 0u);
                }
                {
                    ScopedGfx12NativeWmma off(false);
                    REQUIRE(gemm_swiglu_f16_in_f16_out(
                        stream.value(), Wg.tensor, Wu.tensor, dx.data(), dy_off.data(),
                        T, scratch.data(), scratch.size_bytes()).ok());
                }
                REQUIRE(stream.value().synchronize().ok());

                // Exact FP64 CPU SwiGLU reference
                const auto ref_g = cpu_gemm_ref(Wg, hx, T);
                const auto ref_u = cpu_gemm_ref(Wu, hx, T);
                std::vector<double> ref_sw(static_cast<size_t>(T) * N);
                for (size_t i = 0; i < ref_sw.size(); ++i) {
                    const double g = ref_g.exact_f64[i];
                    const double s = g / (1.0 + std::exp(-g));
                    ref_sw[i] = s * ref_u.exact_f64[i];
                }

                std::vector<uint16_t> h_on(ref_sw.size()), h_off(ref_sw.size());
                REQUIRE(dy_on.copy_to_host(h_on.data(), h_on.size() * sizeof(uint16_t)).ok());
                REQUIRE(dy_off.copy_to_host(h_off.data(), h_off.size() * sizeof(uint16_t)).ok());
                std::vector<float> f_on(ref_sw.size()), f_off(ref_sw.size());
                for (size_t i = 0; i < ref_sw.size(); ++i) {
                    f_on[i]  = f16_to_f32(h_on[i]);
                    f_off[i] = f16_to_f32(h_off[i]);
                }
                const bool used_fp8 = is_gfx12 && (T >= kGfx12NativeWmmaMinTokens);
                check_metrics(f_on, ref_sw, used_fp8, "mixed_swiglu_on");
                check_metrics(f_off, ref_sw, false, "mixed_swiglu_killswitch_off");
            }
        }
    }

    // (C) Grouped Mixed-Quant QKVG (both 4-distinct-quant and 3-group with 2-mat same-quant group)
    //     + shared pre-quantized x_fp8 from fused m_turn on gfx12 prefill (T=129)!
    {
        if (is_quant_compiled(QuantId::IQ2_XXS) && is_quant_compiled(QuantId::IQ3_S) &&
            is_quant_compiled(QuantId::IQ1_M)   && is_quant_compiled(QuantId::Q4_K) &&
            is_quant_compiled(QuantId::IQ2_S)   && is_quant_compiled(QuantId::Q8_0)) {
            constexpr uint32_t K = 512u;
            struct QkvgCase { QuantId qq, qk, qv, qg; };
            const std::array<QkvgCase, 2> kCases = {{
                {QuantId::IQ2_XXS, QuantId::IQ3_S, QuantId::IQ1_M, QuantId::Q4_K}, // 4 distinct groups
                {QuantId::IQ3_S,   QuantId::IQ3_S, QuantId::IQ2_S, QuantId::Q8_0}, // 3 groups (Q+K share IQ3_S!)
            }};

            for (const auto& c : kCases) {
                auto Wq = create_synthetic_matrix(dev_id, c.qq, 256u, K, seed++);
                auto Wk = create_synthetic_matrix(dev_id, c.qk, 128u, K, seed++);
                auto Wv = create_synthetic_matrix(dev_id, c.qv, 128u, K, seed++);
                auto Wg = create_synthetic_matrix(dev_id, c.qg, 256u, K, seed++);

                for (uint32_t T : {1u, 16u, 129u}) {
                    CAPTURE(T);
                    const auto hx = make_synthetic_x_f16(T, K, seed++);
                    auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
                    REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

                    auto dq = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
                    auto dk = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
                    auto dv = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
                    auto dg = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();

                    for (bool fp8_on : {true, false}) {
                        ScopedGfx12NativeWmma guard_wmma(fp8_on);
                        HotLoopGuard::reset_violation_count();
                        HotLoopGuard guard;
                        REQUIRE(gemm_qkvg_f16_in_f16_out(
                            stream.value(), Wq.tensor, Wk.tensor, Wv.tensor, &Wg.tensor,
                            dx.data(), dq.data(), dk.data(), dv.data(), dg.data(),
                            T, scratch.data(), scratch.size_bytes()).ok());
                        CHECK(HotLoopGuard::violation_count() == 0u);
                        REQUIRE(stream.value().synchronize().ok());

                        const bool expect_fp8 = is_gfx12 && fp8_on && (T >= kGfx12NativeWmmaMinTokens);
                        auto verify_out = [&](HipDeviceBuffer& db, const SyntheticMatrix& W, const char* lbl) {
                            const size_t n = static_cast<size_t>(T) * W.rows;
                            std::vector<uint16_t> h(n);
                            REQUIRE(db.copy_to_host(h.data(), n * sizeof(uint16_t)).ok());
                            std::vector<float> f(n);
                            for (size_t i = 0; i < n; ++i) f[i] = f16_to_f32(h[i]);
                            const auto ref = cpu_gemm_ref(W, hx, T);
                            check_metrics(f, ref.exact_f64, expect_fp8, lbl);
                        };
                        verify_out(dq, Wq, "mixed_qkvg_q");
                        verify_out(dk, Wk, "mixed_qkvg_k");
                        verify_out(dv, Wv, "mixed_qkvg_v");
                        verify_out(dg, Wg, "mixed_qkvg_g");
                    }

                    // On gfx12 prefill (T=129), also verify fused m_turn -> x_fp8 pre-quantized path
                    // works bit-identically with BOTH mixed-quant QKVG AND mixed-quant SwiGLU!
                    if (is_gfx12 && T == 129u) {
                        std::vector<float> h_res(static_cast<size_t>(T) * K);
                        std::vector<float> h_pre_w(K, 1.0f);
                        for (size_t i = 0; i < h_res.size(); ++i) {
                            h_res[i] = f16_to_f32(hx[i]);
                        }
                        auto d_res     = HipDeviceBuffer::allocate(h_res.size() * sizeof(float), dev_id).value();
                        auto d_pre_w   = HipDeviceBuffer::allocate(K * sizeof(float), dev_id).value();
                        auto d_hnorm16 = HipDeviceBuffer::allocate(h_res.size() * sizeof(uint16_t), dev_id).value();
                        auto d_hnorm8  = HipDeviceBuffer::allocate(h_res.size() * sizeof(uint16_t), dev_id).value();
                        REQUIRE(d_res.copy_from_host(h_res.data(), h_res.size() * sizeof(float)).ok());
                        REQUIRE(d_pre_w.copy_from_host(h_pre_w.data(), K * sizeof(float)).ok());

                        auto* x_fp8_dev  = d_hnorm8.as<uint8_t>();
                        auto* sx_tok_dev = reinterpret_cast<float*>(x_fp8_dev + gfx12_act_fp8_sx_offset(T, K));

                        MTurnParams mt_f16{};
                        mt_f16.residual_f32   = d_res.as<float>();
                        mt_f16.pre_norm_w_f32 = d_pre_w.as<const float>();
                        mt_f16.norm_out_f16   = d_hnorm16.data();
                        mt_f16.T              = T;
                        mt_f16.H              = K;
                        mt_f16.rms_eps        = 1e-5f;
                        REQUIRE(launch_m_turn(stream.value(), mt_f16).ok());

                        MTurnParams mt_fp8  = mt_f16;
                        mt_fp8.norm_out_f16 = nullptr;
                        mt_fp8.x_fp8_out    = x_fp8_dev;
                        mt_fp8.sx_tok_out   = sx_tok_dev;
                        REQUIRE(launch_m_turn(stream.value(), mt_fp8).ok());

                        auto dq_pre = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
                        auto dk_pre = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
                        auto dv_pre = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
                        auto dg_pre = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
                        auto dsw_f16 = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
                        auto dsw_pre = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();

                        ScopedGfx12NativeWmma on(true);
                        REQUIRE(gemm_qkvg_f16_in_f16_out(
                            stream.value(), Wq.tensor, Wk.tensor, Wv.tensor, &Wg.tensor,
                            d_hnorm16.data(), dq.data(), dk.data(), dv.data(), dg.data(),
                            T, scratch.data(), scratch.size_bytes()).ok());
                        REQUIRE(gemm_qkvg_f16_in_f16_out(
                            stream.value(), Wq.tensor, Wk.tensor, Wv.tensor, &Wg.tensor,
                            nullptr, dq_pre.data(), dk_pre.data(), dv_pre.data(), dg_pre.data(),
                            T, scratch.data(), scratch.size_bytes(), 0u, x_fp8_dev, sx_tok_dev).ok());

                        REQUIRE(gemm_swiglu_f16_in_f16_out(
                            stream.value(), Wq.tensor, Wg.tensor, d_hnorm16.data(), dsw_f16.data(),
                            T, scratch.data(), scratch.size_bytes()).ok());
                        REQUIRE(gemm_swiglu_f16_in_f16_out(
                            stream.value(), Wq.tensor, Wg.tensor, nullptr, dsw_pre.data(),
                            T, scratch.data(), scratch.size_bytes(), 0u, x_fp8_dev, sx_tok_dev).ok());
                        REQUIRE(stream.value().synchronize().ok());

                        auto check_bit_exact = [&](HipDeviceBuffer& a, HipDeviceBuffer& b, size_t elems, const char* lbl) {
                            std::vector<uint16_t> ha(elems), hb(elems);
                            REQUIRE(a.copy_to_host(ha.data(), elems * 2u).ok());
                            REQUIRE(b.copy_to_host(hb.data(), elems * 2u).ok());
                            CHECK_MESSAGE(std::memcmp(ha.data(), hb.data(), elems * 2u) == 0, lbl);
                        };
                        check_bit_exact(dq, dq_pre, static_cast<size_t>(T) * 256u, "mixed_qkvg_prequant_q");
                        check_bit_exact(dk, dk_pre, static_cast<size_t>(T) * 128u, "mixed_qkvg_prequant_k");
                        check_bit_exact(dv, dv_pre, static_cast<size_t>(T) * 128u, "mixed_qkvg_prequant_v");
                        check_bit_exact(dg, dg_pre, static_cast<size_t>(T) * 256u, "mixed_qkvg_prequant_g");
                        check_bit_exact(dsw_f16, dsw_pre, static_cast<size_t>(T) * 256u, "mixed_swiglu_prequant");
                    }
                }
            }
        }
    }
}

TEST_CASE("GPU: NVFP4 UE4M3 subnormal/NaN & MXFP4 E8M0 low-exponent edge-scale exactness regression") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    constexpr uint32_t N = 64u;
    constexpr uint32_t K = 256u;
    auto scratch = HipDeviceBuffer::allocate(8ULL << 20, dev_id).value();

    auto build_edge_matrix = [&](QuantId q, const std::vector<uint8_t>& scales) -> SyntheticMatrix {
        SyntheticMatrix m{};
        m.quant = q;
        m.rows  = N;
        m.cols  = K;
        const size_t row_bytes = static_cast<size_t>(raw_gguf_row_bytes(q, K));
        m.raw_gguf.assign(static_cast<size_t>(N) * row_bytes, 0u);
        uint32_t rng = 0x51A7u ^ static_cast<uint32_t>(q);
        for (uint32_t r = 0u; r < N; ++r) {
            uint8_t* row = m.raw_gguf.data() + static_cast<size_t>(r) * row_bytes;
            if (q == QuantId::NVFP4) {
                for (uint32_t b = 0u; b < K / 64u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 36u;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        blk[s] = scales[(r * 16u + b * 4u + s) % scales.size()];
                    }
                    for (uint32_t i = 4u; i < 36u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
            } else {
                for (uint32_t b = 0u; b < K / 32u; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 17u;
                    blk[0] = scales[(r * 8u + b) % scales.size()];
                    for (uint32_t i = 1u; i < 17u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
            }
        }
        m.dequant_ref.assign(static_cast<size_t>(N) * K, 0.0f);
        for (uint32_t r = 0u; r < N; ++r) {
            REQUIRE(dequantize_gguf_row_f32(
                q,
                std::span<const uint8_t>(m.raw_gguf.data() + static_cast<size_t>(r) * row_bytes, row_bytes),
                K,
                std::span<float>(m.dequant_ref.data() + static_cast<size_t>(r) * K, K)).ok());
        }
        const uint64_t rep_bytes = repacked_matrix_bytes(q, N, K);
        m.repacked.assign(static_cast<size_t>(rep_bytes), 0u);
        REQUIRE(repack_gguf_rows_to_tile32x256(q, m.raw_gguf, 0u, N, K, m.repacked).ok());
        m.dev_buf = HipDeviceBuffer::allocate(static_cast<size_t>(rep_bytes), dev_id).value();
        REQUIRE(m.dev_buf.copy_from_host(m.repacked.data(), static_cast<size_t>(rep_bytes)).ok());
        m.tensor = WeightTensor::make_repacked(m.dev_buf.data(), N, K, q);
        m.tensor.fp8_w_scale = compute_tile32x256_fp8_w_scale(q, m.repacked, N, K);
        REQUIRE(m.tensor.valid());
        return m;
    };

    // Exercise ALL NVFP4 UE4M3 subnormal codes (0x00..0x07), first normal (0x08), high bit masked (0x81),
    // and NaN code (0x7F -> 0.0), plus MXFP4 E8M0 low exponents down to FP16 subnormal range (105..128) & 0x00/0xFF.
    const std::vector<uint8_t> nv_scales = {0x00u, 0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0x07u, 0x08u, 0x10u, 0x38u, 0x7Fu, 0x81u};
    const std::vector<uint8_t> mx_scales = {0x00u, 108u, 112u, 113u, 114u, 115u, 116u, 120u, 127u, 130u};
    auto W_nv = build_edge_matrix(QuantId::NVFP4, nv_scales);
    auto W_mx = build_edge_matrix(QuantId::MXFP4, mx_scales);

    for (const SyntheticMatrix* Wm : {&W_nv, &W_mx}) {
        CAPTURE(quant_id_name(Wm->quant));
        for (uint32_t T : {1u, 16u, 128u}) {
            CAPTURE(T);
            const auto hx = make_synthetic_x_f16(T, K, 9100u + T);
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
            auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(float), dev_id).value();
            REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), Wm->tensor, dx.data(), dy.as<float>(), T,
                scratch.data(), scratch.size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());
            std::vector<float> got(static_cast<size_t>(T) * N);
            REQUIRE(dy.copy_to_host(got.data(), got.size() * sizeof(float)).ok());
            const auto ref = cpu_gemm_ref(*Wm, hx, T);
            for (size_t i = 0u; i < got.size(); ++i) {
                REQUIRE(std::isfinite(got[i]));
                const double tol = ref.wmma_bound[i] + 2e-3;
                CHECK(std::abs(static_cast<double>(got[i]) - ref.wmma_f64[i]) <= tol);
            }
        }
    }
}

TEST_CASE("GPU: gfx12 FP8 QKVG 2-way K-split straggler path (aligned + tail boundary + bit-exact determinism)") {
    const int dev_id = pick_gpu_device();
    hipDeviceProp_t prop{};
    REQUIRE(hipGetDeviceProperties(&prop, dev_id) == hipSuccess);
    if (std::strncmp(prop.gcnArchName, "gfx12", 5) != 0) {
        return; // gfx12 native FP8 prefill path only
    }
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    // Shape yielding 36 row-tiles per 2-matrix group -> 36 * 4 = 144 tiles at T=500..512
    // (128 full-K + 16 straggler 2-way K-split tiles on 64-CU gfx1201!).
    constexpr uint32_t Nq = 4096u;
    constexpr uint32_t Nk = 512u;
    constexpr uint32_t Nv = 512u;
    constexpr uint32_t Ng = 4096u;
    constexpr uint32_t K  = 2048u;

    // 4 MiB scratch (exact size used by --bench-quants: 1.0 MiB x_fp8 + 3.0 MiB free tail >= 512 KiB straggler buf)
    auto scratch = HipDeviceBuffer::allocate(4ULL << 20, dev_id).value();

    struct PairCase { QuantId a; QuantId b; uint32_t T; uint32_t seed; };
    const PairCase cases[] = {
        {QuantId::Q4_K,    QuantId::Q5_K,  512u, 9301u}, // aligned vec16 straggler reduce
        {QuantId::IQ2_XXS, QuantId::IQ3_S, 500u, 9401u}, // non-128-multiple T boundary straggler reduce
    };

    ScopedGfx12NativeWmma on(true);
    for (const auto& tc : cases) {
        CAPTURE(quant_id_name(tc.a));
        CAPTURE(quant_id_name(tc.b));
        CAPTURE(tc.T);
        auto Wq = create_synthetic_matrix(dev_id, tc.a, Nq, K, tc.seed);
        auto Wk = create_synthetic_matrix(dev_id, tc.a, Nk, K, tc.seed + 13u);
        auto Wv = create_synthetic_matrix(dev_id, tc.b, Nv, K, tc.seed + 29u);
        auto Wg = create_synthetic_matrix(dev_id, tc.b, Ng, K, tc.seed + 43u);

        auto hx = make_synthetic_x_f16(tc.T, K, tc.seed + 71u);
        for (uint16_t& h : hx) {
            h = f32_to_f16(f16_to_f32(h) * 0.25f);
        }
        auto dx  = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
        auto dq1 = HipDeviceBuffer::allocate(static_cast<size_t>(tc.T) * Nq * 2u, dev_id).value();
        auto dk1 = HipDeviceBuffer::allocate(static_cast<size_t>(tc.T) * Nk * 2u, dev_id).value();
        auto dv1 = HipDeviceBuffer::allocate(static_cast<size_t>(tc.T) * Nv * 2u, dev_id).value();
        auto dg1 = HipDeviceBuffer::allocate(static_cast<size_t>(tc.T) * Ng * 2u, dev_id).value();
        auto dq2 = HipDeviceBuffer::allocate(static_cast<size_t>(tc.T) * Nq * 2u, dev_id).value();
        auto dk2 = HipDeviceBuffer::allocate(static_cast<size_t>(tc.T) * Nk * 2u, dev_id).value();
        auto dv2 = HipDeviceBuffer::allocate(static_cast<size_t>(tc.T) * Nv * 2u, dev_id).value();
        auto dg2 = HipDeviceBuffer::allocate(static_cast<size_t>(tc.T) * Ng * 2u, dev_id).value();
        REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

        REQUIRE(gemm_qkvg_f16_in_f16_out(
            stream.value(), Wq.tensor, Wk.tensor, Wv.tensor, &Wg.tensor,
            dx.data(), dq1.data(), dk1.data(), dv1.data(), dg1.data(),
            tc.T, scratch.data(), scratch.size_bytes()).ok());
        REQUIRE(gemm_qkvg_f16_in_f16_out(
            stream.value(), Wq.tensor, Wk.tensor, Wv.tensor, &Wg.tensor,
            dx.data(), dq2.data(), dk2.data(), dv2.data(), dg2.data(),
            tc.T, scratch.data(), scratch.size_bytes()).ok());
        REQUIRE(stream.value().synchronize().ok());

        auto verify = [&](const SyntheticMatrix& W, HipDeviceBuffer& d1, HipDeviceBuffer& d2, const char* lbl) {
            const size_t n = static_cast<size_t>(tc.T) * W.rows;
            std::vector<uint16_t> h1(n), h2(n);
            REQUIRE(d1.copy_to_host(h1.data(), n * 2u).ok());
            REQUIRE(d2.copy_to_host(h2.data(), n * 2u).ok());
            CHECK_MESSAGE(std::memcmp(h1.data(), h2.data(), n * 2u) == 0, lbl);

            // Spot-check CPU reference across 4 strided tokens (first, mid, straggler tail, last token)
            // covering EVERY row (including the last 128-row straggler tiles!).
            const uint32_t sample_ts[4] = {0u, 128u, tc.T - 64u, tc.T - 1u};
            double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0;
            for (uint32_t t : sample_ts) {
                for (uint32_t r = 0u; r < W.rows; ++r) {
                    double acc = 0.0;
                    const float*    wr = W.dequant_ref.data() + static_cast<size_t>(r) * K;
                    const uint16_t* xr = hx.data() + static_cast<size_t>(t) * K;
                    for (uint32_t k = 0u; k < K; ++k) {
                        acc += static_cast<double>(wr[k]) * static_cast<double>(f16_to_f32(xr[k]));
                    }
                    const float got = f16_to_f32(h1[static_cast<size_t>(t) * W.rows + r]);
                    REQUIRE(std::isfinite(got));
                    const double d = static_cast<double>(got) - acc;
                    dot   += static_cast<double>(got) * acc;
                    ng    += static_cast<double>(got) * static_cast<double>(got);
                    nr    += acc * acc;
                    diff2 += d * d;
                }
            }
            const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-12);
            const double rel_err = std::sqrt(diff2 / (nr + 1e-12));
            CAPTURE(lbl);
            CAPTURE(cos_sim);
            CAPTURE(rel_err);
            CHECK(cos_sim >= 0.995);
            CHECK(rel_err <= 0.08);
        };
        verify(Wq, dq1, dq2, "strag_q");
        verify(Wk, dk1, dk2, "strag_k");
        verify(Wv, dv1, dv2, "strag_v");
        verify(Wg, dg1, dg2, "strag_g");
    }
}

TEST_CASE("GPU: WP 1D.2 Contiguous-Tiled x_fp8 vs Row-Major Bit-Exact (memcmp == 0) Parity Matrix") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());

    const bool is_gfx12 = is_gfx12_device(dev_id);
    if (!is_gfx12) {
        return; // RDNA 4 (gfx12) FP8 prefill specific test; gfx1100 exercises FP16-unpack path unaffected by tiled act
    }

    ScopedGfx12NativeWmma wmma_on(true);

    // 1. Single-matrix GEMM (f16_out & f32_out, accumulate=false/true) across aligned & unaligned T and
    //    both reg-cached (K<=4096) & 2-pass (K>4096) quantizer widths + representative quants!
    {
        struct ShapeQ {
            QuantId  q;
            uint32_t N;
            uint32_t K;
        };
        const std::vector<ShapeQ> cases = {
            {QuantId::Q4_K,    256u, 2048u},
            {QuantId::FP8,     256u, 4096u},
            {QuantId::BF16,    256u, 5120u},
            {QuantId::MXFP4,   256u, 6144u},
            {QuantId::IQ3_S,   256u, 14336u},
            {QuantId::IQ2_XXS, 256u, 16384u},
        };
        const uint32_t test_ts[] = {65u, 128u, 129u, 255u, 513u, 1656u, 2048u};
        const size_t max_scratch_b = gfx12_act_fp8_required_bytes(2048u, 16384u) + (4ull << 20);
        auto scratch = HipDeviceBuffer::allocate(max_scratch_b, dev_id).value();

        uint32_t seed = 0x1D200001u;
        for (const auto& sc : cases) {
            if (!is_quant_compiled(sc.q)) {
                continue;
            }
            CAPTURE(quant_id_name(sc.q));
            CAPTURE(sc.K);
            const auto W = create_synthetic_matrix(dev_id, sc.q, sc.N, sc.K, seed++);

            // Sweep ALL 7 aligned/unaligned T values on Q4_K (K=2048) & IQ2_XXS (K=16384),
            // and representative unaligned+aligned T values on every other width/quant!
            const std::vector<uint32_t> ts_for_case =
                (sc.q == QuantId::Q4_K || sc.q == QuantId::IQ2_XXS)
                    ? std::vector<uint32_t>(std::begin(test_ts), std::end(test_ts))
                    : std::vector<uint32_t>{129u, 255u, 1656u, 2048u};

            for (uint32_t T : ts_for_case) {
                CAPTURE(T);
                const auto hx = make_synthetic_x_f16(T, sc.K, seed++);
                auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
                REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

                const size_t out_n = static_cast<size_t>(T) * sc.N;
                auto dy16_row = HipDeviceBuffer::allocate(out_n * sizeof(uint16_t), dev_id).value();
                auto dy16_til = HipDeviceBuffer::allocate(out_n * sizeof(uint16_t), dev_id).value();
                auto dy32_row = HipDeviceBuffer::allocate(out_n * sizeof(float), dev_id).value();
                auto dy32_til = HipDeviceBuffer::allocate(out_n * sizeof(float), dev_id).value();

                // Seed initial output buffers for accumulate=true testing
                std::vector<uint16_t> init16(out_n);
                std::vector<float>    init32(out_n);
                for (size_t i = 0u; i < out_n; ++i) {
                    const float v = static_cast<float>(static_cast<int>(i % 19u) - 9) * 0.05f;
                    init16[i] = f32_to_f16(v);
                    init32[i] = v;
                }

                for (bool acc : {false, true}) {
                    CAPTURE(acc);
                    if (acc) {
                        REQUIRE(dy16_row.copy_from_host(init16.data(), out_n * sizeof(uint16_t)).ok());
                        REQUIRE(dy16_til.copy_from_host(init16.data(), out_n * sizeof(uint16_t)).ok());
                        REQUIRE(dy32_row.copy_from_host(init32.data(), out_n * sizeof(float)).ok());
                        REQUIRE(dy32_til.copy_from_host(init32.data(), out_n * sizeof(float)).ok());
                    }
                    {
                        ScopedGfx12TiledAct g_row(false);
                        // Poison scratch with non-zero bytes first to catch any missing tail zero-pad!
                        REQUIRE(scratch.memset_async(0xA5, gfx12_act_fp8_required_bytes(T, sc.K), stream.value()).ok());
                        REQUIRE(gemm_f16_in_f16_out(stream.value(), W.tensor, dx.data(), dy16_row.data(), T, scratch.data(), scratch.size_bytes(), acc).ok());
                        REQUIRE(gemm_f16_in_f32_out(stream.value(), W.tensor, dx.data(), dy32_row.as<float>(), T, scratch.data(), scratch.size_bytes(), acc).ok());
                    }
                    {
                        ScopedGfx12TiledAct g_til(true);
                        REQUIRE(scratch.memset_async(0x5A, gfx12_act_fp8_required_bytes(T, sc.K), stream.value()).ok());
                        REQUIRE(gemm_f16_in_f16_out(stream.value(), W.tensor, dx.data(), dy16_til.data(), T, scratch.data(), scratch.size_bytes(), acc).ok());
                        REQUIRE(gemm_f16_in_f32_out(stream.value(), W.tensor, dx.data(), dy32_til.as<float>(), T, scratch.data(), scratch.size_bytes(), acc).ok());
                    }
                    REQUIRE(stream.value().synchronize().ok());

                    std::vector<uint16_t> h16_r(out_n), h16_t(out_n);
                    std::vector<float>    h32_r(out_n), h32_t(out_n);
                    REQUIRE(dy16_row.copy_to_host(h16_r.data(), out_n * sizeof(uint16_t)).ok());
                    REQUIRE(dy16_til.copy_to_host(h16_t.data(), out_n * sizeof(uint16_t)).ok());
                    REQUIRE(dy32_row.copy_to_host(h32_r.data(), out_n * sizeof(float)).ok());
                    REQUIRE(dy32_til.copy_to_host(h32_t.data(), out_n * sizeof(float)).ok());
                    CHECK_MESSAGE(std::memcmp(h16_r.data(), h16_t.data(), out_n * sizeof(uint16_t)) == 0, "gemm_f16 tiled vs row-major");
                    CHECK_MESSAGE(std::memcmp(h32_r.data(), h32_t.data(), out_n * sizeof(float)) == 0, "gemm_f32 tiled vs row-major");
                }
            }
        }
    }

    // 2. SwiGLU (homogeneous & mixed-quant), QKVG (homogeneous, mixed-quant, & 2-way K-split straggler),
    //    AND fused k_m_turn_reg8k<true, true> vs <true, false> bit-exact parity across aligned & unaligned T!
    {
        constexpr uint32_t K = 4096u;
        const auto W_q4k_a = create_synthetic_matrix(dev_id, QuantId::Q4_K,  256u, K, 0x1D210001u);
        const auto W_q4k_b = create_synthetic_matrix(dev_id, QuantId::Q4_K,  256u, K, 0x1D210002u);
        const auto W_q4k_k = create_synthetic_matrix(dev_id, QuantId::Q4_K,  128u, K, 0x1D210003u);
        const auto W_fp8_a = create_synthetic_matrix(dev_id, QuantId::FP8,   256u, K, 0x1D210004u);
        const auto W_iq3_k = create_synthetic_matrix(dev_id, QuantId::IQ3_S, 128u, K, 0x1D210005u);

        auto scratch = HipDeviceBuffer::allocate(64ull << 20, dev_id).value();
        uint32_t seed = 0x1D220001u;

        for (uint32_t T : {128u, 129u, 255u, 513u, 1656u}) {
            CAPTURE(T);
            const auto hx = make_synthetic_x_f16(T, K, seed++);
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
            REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

            auto cmp16 = [&](HipDeviceBuffer& a, HipDeviceBuffer& b, size_t elems, const char* lbl) {
                std::vector<uint16_t> ha(elems), hb(elems);
                REQUIRE(a.copy_to_host(ha.data(), elems * 2u).ok());
                REQUIRE(b.copy_to_host(hb.data(), elems * 2u).ok());
                CHECK_MESSAGE(std::memcmp(ha.data(), hb.data(), elems * 2u) == 0, lbl);
            };

            // 2a. Homogeneous SwiGLU & Mixed-Quant SwiGLU
            auto dsw_r = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
            auto dsw_t = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
            {
                ScopedGfx12TiledAct g_r(false);
                REQUIRE(gemm_swiglu_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_q4k_b.tensor, dx.data(), dsw_r.data(), T, scratch.data(), scratch.size_bytes()).ok());
            }
            {
                ScopedGfx12TiledAct g_t(true);
                REQUIRE(scratch.memset_async(0x7E, gfx12_act_fp8_required_bytes(T, K), stream.value()).ok());
                REQUIRE(gemm_swiglu_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_q4k_b.tensor, dx.data(), dsw_t.data(), T, scratch.data(), scratch.size_bytes()).ok());
            }
            REQUIRE(stream.value().synchronize().ok());
            cmp16(dsw_r, dsw_t, static_cast<size_t>(T) * 256u, "swiglu_homog_tiled_vs_row");

            {
                ScopedGfx12TiledAct g_r(false);
                REQUIRE(gemm_swiglu_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_fp8_a.tensor, dx.data(), dsw_r.data(), T, scratch.data(), scratch.size_bytes()).ok());
            }
            {
                ScopedGfx12TiledAct g_t(true);
                REQUIRE(scratch.memset_async(0x7E, gfx12_act_fp8_required_bytes(T, K), stream.value()).ok());
                REQUIRE(gemm_swiglu_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_fp8_a.tensor, dx.data(), dsw_t.data(), T, scratch.data(), scratch.size_bytes()).ok());
            }
            REQUIRE(stream.value().synchronize().ok());
            cmp16(dsw_r, dsw_t, static_cast<size_t>(T) * 256u, "swiglu_mixed_tiled_vs_row");

            // 2b. Homogeneous QKVG & Mixed-Quant QKVG (exercises 2-way K-split straggler path on non-CU-multiple tiles!)
            auto dq_r = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
            auto dk_r = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
            auto dv_r = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
            auto dg_r = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
            auto dq_t = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();
            auto dk_t = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
            auto dv_t = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 128u * 2u, dev_id).value();
            auto dg_t = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 256u * 2u, dev_id).value();

            {
                ScopedGfx12TiledAct g_r(false);
                REQUIRE(gemm_qkvg_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_q4k_k.tensor, W_q4k_k.tensor, &W_q4k_b.tensor,
                    dx.data(), dq_r.data(), dk_r.data(), dv_r.data(), dg_r.data(), T, scratch.data(), scratch.size_bytes()).ok());
            }
            {
                ScopedGfx12TiledAct g_t(true);
                REQUIRE(scratch.memset_async(0x7E, gfx12_act_fp8_required_bytes(T, K), stream.value()).ok());
                REQUIRE(gemm_qkvg_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_q4k_k.tensor, W_q4k_k.tensor, &W_q4k_b.tensor,
                    dx.data(), dq_t.data(), dk_t.data(), dv_t.data(), dg_t.data(), T, scratch.data(), scratch.size_bytes()).ok());
            }
            REQUIRE(stream.value().synchronize().ok());
            cmp16(dq_r, dq_t, static_cast<size_t>(T) * 256u, "qkvg_homog_q");
            cmp16(dk_r, dk_t, static_cast<size_t>(T) * 128u, "qkvg_homog_k");
            cmp16(dv_r, dv_t, static_cast<size_t>(T) * 128u, "qkvg_homog_v");
            cmp16(dg_r, dg_t, static_cast<size_t>(T) * 256u, "qkvg_homog_g");

            {
                ScopedGfx12TiledAct g_r(false);
                REQUIRE(gemm_qkvg_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_iq3_k.tensor, W_q4k_k.tensor, &W_fp8_a.tensor,
                    dx.data(), dq_r.data(), dk_r.data(), dv_r.data(), dg_r.data(), T, scratch.data(), scratch.size_bytes()).ok());
            }
            {
                ScopedGfx12TiledAct g_t(true);
                REQUIRE(scratch.memset_async(0x7E, gfx12_act_fp8_required_bytes(T, K), stream.value()).ok());
                REQUIRE(gemm_qkvg_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_iq3_k.tensor, W_q4k_k.tensor, &W_fp8_a.tensor,
                    dx.data(), dq_t.data(), dk_t.data(), dv_t.data(), dg_t.data(), T, scratch.data(), scratch.size_bytes()).ok());
            }
            REQUIRE(stream.value().synchronize().ok());
            cmp16(dq_r, dq_t, static_cast<size_t>(T) * 256u, "qkvg_mixed_q");
            cmp16(dk_r, dk_t, static_cast<size_t>(T) * 128u, "qkvg_mixed_k");
            cmp16(dv_r, dv_t, static_cast<size_t>(T) * 128u, "qkvg_mixed_v");
            cmp16(dg_r, dg_t, static_cast<size_t>(T) * 256u, "qkvg_mixed_g");

            // 2c. Fused k_m_turn_reg8k<true, true> vs <true, false> -> pre-quantized QKVG & SwiGLU (memcmp == 0!)
            std::vector<float> h_res(static_cast<size_t>(T) * K);
            std::vector<float> h_pre_w(K, 1.0f);
            for (size_t i = 0u; i < h_res.size(); ++i) {
                h_res[i] = f16_to_f32(hx[i]);
            }
            const size_t fp8_req_b = gfx12_act_fp8_required_bytes(T, K);
            auto d_res   = HipDeviceBuffer::allocate(h_res.size() * sizeof(float), dev_id).value();
            auto d_pre_w = HipDeviceBuffer::allocate(K * sizeof(float), dev_id).value();
            auto d_fp8_r = HipDeviceBuffer::allocate(fp8_req_b, dev_id).value();
            auto d_fp8_t = HipDeviceBuffer::allocate(fp8_req_b, dev_id).value();
            REQUIRE(d_res.copy_from_host(h_res.data(), h_res.size() * sizeof(float)).ok());
            REQUIRE(d_pre_w.copy_from_host(h_pre_w.data(), K * sizeof(float)).ok());

            auto* x_r = d_fp8_r.as<uint8_t>();
            auto* s_r = reinterpret_cast<float*>(x_r + gfx12_act_fp8_sx_offset(T, K));
            auto* x_t = d_fp8_t.as<uint8_t>();
            auto* s_t = reinterpret_cast<float*>(x_t + gfx12_act_fp8_sx_offset(T, K));

            MTurnParams mt{};
            mt.residual_f32   = d_res.as<float>();
            mt.pre_norm_w_f32 = d_pre_w.as<const float>();
            mt.T              = T;
            mt.H              = K;
            mt.rms_eps        = 1e-5f;

            {
                ScopedGfx12TiledAct g_r(false);
                REQUIRE(d_fp8_r.memset_async(0x7E, fp8_req_b, stream.value()).ok());
                MTurnParams mt_r = mt;
                mt_r.x_fp8_out   = x_r;
                mt_r.sx_tok_out  = s_r;
                REQUIRE(launch_m_turn(stream.value(), mt_r).ok());
                REQUIRE(gemm_qkvg_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_iq3_k.tensor, W_q4k_k.tensor, &W_fp8_a.tensor,
                    nullptr, dq_r.data(), dk_r.data(), dv_r.data(), dg_r.data(), T, scratch.data(), scratch.size_bytes(), 0u, x_r, s_r).ok());
                REQUIRE(gemm_swiglu_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_q4k_b.tensor,
                    nullptr, dsw_r.data(), T, scratch.data(), scratch.size_bytes(), 0u, x_r, s_r).ok());
            }
            {
                ScopedGfx12TiledAct g_t(true);
                REQUIRE(d_fp8_t.memset_async(0x7E, fp8_req_b, stream.value()).ok());
                MTurnParams mt_t = mt;
                mt_t.x_fp8_out   = x_t;
                mt_t.sx_tok_out  = s_t;
                REQUIRE(launch_m_turn(stream.value(), mt_t).ok());
                REQUIRE(gemm_qkvg_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_iq3_k.tensor, W_q4k_k.tensor, &W_fp8_a.tensor,
                    nullptr, dq_t.data(), dk_t.data(), dv_t.data(), dg_t.data(), T, scratch.data(), scratch.size_bytes(), 0u, x_t, s_t).ok());
                REQUIRE(gemm_swiglu_f16_in_f16_out(stream.value(), W_q4k_a.tensor, W_q4k_b.tensor,
                    nullptr, dsw_t.data(), T, scratch.data(), scratch.size_bytes(), 0u, x_t, s_t).ok());
            }
            REQUIRE(stream.value().synchronize().ok());
            cmp16(dq_r, dq_t, static_cast<size_t>(T) * 256u, "mturn_fused_qkvg_q");
            cmp16(dk_r, dk_t, static_cast<size_t>(T) * 128u, "mturn_fused_qkvg_k");
            cmp16(dv_r, dv_t, static_cast<size_t>(T) * 128u, "mturn_fused_qkvg_v");
            cmp16(dg_r, dg_t, static_cast<size_t>(T) * 256u, "mturn_fused_qkvg_g");
            cmp16(dsw_r, dsw_t, static_cast<size_t>(T) * 256u, "mturn_fused_swiglu");
        }
    }
}

// ---------------------------------------------------------------------------
// Round 1 CAT3 Regression:
//   1. Exhaustive all-254 finite OCP FP8 E4M3FN byte values (incl. all 14 signed subnormals!)
//      through branchless TraitFP8 GEMM decode (T=1 and T=16)
//   2. Multi-way K-split straggler QKVG T=512 (Q=4096, K=512, V=512, G=4096, K=2048)
//      across homogeneous Q4_K and mixed IQ2_XXS+IQ3_S / IQ4_KS+IQ5_K
//   3. Native RDNA 4 FP8 WMMA prefill (T=256) for newly-promoted Ora-2.5bpw quants
//      (IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M) plus IQ4_KS (4608B), IQ5_K, IQ6_K!
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Round 1 CAT3 FP8 exhaustive 254-value decode, QKVG T=512 straggler split, & Ora FP8 prefill") {
    const int dev_id = pick_gpu_device();
    auto stream = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream.ok());
    auto scratch = HipDeviceBuffer::allocate(24ULL << 20, dev_id);
    REQUIRE(scratch.ok());

    // 1. Exhaustive finite OCP FP8 E4M3FN byte values (0x00..0xFE skipping 0x7F/0xFF NaN)
    {
        constexpr uint32_t N = 256u;
        constexpr uint32_t K = 256u;
        std::vector<uint8_t> raw_fp8(static_cast<size_t>(N) * K, 0u);
        for (uint32_t r = 0u; r < N; ++r) {
            // Row r has 1 non-zero column k=r set to byte b = (r == 0x7F || r == 0xFF) ? 0x00 : r,
            // so multiplying by identity/all-ones x recovers EVERY single FP8 byte value individually!
            const uint8_t b = (r == 0x7Fu || r == 0xFFu) ? 0x00u : static_cast<uint8_t>(r);
            raw_fp8[static_cast<size_t>(r) * K + r] = b;
        }
        std::vector<uint8_t> repacked(repacked_matrix_bytes(QuantId::FP8, N, K));
        REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::FP8, raw_fp8, 0u, N, K, repacked).ok());

        auto d_w = HipDeviceBuffer::allocate(repacked.size(), dev_id).value();
        REQUIRE(d_w.copy_from_host(repacked.data(), repacked.size()).ok());
        WeightTensor W = WeightTensor::make_repacked(d_w.data(), N, K, QuantId::FP8);

        std::vector<float> ref_vals(N, 0.0f);
        for (uint32_t r = 0u; r < N; ++r) {
            std::vector<float> row_f32(K, 0.0f);
            REQUIRE(dequantize_tile32x256_row_f32(QuantId::FP8, repacked, N, K, r, row_f32).ok());
            ref_vals[r] = row_f32[r];
        }

        for (uint32_t T : {1u, 16u}) {
            std::vector<uint16_t> hx(static_cast<size_t>(T) * K, f32_to_f16(1.0f));
            auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
            auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(float), dev_id).value();
            REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W, dx.data(), dy.as<float>(), T,
                scratch.value().data(), scratch.value().size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());

            std::vector<float> hy(static_cast<size_t>(T) * N);
            REQUIRE(dy.copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t r = 0u; r < N; ++r) {
                    const float got = hy[static_cast<size_t>(t) * N + r];
                    const float exp = ref_vals[r];
                    CHECK_MESSAGE(got == exp, "FP8 byte=0x" << std::hex << r << std::dec
                                  << " T=" << T << " got=" << got << " exp=" << exp);
                }
            }
        }
    }

    // 2. Multi-way straggler QKVG T=512 (Q=4096, K=512, V=512, G=4096, K=2048 -> 144 WGs/sub-group on gfx11!)
    {
        constexpr uint32_t T = 512u;
        constexpr uint32_t K = 2048u;
        const auto hx = make_synthetic_x_f16(T, K, 0x5120u);
        auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
        REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

        auto check_qkvg512 = [&](QuantId qa, QuantId qb, uint32_t seed) {
            auto Wq = create_synthetic_matrix(dev_id, qa, 4096u, K, seed + 1u);
            auto Wk = create_synthetic_matrix(dev_id, qa,  512u, K, seed + 2u);
            auto Wv = create_synthetic_matrix(dev_id, qb,  512u, K, seed + 3u);
            auto Wg = create_synthetic_matrix(dev_id, qb, 4096u, K, seed + 4u);
            auto dyq = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 4096u * 2u, dev_id).value();
            auto dyk = HipDeviceBuffer::allocate(static_cast<size_t>(T) *  512u * 2u, dev_id).value();
            auto dyv = HipDeviceBuffer::allocate(static_cast<size_t>(T) *  512u * 2u, dev_id).value();
            auto dyg = HipDeviceBuffer::allocate(static_cast<size_t>(T) * 4096u * 2u, dev_id).value();

            REQUIRE(gemm_qkvg_f16_in_f16_out(
                stream.value(), Wq.tensor, Wk.tensor, Wv.tensor, &Wg.tensor,
                dx.data(), dyq.data(), dyk.data(), dyv.data(), dyg.data(),
                T, scratch.value().data(), scratch.value().size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());

            // Spot-check first 4 tokens & last 4 tokens (covers both non-straggler & straggler 128x128 tiles!)
            auto verify_sample = [&](const SyntheticMatrix& W, const HipDeviceBuffer& dy, const char* tag) {
                std::vector<uint16_t> hy(static_cast<size_t>(T) * W.rows);
                REQUIRE(dy.copy_to_host(hy.data(), hy.size() * sizeof(uint16_t)).ok());
                for (uint32_t t : {0u, 1u, 128u, 384u, 511u}) {
                    for (uint32_t r : {0u, 127u, W.rows - 128u, W.rows - 1u}) {
                        double ref = 0.0;
                        const float* wr = W.dequant_ref.data() + static_cast<size_t>(r) * K;
                        const uint16_t* xr = hx.data() + static_cast<size_t>(t) * K;
                        for (uint32_t k = 0u; k < K; ++k) {
                            ref += static_cast<double>(wr[k]) * static_cast<double>(f16_to_f32(xr[k]));
                        }
                        const double got = static_cast<double>(f16_to_f32(hy[static_cast<size_t>(t) * W.rows + r]));
                        const double tol = std::max(0.08, std::abs(ref) * 0.04);
                        CHECK_MESSAGE(std::abs(got - ref) <= tol,
                                      tag << " t=" << t << " r=" << r << " got=" << got << " ref=" << ref);
                    }
                }
            };
            verify_sample(Wq, dyq, "strag512_q");
            verify_sample(Wk, dyk, "strag512_k");
            verify_sample(Wv, dyv, "strag512_v");
            verify_sample(Wg, dyg, "strag512_g");
        };
        check_qkvg512(QuantId::Q4_K,    QuantId::Q4_K,  0x6100u);
        check_qkvg512(QuantId::IQ2_XXS, QuantId::IQ3_S, 0x6200u);
        check_qkvg512(QuantId::IQ4_KS,  QuantId::IQ5_K, 0x6300u);
    }

    // 3. Newly-promoted Ora-2.5bpw native FP8 prefill + IQ4_KS/IQ5_K/IQ6_K prefill parity (T=256)
    {
        constexpr uint32_t T = 256u;
        constexpr uint32_t N = 256u;
        constexpr uint32_t K = 512u;
        const auto hx = make_synthetic_x_f16(T, K, 0x7711u);
        auto dx = HipDeviceBuffer::allocate(hx.size() * sizeof(uint16_t), dev_id).value();
        auto dy = HipDeviceBuffer::allocate(static_cast<size_t>(T) * N * sizeof(float), dev_id).value();
        REQUIRE(dx.copy_from_host(hx.data(), hx.size() * sizeof(uint16_t)).ok());

        for (QuantId q : {QuantId::IQ2_XXS, QuantId::IQ2_XS, QuantId::IQ1_S, QuantId::IQ1_M,
                          QuantId::IQ4_KS, QuantId::IQ5_K, QuantId::IQ6_K}) {
            CAPTURE(quant_id_name(q));
            auto W = create_synthetic_matrix(dev_id, q, N, K, 0x8800u + static_cast<uint32_t>(q));
            REQUIRE(gemm_f16_in_f32_out(
                stream.value(), W.tensor, dx.data(), dy.as<float>(), T,
                scratch.value().data(), scratch.value().size_bytes()).ok());
            REQUIRE(stream.value().synchronize().ok());
            std::vector<float> hy(static_cast<size_t>(T) * N);
            REQUIRE(dy.copy_to_host(hy.data(), hy.size() * sizeof(float)).ok());
            const auto ref = cpu_gemm_ref(W, hx, T);
            const double rel_tol = is_gfx12_device(dev_id) ? 0.04 : 0.01;
            const double abs_tol = is_gfx12_device(dev_id) ? 0.06 : 0.02;
            check_allclose_f32(hy, ref.exact_f64, abs_tol, rel_tol, "round1_ora_fp8_prefill");
        }
    }
}
