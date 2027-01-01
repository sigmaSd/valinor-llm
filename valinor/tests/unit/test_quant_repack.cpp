#include <doctest.h>

#include "valinor/core/gguf.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine::kernels;

namespace {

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

// Deterministic pseudo-random byte generator (xorshift32).
uint32_t next_rng(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

std::vector<uint8_t> make_synthetic_gguf_matrix(
    QuantId quant,
    uint32_t rows,
    uint32_t cols,
    uint32_t seed) {
    const uint64_t row_bytes = raw_gguf_row_bytes(quant, cols);
    REQUIRE(row_bytes > 0);
    std::vector<uint8_t> buf(static_cast<size_t>(row_bytes * rows), 0u);
    uint32_t rng = seed ? seed : 1u;

    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t* row = buf.data() + static_cast<size_t>(r) * row_bytes;
        switch (quant) {
            case QuantId::Q4_K: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 144u;
                    const float d    = (static_cast<int>(next_rng(rng) % 21u) - 10) * 0.05f + 0.025f;
                    const float dmin = (static_cast<int>(next_rng(rng) % 15u) - 7) * 0.04f;
                    put_le16(blk + 0, f32_to_f16(d));
                    put_le16(blk + 2, f32_to_f16(dmin));
                    for (uint32_t i = 4; i < 144u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::Q5_K: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 176u;
                    const float d    = (static_cast<int>(next_rng(rng) % 19u) - 9) * 0.03f + 0.015f;
                    const float dmin = (static_cast<int>(next_rng(rng) % 13u) - 6) * 0.025f;
                    put_le16(blk + 0, f32_to_f16(d));
                    put_le16(blk + 2, f32_to_f16(dmin));
                    for (uint32_t i = 4; i < 176u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::Q6_K: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 210u;
                    for (uint32_t i = 0; i < 208u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                    const float d = (static_cast<int>(next_rng(rng) % 17u) - 8) * 0.01f + 0.005f;
                    put_le16(blk + 208, f32_to_f16(d));
                }
                break;
            }
            case QuantId::Q8_0: {
                const uint32_t nb = cols / 32u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 34u;
                    const float d = (static_cast<int>(next_rng(rng) % 21u) - 10) * 0.005f + 0.002f;
                    put_le16(blk + 0, f32_to_f16(d));
                    for (uint32_t i = 2; i < 34u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::BF16: {
                for (uint32_t c = 0; c < cols; ++c) {
                    const float v = (static_cast<int>(next_rng(rng) % 401u) - 200) * 0.0125f;
                    put_le16(row + static_cast<size_t>(c) * 2u, f32_to_bf16(v));
                }
                break;
            }
            case QuantId::F16: {
                for (uint32_t c = 0; c < cols; ++c) {
                    const float v = (static_cast<int>(next_rng(rng) % 401u) - 200) * 0.0125f;
                    put_le16(row + static_cast<size_t>(c) * 2u, f32_to_f16(v));
                }
                break;
            }
            case QuantId::Q2_K: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 84u;
                    for (uint32_t i = 0; i < 80u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                    const float d    = (static_cast<int>(next_rng(rng) % 19u) - 9) * 0.04f + 0.02f;
                    const float dmin = (static_cast<int>(next_rng(rng) % 13u) - 6) * 0.03f;
                    put_le16(blk + 80, f32_to_f16(d));
                    put_le16(blk + 82, f32_to_f16(dmin));
                }
                break;
            }
            case QuantId::Q3_K: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 110u;
                    for (uint32_t i = 0; i < 108u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                    const float d = (static_cast<int>(next_rng(rng) % 17u) - 8) * 0.02f + 0.01f;
                    put_le16(blk + 108, f32_to_f16(d));
                }
                break;
            }
            case QuantId::Q2_0: {
                const uint32_t nb = cols / 64u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                    const float d = (static_cast<int>(next_rng(rng) % 21u) - 10) * 0.05f + 0.025f;
                    put_le16(blk + 0, f32_to_f16(d));
                    for (uint32_t i = 2; i < 18u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::Q4_0: {
                const uint32_t nb = cols / 32u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                    const float d = (static_cast<int>(next_rng(rng) % 21u) - 10) * 0.02f + 0.01f;
                    put_le16(blk + 0, f32_to_f16(d));
                    for (uint32_t i = 2; i < 18u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::Q5_0: {
                const uint32_t nb = cols / 32u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 22u;
                    const float d = (static_cast<int>(next_rng(rng) % 21u) - 10) * 0.01f + 0.005f;
                    put_le16(blk + 0, f32_to_f16(d));
                    for (uint32_t i = 2; i < 22u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::MXFP4: {
                const uint32_t nb = cols / 32u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 17u;
                    blk[0] = static_cast<uint8_t>(118u + (next_rng(rng) % 17u));
                    for (uint32_t i = 1; i < 17u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::NVFP4: {
                const uint32_t nb = cols / 64u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 36u;
                    for (uint32_t s = 0; s < 4u; ++s) {
                        blk[s] = static_cast<uint8_t>(0x10u + (next_rng(rng) % 0x48u));
                    }
                    for (uint32_t i = 4; i < 36u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::FP8: {
                for (uint32_t c = 0; c < cols; ++c) {
                    const float v = (static_cast<int>(next_rng(rng) % 401u) - 200) * 0.0125f;
                    row[c] = f32_to_fp8_e4m3(v);
                }
                break;
            }
            case QuantId::IQ2_XXS:
            case QuantId::IQ2_XS:
            case QuantId::IQ2_S:
            case QuantId::IQ2_M:
            case QuantId::IQ3_XXS:
            case QuantId::IQ3_XS:
            case QuantId::IQ3_S:
            case QuantId::IQ3_K:
            case QuantId::IQ3_KS:
            case QuantId::IQ4_XS:
            case QuantId::IQ4_K:
            case QuantId::IQ5_K:
            case QuantId::IQ6_K: {
                const uint32_t blk_bytes = gguf_quant_block_bytes(quant);
                const uint32_t nb        = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * blk_bytes;
                    const float d = (static_cast<int>(next_rng(rng) % 19u) - 9) * 0.004f + 0.002f;
                    put_le16(blk + 0, f32_to_f16(d));
                    for (uint32_t i = 2; i < blk_bytes; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::IQ4_NL: {
                const uint32_t nb = cols / 32u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 18u;
                    const float d = (static_cast<int>(next_rng(rng) % 19u) - 9) * 0.005f + 0.002f;
                    put_le16(blk + 0, f32_to_f16(d));
                    for (uint32_t i = 2; i < 18u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::IQ4_KS: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 140u;
                    const float d = (static_cast<int>(next_rng(rng) % 19u) - 9) * 0.0005f + 0.00025f;
                    uint32_t dbits = 0u;
                    std::memcpy(&dbits, &d, sizeof(float));
                    put_le32(blk + 0, dbits);
                    for (uint32_t i = 4; i < 140u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::Q4_1: {
                const uint32_t nb = cols / 32u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 20u;
                    const float d = (static_cast<int>(next_rng(rng) % 21u) - 10) * 0.02f + 0.01f;
                    const float m = (static_cast<int>(next_rng(rng) % 15u) - 7) * 0.03f;
                    put_le16(blk + 0, f32_to_f16(d));
                    put_le16(blk + 2, f32_to_f16(m));
                    for (uint32_t i = 4; i < 20u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::Q5_1: {
                const uint32_t nb = cols / 32u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 24u;
                    const float d = (static_cast<int>(next_rng(rng) % 21u) - 10) * 0.01f + 0.005f;
                    const float m = (static_cast<int>(next_rng(rng) % 15u) - 7) * 0.02f;
                    put_le16(blk + 0, f32_to_f16(d));
                    put_le16(blk + 2, f32_to_f16(m));
                    for (uint32_t i = 4; i < 24u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::IQ1_S: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 50u;
                    const float d = (static_cast<int>(next_rng(rng) % 19u) - 9) * 0.01f + 0.005f;
                    put_le16(blk + 0, f32_to_f16(d));
                    for (uint32_t i = 2; i < 50u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                }
                break;
            }
            case QuantId::IQ1_M: {
                const uint32_t nb = cols / 256u;
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = row + static_cast<size_t>(b) * 56u;
                    for (uint32_t i = 0; i < 48u; ++i) {
                        blk[i] = static_cast<uint8_t>(next_rng(rng) & 0xFFu);
                    }
                    const float    d      = (static_cast<int>(next_rng(rng) % 19u) - 9) * 0.01f + 0.005f;
                    const uint16_t d_bits = f32_to_f16(d);
                    for (uint32_t k = 0; k < 4u; ++k) {
                        const uint16_t lo12 = static_cast<uint16_t>(next_rng(rng) & 0x0FFFu);
                        const uint16_t hi4  = static_cast<uint16_t>(((d_bits >> (4u * k)) & 0x0Fu) << 12u);
                        put_le16(blk + 48u + k * 2u, static_cast<uint16_t>(lo12 | hi4));
                    }
                }
                break;
            }
            default:
                FAIL("unexpected quant in make_synthetic_gguf_matrix");
                break;
        }
    }
    return buf;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. WeightTensor Geometry, 33 Tier-A Quants & Alignment Invariants (Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("WeightTensor: 33 active Tier-A QuantId mappings, 128B tile alignment, and descriptor validation") {
    CHECK(align_up_32(0) == 0);
    CHECK(align_up_32(1) == 32);
    CHECK(align_up_32(32) == 32);
    CHECK(align_up_32(33) == 64);
    CHECK(align_up_128(1) == 128);
    CHECK(align_up_128(128) == 128);
    CHECK(align_up_128(129) == 256);
    CHECK(align_up_256(0) == 0);
    CHECK(align_up_256(1) == 256);
    CHECK(align_up_256(256) == 256);
    CHECK(align_up_256(257) == 512);
    CHECK(align_up_256(6656) == 6656);

    // Every one of the 29 active Tier-A quants round-trips cleanly with GgufQuantType
    for (QuantId q : kAllTierAQuantIds) {
        CHECK(is_valid_quant_id(q));
        const GgufQuantType gq = quant_id_to_gguf(q);
        CHECK(gq != GgufQuantType::Unknown);
        CHECK(quant_id_from_gguf(gq) == q);

        const std::string_view name = quant_id_name(q);
        CHECK(name != "UNKNOWN");
        CHECK(parse_quant_id(name) == q);

        const RepackedTileGeometry geom = repacked_tile_geometry(q);
        CHECK((geom.header_bytes % 128u) == 0u);
        CHECK((geom.payload_bytes % 128u) == 0u);
        CHECK(geom.tile_bytes == geom.header_bytes + geom.payload_bytes);
        CHECK(geom.tile_bytes == repacked_tile_bytes(q));
        CHECK(geom.tile_bytes > 0u);
        CHECK(gguf_quant_block_size(q) > 0u);
        CHECK(gguf_quant_block_bytes(q) > 0u);
        // Core GGUF spec and engine weight table MUST agree 100% on block geometry
        const QuantTypeInfo ginfo = get_quant_type_info(gq);
        CHECK(gguf_quant_block_size(q) == ginfo.block_size);
        CHECK(gguf_quant_block_bytes(q) == ginfo.block_bytes);
    }

    // Lowercase parsing & unknown handling
    CHECK(parse_quant_id("q4_k") == QuantId::Q4_K);
    CHECK(parse_quant_id("q4_1") == QuantId::Q4_1);
    CHECK(parse_quant_id("q5_1") == QuantId::Q5_1);
    CHECK(parse_quant_id("iq1_s") == QuantId::IQ1_S);
    CHECK(parse_quant_id("iq1_m") == QuantId::IQ1_M);
    CHECK(parse_quant_id("bf16") == QuantId::BF16);
    CHECK(parse_quant_id("iq4_ks") == QuantId::IQ4_KS);
    CHECK(parse_quant_id("mxfp4") == QuantId::MXFP4);
    CHECK(parse_quant_id("nvfp4") == QuantId::NVFP4);
    CHECK(parse_quant_id("fp8") == QuantId::FP8);
    CHECK(parse_quant_id("not_a_quant") == QuantId::Unknown);
    CHECK(quant_id_from_gguf(GgufQuantType::Q4_1) == QuantId::Q4_1);
    CHECK(quant_id_from_gguf(GgufQuantType::Q5_1) == QuantId::Q5_1);
    CHECK(quant_id_from_gguf(GgufQuantType::IQ1_S) == QuantId::IQ1_S);
    CHECK(quant_id_from_gguf(GgufQuantType::IQ1_M) == QuantId::IQ1_M);
    CHECK(quant_id_from_gguf(GgufQuantType::TQ1_0) == QuantId::Unknown);
    CHECK(quant_id_from_gguf(GgufQuantType::Unknown) == QuantId::Unknown);
    CHECK(quant_id_to_gguf(QuantId::Unknown) == GgufQuantType::Unknown);
    CHECK(quant_id_name(QuantId::Unknown) == "UNKNOWN");
    CHECK_FALSE(is_valid_quant_id(QuantId::Unknown));
    CHECK_FALSE(is_m1_active_quant(QuantId::Unknown));
    CHECK_FALSE(is_m1_active_quant(QuantId::IQ4_KS));
    for (QuantId q : kM1ActiveQuants) {
        CHECK(is_m1_active_quant(q));
    }
    CHECK_FALSE(is_implemented_quant(QuantId::Unknown));
    CHECK(kImplementedQuants.size() == 33u);
    for (QuantId q : kImplementedQuants) {
        CHECK(is_implemented_quant(q));
    }
    for (QuantId q : kAllTierAQuantIds) {
        CHECK(is_implemented_quant(q));
    }

    CHECK(weight_layout_name(WeightLayout::RawGguf) == "RawGguf");
    CHECK(weight_layout_name(WeightLayout::RdnaTile32x256) == "RdnaTile32x256");
    CHECK(weight_layout_name(static_cast<WeightLayout>(99)) == "Unknown");

    // Exact byte checks for ALL 29 implemented Tier-A quants (6 M1 + 8 WP 1B.1A + 15 WP 1B.1B)
    CHECK(repacked_tile_bytes(QuantId::Q4_K)    == 4608u);
    CHECK(repacked_tile_bytes(QuantId::Q5_K)    == 5632u);
    CHECK(repacked_tile_bytes(QuantId::Q6_K)    == 6784u);
    CHECK(repacked_tile_bytes(QuantId::Q8_0)    == 8704u);
    CHECK(repacked_tile_bytes(QuantId::BF16)    == 16384u);
    CHECK(repacked_tile_bytes(QuantId::F16)     == 16384u);
    CHECK(repacked_tile_bytes(QuantId::Q2_K)    == 2688u);
    CHECK(repacked_tile_bytes(QuantId::Q3_K)    == 3584u);
    CHECK(repacked_tile_bytes(QuantId::Q2_0)    == 2304u);
    CHECK(repacked_tile_bytes(QuantId::Q4_0)    == 4608u);
    CHECK(repacked_tile_bytes(QuantId::Q5_0)    == 5632u);
    CHECK(repacked_tile_bytes(QuantId::MXFP4)   == 4352u);
    CHECK(repacked_tile_bytes(QuantId::NVFP4)   == 4608u);
    CHECK(repacked_tile_bytes(QuantId::FP8)     == 8192u);
    CHECK(repacked_tile_bytes(QuantId::IQ2_XXS) == 2176u);
    CHECK(repacked_tile_bytes(QuantId::IQ2_XS)  == 2432u);
    CHECK(repacked_tile_bytes(QuantId::IQ2_S)   == 2688u);
    CHECK(repacked_tile_bytes(QuantId::IQ2_M)   == 2816u);
    CHECK(repacked_tile_bytes(QuantId::IQ3_XXS) == 3200u);
    CHECK(repacked_tile_bytes(QuantId::IQ3_XS)  == 3328u);
    CHECK(repacked_tile_bytes(QuantId::IQ3_S)   == 3584u);
    CHECK(repacked_tile_bytes(QuantId::IQ3_K)   == 3584u);
    CHECK(repacked_tile_bytes(QuantId::IQ3_KS)  == 3328u);
    CHECK(repacked_tile_bytes(QuantId::IQ4_NL)  == 4608u);
    CHECK(repacked_tile_bytes(QuantId::IQ4_XS)  == 4352u);
    CHECK(repacked_tile_bytes(QuantId::IQ4_K)   == 4608u);
    CHECK(repacked_tile_bytes(QuantId::IQ4_KS)  == 4608u);
    CHECK(repacked_tile_bytes(QuantId::IQ5_K)   == 5632u);
    CHECK(repacked_tile_bytes(QuantId::IQ6_K)   == 6784u);
    CHECK(repacked_tile_bytes(QuantId::Q4_1)    == 5120u);
    CHECK(repacked_tile_bytes(QuantId::Q5_1)    == 6144u);
    CHECK(repacked_tile_bytes(QuantId::IQ1_S)   == 1664u);
    CHECK(repacked_tile_bytes(QuantId::IQ1_M)   == 1920u);
    CHECK(repacked_tile_bytes(QuantId::Unknown) == 0u);
    CHECK(gguf_quant_block_size(QuantId::Unknown) == 0u);
    CHECK(gguf_quant_block_bytes(QuantId::Unknown) == 0u);

    // Matrix bytes & invalid shapes
    CHECK(repacked_matrix_bytes(QuantId::Q4_K, 0, 256) == 0u);
    CHECK(repacked_matrix_bytes(QuantId::Q4_K, 32, 0) == 0u);
    CHECK(repacked_matrix_bytes(QuantId::Unknown, 32, 256) == 0u);
    CHECK(repacked_matrix_bytes(QuantId::Q4_K, 37, 256) == 2u * 4608u);
    CHECK(repacked_matrix_bytes(QuantId::Q8_0, 37, 320) == 2u * 2u * 8704u);
    CHECK(raw_gguf_row_bytes(QuantId::Q4_K, 256) == 144u);
    CHECK(raw_gguf_row_bytes(QuantId::Q4_K, 320) == 0u); // Not divisible by 256
    CHECK(raw_gguf_row_bytes(QuantId::Q8_0, 320) == 340u);
    CHECK(raw_gguf_row_bytes(QuantId::Q4_1, 0) == 0u);
    CHECK(raw_gguf_row_bytes(QuantId::Unknown, 256) == 0u);

    // WeightTensor descriptor validation
    const uint8_t dummy = 0;
    WeightTensor w = WeightTensor::make_repacked(&dummy, 2688, 6656, QuantId::Q4_K);
    CHECK(w.valid());
    CHECK(w.padded_rows == 2688u);
    CHECK(w.padded_cols == 6656u);
    CHECK(w.tile_rows_count() == 84u);
    CHECK(w.tile_cols_count() == 26u);
    CHECK(w.total_bytes() == repacked_matrix_bytes(QuantId::Q4_K, 2688, 6656));
    CHECK_FALSE(WeightTensor::make_repacked(&dummy, 32, 0, QuantId::Q4_1).valid());
    CHECK_FALSE(WeightTensor::make_repacked(&dummy, 32, 256, QuantId::Unknown).valid());
    {
        WeightTensor wb = w; wb.padded_rows = 0u; CHECK_FALSE(wb.valid());
        wb = w; wb.padded_cols = 0u; CHECK_FALSE(wb.valid());
        wb = w; wb.tile_byte_stride = 0u; CHECK_FALSE(wb.valid());
        wb = w; wb.header_bytes = 9999u; CHECK_FALSE(wb.valid());
        wb = w; wb.payload_bytes = 0u; CHECK_FALSE(wb.valid());
    }

    WeightTensor bad_null = WeightTensor::make_repacked(nullptr, 32, 256, QuantId::Q4_K);
    CHECK_FALSE(bad_null.valid());
    WeightTensor bad_zero = WeightTensor::make_repacked(&dummy, 0, 256, QuantId::Q4_K);
    CHECK_FALSE(bad_zero.valid());
    WeightTensor bad_quant = WeightTensor::make_repacked(&dummy, 32, 256, QuantId::Unknown);
    CHECK_FALSE(bad_quant.valid());
    WeightTensor bad_layout = w;
    bad_layout.layout = WeightLayout::RawGguf;
    CHECK_FALSE(bad_layout.valid());
    WeightTensor bad_stride = w;
    bad_stride.tile_byte_stride = 128u;
    CHECK_FALSE(bad_stride.valid());
}

// ---------------------------------------------------------------------------
// 2. IEEE-754 F16 and BF16 Edge-Case Conversion Tests (Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("QuantRepack: IEEE-754 F16 and BF16 exact edge cases (subnormals, ties, Inf, NaN)") {
    // Zeros & signs
    CHECK(f32_to_f16(0.0f) == 0x0000u);
    CHECK(f32_to_f16(-0.0f) == 0x8000u);
    CHECK(f16_to_f32(0x0000u) == 0.0f);
    CHECK(std::signbit(f16_to_f32(0x8000u)));

    // Exact normals
    CHECK(f32_to_f16(1.0f) == 0x3C00u);
    CHECK(f32_to_f16(-2.5f) == 0xC100u);
    CHECK(f16_to_f32(0x3C00u) == 1.0f);
    CHECK(f16_to_f32(0xC100u) == -2.5f);

    // Subnormal binary16 round-trip & underflow
    const float smallest_subnormal = std::ldexp(1.0f, -24);
    CHECK(f32_to_f16(smallest_subnormal) == 0x0001u);
    CHECK(f16_to_f32(0x0001u) == smallest_subnormal);
    // Midpoint tie between 0x0001 (odd) and 0x0002 (even) -> rounds to even (0x0002)
    CHECK(f32_to_f16(smallest_subnormal * 1.5f) == 0x0002u);
    // Midpoint tie between 0x0000 (even) and 0x0001 (odd) -> rounds to even (0x0000)
    CHECK(f32_to_f16(smallest_subnormal * 0.5f) == 0x0000u);
    // Below -24 exponent -> underflow to signed zero
    CHECK(f32_to_f16(std::ldexp(1.0f, -30)) == 0x0000u);
    CHECK(f32_to_f16(-std::ldexp(1.0f, -30)) == 0x8000u);

    // Normal round-to-nearest-even tie
    const float one_plus_half_ulp = 1.0f + std::ldexp(1.0f, -11); // ties to even (0x3C00)
    CHECK(f32_to_f16(one_plus_half_ulp) == 0x3C00u);
    const float one_ulp_plus_half = 1.0f + std::ldexp(1.0f, -10) + std::ldexp(1.0f, -11); // ties to even (0x3C02)
    CHECK(f32_to_f16(one_ulp_plus_half) == 0x3C02u);

    // Overflow, Inf, NaN
    CHECK(f32_to_f16(100000.0f) == 0x7C00u);
    CHECK(f32_to_f16(-100000.0f) == 0xFC00u);
    CHECK(std::isinf(f16_to_f32(0x7C00u)));
    CHECK(std::isinf(f16_to_f32(0xFC00u)));
    CHECK(f32_to_f16(std::numeric_limits<float>::infinity()) == 0x7C00u);
    CHECK(std::isnan(f16_to_f32(f32_to_f16(std::numeric_limits<float>::quiet_NaN()))));

    // BF16 exact normals, ties, Inf, NaN
    CHECK(f32_to_bf16(1.0f) == 0x3F80u);
    CHECK(bf16_to_f32(0x3F80u) == 1.0f);
    CHECK(bf16_to_f32(f32_to_bf16(-3.75f)) == -3.75f);
    CHECK(std::isnan(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::quiet_NaN()))));
    CHECK(std::isinf(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::infinity()))));

    // OCP E8M0 half-scale conversions (0.5 * 2^(e - 127))
    CHECK(e8m0_to_f32_half(0u)   == std::ldexp(0.5f, -127));
    CHECK(e8m0_to_f32_half(1u)   == std::ldexp(0.5f, -126));
    CHECK(e8m0_to_f32_half(2u)   == std::ldexp(0.5f, -125));
    CHECK(e8m0_to_f32_half(127u) == 0.5f);
    CHECK(e8m0_to_f32_half(128u) == 1.0f);
    CHECK(e8m0_to_f32_half(130u) == 4.0f);
    CHECK(e8m0_to_f32_half(254u) == std::ldexp(0.5f, 127));
    CHECK(e8m0_to_f32_half(255u) == 0.0f); // NaN exponent -> safe 0.0

    // NVFP4 UE4M3 half-scale conversions (0.5 * ue4m3(bits & 0x7F))
    CHECK(ue4m3_to_f32_half(0x00u) == 0.0f);
    CHECK(ue4m3_to_f32_half(0x80u) == 0.0f);
    CHECK(ue4m3_to_f32_half(0x7Fu) == 0.0f); // NaN -> safe 0.0
    CHECK(ue4m3_to_f32_half(0xFFu) == 0.0f); // NaN -> safe 0.0
    CHECK(ue4m3_to_f32_half(0x01u) == std::ldexp(1.0f, -10)); // smallest subnormal 0.5 * 2^-9
    CHECK(ue4m3_to_f32_half(0x07u) == 7.0f * std::ldexp(1.0f, -10));
    CHECK(ue4m3_to_f32_half(0x08u) == std::ldexp(0.5f, -6));  // smallest normal: exp=1 -> 2^-6 * 0.5
    CHECK(ue4m3_to_f32_half(0x38u) == 0.5f);                  // 1.0 * 0.5
    CHECK(ue4m3_to_f32_half(0xB8u) == 0.5f);                  // sign bit ignored
    CHECK(ue4m3_to_f32_half(0x40u) == 1.0f);                  // 2.0 * 0.5
    CHECK(ue4m3_to_f32_half(0x7Eu) == 224.0f);                // max finite 448.0 * 0.5
}

// ---------------------------------------------------------------------------
// 3. Hand-Derived Exact GGUF Block Dequantization Checks for All 6 M1 Quants
// ---------------------------------------------------------------------------
TEST_CASE("QuantRepack: hand-verified GGUF block math for Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16") {
    // --- Q4_K: verify all 8 6-bit scale/min slots (j=0..3 AND j=4..7 packed upper bits!) ---
    {
        std::vector<uint8_t> blk(144, 0u);
        put_le16(blk.data() + 0, f32_to_f16(0.5f));  // d = 0.5
        put_le16(blk.data() + 2, f32_to_f16(0.25f)); // dmin = 0.25

        // Encode known sc[0..7] and m[0..7] in [0..63]
        const uint8_t sc[8] = {3, 17, 41, 62, 5, 29, 47, 63};
        const uint8_t mn[8] = {2, 11, 33, 51, 9, 23, 55, 61};
        for (int j = 0; j < 4; ++j) {
            blk[4 + j]     = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
            blk[4 + j + 4] = static_cast<uint8_t>((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
            blk[4 + j + 8] = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
        }
        // Populate qs[128] with distinct nibbles across all 4 groups
        for (int i = 0; i < 128; ++i) {
            const uint8_t lo = static_cast<uint8_t>((i * 3 + 1) & 0x0Fu);
            const uint8_t hi = static_cast<uint8_t>((i * 5 + 2) & 0x0Fu);
            blk[16 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }

        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q4_K, blk, 256, out).ok());

        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t byte = blk[16 + 32 * g + l];
                const float exp_lo = 0.5f * sc[2 * g] * (byte & 0x0Fu) - 0.25f * mn[2 * g];
                const float exp_hi = 0.5f * sc[2 * g + 1] * (byte >> 4) - 0.25f * mn[2 * g + 1];
                CHECK(out[64 * g + l] == exp_lo);
                CHECK(out[64 * g + 32 + l] == exp_hi);
            }
        }
    }

    // --- Q5_K: verify 5th bit qh[l] across all 8 sub-blocks ---
    {
        std::vector<uint8_t> blk(176, 0u);
        put_le16(blk.data() + 0, f32_to_f16(0.25f));
        put_le16(blk.data() + 2, f32_to_f16(0.125f));
        const uint8_t sc[8] = {4, 15, 27, 50, 12, 38, 49, 60};
        const uint8_t mn[8] = {1, 8,  19, 44, 7,  31, 42, 59};
        for (int j = 0; j < 4; ++j) {
            blk[4 + j]     = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
            blk[4 + j + 4] = static_cast<uint8_t>((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
            blk[4 + j + 8] = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
        }
        for (int l = 0; l < 32; ++l) {
            blk[16 + l] = static_cast<uint8_t>((l * 37 + 11) & 0xFFu); // qh
        }
        for (int i = 0; i < 128; ++i) {
            blk[48 + i] = static_cast<uint8_t>((i * 13 + 5) & 0xFFu); // qs
        }

        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q5_K, blk, 256, out).ok());

        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t qbyte = blk[48 + 32 * g + l];
                const uint32_t q_lo = (qbyte & 0x0Fu) + (((blk[16 + l] >> (2 * g)) & 1u) ? 16u : 0u);
                const uint32_t q_hi = (qbyte >> 4) + (((blk[16 + l] >> (2 * g + 1)) & 1u) ? 16u : 0u);
                CHECK(out[64 * g + l] == 0.25f * sc[2 * g] * static_cast<float>(q_lo) - 0.125f * mn[2 * g]);
                CHECK(out[64 * g + 32 + l] == 0.25f * sc[2 * g + 1] * static_cast<float>(q_hi) - 0.125f * mn[2 * g + 1]);
            }
        }
    }

    // --- Q6_K: verify signed 6-bit quants (-32..31) & signed int8 scales ---
    {
        std::vector<uint8_t> blk(210, 0u);
        for (int i = 0; i < 128; ++i) blk[i]       = static_cast<uint8_t>((i * 7 + 3) & 0xFFu);
        for (int i = 0; i < 64;  ++i) blk[128 + i] = static_cast<uint8_t>((i * 19 + 1) & 0xFFu);
        for (int i = 0; i < 16;  ++i) blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(i * 9 - 70));
        put_le16(blk.data() + 208, f32_to_f16(0.125f));

        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q6_K, blk, 256, out).ok());

        // Spot check elements in every quarter of both halves
        for (int h = 0; h < 2; ++h) {
            for (int l : {0, 15, 16, 31}) {
                const int is = l / 16;
                const uint8_t* ql = blk.data() + 64 * h;
                const uint8_t* qh = blk.data() + 128 + 32 * h;
                const auto*    sc = reinterpret_cast<const int8_t*>(blk.data() + 192 + 8 * h);
                const int q1 = static_cast<int>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                CHECK(out[128 * h + l + 0]  == 0.125f * static_cast<float>(sc[is + 0]) * static_cast<float>(q1));
                CHECK(out[128 * h + l + 32] == 0.125f * static_cast<float>(sc[is + 2]) * static_cast<float>(q2));
                CHECK(out[128 * h + l + 64] == 0.125f * static_cast<float>(sc[is + 4]) * static_cast<float>(q3));
                CHECK(out[128 * h + l + 96] == 0.125f * static_cast<float>(sc[is + 6]) * static_cast<float>(q4));
            }
        }
    }

    // --- Q8_0: signed int8 qs * f16 d ---
    {
        std::vector<uint8_t> blk(34, 0u);
        put_le16(blk.data(), f32_to_f16(-0.5f));
        for (int i = 0; i < 32; ++i) {
            blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i * 7 - 100));
        }
        std::vector<float> out(32, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q8_0, blk, 32, out).ok());
        for (int i = 0; i < 32; ++i) {
            CHECK(out[i] == -0.5f * static_cast<float>(static_cast<int8_t>(i * 7 - 100)));
        }
    }

    // --- Q2_K: 16 sub-blocks of 16 elems, 2-bit qs in two 128-elem halves, d/dmin at offset 80..83 ---
    {
        std::vector<uint8_t> blk(84, 0u);
        for (int s = 0; s < 16; ++s) {
            const uint8_t sc = static_cast<uint8_t>((s * 3 + 1) & 0x0Fu);
            const uint8_t mn = static_cast<uint8_t>((s * 5 + 2) & 0x0Fu);
            blk[s] = static_cast<uint8_t>(sc | (mn << 4u));
        }
        for (int i = 0; i < 64; ++i) {
            blk[16 + i] = static_cast<uint8_t>((i * 29 + 7) & 0xFFu);
        }
        put_le16(blk.data() + 80, f32_to_f16(0.5f));
        put_le16(blk.data() + 82, f32_to_f16(0.25f));

        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q2_K, blk, 256, out).ok());

        for (int half = 0; half < 2; ++half) {
            for (int grp = 0; grp < 4; ++grp) {
                for (int l = 0; l < 32; ++l) {
                    const int sb   = half * 8 + grp * 2 + (l / 16);
                    const uint8_t sc = blk[sb] & 0x0Fu;
                    const uint8_t mn = blk[sb] >> 4u;
                    const uint8_t q  = (blk[16 + half * 32 + l] >> (2 * grp)) & 3u;
                    const float exp_v = 0.5f * static_cast<float>(sc) * static_cast<float>(q) - 0.25f * static_cast<float>(mn);
                    CHECK(out[half * 128 + grp * 32 + l] == exp_v);
                }
            }
        }
    }

    // --- Q3_K: hmask[32] + qs[64] + packed 6-bit scales[12] + f16 d ---
    {
        std::vector<uint8_t> blk(110, 0u);
        for (int i = 0; i < 32; ++i) blk[i]      = static_cast<uint8_t>((i * 41 + 3) & 0xFFu); // hmask
        for (int i = 0; i < 64; ++i) blk[32 + i] = static_cast<uint8_t>((i * 19 + 5) & 0xFFu); // qs

        // Pack 16 known signed scales in [-32..31] (biased +32 in [0..63])
        const int8_t sc_signed[16] = {-32, -25, -13, -1, 0, 4, 15, 31, -20, -9, -2, 3, 11, 19, 27, 30};
        for (int i = 0; i < 4; ++i) {
            const uint8_t u0 = static_cast<uint8_t>(sc_signed[i + 0]  + 32);
            const uint8_t u1 = static_cast<uint8_t>(sc_signed[i + 4]  + 32);
            const uint8_t u2 = static_cast<uint8_t>(sc_signed[i + 8]  + 32);
            const uint8_t u3 = static_cast<uint8_t>(sc_signed[i + 12] + 32);
            blk[96 + i]     = static_cast<uint8_t>((u0 & 0x0Fu) | ((u2 & 0x0Fu) << 4u));
            blk[96 + 4 + i] = static_cast<uint8_t>((u1 & 0x0Fu) | ((u3 & 0x0Fu) << 4u));
            blk[96 + 8 + i] = static_cast<uint8_t>(
                ((u0 >> 4u) & 3u) | (((u1 >> 4u) & 3u) << 2u) |
                (((u2 >> 4u) & 3u) << 4u) | (((u3 >> 4u) & 3u) << 6u));
        }
        put_le16(blk.data() + 108, f32_to_f16(0.25f));

        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q3_K, blk, 256, out).ok());

        for (int half = 0; half < 2; ++half) {
            for (int grp = 0; grp < 4; ++grp) {
                const uint8_t hm_mask = static_cast<uint8_t>(1u << (half * 4 + grp));
                for (int l = 0; l < 32; ++l) {
                    const int sb = half * 8 + grp * 2 + (l / 16);
                    const int lo2 = static_cast<int>((blk[32 + half * 32 + l] >> (2 * grp)) & 3u);
                    const int q3  = lo2 - ((blk[l] & hm_mask) ? 0 : 4);
                    const float exp_v = 0.25f * static_cast<float>(sc_signed[sb]) * static_cast<float>(q3);
                    CHECK(out[half * 128 + grp * 32 + l] == exp_v);
                }
            }
        }
    }

    // --- Q2_0: 64 elems, f16 d + uint8 qs[16] LSB-first 2-bit quants centered at -1 ---
    {
        std::vector<uint8_t> blk(18, 0u);
        put_le16(blk.data() + 0, f32_to_f16(-0.75f));
        for (int i = 0; i < 16; ++i) {
            blk[2 + i] = static_cast<uint8_t>((i * 53 + 9) & 0xFFu);
        }
        std::vector<float> out(64, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q2_0, blk, 64, out).ok());
        for (int i = 0; i < 64; ++i) {
            const int q = static_cast<int>((blk[2 + i / 4] >> ((i % 4) * 2)) & 3u) - 1;
            CHECK(out[i] == -0.75f * static_cast<float>(q));
        }
    }

    // --- Q4_0: 32 elems, f16 d + uint8 qs[16] split-half nibbles biased -8 ---
    {
        std::vector<uint8_t> blk(18, 0u);
        put_le16(blk.data() + 0, f32_to_f16(0.5f));
        for (int i = 0; i < 16; ++i) {
            blk[2 + i] = static_cast<uint8_t>((i & 0x0Fu) | (((15 - i) & 0x0Fu) << 4u));
        }
        std::vector<float> out(32, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q4_0, blk, 32, out).ok());
        for (int i = 0; i < 16; ++i) {
            CHECK(out[i]      == 0.5f * static_cast<float>(i - 8));
            CHECK(out[i + 16] == 0.5f * static_cast<float>((15 - i) - 8));
        }
    }

    // --- Q5_0: 32 elems, f16 d + uint8 qh[4] + uint8 qs[16] biased -16 ---
    {
        std::vector<uint8_t> blk(22, 0u);
        put_le16(blk.data() + 0, f32_to_f16(0.25f));
        const uint32_t qh = 0xA55A3C96u;
        blk[2] = static_cast<uint8_t>(qh & 0xFFu);
        blk[3] = static_cast<uint8_t>((qh >> 8u) & 0xFFu);
        blk[4] = static_cast<uint8_t>((qh >> 16u) & 0xFFu);
        blk[5] = static_cast<uint8_t>((qh >> 24u) & 0xFFu);
        for (int i = 0; i < 16; ++i) {
            blk[6 + i] = static_cast<uint8_t>(((i * 3) & 0x0Fu) | (((i * 5 + 1) & 0x0Fu) << 4u));
        }
        std::vector<float> out(32, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q5_0, blk, 32, out).ok());
        for (int i = 0; i < 16; ++i) {
            const int q_lo = static_cast<int>((blk[6 + i] & 0x0Fu) | (((qh >> i) & 1u) << 4u)) - 16;
            const int q_hi = static_cast<int>((blk[6 + i] >> 4u)   | (((qh >> (i + 16)) & 1u) << 4u)) - 16;
            CHECK(out[i]      == 0.25f * static_cast<float>(q_lo));
            CHECK(out[i + 16] == 0.25f * static_cast<float>(q_hi));
        }
    }

    // --- MXFP4: 32 elems, E8M0 shared exponent + split-half E2M1 nibbles ---
    {
        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
        };
        std::vector<uint8_t> blk(17, 0u);
        blk[0] = 129u; // 2^(129 - 127) = 4.0
        for (int i = 0; i < 16; ++i) {
            blk[1 + i] = static_cast<uint8_t>((i & 0x0Fu) | (((15 - i) & 0x0Fu) << 4u));
        }
        std::vector<float> out(32, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::MXFP4, blk, 32, out).ok());
        for (int i = 0; i < 16; ++i) {
            CHECK(out[i]      == 4.0f * kE2M1[i]);
            CHECK(out[i + 16] == 4.0f * kE2M1[15 - i]);
        }
    }

    // --- NVFP4: 64 elems = 4 x 16-elem sub-blocks, UE4M3 scales + split-half E2M1 nibbles ---
    {
        static constexpr float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
        };
        std::vector<uint8_t> blk(36, 0u);
        blk[0] = 0x38u; // 1.0
        blk[1] = 0x40u; // 2.0
        blk[2] = 0x30u; // 0.5
        blk[3] = 0x48u; // 4.0
        const float sb_scales[4] = {1.0f, 2.0f, 0.5f, 4.0f};
        for (int s = 0; s < 4; ++s) {
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = static_cast<uint8_t>((j + s) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((j + 8 + s) & 0x0Fu);
                blk[4 + s * 8 + j] = static_cast<uint8_t>(lo | (hi << 4u));
            }
        }
        std::vector<float> out(64, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::NVFP4, blk, 64, out).ok());
        for (int s = 0; s < 4; ++s) {
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = static_cast<uint8_t>((j + s) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((j + 8 + s) & 0x0Fu);
                CHECK(out[s * 16 + j]     == sb_scales[s] * kE2M1[lo]);
                CHECK(out[s * 16 + 8 + j] == sb_scales[s] * kE2M1[hi]);
            }
        }
    }

    // --- FP8: OCP E4M3FN byte-for-byte decode (zeros, subnormals, normals, negatives, max 448) ---
    {
        const std::vector<uint8_t> blk = {
            0x00u, 0x80u, 0x01u, 0x07u, 0x08u, 0x38u, 0xB8u, 0x40u, 0x7Eu, 0xFEu
        };
        std::vector<float> out(blk.size(), 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::FP8, blk, static_cast<uint32_t>(blk.size()), out).ok());
        CHECK(out[0] == 0.0f);
        CHECK(out[1] == 0.0f);
        CHECK(std::signbit(out[1]));
        CHECK(out[2] == std::ldexp(1.0f, -9));
        CHECK(out[3] == 7.0f * std::ldexp(1.0f, -9));
        CHECK(out[4] == std::ldexp(1.0f, -6));
        CHECK(out[5] == 1.0f);
        CHECK(out[6] == -1.0f);
        CHECK(out[7] == 2.0f);
        CHECK(out[8] == 448.0f);
        CHECK(out[9] == -448.0f);
    }

    // --- WP 1B.1B: Hand-verified GGUF block math for IQ4_NL, IQ4_XS, IQ4_K, IQ4_KS, IQ5_K, IQ6_K, IQ3_K, IQ3_KS, IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, IQ3_XXS, IQ3_S ---
    // IQ4_NL: 32 elems, f16 d + split-half nibbles indexing kvalues_iq4nl[16]
    {
        static constexpr int8_t kIq4Nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        std::vector<uint8_t> blk(18, 0u);
        put_le16(blk.data(), f32_to_f16(0.25f));
        for (int i = 0; i < 16; ++i) {
            blk[2 + i] = static_cast<uint8_t>((i & 0x0Fu) | (((15 - i) & 0x0Fu) << 4u));
        }
        std::vector<float> out(32, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ4_NL, blk, 32, out).ok());
        for (int i = 0; i < 16; ++i) {
            CHECK(out[i]      == 0.25f * static_cast<float>(kIq4Nl[i]));
            CHECK(out[16 + i] == 0.25f * static_cast<float>(kIq4Nl[15 - i]));
        }
    }

    // IQ4_XS: 256 elems, f16 d + scales_h(u16) + scales_l[4] + 8x16B split-half nibbles
    {
        static constexpr int8_t kIq4Nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        std::vector<uint8_t> blk(136, 0u);
        put_le16(blk.data(), f32_to_f16(0.125f));
        const uint8_t ls_raw[8] = {0, 15, 31, 32, 33, 47, 55, 63};
        uint16_t sh = 0u;
        for (int sb = 0; sb < 8; ++sb) {
            sh |= static_cast<uint16_t>(((ls_raw[sb] >> 4u) & 3u) << (2 * sb));
            if ((sb & 1) == 0) {
                blk[4 + sb / 2] = static_cast<uint8_t>(ls_raw[sb] & 0x0Fu);
            } else {
                blk[4 + sb / 2] |= static_cast<uint8_t>((ls_raw[sb] & 0x0Fu) << 4u);
            }
        }
        put_le16(blk.data() + 2, sh);
        for (int i = 0; i < 128; ++i) {
            blk[8 + i] = static_cast<uint8_t>(((i * 3) & 0x0Fu) | (((i * 7 + 1) & 0x0Fu) << 4u));
        }
        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ4_XS, blk, 256, out).ok());
        for (int sb = 0; sb < 8; ++sb) {
            const float dl = 0.125f * static_cast<float>(static_cast<int>(ls_raw[sb]) - 32);
            for (int j = 0; j < 16; ++j) {
                const uint8_t b = blk[8 + sb * 16 + j];
                CHECK(out[sb * 32 + j]      == dl * static_cast<float>(kIq4Nl[b & 0x0Fu]));
                CHECK(out[sb * 32 + 16 + j] == dl * static_cast<float>(kIq4Nl[b >> 4u]));
            }
        }
    }

    // IQ4_KS (wire ID 48, 140 B, f32 d at offset 0, shift flag in scb & 1)
    {
        static constexpr int8_t kIq4Nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        std::vector<uint8_t> blk(140, 0u);
        const float d_f32 = 0.015625f;
        uint32_t dbits = 0u;
        std::memcpy(&dbits, &d_f32, sizeof(float));
        put_le32(blk.data(), dbits);
        const uint8_t scales[8] = {0u, 1u, 126u, 127u, 128u, 129u, 254u, 255u};
        for (int sb = 0; sb < 8; ++sb) blk[4 + sb] = scales[sb];
        for (int i = 0; i < 128; ++i) blk[12 + i] = static_cast<uint8_t>((i & 0x0Fu) | (((15 - (i & 0x0Fu)) & 0x0Fu) << 4u));
        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ4_KS, blk, 256, out).ok());
        for (int sb = 0; sb < 8; ++sb) {
            const int   shift = (scales[sb] & 1u) ? 4 : 0;
            const float dl    = d_f32 * static_cast<float>(static_cast<int>(scales[sb] & 254u) - 127);
            const uint8_t* qs = blk.data() + 12 + 16 * sb;
            for (int j = 0; j < 16; ++j) {
                CHECK(out[sb * 32 + j]      == dl * static_cast<float>(kIq4Nl[qs[j] & 0x0Fu] + shift));
                CHECK(out[sb * 32 + 16 + j] == dl * static_cast<float>(kIq4Nl[qs[j] >> 4u] + shift));
            }
        }
    }

    // IQ4_K, IQ5_K, IQ6_K: verify shift flag (+4, +2, +1) and sub-block ordering
    {
        // IQ4_K: d=0.25, extra=0xAAAA (odd sub-blocks shifted +4), scales_h=0, scales_l=0x53 -> ls1=3-32=-29, ls2=5-32=-27
        std::vector<uint8_t> blk(144, 0u);
        put_le16(blk.data() + 0, f32_to_f16(0.25f));
        put_le16(blk.data() + 2, 0xAAAAu);
        for (int i = 0; i < 8; ++i) blk[8 + i] = 0x53u;
        blk[16] = 0xF0u; // ib=0, j=0: elem 0 -> q=0 (unshifted=-127), elem 16 -> q=15 (shifted=113+4=117)
        blk[32] = 0x0Fu; // ib=1, j=0: elem 32 -> q=15 (unshifted=113), elem 48 -> q=0 (shifted=-127+4=-123)
        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ4_K, blk, 256, out).ok());
        CHECK(out[0]  == 0.25f * (-29.0f) * (-127.0f));
        CHECK(out[16] == 0.25f * (-27.0f) * (117.0f));
        CHECK(out[32] == 0.25f * (-29.0f) * (113.0f));
        CHECK(out[48] == 0.25f * (-27.0f) * (-123.0f));

        // IQ5_K: offset 0: d, 2: extra, 4: scales_h[4], 8: scales_l[8], 16: qs[128], 144: qh[32]
        std::vector<uint8_t> b5(176, 0u);
        put_le16(b5.data() + 0, f32_to_f16(0.25f));
        put_le16(b5.data() + 2, 0x0002u); // sb16=1 shifted +2
        b5[8]   = 0x21u;                  // ls1=1-32=-31, ls2=2-32=-30
        b5[16]  = 0x00u;                  // qs[0] lo=0
        b5[32]  = 0x00u;                  // qs[16] lo=0 -> elem 16 q=0 shifted (-126 + 2 = -124)
        b5[144] = 0x01u;                  // qh[0] bit 0 = 1 -> elem 0 gets +16 -> q=16 (-1)
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ5_K, b5, 256, out).ok());
        CHECK(out[0]  == 0.25f * (-31.0f) * (-1.0f));
        CHECK(out[16] == 0.25f * (-30.0f) * (-124.0f));

        // IQ6_K: d=0.5, extra=0x0002 (sb16=1 shifted +1), scales[0]=-3, scales[1]=+4
        std::vector<uint8_t> b6(212, 0u);
        put_le16(b6.data() + 0, f32_to_f16(0.5f));
        put_le16(b6.data() + 2, 0x0002u);
        b6[4] = static_cast<uint8_t>(static_cast<int8_t>(-3));
        b6[5] = static_cast<uint8_t>(static_cast<int8_t>(4));
        b6[20]      = 0x00u; // elem 0 lo=0
        b6[148]     = 0x02u; // elem 0 hi=2 -> idx=32 (-2)
        b6[20 + 16] = 0x01u; // elem 16 lo=1, hi=0 -> idx=1 shifted (-121 + 1 = -120)
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ6_K, b6, 256, out).ok());
        CHECK(out[0]  == 0.5f * (-3.0f) * (-2.0f));
        CHECK(out[16] == 0.5f * (4.0f)  * (-120.0f));
    }

    // IQ3_K (wire ID 43, 110 B: 0:d, 2:extra, 4:scales_h, 6:scales_l[8], 14:qs[64], 78:qh[32])
    // & IQ3_KS / IQ3_XS (104 B: 0:d, 2:extra, 4:scales[4], 8:qs[64], 72:qh[32])
    {
        std::vector<uint8_t> b3k(110, 0u);
        put_le16(b3k.data() + 0, f32_to_f16(0.25f));
        put_le16(b3k.data() + 2, 0x0001u); // extra bit 0 = 1 (sb16=0 shifted +4)
        put_le16(b3k.data() + 4, 0x0001u); // scales_h bit 0 = 1 (sb16=0 negative)
        b3k[6]       = 0x12u;              // scales_l[0]: lo=2 (-> 5, neg -> -5), hi=1 (-> 3, pos -> +3)
        b3k[14]      = 0x00u;              // qs[0]=0 -> elem 0 has q=0 (shifted -63+4 = -59)
        b3k[14 + 16] = 0x01u;              // qs[16]=1 -> elem 16 has q=1 (unshifted -40)
        std::vector<float> out(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ3_K, b3k, 256, out).ok());
        CHECK(out[0]  == 0.25f * (-5.0f) * (-59.0f));
        CHECK(out[16] == 0.25f * (3.0f)  * (-40.0f));

        std::vector<uint8_t> b3ks(104, 0u);
        put_le16(b3ks.data() + 0, f32_to_f16(0.5f));
        put_le16(b3ks.data() + 2, 0x0101u); // bit0=1 (sb0 scale +16), bit8=1 (sb0 shifted +4)
        b3ks[4] = 0x03u;                    // sb0 lo4=3 -> ls = (3|16) - 16 = +3
        b3ks[8] = 0x02u;                    // qs[0]=2 -> elem 0 q=2 shifted (-23 + 4 = -19)
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ3_KS, b3ks, 256, out).ok());
        CHECK(out[0] == 0.5f * 3.0f * (-19.0f));
        std::vector<float> out_xs(256, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ3_XS, b3ks, 256, out_xs).ok());
        CHECK(std::memcmp(out.data(), out_xs.data(), 256 * sizeof(float)) == 0);
    }

    // IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, IQ3_XXS, IQ3_S: verify grid[0] & sign/scale math
    {
        std::vector<float> out(256, 0.0f);
        // IQ2_XXS: grid[0] = all 8 bytes = 0x08 (8.0); d=1.0, scale4=3 -> db = 1.0 * 3.5 * 0.25 = 0.875; sign7=1 -> bit0=1, bit7=1 (even parity!)
        std::vector<uint8_t> b2xxs(66, 0u);
        put_le16(b2xxs.data(), f32_to_f16(1.0f));
        put_le32(b2xxs.data() + 6, (3u << 28u) | 1u);
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ2_XXS, b2xxs, 256, out).ok());
        CHECK(out[0] == -0.875f * 8.0f);
        CHECK(out[1] ==  0.875f * 8.0f);
        CHECK(out[7] == -0.875f * 8.0f); // Even parity sets bit 7!

        // IQ2_XS: grid[0] = all 8; d=1.0, scale[0]=0x21 (sc0=1 -> db0=0.375, sc1=2 -> db1=0.625)
        std::vector<uint8_t> b2xs(74, 0u);
        put_le16(b2xs.data(), f32_to_f16(1.0f));
        b2xs[66] = 0x21u;
        put_le16(b2xs.data() + 2, static_cast<uint16_t>(1u << 9u)); // sign7=1 -> bits 0 and 7 negative
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ2_XS, b2xs, 256, out).ok());
        CHECK(out[0]  == -0.375f * 8.0f);
        CHECK(out[7]  == -0.375f * 8.0f);
        CHECK(out[16] ==  0.625f * 8.0f);

        // IQ2_S & IQ2_M: grid[0] = all 0x08 (8.0) in iq2s_grid[0]
        std::vector<uint8_t> b2s(82, 0u);
        put_le16(b2s.data(), f32_to_f16(1.0f));
        b2s[34] = 0x05u; // signs for l=0: bits 0 and 2 negative
        b2s[74] = 0x42u; // sc0=2 -> db0=0.625, sc1=4 -> db1=1.125
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ2_S, b2s, 256, out).ok());
        CHECK(out[0]  == -0.625f * 8.0f);
        CHECK(out[1]  ==  0.625f * 8.0f);
        CHECK(out[2]  == -0.625f * 8.0f);
        CHECK(out[16] ==  1.125f * 8.0f);

        std::vector<uint8_t> b2m(86, 0u);
        put_le16(b2m.data(), f32_to_f16(1.0f));
        b2m[34] = 0x01u; // elem 0 negative
        b2m[74] = 0x03u; // sc6[0] lo4=3
        b2m[82] = 0x01u; // sc6[0] hi2=1 -> sc6[0] = 3 | 16 = 19 -> db0 = 19.5 * 0.125 = 2.4375
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ2_M, b2m, 256, out).ok());
        CHECK(out[0] == -2.4375f * 8.0f);
        CHECK(out[1] ==  2.4375f * 8.0f);

        // IQ3_XXS: grid[0] = 0x04040404 (4 bytes of 4); d=1.0, scale4=2 -> db = 2.5 * 0.5 = 1.25 -> 1.25 * 4 = 5.0
        std::vector<uint8_t> b3xxs(98, 0u);
        put_le16(b3xxs.data(), f32_to_f16(1.0f));
        put_le32(b3xxs.data() + 66, (2u << 28u) | 1u); // sign7=1 -> bits 0 & 7 negative
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ3_XXS, b3xxs, 256, out).ok());
        CHECK(out[0] == -5.0f);
        CHECK(out[1] ==  5.0f);
        CHECK(out[7] == -5.0f);

        // IQ3_S: grid[0] = 0x01010101 (4 bytes of 1); d=0.5, scale[0] lo4=3 -> db = 0.5 * (1 + 6) = 3.5
        std::vector<uint8_t> b3s(110, 0u);
        put_le16(b3s.data(), f32_to_f16(0.5f));
        b3s[74]  = 0x02u; // sign bit 1 negative
        b3s[106] = 0x03u; // sc4=3
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ3_S, b3s, 256, out).ok());
        CHECK(out[0] ==  3.5f);
        CHECK(out[1] == -3.5f);

        // M1C Expansion: Q4_1 (20 B), Q5_1 (24 B), IQ1_S (50 B), IQ1_M (56 B) exact wire-spec checks
        // Q4_1: d=0.5, m=-1.25, qs[0]=0x73 (lo=3, hi=7) -> y[0]=0.25, y[16]=2.25
        std::vector<uint8_t> bq41(20, 0u);
        put_le16(bq41.data() + 0, f32_to_f16(0.5f));
        put_le16(bq41.data() + 2, f32_to_f16(-1.25f));
        bq41[4] = 0x73u;
        std::vector<float> out32(32, 0.0f);
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q4_1, bq41, 32, out32).ok());
        CHECK(out32[0]  == 0.25f);
        CHECK(out32[16] == 2.25f);
        CHECK(out32[1]  == -1.25f);

        // Q5_1: d=0.25, m=-2.0, qh=(1<<0)|(1<<17), qs[0]=0x32, qs[1]=0x51
        std::vector<uint8_t> bq51(24, 0u);
        put_le16(bq51.data() + 0, f32_to_f16(0.25f));
        put_le16(bq51.data() + 2, f32_to_f16(-2.0f));
        put_le32(bq51.data() + 4, (1u << 0u) | (1u << 17u));
        bq51[8] = 0x32u;
        bq51[9] = 0x51u;
        REQUIRE(dequantize_gguf_row_f32(QuantId::Q5_1, bq51, 32, out32).ok());
        CHECK(out32[0]  ==  2.5f);  // (2 | 16) * 0.25 - 2.0
        CHECK(out32[16] == -1.25f); // (3 |  0) * 0.25 - 2.0
        CHECK(out32[1]  == -1.75f); // (1 |  0) * 0.25 - 2.0
        CHECK(out32[17] ==  3.25f); // (5 | 16) * 0.25 - 2.0

        // IQ1_S: d=0.5, ib=0: qh[0]=0xB038 (sign=1->delta=-0.125, sc=3->dl=3.5, l0 hi=0, l1 hi=7)
        //        ib=1: qh[1]=0x2000 (sign=0->delta=+0.125, sc=2->dl=2.5, l0 hi=0)
        std::vector<uint8_t> biq1s(50, 0u);
        put_le16(biq1s.data() + 0, f32_to_f16(0.5f));
        biq1s[2] = 0x01u; // ib=0, l=0 -> idx=1 (g0=+1, g1..7=-1)
        biq1s[3] = 0xFFu; // ib=0, l=1 -> idx=2047 (g0..7=+1)
        put_le16(biq1s.data() + 34, 0xB038u);
        put_le16(biq1s.data() + 36, 0x2000u);
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ1_S, biq1s, 256, out).ok());
        CHECK(out[0]  ==  3.0625f); // 3.5 * (+1 - 0.125)
        CHECK(out[1]  == -3.9375f); // 3.5 * (-1 - 0.125)
        CHECK(out[8]  ==  3.0625f); // 3.5 * (+1 - 0.125)
        CHECK(out[32] == -2.1875f); // 2.5 * (-1 + 0.125)

        // IQ1_M: d=0.5 (f16 bits = 0x3800) split across top nibbles of sc[0..3]
        std::vector<uint8_t> biq1m(56, 0u);
        biq1m[0]  = 0x01u; // ib=0, l=0 -> idx=1 (g0=+1, g1..7=-1)
        biq1m[1]  = 0xFFu; // ib=0, l=1 -> idx=2047 (g0..7=+1)
        biq1m[2]  = 0x00u; // ib=0, l=2 -> idx=0 (g0..7=-1)
        biq1m[3]  = 0xFFu; // ib=0, l=3 -> idx=2047 (g0..7=+1)
        biq1m[32] = 0xF0u; // l=0: nib=0 (hi=0, +0.125); l=1: nib=0xF (hi=7, -0.125)
        biq1m[33] = 0x78u; // l=2: nib=8 (hi=0, -0.125); l=3: nib=7   (hi=7, +0.125)
        put_le16(biq1m.data() + 48, static_cast<uint16_t>((0x0u << 12u) | (1u << 0u) | (2u << 3u) | (3u << 6u) | (4u << 9u)));
        put_le16(biq1m.data() + 50, 0x0000u);
        put_le16(biq1m.data() + 52, 0x8000u);
        put_le16(biq1m.data() + 54, 0x3000u);
        REQUIRE(dequantize_gguf_row_f32(QuantId::IQ1_M, biq1m, 256, out).ok());
        CHECK(out[0]  ==  1.6875f); // 1.5 * (+1 + 0.125)
        CHECK(out[1]  == -1.3125f); // 1.5 * (-1 + 0.125)
        CHECK(out[8]  ==  1.3125f); // 1.5 * (+1 - 0.125)
        CHECK(out[16] == -2.8125f); // 2.5 * (-1 - 0.125)
        CHECK(out[24] ==  2.8125f); // 2.5 * (+1 + 0.125)
        CHECK(out[32] == -3.0625f); // 3.5 * (-1 + 0.125)
        CHECK(out[48] == -3.9375f); // 4.5 * (-1 + 0.125)

        // Exercise partial-col tile decode truncation branch on IQ1_S & IQ1_M (Zone 1 branch coverage)
        for (QuantId q1 : {QuantId::IQ1_S, QuantId::IQ1_M}) {
            const auto& blk_ref = (q1 == QuantId::IQ1_S) ? biq1s : biq1m;
            std::vector<uint8_t> rep1(static_cast<size_t>(repacked_matrix_bytes(q1, 1u, 256u)), 0u);
            REQUIRE(repack_gguf_rows_to_tile32x256(q1, blk_ref, 0u, 1u, 256u, rep1).ok());
            std::vector<float> full_ref(256, 0.0f);
            REQUIRE(dequantize_gguf_row_f32(q1, blk_ref, 256u, full_ref).ok());
            std::vector<float> trunc_got(250, -99.0f);
            REQUIRE(dequantize_tile32x256_row_f32(q1, rep1, 1u, 250u, 0u, trunc_got).ok());
            REQUIRE(std::memcmp(full_ref.data(), trunc_got.data(), 250u * sizeof(float)) == 0);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Bit-Exact Repack Round-Trip + Non-Multiple Tail Padding + TP Row Slicing
// ---------------------------------------------------------------------------
TEST_CASE("QuantRepack: bit-exact tile32x256 round-trip, partial tails, and TP row-slice repacking") {
    struct Case {
        QuantId  quant;
        uint32_t rows;
        uint32_t cols;
        uint32_t slice_start;
        uint32_t slice_end;
    };

    const std::vector<Case> cases = {
        {QuantId::Q4_K,  37,   512, 7,    35},
        {QuantId::Q5_K,  65,   256, 32,   65},
        {QuantId::Q6_K,  33,   512, 0,    19},
        {QuantId::Q8_0,  37,   320, 5,    37},  // Partial row tile AND partial col tile!
        {QuantId::BF16,  37,   320, 11,   37},
        {QuantId::BF16,  13,   271, 3,    11},  // Non-power-of-two odd K!
        {QuantId::F16,   37,   320, 4,    36},
        {QuantId::F16,   13,   271, 2,    13},
        {QuantId::Q4_K,  2688, 512, 1024, 1536}, // Muse/DFlash2 non-512 dim slice
        // WP 1B.1A: 8 new Tier-A quants (full + partial tails + TP row slices)
        {QuantId::Q2_K,  37,   512, 7,    35},
        {QuantId::Q3_K,  65,   256, 32,   65},
        {QuantId::Q2_0,  37,   320, 5,    37},  // 64-elem block partial col tile
        {QuantId::Q4_0,  37,   320, 9,    36},  // 32-elem block partial col tile
        {QuantId::Q5_0,  37,   320, 3,    34},  // 32-elem block partial col tile
        {QuantId::MXFP4, 37,   320, 11,   37},  // 32-elem block partial col tile
        {QuantId::NVFP4, 37,   320, 6,    35},  // 64-elem block partial col tile
        {QuantId::FP8,   37,   320, 4,    36},
        {QuantId::FP8,   13,   271, 2,    13},  // Odd non-power-of-two K
        {QuantId::MXFP4, 2688, 512, 1024, 1536},
        // WP 1B.1B: ALL 15 IQ* Tier-A quants -> 29/29 complete matrix
        {QuantId::IQ2_XXS, 37,   512, 7,    35},
        {QuantId::IQ2_XS,  37,   512, 5,    34},
        {QuantId::IQ2_S,   37,   512, 3,    36},
        {QuantId::IQ2_M,   37,   512, 9,    37},
        {QuantId::IQ3_XXS, 37,   512, 6,    35},
        {QuantId::IQ3_XS,  37,   512, 4,    33},
        {QuantId::IQ3_S,   37,   512, 8,    36},
        {QuantId::IQ3_K,   37,   512, 2,    35},
        {QuantId::IQ3_KS,  37,   512, 10,   37},
        {QuantId::IQ4_NL,  37,   320, 5,    37},  // 32-elem block partial col tile!
        {QuantId::IQ4_XS,  37,   512, 7,    36},
        {QuantId::IQ4_K,   37,   512, 4,    35},
        {QuantId::IQ4_KS,  37,   512, 11,   37},
        {QuantId::IQ4_KS,  2688, 512, 1024, 1536},
        {QuantId::IQ5_K,   37,   512, 6,    34},
        {QuantId::IQ6_K,   37,   512, 8,    37},
        // M1C Expansion: Q4_1, Q5_1, IQ1_S, IQ1_M -> 33/33 complete matrix
        {QuantId::Q4_1,    37,   320, 5,    36},  // 32-elem block partial col tile!
        {QuantId::Q5_1,    37,   320, 7,    35},  // 32-elem block partial col tile!
        {QuantId::IQ1_S,   37,   512, 4,    36},
        {QuantId::IQ1_M,   37,   512, 9,    37},
        {QuantId::IQ1_M,   2688, 512, 1024, 1536},
    };

    uint32_t seed = 101u;
    for (const auto& c : cases) {
        CAPTURE(quant_id_name(c.quant));
        CAPTURE(c.rows);
        CAPTURE(c.cols);

        const auto raw = make_synthetic_gguf_matrix(c.quant, c.rows, c.cols, seed++);
        const uint64_t row_bytes = raw_gguf_row_bytes(c.quant, c.cols);

        // Full repack
        const uint64_t full_bytes = repacked_matrix_bytes(c.quant, c.rows, c.cols);
        std::vector<uint8_t> repacked(static_cast<size_t>(full_bytes), 0xCCu);
        REQUIRE(repack_gguf_rows_to_tile32x256(c.quant, raw, 0, c.rows, c.cols, repacked).ok());

        // Verify every row round-trips bit-identically vs dequantize_gguf_row_f32
        std::vector<float> ref_row(c.cols);
        std::vector<float> got_row(c.cols);
        const uint32_t check_step = (c.rows > 128u) ? 67u : 1u;
        for (uint32_t r = 0; r < c.rows; r += check_step) {
            std::span<const uint8_t> src_row(raw.data() + static_cast<size_t>(r) * row_bytes, row_bytes);
            REQUIRE(dequantize_gguf_row_f32(c.quant, src_row, c.cols, ref_row).ok());
            REQUIRE(dequantize_tile32x256_row_f32(c.quant, repacked, c.rows, c.cols, r, got_row).ok());
            REQUIRE(std::memcmp(ref_row.data(), got_row.data(), c.cols * sizeof(float)) == 0);
        }

        // Verify padded tail rows (between rows and align_up_32(rows)) and tail cols decode to exact 0.0!
        const uint32_t padded_rows = static_cast<uint32_t>(align_up_32(c.rows));
        const uint32_t padded_cols = static_cast<uint32_t>(align_up_256(c.cols));
        std::vector<float> pad_row(padded_cols, 1.0f);
        if (c.rows < padded_rows) {
            REQUIRE(dequantize_tile32x256_row_f32(
                c.quant, repacked, padded_rows, padded_cols, c.rows, pad_row).ok());
            for (uint32_t k = 0; k < padded_cols; ++k) {
                CHECK(pad_row[k] == 0.0f);
            }
        }
        if (c.cols < padded_cols) {
            REQUIRE(dequantize_tile32x256_row_f32(
                c.quant, repacked, padded_rows, padded_cols, 0, pad_row).ok());
            for (uint32_t k = c.cols; k < padded_cols; ++k) {
                CHECK(pad_row[k] == 0.0f);
            }
        }

        // Verify arbitrary TP row-slice [slice_start, slice_end) matches full matrix rows bit-exact
        const uint32_t slice_rows  = c.slice_end - c.slice_start;
        const uint64_t slice_bytes = repacked_matrix_bytes(c.quant, slice_rows, c.cols);
        std::vector<uint8_t> repacked_slice(static_cast<size_t>(slice_bytes), 0xAAu);
        REQUIRE(repack_gguf_rows_to_tile32x256(
            c.quant, raw, c.slice_start, c.slice_end, c.cols, repacked_slice).ok());

        for (uint32_t lr = 0; lr < slice_rows; lr += check_step) {
            const uint32_t gr = c.slice_start + lr;
            std::span<const uint8_t> src_row(raw.data() + static_cast<size_t>(gr) * row_bytes, row_bytes);
            REQUIRE(dequantize_gguf_row_f32(c.quant, src_row, c.cols, ref_row).ok());
            REQUIRE(dequantize_tile32x256_row_f32(c.quant, repacked_slice, slice_rows, c.cols, lr, got_row).ok());
            REQUIRE(std::memcmp(ref_row.data(), got_row.data(), c.cols * sizeof(float)) == 0);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Error Validation & Split-K / Scratch Sizing Helpers (Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("QuantRepack & GemmDispatch: error validation, split-K selection, and scratch sizing") {
    std::vector<uint8_t> tiny(16, 0u);
    std::vector<float>   fout(16, 0.0f);

    // dequantize_gguf_row_f32 errors
    CHECK(dequantize_gguf_row_f32(QuantId::Unknown, tiny, 256, fout).code == ErrorCode::UnsupportedFormat);
    CHECK(dequantize_gguf_row_f32(QuantId::Q4_K, tiny, 0, fout).code == ErrorCode::InvalidArgument);
    CHECK(dequantize_gguf_row_f32(QuantId::Q4_K, tiny, 128, fout).code == ErrorCode::InvalidArgument);
    CHECK(dequantize_gguf_row_f32(QuantId::Q4_K, tiny, 256, fout).code == ErrorCode::InvalidArgument);
    std::vector<uint8_t> full_q4k_row(144, 0u);
    CHECK(dequantize_gguf_row_f32(QuantId::Q4_K, full_q4k_row, 256, fout).code == ErrorCode::InvalidArgument);

    // repack_gguf_rows_to_tile32x256 errors & empty slice
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Unknown, full_q4k_row, 0, 1, 256, tiny).code == ErrorCode::UnsupportedFormat);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 2, 1, 256, tiny).code == ErrorCode::InvalidArgument);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 0, 1, 0, tiny).code == ErrorCode::InvalidArgument);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 0, 1, 128, tiny).code == ErrorCode::InvalidArgument);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 1, 1, 256, tiny).ok()); // empty slice
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, tiny, 0, 1, 256, tiny).code == ErrorCode::InvalidArgument);
    CHECK(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, full_q4k_row, 0, 1, 256, tiny).code == ErrorCode::InvalidArgument);

    // dequantize_tile32x256_row_f32 errors
    CHECK(dequantize_tile32x256_row_f32(QuantId::Unknown, tiny, 1, 256, 0, fout).code == ErrorCode::UnsupportedFormat);
    CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, tiny, 0, 256, 0, fout).code == ErrorCode::InvalidArgument);
    CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, tiny, 4, 256, 4, fout).code == ErrorCode::InvalidArgument);
    CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, tiny, 4, 256, 0, fout).code == ErrorCode::InvalidArgument);

    // Split-K & scratch sizing (pure Zone 1 C++)
    CHECK(select_gemm_split_k(0, 6656, 1) == 1u);
    CHECK(select_gemm_split_k(256, 0, 1) == 1u);
    CHECK(select_gemm_split_k(256, 6656, 0) == 1u);
    CHECK(select_gemm_split_k(256, 6656, 17) == 1u);   // Prefill -> split_k = 1
    CHECK(select_gemm_split_k(256, 256, 1) == 1u);     // Single K-tile -> split_k = 1
    CHECK(select_gemm_split_k(19968, 6656, 1) == 1u);  // Huge N already saturates CUs
    CHECK(select_gemm_split_k(256, 1024, 1) == 1u);    // Small K (4 tiles) -> auto split_k = 1
    CHECK(select_gemm_split_k(256, 6656, 1) > 1u);     // Small N, big K -> auto split_k > 1
    CHECK(select_gemm_split_k(256, 6656, 16) > 1u);    // Decode WMMA T=16 -> auto split_k > 1
    CHECK(select_gemm_split_k(1664, 6656, 16) == 1u);  // Medium-N (52 row tiles) -> 8w split_k = 1
    CHECK(select_gemm_split_k(832, 6656, 16) == 13u);  // Small-N (26 row tiles, 26 col tiles) -> exact half_k = 13
    CHECK(select_gemm_split_k(256, 1024, 1, 4) == 4u); // Explicit override
    CHECK(select_gemm_split_k(256, 1024, 1, 99) == 4u);// Clamped to n_col_tiles

    CHECK(gemm_required_scratch_bytes(0, 6656, 1) == 0u);
    CHECK(gemm_required_scratch_bytes(19968, 6656, 1) == 0u); // split_k == 1
    const uint32_t sk = select_gemm_split_k(256, 6656, 1);
    CHECK(gemm_required_scratch_bytes(256, 6656, 1) == align_up_256(static_cast<uint64_t>(sk) * 256u * 4u));
    CHECK(gemm_swiglu_required_scratch_bytes(256, 6656, 1) == 2u * gemm_required_scratch_bytes(256, 6656, 1));
    CHECK(gemm_qkvg_required_scratch_bytes(0, 0, 0, 0, 6656, 1) == 0u);
    CHECK(gemm_qkvg_required_scratch_bytes(1024, 256, 256, 0, 0, 1) == 0u);
    CHECK(gemm_qkvg_required_scratch_bytes(4096, 4096, 4096, 4096, 6656, 1) == 0u);
    CHECK(gemm_qkvg_required_scratch_bytes(256, 128, 128, 64, 6656, 1) > 0u);
    CHECK(gemm_qkvg_required_scratch_bytes(256, 128, 128, 0, 6656, 1) > 0u);
    {
        const std::array<uint32_t, 13> too_many = {64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64};
        const std::array<uint32_t, 10> ten_1024 = {1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024};
        const std::array<uint32_t, 6>  six_64   = {64, 64, 0, 64, 64, 64};
        CHECK(gemm_multi_required_scratch_bytes({}, 6656, 1) == 0u);
        CHECK(gemm_multi_required_scratch_bytes(too_many, 6656, 1) == 0u);
        CHECK(gemm_multi_required_scratch_bytes(ten_1024, 6656, 16) == 0u);
        CHECK(gemm_multi_required_scratch_bytes(six_64, 6656, 1) > 0u);
    }

    // Check is_quant_compiled matches VALINOR_HAS_HIP for ALL 29/29 active Tier-A quants
    CHECK_FALSE(is_quant_compiled(QuantId::Unknown));
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    for (QuantId q : kImplementedQuants) {
        CHECK(is_quant_compiled(q));
    }
#else
    for (QuantId q : kImplementedQuants) {
        CHECK_FALSE(is_quant_compiled(q));
    }
    // Verify clean UnsupportedHardware returns when built without HIP
    valinor::engine::runtime::HipStream dummy_stream;
    const uint8_t dummy_buf[4] = {};
    float dummy_out[4] = {};
    int32_t dummy_ids[1] = {0};
    WeightTensor w = WeightTensor::make_repacked(dummy_buf, 32, 256, QuantId::Q4_K);
    const WeightTensor* w_arr[2] = {&w, &w};
    void* out_arr[2] = {dummy_out, dummy_out};
    CHECK(gemm_f16_in_f32_out(dummy_stream, w, dummy_buf, dummy_out, 1, nullptr, 0).code == ErrorCode::UnsupportedHardware);
    CHECK(gemm_f16_in_f16_out(dummy_stream, w, dummy_buf, dummy_out, 1, nullptr, 0).code == ErrorCode::UnsupportedHardware);
    CHECK(gemm_swiglu_f16_in_f16_out(dummy_stream, w, w, dummy_buf, dummy_out, 1, nullptr, 0).code == ErrorCode::UnsupportedHardware);
    CHECK(gemm_qkvg_f16_in_f16_out(dummy_stream, w, w, w, &w, dummy_buf, dummy_out, dummy_out, dummy_out, dummy_out, 1, nullptr, 0).code == ErrorCode::UnsupportedHardware);
    CHECK(gemm_multi_f16_in_f16_out(dummy_stream, w_arr, dummy_buf, out_arr, 1, nullptr, 0).code == ErrorCode::UnsupportedHardware);
    CHECK(embed_lookup_repacked(dummy_stream, w, dummy_ids, 1, dummy_out, 1.0f).code == ErrorCode::UnsupportedHardware);
#endif
}

TEST_CASE("QuantRepack & GEMM: gfx12 native FP8 prefill scale estimator, scratch sizing & kill switch") {
    // 1. gfx12_act_fp8_padded_tokens, gfx12_act_fp8_required_bytes & gfx12_act_fp8_sx_offset (WP 1D.2 T_pad bounds)
    CHECK(gfx12_act_fp8_padded_tokens(0u) == 0u);
    CHECK(gfx12_act_fp8_padded_tokens(1u) == 128u);
    CHECK(gfx12_act_fp8_padded_tokens(127u) == 128u);
    CHECK(gfx12_act_fp8_padded_tokens(128u) == 128u);
    CHECK(gfx12_act_fp8_padded_tokens(129u) == 256u);
    CHECK(gfx12_act_fp8_padded_tokens(1656u) == 1664u);
    CHECK(gfx12_act_fp8_padded_tokens(2048u) == 2048u);
    CHECK(gfx12_act_fp8_required_bytes(0u, 6656u) == 0u);
    CHECK(gfx12_act_fp8_required_bytes(128u, 0u) == 0u);
    CHECK(gfx12_act_fp8_sx_offset(0u, 6656u) == 0u);
    CHECK(gfx12_act_fp8_sx_offset(128u, 0u) == 0u);
    CHECK(gfx12_act_fp8_sx_offset(128u, 256u) == align_up_256(128ull * 256ull));
    CHECK(gfx12_act_fp8_sx_offset(129u, 512u) == align_up_256(256ull * 512ull));
    CHECK(gfx12_act_fp8_sx_offset(1656u, 6656u) == align_up_256(1664ull * 6656ull));
    CHECK(gfx12_act_fp8_sx_offset(2048u, 6656u) == align_up_256(2048ull * 6656ull));
    CHECK(gfx12_act_fp8_required_bytes(128u, 256u) == align_up_256(128ull * 256ull) + align_up_256(128ull * 4ull));
    CHECK(gfx12_act_fp8_required_bytes(1656u, 6656u) == align_up_256(1664ull * 6656ull) + align_up_256(1656ull * 4ull));
    CHECK(gfx12_act_fp8_required_bytes(2048u, 6656u) == align_up_256(2048ull * 6656ull) + align_up_256(2048ull * 4ull));
    for (uint32_t T : {128u, 148u, 256u, 1656u, 2048u}) {
        for (uint32_t K : {256u, 4096u, 6656u, 8192u}) {
            const size_t t_pad   = gfx12_act_fp8_padded_tokens(T);
            const size_t sx_off  = gfx12_act_fp8_sx_offset(T, K);
            const size_t req_b   = gfx12_act_fp8_required_bytes(T, K);
            const size_t hnorm_b = static_cast<size_t>(T) * K * sizeof(uint16_t);
            CHECK((sx_off & 255u) == 0u);
            CHECK(sx_off >= t_pad * K);
            CHECK(req_b >= sx_off + static_cast<size_t>(T) * sizeof(float));
            CHECK(req_b <= hnorm_b); // Guarantees fused k_m_turn FP8 output fits inside h_norm_f16!
        }
    }
    // Verify ScopedGfx12TiledAct RAII toggle & restoration
    {
        const bool orig_tiled = is_gfx12_tiled_act_enabled();
        {
            ScopedGfx12TiledAct g_on(true);
            CHECK(is_gfx12_tiled_act_enabled());
            {
                ScopedGfx12TiledAct g_off(false);
                CHECK_FALSE(is_gfx12_tiled_act_enabled());
            }
            CHECK(is_gfx12_tiled_act_enabled());
        }
        CHECK(is_gfx12_tiled_act_enabled() == orig_tiled);
    }
    CHECK_FALSE(is_gfx12_device(-1));
    CHECK_FALSE(is_gfx12_device(64));

    // 2. is_gfx12_native_prefill_quant — universal equal-citizenship across ALL 33 active Tier-A quants!
    for (QuantId q : kAllTierAQuantIds) {
        CAPTURE(quant_id_name(q));
        CHECK(is_gfx12_native_prefill_quant(q));
    }
    CHECK_FALSE(is_gfx12_native_prefill_quant(QuantId::Unknown));

    // 3. can_use_gfx12_native_prefill boundary matrix
    const size_t req = gfx12_act_fp8_required_bytes(128u, 256u);
    CHECK(can_use_gfx12_native_prefill(QuantId::Q4_K, 256u, 256u, 128u, req, true, true));
    CHECK(can_use_gfx12_native_prefill(QuantId::Q8_0, 256u, 512u, 256u, gfx12_act_fp8_required_bytes(256u, 512u), true, true));
    CHECK(can_use_gfx12_native_prefill(QuantId::MXFP4, 37u, 256u, 128u, req, true, true));
    CHECK(can_use_gfx12_native_prefill(QuantId::FP8, 128u, 256u, 128u, req, true, true));
    CHECK(can_use_gfx12_native_prefill(QuantId::F16, 256u, 256u, 128u, req, true, true));
    CHECK(can_use_gfx12_native_prefill(QuantId::IQ2_XXS, 256u, 256u, 128u, req, true, true));
    CHECK(can_use_gfx12_native_prefill(QuantId::IQ1_M, 256u, 256u, 128u, req, true, true));
    CHECK(can_use_gfx12_native_prefill(QuantId::Q3_K, 256u, 256u, 128u, req, true, true));
    CHECK_FALSE(can_use_gfx12_native_prefill(QuantId::Q4_K, 256u, 256u, 128u, req, false, true));   // Kill switch OFF
    CHECK_FALSE(can_use_gfx12_native_prefill(QuantId::IQ2_XXS, 256u, 256u, 128u, req, false, true)); // Kill switch OFF on IQ
    CHECK_FALSE(can_use_gfx12_native_prefill(QuantId::Q4_K, 256u, 256u, 128u, req, true, false));   // gfx11 device
    CHECK_FALSE(can_use_gfx12_native_prefill(QuantId::Q4_K, 256u, 256u, 127u, req, true, true));    // T < 128
    CHECK_FALSE(can_use_gfx12_native_prefill(QuantId::Q4_K, 0u,   256u, 128u, req, true, true));    // N == 0
    CHECK(can_use_gfx12_native_prefill(QuantId::Q4_K, 256u, 128u, 128u, req, true, true));                                     // K = 128 (% 64 == 0)
    CHECK(can_use_gfx12_native_prefill(QuantId::Q4_K, 256u, 2688u, 128u, gfx12_act_fp8_required_bytes(128u, 2688u), true, true)); // Cascade-3 H = 2688
    CHECK_FALSE(can_use_gfx12_native_prefill(QuantId::Q4_K, 256u, 32u,  128u, req, true, true));    // K < 64
    CHECK_FALSE(can_use_gfx12_native_prefill(QuantId::Q4_K, 256u, 96u,  128u, req, true, true));    // K % 64 != 0
    CHECK_FALSE(can_use_gfx12_native_prefill(QuantId::Unknown, 256u, 256u, 128u, req, true, true)); // Unknown quant
    CHECK_FALSE(can_use_gfx12_native_prefill(QuantId::Q4_K, 256u, 256u, 128u, req - 1u, true, true)); // Scratch too small

    // 4. Atomic kill switch & ScopedGfx12NativeWmma RAII guard
    const bool orig = is_gfx12_native_wmma_enabled();
    set_gfx12_native_wmma_enabled(false);
    CHECK_FALSE(is_gfx12_native_wmma_enabled());
    {
        ScopedGfx12NativeWmma g1(true);
        CHECK(is_gfx12_native_wmma_enabled());
        {
            ScopedGfx12NativeWmma g2(false);
            CHECK_FALSE(is_gfx12_native_wmma_enabled());
        }
        CHECK(is_gfx12_native_wmma_enabled());
    }
    CHECK_FALSE(is_gfx12_native_wmma_enabled());
    set_gfx12_native_wmma_enabled(orig);

    // 5. compute_tile32x256_fp8_w_scale across Q4_K, Q8_0, MXFP4, FP8, IQ/K/F16/BF16 & invalid spans
    {
        std::vector<uint8_t> tiny(16u, 0u);
        CHECK(compute_tile32x256_fp8_w_scale(QuantId::FP8, tiny, 32u, 256u) == 1.0f);
        CHECK(compute_tile32x256_fp8_w_scale(QuantId::Q4_K, tiny, 0u, 256u) == 1.0f);
        CHECK(compute_tile32x256_fp8_w_scale(QuantId::Q4_K, tiny, 32u, 0u) == 1.0f);
        CHECK(compute_tile32x256_fp8_w_scale(QuantId::Q4_K, tiny, 32u, 256u) == 1.0f); // truncated span
        CHECK(compute_tile32x256_fp8_w_scale(QuantId::Unknown, tiny, 32u, 256u) == 1.0f);

        // All-zero F16 buffer -> 1.0f; non-zero small F16 weights (0.25f) -> exact power-of-two scale (512.0f)
        {
            const uint32_t rows = 32u;
            const uint32_t cols = 256u;
            std::vector<uint8_t> f16_zero(static_cast<size_t>(repacked_matrix_bytes(QuantId::F16, rows, cols)), 0u);
            CHECK(compute_tile32x256_fp8_w_scale(QuantId::F16, f16_zero, rows, cols) == 1.0f);

            const uint64_t rb = raw_gguf_row_bytes(QuantId::F16, cols);
            std::vector<uint8_t> raw_f16(static_cast<size_t>(rb * rows), 0u);
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    put_le16(raw_f16.data() + static_cast<size_t>(r) * rb + c * 2u, f32_to_f16(0.25f));
                }
            }
            std::vector<uint8_t> rep_f16(static_cast<size_t>(repacked_matrix_bytes(QuantId::F16, rows, cols)), 0u);
            REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::F16, raw_f16, 0u, rows, cols, rep_f16).ok());
            CHECK(compute_tile32x256_fp8_w_scale(QuantId::F16, rep_f16, rows, cols) == 512.0f);
        }

        // Universal scale sanity on BF16, Q2_K, Q3_K, IQ2_XXS, IQ3_S, IQ1_M (all-zero -> 1.0f; non-zero -> power-of-two > 1)
        {
            const uint32_t rows = 32u;
            const uint32_t cols = 256u;
            auto check_pow2_scale = [&](QuantId q, const std::vector<uint8_t>& raw) {
                CAPTURE(quant_id_name(q));
                std::vector<uint8_t> rep(static_cast<size_t>(repacked_matrix_bytes(q, rows, cols)), 0u);
                REQUIRE(repack_gguf_rows_to_tile32x256(q, raw, 0u, rows, cols, rep).ok());
                const float s = compute_tile32x256_fp8_w_scale(q, rep, rows, cols);
                CHECK(std::isfinite(s));
                CHECK(s >= 2.0f);
                CHECK(s <= 16384.0f);
                int e = 0;
                CHECK(std::frexp(s, &e) == 0.5f); // Exact IEEE-754 power of two!
            };

            // BF16: 0.125f -> max_abs=0.125 -> scale=1024.0f
            {
                const uint64_t rb = raw_gguf_row_bytes(QuantId::BF16, cols);
                std::vector<uint8_t> raw(static_cast<size_t>(rb * rows), 0u);
                for (uint32_t r = 0u; r < rows; ++r) {
                    put_le16(raw.data() + static_cast<size_t>(r) * rb, f32_to_bf16(0.125f));
                }
                check_pow2_scale(QuantId::BF16, raw);
            }
            // IQ2_XXS: d=0.02f, non-zero scales_and_signs -> bounded scale
            {
                const uint64_t rb = raw_gguf_row_bytes(QuantId::IQ2_XXS, cols);
                std::vector<uint8_t> raw(static_cast<size_t>(rb * rows), 0u);
                for (uint32_t r = 0u; r < rows; ++r) {
                    uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb;
                    put_le16(blk + 0, f32_to_f16(0.02f));
                    for (uint32_t j = 2u; j < 66u; ++j) blk[j] = 0x35u;
                }
                check_pow2_scale(QuantId::IQ2_XXS, raw);
            }
            // IQ3_S: d=0.01f, scales=0x33
            {
                const uint64_t rb = raw_gguf_row_bytes(QuantId::IQ3_S, cols);
                std::vector<uint8_t> raw(static_cast<size_t>(rb * rows), 0u);
                for (uint32_t r = 0u; r < rows; ++r) {
                    uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb;
                    put_le16(blk + 0, f32_to_f16(0.01f));
                    for (uint32_t j = 106u; j < 110u; ++j) blk[j] = 0x33u;
                }
                check_pow2_scale(QuantId::IQ3_S, raw);
            }
            // IQ1_M: packed d=0.02f across upper nibbles of scales[0..3]
            {
                const uint64_t rb = raw_gguf_row_bytes(QuantId::IQ1_M, cols);
                std::vector<uint8_t> raw(static_cast<size_t>(rb * rows), 0u);
                const uint16_t db = f32_to_f16(0.02f);
                for (uint32_t r = 0u; r < rows; ++r) {
                    uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint16_t hi4 = static_cast<uint16_t>(((db >> (4u * k)) & 0x0Fu) << 12u);
                        put_le16(blk + 48u + k * 2u, static_cast<uint16_t>(0x0492u | hi4));
                    }
                }
                check_pow2_scale(QuantId::IQ1_M, raw);
            }
            // Q2_K: d=0.01f, dmin=0.01f, scales=0x33
            {
                const uint64_t rb = raw_gguf_row_bytes(QuantId::Q2_K, cols);
                std::vector<uint8_t> raw(static_cast<size_t>(rb * rows), 0u);
                for (uint32_t r = 0u; r < rows; ++r) {
                    uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb;
                    for (uint32_t j = 0u; j < 16u; ++j) blk[j] = 0x33u;
                    put_le16(blk + 80u, f32_to_f16(0.01f));
                    put_le16(blk + 82u, f32_to_f16(0.01f));
                }
                check_pow2_scale(QuantId::Q2_K, raw);
            }
            // Q3_K: d=0.005f, non-zero scales
            {
                const uint64_t rb = raw_gguf_row_bytes(QuantId::Q3_K, cols);
                std::vector<uint8_t> raw(static_cast<size_t>(rb * rows), 0u);
                for (uint32_t r = 0u; r < rows; ++r) {
                    uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb;
                    for (uint32_t j = 96u; j < 108u; ++j) blk[j] = 0x22u;
                    put_le16(blk + 108u, f32_to_f16(0.005f));
                }
                check_pow2_scale(QuantId::Q3_K, raw);
            }
        }

        // Q4_K: all-zero -> 1.0f; normal small weights -> power-of-two > 1; outlier -> small power-of-two <= 2
        {
            const uint32_t rows = 37u;
            const uint32_t cols = 256u;
            const uint64_t rb   = raw_gguf_row_bytes(QuantId::Q4_K, cols);
            std::vector<uint8_t> raw_zero(static_cast<size_t>(rb * rows), 0u);
            std::vector<uint8_t> rep(static_cast<size_t>(repacked_matrix_bytes(QuantId::Q4_K, rows, cols)), 0u);
            REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, raw_zero, 0u, rows, cols, rep).ok());
            CHECK(compute_tile32x256_fp8_w_scale(QuantId::Q4_K, rep, rows, cols) == 1.0f);

            // Small transformer weights (d = 0.002, sc = 10 -> max ~ 0.3) -> scale = 512.0f
            std::vector<uint8_t> raw_small = raw_zero;
            for (uint32_t r = 0u; r < rows; ++r) {
                uint8_t* blk = raw_small.data() + static_cast<size_t>(r) * rb;
                put_le16(blk + 0, f32_to_f16(0.002f));
                put_le16(blk + 2, f32_to_f16(0.005f));
                for (int j = 0; j < 4; ++j) {
                    blk[4 + j]     = 10u;
                    blk[4 + 4 + j] = 10u;
                }
            }
            REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, raw_small, 0u, rows, cols, rep).ok());
            const float s_small = compute_tile32x256_fp8_w_scale(QuantId::Q4_K, rep, rows, cols);
            CHECK(s_small >= 256.0f);
            CHECK(s_small <= 1024.0f);

            // Outlier row (d = 0.25, sc = 63 -> max ~ 236) -> power-of-2 scale == 1.0f
            put_le16(raw_small.data() + 0, f32_to_f16(0.25f));
            raw_small[4] = 63u;
            REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::Q4_K, raw_small, 0u, rows, cols, rep).ok());
            const float s_out = compute_tile32x256_fp8_w_scale(QuantId::Q4_K, rep, rows, cols);
            CHECK(s_out == 1.0f);
        }

        // Q8_0: normal & zero
        {
            const uint32_t rows = 32u;
            const uint32_t cols = 256u;
            const uint64_t rb   = raw_gguf_row_bytes(QuantId::Q8_0, cols);
            std::vector<uint8_t> raw(static_cast<size_t>(rb * rows), 0u);
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    put_le16(raw.data() + static_cast<size_t>(r) * rb + b * 34u, f32_to_f16(0.01f));
                }
            }
            std::vector<uint8_t> rep(static_cast<size_t>(repacked_matrix_bytes(QuantId::Q8_0, rows, cols)), 0u);
            REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::Q8_0, raw, 0u, rows, cols, rep).ok());
            const float s_q8 = compute_tile32x256_fp8_w_scale(QuantId::Q8_0, rep, rows, cols);
            CHECK(s_q8 == 128.0f);
        }

        // MXFP4: normal
        {
            const uint32_t rows = 32u;
            const uint32_t cols = 256u;
            const uint64_t rb   = raw_gguf_row_bytes(QuantId::MXFP4, cols);
            std::vector<uint8_t> raw(static_cast<size_t>(rb * rows), 0u);
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t b = 0u; b < cols / 32u; ++b) {
                    raw[static_cast<size_t>(r) * rb + b * 17u] = 123u; // e8m0_half = 0.03125 -> max = 0.375
                }
            }
            std::vector<uint8_t> rep(static_cast<size_t>(repacked_matrix_bytes(QuantId::MXFP4, rows, cols)), 0u);
            REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::MXFP4, raw, 0u, rows, cols, rep).ok());
            const float s_mx = compute_tile32x256_fp8_w_scale(QuantId::MXFP4, rep, rows, cols);
            CHECK(s_mx == 512.0f);
        }

        // CAT1-HIGH-2 equal-citizenship matrix: exercise compute_tile32x256_fp8_w_scale() across
        // ALL 33 active Tier-A quants (non-zero valid 33x256 matrices with partial tail tile,
        // plus all-zero 32x256 matrices -> 1.0f, non-multiple-of-256 F16/BF16 with NaN/Inf, and clamps).
        {
            uint32_t seed = 0x51A7E101u;
            for (QuantId q : kAllTierAQuantIds) {
                CAPTURE(quant_id_name(q));
                // 1) All-zero 32x256 -> exact 1.0f fallback
                {
                    const uint32_t rows = 32u;
                    const uint32_t cols = 256u;
                    std::vector<uint8_t> zero_rep(static_cast<size_t>(repacked_matrix_bytes(q, rows, cols)), 0u);
                    CHECK(compute_tile32x256_fp8_w_scale(q, zero_rep, rows, cols) == 1.0f);
                }

                // 2) Non-zero synthetic 33x256 matrix (tests full 32-row tile + 1-row partial tail tile!)
                {
                    const uint32_t rows = 33u;
                    const uint32_t cols = 256u;
                    const auto raw = make_synthetic_gguf_matrix(q, rows, cols, seed);
                    seed += 7919u;
                    std::vector<uint8_t> rep(static_cast<size_t>(repacked_matrix_bytes(q, rows, cols)), 0u);
                    REQUIRE(repack_gguf_rows_to_tile32x256(q, raw, 0u, rows, cols, rep).ok());
                    const float s = compute_tile32x256_fp8_w_scale(q, rep, rows, cols);
                    CHECK(std::isfinite(s));
                    CHECK(s >= std::ldexp(1.0f, -12));
                    CHECK(s <= 16384.0f);
                    int exp = 0;
                    CHECK(std::frexp(s, &exp) == 0.5f); // Strict IEEE-754 power of two!
                    if (q == QuantId::FP8) {
                        CHECK(s == 1.0f);
                    }
                }
            }

            // 3) F16 & BF16 non-multiple-of-256 cols (33x264) + NaN/Inf filtering + extreme exponent clamps
            for (QuantId q : {QuantId::F16, QuantId::BF16}) {
                CAPTURE(quant_id_name(q));
                const uint32_t rows = 33u;
                const uint32_t cols = 264u;
                const uint64_t rb   = raw_gguf_row_bytes(q, cols);
                std::vector<uint8_t> raw(static_cast<size_t>(rb * rows), 0u);
                const uint16_t val_bits = (q == QuantId::BF16) ? f32_to_bf16(0.5f) : f32_to_f16(0.5f);
                const uint16_t nan_bits = (q == QuantId::BF16) ? uint16_t{0x7FC0u} : uint16_t{0x7E00u};
                const uint16_t inf_bits = (q == QuantId::BF16) ? uint16_t{0x7F80u} : uint16_t{0x7C00u};
                put_le16(raw.data() + 0u, val_bits);
                put_le16(raw.data() + 2u, nan_bits);
                put_le16(raw.data() + 4u, inf_bits);
                put_le16(raw.data() + static_cast<size_t>(32u) * rb + 260u * 2u, val_bits);
                std::vector<uint8_t> rep(static_cast<size_t>(repacked_matrix_bytes(q, rows, cols)), 0u);
                REQUIRE(repack_gguf_rows_to_tile32x256(q, raw, 0u, rows, cols, rep).ok());
                // NaN/Inf ignored -> max_abs == 0.5f -> 240 / 0.5 = 480 -> floor pow2 = 256.0f
                CHECK(compute_tile32x256_fp8_w_scale(q, rep, rows, cols) == 256.0f);

                // Extreme tiny finite weight -> clamped at +14 (16384.0f)
                std::fill(raw.begin(), raw.end(), uint8_t{0u});
                const uint16_t tiny_bits = (q == QuantId::BF16) ? f32_to_bf16(1e-7f) : uint16_t{0x0001u};
                put_le16(raw.data(), tiny_bits);
                REQUIRE(repack_gguf_rows_to_tile32x256(q, raw, 0u, rows, cols, rep).ok());
                CHECK(compute_tile32x256_fp8_w_scale(q, rep, rows, cols) == 16384.0f);

                // Extreme large finite weight -> clamped at -12 (1/4096) for BF16, <= 1.0f for F16
                std::fill(raw.begin(), raw.end(), uint8_t{0u});
                const uint16_t huge_bits = (q == QuantId::BF16) ? f32_to_bf16(1e9f) : f32_to_f16(65504.0f);
                put_le16(raw.data(), huge_bits);
                REQUIRE(repack_gguf_rows_to_tile32x256(q, raw, 0u, rows, cols, rep).ok());
                const float s_huge = compute_tile32x256_fp8_w_scale(q, rep, rows, cols);
                CHECK(s_huge <= 0.01f);
                if (q == QuantId::BF16) {
                    CHECK(s_huge == std::ldexp(1.0f, -12));
                }
            }

            // 4) Partial-column tail truncation in dequantize_tile32x256_row_f32 across ALL 33 Tier-A quants
            //    (verifies cols=1 and cols=255 match cols=256 bit-for-bit without out-of-bounds writes,
            //     plus invalid-shape and undersized-buffer guards).
            {
                std::vector<uint8_t> dummy_rep(static_cast<size_t>(repacked_tile_bytes(QuantId::Q4_K)), 0u);
                std::vector<float>   dummy_dst(256u, 0.0f);
                CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, dummy_rep, 0u, 256u, 0u, dummy_dst).code ==
                      valinor::core::ErrorCode::InvalidArgument);
                CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, dummy_rep, 1u, 0u, 0u, dummy_dst).code ==
                      valinor::core::ErrorCode::InvalidArgument);
                CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, dummy_rep, 1u, 256u, 1u, dummy_dst).code ==
                      valinor::core::ErrorCode::InvalidArgument);
                std::vector<float> tiny_dst(4u, 0.0f);
                CHECK(dequantize_tile32x256_row_f32(QuantId::Q4_K, dummy_rep, 1u, 256u, 0u, tiny_dst).code ==
                      valinor::core::ErrorCode::InvalidArgument);

                uint32_t tail_seed = 0x7A110001u;
                for (QuantId q : kAllTierAQuantIds) {
                    CAPTURE(quant_id_name(q));
                    const auto raw = make_synthetic_gguf_matrix(q, 1u, 256u, tail_seed);
                    tail_seed += 3571u;
                    std::vector<uint8_t> rep(static_cast<size_t>(repacked_matrix_bytes(q, 1u, 256u)), 0u);
                    REQUIRE(repack_gguf_rows_to_tile32x256(q, raw, 0u, 1u, 256u, rep).ok());

                    std::vector<float> full_row(256u, 0.0f);
                    REQUIRE(dequantize_tile32x256_row_f32(q, rep, 1u, 256u, 0u, full_row).ok());

                    std::vector<float> one_col(1u, -999.0f);
                    REQUIRE(dequantize_tile32x256_row_f32(q, rep, 1u, 1u, 0u, one_col).ok());
                    CHECK(one_col[0] == full_row[0]);

                    std::vector<float> odd_cols(255u, -999.0f);
                    REQUIRE(dequantize_tile32x256_row_f32(q, rep, 1u, 255u, 0u, odd_cols).ok());
                    for (uint32_t c = 0u; c < 255u; ++c) {
                        CHECK(odd_cols[c] == full_row[c]);
                    }
                }
            }
        }
    }
}
