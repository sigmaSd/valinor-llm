#include <doctest.h>

#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/reference_cpu.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine::kernels;
using namespace valinor::engine::runtime;

namespace {

uint32_t next_xorshift(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

float rand_signed(uint32_t& rng, float scale) noexcept {
    return (static_cast<int32_t>(next_xorshift(rng) % 2001u) - 1000) * 0.001f * scale;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Split-Scale Planar Paged KV Cache Geometry & 16-Byte Alignment (Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("KvLayout: 6-type Pareto frontier geometry, 16B alignment invariants, and parsing") {
    for (KvDtype dt : kAllKvDtypes) {
        CHECK(is_valid_kv_dtype(dt));
        const std::string_view name = kv_dtype_name(dt);
        CHECK(name != "unknown");
        CHECK(parse_kv_dtype(name) == dt);
        CHECK(kv_dtype_bits_per_weight(dt) > 0.0f);

        for (uint32_t D : {32u, 64u, 128u, 256u}) {
            const uint32_t lo_tok = kv_token_lo_bytes(dt, D);
            const uint32_t hi_tok = kv_token_hi_bytes(dt, D);
            const uint32_t sc_tok = kv_token_scale_bytes(dt, D);
            const uint32_t pl_sl  = kv_payload_slab_bytes(dt, D);
            const uint32_t sc_sl  = kv_scale_slab_bytes(dt, D);
            const uint32_t hb     = kv_head_block_bytes(dt, D);
            const uint64_t blk    = kv_block_bytes(dt, 4u, D);

            CHECK(lo_tok > 0u);
            CHECK((lo_tok % kKvSlabAlign) == 0u); // 16B-aligned per token for uint4 loads!
            CHECK((pl_sl % kKvSlabAlign) == 0u);
            CHECK((sc_sl % kKvSlabAlign) == 0u);
            CHECK((hb % kKvSlabAlign) == 0u);
            CHECK(hb == pl_sl + sc_sl);
            CHECK(blk == 4ull * hb);

            if (dt == KvDtype::F16) {
                CHECK(sc_tok == 0u);
                CHECK(hi_tok == 0u);
            } else if (dt == KvDtype::Fp8 || dt == KvDtype::Q8) {
                CHECK(kv_scale_elem_bytes(dt) == 2u);
                CHECK(hi_tok == 0u);
            } else {
                CHECK(kv_scale_elem_bytes(dt) == 4u);
                if (dt == KvDtype::Q6) {
                    CHECK(hi_tok == D / 4u);
                } else if (dt == KvDtype::Q5) {
                    CHECK(hi_tok == D / 8u);
                } else {
                    CHECK(hi_tok == 0u);
                }
            }

            // Verify every token's primary payload offset is 16B-aligned
            for (uint32_t tok = 0; tok < kKvBlockSize; ++tok) {
                const uint64_t off_lo = kv_payload_offset(dt, 4u, D, 2u, 3u, tok);
                CHECK((off_lo % kKvSlabAlign) == 0u);
                const uint64_t off_hi = kv_hi_payload_offset(dt, 4u, D, 2u, 3u, tok);
                if (hi_tok > 0u) {
                    CHECK(off_hi > off_lo);
                } else {
                    CHECK(off_hi == 0u);
                }
                const uint64_t off_sc = kv_scale_offset(dt, 4u, D, 2u, 3u, tok);
                if (sc_tok > 0u) {
                    CHECK(off_sc >= 2ull * blk + 3ull * hb + pl_sl);
                } else {
                    CHECK(off_sc == 0u);
                }
            }
        }
    }

    // Exact D=128 byte checks
    CHECK(kv_head_block_bytes(KvDtype::F16, 128u) == 4096u);
    CHECK(kv_head_block_bytes(KvDtype::Fp8, 128u) == 2176u);
    CHECK(kv_head_block_bytes(KvDtype::Q8,  128u) == 2176u);
    CHECK(kv_head_block_bytes(KvDtype::Q6,  128u) == 1792u);
    CHECK(kv_head_block_bytes(KvDtype::Q5,  128u) == 1536u);
    CHECK(kv_head_block_bytes(KvDtype::Q4,  128u) == 1280u);

    // Aliases & invalid inputs
    CHECK(parse_kv_dtype("FP16") == KvDtype::F16);
    CHECK(parse_kv_dtype("E4M3") == KvDtype::Fp8);
    CHECK(parse_kv_dtype("fp8_e4m3") == KvDtype::Fp8);
    CHECK(parse_kv_dtype("Q8_0") == KvDtype::Q8);
    CHECK(parse_kv_dtype("Q6") == KvDtype::Q6);
    CHECK(parse_kv_dtype("Q5") == KvDtype::Q5);
    CHECK(parse_kv_dtype("Q4") == KvDtype::Q4);
    CHECK(parse_kv_dtype("invalid") == KvDtype::Unknown);
    CHECK(kv_dtype_name(KvDtype::Unknown) == "unknown");
    CHECK_FALSE(is_valid_kv_dtype(KvDtype::Unknown));
    CHECK(kv_dtype_bits_per_weight(KvDtype::Unknown) == 0.0f);
    CHECK(kv_scale_elem_bytes(KvDtype::Unknown) == 0u);

    // Invalid geometry returns 0
    CHECK(kv_token_lo_bytes(KvDtype::Unknown, 128u) == 0u);
    CHECK(kv_token_lo_bytes(KvDtype::F16, 0u) == 0u);
    CHECK(kv_token_lo_bytes(KvDtype::F16, 48u) == 0u);
    CHECK(kv_token_hi_bytes(KvDtype::Q6, 48u) == 0u);
    CHECK(kv_token_scale_bytes(KvDtype::Q8, 48u) == 0u);
    CHECK(kv_payload_slab_bytes(KvDtype::Q4, 0u) == 0u);
    CHECK(kv_scale_slab_bytes(KvDtype::Q4, 0u) == 0u);
    CHECK(kv_head_block_bytes(KvDtype::Unknown, 128u) == 0u);
    CHECK(kv_block_bytes(KvDtype::F16, 0u, 128u) == 0u);
    CHECK(kv_block_bytes(KvDtype::F16, 2u, 48u) == 0u);
    CHECK(kv_payload_offset(KvDtype::F16, 0u, 128u, 0u, 0u, 0u) == 0u);
    CHECK(kv_payload_offset(KvDtype::F16, 2u, 48u, 0u, 0u, 0u) == 0u);
    CHECK(kv_payload_offset(KvDtype::F16, 2u, 128u, 0u, 2u, 0u) == 0u);
    CHECK(kv_payload_offset(KvDtype::F16, 2u, 128u, 0u, 0u, 16u) == 0u);
    CHECK(kv_hi_payload_offset(KvDtype::Q6, 0u, 128u, 0u, 0u, 0u) == 0u);
    CHECK(kv_hi_payload_offset(KvDtype::Q6, 2u, 128u, 0u, 2u, 0u) == 0u);
    CHECK(kv_hi_payload_offset(KvDtype::Q6, 2u, 128u, 0u, 0u, 16u) == 0u);
    CHECK(kv_scale_offset(KvDtype::Q8, 0u, 128u, 0u, 0u, 0u) == 0u);
    CHECK(kv_scale_offset(KvDtype::Q8, 2u, 128u, 0u, 2u, 0u) == 0u);
    CHECK(kv_scale_offset(KvDtype::Q8, 2u, 128u, 0u, 0u, 16u) == 0u);
}

// ---------------------------------------------------------------------------
// 2. OCP FP8 E4M3FN Edge Cases & All-6 KvDtype Round-Trip Accuracy (Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("KvLayout: OCP FP8 E4M3FN exact edge cases and all-6 KvDtype encode/decode accuracy") {
    // Signed zeros
    CHECK(f32_to_fp8_e4m3(0.0f) == 0x00u);
    CHECK(f32_to_fp8_e4m3(-0.0f) == 0x80u);
    CHECK(fp8_e4m3_to_f32(0x00u) == 0.0f);
    CHECK(std::signbit(fp8_e4m3_to_f32(0x80u)));

    // Subnormals, rounding to min normal, normals, saturation, NaN
    CHECK(f32_to_fp8_e4m3(1.0f / 512.0f) == 0x01u);
    CHECK(fp8_e4m3_to_f32(0x01u) == doctest::Approx(1.0f / 512.0f));
    CHECK(f32_to_fp8_e4m3(-7.0f / 512.0f) == 0x87u);
    CHECK(fp8_e4m3_to_f32(0x87u) == doctest::Approx(-7.0f / 512.0f));
    // Subnormal midpoint tie-to-even (0.5 -> 0 even, 1.5 -> 2 even) and rounding up to min normal 2^-6 = 0x08
    CHECK(f32_to_fp8_e4m3(0.5f / 512.0f) == 0x00u);
    CHECK(f32_to_fp8_e4m3(1.5f / 512.0f) == 0x02u);
    CHECK(f32_to_fp8_e4m3(7.6f / 512.0f) == 0x08u);
    CHECK(fp8_e4m3_to_f32(0x08u) == doctest::Approx(1.0f / 64.0f));
    // Normal exact round-trip, tie-to-even, and normal mantissa carry
    CHECK(f32_to_fp8_e4m3(1.0f) == 0x38u);
    CHECK(fp8_e4m3_to_f32(0x38u) == 1.0f);
    CHECK(f32_to_fp8_e4m3(1.0f + 0.0625f) == 0x38u);   // Exact midpoint between m=0 (even) and m=1 -> 0x38
    CHECK(f32_to_fp8_e4m3(1.125f + 0.0625f) == 0x3Au); // Exact midpoint between m=1 (odd) and m=2 -> 0x3A
    CHECK(f32_to_fp8_e4m3(1.99f) == 0x40u); // Rounds up to 2.0 (carry into exponent)
    CHECK(fp8_e4m3_to_f32(0x40u) == 2.0f);
    // Max normal 448.0 & saturation (447.9 rounds to e=15,m=7 -> clamped to max finite 0x7E)
    CHECK(f32_to_fp8_e4m3(448.0f) == 0x7Eu);
    CHECK(fp8_e4m3_to_f32(0x7Eu) == 448.0f);
    CHECK(f32_to_fp8_e4m3(447.9f) == 0x7Eu);
    CHECK(f32_to_fp8_e4m3(447.0f) == 0x7Eu);
    CHECK(f32_to_fp8_e4m3(9999.0f) == 0x7Eu);
    CHECK(f32_to_fp8_e4m3(-std::numeric_limits<float>::infinity()) == 0xFEu);
    // NaN
    CHECK(std::isnan(fp8_e4m3_to_f32(0x7Fu)));
    CHECK(std::isnan(fp8_e4m3_to_f32(f32_to_fp8_e4m3(std::numeric_limits<float>::quiet_NaN()))));

    // All-6 KvDtype accuracy on normal + asymmetric outlier K vector + tiny/zero vectors
    constexpr uint32_t kHeads = 2u;
    constexpr uint32_t kDim   = 128u;
    uint32_t rng = 0x12345678u;
    std::vector<float> vec_normal(kDim);
    std::vector<float> vec_outlier(kDim);
    std::vector<float> vec_tiny(kDim, 0.0f);
    std::vector<float> vec_zero(kDim, 0.0f);
    for (uint32_t i = 0; i < kDim; ++i) {
        vec_normal[i]  = rand_signed(rng, 2.0f);
        // Asymmetric shifted distribution with an outlier (tests asymmetric (scale, min) advantage!)
        vec_outlier[i] = 10.0f + rand_signed(rng, 1.5f);
    }
    vec_outlier[5] = 28.0f;
    vec_tiny[0]    = 1e-6f;
    vec_tiny[1]    = -1e-6f;

    const float max_err_tol[6] = {0.005f, 0.16f, 0.025f, 0.05f, 0.09f, 0.19f};
    const float outlier_tol[6] = {0.02f,  1.8f,  0.25f,  0.35f, 0.65f, 1.40f};

    for (size_t idx = 0; idx < kAllKvDtypes.size(); ++idx) {
        const KvDtype dt = kAllKvDtypes[idx];
        const uint64_t blk_bytes = kv_block_bytes(dt, kHeads, kDim);
        std::vector<uint8_t> pool(static_cast<size_t>(blk_bytes * 2u), 0u);
        std::vector<float>   out(kDim, 0.0f);

        REQUIRE(kv_quantize_vec_cpu(dt, kHeads, kDim, 1u, 1u, 7u, vec_normal, pool).ok());
        REQUIRE(kv_dequantize_vec_cpu(dt, kHeads, kDim, 1u, 1u, 7u, pool, out).ok());
        float max_err = 0.0f;
        for (uint32_t i = 0; i < kDim; ++i) {
            max_err = std::max(max_err, std::fabs(out[i] - vec_normal[i]));
        }
        CHECK_MESSAGE(max_err <= max_err_tol[idx], "dtype=" << kv_dtype_name(dt) << " max_err=" << max_err);

        // Outlier shifted K vector
        REQUIRE(kv_quantize_vec_cpu(dt, kHeads, kDim, 0u, 0u, 3u, vec_outlier, pool).ok());
        REQUIRE(kv_dequantize_vec_cpu(dt, kHeads, kDim, 0u, 0u, 3u, pool, out).ok());
        float max_out_err = 0.0f;
        for (uint32_t i = 0; i < kDim; ++i) {
            max_out_err = std::max(max_out_err, std::fabs(out[i] - vec_outlier[i]));
        }
        CHECK_MESSAGE(max_out_err <= outlier_tol[idx], "outlier dtype=" << kv_dtype_name(dt) << " err=" << max_out_err);

        // Copy slot across blocks and verify exact round-trip
        REQUIRE(kv_copy_slot_cpu(dt, kHeads, kDim, 0u, 3u, 1u, 12u, 0u, pool).ok());
        std::vector<float> out_copy(kDim, 0.0f);
        REQUIRE(kv_dequantize_vec_cpu(dt, kHeads, kDim, 1u, 0u, 12u, pool, out_copy).ok());
        CHECK(std::memcmp(out.data(), out_copy.data(), kDim * sizeof(float)) == 0);
        // Same-slot copy is a clean no-op
        REQUIRE(kv_copy_slot_cpu(dt, kHeads, kDim, 1u, 12u, 1u, 12u, 0u, pool).ok());

        // Tiny subnormal scale safety & all-zero stability
        REQUIRE(kv_quantize_vec_cpu(dt, kHeads, kDim, 0u, 1u, 0u, vec_tiny, pool).ok());
        REQUIRE(kv_dequantize_vec_cpu(dt, kHeads, kDim, 0u, 1u, 0u, pool, out).ok());
        for (float v : out) {
            CHECK(std::isfinite(v));
        }
        REQUIRE(kv_quantize_vec_cpu(dt, kHeads, kDim, 0u, 1u, 1u, vec_zero, pool).ok());
        REQUIRE(kv_dequantize_vec_cpu(dt, kHeads, kDim, 0u, 1u, 1u, pool, out).ok());
        for (float v : out) {
            CHECK(v == 0.0f);
        }
    }

    // Error handling paths for kv_quantize/dequantize/copy
    std::vector<uint8_t> small_pool(16u, 0u);
    std::vector<float>   short_vec(16u, 0.0f);
    CHECK_FALSE(kv_quantize_vec_cpu(KvDtype::Unknown, 1u, 64u, 0u, 0u, 0u, vec_zero, small_pool).ok());
    CHECK_FALSE(kv_quantize_vec_cpu(KvDtype::F16, 1u, 64u, 0u, 0u, 0u, short_vec, small_pool).ok());
    CHECK_FALSE(kv_quantize_vec_cpu(KvDtype::F16, 1u, 64u, 0u, 0u, 0u, vec_zero, small_pool).ok());
    CHECK_FALSE(kv_dequantize_vec_cpu(KvDtype::Unknown, 1u, 64u, 0u, 0u, 0u, small_pool, vec_zero).ok());
    CHECK_FALSE(kv_dequantize_vec_cpu(KvDtype::F16, 1u, 64u, 0u, 0u, 0u, small_pool, short_vec).ok());
    CHECK_FALSE(kv_dequantize_vec_cpu(KvDtype::F16, 1u, 64u, 0u, 0u, 0u, small_pool, vec_zero).ok());
    CHECK_FALSE(kv_copy_slot_cpu(KvDtype::Unknown, 1u, 64u, 0u, 0u, 0u, 1u, 0u, small_pool).ok());
    CHECK_FALSE(kv_copy_slot_cpu(KvDtype::F16, 1u, 64u, 0u, 0u, 0u, 1u, 0u, small_pool).ok());
}

// ---------------------------------------------------------------------------
// 3. Split-KV / VTopK Planning, Compaction No-Op & Philox4x32 RNG (Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("Kernels Planning: split-KV selector, VTopK block selector, compact noop, and Philox4x32") {
    // Split-KV selector
    CHECK(select_paged_attention_splits(0u, 32u, 128u, 4096u) == 1u);
    CHECK(select_paged_attention_splits(129u, 32u, 128u, 4096u) == 1u); // Large prefill (>128) always 1
    CHECK(select_paged_attention_splits(17u, 32u, 128u, 1024u) == 1u);  // Warm small prefill short KV (<2048) -> 1
    // CAT5-R2-H1(b): Warm small-prefill split-KV (17 <= T <= 128, n_kv >= 2048) saturates WGPs within T=16 scratch!
    CHECK(select_paged_attention_splits(24u, 32u, 128u, 8192u, 0u, 32u) == 16u);
    CHECK(select_paged_attention_splits(64u, 32u, 128u, 8192u, 0u, 32u) == 8u);
    CHECK(select_paged_attention_splits(117u, 32u, 128u, 16384u, 0u, 32u) == 4u);
    CHECK(select_paged_attention_splits(24u, 16u, 128u, 16384u, 0u, 42u) == 21u);
    CHECK(paged_attention_required_scratch_bytes(117u, 32u, 128u, 16384u, 0u, 32u) <=
          paged_attention_required_scratch_bytes(16u, 32u, 128u, 16384u, 0u, 32u));
    CHECK(select_paged_attention_splits(1u, 32u, 128u, 128u) == 1u);   // Short KV
    // WMMA decode (T in [8, 16], D in {64, 128}): smooth Split-KV scaling
    //   <= 1024 KV (64 blocks): 1 split (dsplit, zero merge overhead)
    //   >= 2048 KV (incl. 2048 SWA!): pipelined gqa8 with WGP-aligned exact wave multiples when wgp_count > 0
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 512u) == 1u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 1024u) == 1u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 2048u) == 8u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 4096u) == 16u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 8192u) == 32u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 32768u) == 32u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 49152u) == 32u);
    // TP=2 shard (n_head_q = 16) and T=8 / D=64 also scale smoothly!
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 1024u) == 1u);
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 2048u) == 8u);
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 4096u) == 16u);
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 32768u) == 32u);
    // WGP-aligned exact wave multiples (CAT3-BLOCKER-3 / CAT5-B2):
    //   - SWA 2048 (128 blocks) -> pipelined gqa8 (1 exact wave; TP=2 clamped to 32 splits = 4 blocks/split!)
    //   - Full-Attn 32K (42-WGP RX 7900 XT): 1x -> 21 splits (84 WGs = 1.00 wave), TP=2 -> 42 splits (84 WGs = 1.00 wave!)
    //   - Full-Attn 32K (32-WGP RX 9070 XT): 1x -> 32 splits (128 WGs = 2.00 waves), TP=2 -> 32 splits (64 WGs = 1.00 wave!)
    //   - Full-Attn 32K (48-WGP RX 7900 XTX): 1x -> 24 splits (96 WGs = 1.00 wave), TP=2 -> 48 splits (96 WGs = 1.00 wave!)
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 2048u,  0u, 42u) == 21u);
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 2048u,  0u, 42u) == 32u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 2048u,  0u, 32u) == 16u);
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 2048u,  0u, 32u) == 32u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 32768u, 0u, 42u) == 21u);
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 32768u, 0u, 42u) == 42u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 32768u, 0u, 32u) == 32u);
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 32768u, 0u, 32u) == 32u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 32768u, 0u, 48u) == 24u);
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 32768u, 0u, 48u) == 48u);
    CHECK(select_paged_attention_splits(16u, 16u, 128u, 32768u, 42u, 42u) == 42u);
    CHECK(select_paged_attention_splits(8u,  32u, 64u,  4096u) == 16u);
    CHECK(select_paged_attention_splits(16u, 32u, 128u, 4096u, 1u) == 1u); // Override honored
    CHECK(paged_attention_required_scratch_bytes(16u, 32u, 128u, 1024u) == 0u);
    CHECK(paged_attention_required_scratch_bytes(16u, 32u, 128u, 2048u) > 0u);
    CHECK(paged_attention_required_scratch_bytes(16u, 32u, 128u, 32768u) > 0u);
    CHECK(paged_attention_required_scratch_bytes(16u, 16u, 128u, 32768u, 0u, 42u) > 0u);
    // T=1 non-speculative decode remains unchanged
    CHECK(select_paged_attention_splits(1u, 32u, 128u, 3584u) == 8u);
    CHECK(select_paged_attention_splits(1u, 32u, 128u, 3584u, 6u) == 6u);
    CHECK(select_paged_attention_splits(1u, 32u, 128u, 3584u, 99u) == 32u); // Clamped to max 32
    CHECK(paged_attention_required_scratch_bytes(1u, 32u, 128u, 128u) == 0u);
    const size_t sc_bytes = paged_attention_required_scratch_bytes(1u, 32u, 128u, 3584u);
    CHECK(sc_bytes > 0u);
    CHECK((sc_bytes % 256u) == 0u);

    // Compact tail no-op detection
    const std::vector<int32_t> spine  = {0, 1, 2, 3};
    const std::vector<int32_t> branch = {0, 2, 5};
    CHECK(kv_compact_tail_is_noop(spine));
    CHECK(kv_compact_tail_is_noop({}));
    CHECK_FALSE(kv_compact_tail_is_noop(branch));

    // VTopK block & scratch planning
    CHECK(select_vtopk_num_blocks(1024u) == 1u);
    CHECK(select_vtopk_num_blocks(4096u) == 1u);
    CHECK(select_vtopk_num_blocks(202048u) == 50u);
    CHECK(select_vtopk_num_blocks(1000000u) == 64u);
    CHECK(vtopk_local_required_scratch_bytes(0u, 202048u) == 0u);
    CHECK(vtopk_local_required_scratch_bytes(4u, 0u) == 0u);
    CHECK(vtopk_local_required_scratch_bytes(4u, 4096u) == 0u);
    const size_t vt_sc = vtopk_local_required_scratch_bytes(4u, 202048u);
    CHECK(vt_sc > 0u);
    CHECK((vt_sc % 256u) == 0u);

    // Philox4x32 determinism & strict open interval (0, 1)
    const auto a = philox4x32_10_cpu(42ull, 7ull, 0u);
    const auto b = philox4x32_10_cpu(42ull, 7ull, 0u);
    const auto c = philox4x32_10_cpu(42ull, 7ull, 1u);
    CHECK(a == b);
    CHECK(a != c);
    for (uint32_t i = 0; i < 128u; ++i) {
        const float u = philox_uniform_f32_cpu(0xDEADBEEFull, 12345ull, i);
        CHECK(u > 0.0f);
        CHECK(u < 1.0f);
        CHECK(std::isfinite(-std::log(-std::log(u))));
    }
}

// ---------------------------------------------------------------------------
// 4. Golden CPU References: MTurn, QkvPrep, PagedAttention, Compaction, TP & DFS Sampler
// ---------------------------------------------------------------------------
TEST_CASE("ReferenceCPU: m_turn, softcap, qkv_prep, paged_attention, compaction, tp_add_peer, grammar, vtopk, DFS sampler") {
    // --- m_turn (all combinations + empty no-op) ---
    {
        cpu_reference_m_turn({}, {}, {}, {}, {}, {}, {}, 0u, 0u, 1e-6f, false);
        cpu_reference_m_turn({}, {}, {}, {}, {}, {}, {}, 1u, 0u, 1e-6f, false);
        std::vector<float>    res = {1.0f, -2.0f, 3.0f, -4.0f};
        std::vector<float>    del = {0.5f, 0.5f, -0.5f, -0.5f};
        std::vector<float>    pw  = {1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float>    pre = {2.0f, 2.0f, 2.0f, 2.0f};
        std::vector<uint16_t> tap16(4u, 0u);
        std::vector<float>    tap32(4u, 0.0f);
        std::vector<uint16_t> out16(4u, 0u);

        cpu_reference_m_turn(res, del, pw, tap16, tap32, pre, out16, 1u, 4u, 1e-6f, true);
        CHECK(tap32[0] == doctest::Approx(2.0f).epsilon(1e-4f));
        CHECK(f16_to_f32(tap16[0]) == doctest::Approx(2.0f).epsilon(1e-2f));
        CHECK(std::isfinite(f16_to_f32(out16[0])));

        // Delta add without post-norm, capture_taps=false with non-empty tap buffers, empty norm_out_f16
        cpu_reference_m_turn(res, del, {}, tap16, tap32, {}, {}, 1u, 4u, 1e-6f, false);
        // Direct cast without pre_norm and without delta
        std::vector<uint16_t> out_direct(4u, 0u);
        cpu_reference_m_turn(res, {}, {}, {}, {}, {}, out_direct, 1u, 4u, 1e-6f, false);
        CHECK(f16_to_f32(out_direct[0]) == doctest::Approx(res[0]).epsilon(1e-2f));
    }

    // --- logit scale + softcap ---
    {
        std::vector<float> logits = {0.0f, 15.0f, -60.0f};
        cpu_reference_logit_scale_softcap(logits, 2.0f, 0.0f); // Scale only (no softcap)
        CHECK(logits[1] == 30.0f);
        cpu_reference_logit_scale_softcap(logits, 1.0f, 30.0f);
        CHECK(logits[0] == 0.0f);
        CHECK(logits[1] == doctest::Approx(30.0f * std::tanh(1.0f)).epsilon(1e-5f));
        CHECK(logits[2] == doctest::Approx(30.0f * std::tanh(-4.0f)).epsilon(1e-5f));
    }

    // --- qkv_prep + paged_attention + kv_compact_tail ---
    {
        constexpr uint32_t T     = 4u;
        constexpr uint32_t nHQ   = 4u;
        constexpr uint32_t nHKV  = 2u;
        constexpr uint32_t D     = 64u;
        const std::vector<int32_t> bt = {1, 0};
        std::vector<uint16_t> q_in(T * nHQ * D), k_in(T * nHKV * D), v_in(T * nHKV * D), q_out(T * nHQ * D);
        std::vector<uint16_t> gate(T * nHQ * D);
        std::vector<float> qnw(D, 1.0f), knw(D, 1.0f);
        uint32_t rng = 0x55AA1234u;
        for (auto& x : q_in) x = f32_to_f16(rand_signed(rng, 1.0f));
        for (auto& x : k_in) x = f32_to_f16(rand_signed(rng, 1.0f));
        for (auto& x : v_in) x = f32_to_f16(rand_signed(rng, 1.0f));
        for (auto& x : gate) x = f32_to_f16(rand_signed(rng, 2.0f));
        gate[0] = f32_to_f16(-100.0f); // Exercises safe_sigmoid clamp < -88
        gate[1] = f32_to_f16(100.0f);  // Exercises safe_sigmoid clamp > +88

        std::vector<uint8_t> k_pool(static_cast<size_t>(kv_block_bytes(KvDtype::Q6, nHKV, D) * 2u), 0u);
        std::vector<uint8_t> v_pool(static_cast<size_t>(kv_block_bytes(KvDtype::Q5, nHKV, D) * 2u), 0u);

        // NeoX with write_slots (including one negative dummy slot skipped)
        const std::vector<int32_t> wslots = {14, 15, 16, -1};
        const std::vector<int32_t> pos    = {14, 15, 16, 16};
        REQUIRE(cpu_reference_qkv_prep(
            q_in, k_in, v_in, q_out, k_pool, v_pool, qnw, knw, bt, wslots, pos,
            T, nHQ, nHKV, D, 32u, 0u, 2u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());

        // Interleaved mode on sequential slots
        REQUIRE(cpu_reference_qkv_prep(
            q_in, k_in, v_in, q_out, k_pool, v_pool, {}, {}, bt, {}, {},
            T, nHQ, nHKV, D, 0u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::Interleaved, KvDtype::Q6, KvDtype::Q5).ok());

        // Causal + SWA + Gate attention
        std::vector<float> attn_out(T * nHQ * D, 0.0f);
        REQUIRE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, gate, bt, {}, T, nHQ, nHKV, D, T, 0u, 2u, 0u, 0.0f, true,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        CHECK(attn_out[0] == 0.0f); // sigmoid(-100) == 0

        // Tree mask attention (including masked dummy token 3 with mask=0 -> 0 output, no NaN)
        const std::vector<uint32_t> tmask = {0b0001u, 0b0011u, 0b0101u, 0u};
        REQUIRE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, {}, bt, tmask, T, nHQ, nHKV, D, T, 0u, 0u, 0u, 0.125f, false,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        CHECK(attn_out[3u * nHQ * D] == 0.0f);

        // Compact tail across block boundary & no-op & empty & error propagation
        const std::array<int32_t, 2> noop_slots   = {0, 1};
        const std::array<int32_t, 2> branch_slots = {0, 2};
        REQUIRE(cpu_reference_kv_compact_tail(k_pool, v_pool, bt, {}, 0u, nHKV, D, 0u, KvDtype::Q6, KvDtype::Q5).ok());
        REQUIRE(cpu_reference_kv_compact_tail(k_pool, v_pool, bt, noop_slots, 0u, nHKV, D, 0u, KvDtype::Q6, KvDtype::Q5).ok());
        REQUIRE(cpu_reference_kv_compact_tail(k_pool, v_pool, bt, branch_slots, 0u, nHKV, D, 0u, KvDtype::Q6, KvDtype::Q5).ok());
        std::vector<uint8_t> tiny_pool(4u, 0u);
        CHECK_FALSE(cpu_reference_kv_compact_tail(tiny_pool, v_pool, bt, branch_slots, 0u, nHKV, D, 0u, KvDtype::Q6, KvDtype::Q5).ok());
        CHECK_FALSE(cpu_reference_kv_compact_tail(k_pool, tiny_pool, bt, branch_slots, 0u, nHKV, D, 0u, KvDtype::Q6, KvDtype::Q5).ok());

        // Error & edge paths for qkv_prep & paged_attention
        REQUIRE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, k_pool, v_pool, {}, {}, bt, {}, {},
            0u, nHQ, nHKV, D, 0u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());
        CHECK_FALSE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, k_pool, v_pool, {}, {}, bt, {}, {},
            1u, 0u, nHKV, D, 0u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());
        CHECK_FALSE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, k_pool, v_pool, {}, {}, bt, {}, {},
            1u, nHQ, 0u, D, 0u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());
        CHECK_FALSE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, k_pool, v_pool, {}, {}, bt, {}, {},
            1u, nHQ, nHKV, 0u, 0u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());
        CHECK_FALSE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, k_pool, v_pool, {}, {}, bt, {}, {},
            1u, nHQ, nHKV, 48u, 0u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());
        CHECK_FALSE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, k_pool, v_pool, {}, {}, bt, {}, {},
            1u, nHQ, nHKV, D, D + 2u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());
        CHECK_FALSE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, k_pool, v_pool, {}, {}, bt, {}, {},
            1u, nHQ, nHKV, D, 33u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());
        CHECK_FALSE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, tiny_pool, v_pool, {}, {}, bt, {}, {},
            1u, nHQ, nHKV, D, 0u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());
        CHECK_FALSE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, k_pool, tiny_pool, {}, {}, bt, {}, {},
            1u, nHQ, nHKV, D, 0u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());
        // Negative write slot with empty positions exercises fallback to pos_base + t
        const std::array<int32_t, 1> neg_slot = {-1};
        REQUIRE(cpu_reference_qkv_prep(q_in, k_in, v_in, q_out, k_pool, v_pool, {}, {}, bt, neg_slot, {},
            1u, nHQ, nHKV, D, 0u, 0u, 0u, 1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::Q6, KvDtype::Q5).ok());

        REQUIRE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, {}, bt, {}, 0u, nHQ, nHKV, D, T, 0u, 0u, 0u, 0.0f, true,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        CHECK_FALSE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, {}, bt, {}, 1u, 0u, nHKV, D, T, 0u, 0u, 0u, 0.0f, true,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        CHECK_FALSE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, {}, bt, {}, 1u, nHQ, 0u, D, T, 0u, 0u, 0u, 0.0f, true,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        CHECK_FALSE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, {}, bt, {}, 1u, 3u, 2u, D, T, 0u, 0u, 0u, 0.0f, true,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        CHECK_FALSE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, {}, bt, {}, 1u, nHQ, nHKV, 0u, T, 0u, 0u, 0u, 0.0f, true,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        CHECK_FALSE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, {}, bt, {}, 1u, nHQ, nHKV, 48u, T, 0u, 0u, 0u, 0.0f, true,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        CHECK_FALSE(cpu_reference_paged_attention(
            q_out, tiny_pool, v_pool, {}, bt, {}, 1u, nHQ, nHKV, D, T, 0u, 0u, 0u, 0.0f, true,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        CHECK_FALSE(cpu_reference_paged_attention(
            q_out, k_pool, tiny_pool, {}, bt, {}, 1u, nHQ, nHKV, D, T, 0u, 0u, 0u, 0.0f, true,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        // Non-causal without tree mask + tree mask with n_kv < T
        REQUIRE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, {}, bt, {}, T, nHQ, nHKV, D, T, 0u, 0u, 0u, 0.0f, false,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
        REQUIRE(cpu_reference_paged_attention(
            q_out, k_pool, v_pool, {}, bt, tmask, T, nHQ, nHKV, D, 2u, 0u, 0u, 0u, 0.0f, false,
            KvDtype::Q6, KvDtype::Q5, attn_out).ok());
    }

    // --- tp_add_peer (FP16 & FP32, with/without post-norm & residual) ---
    {
        std::vector<float> p0 = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> p1 = {0.5f, -1.0f, 1.5f, -2.0f};
        std::vector<const float*> ptrs_f32 = {p0.data(), p1.data()};
        std::vector<float> res = {10.0f, 10.0f, 10.0f, 10.0f};
        std::vector<float> pw  = {1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> out32(4u, 0.0f);
        std::vector<uint16_t> out16(4u, 0u);
        cpu_reference_tp_add_peer(ptrs_f32, {}, pw, res, out32, out16, 1u, 4u, 1e-6f);
        CHECK(out32[0] == doctest::Approx(res[0]));
        CHECK(f16_to_f32(out16[0]) == doctest::Approx(res[0]).epsilon(1e-2f));

        std::vector<uint16_t> h0 = {f32_to_f16(1.0f), f32_to_f16(2.0f)};
        std::vector<uint16_t> h1 = {f32_to_f16(3.0f), f32_to_f16(-1.0f)};
        std::vector<const uint16_t*> ptrs_f16 = {h0.data(), h1.data()};
        std::vector<float> o2(2u, 0.0f);
        cpu_reference_tp_add_peer({}, ptrs_f16, {}, {}, o2, {}, 1u, 2u, 1e-6f);
        CHECK(o2[0] == doctest::Approx(4.0f));
        CHECK(o2[1] == doctest::Approx(1.0f));
        cpu_reference_tp_add_peer({}, ptrs_f16, {}, res, {}, {}, 1u, 2u, 1e-6f); // residual-only output
        cpu_reference_tp_add_peer({}, {}, {}, {}, {}, {}, 0u, 0u, 1e-6f);
        cpu_reference_tp_add_peer({}, {}, {}, {}, {}, {}, 1u, 0u, 1e-6f);
        cpu_reference_tp_add_peer({}, {}, {}, {}, {}, {}, 1u, 2u, 1e-6f);
    }

    // --- grammar bitmask (normal + full words + auto vocab_total + split-row offset + degenerate all-zero mask) ---
    {
        std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        std::vector<uint32_t> mask = {0b01010u}; // allow global tokens 1 and 3
        cpu_reference_apply_grammar_bitmask(logits, mask, 1u, 5u, 0u, 5u, 1u);
        CHECK(std::isinf(logits[0]));
        CHECK(logits[1] == 2.0f);
        CHECK(std::isinf(logits[2]));
        CHECK(logits[3] == 4.0f);
        CHECK(std::isinf(logits[4]));

        // Full 64-token mask (exercises full_words loop & rem_bits == 0 & vocab_total == 0 auto-default)
        std::vector<float> logits64(64u, 2.0f);
        std::vector<uint32_t> mask64 = {0xFFFFFFFFu, 0x00000001u};
        cpu_reference_apply_grammar_bitmask(logits64, mask64, 1u, 64u, 0u, 0u, 0u);
        CHECK(logits64[32] == 2.0f);
        CHECK(std::isinf(logits64[33]));

        // Degenerate all-zero mask preserves logits without NaN
        std::vector<float> logits2 = {1.0f, 2.0f, 3.0f};
        std::vector<uint32_t> zmask = {0u};
        cpu_reference_apply_grammar_bitmask(logits2, zmask, 1u, 3u, 0u, 3u, 0u);
        CHECK(logits2[0] == 1.0f);
        CHECK(logits2[1] == 2.0f);
        CHECK(logits2[2] == 3.0f);
        cpu_reference_apply_grammar_bitmask(logits2, {}, 0u, 0u, 0u, 0u, 0u);
        cpu_reference_apply_grammar_bitmask(logits2, zmask, 1u, 0u, 0u, 0u, 0u);
        cpu_reference_apply_grammar_bitmask(logits2, {}, 1u, 3u, 0u, 3u, 0u);
    }

    // --- vtopk local & merge ranks (ties, NaN, all -INF, multi-rank LSE exactness) ---
    {
        std::vector<float> full = {1.0f, 5.0f, 5.0f, -2.0f, 3.0f, std::numeric_limits<float>::quiet_NaN(), 5.0f, 0.0f};
        const VTopKRow full_ref = cpu_reference_vtopk_local_row(full, 0u, 4u);
        const VTopKRow r0       = cpu_reference_vtopk_local_row(std::span<const float>(full.data(), 4u), 0u, 4u);
        const VTopKRow r1       = cpu_reference_vtopk_local_row(std::span<const float>(full.data() + 4u, 4u), 4u, 4u);
        const VTopKRow merged   = cpu_reference_vtopk_merge_ranks_row(std::array<VTopKRow, 2>{r0, r1}, 4u);

        CHECK(merged.k == 4u);
        // Exact tie-breaking by lowest token ID: tokens 1, 2, 6 all have logit 5.0 -> order 1, 2, 6, 4!
        CHECK(merged.ids[0] == 1);
        CHECK(merged.ids[1] == 2);
        CHECK(merged.ids[2] == 6);
        CHECK(merged.ids[3] == 4);
        CHECK(merged.lse == doctest::Approx(full_ref.lse).epsilon(1e-5f));

        // All -INFINITY row & merging empty/invalid rank rows
        std::vector<float> all_ninf(4u, -std::numeric_limits<float>::infinity());
        const VTopKRow ninf_row = cpu_reference_vtopk_local_row(all_ninf, 0u, 4u);
        CHECK(ninf_row.sum_exp == 0.0f);
        CHECK(std::isinf(ninf_row.lse));
        VTopKRow invalid_ids_row = ninf_row;
        invalid_ids_row.ids[0] = -1;
        const VTopKRow merged_ninf = cpu_reference_vtopk_merge_ranks_row(std::array<VTopKRow, 2>{invalid_ids_row, ninf_row}, 4u);
        CHECK(std::isinf(merged_ninf.lse));

        // Empty inputs
        CHECK(cpu_reference_vtopk_local_row({}, 0u, 4u).k == 0u);
        CHECK(cpu_reference_vtopk_merge_ranks_row({}, 4u).k == 0u);
    }

    // --- DFS rejection & Gumbel-Max sampler (greedy spine, side-branch, stochastic, penalties) ---
    {
        // Tree: 0 (root) -> 1 (tok 10) -> 2 (tok 20); 0 -> 3 (side branch tok 30)
        std::vector<VTopKRow> rows(4u);
        auto make_row = [](std::initializer_list<std::pair<int32_t, float>> items) {
            VTopKRow r{};
            r.k = static_cast<uint32_t>(items.size());
            double m = -1e30;
            uint32_t idx = 0u;
            for (auto [id, l] : items) {
                r.ids[idx]    = id;
                r.logits[idx] = l;
                m             = std::max(m, static_cast<double>(l));
                ++idx;
            }
            double s = 0.0;
            for (uint32_t i = 0; i < r.k; ++i) s += std::exp(static_cast<double>(r.logits[i]) - m);
            r.max_logit = static_cast<float>(m);
            r.sum_exp   = static_cast<float>(s);
            r.lse       = static_cast<float>(m + std::log(s));
            return r;
        };

        rows[0] = make_row({{10, 6.0f}, {30, 5.0f}, {99, 1.0f}});
        rows[1] = make_row({{20, 7.0f}, {11, 2.0f}});
        rows[2] = make_row({{42, 8.0f}, {12, 1.0f}});
        rows[3] = make_row({{77, 9.0f}, {13, 1.0f}});

        const std::vector<int32_t> dtoks   = {0, 10, 20, 30};
        const std::vector<int32_t> parents = {-1, 0, 1, 0};
        const std::vector<float>   dprobs  = {1.0f, 0.6f, 0.7f, 0.3f};

        // Greedy primary spine acceptance: [10, 20, 42] at slots [0, 1, 2]
        CpuDfsSampleConfig cfg{};
        cfg.step_seq    = 5u;
        cfg.n_nodes     = 4u;
        cfg.temperature = 0.0f;
        const auto mb_spine = cpu_reference_dfs_reject_sample(rows, dtoks, parents, dprobs, {}, cfg);
        CHECK(mb_spine.completed_seq == 5u);
        CHECK(mb_spine.accepted_count == 3u);
        CHECK(mb_spine.accepted_tokens[0] == 10);
        CHECK(mb_spine.accepted_tokens[1] == 20);
        CHECK(mb_spine.accepted_tokens[2] == 42);
        CHECK(mb_spine.accepted_slots[0] == 0);
        CHECK(mb_spine.accepted_slots[1] == 1);
        CHECK(mb_spine.accepted_slots[2] == 2);
        CHECK(mb_spine.next_anchor_id == 42);
        CHECK(kv_compact_tail_is_noop({mb_spine.accepted_slots, mb_spine.accepted_count}));

        // Penalty on token 10 pushes greedy to side branch 30 -> [30, 77] at slots [0, 3]
        cfg.repeat_penalty    = 2.0f;
        cfg.presence_penalty  = 0.5f;
        cfg.frequency_penalty = 0.25f;
        const std::vector<int32_t> hist = {10, 10};
        const auto mb_side = cpu_reference_dfs_reject_sample(rows, dtoks, parents, dprobs, hist, cfg);
        CHECK(mb_side.accepted_count == 2u);
        CHECK(mb_side.accepted_tokens[0] == 30);
        CHECK(mb_side.accepted_tokens[1] == 77);
        CHECK(mb_side.accepted_slots[0] == 0);
        CHECK(mb_side.accepted_slots[1] == 3);
        CHECK_FALSE(kv_compact_tail_is_noop({mb_side.accepted_slots, mb_side.accepted_count}));

        // Stochastic exact-LSE path (temp=1.0, no penalties, no top_k/top_p/min_p)
        CpuDfsSampleConfig st_cfg{};
        st_cfg.step_seq    = 9u;
        st_cfg.n_nodes     = 4u;
        st_cfg.temperature = 1.0f;
        st_cfg.rng_seed    = 12345ull;
        st_cfg.rng_counter = 0ull;
        const auto mb_lse = cpu_reference_dfs_reject_sample(rows, dtoks, parents, dprobs, {}, st_cfg);
        CHECK(mb_lse.accepted_count >= 1u);
        CHECK(mb_lse.next_anchor_id == mb_lse.accepted_tokens[mb_lse.accepted_count - 1u]);

        // Stochastic truncated path (temp=0.8, top_k=2, min_p=0.05, top_p=0.95, residual fallback)
        st_cfg.temperature = 0.8f;
        st_cfg.top_k       = 2;
        st_cfg.min_p       = 0.05f;
        st_cfg.top_p       = 0.95f;
        const std::vector<float> huge_q = {1.0f, 1.0f, 1.0f, 1.0f};
        const auto mb_trunc = cpu_reference_dfs_reject_sample(rows, dtoks, parents, huge_q, hist, st_cfg);
        CHECK(mb_trunc.accepted_count >= 1u);

        // Additional DFS sampler branch coverage:
        //  - Greedy without tree, negative logit with repeat_penalty, repeat hit on previously accepted token in same walk,
        //  - Stochastic with unmatched draft token, partial residual zero (p_res[i] == 0), empty draft_probs, -INF candidate!
        {
            std::vector<VTopKRow> r2(3u);
            r2[0] = make_row({{10, 5.0f}, {20, -2.0f}, {30, -std::numeric_limits<float>::infinity()}});
            r2[1] = make_row({{10, 6.0f}, {20, 4.0f}}); // Token 10 repeats inside same walk!
            r2[2] = make_row({{50, 3.0f}, {51, 2.0f}});
            const std::vector<int32_t> dt2 = {0, 10, 999}; // 999 not in TopK
            const std::vector<int32_t> pa2 = {-1, 0, 0};

            // Greedy without tree + presence-only penalty (repeat_penalty == 1.0f)
            CpuDfsSampleConfig g_cfg{};
            g_cfg.n_nodes          = 3u;
            g_cfg.presence_penalty = 0.5f;
            CHECK(cpu_reference_dfs_reject_sample(r2, {}, {}, {}, hist, g_cfg).accepted_count == 1u);

            // Greedy multi-step where node 1 sees token 10 already accepted at node 0 + negative logit penalized
            g_cfg.repeat_penalty    = 1.5f;
            g_cfg.presence_penalty  = 0.0f;
            g_cfg.frequency_penalty = 0.5f;
            const std::vector<int32_t> neg_hist = {20};
            const auto mb_rep = cpu_reference_dfs_reject_sample(r2, dt2, pa2, {}, neg_hist, g_cfg);
            CHECK(mb_rep.accepted_count >= 2u);

            // Stochastic without tree, without draft_probs, with -INF entry, and with child not in kept set + partial zero residual
            CpuDfsSampleConfig s2{};
            s2.n_nodes     = 3u;
            s2.temperature = 0.9f;
            s2.top_k       = 0;
            s2.top_p       = 1.0f;
            s2.min_p       = 0.0f;
            s2.rng_seed    = 777ull;
            s2.rng_counter = 1ull;
            CHECK(cpu_reference_dfs_reject_sample(r2, {}, {}, {}, {}, s2).accepted_count == 1u);
            // Force rejection of child 1 (tok 10) with q=1.0 while child 2 (tok 999) is unmatched -> p_res[0]==0, p_res[1]>0!
            s2.temperature = 1.0f;
            const std::vector<float> q_rej = {1.0f, 10.0f, 1.0f};
            r2[0] = make_row({{10, 1.0f}, {20, 1.0f}, {30, -std::numeric_limits<float>::infinity()}});
            CHECK(cpu_reference_dfs_reject_sample(r2, dt2, pa2, q_rej, {}, s2).accepted_count >= 1u);
            // Empty draft_probs with tree
            CHECK(cpu_reference_dfs_reject_sample(r2, dt2, pa2, {}, {}, s2).accepted_count >= 1u);
        }

        // Empty vtopk_rows & K==0 row edge cases
        CHECK(cpu_reference_dfs_reject_sample({}, {}, {}, {}, {}, st_cfg).accepted_count == 0u);
        VTopKRow empty_row{};
        empty_row.k = 0u;
        CHECK(cpu_reference_dfs_reject_sample(std::span<const VTopKRow>(&empty_row, 1u), {}, {}, {}, {}, st_cfg).accepted_count == 0u);

        // Round 1 F2: repeat_last_n windowing (0=disabled, >0=tail window, -1=full history) & typical_p filtering!
        {
            std::vector<VTopKRow> r_win(1u);
            r_win[0] = make_row({{10, 6.0f}, {20, 5.0f}, {30, 1.0f}});
            const std::vector<int32_t> long_hist = {10, 10, 99, 98, 97};

            // repeat_last_n = 0 disables repetition penalties completely -> token 10 wins
            CpuDfsSampleConfig win_cfg{};
            win_cfg.n_nodes          = 1u;
            win_cfg.temperature      = 0.0f;
            win_cfg.repeat_penalty   = 3.0f;
            win_cfg.presence_penalty = 2.0f;
            win_cfg.repeat_last_n    = 0;
            CHECK(cpu_reference_dfs_reject_sample(r_win, {}, {}, {}, long_hist, win_cfg).accepted_tokens[0] == 10);

            // repeat_last_n = 3 sees only {99, 98, 97} -> token 10 is outside window -> token 10 wins
            win_cfg.repeat_last_n = 3;
            CHECK(cpu_reference_dfs_reject_sample(r_win, {}, {}, {}, long_hist, win_cfg).accepted_tokens[0] == 10);

            // repeat_last_n = 4 includes token 10 -> penalized -> token 20 wins
            win_cfg.repeat_last_n = 4;
            CHECK(cpu_reference_dfs_reject_sample(r_win, {}, {}, {}, long_hist, win_cfg).accepted_tokens[0] == 20);

            // typical_p filtering on DFS reference sampler (stochastic path, keeps closest-to-entropy tokens!)
            std::vector<VTopKRow> r_typ(1u);
            // Probabilities ~ [0.80, 0.12, 0.06, 0.02] -> entropy H ~ 0.67; token 0 has -log(0.80)=0.22 (dev 0.45),
            // token 1 has -log(0.12)=2.12 (dev 1.45), so typical_p=0.5 keeps the single closest token (0) deterministically!
            r_typ[0] = make_row({{100, 4.0f}, {101, 2.1f}, {102, 1.4f}, {103, 0.3f}});
            CpuDfsSampleConfig typ_cfg{};
            typ_cfg.n_nodes     = 1u;
            typ_cfg.temperature = 1.0f;
            typ_cfg.typical_p   = 0.5f;
            typ_cfg.rng_seed    = 42ull;
            typ_cfg.rng_counter = 7ull;
            const auto mb_typ = cpu_reference_dfs_reject_sample(r_typ, {}, {}, {}, {}, typ_cfg);
            CHECK(mb_typ.accepted_count == 1u);
            CHECK(mb_typ.accepted_tokens[0] == 100);
        }

        // Lossless deterministic-tree stochastic verification (multi-branch tree must preserve exact target probs!)
        {
            const float p0 = 0.45f;
            const float p1 = 0.30f;
            const float p2 = 0.25f;
            std::vector<VTopKRow> r_det(3u);
            r_det[0] = make_row({{10, std::log(p0)}, {20, std::log(p1)}, {30, std::log(p2)}});
            r_det[1] = make_row({{40, 5.0f}});
            r_det[2] = make_row({{50, 5.0f}});
            const std::vector<int32_t> dt_det = {0, 10, 20};
            const std::vector<int32_t> pa_det = {-1, 0, 0};
            const std::vector<float>   qp_det = {1.0f, 1.0f, 1.0f};

            for (bool exact_lse : {true, false}) {
                uint32_t c10 = 0u, c20 = 0u, c30 = 0u;
                constexpr uint32_t kTrials = 8000u;
                CpuDfsSampleConfig dcfg{};
                dcfg.n_nodes     = 3u;
                dcfg.temperature = 1.0f;
                dcfg.top_k       = exact_lse ? 0 : 3;
                dcfg.top_p       = 1.0f;
                dcfg.min_p       = 0.0f;
                dcfg.rng_seed    = exact_lse ? 0x20261231ull : 0x20261232ull;
                for (uint32_t ctr = 0u; ctr < kTrials; ++ctr) {
                    dcfg.rng_counter = ctr;
                    const auto mb = cpu_reference_dfs_reject_sample(
                        r_det, dt_det, pa_det, exact_lse ? std::span<const float>(qp_det) : std::span<const float>{},
                        {}, dcfg);
                    REQUIRE(mb.accepted_count >= 1u);
                    if (mb.accepted_tokens[0] == 10) ++c10;
                    else if (mb.accepted_tokens[0] == 20) ++c20;
                    else if (mb.accepted_tokens[0] == 30) ++c30;
                }
                CHECK(static_cast<double>(c10) / kTrials == doctest::Approx(p0).epsilon(0.02));
                CHECK(static_cast<double>(c20) / kTrials == doctest::Approx(p1).epsilon(0.02));
                CHECK(static_cast<double>(c30) / kTrials == doctest::Approx(p2).epsilon(0.02));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. CPU-Only Build Dispatch Guard Checks (Zone 1 Coverage of Dispatchers)
// ---------------------------------------------------------------------------
TEST_CASE("Kernels Dispatch: CPU-only builds return UnsupportedHardware cleanly") {
    if (!hip_runtime_compiled()) {
        HipStream dummy_stream;
        CHECK(launch_m_turn(dummy_stream, MTurnParams{}).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_rmsnorm_f32_to_f16(dummy_stream, nullptr, nullptr, nullptr, 1u, 32u).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_logit_scale_softcap(dummy_stream, nullptr, 1u, 32u).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_qkv_prep(dummy_stream, QkvPrepParams{}).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_paged_attention(dummy_stream, PagedAttentionParams{}).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_kv_compact_tail(dummy_stream, KvCompactTailParams{}).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_tp_add_peer(dummy_stream, TpAddPeerParams{}).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_apply_grammar_bitmask(dummy_stream, GrammarBitmaskParams{}).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_tp_vtopk_local(dummy_stream, VTopKLocalParams{}).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_tp_vtopk_merge_ranks(dummy_stream, VTopKMergeRanksParams{}).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_gpu_dfs_reject_sample(dummy_stream, DfsSampleParams{}).code == ErrorCode::UnsupportedHardware);
    }
}

// ---------------------------------------------------------------------------
// 6. FP16-Input WMMA Reference Matvec & Rounding Helper (M7-3 Zone 1)
// ---------------------------------------------------------------------------
TEST_CASE("ReferenceCPU: cpu_reference_matvec_f64 exact vs FP16-WMMA rounding and bounds guards") {
    // 1. Exact IEEE FP16 round-trip helper on sub-ULP values + empty span
    std::vector<double> empty_v;
    cpu_reference_round_fp16_inplace(empty_v);
    CHECK(empty_v.empty());

    std::vector<double> vals = {1.0001, -0.3333333, 0.0, 2.5};
    cpu_reference_round_fp16_inplace(vals);
    CHECK(vals[0] == static_cast<double>(f16_to_f32(f32_to_f16(1.0001f))));
    CHECK(vals[1] == static_cast<double>(f16_to_f32(f32_to_f16(-0.3333333f))));
    CHECK(vals[2] == 0.0);
    CHECK(vals[3] == 2.5);
    // 1.0001 rounds strictly to 1.0 in IEEE binary16 (ULP at 1.0 is 2^-10 = 9.765625e-4)
    CHECK(vals[0] == 1.0);

    // 2. Compare fp16_wmma_input_rounding=false (FP64 exact) vs true (f16(W) * f16(x))
    const std::vector<float>  W = {1.0003f, -0.3333333f, 0.777777f,
                                   -1.2504f, 0.6666667f, 0.123456f};
    const std::vector<double> x = {1.0004, -0.6666667, 0.3333333};
    std::vector<double> y_exact(2u, -99.0);
    std::vector<double> y_wmma(2u, -99.0);

    cpu_reference_matvec_f64(W, x, y_exact, 2u, 3u, false);
    cpu_reference_matvec_f64(W, x, y_wmma,  2u, 3u, true);

    for (uint32_t n = 0u; n < 2u; ++n) {
        double exp_exact = 0.0;
        double exp_wmma  = 0.0;
        for (uint32_t k = 0u; k < 3u; ++k) {
            const float  wf = W[static_cast<size_t>(n) * 3u + k];
            const double xd = x[k];
            exp_exact += static_cast<double>(wf) * xd;
            exp_wmma  += static_cast<double>(f16_to_f32(f32_to_f16(wf))) *
                         static_cast<double>(f16_to_f32(f32_to_f16(static_cast<float>(xd))));
        }
        CHECK(y_exact[n] == doctest::Approx(exp_exact).epsilon(1e-12));
        CHECK(y_wmma[n]  == doctest::Approx(exp_wmma).epsilon(1e-12));
        // Must differ subtly when sub-FP16 mantissa bits are present
        CHECK(y_exact[n] != y_wmma[n]);
        CHECK(std::abs(y_exact[n] - y_wmma[n]) < 2e-3);
    }

    // 3. Bounds/empty no-op guards (covers every short-circuit branch cleanly)
    std::vector<double> sentinel = {42.0, 43.0};
    cpu_reference_matvec_f64(W, x, sentinel, 0u, 3u, false);
    CHECK(sentinel[0] == 42.0);
    cpu_reference_matvec_f64(W, x, sentinel, 2u, 0u, true);
    CHECK(sentinel[0] == 42.0);
    cpu_reference_matvec_f64(std::span<const float>(W.data(), 5u), x, sentinel, 2u, 3u, true);
    CHECK(sentinel[0] == 42.0);
    cpu_reference_matvec_f64(W, std::span<const double>(x.data(), 2u), sentinel, 2u, 3u, true);
    CHECK(sentinel[0] == 42.0);
    cpu_reference_matvec_f64(W, x, std::span<double>(sentinel.data(), 1u), 2u, 3u, true);
    CHECK(sentinel[0] == 42.0);
}
