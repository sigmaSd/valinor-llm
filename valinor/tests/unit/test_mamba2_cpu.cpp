#include <doctest.h>

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/engine/blocks/recurrent_block.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/mamba2.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/models/nemotron_h_moe.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::blocks;
using namespace valinor::engine::kernels;
using namespace valinor::engine::runtime;

namespace {

uint32_t m2_next_rng(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

float m2_rand_f32(uint32_t& rng, float scale = 0.5f) noexcept {
    return (static_cast<int32_t>(m2_next_rng(rng) % 2001u) - 1000) * 0.001f * scale;
}

Mamba2Config make_cascade3_cfg() noexcept {
    Mamba2Config cfg{};
    cfg.d_model          = 2688u;
    cfg.n_heads          = 64u;
    cfg.head_dim         = 64u;
    cfg.d_state          = 128u;
    cfg.n_groups         = 8u;
    cfg.d_conv           = 4u;
    cfg.rms_eps          = 1e-5f;
    cfg.norm_before_gate = false;
    return cfg;
}

Mamba2Config make_tiny_cfg(uint32_t d_conv = 4u, bool norm_before_gate = false) noexcept {
    Mamba2Config cfg{};
    cfg.d_model          = 32u;
    cfg.n_heads          = 4u;
    cfg.head_dim         = 8u;
    cfg.d_state          = 16u;
    cfg.n_groups         = 2u;
    cfg.d_conv           = d_conv;
    cfg.rms_eps          = 1e-5f;
    cfg.norm_before_gate = norm_before_gate;
    return cfg;
}

struct TinyMamba2Fixture {
    Mamba2Config          cfg{};
    std::vector<float>    conv_w;
    std::vector<float>    conv_bias;
    std::vector<float>    A;
    std::vector<float>    D;
    std::vector<float>    dt_bias;
    std::vector<float>    norm_w;
    std::vector<float>    conv_state;
    std::vector<float>    ssm_state;
};

TinyMamba2Fixture make_tiny_fixture(
    uint32_t seed,
    uint32_t d_conv = 4u,
    bool norm_before_gate = false,
    bool extreme_cascade3_a = false) {
    TinyMamba2Fixture fx{};
    fx.cfg = make_tiny_cfg(d_conv, norm_before_gate);
    uint32_t rng = seed ? seed : 1u;

    fx.conv_w.resize(static_cast<size_t>(fx.cfg.conv_dim()) * fx.cfg.d_conv);
    fx.conv_bias.resize(fx.cfg.conv_dim());
    fx.A.resize(fx.cfg.n_heads);
    fx.D.resize(fx.cfg.n_heads);
    fx.dt_bias.resize(fx.cfg.n_heads);
    fx.norm_w.resize(fx.cfg.d_inner());
    fx.conv_state.resize(static_cast<size_t>(fx.cfg.conv_state_elems()));
    fx.ssm_state.resize(static_cast<size_t>(fx.cfg.ssm_state_elems()));

    for (float& v : fx.conv_w) v = m2_rand_f32(rng, 0.4f);
    for (float& v : fx.conv_bias) v = m2_rand_f32(rng, 0.25f);
    for (uint32_t h = 0u; h < fx.cfg.n_heads; ++h) {
        if (extreme_cascade3_a && h == 0u) {
            fx.A[h]       = -1752.41f;
            fx.dt_bias[h] = 21.25f;
        } else if (extreme_cascade3_a && h == 1u) {
            fx.A[h]       = -0.000503589f;
            fx.dt_bias[h] = -25.0f; // Exercises softplus v < -20 stability branch
        } else {
            fx.A[h]       = -(0.05f + std::fabs(m2_rand_f32(rng, 2.0f)));
            fx.dt_bias[h] = m2_rand_f32(rng, 1.5f);
        }
        fx.D[h] = 0.5f + m2_rand_f32(rng, 1.5f);
    }
    for (float& v : fx.norm_w) v = 0.6f + std::fabs(m2_rand_f32(rng, 0.8f));
    for (float& v : fx.conv_state) v = m2_rand_f32(rng, 0.3f);
    for (float& v : fx.ssm_state) v = m2_rand_f32(rng, 0.2f);
    return fx;
}

std::vector<uint16_t> make_proj_f16(const Mamba2Config& cfg, uint32_t T, uint32_t seed) {
    uint32_t rng = seed ? seed : 1u;
    std::vector<uint16_t> proj(static_cast<size_t>(T) * cfg.proj_dim());
    for (uint16_t& h : proj) {
        h = f32_to_f16(m2_rand_f32(rng, 0.8f));
    }
    return proj;
}

float max_abs_diff_f16_cpu(std::span<const uint16_t> a, std::span<const uint16_t> b) noexcept {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        m = std::max(m, std::fabs(f16_to_f32(a[i]) - f16_to_f32(b[i])));
    }
    return m;
}

float max_abs_diff_f32_cpu(std::span<const float> a, std::span<const float> b) noexcept {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

} // namespace

TEST_CASE("WP2.1 Mamba2Config validation, Cascade-3 geometry, and bounded SSD scratch planners") {
    ScopedDiagnosticCapture diag_cap(false);

    const Mamba2Config c3 = make_cascade3_cfg();
    CHECK(c3.validate().ok());
    CHECK(c3.d_inner() == 4096u);
    CHECK(c3.heads_per_group() == 8u);
    CHECK(c3.group_size() == 512u);
    CHECK(c3.conv_dim() == 6144u);
    CHECK(c3.proj_dim() == 10304u);
    CHECK(c3.conv_hist() == 3u);
    CHECK(c3.conv_state_elems() == 3u * 6144u);
    CHECK(c3.ssm_state_elems() == 64u * 64u * 128u);
    CHECK(c3.conv_state_bytes() == 73728u);
    CHECK(c3.ssm_state_bytes() == 2097152u);

    // Invalid configs must fail with structured actionable diagnostics
    {
        Mamba2Config bad = c3;
        bad.d_model = 0u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    }
    {
        Mamba2Config bad = c3;
        bad.n_heads = 0u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    }
    {
        Mamba2Config bad = c3;
        bad.head_dim = 0u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    }
    {
        Mamba2Config bad = c3;
        bad.d_state = 0u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    }
    {
        Mamba2Config bad = c3;
        bad.n_groups = 0u;
        CHECK(bad.heads_per_group() == 0u);
        CHECK(bad.group_size() == 0u);
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    }
    {
        Mamba2Config bad = c3;
        bad.n_groups = 6u; // 64 % 6 != 0
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    }
    {
        Mamba2Config bad = c3;
        bad.d_conv = 1u;
        CHECK(bad.conv_hist() == 0u);
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        bad.d_conv = 9u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    }
    {
        Mamba2Config bad = c3;
        bad.d_state = 512u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    }
    {
        Mamba2Config bad = c3;
        bad.rms_eps = 0.0f;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        bad.rms_eps = std::numeric_limits<float>::quiet_NaN();
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
    }
    {
        Mamba2Config bad = c3;
        bad.n_heads  = 1u << 24u;
        bad.head_dim = 512u;
        bad.n_groups = 1u;
        CHECK(bad.validate().code == ErrorCode::Overflow);
    }
    {
        // di64 fits in uint32_t (2^31), but pr64 = 2*di64 + bc64 + n_heads overflows uint32_t!
        Mamba2Config bad = c3;
        bad.n_heads  = 1u << 24u;
        bad.head_dim = 128u;
        bad.n_groups = 1u;
        CHECK(bad.validate().code == ErrorCode::Overflow);
    }
    CHECK(diag_cap.count() >= 6u);

    // Bounded SSD slab planner: T=512 and T=100,000 require the EXACT same bounded scratch!
    const auto ssd_1    = compute_mamba2_ssd_scratch_layout(c3, 1u);
    const auto ssd_65   = compute_mamba2_ssd_scratch_layout(c3, 65u);
    const auto ssd_512  = compute_mamba2_ssd_scratch_layout(c3, 512u);
    const auto ssd_100k = compute_mamba2_ssd_scratch_layout(c3, 100000u);
    CHECK(ssd_1.slab_chunks == 1u);
    CHECK(ssd_1.slab_tokens == 1u);
    CHECK(ssd_65.slab_chunks == 2u);
    CHECK(ssd_65.slab_tokens == 65u);
    CHECK(ssd_512.slab_chunks == kMamba2DefaultSlabChunks);
    CHECK(ssd_512.slab_tokens == 512u);
    CHECK(ssd_100k.slab_chunks == kMamba2DefaultSlabChunks);
    CHECK(ssd_100k.slab_tokens == 512u);
    CHECK(ssd_100k.total_bytes == ssd_512.total_bytes);
    CHECK(ssd_512.total_bytes < 40ull * 1024ull * 1024ull); // ~36.3 MiB fixed cap!
    CHECK((ssd_512.conv_out_off % 256u) == 0u);
    CHECK((ssd_512.dt_off % 256u) == 0u);
    CHECK((ssd_512.a_off % 256u) == 0u);
    CHECK((ssd_512.chunk_states_off % 256u) == 0u);
    CHECK((ssd_512.y_pre_norm_off % 256u) == 0u);

    // Clamp max_slab_chunks > kMamba2MaxSlabChunks
    const auto ssd_clamped = compute_mamba2_ssd_scratch_layout(c3, 10000u, 99u);
    CHECK(ssd_clamped.slab_chunks == kMamba2MaxSlabChunks);

    // Zero / invalid geometry scratch helpers (exercise every short-circuit condition)
    Mamba2Config zero_cfg{};
    auto check_zero_scratch = [](const Mamba2Config& bad_c) {
        CHECK(compute_mamba2_ssd_scratch_layout(bad_c, 64u).total_bytes == 0u);
        CHECK(compute_mamba2_step_scratch_layout(bad_c, 1u).total_bytes == 0u);
        CHECK(mamba2_commit_tail_required_scratch_bytes(bad_c, 4u) == 0u);
        CHECK(mamba2_spec_tail_conv_bytes(bad_c, 16u) == 0u);
    };
    check_zero_scratch(zero_cfg);
    { Mamba2Config b = c3; b.n_heads  = 0u; check_zero_scratch(b); CHECK(mamba2_spec_tail_dt_bytes(b, 16u) == 0u); }
    { Mamba2Config b = c3; b.head_dim = 0u; check_zero_scratch(b); }
    { Mamba2Config b = c3; b.d_state  = 0u; check_zero_scratch(b); }
    { Mamba2Config b = c3; b.n_groups = 0u; check_zero_scratch(b); }
    { Mamba2Config b = c3; b.n_groups = 6u;
      CHECK(compute_mamba2_ssd_scratch_layout(b, 64u).total_bytes == 0u);
      CHECK(compute_mamba2_step_scratch_layout(b, 1u).total_bytes == 0u); }
    CHECK(compute_mamba2_ssd_scratch_layout(c3, 0u).total_bytes == 0u);
    CHECK(compute_mamba2_step_scratch_layout(c3, 0u).total_bytes == 0u);
    CHECK(mamba2_step_required_scratch_bytes(c3, 1u) > 0u);
    CHECK(mamba2_batched_required_scratch_bytes(c3, 8u) > 0u);
    CHECK(mamba2_prefill_required_scratch_bytes(c3, 129u) > 0u);
    CHECK(mamba2_required_scratch_bytes(c3, 0u) == 0u);
    CHECK(mamba2_required_scratch_bytes(c3, 512u) >= mamba2_prefill_required_scratch_bytes(c3, 512u));
    CHECK(mamba2_commit_tail_required_scratch_bytes(c3, 0u) == 0u);
    CHECK(mamba2_commit_tail_required_scratch_bytes(c3, 16u) > 0u);
    CHECK(mamba2_spec_tail_conv_bytes(c3, 0u) == 0u);
    CHECK(mamba2_spec_tail_dt_bytes(c3, 0u) == 0u);
    CHECK(mamba2_spec_tail_total_bytes(c3, 16u) ==
          mamba2_spec_tail_conv_bytes(c3, 16u) + mamba2_spec_tail_dt_bytes(c3, 16u));
}

TEST_CASE("WP2.1 Mamba-2 launcher host validation guards (Zone 1)") {
    ScopedDiagnosticCapture diag_cap(false);
    const Mamba2Config cfg = make_tiny_cfg();
    HipStream invalid_stream{};
    uint8_t dummy_buf[4096]{};
    float   dummy_f32[4096]{};
    uint16_t dummy_u16[4096]{};
    int32_t dummy_i32[32]{};
    uint32_t dummy_u32[32]{};

    // 1. launch_mamba2_decode_step (test every individual null-pointer & scratch branch)
    Mamba2StepParams sp{};
    CHECK(launch_mamba2_decode_step(invalid_stream, sp).code == ErrorCode::InvalidArgument); // invalid cfg
    sp.cfg = cfg;
    sp.T   = 0u;
    CHECK(launch_mamba2_decode_step(invalid_stream, sp).ok()); // T==0 no-op
    sp.T = 17u;
    CHECK(launch_mamba2_decode_step(invalid_stream, sp).code == ErrorCode::InvalidArgument); // T > 16
    sp.T = 1u;
    Mamba2StepParams sp_good = sp;
    sp_good.proj_f16       = dummy_u16;
    sp_good.conv_w_f32     = dummy_f32;
    sp_good.A_f32          = dummy_f32;
    sp_good.D_f32          = dummy_f32;
    sp_good.norm_w_f32     = dummy_f32;
    sp_good.conv_state_f32 = dummy_f32;
    sp_good.ssm_state_f32  = dummy_f32;
    sp_good.y_norm_f16     = dummy_u16;
    sp_good.scratch        = dummy_buf;
    sp_good.scratch_bytes  = sizeof(dummy_buf);
    { auto t = sp_good; t.proj_f16 = nullptr;       CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.conv_w_f32 = nullptr;     CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.A_f32 = nullptr;          CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.D_f32 = nullptr;          CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.norm_w_f32 = nullptr;     CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.conv_state_f32 = nullptr; CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.ssm_state_f32 = nullptr;  CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.y_norm_f16 = nullptr;     CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.spec_tail_conv_f16 = dummy_u16; CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.spec_tail_dt_f16   = dummy_u16; CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.scratch = nullptr;        CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = sp_good; t.scratch_bytes = 16u;      CHECK(launch_mamba2_decode_step(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    sp_good.spec_tail_conv_f16 = dummy_u16;
    sp_good.spec_tail_dt_f16   = dummy_u16;
    CHECK_FALSE(launch_mamba2_decode_step(invalid_stream, sp_good).ok()); // invalid stream or no HIP

    // 2. launch_mamba2_batched_decode
    Mamba2BatchedDecodeParams bp{};
    CHECK(launch_mamba2_batched_decode(invalid_stream, bp).code == ErrorCode::InvalidArgument);
    bp.cfg = cfg;
    bp.B   = 0u;
    CHECK(launch_mamba2_batched_decode(invalid_stream, bp).ok());
    bp.B = 33u;
    CHECK(launch_mamba2_batched_decode(invalid_stream, bp).code == ErrorCode::InvalidArgument);
    bp.B = 2u;
    Mamba2BatchedDecodeParams bp_good = bp;
    bp_good.proj_f16                = dummy_u16;
    bp_good.conv_w_f32              = dummy_f32;
    bp_good.A_f32                   = dummy_f32;
    bp_good.D_f32                   = dummy_f32;
    bp_good.norm_w_f32              = dummy_f32;
    bp_good.conv_state_pool_f32     = dummy_f32;
    bp_good.ssm_state_pool_f32      = dummy_f32;
    bp_good.seq_ids_dev             = dummy_u32;
    bp_good.y_norm_f16              = dummy_u16;
    bp_good.state_seq_stride_floats = 1024u;
    bp_good.scratch                 = dummy_buf;
    bp_good.scratch_bytes           = sizeof(dummy_buf);
    { auto t = bp_good; t.proj_f16 = nullptr;            CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.conv_w_f32 = nullptr;          CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.A_f32 = nullptr;               CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.D_f32 = nullptr;               CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.norm_w_f32 = nullptr;          CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.conv_state_pool_f32 = nullptr; CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.ssm_state_pool_f32 = nullptr;  CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.seq_ids_dev = nullptr;         CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.y_norm_f16 = nullptr;          CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.state_seq_stride_floats = 0u;  CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.B = 1u; t.state_seq_stride_floats = 0u; CHECK_FALSE(launch_mamba2_batched_decode(invalid_stream, t).ok()); }
    { auto t = bp_good; t.scratch = nullptr;             CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = bp_good; t.scratch_bytes = 16u;           CHECK(launch_mamba2_batched_decode(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    CHECK_FALSE(launch_mamba2_batched_decode(invalid_stream, bp_good).ok());

    // 3. launch_mamba2_prefill_ssd
    Mamba2PrefillParams pp{};
    CHECK(launch_mamba2_prefill_ssd(invalid_stream, pp).code == ErrorCode::InvalidArgument);
    pp.cfg = cfg;
    pp.T   = 0u;
    CHECK(launch_mamba2_prefill_ssd(invalid_stream, pp).ok());
    pp.T = 4u;
    pp.max_slab_chunks = 0u;
    CHECK(launch_mamba2_prefill_ssd(invalid_stream, pp).code == ErrorCode::InvalidArgument);
    std::vector<uint8_t> ssd_scratch(mamba2_prefill_required_scratch_bytes(cfg, 4u, 2u));
    Mamba2PrefillParams pp_good = pp;
    pp_good.max_slab_chunks = 2u;
    pp_good.proj_f16        = dummy_u16;
    pp_good.conv_w_f32      = dummy_f32;
    pp_good.A_f32           = dummy_f32;
    pp_good.D_f32           = dummy_f32;
    pp_good.norm_w_f32      = dummy_f32;
    pp_good.conv_state_f32  = dummy_f32;
    pp_good.ssm_state_f32   = dummy_f32;
    pp_good.y_norm_f16      = dummy_u16;
    pp_good.scratch         = ssd_scratch.data();
    pp_good.scratch_bytes   = ssd_scratch.size();
    { auto t = pp_good; t.proj_f16 = nullptr;       CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = pp_good; t.conv_w_f32 = nullptr;     CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = pp_good; t.A_f32 = nullptr;          CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = pp_good; t.D_f32 = nullptr;          CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = pp_good; t.norm_w_f32 = nullptr;     CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = pp_good; t.conv_state_f32 = nullptr; CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = pp_good; t.ssm_state_f32 = nullptr;  CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = pp_good; t.y_norm_f16 = nullptr;     CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = pp_good; t.scratch = nullptr;        CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = pp_good; t.scratch_bytes = 16u;      CHECK(launch_mamba2_prefill_ssd(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    CHECK_FALSE(launch_mamba2_prefill_ssd(invalid_stream, pp_good).ok());

    // 4. launch_mamba2_commit_tail
    Mamba2CommitTailParams cp{};
    CHECK(launch_mamba2_commit_tail(invalid_stream, cp).code == ErrorCode::InvalidArgument);
    cp.cfg        = cfg;
    cp.n_accepted = 0u;
    CHECK(launch_mamba2_commit_tail(invalid_stream, cp).ok());
    cp.n_accepted = 17u;
    CHECK(launch_mamba2_commit_tail(invalid_stream, cp).code == ErrorCode::InvalidArgument);
    cp.n_accepted = 2u;
    Mamba2CommitTailParams cp_good = cp;
    cp_good.spec_tail_conv_f16 = dummy_u16;
    cp_good.spec_tail_dt_f16   = dummy_u16;
    cp_good.accepted_slots_dev = dummy_i32;
    cp_good.conv_w_f32         = dummy_f32;
    cp_good.A_f32              = dummy_f32;
    cp_good.conv_state_f32     = dummy_f32;
    cp_good.ssm_state_f32      = dummy_f32;
    cp_good.scratch            = dummy_buf;
    cp_good.scratch_bytes      = sizeof(dummy_buf);
    { auto t = cp_good; t.spec_tail_conv_f16 = nullptr; CHECK(launch_mamba2_commit_tail(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cp_good; t.spec_tail_dt_f16 = nullptr;   CHECK(launch_mamba2_commit_tail(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cp_good; t.accepted_slots_dev = nullptr; CHECK(launch_mamba2_commit_tail(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cp_good; t.conv_w_f32 = nullptr;         CHECK(launch_mamba2_commit_tail(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cp_good; t.A_f32 = nullptr;              CHECK(launch_mamba2_commit_tail(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cp_good; t.conv_state_f32 = nullptr;     CHECK(launch_mamba2_commit_tail(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cp_good; t.ssm_state_f32 = nullptr;      CHECK(launch_mamba2_commit_tail(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cp_good; t.scratch = nullptr;            CHECK(launch_mamba2_commit_tail(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cp_good; t.scratch_bytes = 16u;          CHECK(launch_mamba2_commit_tail(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    CHECK_FALSE(launch_mamba2_commit_tail(invalid_stream, cp_good).ok());

    // 5. launch_mamba2_commit_tail_batched
    Mamba2CommitTailBatchedParams cbp{};
    CHECK(launch_mamba2_commit_tail_batched(invalid_stream, cbp).code == ErrorCode::InvalidArgument);
    cbp.cfg = cfg;
    cbp.n_layers = 0u;
    cbp.n_accepted = 2u;
    CHECK(launch_mamba2_commit_tail_batched(invalid_stream, cbp).ok());
    cbp.n_layers = 2u;
    cbp.n_accepted = 0u;
    CHECK(launch_mamba2_commit_tail_batched(invalid_stream, cbp).ok());
    cbp.n_accepted = 17u;
    CHECK(launch_mamba2_commit_tail_batched(invalid_stream, cbp).code == ErrorCode::InvalidArgument);
    cbp.n_accepted = 2u;
    Mamba2CommitTailLayerDesc dummy_desc{};
    Mamba2CommitTailBatchedParams cbp_good = cbp;
    cbp_good.layers_dev              = &dummy_desc;
    cbp_good.accepted_slots_dev      = dummy_i32;
    cbp_good.conv_out_scratch        = dummy_buf;
    cbp_good.conv_out_scratch_bytes  = sizeof(dummy_buf);
    { auto t = cbp_good; t.layers_dev = nullptr;             CHECK(launch_mamba2_commit_tail_batched(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cbp_good; t.accepted_slots_dev = nullptr;     CHECK(launch_mamba2_commit_tail_batched(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cbp_good; t.conv_out_scratch = nullptr;       CHECK(launch_mamba2_commit_tail_batched(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    { auto t = cbp_good; t.conv_out_scratch_bytes = 16u;     CHECK(launch_mamba2_commit_tail_batched(invalid_stream, t).code == ErrorCode::InvalidArgument); }
    CHECK_FALSE(launch_mamba2_commit_tail_batched(invalid_stream, cbp_good).ok());

    CHECK_FALSE(preload_mamba2_module(invalid_stream).ok());
}

TEST_CASE("WP2.1 mamba2_reference_cpu math invariants, extreme Cascade-3 A, DFS tree & K-tail commit") {
    // 1. Sequential 1-by-1 vs multi-token T=6 equivalence (including extreme A=-1752.41, dt.bias=+21.25!)
    for (uint32_t d_conv : {2u, 4u, 6u}) {
        for (bool norm_before_gate : {false, true}) {
            auto fx_seq   = make_tiny_fixture(0x1001u + d_conv, d_conv, norm_before_gate, true);
            auto fx_multi = fx_seq;
            const auto proj = make_proj_f16(fx_seq.cfg, 6u, 0x2002u + d_conv);

            std::vector<uint16_t> y_multi(6u * fx_seq.cfg.d_inner(), 0u);
            REQUIRE(mamba2_reference_cpu(
                        fx_multi.cfg, proj, fx_multi.conv_w, fx_multi.conv_bias,
                        fx_multi.A, fx_multi.D, fx_multi.dt_bias, fx_multi.norm_w,
                        fx_multi.conv_state, fx_multi.ssm_state, y_multi, 6u)
                        .ok());

            std::vector<uint16_t> y_seq(6u * fx_seq.cfg.d_inner(), 0u);
            for (uint32_t t = 0u; t < 6u; ++t) {
                auto p_t = std::span<const uint16_t>(proj).subspan(t * fx_seq.cfg.proj_dim(), fx_seq.cfg.proj_dim());
                auto y_t = std::span<uint16_t>(y_seq).subspan(t * fx_seq.cfg.d_inner(), fx_seq.cfg.d_inner());
                REQUIRE(mamba2_reference_cpu(
                            fx_seq.cfg, p_t, fx_seq.conv_w, fx_seq.conv_bias,
                            fx_seq.A, fx_seq.D, fx_seq.dt_bias, fx_seq.norm_w,
                            fx_seq.conv_state, fx_seq.ssm_state, y_t, 1u)
                            .ok());
            }

            // FP64 accumulation with FP32 state handoff between steps matches to < 1e-4
            CHECK(max_abs_diff_f16_cpu(y_multi, y_seq) <= 1e-3f);
            CHECK(max_abs_diff_f32_cpu(fx_multi.conv_state, fx_seq.conv_state) <= 1e-6f);
            CHECK(max_abs_diff_f32_cpu(fx_multi.ssm_state, fx_seq.ssm_state) <= 1e-5f);
            for (uint16_t h : y_multi) {
                CHECK(std::isfinite(f16_to_f32(h)));
            }
        }
    }

    // 2. Branching DFS tree verify (update_state=false + K-tail capture) + commit_tail == clean path!
    auto fx_tree  = make_tiny_fixture(0x3003u, 4u, false, true);
    auto fx_clean = fx_tree;
    const auto cfg = fx_tree.cfg;

    // 7-node branching DFS tree:
    //   0 (root) -> 1, 2
    //   1 -> 3, 4
    //   2 -> 5
    //   5 -> 6
    const std::array<int32_t, 7> parents = {-1, 0, 0, 1, 1, 2, 5};
    const auto tree_proj = make_proj_f16(cfg, 7u, 0x4004u);
    std::vector<uint16_t> y_tree(7u * cfg.d_inner(), 0u);
    std::vector<uint16_t> tail_conv(7u * cfg.conv_dim(), 0u);
    std::vector<uint16_t> tail_dt(7u * cfg.n_heads, 0u);

    const auto anchor_conv = fx_tree.conv_state;
    const auto anchor_ssm  = fx_tree.ssm_state;

    REQUIRE(mamba2_reference_cpu(
                cfg, tree_proj, fx_tree.conv_w, {}, fx_tree.A, fx_tree.D, {},
                fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 7u,
                parents, false, tail_conv, tail_dt)
                .ok());

    // Anchor state must be 100% untouched when update_state == false
    CHECK(fx_tree.conv_state == anchor_conv);
    CHECK(fx_tree.ssm_state == anchor_ssm);

    // Accept branch [0, 2, 5, 6] via commit_tail and compare against clean sequential decode
    const std::array<int32_t, 4> accepted = {0, 2, 5, 6};
    REQUIRE(mamba2_commit_tail_reference_cpu(
                cfg, tail_conv, tail_dt, accepted,
                fx_tree.conv_w, {}, fx_tree.A, {},
                fx_tree.conv_state, fx_tree.ssm_state)
                .ok());

    std::vector<uint16_t> clean_proj(4u * cfg.proj_dim());
    for (size_t j = 0u; j < accepted.size(); ++j) {
        const size_t src = static_cast<size_t>(accepted[j]) * cfg.proj_dim();
        std::copy_n(tree_proj.data() + src, cfg.proj_dim(), clean_proj.data() + j * cfg.proj_dim());
    }
    std::vector<uint16_t> y_clean(4u * cfg.d_inner(), 0u);
    REQUIRE(mamba2_reference_cpu(
                cfg, clean_proj, fx_clean.conv_w, {}, fx_clean.A, fx_clean.D, {},
                fx_clean.norm_w, fx_clean.conv_state, fx_clean.ssm_state, y_clean, 4u)
                .ok());

    // Tree outputs at accepted nodes must match clean sequential outputs!
    for (size_t j = 0u; j < accepted.size(); ++j) {
        auto yt = std::span<const uint16_t>(y_tree).subspan(
            static_cast<size_t>(accepted[j]) * cfg.d_inner(), cfg.d_inner());
        auto yc = std::span<const uint16_t>(y_clean).subspan(j * cfg.d_inner(), cfg.d_inner());
        CHECK(max_abs_diff_f16_cpu(yt, yc) == 0.0f);
    }
    CHECK(max_abs_diff_f32_cpu(fx_tree.conv_state, fx_clean.conv_state) == 0.0f);
    CHECK(max_abs_diff_f32_cpu(fx_tree.ssm_state, fx_clean.ssm_state) == 0.0f);

    // 3. Tree mode with update_state=true updates state along path ending at node T-1:
    //    both deep tree (node 6 -> path 0,2,5,6) AND shallow tree (2 nodes < conv_hist pulling from conv_state!)
    auto fx_tree_upd = make_tiny_fixture(0x3003u, 4u, false, true);
    REQUIRE(mamba2_reference_cpu(
                cfg, tree_proj, fx_tree_upd.conv_w, {}, fx_tree_upd.A, fx_tree_upd.D, {},
                fx_tree_upd.norm_w, fx_tree_upd.conv_state, fx_tree_upd.ssm_state, y_tree, 7u,
                parents, true)
                .ok());
    CHECK(max_abs_diff_f32_cpu(fx_tree_upd.conv_state, fx_clean.conv_state) == 0.0f);
    CHECK(max_abs_diff_f32_cpu(fx_tree_upd.ssm_state, fx_clean.ssm_state) == 0.0f);

    {
        auto fx_shallow_t = make_tiny_fixture(0x3003u, 4u, false, true);
        auto fx_shallow_c = fx_shallow_t;
        const std::array<int32_t, 2> shallow_par = {-1, 0};
        std::vector<uint16_t> y_st(2u * cfg.d_inner()), y_sc(2u * cfg.d_inner());
        REQUIRE(mamba2_reference_cpu(
                    cfg, std::span<const uint16_t>(tree_proj).subspan(0, 2u * cfg.proj_dim()),
                    fx_shallow_t.conv_w, fx_shallow_t.conv_bias, fx_shallow_t.A, fx_shallow_t.D,
                    fx_shallow_t.dt_bias, fx_shallow_t.norm_w,
                    fx_shallow_t.conv_state, fx_shallow_t.ssm_state, y_st, 2u, shallow_par, true)
                    .ok());
        REQUIRE(mamba2_reference_cpu(
                    cfg, std::span<const uint16_t>(tree_proj).subspan(0, 2u * cfg.proj_dim()),
                    fx_shallow_c.conv_w, fx_shallow_c.conv_bias, fx_shallow_c.A, fx_shallow_c.D,
                    fx_shallow_c.dt_bias, fx_shallow_c.norm_w,
                    fx_shallow_c.conv_state, fx_shallow_c.ssm_state, y_sc, 2u)
                    .ok());
        CHECK(max_abs_diff_f32_cpu(fx_shallow_t.conv_state, fx_shallow_c.conv_state) == 0.0f);
        CHECK(max_abs_diff_f32_cpu(fx_shallow_t.ssm_state, fx_shallow_c.ssm_state) == 0.0f);
    }

    // 4. Error paths on CPU reference & commit_tail (every individual span guard!)
    ScopedDiagnosticCapture diag_cap(false);
    Mamba2Config invalid_cfg{};
    CHECK(mamba2_reference_cpu(
              invalid_cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D,
              fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u)
              .code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(
              invalid_cfg, tail_conv, tail_dt, accepted, fx_tree.conv_w, fx_tree.conv_bias,
              fx_tree.A, fx_tree.dt_bias, fx_tree.conv_state, fx_tree.ssm_state)
              .code == ErrorCode::InvalidArgument);
    const std::array<int32_t, 2> bad_root   = {0, 0};
    const std::array<int32_t, 2> bad_parent = {-1, 2};
    const std::array<int32_t, 2> neg_parent = {-1, -1};
    CHECK(mamba2_reference_cpu(
              cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D,
              fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 0u)
              .ok());
    CHECK(mamba2_reference_cpu(
              cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D,
              fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 3u,
              std::span<const int32_t>(bad_root))
              .code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(
              cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D,
              fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 2u,
              std::span<const int32_t>(bad_root))
              .code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(
              cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D,
              fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 2u,
              std::span<const int32_t>(bad_parent))
              .code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(
              cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D,
              fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 2u,
              std::span<const int32_t>(neg_parent))
              .code == ErrorCode::InvalidArgument);
    std::vector<float> tiny_f(1u);
    std::vector<uint16_t> tiny_u16(1u);
    CHECK(mamba2_reference_cpu(cfg, tiny_u16, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D, fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, tiny_f, fx_tree.conv_bias, fx_tree.A, fx_tree.D, fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, tiny_f, fx_tree.A, fx_tree.D, fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, tiny_f, fx_tree.D, fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, tiny_f, fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D, tiny_f, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D, fx_tree.dt_bias, tiny_f, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D, fx_tree.dt_bias, fx_tree.norm_w, tiny_f, fx_tree.ssm_state, y_tree, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D, fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, tiny_f, y_tree, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D, fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, tiny_u16, 1u).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D, fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u, {}, false, tiny_u16, {}).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_reference_cpu(cfg, tree_proj, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.D, fx_tree.dt_bias, fx_tree.norm_w, fx_tree.conv_state, fx_tree.ssm_state, y_tree, 1u, {}, false, {}, tiny_u16).code == ErrorCode::InvalidArgument);

    const std::array<int32_t, 1> neg_slot = {-1};
    const std::array<int32_t, 1> oob_slot = {99};
    const std::array<int32_t, 17> too_many{};
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, {}, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.dt_bias, fx_tree.conv_state, fx_tree.ssm_state).ok());
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, too_many, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.dt_bias, fx_tree.conv_state, fx_tree.ssm_state).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, neg_slot, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.dt_bias, fx_tree.conv_state, fx_tree.ssm_state).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, oob_slot, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.dt_bias, fx_tree.conv_state, fx_tree.ssm_state).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tiny_u16, accepted, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.dt_bias, fx_tree.conv_state, fx_tree.ssm_state).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, accepted, tiny_f, fx_tree.conv_bias, fx_tree.A, fx_tree.dt_bias, fx_tree.conv_state, fx_tree.ssm_state).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, accepted, fx_tree.conv_w, tiny_f, fx_tree.A, fx_tree.dt_bias, fx_tree.conv_state, fx_tree.ssm_state).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, accepted, fx_tree.conv_w, fx_tree.conv_bias, tiny_f, fx_tree.dt_bias, fx_tree.conv_state, fx_tree.ssm_state).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, accepted, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, tiny_f, fx_tree.conv_state, fx_tree.ssm_state).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, accepted, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.dt_bias, tiny_f, fx_tree.ssm_state).code == ErrorCode::InvalidArgument);
    CHECK(mamba2_commit_tail_reference_cpu(cfg, tail_conv, tail_dt, accepted, fx_tree.conv_w, fx_tree.conv_bias, fx_tree.A, fx_tree.dt_bias, fx_tree.conv_state, tiny_f).code == ErrorCode::InvalidArgument);
}

TEST_CASE("WP2.1 compute_mamba2_tp_shards across TP=1, 2, 3, 8, and idle ranks") {
    ScopedDiagnosticCapture diag_cap(false);
    const Mamba2Config c3 = make_cascade3_cfg();

    CHECK(compute_mamba2_tp_shards(c3, 0u).status().code == ErrorCode::InvalidArgument);
    Mamba2Config bad_cfg{};
    CHECK(compute_mamba2_tp_shards(bad_cfg, 2u).status().code == ErrorCode::InvalidArgument);

    auto tp2 = compute_mamba2_tp_shards(c3, 2u);
    REQUIRE(tp2.ok());
    REQUIRE(tp2.value().size() == 2u);
    CHECK(tp2.value()[0].group_start == 0u);
    CHECK(tp2.value()[0].n_groups_local == 4u);
    CHECK(tp2.value()[0].head_start == 0u);
    CHECK(tp2.value()[0].n_heads_local == 32u);
    CHECK(tp2.value()[0].d_inner_local == 2048u);
    CHECK(tp2.value()[0].conv_dim_local == 3072u);
    CHECK(tp2.value()[0].proj_dim_local == 5152u);
    CHECK(tp2.value()[1].group_start == 4u);
    CHECK(tp2.value()[1].head_start == 32u);
    CHECK(tp2.value()[1].d_inner_start == 2048u);
    const auto local_c3 = tp2.value()[0].local_config(c3);
    CHECK(local_c3.validate().ok());
    CHECK(local_c3.proj_dim() == 5152u);

    // Uneven TP=3 over 8 groups -> [3, 3, 2]
    auto tp3 = compute_mamba2_tp_shards(c3, 3u);
    REQUIRE(tp3.ok());
    CHECK(tp3.value()[0].n_groups_local == 3u);
    CHECK(tp3.value()[1].n_groups_local == 3u);
    CHECK(tp3.value()[2].n_groups_local == 2u);

    // Over-sharded TP=10 over 8 groups -> ranks 8, 9 have 0 groups (idle ranks)
    auto tp10 = compute_mamba2_tp_shards(c3, 10u);
    REQUIRE(tp10.ok());
    CHECK(tp10.value()[7].n_groups_local == 1u);
    CHECK(tp10.value()[8].n_groups_local == 0u);
    CHECK(tp10.value()[9].n_groups_local == 0u);
}

TEST_CASE("WP2.1 RecurrentStatePool CPU lifecycle, ISpeculativeState rollback/K-tail, serialization & FaultInjector") {
    ScopedDiagnosticCapture diag_cap(false);
    const Mamba2Config cfg = make_tiny_cfg();

    // Validation & layout error paths
    {
        RecurrentStatePoolConfig bad{};
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        bad.mamba    = cfg;
        bad.n_layers = 0u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        bad.n_layers = 5000u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        bad.n_layers = 2u;
        bad.max_seqs = 0u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        bad.max_seqs = 33u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        bad.max_seqs                = 2u;
        bad.max_checkpoints_per_seq = 2048u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        bad.max_checkpoints_per_seq = 1u;
        bad.max_spec_nodes          = 0u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        bad.max_spec_nodes = 17u;
        CHECK(bad.validate().code == ErrorCode::InvalidArgument);
        CHECK(compute_recurrent_state_pool_layout(bad).status().code == ErrorCode::InvalidArgument);
        CHECK(RecurrentStatePool::create_cpu(bad).status().code == ErrorCode::InvalidArgument);
        VramArena empty_arena{};
        CHECK(RecurrentStatePool::create_in_arena(bad, empty_arena).status().code == ErrorCode::InvalidArgument);
        RecurrentStatePoolConfig good_tmp{};
        good_tmp.mamba    = cfg;
        good_tmp.n_layers = 1u;
        good_tmp.max_seqs = 1u;
        {
            ScopedFault f1(kFaultRecurrentStateOom, Status::Error(ErrorCode::OutOfMemory, "inj"));
            CHECK(RecurrentStatePool::create_in_arena(good_tmp, empty_arena).status().code == ErrorCode::OutOfMemory);
        }
        {
            ScopedFault f2(kFaultHipOom, Status::Error(ErrorCode::OutOfMemory, "inj"));
            CHECK(RecurrentStatePool::create_in_arena(good_tmp, empty_arena).status().code == ErrorCode::OutOfMemory);
        }
        CHECK_FALSE(RecurrentStatePool::create_in_arena(good_tmp, empty_arena).ok());
    }

    // Cascade-3 23-layer pool budget check (1x GPU, 1 seq, 1 checkpoint, K-tail enabled)
    {
        RecurrentStatePoolConfig c3p{};
        c3p.mamba                   = make_cascade3_cfg();
        c3p.n_layers                = 23u;
        c3p.max_seqs                = 1u;
        c3p.max_checkpoints_per_seq = 1u;
        c3p.enable_spec_tail        = true;
        auto lay = compute_recurrent_state_pool_layout(c3p);
        REQUIRE(lay.ok());
        CHECK(lay.value().seq_state_bytes > 45ull * 1024ull * 1024ull);
        CHECK(lay.value().seq_state_bytes < 52ull * 1024ull * 1024ull);
        CHECK(lay.value().spec_tail_bytes < 5ull * 1024ull * 1024ull);
        CHECK(lay.value().total_vram_bytes < 105ull * 1024ull * 1024ull);
    }

    // FaultInjector OOM on create_cpu
    RecurrentStatePoolConfig pcfg{};
    pcfg.mamba                   = cfg;
    pcfg.n_layers                = 2u;
    pcfg.max_seqs                = 3u;
    pcfg.max_checkpoints_per_seq = 2u;
    pcfg.max_spec_nodes          = 16u;
    pcfg.enable_spec_tail        = true;

    {
        ScopedFault fault(kFaultRecurrentStateOom, Status::Error(ErrorCode::OutOfMemory, "injected oom"));
        auto oom = RecurrentStatePool::create_cpu(pcfg);
        CHECK_FALSE(oom.ok());
        CHECK(oom.status().code == ErrorCode::OutOfMemory);
    }

    // Uninitialized pool checks
    {
        RecurrentStatePool empty{};
        CHECK_FALSE(empty.valid());
        CHECK(empty.serialized_seq_state_bytes() == 0u);
        CHECK(empty.layer_conv_state(0u, 0u) == nullptr);
        CHECK(empty.layer_ssm_state(0u, 0u) == nullptr);
        CHECK(empty.layer_spec_tail_conv_f16(0u) == nullptr);
        CHECK(empty.layer_spec_tail_dt_f16(0u) == nullptr);
        CHECK(empty.batched_seq_ids_dev() == nullptr);
        CHECK(empty.allocate_seq().status().code == ErrorCode::InvalidArgument);
        CHECK(empty.clear_all().ok());
        CHECK(empty.register_layer_params(0u, {}).code == ErrorCode::InvalidArgument);
    }

    auto pool_res = RecurrentStatePool::create_cpu(pcfg);
    REQUIRE(pool_res.ok());
    RecurrentStatePool& pool = pool_res.value();
    CHECK(pool.valid());
    CHECK_FALSE(pool.is_gpu_backed());
    CHECK(pool.active_seq_count() == 0u);
    CHECK(pool.batched_seq_ids_dev() != nullptr);
    CHECK(pool.layer_conv_pool_base(0u) == pool.layer_conv_state(0u, 0u));
    CHECK(pool.layer_ssm_pool_base(0u) == pool.layer_ssm_state(0u, 0u));
    CHECK(pool.seq_state_stride_floats() == pool.layout().seq_state_bytes / sizeof(float));

    // Sequence allocation, exhaustion, fork, reset, free
    auto s0 = pool.allocate_seq();
    auto s1 = pool.allocate_seq();
    auto s2 = pool.allocate_seq();
    REQUIRE(s0.ok());
    REQUIRE(s1.ok());
    REQUIRE(s2.ok());
    CHECK(s0.value() == 0u);
    CHECK(s1.value() == 1u);
    CHECK(s2.value() == 2u);
    CHECK(pool.active_seq_count() == 3u);
    CHECK(pool.allocate_seq().status().code == ErrorCode::OutOfMemory);

    // Populate s0 with non-zero state and fork into s1
    float* c0 = pool.layer_conv_state(0u, 0u);
    float* m0 = pool.layer_ssm_state(0u, 1u);
    c0[0] = 3.25f;
    c0[1] = -1.5f;
    m0[0] = 7.75f;
    REQUIRE(pool.fork_seq(0u, 1u).ok());
    CHECK(pool.layer_conv_state(1u, 0u)[0] == 3.25f);
    CHECK(pool.layer_ssm_state(1u, 1u)[0] == 7.75f);
    CHECK(pool.fork_seq(0u, 0u).ok()); // self-fork no-op
    CHECK(pool.fork_seq(0u, 9u).code == ErrorCode::InvalidArgument);

    // Direct ISpeculativeState save_checkpoint / rollback_to / commit_accepted through interface!
    ISpeculativeState* spec_iface = &pool;
    REQUIRE(spec_iface->save_checkpoint(0u, 0u).ok());
    CHECK(pool.has_checkpoint(0u, 0u));
    CHECK_FALSE(pool.has_checkpoint(0u, 1u));
    CHECK_FALSE(pool.has_checkpoint(0u, 9u));
    c0[0] = 999.0f;
    m0[0] = -888.0f;
    REQUIRE(spec_iface->save_checkpoint(0u, 1u).ok());
    REQUIRE(spec_iface->rollback_to(0u, 0u).ok());
    CHECK(c0[0] == 3.25f);
    CHECK(m0[0] == 7.75f);

    // Direct checkpoint commit selects final accepted slot checkpoint
    const std::array<int32_t, 2> direct_slots = {0, 1};
    REQUIRE(spec_iface->commit_accepted(0u, direct_slots).ok());
    CHECK(c0[0] == 999.0f);
    CHECK(m0[0] == -888.0f);
    CHECK(spec_iface->rollback_to(0u, 0u).ok());
    CHECK(c0[0] == 3.25f);

    // Checkpoint & K-tail error paths
    CHECK(spec_iface->save_checkpoint(9u, 0u).code == ErrorCode::InvalidArgument);
    CHECK(spec_iface->save_checkpoint(0u, 5u).code == ErrorCode::InvalidArgument);
    CHECK(spec_iface->rollback_to(0u, 5u).code == ErrorCode::InvalidArgument);
    CHECK(spec_iface->rollback_to(1u, 0u).code == ErrorCode::NotFound);
    CHECK(spec_iface->rollback_to(9u, 0u).code == ErrorCode::InvalidArgument);
    CHECK(spec_iface->commit_accepted(9u, direct_slots).code == ErrorCode::InvalidArgument);
    const std::array<int32_t, 17> too_many_acc{};
    CHECK(spec_iface->commit_accepted(0u, too_many_acc).code == ErrorCode::InvalidArgument);
    const std::array<int32_t, 1> neg_ckpt_slot = {-1};
    const std::array<int32_t, 1> bad_ckpt_slot = {5};
    CHECK(spec_iface->commit_accepted(0u, neg_ckpt_slot).code == ErrorCode::InvalidArgument);
    CHECK(spec_iface->commit_accepted(0u, bad_ckpt_slot).code == ErrorCode::InvalidArgument);
    CHECK(pool.fork_seq(9u, 1u).code == ErrorCode::InvalidArgument);
    CHECK(pool.acquire_seq(9u).code == ErrorCode::InvalidArgument);
    CHECK(pool.layer_conv_state(9u, 0u) == nullptr);
    CHECK(pool.layer_conv_state(0u, 9u) == nullptr);
    CHECK(pool.layer_ssm_state(9u, 0u) == nullptr);
    CHECK(pool.layer_ssm_state(0u, 9u) == nullptr);
    CHECK(pool.layer_spec_tail_conv_f16(9u) == nullptr);
    CHECK(pool.layer_spec_tail_dt_f16(9u) == nullptr);
    CHECK_FALSE(pool.is_seq_active(9u));
    CHECK_FALSE(pool.has_checkpoint(9u, 0u));
    CHECK(pool.spec_tail_recorded_nodes(0u, 9u) == 0u);

    // K-tail speculative verify + commit_accepted through ISpeculativeState (multi-layer!)
    auto fx0 = make_tiny_fixture(0x5005u);
    auto fx1 = make_tiny_fixture(0x6006u);
    auto fx0_clean = fx0;
    auto fx1_clean = fx1;

    CHECK(pool.register_layer_params(9u, {}).code == ErrorCode::InvalidArgument);
    CHECK(pool.register_layer_params(0u, {}).code == ErrorCode::InvalidArgument);
    CHECK(pool.register_layer_params(0u, {fx0.conv_w.data(), nullptr, nullptr, nullptr}).code == ErrorCode::InvalidArgument);

    // Test K-tail commit error when layer_params not yet registered + partial-layer recording!
    REQUIRE(pool.mark_spec_tail_recorded(0u, 0u, 4u).ok());
    CHECK(pool.mark_spec_tail_recorded(9u, 0u, 4u).code == ErrorCode::InvalidArgument);
    CHECK(pool.mark_spec_tail_recorded(0u, 9u, 4u).code == ErrorCode::InvalidArgument);
    CHECK(pool.mark_spec_tail_recorded(0u, 0u, 17u).code == ErrorCode::InvalidArgument);
    const std::array<int32_t, 1> slot0 = {0};
    const std::array<int32_t, 1> neg_ktail = {-1};
    CHECK(spec_iface->commit_accepted(0u, neg_ktail).code == ErrorCode::InvalidArgument);
    CHECK(spec_iface->commit_accepted(0u, slot0).code == ErrorCode::InvalidArgument); // unregistered layer_params!
    pool.clear_spec_tail_for_seq(0u);

    // Also test spec_tail disabled error on mark_spec_tail_recorded
    {
        RecurrentStatePoolConfig no_tail_cfg = pcfg;
        no_tail_cfg.enable_spec_tail         = false;
        auto nt_res                          = RecurrentStatePool::create_cpu(no_tail_cfg);
        REQUIRE(nt_res.ok());
        REQUIRE(nt_res.value().acquire_seq(0u).ok());
        CHECK(nt_res.value().mark_spec_tail_recorded(0u, 0u, 1u).code == ErrorCode::InvalidArgument);
        CHECK(nt_res.value().layer_spec_tail_conv_f16(0u) == nullptr);
        CHECK(nt_res.value().layer_spec_tail_dt_f16(0u) == nullptr);
    }

    // Register layer 0 with biases, layer 1 without optional biases (exercises nullptr bias branches!)
    REQUIRE(pool.register_layer_params(0u, {fx0.conv_w.data(), fx0.conv_bias.data(), fx0.A.data(), fx0.dt_bias.data()}).ok());
    REQUIRE(pool.register_layer_params(1u, {fx1.conv_w.data(), nullptr, fx1.A.data(), nullptr}).ok());

    // Partial-layer K-tail commit (only layer 0 recorded, layer 1 skipped via continue!)
    REQUIRE(pool.mark_spec_tail_recorded(0u, 0u, 1u).ok());
    REQUIRE(pool.commit_accepted(0u, slot0).ok());

    // Now restore full layer 1 with biases for exact 2-layer K-tail test
    REQUIRE(pool.register_layer_params(1u, {fx1.conv_w.data(), fx1.conv_bias.data(), fx1.A.data(), fx1.dt_bias.data()}).ok());

    std::copy(fx0.conv_state.begin(), fx0.conv_state.end(), pool.layer_conv_state(0u, 0u));
    std::copy(fx0.ssm_state.begin(), fx0.ssm_state.end(), pool.layer_ssm_state(0u, 0u));
    std::copy(fx1.conv_state.begin(), fx1.conv_state.end(), pool.layer_conv_state(0u, 1u));
    std::copy(fx1.ssm_state.begin(), fx1.ssm_state.end(), pool.layer_ssm_state(0u, 1u));

    const auto proj0 = make_proj_f16(cfg, 4u, 0x7007u);
    const auto proj1 = make_proj_f16(cfg, 4u, 0x8008u);
    const std::array<int32_t, 4> chain = {-1, 0, 1, 2};
    std::vector<uint16_t> y_tmp(4u * cfg.d_inner());

    auto t0_conv = std::span<uint16_t>(pool.layer_spec_tail_conv_f16(0u), 4u * cfg.conv_dim());
    auto t0_dt   = std::span<uint16_t>(pool.layer_spec_tail_dt_f16(0u), 4u * cfg.n_heads);
    auto t1_conv = std::span<uint16_t>(pool.layer_spec_tail_conv_f16(1u), 4u * cfg.conv_dim());
    auto t1_dt   = std::span<uint16_t>(pool.layer_spec_tail_dt_f16(1u), 4u * cfg.n_heads);

    REQUIRE(mamba2_reference_cpu(
                cfg, proj0, fx0.conv_w, fx0.conv_bias, fx0.A, fx0.D, fx0.dt_bias, fx0.norm_w,
                std::span<float>(pool.layer_conv_state(0u, 0u), static_cast<size_t>(cfg.conv_state_elems())),
                std::span<float>(pool.layer_ssm_state(0u, 0u), static_cast<size_t>(cfg.ssm_state_elems())),
                y_tmp, 4u, chain, false, t0_conv, t0_dt)
                .ok());
    REQUIRE(mamba2_reference_cpu(
                cfg, proj1, fx1.conv_w, fx1.conv_bias, fx1.A, fx1.D, fx1.dt_bias, fx1.norm_w,
                std::span<float>(pool.layer_conv_state(0u, 1u), static_cast<size_t>(cfg.conv_state_elems())),
                std::span<float>(pool.layer_ssm_state(0u, 1u), static_cast<size_t>(cfg.ssm_state_elems())),
                y_tmp, 4u, chain, false, t1_conv, t1_dt)
                .ok());
    REQUIRE(pool.mark_spec_tail_recorded(0u, 0u, 4u).ok());
    REQUIRE(pool.mark_spec_tail_recorded(0u, 1u, 4u).ok());
    CHECK(pool.spec_tail_recorded_nodes(0u, 0u) == 4u);
    CHECK(pool.spec_tail_recorded_nodes(1u, 0u) == 0u);
    CHECK(pool.mark_spec_tail_recorded(0u, 0u, 0u).code == ErrorCode::InvalidArgument);

    // Out-of-bounds slot in K-tail commit fails cleanly
    const std::array<int32_t, 1> oob_ktail = {5};
    CHECK(spec_iface->commit_accepted(0u, oob_ktail).code == ErrorCode::InvalidArgument);

    // Empty accept clears K-tail without mutating live anchor state!
    REQUIRE(spec_iface->commit_accepted(0u, {}).ok());
    CHECK(pool.spec_tail_recorded_nodes(0u, 0u) == 0u);
    CHECK(max_abs_diff_f32_cpu(
              std::span<const float>(pool.layer_ssm_state(0u, 0u), fx0.ssm_state.size()),
              fx0.ssm_state) == 0.0f);

    // Re-mark and commit partial prefix [0, 1]
    REQUIRE(pool.mark_spec_tail_recorded(0u, 0u, 4u).ok());
    REQUIRE(pool.mark_spec_tail_recorded(0u, 1u, 4u).ok());
    const std::array<int32_t, 2> partial = {0, 1};
    REQUIRE(spec_iface->commit_accepted(0u, partial).ok());

    REQUIRE(mamba2_reference_cpu(
                cfg, std::span<const uint16_t>(proj0).subspan(0, 2u * cfg.proj_dim()),
                fx0_clean.conv_w, fx0_clean.conv_bias, fx0_clean.A, fx0_clean.D, fx0_clean.dt_bias,
                fx0_clean.norm_w, fx0_clean.conv_state, fx0_clean.ssm_state,
                std::span<uint16_t>(y_tmp).subspan(0, 2u * cfg.d_inner()), 2u)
                .ok());
    REQUIRE(mamba2_reference_cpu(
                cfg, std::span<const uint16_t>(proj1).subspan(0, 2u * cfg.proj_dim()),
                fx1_clean.conv_w, fx1_clean.conv_bias, fx1_clean.A, fx1_clean.D, fx1_clean.dt_bias,
                fx1_clean.norm_w, fx1_clean.conv_state, fx1_clean.ssm_state,
                std::span<uint16_t>(y_tmp).subspan(0, 2u * cfg.d_inner()), 2u)
                .ok());
    CHECK(max_abs_diff_f32_cpu(
              std::span<const float>(pool.layer_ssm_state(0u, 0u), fx0_clean.ssm_state.size()),
              fx0_clean.ssm_state) == 0.0f);
    CHECK(max_abs_diff_f32_cpu(
              std::span<const float>(pool.layer_ssm_state(0u, 1u), fx1_clean.ssm_state.size()),
              fx1_clean.ssm_state) == 0.0f);

    // Test K-tail commit with null optional biases on layer 1 (exercises nullptr conv_bias / dt_bias)
    {
        REQUIRE(pool.register_layer_params(1u, {fx1.conv_w.data(), nullptr, fx1.A.data(), nullptr}).ok());
        REQUIRE(pool.mark_spec_tail_recorded(0u, 1u, 2u).ok());
        const std::array<int32_t, 1> s0_only = {0};
        REQUIRE(pool.commit_accepted(0u, s0_only).ok());
        REQUIRE(pool.register_layer_params(1u, {fx1.conv_w.data(), fx1.conv_bias.data(), fx1.A.data(), fx1.dt_bias.data()}).ok());
    }

    // Export / Import round-trip + corruption detection (--cache-disk contract)
    CHECK(pool.export_seq_state(9u).status().code == ErrorCode::InvalidArgument);
    CHECK(pool.import_seq_state(9u, {}).code == ErrorCode::InvalidArgument);
    auto blob_res = pool.export_seq_state(0u);
    REQUIRE(blob_res.ok());
    auto blob = std::move(blob_res.value());
    CHECK(blob.size() == pool.serialized_seq_state_bytes());

    REQUIRE(pool.reset_seq(2u).ok());
    REQUIRE(pool.import_seq_state(2u, blob).ok());
    CHECK(std::memcmp(pool.layer_ssm_state(0u, 0u), pool.layer_ssm_state(2u, 0u),
                      static_cast<size_t>(cfg.ssm_state_bytes())) == 0);
    CHECK(std::memcmp(pool.layer_conv_state(0u, 1u), pool.layer_conv_state(2u, 1u),
                      static_cast<size_t>(cfg.conv_state_bytes())) == 0);

    // Corrupt snapshot checks (every single header geometry field + payload length + SHA-256!)
    CHECK(pool.import_seq_state(2u, std::span<const uint8_t>(blob).subspan(0, 16)).code == ErrorCode::CorruptFormat);
    {
        auto bad_magic = blob;
        bad_magic[0] = 'X';
        CHECK(pool.import_seq_state(2u, bad_magic).code == ErrorCode::CorruptFormat);
    }
    for (size_t off : {8u, 12u, 16u, 20u, 24u, 28u, 32u, 40u}) {
        auto mutated = blob;
        mutated[off] ^= 0x01u;
        CHECK(pool.import_seq_state(2u, mutated).code == ErrorCode::InvalidArgument);
    }
    {
        auto truncated_pay = blob;
        truncated_pay.pop_back();
        CHECK(pool.import_seq_state(2u, truncated_pay).code == ErrorCode::InvalidArgument);
    }
    {
        auto bad_hash = blob;
        bad_hash.back() ^= 0x55u;
        CHECK(pool.import_seq_state(2u, bad_hash).code == ErrorCode::CorruptFormat);
    }

    // Free, async CPU delegates & clear_all
    const std::array<uint32_t, 2> valid_ids = {0u, 2u};
    const std::array<uint32_t, 1> bad_id    = {99u};
    const std::array<uint32_t, 4> too_many_ids = {0u, 1u, 2u, 0u};
    HipStream dummy_stream{};
    pool.bind_stream(&dummy_stream);
    CHECK(pool.bound_stream() == &dummy_stream);
    pool.bind_stream(nullptr);
    CHECK(pool.device_id() == -1);
    CHECK(pool.upload_batched_seq_ids_async(dummy_stream, {}).ok());
    CHECK(pool.upload_batched_seq_ids_async(dummy_stream, valid_ids).ok());
    CHECK(pool.batched_seq_ids_dev()[0] == 0u);
    CHECK(pool.batched_seq_ids_dev()[1] == 2u);
    CHECK(pool.upload_batched_seq_ids_async(dummy_stream, bad_id).code == ErrorCode::InvalidArgument);
    CHECK(pool.upload_batched_seq_ids_async(dummy_stream, too_many_ids).code == ErrorCode::InvalidArgument);
    {
        RecurrentStatePool uninit{};
        CHECK(uninit.upload_batched_seq_ids_async(dummy_stream, valid_ids).code == ErrorCode::InvalidArgument);
        CHECK(uninit.acquire_seq(0u).code == ErrorCode::InvalidArgument);
        CHECK(uninit.reset_seq(0u).code == ErrorCode::InvalidArgument);
        CHECK(uninit.clear_all_async(dummy_stream).ok());
    }
    REQUIRE(pool.save_checkpoint_async(dummy_stream, 0u, 0u).ok());
    REQUIRE(pool.rollback_to_async(dummy_stream, 0u, 0u).ok());
    REQUIRE(pool.fork_seq_async(dummy_stream, 0u, 2u).ok());
    REQUIRE(pool.reset_seq_async(dummy_stream, 2u).ok());
    REQUIRE(pool.commit_accepted_async(dummy_stream, 0u, {}).ok());
    REQUIRE(pool.export_seq_state(dummy_stream, 0u).ok());
    REQUIRE(pool.import_seq_state(dummy_stream, 2u, blob).ok());

    REQUIRE(pool.free_seq(1u).ok());
    CHECK(pool.free_seq(1u).code == ErrorCode::NotFound);
    CHECK(pool.active_seq_count() == 2u);
    REQUIRE(pool.clear_all_async(dummy_stream).ok());
    CHECK(pool.active_seq_count() == 0u);

    // WP2.2F Defect 1 & 2: Raw unhashed export/import, checkpoint export, VALREC01 wrap/unwrap,
    // split K-tail commit with clear_spec_tail=false, and max_seqs=1 slot recovery after error!
    {
        RecurrentStatePoolConfig scfg{};
        scfg.mamba                   = cfg;
        scfg.n_layers                = 2u;
        scfg.max_seqs                = 1u;
        scfg.max_checkpoints_per_seq = 1u;
        scfg.max_spec_nodes          = 16u;
        scfg.enable_spec_tail        = true;
        auto sp_res = RecurrentStatePool::create_cpu(scfg);
        REQUIRE(sp_res.ok());
        auto& spool = sp_res.value();

        // Slot allocation, simulated failure recovery (must free cleanly so next request succeeds!)
        auto a0 = spool.allocate_seq();
        REQUIRE(a0.ok());
        CHECK(a0.value() == 0u);
        CHECK(spool.allocate_seq().status().code == ErrorCode::OutOfMemory);
        spool.layer_conv_state(0u, 0u)[0] = 42.5f;
        spool.layer_ssm_state(0u, 1u)[0]  = -19.25f;
        // Simulated failure cleanup frees slot 0
        REQUIRE(spool.free_seq(0u).ok());
        CHECK(spool.active_seq_count() == 0u);
        auto a1 = spool.allocate_seq();
        REQUIRE(a1.ok());
        CHECK(a1.value() == 0u);
        CHECK(spool.layer_conv_state(0u, 0u)[0] == 0.0f);
        CHECK(spool.layer_ssm_state(0u, 1u)[0] == 0.0f);

        // Raw export / checkpoint export / import + VALREC01 wrap / unwrap
        spool.layer_conv_state(0u, 0u)[0] = 11.25f;
        spool.layer_ssm_state(0u, 1u)[0]  = -33.5f;
        CHECK(spool.export_seq_state_raw(9u).status().code == ErrorCode::InvalidArgument);
        CHECK(spool.export_seq_state_raw(dummy_stream, 9u).status().code == ErrorCode::InvalidArgument);
        CHECK(spool.export_checkpoint_raw(9u, 0u).status().code == ErrorCode::InvalidArgument);
        CHECK(spool.export_checkpoint_raw(0u, 5u).status().code == ErrorCode::InvalidArgument);
        CHECK(spool.export_checkpoint_raw(0u, 0u).status().code == ErrorCode::NotFound);
        CHECK(spool.export_checkpoint_raw(dummy_stream, 9u, 0u).status().code == ErrorCode::InvalidArgument);
        CHECK(spool.export_checkpoint_raw(dummy_stream, 0u, 5u).status().code == ErrorCode::InvalidArgument);
        CHECK(spool.export_checkpoint_raw(dummy_stream, 0u, 0u).status().code == ErrorCode::NotFound);

        auto raw_live = spool.export_seq_state_raw(0u);
        REQUIRE(raw_live.ok());
        CHECK(raw_live.value().size() == spool.layout().seq_state_bytes);
        auto raw_live_s = spool.export_seq_state_raw(dummy_stream, 0u);
        REQUIRE(raw_live_s.ok());
        CHECK(raw_live_s.value() == raw_live.value());

        REQUIRE(spool.save_checkpoint_async(dummy_stream, 0u, 0u).ok());
        spool.layer_conv_state(0u, 0u)[0] = 999.0f;
        auto raw_ckpt = spool.export_checkpoint_raw(0u, 0u);
        REQUIRE(raw_ckpt.ok());
        CHECK(raw_ckpt.value() == raw_live.value());
        auto raw_ckpt_s = spool.export_checkpoint_raw(dummy_stream, 0u, 0u);
        REQUIRE(raw_ckpt_s.ok());
        CHECK(raw_ckpt_s.value() == raw_live.value());

        // VALREC01 wrap & unwrap round-trip + error branches
        RecurrentStatePool uninit_wrap{};
        CHECK(uninit_wrap.wrap_raw_state_to_valrec(raw_live.value()).status().code == ErrorCode::InvalidArgument);
        CHECK(uninit_wrap.unwrap_valrec_to_raw(blob).status().code == ErrorCode::InvalidArgument);
        std::vector<uint8_t> bad_raw(4u, 0u);
        CHECK(spool.wrap_raw_state_to_valrec(bad_raw).status().code == ErrorCode::InvalidArgument);
        auto wrapped = spool.wrap_raw_state_to_valrec(raw_live.value());
        REQUIRE(wrapped.ok());
        auto unwrapped = spool.unwrap_valrec_to_raw(wrapped.value());
        REQUIRE(unwrapped.ok());
        CHECK(unwrapped.value() == raw_live.value());

        // Import raw (both overloads) + size mismatch & invalid seq errors
        CHECK(spool.import_seq_state_raw(9u, raw_live.value()).code == ErrorCode::InvalidArgument);
        CHECK(spool.import_seq_state_raw(0u, bad_raw).code == ErrorCode::InvalidArgument);
        REQUIRE(spool.reset_seq(0u).ok());
        REQUIRE(spool.import_seq_state_raw(0u, raw_live.value()).ok());
        CHECK(spool.layer_conv_state(0u, 0u)[0] == 11.25f);
        CHECK(spool.layer_ssm_state(0u, 1u)[0] == -33.5f);
        REQUIRE(spool.reset_seq(0u).ok());
        REQUIRE(spool.import_seq_state_raw(dummy_stream, 0u, raw_live.value()).ok());
        CHECK(spool.layer_conv_state(0u, 0u)[0] == 11.25f);

        // Split K-tail commit with clear_spec_tail=false -> save_checkpoint -> clear_spec_tail=true
        auto sfx0 = make_tiny_fixture(0x5151u);
        auto sfx1 = make_tiny_fixture(0x6262u);
        auto sfx0_mid = sfx0;
        auto sfx0_end = sfx0;
        REQUIRE(spool.register_layer_params(0u, {sfx0.conv_w.data(), sfx0.conv_bias.data(), sfx0.A.data(), sfx0.dt_bias.data()}).ok());
        REQUIRE(spool.register_layer_params(1u, {sfx1.conv_w.data(), sfx1.conv_bias.data(), sfx1.A.data(), sfx1.dt_bias.data()}).ok());
        std::copy(sfx0.conv_state.begin(), sfx0.conv_state.end(), spool.layer_conv_state(0u, 0u));
        std::copy(sfx0.ssm_state.begin(), sfx0.ssm_state.end(), spool.layer_ssm_state(0u, 0u));
        std::copy(sfx1.conv_state.begin(), sfx1.conv_state.end(), spool.layer_conv_state(0u, 1u));
        std::copy(sfx1.ssm_state.begin(), sfx1.ssm_state.end(), spool.layer_ssm_state(0u, 1u));

        const auto sp0 = make_proj_f16(cfg, 4u, 0x7171u);
        const auto sp1 = make_proj_f16(cfg, 4u, 0x8282u);
        std::vector<uint16_t> sy_tmp(4u * cfg.d_inner());
        const std::array<int32_t, 4> s_chain = {-1, 0, 1, 2};
        REQUIRE(mamba2_reference_cpu(
                    cfg, sp0, sfx0.conv_w, sfx0.conv_bias, sfx0.A, sfx0.D, sfx0.dt_bias, sfx0.norm_w,
                    std::span<float>(spool.layer_conv_state(0u, 0u), static_cast<size_t>(cfg.conv_state_elems())),
                    std::span<float>(spool.layer_ssm_state(0u, 0u), static_cast<size_t>(cfg.ssm_state_elems())),
                    sy_tmp, 4u, s_chain, false,
                    std::span<uint16_t>(spool.layer_spec_tail_conv_f16(0u), 4u * cfg.conv_dim()),
                    std::span<uint16_t>(spool.layer_spec_tail_dt_f16(0u), 4u * cfg.n_heads)).ok());
        REQUIRE(mamba2_reference_cpu(
                    cfg, sp1, sfx1.conv_w, sfx1.conv_bias, sfx1.A, sfx1.D, sfx1.dt_bias, sfx1.norm_w,
                    std::span<float>(spool.layer_conv_state(0u, 1u), static_cast<size_t>(cfg.conv_state_elems())),
                    std::span<float>(spool.layer_ssm_state(0u, 1u), static_cast<size_t>(cfg.ssm_state_elems())),
                    sy_tmp, 4u, s_chain, false,
                    std::span<uint16_t>(spool.layer_spec_tail_conv_f16(1u), 4u * cfg.conv_dim()),
                    std::span<uint16_t>(spool.layer_spec_tail_dt_f16(1u), 4u * cfg.n_heads)).ok());
        REQUIRE(spool.mark_spec_tail_recorded(0u, 0u, 4u).ok());
        REQUIRE(spool.mark_spec_tail_recorded(0u, 1u, 4u).ok());

        const std::array<int32_t, 2> part_a = {0, 1};
        const std::array<int32_t, 2> part_b = {2, 3};
        REQUIRE(spool.commit_accepted_async(dummy_stream, 0u, part_a, nullptr, 0u, /*clear_spec_tail=*/false).ok());
        CHECK(spool.spec_tail_recorded_nodes(0u, 0u) == 4u); // preserved for second half!
        REQUIRE(spool.save_checkpoint_async(dummy_stream, 0u, 0u).ok());
        REQUIRE(spool.commit_accepted_async(dummy_stream, 0u, part_b, nullptr, 0u, /*clear_spec_tail=*/true).ok());
        CHECK(spool.spec_tail_recorded_nodes(0u, 0u) == 0u); // cleared after second half!

        REQUIRE(mamba2_reference_cpu(
                    cfg, std::span<const uint16_t>(sp0).subspan(0, 2u * cfg.proj_dim()),
                    sfx0_mid.conv_w, sfx0_mid.conv_bias, sfx0_mid.A, sfx0_mid.D, sfx0_mid.dt_bias,
                    sfx0_mid.norm_w, sfx0_mid.conv_state, sfx0_mid.ssm_state,
                    std::span<uint16_t>(sy_tmp).subspan(0, 2u * cfg.d_inner()), 2u).ok());
        REQUIRE(mamba2_reference_cpu(
                    cfg, sp0, sfx0_end.conv_w, sfx0_end.conv_bias, sfx0_end.A, sfx0_end.D, sfx0_end.dt_bias,
                    sfx0_end.norm_w, sfx0_end.conv_state, sfx0_end.ssm_state, sy_tmp, 4u).ok());
        CHECK(max_abs_diff_f32_cpu(
                  std::span<const float>(spool.layer_ssm_state(0u, 0u), sfx0_end.ssm_state.size()),
                  sfx0_end.ssm_state) <= 1e-5f);
        REQUIRE(spool.rollback_to_async(dummy_stream, 0u, 0u).ok());
        CHECK(max_abs_diff_f32_cpu(
                  std::span<const float>(spool.layer_ssm_state(0u, 0u), sfx0_mid.ssm_state.size()),
                  sfx0_mid.ssm_state) <= 1e-5f);
    }
}

TEST_CASE("WP2.1 RecurrentBlock validation, scratch planners, and host guard paths") {
    ScopedDiagnosticCapture diag_cap(false);
    const Mamba2Config cfg = make_tiny_cfg();
    uint8_t dummy_w[256]{};
    float   dummy_f32[64]{};
    uint16_t dummy_u16[64]{};
    uint32_t dummy_u32[8]{};

    // Zero d_model fails
    RecurrentBlock empty_blk{};
    CHECK(empty_blk.validate().code == ErrorCode::InvalidArgument);

    // Idle rank (n_heads == 0, d_model > 0) validates cleanly with 0 scratch
    RecurrentBlockConfig idle_cfg{};
    idle_cfg.mamba.d_model = 64u;
    RecurrentBlock idle_blk(idle_cfg, {});
    CHECK_FALSE(idle_blk.has_local_work());
    CHECK(idle_blk.validate().ok());
    CHECK(idle_blk.required_gemm_scratch_bytes(16u) == 0u);
    CHECK(idle_blk.required_mamba_scratch_bytes(16u) == 0u);
    CHECK(idle_blk.required_scratch_bytes(16u).total_bytes == 0u);

    // Active block validation checks (exercise every single failure branch!)
    RecurrentBlockConfig bcfg{};
    bcfg.layer_idx           = 0u;
    bcfg.recurrent_layer_idx = 0u;
    bcfg.mamba               = cfg;

    {
        RecurrentBlockConfig bad_mcfg = bcfg;
        bad_mcfg.mamba.d_conv         = 1u; // has_local_work()==true, invalid d_conv
        CHECK(RecurrentBlock(bad_mcfg, {}).validate().code == ErrorCode::InvalidArgument);
    }

    RecurrentBlockWeights bw{};
    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // invalid W_in
    bw.W_in = WeightTensor::make_repacked(dummy_w, cfg.proj_dim() + 1u, cfg.d_model, QuantId::Q8_0);
    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // wrong W_in.rows
    bw.W_in = WeightTensor::make_repacked(dummy_w, cfg.proj_dim(), cfg.d_model + 1u, QuantId::Q8_0);
    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // wrong W_in.cols
    bw.W_in = WeightTensor::make_repacked(dummy_w, cfg.proj_dim(), cfg.d_model, QuantId::Q8_0);

    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // invalid W_out
    bw.W_out = WeightTensor::make_repacked(dummy_w, cfg.d_model + 1u, cfg.d_inner(), QuantId::Q8_0);
    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // wrong W_out.rows
    bw.W_out = WeightTensor::make_repacked(dummy_w, cfg.d_model, cfg.d_inner() + 1u, QuantId::Q8_0);
    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // wrong W_out.cols
    bw.W_out = WeightTensor::make_repacked(dummy_w, cfg.d_model, cfg.d_inner(), QuantId::Q8_0);

    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // null conv_w
    bw.conv_w_f32 = dummy_f32;
    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // null A
    bw.A_f32      = dummy_f32;
    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // null D
    bw.D_f32      = dummy_f32;
    CHECK(RecurrentBlock(bcfg, bw).validate().code == ErrorCode::InvalidArgument); // null norm_w
    bw.norm_w_f32 = dummy_f32;

    RecurrentBlock blk(bcfg, bw);
    CHECK(blk.has_local_work());
    CHECK(blk.validate().ok());
    CHECK(blk.config().mamba.proj_dim() == cfg.proj_dim());
    CHECK(blk.weights().W_in.rows == cfg.proj_dim());

    // Scratch planners (T == 0 on active block as well as idle block!)
    CHECK(blk.required_gemm_scratch_bytes(0u) == 0u);
    CHECK(blk.required_mamba_scratch_bytes(0u) == 0u);
    const auto req0   = blk.required_scratch_bytes(0u);
    const auto req1   = blk.required_scratch_bytes(1u);
    const auto req512 = blk.required_scratch_bytes(512u);
    CHECK(req0.total_bytes == 0u);
    CHECK(req1.total_bytes > 0u);
    CHECK(req512.total_bytes > req1.total_bytes);
    CHECK(req512.total_bytes ==
          req512.proj_f16_bytes + req512.y_norm_f16_bytes + req512.gemm_bytes + req512.mamba_bytes);

    // forward_local & forward_local_batched host guard paths
    HipStream invalid_stream{};
    RecurrentForwardInputs fin{};
    RecurrentScratchBuffers sb{};
    CHECK(empty_blk.forward_local(invalid_stream, fin, sb).code == ErrorCode::InvalidArgument);
    CHECK(blk.forward_local(invalid_stream, fin, sb).ok()); // T == 0 no-op
    fin.T = 1u;
    CHECK(blk.forward_local(invalid_stream, fin, sb).code == ErrorCode::InvalidArgument); // null out_partial_f32
    fin.out_partial_f32 = dummy_f32;
    CHECK_FALSE(idle_blk.forward_local(invalid_stream, fin, sb).ok()); // idle rank without valid stream/HIP
    CHECK(blk.forward_local(invalid_stream, fin, sb).code == ErrorCode::InvalidArgument); // null proj_f16
    sb.proj_f16 = dummy_u16;
    CHECK(blk.forward_local(invalid_stream, fin, sb).code == ErrorCode::InvalidArgument); // null y_norm_f16
    sb.y_norm_f16 = dummy_u16;
    CHECK(blk.forward_local(invalid_stream, fin, sb).code == ErrorCode::InvalidArgument); // missing conv_state
    fin.conv_state_f32 = dummy_f32;
    CHECK(blk.forward_local(invalid_stream, fin, sb).code == ErrorCode::InvalidArgument); // missing ssm_state
    fin.conv_state_f32 = nullptr;

    // Pool-resolved inactive seq_id & disabled spec_tail errors
    RecurrentStatePoolConfig pcfg{};
    pcfg.mamba            = cfg;
    pcfg.n_layers         = 1u;
    pcfg.max_seqs         = 2u;
    pcfg.enable_spec_tail = false;
    auto pool_res = RecurrentStatePool::create_cpu(pcfg);
    REQUIRE(pool_res.ok());
    fin.state_pool = &pool_res.value();
    fin.seq_id     = 0u;
    CHECK(blk.forward_local(invalid_stream, fin, sb).code == ErrorCode::NotFound); // inactive seq
    REQUIRE(pool_res.value().acquire_seq(0u).ok());
    fin.record_spec_tail = true;
    CHECK(blk.forward_local(invalid_stream, fin, sb).code == ErrorCode::InvalidArgument); // spec_tail disabled
    fin.record_spec_tail = false;
    CHECK_FALSE(blk.forward_local(invalid_stream, fin, sb).ok()); // reaches GEMM dispatch (invalid stream / no HIP)

    // Batched host guard paths
    RecurrentBatchedForwardInputs bfin{};
    CHECK(empty_blk.forward_local_batched(invalid_stream, bfin, sb).code == ErrorCode::InvalidArgument);
    CHECK(blk.forward_local_batched(invalid_stream, bfin, sb).ok()); // B == 0 no-op
    bfin.B = 33u;
    CHECK(blk.forward_local_batched(invalid_stream, bfin, sb).code == ErrorCode::InvalidArgument);
    bfin.B = 2u;
    CHECK(blk.forward_local_batched(invalid_stream, bfin, sb).code == ErrorCode::InvalidArgument); // null out_partial
    bfin.out_partial_f32 = dummy_f32;
    CHECK(blk.forward_local_batched(invalid_stream, bfin, sb).code == ErrorCode::InvalidArgument); // null seq_ids
    bfin.seq_ids_dev = dummy_u32;
    CHECK_FALSE(idle_blk.forward_local_batched(invalid_stream, bfin, sb).ok()); // idle rank without valid stream/HIP
    RecurrentScratchBuffers empty_sb{};
    CHECK(blk.forward_local_batched(invalid_stream, bfin, empty_sb).code == ErrorCode::InvalidArgument);
    empty_sb.proj_f16 = dummy_u16;
    CHECK(blk.forward_local_batched(invalid_stream, bfin, empty_sb).code == ErrorCode::InvalidArgument);
    CHECK(blk.forward_local_batched(invalid_stream, bfin, sb).code == ErrorCode::InvalidArgument); // missing conv_pool
    bfin.conv_state_pool_f32 = dummy_f32;
    CHECK(blk.forward_local_batched(invalid_stream, bfin, sb).code == ErrorCode::InvalidArgument); // missing ssm_pool
    bfin.conv_state_pool_f32 = nullptr;
    bfin.state_pool          = &pool_res.value();
    CHECK_FALSE(blk.forward_local_batched(invalid_stream, bfin, sb).ok()); // reaches GEMM dispatch (invalid stream / no HIP)

    // allreduce_output no-op when world_size <= 1 or T == 0
    TpWorld default_world{};
    CHECK(RecurrentBlock::allreduce_output(default_world, {}, 1u, cfg.d_model).ok());
    CHECK(RecurrentBlock::allreduce_output(default_world, {}, 0u, cfg.d_model).ok());
    CHECK(RecurrentBlock::allreduce_output(default_world, {}, 1u, 0u).ok());
}

TEST_CASE("M2 Lane B Zone-1: Cascade-3 eviction action planner, repeat_last_n window, and recurrent checkpoint guard") {
    using namespace valinor::engine::models;

    // 1. C2: plan_cascade3_prefill_drafter_action — exhaustive matrix
    CHECK(plan_cascade3_prefill_drafter_action(false, true, true, 16384u, 20000u) ==
          Cascade3PrefillDrafterAction::None);
    CHECK(plan_cascade3_prefill_drafter_action(true, false, false, 16384u, 20000u) ==
          Cascade3PrefillDrafterAction::None);
    CHECK(plan_cascade3_prefill_drafter_action(true, true, false, 0u, 20000u) ==
          Cascade3PrefillDrafterAction::UseResident);
    CHECK(plan_cascade3_prefill_drafter_action(true, true, false, 16384u, 16383u) ==
          Cascade3PrefillDrafterAction::UseResident);
    CHECK(plan_cascade3_prefill_drafter_action(true, true, true, 0u, 20000u) ==
          Cascade3PrefillDrafterAction::RestoreNow);
    CHECK(plan_cascade3_prefill_drafter_action(true, true, true, 16384u, 64u) ==
          Cascade3PrefillDrafterAction::RestoreNow);
    CHECK(plan_cascade3_prefill_drafter_action(true, true, false, 16384u, 16384u) ==
          Cascade3PrefillDrafterAction::EvictNow);
    CHECK(plan_cascade3_prefill_drafter_action(true, true, true, 16384u, 16384u) ==
          Cascade3PrefillDrafterAction::KeepAlreadyEvicted);
    CHECK(plan_cascade3_prefill_drafter_action(true, true, true, 16384u, 32768u) ==
          Cascade3PrefillDrafterAction::KeepAlreadyEvicted);

    // 2. C2: NemotronHMoeRunner::set_drafter / clear_kv preserve evicted state via clear_pending_taps()
    {
        class MockEvictDrafter final : public IDrafter {
        public:
            bool evicted = false;
            [[nodiscard]] std::span<const uint32_t> target_tap_layers() const noexcept override { return {}; }
            [[nodiscard]] Status propose_tree(const HipStream&, int32_t, const void*, const TreeConfig&, DraftTree&) override {
                return Status::Ok();
            }
            [[nodiscard]] Status commit_accepted(std::span<const int32_t>, std::span<const int32_t>) override {
                return Status::Ok();
            }
            [[nodiscard]] Status evict_for_prefill() override {
                evicted = true;
                return Status::Ok();
            }
            [[nodiscard]] Status restore_after_prefill(const HipStream&, VramArena&) override {
                evicted = false;
                return Status::Ok();
            }
            [[nodiscard]] bool is_evicted() const noexcept override { return evicted; }
        };

        NemotronHMoeRunner runner;
        MockEvictDrafter   mock_drafter;
        CHECK_FALSE(runner.can_run_pre_ttft_header_step(0u));
        mock_drafter.evicted = false;
        runner.set_drafter(&mock_drafter);
        CHECK_FALSE(runner.can_run_pre_ttft_header_step(0u));

        mock_drafter.evicted = true;
        CHECK(runner.can_run_pre_ttft_header_step(0u));
        runner.set_drafter(&mock_drafter); // exercises clear_pending_taps() with evicted drafter
        CHECK(runner.can_run_pre_ttft_header_step(0u));

        mock_drafter.evicted = false;
        runner.set_drafter(&mock_drafter); // exercises clear_pending_taps() with resident drafter
        CHECK_FALSE(runner.can_run_pre_ttft_header_step(0u));

        runner.set_drafter(nullptr);
        CHECK_FALSE(runner.can_run_pre_ttft_header_step(0u));
    }

    // 3. C6: resolve_penalty_history_window — exact solo/batched parity across all modes
    {
        const std::vector<int32_t> hist = {10, 20, 30, 40, 50, 60, 70, 80};

        // Disabled by caller (e.g., compute_logits == false)
        SamplingConfig sc{};
        sc.repeat_penalty = 1.25f;
        sc.repeat_last_n  = 4;
        const auto off = resolve_penalty_history_window(sc, hist, 256u, /*enabled=*/false);
        CHECK_FALSE(off.active);
        CHECK(off.tokens.empty());
        CHECK(off.repeat_penalty == doctest::Approx(1.0f));
        CHECK(off.presence_penalty == doctest::Approx(0.0f));
        CHECK(off.frequency_penalty == doctest::Approx(0.0f));

        // Disabled by repeat_last_n == 0 even with all penalties active
        sc.repeat_penalty    = 1.5f;
        sc.presence_penalty  = 0.4f;
        sc.frequency_penalty = 0.2f;
        sc.repeat_last_n     = 0;
        const auto zero_win = resolve_penalty_history_window(sc, hist, 256u, /*enabled=*/true);
        CHECK_FALSE(zero_win.active);
        CHECK(zero_win.tokens.empty());
        CHECK(zero_win.repeat_penalty == doctest::Approx(1.0f));
        CHECK(zero_win.presence_penalty == doctest::Approx(0.0f));
        CHECK(zero_win.frequency_penalty == doctest::Approx(0.0f));

        // Neutral penalties -> inactive, zero history uploaded
        SamplingConfig neutral{};
        neutral.repeat_last_n = 64;
        const auto neut = resolve_penalty_history_window(neutral, hist, 256u, true);
        CHECK_FALSE(neut.active);
        CHECK(neut.tokens.empty());

        // Presence-only penalty with positive repeat_last_n < hist.size()
        SamplingConfig pres{};
        pres.presence_penalty = 0.5f;
        pres.repeat_last_n    = 3;
        const auto p_win = resolve_penalty_history_window(pres, hist, 256u, true);
        CHECK(p_win.active);
        CHECK(p_win.presence_penalty == doctest::Approx(0.5f));
        REQUIRE(p_win.tokens.size() == 3u);
        CHECK(p_win.tokens[0] == 60);
        CHECK(p_win.tokens[1] == 70);
        CHECK(p_win.tokens[2] == 80);

        // Frequency-only penalty with repeat_last_n > hist.size() -> full history
        SamplingConfig freq{};
        freq.frequency_penalty = 0.3f;
        freq.repeat_last_n     = 64;
        const auto f_win = resolve_penalty_history_window(freq, hist, 256u, true);
        CHECK(f_win.active);
        CHECK(f_win.frequency_penalty == doctest::Approx(0.3f));
        REQUIRE(f_win.tokens.size() == hist.size());
        CHECK(f_win.tokens.front() == 10);
        CHECK(f_win.tokens.back() == 80);

        // Negative repeat_last_n (-1) -> full history capped to max_gpu_history_tokens
        SamplingConfig full_neg{};
        full_neg.repeat_penalty = 1.2f;
        full_neg.repeat_last_n  = -1;
        const auto neg_cap = resolve_penalty_history_window(full_neg, hist, 5u, true);
        CHECK(neg_cap.active);
        REQUIRE(neg_cap.tokens.size() == 5u);
        CHECK(neg_cap.tokens.front() == 40);
        CHECK(neg_cap.tokens.back() == 80);

        // Positive repeat_last_n exceeding GPU cap -> capped to max_gpu_history_tokens
        SamplingConfig pos_cap_sc = full_neg;
        pos_cap_sc.repeat_last_n  = 7;
        const auto pos_cap = resolve_penalty_history_window(pos_cap_sc, hist, 4u, true);
        CHECK(pos_cap.active);
        REQUIRE(pos_cap.tokens.size() == 4u);
        CHECK(pos_cap.tokens.front() == 50);

        // Empty history or zero GPU cap -> active flags kept, empty span
        const auto empty_h = resolve_penalty_history_window(full_neg, {}, 256u, true);
        CHECK(empty_h.active);
        CHECK(empty_h.tokens.empty());
        const auto zero_cap = resolve_penalty_history_window(full_neg, hist, 0u, true);
        CHECK(zero_cap.active);
        CHECK(zero_cap.tokens.empty());
    }

    // 4. M4: should_save_recurrent_block_checkpoint — boundary & guard matrix
    CHECK_FALSE(should_save_recurrent_block_checkpoint(0u, true, 16u, 0u, 0u));
    CHECK_FALSE(should_save_recurrent_block_checkpoint(23u, false, 16u, 0u, 0u));
    CHECK_FALSE(should_save_recurrent_block_checkpoint(23u, true, 16u, 0u, 0u, 0u));
    CHECK_FALSE(should_save_recurrent_block_checkpoint(23u, true, 0u, 0u, 0u));
    CHECK_FALSE(should_save_recurrent_block_checkpoint(23u, true, 15u, 0u, 0u));
    CHECK_FALSE(should_save_recurrent_block_checkpoint(23u, true, 17u, 0u, 0u));
    CHECK_FALSE(should_save_recurrent_block_checkpoint(23u, true, 16u, 16u, 0u));
    CHECK_FALSE(should_save_recurrent_block_checkpoint(23u, true, 16u, 0u, 16u));
    CHECK(should_save_recurrent_block_checkpoint(23u, true, 16u, 0u, 0u));
    CHECK(should_save_recurrent_block_checkpoint(23u, true, 32u, 16u, 16u));
    CHECK(should_save_recurrent_block_checkpoint(23u, true, 48u, 32u, 16u));
}

TEST_CASE("M2 Lane E3 Zone-1: plan_prefill_slice_snapshot_policy unified zero-split hybrid snapshot policy") {
    using namespace valinor::engine::models;

    // 1. Hybrid Mamba-2 (n_mamba_layers > 0): never splits prompts at snap_target or stalls TTFT
    //    with sync host D2H copies across short, continuation, bounded, or unbounded cold prompts.
    for (uint32_t max_slice : {0u, 64u, 256u}) {
        const auto short_p = plan_prefill_slice_snapshot_policy(true, 124u, 0u, max_slice, 23u);
        CHECK(short_p.snap_target == 0u);
        CHECK_FALSE(short_p.sync_snapshot);

        const auto cont_p = plan_prefill_slice_snapshot_policy(true, 4096u, 3968u, max_slice, 23u);
        CHECK(cont_p.snap_target == 0u);
        CHECK_FALSE(cont_p.sync_snapshot);

        const auto long_p = plan_prefill_slice_snapshot_policy(true, 2048u, 0u, max_slice, 23u);
        CHECK(long_p.snap_target == 0u);
        CHECK_FALSE(long_p.sync_snapshot);

        const auto clamped = plan_prefill_slice_snapshot_policy(true, 124u, 256u, max_slice, 23u);
        CHECK(clamped.snap_target == 0u);
        CHECK_FALSE(clamped.sync_snapshot);
    }

    // 2. Attention-only model (n_mamba_layers == 0): zero recurrent D2H cost -> sync_snapshot=true
    {
        const auto attn_only = plan_prefill_slice_snapshot_policy(true, 124u, 0u, 64u, 0u);
        CHECK(attn_only.snap_target == 112u);
        CHECK(attn_only.sync_snapshot);

        const auto already_snapped = plan_prefill_slice_snapshot_policy(true, 124u, 112u, 64u, 0u);
        CHECK(already_snapped.snap_target == 0u);
        CHECK(already_snapped.sync_snapshot);
    }

    // 3. Prefix cache disabled and tiny prompts (total_n <= kKvBlockSize)
    {
        const auto disabled = plan_prefill_slice_snapshot_policy(false, 2048u, 0u, 64u, 0u);
        CHECK(disabled.snap_target == 0u);
        CHECK_FALSE(disabled.sync_snapshot);

        const auto tiny_16 = plan_prefill_slice_snapshot_policy(true, 16u, 0u, 64u, 23u);
        CHECK(tiny_16.snap_target == 0u);
        CHECK_FALSE(tiny_16.sync_snapshot);

        const auto tiny_12 = plan_prefill_slice_snapshot_policy(true, 12u, 0u, 64u, 0u);
        CHECK(tiny_12.snap_target == 0u);
        CHECK_FALSE(tiny_12.sync_snapshot);
    }
}

TEST_CASE("M2 Zone-1: RecurrentStatePool export_*_raw_into reuses pre-sized host buffer without realloc") {
    using namespace valinor::engine::blocks;
    using namespace valinor::engine::kernels;

    RecurrentStatePoolConfig cfg{};
    cfg.mamba                   = make_tiny_cfg();
    cfg.n_layers                = 2u;
    cfg.max_seqs                = 2u;
    cfg.max_checkpoints_per_seq = 2u;
    cfg.max_spec_nodes          = 16u;
    cfg.enable_spec_tail        = true;

    auto pool_r = RecurrentStatePool::create_cpu(cfg);
    REQUIRE(pool_r.ok());
    auto& pool = pool_r.value();
    auto a0 = pool.allocate_seq();
    REQUIRE(a0.ok());
    REQUIRE(a0.value() == 0u);

    valinor::engine::runtime::HipStream dummy_stream{};
    float* s0 = pool.layer_ssm_state(0u, 0u);
    REQUIRE(s0 != nullptr);
    s0[0] = 3.25f;
    s0[1] = -1.50f;
    REQUIRE(pool.save_checkpoint_async(dummy_stream, 0u, 0u).ok());

    // First export into empty vector sizes it once.
    std::vector<uint8_t> reused;
    REQUIRE(pool.export_seq_state_raw_into(0u, reused).ok());
    CHECK(reused.size() == static_cast<size_t>(pool.layout().seq_state_bytes));
    const uint8_t* ptr_after_first = reused.data();

    // Mutate state and export checkpoint into the exact same pre-sized buffer -> zero reallocation.
    s0[0] = 99.0f;
    REQUIRE(pool.export_checkpoint_raw_into(0u, 0u, reused).ok());
    CHECK(reused.data() == ptr_after_first);

    auto expected_ckpt = pool.export_checkpoint_raw(0u, 0u);
    REQUIRE(expected_ckpt.ok());
    CHECK(reused == expected_ckpt.value());

    // Error paths: inactive seq, out-of-range checkpoint slot, and unsaved checkpoint slot (both overloads).
    CHECK_FALSE(pool.export_seq_state_raw_into(1u, reused).ok());
    CHECK_FALSE(pool.export_checkpoint_raw_into(1u, 0u, reused).ok());
    CHECK_FALSE(pool.export_checkpoint_raw_into(0u, 2u, reused).ok());
    CHECK_FALSE(pool.export_checkpoint_raw_into(0u, 1u, reused).ok());
    CHECK_FALSE(pool.export_seq_state_raw_into(dummy_stream, 1u, nullptr, 0u, reused).ok());
    CHECK_FALSE(pool.export_checkpoint_raw_into(dummy_stream, 1u, 0u, nullptr, 0u, reused).ok());
    CHECK_FALSE(pool.export_checkpoint_raw_into(dummy_stream, 0u, 2u, nullptr, 0u, reused).ok());
    CHECK_FALSE(pool.export_checkpoint_raw_into(dummy_stream, 0u, 1u, nullptr, 0u, reused).ok());
    REQUIRE(pool.export_seq_state_raw_into(dummy_stream, 0u, nullptr, 0u, reused).ok());
    CHECK(reused.data() == ptr_after_first);
    REQUIRE(pool.export_checkpoint_raw_into(dummy_stream, 0u, 0u, nullptr, 0u, reused).ok());
    CHECK(reused.data() == ptr_after_first);
    CHECK(reused == expected_ckpt.value());

    // Per-layer incremental checkpoint save + mark_checkpoint_valid (in-layer mid-prefill path)
    float* s1 = pool.layer_ssm_state(0u, 1u);
    REQUIRE(s1 != nullptr);
    s0[0] = 7.5f;
    s1[0] = -4.25f;
    CHECK_FALSE(pool.save_layer_checkpoint_async(dummy_stream, 1u, 1u, 0u).ok());
    CHECK_FALSE(pool.save_layer_checkpoint_async(dummy_stream, 0u, 2u, 0u).ok());
    CHECK_FALSE(pool.save_layer_checkpoint_async(dummy_stream, 0u, 1u, 2u).ok());
    CHECK_FALSE(pool.mark_checkpoint_valid(1u, 1u).ok());
    CHECK_FALSE(pool.mark_checkpoint_valid(0u, 2u).ok());
    REQUIRE(pool.save_layer_checkpoint_async(dummy_stream, 0u, 1u, 0u).ok());
    REQUIRE(pool.save_layer_checkpoint_async(dummy_stream, 0u, 1u, 1u).ok());
    REQUIRE(pool.mark_checkpoint_valid(0u, 1u).ok());
    CHECK(pool.has_checkpoint(0u, 1u));
    auto live_now = pool.export_seq_state_raw(0u);
    REQUIRE(live_now.ok());
    s0[0] = 123.0f;
    s1[0] = -123.0f;
    REQUIRE(pool.export_checkpoint_raw_into(0u, 1u, reused).ok());
    CHECK(reused == live_now.value());
}
