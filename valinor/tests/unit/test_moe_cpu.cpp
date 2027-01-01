#include <doctest.h>

#include "valinor/core/autopilot.hpp"
#include "valinor/core/diagnostics.hpp"
#include "valinor/core/dynamic_expert_cache.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/engine/blocks/moe_block.hpp"
#include "valinor/engine/kernels/moe_kernels.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/runtime/tp_world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine::blocks;
using namespace valinor::engine::kernels;
using namespace valinor::engine::runtime;

namespace {

WeightTensor make_dummy_tensor(const void* ptr, uint32_t rows, uint32_t cols, QuantId q, float fp8_s = 1.0f) {
    WeightTensor wt = WeightTensor::make_repacked(ptr, rows, cols, q);
    wt.fp8_w_scale  = fp8_s;
    return wt;
}

} // namespace

TEST_CASE("WP2.2A: MoE router & dispatch config validation and structured diagnostics") {
    CHECK(moe_router_activation_name(MoeRouterActivation::Sigmoid) == "sigmoid");
    CHECK(moe_router_activation_name(MoeRouterActivation::Softmax) == "softmax");
    CHECK(moe_router_activation_name(static_cast<MoeRouterActivation>(99)) == "unknown");

    ScopedDiagnosticCapture cap(false);

    // Valid Cascade-3 router config
    MoeRouterConfig rcfg{};
    rcfg.hidden_size       = 2688u;
    rcfg.n_experts         = 128u;
    rcfg.top_k             = 6u;
    rcfg.activation        = MoeRouterActivation::Sigmoid;
    rcfg.normalize_weights = true;
    rcfg.weight_scale      = 2.5f;
    CHECK(validate_moe_router_config(rcfg).ok());

    // Invalid router configs
    {
        auto bad = rcfg;
        bad.hidden_size = 0u;
        CHECK_FALSE(validate_moe_router_config(bad).ok());
    }
    {
        auto bad = rcfg;
        bad.n_experts = 0u;
        CHECK_FALSE(validate_moe_router_config(bad).ok());
    }
    {
        auto bad = rcfg;
        bad.n_experts = kMaxMoeExperts + 1u;
        CHECK_FALSE(validate_moe_router_config(bad).ok());
    }
    {
        auto bad = rcfg;
        bad.top_k = 0u;
        CHECK_FALSE(validate_moe_router_config(bad).ok());
    }
    {
        auto bad = rcfg;
        bad.top_k = kMaxMoeTopK + 1u;
        CHECK_FALSE(validate_moe_router_config(bad).ok());
    }
    {
        auto bad = rcfg;
        bad.n_experts = 4u;
        bad.top_k     = 6u;
        CHECK_FALSE(validate_moe_router_config(bad).ok());
    }
    {
        auto bad = rcfg;
        bad.weight_scale = 0.0f;
        CHECK_FALSE(validate_moe_router_config(bad).ok());
    }
    {
        auto bad = rcfg;
        bad.weight_scale = std::numeric_limits<float>::quiet_NaN();
        CHECK_FALSE(validate_moe_router_config(bad).ok());
    }

    // Dispatch config validation (supports mixed Q2_0 up + IQ4_NL down)
    MoeDispatchConfig dcfg{};
    dcfg.hidden_size       = 2688u;
    dcfg.expert_ffn_local  = 1856u;
    dcfg.n_experts         = 128u;
    dcfg.top_k             = 6u;
    dcfg.up_quant          = QuantId::Q2_0;
    dcfg.down_quant        = QuantId::IQ4_NL;
    dcfg.router_activation = MoeRouterActivation::Sigmoid;
    dcfg.normalize_weights = true;
    dcfg.weight_scale      = 2.5f;
    CHECK(validate_moe_dispatch_config(dcfg).ok());

    {
        auto bad = dcfg;
        bad.hidden_size = 0u;
        CHECK_FALSE(validate_moe_dispatch_config(bad).ok());
    }
    {
        auto bad = dcfg;
        bad.expert_ffn_local = 0u;
        CHECK_FALSE(validate_moe_dispatch_config(bad).ok());
    }
    {
        auto bad = dcfg;
        bad.up_quant = QuantId::Unknown;
        CHECK_FALSE(validate_moe_dispatch_config(bad).ok());
    }
    {
        auto bad = dcfg;
        bad.down_quant = QuantId::Unknown;
        CHECK_FALSE(validate_moe_dispatch_config(bad).ok());
    }
    CHECK(cap.count() >= 10u);
}

TEST_CASE("WP2.2A: MoE scratch layout planner (decode, verify, prefill, multi-block, slab clamping)") {
    MoeDispatchConfig dcfg{};
    dcfg.hidden_size      = 2688u;
    dcfg.expert_ffn_local = 1856u;
    dcfg.n_experts        = 128u;
    dcfg.top_k            = 6u;
    dcfg.up_quant         = QuantId::Q2_0;
    dcfg.down_quant       = QuantId::IQ4_NL;
    dcfg.max_slab_tokens  = 1024u;

    // Invalid / zero token edge cases
    CHECK(moe_required_scratch_bytes(dcfg, 0u) == 0u);
    {
        auto b1 = dcfg; b1.hidden_size = 0u;              CHECK(plan_moe_scratch(b1, 8u).total_bytes == 0u);
        auto b2 = dcfg; b2.expert_ffn_local = 0u;         CHECK(plan_moe_scratch(b2, 8u).total_bytes == 0u);
        auto b3 = dcfg; b3.n_experts = 0u;                CHECK(plan_moe_scratch(b3, 8u).total_bytes == 0u);
        auto b4 = dcfg; b4.n_experts = kMaxMoeExperts + 1u; CHECK(plan_moe_scratch(b4, 8u).total_bytes == 0u);
        auto b5 = dcfg; b5.top_k = 0u;                    CHECK(plan_moe_scratch(b5, 8u).total_bytes == 0u);
        auto b6 = dcfg; b6.top_k = kMaxMoeTopK + 1u;      CHECK(plan_moe_scratch(b6, 8u).total_bytes == 0u);
        auto b7 = dcfg; b7.n_experts = 4u; b7.top_k = 6u; CHECK(plan_moe_scratch(b7, 8u).total_bytes == 0u);
    }

    // Decode T=1 & verify T=8
    const auto lay1 = plan_moe_scratch(dcfg, 1u);
    CHECK(lay1.total_bytes > 0u);
    CHECK(lay1.slab_tokens == 1u);
    CHECK(lay1.tile_bm == 16u);
    CHECK(lay1.n_bucket_blocks == 0u);
    CHECK((lay1.total_bytes % 128u) == 0u);
    CHECK((lay1.io_alias_off % 128u) == 0u);
    CHECK((lay1.inter_f16_off % 128u) == 0u);

    const auto lay8 = plan_moe_scratch(dcfg, 8u);
    CHECK(lay8.slab_tokens == 8u);
    CHECK(lay8.tile_bm == 16u);
    CHECK(lay8.n_bucket_blocks == 0u);
    CHECK(lay8.max_m_tiles <= 48u);
    CHECK(lay8.total_bytes > lay1.total_bytes);

    // Prefill T=64 (zero-sized inter_fp8; FP8 uses io_alias_off) & T=512 (M=3072 > 2048 -> multi-block bucketing!)
    const auto lay64 = plan_moe_scratch(dcfg, 64u);
    CHECK(lay64.tile_bm == 64u);
    CHECK(lay64.n_bucket_blocks == 0u);
    CHECK(lay64.sx_inter_off == lay64.inter_fp8_off);

    const auto lay512 = plan_moe_scratch(dcfg, 512u);
    CHECK(lay512.tile_bm == 64u);
    CHECK(lay512.n_bucket_blocks == 2u); // ceil(3072 / 2048) == 2
    CHECK(lay512.io_alias_off > lay512.block_hist_off);

    // Slab clamping for T=2048 (M=6144 >= E*32=4096 -> BM=128 tiles) and max_slab_tokens=0 default
    const auto lay2048 = plan_moe_scratch(dcfg, 2048u);
    const auto lay1024 = plan_moe_scratch(dcfg, 1024u);
    CHECK(lay1024.tile_bm == 128u);
    CHECK(lay2048.tile_bm == 128u);
    CHECK(lay2048.slab_tokens == 1024u);
    CHECK(lay2048.total_bytes == lay1024.total_bytes);

    auto dcfg_def = dcfg;
    dcfg_def.max_slab_tokens = 0u;
    CHECK(plan_moe_scratch(dcfg_def, 2048u).slab_tokens == kDefaultMoePrefillSlabToks);
}

TEST_CASE("WP2.2A: compute_moe_min_col_align & compute_moe_tp_shards across world_size=1..8 and quants") {
    // Cascade-3 quants (Q2_0=64, NVFP4=64, IQ4_NL=32, Q8_0=32, BF16=1) -> align 64
    CHECK(compute_moe_min_col_align(QuantId::Q2_0, QuantId::IQ4_NL, QuantId::Q8_0, QuantId::BF16) == 64u);
    CHECK(compute_moe_min_col_align(QuantId::NVFP4, QuantId::MXFP4) == 64u);
    CHECK(compute_moe_min_col_align(QuantId::Q4_K, QuantId::IQ4_NL) == 256u);
    CHECK(compute_moe_min_col_align(QuantId::Unknown, QuantId::Unknown) == 64u);

    // Cascade-3 exact TP=2 sharding: 1856 -> 960/896, 3712 -> 1920/1792
    {
        const uint32_t align = compute_moe_min_col_align(QuantId::Q2_0, QuantId::IQ4_NL);
        auto res = compute_moe_tp_shards(1856u, 3712u, 2u, align);
        REQUIRE(res.ok());
        REQUIRE(res.value().size() == 2u);
        CHECK(res.value()[0].rank == 0u);
        CHECK(res.value()[0].expert_ffn_offset == 0u);
        CHECK(res.value()[0].expert_ffn_local == 960u);
        CHECK(res.value()[0].shared_ffn_offset == 0u);
        CHECK(res.value()[0].shared_ffn_local == 1920u);

        CHECK(res.value()[1].rank == 1u);
        CHECK(res.value()[1].expert_ffn_offset == 960u);
        CHECK(res.value()[1].expert_ffn_local == 896u);
        CHECK(res.value()[1].shared_ffn_offset == 1920u);
        CHECK(res.value()[1].shared_ffn_local == 1792u);
    }

    // World sizes 1..8 invariants
    for (uint32_t ws = 1u; ws <= 8u; ++ws) {
        auto res = compute_moe_tp_shards(1856u, 3712u, ws, 64u);
        REQUIRE(res.ok());
        uint32_t exp_sum = 0u;
        uint32_t sh_sum  = 0u;
        for (uint32_t r = 0u; r < ws; ++r) {
            CHECK(res.value()[r].expert_ffn_offset == exp_sum);
            CHECK(res.value()[r].shared_ffn_offset == sh_sum);
            CHECK((res.value()[r].expert_ffn_local % 64u) == 0u);
            CHECK((res.value()[r].shared_ffn_local % 64u) == 0u);
            exp_sum += res.value()[r].expert_ffn_local;
            sh_sum  += res.value()[r].shared_ffn_local;
        }
        CHECK(exp_sum == 1856u);
        CHECK(sh_sum == 3712u);
    }

    // shared_ffn == 0, min_col_align == 0, QK=256 alignment, and small 128 dim without over-promotion
    {
        auto r0 = compute_moe_tp_shards(128u, 0u, 2u, 0u);
        REQUIRE(r0.ok());
        CHECK(r0.value()[0].expert_ffn_local == 64u);
        CHECK(r0.value()[1].expert_ffn_local == 64u);
        CHECK(r0.value()[0].shared_ffn_local == 0u);

        auto r256 = compute_moe_tp_shards(2048u, 4096u, 2u, 256u);
        REQUIRE(r256.ok());
        CHECK(r256.value()[0].expert_ffn_local == 1024u);
        CHECK(r256.value()[1].expert_ffn_local == 1024u);
        CHECK(r256.value()[0].shared_ffn_local == 2048u);
    }

    // Validation errors
    ScopedDiagnosticCapture cap(false);
    CHECK_FALSE(compute_moe_tp_shards(1856u, 3712u, 0u, 64u).ok());
    CHECK_FALSE(compute_moe_tp_shards(0u, 3712u, 2u, 64u).ok());
    CHECK_FALSE(compute_moe_tp_shards(1850u, 3712u, 2u, 64u).ok());
    CHECK_FALSE(compute_moe_tp_shards(1856u, 3700u, 2u, 64u).ok());
    CHECK_FALSE(compute_moe_tp_shards(1856u, 3712u, 2u, 256u).ok());
    CHECK(cap.count() >= 5u);
}

TEST_CASE("WP2.2A: MoeExpertPointerTable CPU validation, mixed VRAM/host residency, and FaultInjector OOM") {
    CHECK(MoeExpertPointerTable::required_arena_bytes(0u) == 0ull);
    CHECK(MoeExpertPointerTable::required_arena_bytes(kMaxMoeExperts + 1u) == 0ull);
    const uint64_t arena_b = MoeExpertPointerTable::required_arena_bytes(128u);
    CHECK(arena_b >= 128ull * (2ull * sizeof(void*) + 2ull * sizeof(float)));
    CHECK((arena_b % 256ull) == 0ull);

    uint8_t dummy_vram[64]{};
    uint8_t dummy_host[64]{};
    std::vector<WeightTensor> ups;
    std::vector<WeightTensor> downs;
    std::vector<uint8_t>      in_host;
    for (uint32_t e = 0u; e < 4u; ++e) {
        const bool  host = (e >= 2u);
        const void* ptr  = host ? static_cast<const void*>(dummy_host + e) : static_cast<const void*>(dummy_vram + e);
        ups.push_back(make_dummy_tensor(ptr, 64u, 128u, QuantId::Q2_0, e == 0u ? 0.0f : 4.0f));
        downs.push_back(make_dummy_tensor(ptr, 128u, 64u, QuantId::IQ4_NL, 2.0f));
        in_host.push_back(host ? uint8_t{1} : uint8_t{0});
    }

    auto res = MoeExpertPointerTable::create_cpu(ups, downs, in_host);
    REQUIRE(res.ok());
    const auto& tbl = res.value();
    CHECK(tbl.valid());
    CHECK(tbl.n_experts() == 4u);
    CHECK(tbl.vram_expert_count() == 2u);
    CHECK(tbl.host_overflow_expert_count() == 2u);
    CHECK(tbl.up_weights().size() == 4u);
    CHECK(tbl.down_weights().size() == 4u);
    CHECK(tbl.expert_in_host_ram().size() == 4u);
    CHECK(tbl.device_table().up_quant == QuantId::Q2_0);
    CHECK(tbl.device_table().down_quant == QuantId::IQ4_NL);
    CHECK(tbl.device_table().up_fp8_scales_dev[0] == doctest::Approx(1.0f));
    CHECK(tbl.device_table().up_fp8_scales_dev[1] == doctest::Approx(4.0f));

    // Empty residency span => all VRAM
    auto res_all_vram = MoeExpertPointerTable::create_cpu(ups, downs);
    REQUIRE(res_all_vram.ok());
    CHECK(res_all_vram.value().vram_expert_count() == 4u);
    CHECK(res_all_vram.value().host_overflow_expert_count() == 0u);

    // Dynamic residency update (set_expert_device_ptrs) & CPU sync_pointer_table_async
    {
        auto mut_res = MoeExpertPointerTable::create_cpu(ups, downs, in_host);
        REQUIRE(mut_res.ok());
        auto& mtbl = mut_res.value();
        // Promote expert 2 from host -> VRAM
        mtbl.set_expert_ptrs_host(2u, dummy_vram + 10, dummy_vram + 20, /*in_host=*/false);
        CHECK(mtbl.vram_expert_count() == 3u);
        CHECK(mtbl.host_overflow_expert_count() == 1u);
        CHECK(mtbl.expert_in_host_ram()[2] == 0u);
        // Demote expert 0 from VRAM -> host
        mtbl.set_expert_ptrs_host(0u, dummy_host + 10, dummy_host + 20, /*in_host=*/true);
        CHECK(mtbl.vram_expert_count() == 2u);
        CHECK(mtbl.host_overflow_expert_count() == 2u);
        CHECK(mtbl.expert_in_host_ram()[0] == 1u);
        // Same-residency pointer update keeps counts stable
        mtbl.set_expert_ptrs_host(0u, dummy_host + 12, dummy_host + 22, /*in_host=*/true);
        CHECK(mtbl.vram_expert_count() == 2u);
        CHECK(mtbl.host_overflow_expert_count() == 2u);
        // Out-of-bounds expert_id is a safe no-op
        mtbl.set_expert_ptrs_host(99u, dummy_vram, dummy_vram, false);
        CHECK(mtbl.vram_expert_count() == 2u);

        HipStream dummy_stream{};
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        CHECK_FALSE(mtbl.sync_pointer_table_async(dummy_stream, nullptr).ok());
#else
        CHECK(mtbl.sync_pointer_table_async(dummy_stream, nullptr).ok());
#endif
        MoeExpertPointerTable empty_tbl{};
        CHECK_FALSE(empty_tbl.sync_pointer_table_async(dummy_stream, nullptr).ok());
    }

    // FaultInjector OOM check
    ScopedDiagnosticCapture cap(false);
    {
        ScopedFault fault(kFaultMoeTableOom, Status::Error(ErrorCode::OutOfMemory, "injected moe table oom"));
        auto oom = MoeExpertPointerTable::create_cpu(ups, downs, in_host);
        CHECK_FALSE(oom.ok());
        CHECK(oom.status().code == ErrorCode::OutOfMemory);
    }

    // Error paths
    CHECK_FALSE(MoeExpertPointerTable::create_cpu({}, {}).ok());
    CHECK_FALSE(MoeExpertPointerTable::create_cpu(ups, std::span<const WeightTensor>(downs.data(), 2u)).ok());
    {
        std::vector<WeightTensor> too_many(kMaxMoeExperts + 1u, ups[0]);
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(too_many, too_many).ok());
    }
    CHECK_FALSE(MoeExpertPointerTable::create_cpu(ups, downs, std::vector<uint8_t>{1u}).ok());
    {
        auto bad0 = ups; bad0[0] = WeightTensor{};
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(bad0, downs).ok());
        auto badd0 = downs; badd0[0] = WeightTensor{};
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(ups, badd0).ok());
        auto bad_rows = ups; bad_rows[0] = make_dummy_tensor(dummy_vram, 32u, 128u, QuantId::Q2_0);
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(bad_rows, downs).ok());
        auto bad_cols = ups; bad_cols[0] = make_dummy_tensor(dummy_vram, 64u, 256u, QuantId::Q2_0);
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(bad_cols, downs).ok());
    }
    {
        auto b = ups; b[2] = WeightTensor{};
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(b, downs).ok());
        auto bd = downs; bd[2] = WeightTensor{};
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(ups, bd).ok());
        auto br = ups; br[2] = make_dummy_tensor(dummy_vram, 32u, 128u, QuantId::Q2_0);
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(br, downs).ok());
        auto bc = ups; bc[2] = make_dummy_tensor(dummy_vram, 64u, 256u, QuantId::Q2_0);
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(bc, downs).ok());
        auto bq = ups; bq[2] = make_dummy_tensor(dummy_vram, 64u, 128u, QuantId::Q8_0);
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(bq, downs).ok());
        auto bdr = downs; bdr[2] = make_dummy_tensor(dummy_vram, 64u, 64u, QuantId::IQ4_NL);
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(ups, bdr).ok());
        auto bdc = downs; bdc[2] = make_dummy_tensor(dummy_vram, 128u, 32u, QuantId::IQ4_NL);
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(ups, bdc).ok());
        auto bdq = downs; bdq[2] = make_dummy_tensor(dummy_vram, 128u, 64u, QuantId::Q8_0);
        CHECK_FALSE(MoeExpertPointerTable::create_cpu(ups, bdq).ok());
    }
    {
        auto ds0 = downs; ds0[0].fp8_w_scale = 0.0f;
        auto r = MoeExpertPointerTable::create_cpu(ups, ds0);
        REQUIRE(r.ok());
        CHECK(r.value().device_table().down_fp8_scales_dev[0] == doctest::Approx(1.0f));
    }
    CHECK(cap.count() >= 5u);
}

TEST_CASE("WP2.2A: moe_router_reference_cpu (Sigmoid+bias, Softmax, deterministic ties) & moe_reference_cpu") {
    // 1. Sigmoid + bias + normalize + weight_scale=2.5 (exact Cascade-3 routing math!)
    {
        MoeRouterConfig cfg{};
        cfg.hidden_size       = 4u;
        cfg.n_experts         = 4u;
        cfg.top_k             = 2u;
        cfg.activation        = MoeRouterActivation::Sigmoid;
        cfg.normalize_weights = true;
        cfg.weight_scale      = 2.5f;

        // x = [1, 0, 0, 0]; router_w rows give logits [0.0, 1.0, -1.0, 2.0]
        const std::vector<uint16_t> x = {f32_to_f16(1.0f), 0u, 0u, 0u};
        const std::vector<float>    w = {
            0.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            -1.0f, 0.0f, 0.0f, 0.0f,
            2.0f, 0.0f, 0.0f, 0.0f,
        };
        // Large bias on expert 2 forces expert 2 into top-2 over expert 1, while weight uses UNBIASED sigmoid!
        const std::vector<float> bias = {0.0f, 0.0f, 10.0f, 0.0f};
        std::vector<int32_t> ids(2u, -1);
        std::vector<float>   wts(2u, 0.0f);

        REQUIRE(moe_router_reference_cpu(cfg, x, w, bias, 1u, ids, wts).ok());
        CHECK(ids[0] == 2); // p2 + 10.0 wins rank 0
        CHECK(ids[1] == 3); // p3 = sigmoid(2) wins rank 1

        const double p2 = 1.0 / (1.0 + std::exp(1.0));
        const double p3 = 1.0 / (1.0 + std::exp(-2.0));
        const double w2 = p2 / (p2 + p3 + 1e-20) * 2.5;
        const double w3 = p3 / (p2 + p3 + 1e-20) * 2.5;
        CHECK(wts[0] == doctest::Approx(static_cast<float>(w2)).epsilon(1e-5f));
        CHECK(wts[1] == doctest::Approx(static_cast<float>(w3)).epsilon(1e-5f));
        CHECK((wts[0] + wts[1]) == doctest::Approx(2.5f).epsilon(1e-5f));
    }

    // 2. Deterministic exact tie-breaking (all identical logits => strictly lowest IDs 0, 1, 2)
    {
        MoeRouterConfig cfg{};
        cfg.hidden_size       = 4u;
        cfg.n_experts         = 6u;
        cfg.top_k             = 3u;
        cfg.activation        = MoeRouterActivation::Sigmoid;
        cfg.normalize_weights = false;
        cfg.weight_scale      = 1.0f;

        const std::vector<uint16_t> x(4u, f32_to_f16(1.0f));
        const std::vector<float>    w(24u, 0.0f);
        std::vector<int32_t>        ids(3u, -1);
        std::vector<float>          wts(3u, 0.0f);
        REQUIRE(moe_router_reference_cpu(cfg, x, w, {}, 1u, ids, wts).ok());
        CHECK(ids[0] == 0);
        CHECK(ids[1] == 1);
        CHECK(ids[2] == 2);
        CHECK(wts[0] == doctest::Approx(0.5f).epsilon(1e-5f));
    }

    // 3. Softmax activation + non-finite logit guard + T=0 no-op + error path
    {
        MoeRouterConfig cfg{};
        cfg.hidden_size       = 2u;
        cfg.n_experts         = 3u;
        cfg.top_k             = 2u;
        cfg.activation        = MoeRouterActivation::Softmax;
        cfg.normalize_weights = true;
        cfg.weight_scale      = 1.0f;

        const std::vector<uint16_t> x = {f32_to_f16(1.0f), f32_to_f16(1.0f)};
        const std::vector<float>    w = {1.0f, 1.0f, 0.0f, 0.0f, 2.0f, 2.0f};
        std::vector<int32_t>        ids(2u, -1);
        std::vector<float>          wts(2u, 0.0f);
        REQUIRE(moe_router_reference_cpu(cfg, x, w, {}, 1u, ids, wts).ok());
        CHECK(ids[0] == 2);
        CHECK(ids[1] == 0);
        CHECK((wts[0] + wts[1]) == doctest::Approx(1.0f).epsilon(1e-5f));
        CHECK(moe_router_reference_cpu(cfg, x, w, {}, 0u, ids, wts).ok());

        // Non-finite logit handling in both Sigmoid and Softmax + Softmax with bias
        const std::vector<float> nan_w = {
            std::numeric_limits<float>::quiet_NaN(), 0.0f,
            0.0f, 0.0f,
            1.0f, 1.0f,
        };
        const std::vector<float> sm_bias = {0.1f, 0.2f, 0.3f};
        REQUIRE(moe_router_reference_cpu(cfg, x, nan_w, sm_bias, 1u, ids, wts).ok());
        auto sig_cfg = cfg;
        sig_cfg.activation = MoeRouterActivation::Sigmoid;
        REQUIRE(moe_router_reference_cpu(sig_cfg, x, nan_w, {}, 1u, ids, wts).ok());

        ScopedDiagnosticCapture cap(false);
        CHECK_FALSE(moe_router_reference_cpu(cfg, std::span<const uint16_t>(x.data(), 1u), w, {}, 1u, ids, wts).ok());
        CHECK_FALSE(moe_router_reference_cpu(cfg, x, std::span<const float>(w.data(), 1u), {}, 1u, ids, wts).ok());
        CHECK_FALSE(moe_router_reference_cpu(cfg, x, w, std::span<const float>(sm_bias.data(), 1u), 1u, ids, wts).ok());
        CHECK_FALSE(moe_router_reference_cpu(cfg, x, w, {}, 1u, std::span<int32_t>(ids.data(), 1u), wts).ok());
        CHECK_FALSE(moe_router_reference_cpu(cfg, x, w, {}, 1u, ids, std::span<float>(wts.data(), 1u)).ok());
        auto bad_cfg = cfg;
        bad_cfg.hidden_size = 0u;
        CHECK_FALSE(moe_router_reference_cpu(bad_cfg, x, w, {}, 1u, ids, wts).ok());
    }

    // 4. Full moe_reference_cpu with ReLU² + shared expert + routed experts
    {
        MoeCpuReferenceParams p{};
        p.router.hidden_size       = 2u;
        p.router.n_experts         = 2u;
        p.router.top_k             = 1u;
        p.router.activation        = MoeRouterActivation::Sigmoid;
        p.router.normalize_weights = true;
        p.router.weight_scale      = 2.5f;
        p.expert_ffn_local         = 2u;
        p.shared_ffn_local         = 2u;
        p.T                        = 1u;

        const std::vector<uint16_t> x     = {f32_to_f16(2.0f), f32_to_f16(-1.0f)};
        const std::vector<float>    rw    = {0.0f, 0.0f, 1.0f, 0.0f}; // expert 1 has logit 2.0 > 0.0
        const std::vector<float>    up0   = {0.0f, 0.0f, 0.0f, 0.0f};
        const std::vector<float>    dn0   = {0.0f, 0.0f, 0.0f, 0.0f};
        // Expert 1: up row0 dot x = 2*1 + (-1)*0 = +2 -> ReLU²=4; row1 dot x = -2 -> ReLU²=0
        const std::vector<float>    up1   = {1.0f, 0.0f, -1.0f, 0.0f};
        // Expert 1 down: row0 = 4*1 = 4 (*2.5 = 10.0), row1 = 4*0.5 = 2 (*2.5 = 5.0)
        const std::vector<float>    dn1   = {1.0f, 0.0f, 0.5f, 0.0f};
        // Shared: up row0 dot x = 2*0.5 = 1 -> ReLU²=1; row1 = -1 -> ReLU²=0; down adds [+3.0, -1.0]
        const std::vector<float>    sh_up = {0.5f, 0.0f, 0.0f, 1.0f};
        const std::vector<float>    sh_dn = {3.0f, 0.0f, -1.0f, 0.0f};

        const std::vector<std::span<const float>> ups   = {up0, up1};
        const std::vector<std::span<const float>> downs = {dn0, dn1};
        p.x_norm_f16       = x;
        p.router_w_f32     = rw;
        p.up_experts_f32   = ups;
        p.down_experts_f32 = downs;
        p.shared_up_f32    = sh_up;
        p.shared_down_f32  = sh_dn;

        std::vector<float>   out(2u, 0.0f);
        std::vector<int32_t> opt_ids(1u, -1);
        std::vector<float>   opt_wts(1u, 0.0f);
        REQUIRE(moe_reference_cpu(p, out, opt_ids, opt_wts).ok());
        CHECK(opt_ids[0] == 1);
        CHECK(opt_wts[0] == doctest::Approx(2.5f).epsilon(1e-5f));
        CHECK(out[0] == doctest::Approx(13.0f).epsilon(1e-4f)); // 10.0 routed + 3.0 shared
        CHECK(out[1] == doctest::Approx(4.0f).epsilon(1e-4f));  // 5.0 routed - 1.0 shared

        // Routed-only (shared=0) & shared-only (routed=0) & omitted optional outputs
        {
            auto p_routed = p; p_routed.shared_ffn_local = 0u;
            REQUIRE(moe_reference_cpu(p_routed, out).ok());
            CHECK(out[0] == doctest::Approx(10.0f).epsilon(1e-4f));

            auto p_shared = p; p_shared.expert_ffn_local = 0u;
            REQUIRE(moe_reference_cpu(p_shared, out).ok());
            CHECK(out[0] == doctest::Approx(3.0f).epsilon(1e-4f));
        }

        // T=0 no-op + error paths
        auto p0 = p;
        p0.T    = 0u;
        CHECK(moe_reference_cpu(p0, out).ok());

        ScopedDiagnosticCapture cap(false);
        auto bad_p = p;
        bad_p.router.hidden_size = 0u;
        CHECK_FALSE(moe_reference_cpu(bad_p, out).ok());
        CHECK_FALSE(moe_reference_cpu(p, std::span<float>(out.data(), 1u)).ok());
        auto bad_x = p;
        bad_x.x_norm_f16 = std::span<const uint16_t>(x.data(), 1u);
        CHECK_FALSE(moe_reference_cpu(bad_x, out).ok());
        auto bad_exp = p;
        bad_exp.up_experts_f32 = std::span<const std::span<const float>>(ups.data(), 1u);
        CHECK_FALSE(moe_reference_cpu(bad_exp, out).ok());
        auto bad_dn_cnt = p;
        bad_dn_cnt.down_experts_f32 = std::span<const std::span<const float>>(downs.data(), 1u);
        CHECK_FALSE(moe_reference_cpu(bad_dn_cnt, out).ok());
        auto bad_exp_sz = p;
        const std::vector<std::span<const float>> short_ups = {std::span<const float>(up0.data(), 1u), up1};
        bad_exp_sz.up_experts_f32 = short_ups;
        CHECK_FALSE(moe_reference_cpu(bad_exp_sz, out).ok());
        auto bad_dn_sz = p;
        const std::vector<std::span<const float>> short_dns = {std::span<const float>(dn0.data(), 1u), dn1};
        bad_dn_sz.down_experts_f32 = short_dns;
        CHECK_FALSE(moe_reference_cpu(bad_dn_sz, out).ok());
        auto bad_sh = p;
        bad_sh.shared_up_f32 = std::span<const float>(sh_up.data(), 1u);
        CHECK_FALSE(moe_reference_cpu(bad_sh, out).ok());
        auto bad_sh_dn = p;
        bad_sh_dn.shared_down_f32 = std::span<const float>(sh_dn.data(), 1u);
        CHECK_FALSE(moe_reference_cpu(bad_sh_dn, out).ok());
        auto bad_rw = p;
        bad_rw.router_w_f32 = std::span<const float>(rw.data(), 1u);
        CHECK_FALSE(moe_reference_cpu(bad_rw, out).ok());
    }
}

TEST_CASE("WP2.2A: MoeBlock validation, scratch sizing, and Zone 1 dispatch guards") {
    uint8_t dummy[64]{};
    std::vector<WeightTensor> ups(2u, make_dummy_tensor(dummy, 64u, 128u, QuantId::Q2_0));
    std::vector<WeightTensor> downs(2u, make_dummy_tensor(dummy, 128u, 64u, QuantId::IQ4_NL));
    auto tbl_res = MoeExpertPointerTable::create_cpu(ups, downs);
    REQUIRE(tbl_res.ok());

    float router_w[256]{};
    MoeBlockConfig cfg{};
    cfg.layer_idx         = 3u;
    cfg.rank              = 0u;
    cfg.hidden_size       = 128u;
    cfg.expert_ffn_local  = 64u;
    cfg.shared_ffn_local  = 64u;
    cfg.n_experts         = 2u;
    cfg.top_k             = 1u;
    cfg.expert_up_quant   = QuantId::Q2_0;
    cfg.expert_down_quant = QuantId::IQ4_NL;
    cfg.weight_scale      = 2.5f;

    MoeBlockWeights w{};
    w.router_w_f32 = router_w;
    w.experts      = tbl_res.value().device_table();
    w.shared_up    = make_dummy_tensor(dummy, 64u, 128u, QuantId::Q8_0);
    w.shared_down  = make_dummy_tensor(dummy, 128u, 64u, QuantId::Q8_0);

    MoeBlock blk(cfg, w);
    CHECK(blk.validate().ok());
    CHECK(blk.has_routed_work());
    CHECK(blk.has_shared_expert());
    CHECK(blk.has_local_work());
    CHECK(blk.config().layer_idx == 3u);
    CHECK(blk.weights().router_w_f32 == router_w);
    CHECK(blk.required_scratch_bytes(0u) == 0u);
    const size_t sc8 = blk.required_scratch_bytes(8u);
    CHECK(sc8 > 0u);

    // Routed-only & shared-only scratch sizing
    {
        auto rc = cfg; rc.shared_ffn_local = 0u;
        CHECK(MoeBlock(rc, w).required_scratch_bytes(8u) > 0u);
        auto sc = cfg; sc.expert_ffn_local = 0u;
        CHECK(MoeBlock(sc, w).required_scratch_bytes(8u) > 0u);
    }

    // Validation failure branches
    ScopedDiagnosticCapture cap(false);
    {
        auto bc = cfg; bc.hidden_size = 0u;
        CHECK_FALSE(MoeBlock(bc, w).validate().ok());
        CHECK_FALSE(MoeBlock(bc, w).forward_local(HipStream{}, nullptr, nullptr, 1u, nullptr, 0u).ok());
    }
    {
        auto bc = cfg; bc.top_k = 0u;
        CHECK_FALSE(MoeBlock(bc, w).validate().ok());
    }
    {
        auto bw = w; bw.router_w_f32 = nullptr;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
    }
    {
        auto bw = w; bw.experts = MoeExpertDeviceTable{};
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
        bw = w; bw.experts.n_experts = 99u;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
        bw = w; bw.experts.expert_ffn_local = 32u;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
        bw = w; bw.experts.hidden_size = 64u;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
        bw = w; bw.experts.up_quant = QuantId::Q8_0;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
        bw = w; bw.experts.down_quant = QuantId::Q8_0;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
    }
    {
        auto bw = w; bw.shared_up = WeightTensor{};
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
        bw = w; bw.shared_up.rows = 32u;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
        bw = w; bw.shared_up.cols = 64u;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
    }
    {
        auto bw = w; bw.shared_down = WeightTensor{};
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
        bw = w; bw.shared_down.rows = 64u;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
        bw = w; bw.shared_down.cols = 32u;
        CHECK_FALSE(MoeBlock(cfg, bw).validate().ok());
    }

    // Dispatch guards (T=0 no-op, null I/O, insufficient scratch, invalid stream)
    HipStream invalid_stream;
    uint16_t  x_buf[128]{};
    float     y_buf[128]{};
    uint8_t   sc_buf[16]{};
    CHECK(blk.forward_local(invalid_stream, x_buf, y_buf, 0u, sc_buf, sizeof(sc_buf)).ok());
    CHECK_FALSE(blk.forward_local(invalid_stream, nullptr, y_buf, 1u, sc_buf, sc8).ok());
    CHECK_FALSE(blk.forward_local(invalid_stream, x_buf, nullptr, 1u, sc_buf, sc8).ok());
    CHECK_FALSE(blk.forward_local(invalid_stream, x_buf, y_buf, 1u, nullptr, sc8).ok());
    CHECK_FALSE(blk.forward_local(invalid_stream, x_buf, y_buf, 1u, sc_buf, 1u).ok());
    CHECK_FALSE(blk.forward_local(invalid_stream, x_buf, y_buf, 1u, sc_buf, sc8).ok());

    // Direct kernel dispatch guards
    MoeRouterConfig rcfg{};
    rcfg.hidden_size = 128u;
    rcfg.n_experts   = 2u;
    rcfg.top_k       = 1u;
    float   logits[2]{};
    int32_t ids[1]{};
    float   wts[1]{};
    auto bad_rcfg = rcfg; bad_rcfg.hidden_size = 0u;
    CHECK_FALSE(launch_moe_router_topk(invalid_stream, bad_rcfg, x_buf, router_w, nullptr, 1u, logits, ids, wts).ok());
    CHECK(launch_moe_router_topk(invalid_stream, rcfg, x_buf, router_w, nullptr, 0u, logits, ids, wts).ok());
    CHECK_FALSE(launch_moe_router_topk(invalid_stream, rcfg, nullptr, router_w, nullptr, 1u, logits, ids, wts).ok());
    CHECK_FALSE(launch_moe_router_topk(invalid_stream, rcfg, x_buf, nullptr, nullptr, 1u, logits, ids, wts).ok());
    CHECK_FALSE(launch_moe_router_topk(invalid_stream, rcfg, x_buf, router_w, nullptr, 1u, nullptr, ids, wts).ok());
    CHECK_FALSE(launch_moe_router_topk(invalid_stream, rcfg, x_buf, router_w, nullptr, 1u, logits, nullptr, wts).ok());
    CHECK_FALSE(launch_moe_router_topk(invalid_stream, rcfg, x_buf, router_w, nullptr, 1u, logits, ids, nullptr).ok());
    CHECK_FALSE(launch_moe_router_topk(invalid_stream, rcfg, x_buf, router_w, nullptr, 1u, logits, ids, wts).ok());
    CHECK(launch_relu2_inplace_f16(invalid_stream, x_buf, 0ull).ok());
    CHECK_FALSE(launch_relu2_inplace_f16(invalid_stream, nullptr, 8ull).ok());
    CHECK_FALSE(launch_relu2_inplace_f16(invalid_stream, x_buf, 8ull).ok());

    const auto dcfg = cfg.dispatch_config();
    auto bad_dcfg = dcfg; bad_dcfg.expert_ffn_local = 0u;
    CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, bad_dcfg, w.experts, x_buf, router_w, nullptr, y_buf, 1u, sc_buf, sc8).ok());
    CHECK(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, w.experts, x_buf, router_w, nullptr, y_buf, 0u, sc_buf, sc8).ok());
    {
        auto bt = w.experts; bt = MoeExpertDeviceTable{};
        CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, bt, x_buf, router_w, nullptr, y_buf, 1u, sc_buf, sc8).ok());
        bt = w.experts; bt.n_experts = 99u;
        CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, bt, x_buf, router_w, nullptr, y_buf, 1u, sc_buf, sc8).ok());
        bt = w.experts; bt.expert_ffn_local = 32u;
        CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, bt, x_buf, router_w, nullptr, y_buf, 1u, sc_buf, sc8).ok());
        bt = w.experts; bt.hidden_size = 64u;
        CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, bt, x_buf, router_w, nullptr, y_buf, 1u, sc_buf, sc8).ok());
        bt = w.experts; bt.up_quant = QuantId::Q8_0;
        CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, bt, x_buf, router_w, nullptr, y_buf, 1u, sc_buf, sc8).ok());
        bt = w.experts; bt.down_quant = QuantId::Q8_0;
        CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, bt, x_buf, router_w, nullptr, y_buf, 1u, sc_buf, sc8).ok());
    }
    CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, w.experts, nullptr, router_w, nullptr, y_buf, 1u, sc_buf, sc8).ok());
    CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, w.experts, x_buf, nullptr, nullptr, y_buf, 1u, sc_buf, sc8).ok());
    CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, w.experts, x_buf, router_w, nullptr, nullptr, 1u, sc_buf, sc8).ok());
    CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, w.experts, x_buf, router_w, nullptr, y_buf, 1u, nullptr, sc8).ok());
    CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, w.experts, x_buf, router_w, nullptr, y_buf, 1u, sc_buf, 1u).ok());
    CHECK_FALSE(moe_routed_forward_f16_in_f32_out(invalid_stream, dcfg, w.experts, x_buf, router_w, nullptr, y_buf, 1u, sc_buf, sc8).ok());

    // No-local-work block (e.g. rank with 0 slices)
    MoeBlockConfig empty_cfg = cfg;
    empty_cfg.expert_ffn_local = 0u;
    empty_cfg.shared_ffn_local = 0u;
    MoeBlock empty_blk(empty_cfg, MoeBlockWeights{});
    CHECK(empty_blk.validate().ok());
    CHECK_FALSE(empty_blk.has_local_work());
    CHECK(empty_blk.required_scratch_bytes(8u) == 0u);
    CHECK_FALSE(empty_blk.forward_local(invalid_stream, x_buf, y_buf, 1u, nullptr, 0u).ok());

    // allreduce_output no-op on world_size <= 1 / T == 0
    TpWorld world;
    float*  ptrs[1] = {y_buf};
    CHECK(MoeBlock::allreduce_output(world, ptrs, 1u, 128u).ok());
    CHECK(MoeBlock::allreduce_output(world, ptrs, 0u, 128u).ok());
    CHECK(MoeBlock::allreduce_output(world, ptrs, 1u, 0u).ok());

    // create_in_arena (error inside create_cpu AND HIP-OFF path) & preload_moe_kernels_module
    VramArena empty_arena;
    CHECK_FALSE(MoeExpertPointerTable::create_in_arena(empty_arena, invalid_stream, {}, {}).ok());
    CHECK_FALSE(MoeExpertPointerTable::create_in_arena(empty_arena, invalid_stream, ups, downs).ok());
    (void)preload_moe_kernels_module(invalid_stream);
}

TEST_CASE("WP2.2P: DynamicExpertCache placement, LFU+LRU promotion, pin guard, decay & stats") {
    // 1. plan_initial_placement error & boundary branches
    std::vector<uint32_t>              slots;
    std::vector<std::vector<uint32_t>> init_exps;
    const uint64_t                     pair_b[2] = {1000u, 2000u};
    const uint64_t                     zero_b[2] = {1000u, 0u};
    CHECK_FALSE(DynamicExpertCache::plan_initial_placement(0u, 4u, pair_b, 0u, {}, slots, init_exps).ok());
    CHECK_FALSE(DynamicExpertCache::plan_initial_placement(2u, 0u, pair_b, 0u, {}, slots, init_exps).ok());
    CHECK_FALSE(DynamicExpertCache::plan_initial_placement(2u, 4u, std::span<const uint64_t>(pair_b, 1u), 0u, {}, slots, init_exps).ok());
    CHECK_FALSE(DynamicExpertCache::plan_initial_placement(2u, 4u, zero_b, 0u, {}, slots, init_exps).ok());

    // Unlimited sentinel (kUnlimitedMoeVramBudget) and budget >= full -> ALL VRAM
    CHECK(kUnlimitedMoeVramBudget == std::numeric_limits<uint64_t>::max());
    REQUIRE(DynamicExpertCache::plan_initial_placement(2u, 4u, pair_b, kUnlimitedMoeVramBudget, {}, slots, init_exps).ok());
    CHECK(slots == std::vector<uint32_t>{4u, 4u});
    CHECK(init_exps[0].size() == 4u);
    CHECK(init_exps[1].size() == 4u);
    REQUIRE(DynamicExpertCache::plan_initial_placement(2u, 4u, pair_b, 20000u, {}, slots, init_exps).ok());
    CHECK(slots == std::vector<uint32_t>{4u, 4u});

    // Explicit 0-byte budget (CAT3-R5-H2) -> strictly 0 VRAM experts (100% host RAM), even with priority_order!
    const std::pair<uint32_t, uint32_t> zero_prio[] = {{0u, 0u}, {1u, 1u}};
    REQUIRE(DynamicExpertCache::plan_initial_placement(2u, 4u, pair_b, 0u, {}, slots, init_exps).ok());
    CHECK(slots == std::vector<uint32_t>{0u, 0u});
    CHECK(init_exps[0].empty());
    CHECK(init_exps[1].empty());
    REQUIRE(DynamicExpertCache::plan_initial_placement(2u, 4u, pair_b, 0u, zero_prio, slots, init_exps).ok());
    CHECK(slots == std::vector<uint32_t>{0u, 0u});
    CHECK(init_exps[0].empty());
    CHECK(init_exps[1].empty());

    // Partial budget with priority order + duplicate/OOB priority entries + round-robin fill
    const std::pair<uint32_t, uint32_t> prio[] = {
        {0u, 3u}, {0u, 3u}, {99u, 0u}, {0u, 99u}, {1u, 2u},
    };
    // Budget = 5000: (0,3)=1000, (1,2)=2000 -> 3000 used; round-robin adds (0,0)=1000, (0,1)=1000 -> 5000 used
    REQUIRE(DynamicExpertCache::plan_initial_placement(2u, 4u, pair_b, 5000u, prio, slots, init_exps).ok());
    CHECK(slots[0] == 3u);
    CHECK(slots[1] == 1u);
    CHECK(init_exps[0][0] == 3u);
    CHECK(init_exps[1][0] == 2u);

    // Tight budget = 500 -> 0 experts fit anywhere (tests early break when !placed_any)
    REQUIRE(DynamicExpertCache::plan_initial_placement(2u, 4u, pair_b, 500u, {}, slots, init_exps).ok());
    CHECK(slots == std::vector<uint32_t>{0u, 0u});

    // 2. DynamicExpertCache::initialize validation & edge branches
    DynamicExpertCache cache;
    CHECK_FALSE(cache.initialized());
    CHECK(cache.expert_vram_slot(0u, 0u) == -1);
    CHECK(cache.slot_resident_expert(0u, 0u) == -1);
    CHECK(cache.layer_vram_slots(0u) == 0u);
    CHECK(cache.stats().hit_rate_pct == doctest::Approx(100.0));
    std::vector<ExpertSwapOp> swaps;
    cache.record_step_and_plan({}, swaps);
    CHECK(swaps.empty());

    DynamicExpertCacheConfig bad_cfg{};
    CHECK_FALSE(cache.initialize(bad_cfg, {}).ok());
    bad_cfg.n_layers         = 2u;
    bad_cfg.n_experts        = 4u;
    bad_cfg.layer_vram_slots = {5u, 2u}; // > n_experts
    CHECK_FALSE(cache.initialize(bad_cfg, {}).ok());
    bad_cfg.layer_vram_slots = {2u, 2u};
    CHECK_FALSE(cache.initialize(bad_cfg, {{0u}}).ok()); // wrong initial_vram_experts outer size

    // Valid init with partial explicit initial list + duplicates + OOB + auto-fill ascending
    DynamicExpertCacheConfig cfg{};
    cfg.n_layers                = 2u;
    cfg.n_experts               = 6u;
    cfg.layer_vram_slots        = {3u, 2u};
    cfg.max_promotions_per_step = 2u;
    cfg.decay_interval_steps    = 4u;
    cfg.min_admit_freq          = 1u;
    std::vector<std::vector<uint32_t>> init_list = {
        {5u, 5u, 99u, 4u}, // fills slots 0=5, 1=4, then auto-fills slot 2=0
        {1u, 2u, 3u},      // truncated to 2 slots: 0=1, 1=2
    };
    REQUIRE(cache.initialize(cfg, init_list).ok());
    CHECK(cache.initialized());
    CHECK(cache.n_layers() == 2u);
    CHECK(cache.n_experts() == 6u);
    CHECK(cache.layer_vram_slots(0u) == 3u);
    CHECK(cache.layer_vram_slots(1u) == 2u);
    CHECK(cache.layer_vram_slots(99u) == 0u);
    CHECK(cache.expert_vram_slot(0u, 5u) == 0);
    CHECK(cache.expert_vram_slot(0u, 4u) == 1);
    CHECK(cache.expert_vram_slot(0u, 0u) == 2);
    CHECK(cache.expert_vram_slot(0u, 3u) == -1);
    CHECK(cache.expert_vram_slot(0u, 99u) == -1);
    CHECK(cache.slot_resident_expert(0u, 0u) == 5);
    CHECK(cache.slot_resident_expert(0u, 99u) == -1);

    // 3. Same-step pin guard: if all VRAM residents in layer 1 are active in cur_step,
    //    missed host expert cannot evict any of them!
    const int32_t l0_s1[] = {-1, 99, 5, 4, 0}; // OOB ignored, all 3 VRAM slots active
    const int32_t l1_s1[] = {1, 2, 4};         // both VRAM slots (1,2) active + host miss (4)
    std::span<const int32_t> spans1[2] = {l0_s1, l1_s1};
    cache.record_step_and_plan(spans1, swaps);
    CHECK(swaps.empty()); // all slots pinned in layer 1!
    CHECK(cache.stats().vram_hits == 5u);
    CHECK(cache.stats().host_misses == 1u);

    // 4. Next step: layer 0 has cold resident (0 was active at step 1, freq=1; 5,4 freq=2).
    //    Hit expert 4 twice more in layer 1 so freq=3 > victim 2 (freq=2) -> strictly beats victim!
    //    And in layer 0, hit expert 3 twice so freq=2 > victim 0 (freq=1) -> strictly beats victim!
    const int32_t l0_s2a[] = {5, 4, 3, 3}; // 3 gets freq=1 (<= victim 0 freq=1, not yet cold)
    const int32_t l1_s2a[] = {1, 4};       // 4 gets freq=2 (== victim 2 freq=2, not yet strictly >)
    std::span<const int32_t> spans2a[2] = {l0_s2a, l1_s2a};
    cache.record_step_and_plan(spans2a, swaps);
    CHECK(swaps.empty()); // Anti-thrash guard holds!
    const int32_t l0_s2[] = {5, 4, 3}; // 3 gets freq=2 > victim 0 (freq=1) -> admitted!
    const int32_t l1_s2[] = {1, 4};    // 4 gets freq=3 > victim 2 (freq=2) -> admitted!
    std::span<const int32_t> spans2[2] = {l0_s2, l1_s2};
    cache.record_step_and_plan(spans2, swaps);
    REQUIRE(swaps.size() == 2u);
    // Highest-freq miss (layer 1 expert 4, freq=3) sorted before layer 0 expert 3 (freq=2)
    CHECK(swaps[0].layer_idx == 1u);
    CHECK(swaps[0].promote_expert == 4u);
    CHECK(swaps[0].evict_expert == 2u);
    CHECK(cache.expert_vram_slot(1u, 4u) >= 0);
    CHECK(cache.expert_vram_slot(1u, 2u) == -1);
    CHECK(swaps[1].layer_idx == 0u);
    CHECK(swaps[1].promote_expert == 3u);
    CHECK(swaps[1].evict_expert == 0u);
    CHECK(cache.expert_vram_slot(0u, 3u) >= 0);
    CHECK(cache.expert_vram_slot(0u, 0u) == -1);

    // 5. Periodic frequency decay triggers at step 4 (decay_interval_steps == 4) and
    //    cold-victim promotion triggers once a resident has been idle for > 48 steps!
    for (int step = 0; step < 50; ++step) {
        const int32_t a0[] = {5, 4};
        const int32_t a1[] = {1, 4};
        std::span<const int32_t> sp[2] = {a0, a1};
        cache.record_step_and_plan(sp, swaps);
    }
    const int32_t l0_cold[] = {5, 4, 1}; // expert 1 (freq=1) vs cold slot-2 resident -> admitted via victim_cold!
    const int32_t l1_cold[] = {1, 4};
    std::span<const int32_t> sp_cold[2] = {l0_cold, l1_cold};
    cache.record_step_and_plan(sp_cold, swaps);
    CHECK(swaps.size() == 1u);
    CHECK(swaps[0].promote_expert == 1u);

    const auto st = cache.stats();
    CHECK(st.total_lookups > 0u);
    CHECK(st.promotions_total >= 3u);
    CHECK(st.total_vram_slots == 5u);
    CHECK(st.total_host_experts == 7u);
    CHECK(st.hit_rate_pct > 50.0);

    // 6. Test admission rejection, tie-breaking, promotion cap, decay=0, 0-slot & full-slot layers, reset_stats
    DynamicExpertCacheConfig cfg2{};
    cfg2.n_layers                = 3u;
    cfg2.n_experts               = 6u;
    cfg2.layer_vram_slots        = {3u, 0u, 6u}; // partial, 0-slot host-only, full VRAM
    cfg2.max_promotions_per_step = 1u;
    cfg2.decay_interval_steps    = 0u; // decay disabled
    cfg2.min_admit_freq          = 2u; // require 2 steps before admitting
    REQUIRE(cache.initialize(cfg2, {}).ok());
    // Step 1: warm up VRAM residents {0,1,2} in layer 0 at different frequencies/timestamps
    //   slot 0 (e=0): freq=3, last=3; slot 1 (e=1): freq=2, last=2; slot 2 (e=2): freq=2, last=1
    const int32_t w1_0[] = {0, 1, 2};
    const int32_t w1_1[] = {0}; // 0-slot layer -> miss ignored
    const int32_t w1_2[] = {5}; // full-slot layer -> always hit
    std::span<const int32_t> wsp1[3] = {w1_0, w1_1, w1_2};
    cache.record_step_and_plan(wsp1, swaps);
    CHECK(swaps.empty());
    const int32_t w2_0[] = {0, 1};
    std::span<const int32_t> wsp2[3] = {w2_0, w1_1, w1_2};
    cache.record_step_and_plan(wsp2, swaps);
    const int32_t w3_0[] = {0, 3}; // miss e=3 (freq=1 < min_admit_freq=2) -> not admitted yet
    std::span<const int32_t> wsp3[3] = {w3_0, w1_1, w1_2};
    cache.record_step_and_plan(wsp3, swaps);
    CHECK(swaps.empty());
    // Step 4: warm e=0,1,2 so min victim freq is 2 (recent), miss e=4 (freq=1) & e=5 (freq=1)
    // Lower min_admit_freq to test admission rejection (mc.freq=1 < best_vic_freq=2, not cold!)
    cfg2.min_admit_freq = 1u;
    REQUIRE(cache.initialize(cfg2, {{0u, 1u, 2u}, {}, {}}).ok());
    // Make 0,1,2 all freq=3 at step 1..2 (0: step 1,2; 1: step 1,2; 2: step 1,2)
    cache.record_step_and_plan(wsp1, swaps);
    cache.record_step_and_plan(wsp1, swaps);
    // Now step 3: miss e=3 (freq=1) & e=4 (freq=1) while only e=0 active -> victims 1 & 2 have freq=3 > 1, recent -> rejected!
    const int32_t rej_0[] = {0, 4, 3}; // tests equal-freq expert_id tie-break + admission guard reject!
    std::span<const int32_t> rsp[3] = {rej_0, w1_1, w1_2};
    cache.record_step_and_plan(rsp, swaps);
    CHECK(swaps.empty());
    // Test cross-layer tie-break & max_promotions_per_step cap (cap=1 with 2 equal-freq misses in different layers)
    cfg2.n_layers                = 2u;
    cfg2.layer_vram_slots        = {2u, 2u};
    cfg2.max_promotions_per_step = 1u;
    REQUIRE(cache.initialize(cfg2, {}).ok());
    const int32_t t_l0[] = {4, 5}; // 2 misses in layer 0
    const int32_t t_l1[] = {3};    // 1 miss in layer 1
    std::span<const int32_t> tsp[2] = {t_l0, t_l1};
    cache.record_step_and_plan(tsp, swaps);
    CHECK(swaps.size() == 1u); // capped at max_promotions_per_step == 1!

    cfg.max_promotions_per_step = 0u;
    REQUIRE(cache.initialize(cfg, {}).ok());
    const int32_t m0[] = {5};
    const int32_t m1[] = {5};
    std::span<const int32_t> sp0[2] = {m0, m1};
    cache.record_step_and_plan(sp0, swaps);
    CHECK(swaps.empty());
    cache.reset_stats();
    CHECK(cache.stats().total_lookups == 0u);
    CHECK(cache.stats().promotions_total == 0u);
    CHECK(cache.stats().hit_rate_pct == doctest::Approx(100.0));
}

TEST_CASE("WP2.2P: Compact-tail repacking byte sizing, repack_gguf_rows_compact & WeightTensor stride") {
    // Subblock-linear QK <= 64 quants support compact tail; QK == 256 K-quants fall back cleanly
    CHECK(quant_supports_compact_tail(QuantId::IQ4_NL));
    CHECK(quant_supports_compact_tail(QuantId::Q2_0));
    CHECK(quant_supports_compact_tail(QuantId::Q8_0));
    CHECK(quant_supports_compact_tail(QuantId::BF16));
    CHECK(quant_supports_compact_tail(QuantId::MXFP4));
    CHECK_FALSE(quant_supports_compact_tail(QuantId::Q4_K));
    CHECK_FALSE(quant_supports_compact_tail(QuantId::Q3_K));

    // Verify exact VRAM savings on Cascade-3 dims (H=2688, expert_ffn=1856) for IQ4_NL & Q2_0
    const uint64_t iq4_up_full = repacked_matrix_bytes(QuantId::IQ4_NL, 1856u, 2688u);
    const uint64_t iq4_up_comp = repacked_compact_matrix_bytes(QuantId::IQ4_NL, 1856u, 2688u);
    const uint64_t iq4_dn_full = repacked_matrix_bytes(QuantId::IQ4_NL, 2688u, 1856u);
    const uint64_t iq4_dn_comp = repacked_compact_matrix_bytes(QuantId::IQ4_NL, 2688u, 1856u);
    CHECK(iq4_up_comp < iq4_up_full);
    CHECK(iq4_dn_comp < iq4_dn_full);
    // Q4_K (QK==256) compact bytes == standard bytes
    CHECK(repacked_compact_matrix_bytes(QuantId::Q4_K, 1856u, 2688u) ==
          repacked_matrix_bytes(QuantId::Q4_K, 1856u, 2688u));

    // Verify WeightTensor::make_repacked_compact sets compact layout and exact stride
    const auto wt_c = WeightTensor::make_repacked_compact(reinterpret_cast<const void*>(0x1000), 64u, 320u, QuantId::Q8_0);
    CHECK(wt_c.layout == WeightLayout::RdnaTile32x256CompactTail);
    CHECK(wt_c.effective_row_tile_stride() == repacked_row_tile_bytes(QuantId::Q8_0, 320u));
    CHECK(wt_c.total_bytes() == repacked_compact_matrix_bytes(QuantId::Q8_0, 64u, 320u));

    // Verify repack_gguf_rows_compact produces finite fp8_w_scale and matches full-tile prefix bytes
    const uint32_t rows = 32u;
    const uint32_t cols = 320u; // 1 full 256-col tile + 64-col compact tail (2 subblocks)
    const uint32_t bs   = gguf_quant_block_size(QuantId::Q8_0);
    const uint32_t bb   = gguf_quant_block_bytes(QuantId::Q8_0);
    std::vector<uint8_t> raw(static_cast<size_t>(rows) * (cols / bs) * bb, 0u);
    // Populate non-zero deterministic bytes so fp8_w_scale is exercised
    for (size_t i = 0u; i < raw.size(); i += bb) {
        raw[i]     = 0x00u;
        raw[i + 1] = 0x3Cu; // f16 1.0
        for (size_t j = 2u; j < bb; ++j) {
            raw[i + j] = static_cast<uint8_t>((j % 7u) + 1u);
        }
    }
    std::vector<uint8_t> dst_full(static_cast<size_t>(repacked_matrix_bytes(QuantId::Q8_0, rows, cols)), 0u);
    std::vector<uint8_t> dst_comp(static_cast<size_t>(repacked_compact_matrix_bytes(QuantId::Q8_0, rows, cols)), 0u);
    REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::Q8_0, raw, 0u, rows, cols, dst_full).ok());
    float w_scale = 0.0f;
    REQUIRE(repack_gguf_rows_compact(QuantId::Q8_0, raw, 0u, rows, cols, dst_comp, &w_scale).ok());
    CHECK(std::isfinite(w_scale));
    CHECK(w_scale > 0.0f);
    // First full 256-col tile must be byte-for-byte identical, and tail tile prefix identical
    CHECK(std::memcmp(dst_full.data(), dst_comp.data(), dst_comp.size()) == 0);
    // Error branch: undersized dst buffer rejected
    std::vector<uint8_t> tiny(16u, 0u);
    CHECK_FALSE(repack_gguf_rows_compact(QuantId::Q8_0, raw, 0u, rows, cols, tiny, nullptr).ok());
}

TEST_CASE("CAT3-R5-H1: Autopilot vs compute_moe_tp_shards() uniform TP=2 parity on mixed-VRAM nemotron_h_moe") {
    // Verify compute_moe_tp_shards() splits Cascade-3 expert_ffn=1856 uniformly (960 / 896),
    // independent of VRAM asymmetry, and Autopilot sizes mixed-VRAM 24G+16G plans to match.
    const uint32_t col_align = compute_moe_min_col_align(
        QuantId::Q8_0, QuantId::Q8_0, QuantId::Q8_0, QuantId::Q8_0);
    auto shards_res = compute_moe_tp_shards(1856u, 3712u, 2u, col_align);
    REQUIRE(shards_res.ok());
    const auto& shards = shards_res.value();
    REQUIRE(shards.size() == 2u);
    CHECK(shards[0].expert_ffn_local == 960u);
    CHECK(shards[1].expert_ffn_local == 896u);
    const double r0_frac = static_cast<double>(shards[0].expert_ffn_local) / 1856.0;
    const double r1_frac = static_cast<double>(shards[1].expert_ffn_local) / 1856.0;
    CHECK(r0_frac == doctest::Approx(960.0 / 1856.0));
    CHECK(r1_frac == doctest::Approx(896.0 / 1856.0));

    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    auto make_gpu = [](int idx, uint64_t total_mib) {
        GpuDeviceInfo g{};
        g.device_index       = idx;
        g.rocm_ordinal       = idx;
        g.gfx_target_version = 110000u;
        g.arch               = GpuArch::Gfx11;
        g.vram_total_mib     = total_mib;
        g.vram_used_mib      = 384u;
        g.vram_free_mib      = total_mib - 384u;
        g.render_accessible  = true;
        g.is_discrete        = true;
        g.is_free            = true;
        return g;
    };

    GgufModelSummary c3_q8{};
    c3_q8.architecture                      = "nemotron_h_moe";
    c3_q8.block_count                       = 52u;
    c3_q8.n_attn_layers                     = 6u;
    c3_q8.n_moe_layers                      = 23u;
    c3_q8.n_mamba_layers                    = 23u;
    c3_q8.embedding_length                  = 2688u;
    c3_q8.feed_forward_length               = 3712u;
    c3_q8.expert_feed_forward_length        = 1856u;
    c3_q8.expert_shared_feed_forward_length = 3712u;
    c3_q8.head_count                        = 32u;
    c3_q8.head_count_kv                     = 2u;
    c3_q8.key_length                        = 128u;
    c3_q8.value_length                      = 128u;
    c3_q8.vocab_size                        = 131072u;
    c3_q8.expert_count                      = 128u;
    c3_q8.expert_used_count                 = 6u;
    c3_q8.ssm_conv_kernel                   = 4u;
    c3_q8.ssm_state_size                    = 128u;
    c3_q8.ssm_group_count                   = 8u;
    c3_q8.ssm_inner_size                    = 4096u;
    c3_q8.ssm_time_step_rank                = 64u;
    c3_q8.context_length                    = 262144u;
    c3_q8.dense_bytes                       = 6000ULL * kMiB;
    c3_q8.embed_bytes                       = 960ULL * kMiB;
    c3_q8.moe_expert_bytes                  = 30000ULL * kMiB;
    c3_q8.total_tensor_bytes                = c3_q8.dense_bytes + c3_q8.moe_expert_bytes;
    c3_q8.dominant_weight_quant             = GgufQuantType::Q8_0;
    c3_q8.header_hash                       = 0xCA99ULL;

    AutopilotInput in{};
    in.hw.probed        = true;
    in.hw.is_windows    = false;
    in.hw.cpu_cores     = 16u;
    in.hw.ram_total_mib = 128u * 1024u;
    in.hw.ram_avail_mib = 112u * 1024u;
    in.hw.gpus          = {make_gpu(0, 24576u), make_gpu(1, 16384u)};
    in.model            = c3_q8;

    const auto plan = plan_autopilot(in);
    REQUIRE(plan.supported);
    REQUIRE(plan.world_size == 2);
    CHECK(plan.all_ranks_within_budget);
    // True uniform Rank-1 MoE footprint (~14,744 MiB) + dense + KV + scratch exceeds 16 GiB Rank 1 ->
    // Autopilot MUST NOT approve ALL_VRAM, and MUST bound shared moe_vram_expert_budget_mib to Rank 1!
    const double true_r1_moe_mib = 30000.0 * r1_frac * 1.018;
    CHECK(plan.host_arena_mode != HostArenaMode::AllVram);
    CHECK(plan.moe_vram_expert_budget_mib > 0u);
    CHECK(static_cast<double>(plan.moe_vram_expert_budget_mib) < true_r1_moe_mib);
    CHECK(plan.moe_vram_expert_budget_mib <= plan.ranks[1].vram_free_mib - 3000u);

    // And feeding plan.moe_vram_expert_budget_mib * 1 MiB into DynamicExpertCache::plan_initial_placement
    // for Rank 1's exact expert_ffn_local=896 pair bytes must strictly respect Rank 1's VRAM cap!
    const uint64_t up_b_r1 = (repacked_compact_matrix_bytes(QuantId::Q8_0, shards[1].expert_ffn_local, 2688u) + 255ull) & ~255ull;
    const uint64_t dn_b_r1 = (repacked_compact_matrix_bytes(QuantId::Q8_0, 2688u, shards[1].expert_ffn_local) + 255ull) & ~255ull;
    const std::vector<uint64_t> pair_b_r1(23u, up_b_r1 + dn_b_r1);
    std::vector<uint32_t> slots_r1;
    std::vector<std::vector<uint32_t>> init_r1;
    const uint64_t budget_bytes = plan.moe_vram_expert_budget_mib * kMiB;
    REQUIRE(DynamicExpertCache::plan_initial_placement(23u, 128u, pair_b_r1, budget_bytes, {}, slots_r1, init_r1).ok());
    uint64_t placed_bytes_r1 = 0u;
    for (uint32_t m = 0u; m < 23u; ++m) {
        placed_bytes_r1 += static_cast<uint64_t>(slots_r1[m]) * pair_b_r1[m];
    }
    CHECK(placed_bytes_r1 > 0u);
    CHECK(placed_bytes_r1 <= budget_bytes);
}
