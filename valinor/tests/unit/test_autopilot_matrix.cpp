#include <doctest.h>

#include "valinor/core/autopilot.hpp"
#include "valinor/core/fault_injector.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace valinor::core;

namespace {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr double   kBytesPerMibD = 1024.0 * 1024.0;

struct GpuSkuSpec {
    const char* label;
    uint32_t    gfx;
    uint64_t    vram_total_mib;
    uint64_t    linux_used_mib;
    uint64_t    win_used_mib;
    uint64_t    win_budget_mib; // Tight Windows 11 DXGI Local.Budget (< vram_total_mib)
    bool        is_unified;
};

struct TopologySpec {
    std::string                label;
    std::vector<GpuDeviceInfo> gpus;
    bool                       is_windows           = false;
    bool                       hip_visible_explicit = false;
    uint64_t                   memd_credit_mib      = 0;
    uint64_t                   fixed_ram_total_gib  = 0; // Non-zero for Strix Halo UMA tiers
    bool                       expect_unified       = false;
    bool                       expect_cross_gen     = false;
    int32_t                    expected_world_size  = 1;
};

struct ModelSpec {
    const char*      label;
    GgufModelSummary summary;
};

struct DrafterSpec {
    const char*                     label;
    std::optional<GgufModelSummary> summary;
};

struct MmprojSpec {
    const char*         label;
    bool                has_mmproj;
    uint64_t            bytes;
    std::optional<bool> lazy_override;
    SettingSource       lazy_source;
};

struct CpuProfile {
    const char* label;
    uint32_t    cores;
};

GpuDeviceInfo make_gpu(
    int idx,
    uint32_t gfx,
    uint64_t total_mib,
    uint64_t used_mib,
    uint64_t budget_mib = 0,
    bool accessible = true) {
    GpuDeviceInfo g;
    g.device_index       = idx;
    g.rocm_ordinal       = idx;
    g.gfx_target_version = gfx;
    g.arch               = classify_gfx_version(gfx);
    g.vram_total_mib     = total_mib;
    g.vram_used_mib      = used_mib;
    g.vram_free_mib      = (total_mib > used_mib) ? (total_mib - used_mib) : 0u;
    g.vram_budget_mib    = budget_mib;
    g.render_accessible  = accessible;
    g.is_unified         = is_unified_gfx_version(gfx);
    g.is_discrete        = !g.is_unified && total_mib >= 7168u;
    g.is_free            = is_gpu_free_for_plan(g);
    return g;
}

HardwareSnapshot make_hw(
    bool is_windows,
    uint32_t cpu_cores,
    uint64_t ram_total_mib,
    uint64_t ram_avail_mib,
    std::vector<GpuDeviceInfo> gpus,
    bool hip_visible_explicit = false,
    uint64_t memd_credit_mib = 0) {
    HardwareSnapshot hw;
    hw.probed                   = true;
    hw.is_windows               = is_windows;
    hw.cpu_cores                = cpu_cores;
    hw.ram_total_mib            = ram_total_mib;
    hw.ram_avail_mib            = ram_avail_mib;
    hw.memd_resident_credit_mib = memd_credit_mib;
    hw.hip_visible_explicit     = hip_visible_explicit;
    hw.gpus                     = std::move(gpus);
    return hw;
}

std::vector<GpuSkuSpec> build_discrete_skus() {
    return {
        // RDNA 3 Discrete
        {"gfx1102-8G-RX7600",    110002u,  8192u, 384u,  512u,  7400u, false},
        {"gfx1102-16G-RX7600XT", 110002u, 16384u, 384u,  640u, 15100u, false},
        {"gfx1101-12G-RX7700XT", 110001u, 12288u, 384u,  512u, 11300u, false},
        {"gfx1101-16G-RX7800XT", 110001u, 16384u, 384u,  640u, 15100u, false},
        {"gfx1100-16G-RX7900GRE",110000u, 16384u, 384u,  640u, 15100u, false},
        {"gfx1100-20G-RX7900XT", 110000u, 20480u, 384u,  640u, 19300u, false},
        {"gfx1100-24G-RX7900XTX",110000u, 24576u, 384u,  640u, 23300u, false},
        {"gfx1100-32G-W7800",    110000u, 32768u, 512u,  768u, 31200u, false},
        {"gfx1100-48G-W7900",    110000u, 49152u, 512u,  768u, 47104u, false},
        // RDNA 4 Discrete
        {"gfx1200-8G-RX9060XT",  120000u,  8192u, 384u,  512u,  7400u, false},
        {"gfx1200-16G-RX9060XT", 120000u, 16384u, 384u,  640u, 15100u, false},
        {"gfx1201-16G-RX9070XT", 120001u, 16191u, 384u,  640u, 15100u, false},
        {"gfx1201-32G-R9700",    120001u, 32768u, 512u,  768u, 31200u, false},
    };
}

std::vector<ModelSpec> build_models() {
    auto make_muse = [](uint64_t dense_mib, uint64_t embed_mib, uint64_t ffn_mib,
                        GgufQuantType q, uint64_t hash) {
        GgufModelSummary m;
        m.architecture          = "muse-glimmer";
        m.block_count           = 52u;
        m.embedding_length      = 6656u;
        m.feed_forward_length   = 19968u;
        m.head_count            = 32u;
        m.head_count_kv         = 2u;
        m.key_length            = 128u;
        m.sliding_window        = 2048u;
        m.vocab_size            = 202048u;
        m.context_length        = 262144u;
        m.dense_bytes           = dense_mib * kMiB;
        m.embed_bytes           = embed_mib * kMiB;
        m.ffn_dense_bytes       = ffn_mib * kMiB;
        m.q4k_dense_bytes       = (q == GgufQuantType::Q4_K) ? (dense_mib * 9u / 10u) * kMiB : 0u;
        m.total_tensor_bytes    = m.dense_bytes;
        m.dominant_weight_quant = q;
        m.header_hash           = hash;
        return m;
    };

    GgufModelSummary generic_dense_8b;
    generic_dense_8b.architecture          = "llama";
    generic_dense_8b.block_count           = 32u;
    generic_dense_8b.embedding_length      = 4096u;
    generic_dense_8b.feed_forward_length   = 14336u;
    generic_dense_8b.head_count            = 32u;
    generic_dense_8b.head_count_kv         = 8u;
    generic_dense_8b.key_length            = 128u;
    generic_dense_8b.vocab_size            = 128256u;
    generic_dense_8b.context_length        = 131072u;
    generic_dense_8b.dense_bytes           = 4800ULL * kMiB;
    generic_dense_8b.embed_bytes           = 512ULL * kMiB;
    generic_dense_8b.ffn_dense_bytes       = 3400ULL * kMiB;
    generic_dense_8b.total_tensor_bytes    = generic_dense_8b.dense_bytes;
    generic_dense_8b.dominant_weight_quant = GgufQuantType::Q4_K;
    generic_dense_8b.header_hash           = 0xAA01000000000001ULL;

    GgufModelSummary qwen2_32b;
    qwen2_32b.architecture          = "qwen2";
    qwen2_32b.block_count           = 64u;
    qwen2_32b.embedding_length      = 5120u;
    qwen2_32b.feed_forward_length   = 27648u;
    qwen2_32b.head_count            = 40u;
    qwen2_32b.head_count_kv         = 8u;
    qwen2_32b.key_length            = 128u;
    qwen2_32b.vocab_size            = 152064u;
    qwen2_32b.context_length        = 131072u;
    qwen2_32b.dense_bytes           = 18944ULL * kMiB;
    qwen2_32b.embed_bytes           = 768ULL * kMiB;
    qwen2_32b.ffn_dense_bytes       = 14500ULL * kMiB;
    qwen2_32b.total_tensor_bytes    = qwen2_32b.dense_bytes;
    qwen2_32b.dominant_weight_quant = GgufQuantType::Q4_K;
    qwen2_32b.header_hash           = 0xAA02000000000002ULL;

    GgufModelSummary cascade3;
    cascade3.architecture          = "nemotron_h_moe";
    cascade3.block_count           = 52u;
    cascade3.embedding_length      = 2688u;
    cascade3.feed_forward_length   = 1856u;
    cascade3.head_count            = 32u;
    cascade3.head_count_kv         = 2u;
    cascade3.key_length            = 128u;
    cascade3.vocab_size            = 131072u;
    cascade3.expert_count          = 128u;
    cascade3.expert_used_count     = 6u;
    cascade3.context_length        = 262144u;
    cascade3.dense_bytes           = 2400ULL * kMiB;
    cascade3.moe_expert_bytes      = 12800ULL * kMiB;
    cascade3.total_tensor_bytes    = cascade3.dense_bytes + cascade3.moe_expert_bytes;
    cascade3.dominant_weight_quant = GgufQuantType::IQ4_NL;
    cascade3.header_hash           = 0xAA03000000000003ULL;

    GgufModelSummary nemochonk_iq3;
    nemochonk_iq3.architecture          = "nemochonk";
    nemochonk_iq3.block_count           = 40u;
    nemochonk_iq3.embedding_length      = 4096u;
    nemochonk_iq3.feed_forward_length   = 14336u;
    nemochonk_iq3.head_count            = 32u;
    nemochonk_iq3.head_count_kv         = 1u;
    nemochonk_iq3.key_length            = 128u;
    nemochonk_iq3.vocab_size            = 131072u;
    nemochonk_iq3.expert_count          = 128u;
    nemochonk_iq3.expert_used_count     = 6u;
    nemochonk_iq3.context_length        = 1048576u;
    nemochonk_iq3.dense_bytes           = 5200ULL * kMiB;
    nemochonk_iq3.moe_expert_bytes      = 33690ULL * kMiB;
    nemochonk_iq3.total_tensor_bytes    = nemochonk_iq3.dense_bytes + nemochonk_iq3.moe_expert_bytes;
    nemochonk_iq3.dominant_weight_quant = GgufQuantType::IQ3_XXS;
    nemochonk_iq3.header_hash           = 0xAA04000000000004ULL;

    GgufModelSummary nemochonk_mxfp4    = nemochonk_iq3;
    nemochonk_mxfp4.moe_expert_bytes    = 47000ULL * kMiB;
    nemochonk_mxfp4.total_tensor_bytes  = nemochonk_mxfp4.dense_bytes + nemochonk_mxfp4.moe_expert_bytes;
    nemochonk_mxfp4.dominant_weight_quant = GgufQuantType::MXFP4;
    nemochonk_mxfp4.header_hash         = 0xAA05000000000005ULL;

    GgufModelSummary qwen4_35b;
    qwen4_35b.architecture          = "qwen4exp";
    qwen4_35b.block_count           = 40u;
    qwen4_35b.embedding_length      = 3584u;
    qwen4_35b.feed_forward_length   = 10240u;
    qwen4_35b.head_count            = 32u;
    qwen4_35b.head_count_kv         = 2u;
    qwen4_35b.key_length            = 128u;
    qwen4_35b.vocab_size            = 152064u;
    qwen4_35b.expert_count          = 256u;
    qwen4_35b.expert_used_count     = 8u;
    qwen4_35b.context_length        = 1048576u;
    qwen4_35b.dense_bytes           = 2560ULL * kMiB;
    qwen4_35b.moe_expert_bytes      = 31744ULL * kMiB;
    qwen4_35b.total_tensor_bytes    = qwen4_35b.dense_bytes + qwen4_35b.moe_expert_bytes;
    qwen4_35b.dominant_weight_quant = GgufQuantType::IQ4_K;
    qwen4_35b.header_hash           = 0xAA06000000000006ULL;

    GgufModelSummary qwen38_125b;
    qwen38_125b.architecture          = "qwen4exp";
    qwen38_125b.block_count           = 48u;
    qwen38_125b.embedding_length      = 4096u;
    qwen38_125b.feed_forward_length   = 14336u;
    qwen38_125b.head_count            = 32u;
    qwen38_125b.head_count_kv         = 2u;
    qwen38_125b.key_length            = 128u;
    qwen38_125b.vocab_size            = 152064u;
    qwen38_125b.expert_count          = 512u;
    qwen38_125b.expert_used_count     = 8u;
    qwen38_125b.context_length        = 1048576u;
    qwen38_125b.dense_bytes           = 5500ULL * kMiB;
    qwen38_125b.moe_expert_bytes      = 49766ULL * kMiB;
    qwen38_125b.ple_bytes             = 36659ULL * kMiB;
    qwen38_125b.total_tensor_bytes    = qwen38_125b.dense_bytes + qwen38_125b.moe_expert_bytes + qwen38_125b.ple_bytes;
    qwen38_125b.dominant_weight_quant = GgufQuantType::IQ4_KS;
    qwen38_125b.header_hash           = 0xAA07000000000007ULL;

    GgufModelSummary hy4_220b;
    hy4_220b.architecture          = "hy_v4_flash";
    hy4_220b.block_count           = 42u;
    hy4_220b.embedding_length      = 4096u;
    hy4_220b.feed_forward_length   = 14336u;
    hy4_220b.head_count            = 32u;
    hy4_220b.head_count_kv         = 1u;
    hy4_220b.key_length            = 128u;
    hy4_220b.vocab_size            = 131072u;
    hy4_220b.expert_count          = 512u;
    hy4_220b.expert_used_count     = 16u;
    hy4_220b.context_length        = 262144u;
    hy4_220b.dense_bytes           = 6656ULL * kMiB;
    hy4_220b.moe_expert_bytes      = 47104ULL * kMiB;
    hy4_220b.ple_bytes             = 33894ULL * kMiB;
    hy4_220b.total_tensor_bytes    = hy4_220b.dense_bytes + hy4_220b.moe_expert_bytes + hy4_220b.ple_bytes;
    hy4_220b.dominant_weight_quant = GgufQuantType::IQ2_M;
    hy4_220b.header_hash           = 0xAA08000000000008ULL;

    return {
        {"muse-Ora-2.5bpw", make_muse(12288u,  722u,  9000u, GgufQuantType::IQ2_XXS, 0xBB01ULL)},
        {"muse-IQ3_S",      make_muse(14336u,  722u, 10500u, GgufQuantType::IQ3_S,   0xBB02ULL)},
        {"muse-INT4-Q4_K",  make_muse(14947u,  722u, 11122u, GgufQuantType::Q4_K,    0xBB03ULL)},
        {"muse-Q4_K-18.5G", make_muse(18944u,  722u, 14100u, GgufQuantType::Q4_K,    0xBB04ULL)},
        {"muse-Q8_0-31G",   make_muse(31744u, 1444u, 23600u, GgufQuantType::Q8_0,    0xBB05ULL)},
        {"muse-BF16-60G",   make_muse(61440u, 2640u, 46000u, GgufQuantType::BF16,    0xBB06ULL)},
        {"llama-8B",        generic_dense_8b},
        {"qwen2-32B",       qwen2_32b},
        {"nemotron-30B-MoE",cascade3},
        {"nemochonk-IQ3",   nemochonk_iq3},
        {"nemochonk-MXFP4", nemochonk_mxfp4},
        {"qwen4exp-35B",    qwen4_35b},
        {"qwen4exp-125B",   qwen38_125b},
        {"hy_v4_flash-220B",hy4_220b},
    };
}

std::vector<DrafterSpec> build_drafters() {
    GgufModelSummary mtp;
    mtp.architecture       = "mtp";
    mtp.draft_kind         = DraftKind::Mtp;
    mtp.block_count        = 1u;
    mtp.total_tensor_bytes = 450ULL * kMiB;
    mtp.header_hash        = 0xDD01ULL;

    GgufModelSummary dflash5;
    dflash5.architecture            = "dflash";
    dflash5.draft_kind              = DraftKind::DFlash2;
    dflash5.block_count             = 5u;
    dflash5.total_tensor_bytes      = 1984ULL * kMiB;
    dflash5.selector_codebook_bytes = 395ULL * kMiB;
    dflash5.dflash_fc_bytes         = 121ULL * kMiB;
    dflash5.header_hash             = 0xDD02ULL;

    GgufModelSummary dfly2;
    dfly2.architecture       = "dflash";
    dfly2.draft_kind         = DraftKind::DFly2;
    dfly2.block_count        = 2u;
    dfly2.total_tensor_bytes = 463ULL * kMiB;
    dfly2.header_hash        = 0xDD03ULL;

    return {
        {"no-draft",       std::nullopt},
        {"mtp-1L",         mtp},
        {"dflash2-5L",     dflash5},
        {"dfly2.1-2L",     dfly2},
    };
}

std::vector<MmprojSpec> build_mmprojs() {
    return {
        {"no-mmproj",         false, 0u,             std::nullopt, SettingSource::Default},
        {"mmproj-lazy-auto",  true,  1200ULL * kMiB, std::nullopt, SettingSource::Default},
        {"mmproj-lazy-on",    true,  1200ULL * kMiB, true,         SettingSource::Cli},
        {"mmproj-lazy-off",   true,  1200ULL * kMiB, false,        SettingSource::Cli},
    };
}

// Compute expected host-streamed weight MiB for DenseHostStream invariant #3 checks.
double compute_dense_host_stream_mib(const AutopilotPlan& plan, const AutopilotInput& in) noexcept {
    if (plan.host_arena_mode != HostArenaMode::DenseHostStream) {
        return 0.0;
    }
    const auto& m = in.model;
    const double dense_mib = static_cast<double>(m.dense_bytes) / kBytesPerMibD;
    const double embed_mib = (m.embed_bytes > 0u)
                                 ? (static_cast<double>(m.embed_bytes) / kBytesPerMibD)
                                 : ((m.architecture == "muse-glimmer") ? 722.0 : std::min(dense_mib * 0.12, 768.0));
    const double ffn_per_layer_mib =
        (m.ffn_dense_bytes > 0u && m.block_count > 0u)
            ? ((static_cast<double>(m.ffn_dense_bytes) / kBytesPerMibD) / static_cast<double>(m.block_count))
            : ((m.block_count > 0u)
                   ? std::max(1.0, (std::max(0.0, dense_mib - embed_mib) * 0.78) / static_cast<double>(m.block_count))
                   : 214.0);
    double total = 0.0;
    if (plan.host_embed) {
        total += embed_mib;
    }
    total += static_cast<double>(plan.host_stream_ffn_layers) * ffn_per_layer_mib;
    if (plan.host_drafter_fc && in.drafter.has_value()) {
        total += static_cast<double>(in.drafter->dflash_fc_bytes) / kBytesPerMibD;
    }
    return total;
}

// Enforce ALL 4 WP-H1 Hard Mathematical Invariants on a single AutopilotPlan cell.
void check_four_invariants(
    const AutopilotInput& in,
    const AutopilotPlan& plan,
    const std::string& cell_ctx) {
    INFO("Matrix cell: " << cell_ctx);

    if (!plan.supported) {
        // Invariant #1 (rejected side): actionable non-empty reject_reason
        CHECK_FALSE(plan.reject_reason.empty());
        return;
    }

    // Basic sanity on every supported plan
    REQUIRE(plan.world_size >= 1);
    REQUIRE(static_cast<int32_t>(plan.ranks.size()) == plan.world_size);
    CHECK(plan.n_ctx > 0);
    CHECK(plan.n_batch > 0);
    CHECK(plan.n_ubatch > 0);
    CHECK(plan.parallel_slots >= 1);

    // Rank shard weight & expert percentage sums
    double w_sum = 0.0;
    double e_sum = 0.0;
    for (const auto& rp : plan.ranks) {
        CHECK(rp.shard_weight > 0.0);
        CHECK(rp.expert_pct >= 0.0);
        w_sum += rp.shard_weight;
        e_sum += rp.expert_pct;
    }
    CHECK(w_sum == doctest::Approx(1.0).epsilon(1e-4));
    CHECK(e_sum == doctest::Approx(100.0).epsilon(1e-3));

    // Invariant #2: All zone breakdowns ALWAYS populated & exact sum
    const uint64_t zone_sum =
        plan.planned_static_weights_mib +
        plan.planned_state_kv_mib +
        plan.planned_scratch_mib +
        plan.planned_dynamic_pool_mib +
        plan.planned_vision_extra_mib +
        plan.planned_lora_mib;
    CHECK(zone_sum == plan.planned_total_vram_mib);
    CHECK(plan.planned_total_vram_mib > 0u);
    CHECK(plan.planned_state_kv_mib > 0u);
    CHECK(plan.planned_scratch_mib > 0u);
    CHECK(plan.planned_dynamic_pool_mib > 0u);
    CHECK(plan.planned_vram_total_mib > 0u);
    CHECK(plan.planned_vram_budget_mib > 0u);

    if (!plan.active) {
        // --valinor-auto off: Invariant #2 verified above; manual user defaults bypass Autopilot sizing.
        return;
    }

    // Invariant #1: No OOM-on-boot plans (zero negative VRAM headroom!)
    CHECK(plan.planned_total_vram_mib <= plan.planned_vram_budget_mib);

    // Invariant #3: Host RAM safety (zero swap storm on 16-256 GiB hosts)
    const int64_t avail_ram = static_cast<int64_t>(in.hw.effective_ram_avail_mib());
    CHECK(plan.arena_margin_mib >= 0);
    CHECK(plan.cache_ram_mib >= 0);
    CHECK(plan.cache_ram_mib + plan.arena_margin_mib <= avail_ram);

    if (plan.host_arena_mode == HostArenaMode::DenseHostStream) {
        const int64_t streamed_mib = static_cast<int64_t>(std::ceil(compute_dense_host_stream_mib(plan, in)));
        CHECK(streamed_mib + plan.arena_margin_mib + plan.cache_ram_mib <= avail_ram);
    } else if (plan.host_arena_mode == HostArenaMode::LinuxPinAll ||
               plan.host_arena_mode == HostArenaMode::WinPageCache) {
        const int64_t moe_mib = static_cast<int64_t>(std::ceil(static_cast<double>(in.model.moe_expert_bytes) / kBytesPerMibD));
        const int64_t ple_mib = plan.ple_in_ram
                                    ? static_cast<int64_t>(std::ceil(static_cast<double>(in.model.ple_bytes) / kBytesPerMibD))
                                    : 0;
        CHECK(moe_mib + ple_mib + plan.arena_margin_mib + plan.cache_ram_mib <= avail_ram);
    } else if (plan.host_arena_mode == HostArenaMode::LinuxPartialLru ||
               plan.host_arena_mode == HostArenaMode::WinDirectIoArena) {
        CHECK(plan.cache_ram_mib == 0);
        CHECK_FALSE(plan.ple_in_ram);
        CHECK_FALSE(plan.kv_host_sparse);
    }

    // Invariant #4: Feature freshness & explicit provenance
    // 4a. gfx12_native_wmma
    if (!in.overrides.gfx12_native_wmma.has_value()) {
        CHECK(plan.src_gfx12_native_wmma == SettingSource::Autopilot);
        CHECK(plan.gfx12_native_wmma == should_auto_gfx12_native_wmma(plan.ranks));
    } else {
        CHECK(plan.src_gfx12_native_wmma == in.overrides.src_gfx12_native_wmma);
    }

    // 4a-bis. gfx12_tiled_act (WP 1D.2)
    if (!in.overrides.gfx12_tiled_act.has_value()) {
        CHECK(plan.src_gfx12_tiled_act == SettingSource::Autopilot);
        CHECK(plan.gfx12_tiled_act == should_auto_gfx12_tiled_act(plan.ranks, plan.gfx12_native_wmma));
    } else {
        CHECK(plan.gfx12_tiled_act == *in.overrides.gfx12_tiled_act);
        CHECK(plan.src_gfx12_tiled_act == in.overrides.src_gfx12_tiled_act);
    }

    // 4b. tp_draft_shard
    if (!in.overrides.tp_draft_shard.has_value() && !plan.tuned_profile_applied) {
        CHECK(plan.src_tp_draft_shard == SettingSource::Autopilot);
        const bool expected_ds =
            (plan.draft_kind != DraftKind::None) && in.drafter.has_value() &&
            should_auto_tp_shard_drafter(plan.world_size, in.drafter->block_count);
        CHECK(plan.tp_draft_shard == expected_ds);
    }

    // 4c. tp_q8_prefill_threshold
    if (!in.overrides.tp_q8_prefill_threshold.has_value() && !plan.tuned_profile_applied) {
        CHECK(plan.tp_q8_prefill_threshold == 64);
        CHECK(plan.src_tp_q8_prefill_threshold == SettingSource::Autopilot);
    }

    // 4d. prefill_slab_decode_staging policy
    if (plan.prefill_slab_decode_staging) {
        CHECK(plan.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(plan.host_stream_ffn_layers > 0u);
        CHECK(plan.world_size == 1);
        CHECK(plan.parallel_slots == 1);
    }

    // 4e. mmproj_lazy_gpu provenance & policy
    if (!in.overrides.mmproj_lazy_gpu.has_value()) {
        CHECK(plan.src_mmproj_lazy == SettingSource::Autopilot);
        if (!in.overrides.has_mmproj || plan.is_unified_apu ||
            plan.host_arena_mode == HostArenaMode::LinuxPartialLru ||
            plan.host_arena_mode == HostArenaMode::WinDirectIoArena) {
            CHECK_FALSE(plan.mmproj_lazy_gpu);
        }
    } else {
        CHECK(plan.mmproj_lazy_gpu == *in.overrides.mmproj_lazy_gpu);
        CHECK(plan.src_mmproj_lazy == in.overrides.src_mmproj_lazy);
    }

    // 4f. cache_disk_mib default ON (ADR-0009)
    if (!in.overrides.cache_disk_mib.has_value()) {
        CHECK(plan.cache_disk_mib == 16384);
        CHECK(plan.src_cache_disk == SettingSource::Autopilot);
    }

    // Unified APU strict invariants
    if (plan.is_unified_apu) {
        CHECK(plan.world_size == 1);
        CHECK(plan.host_arena_mode != HostArenaMode::DenseHostStream);
        if (!in.overrides.kv_host_sparse.has_value()) {
            CHECK_FALSE(plan.kv_host_sparse);
        }
        if (!in.overrides.ubatch_fit_nkv.has_value()) {
            CHECK_FALSE(plan.ubatch_fit_nkv);
        }
    }
}

} // namespace

TEST_CASE("WP-H1 Matrix 1: Exhaustive RDNA 3 / 3.5 / 4 Single-GPU & Multi-GPU x Models x Drafters x Mmproj") {
    const auto discrete_skus = build_discrete_skus();
    const auto models        = build_models();
    const auto drafters      = build_drafters();
    const auto mmprojs       = build_mmprojs();

    std::vector<TopologySpec> topologies;

    // 1. All 13 RDNA 3 / RDNA 4 discrete SKUs on Linux bare-metal AND Windows 11 tight DXGI Local.Budget
    for (const auto& sku : discrete_skus) {
        topologies.push_back({
            std::string("linux-") + sku.label,
            {make_gpu(0, sku.gfx, sku.vram_total_mib, sku.linux_used_mib, 0u)},
            false, false, 0u, 0u, false, false, 1
        });
        topologies.push_back({
            std::string("win11-tight-") + sku.label,
            {make_gpu(0, sku.gfx, sku.vram_total_mib, sku.win_used_mib, sku.win_budget_mib)},
            true, false, 0u, 0u, false, false, 1
        });
    }

    // 2. RDNA 3.5 Strix Halo UMA at 32 / 64 / 96 / 128 GiB unified memory
    struct UmaTier {
        uint64_t ram_gib;
        uint64_t uma_pool_mib;
    };
    const std::vector<UmaTier> uma_tiers = {
        { 32u, 24576u},
        { 64u, 49152u},
        { 96u, 73728u},
        {128u, 98304u},
    };
    for (const auto& u : uma_tiers) {
        topologies.push_back({
            "linux-gfx1151-StrixHalo-" + std::to_string(u.ram_gib) + "G",
            {make_gpu(0, 110501u, u.uma_pool_mib, 1024u, 0u)},
            false, false, 0u, u.ram_gib, true, false, 1
        });
    }

    // 3. Multi-GPU Topologies: 2x symmetric (16/20/24G), 2x asymmetric (20+24G),
    //    2x cross-gen (gfx1201+gfx1100), 3x, 4x, and discrete + 2 GiB iGPU
    topologies.push_back({
        "linux-2x16G-RX9070XT",
        {make_gpu(0, 120001u, 16384u, 384u), make_gpu(1, 120001u, 16384u, 384u)},
        false, false, 0u, 0u, false, false, 2
    });
    topologies.push_back({
        "win11-2x16G-RX9070XT",
        {make_gpu(0, 120001u, 16191u, 640u, 15100u), make_gpu(1, 120001u, 16191u, 640u, 15100u)},
        true, false, 0u, 0u, false, false, 2
    });
    topologies.push_back({
        "linux-2x20G-RX7900XT",
        {make_gpu(0, 110000u, 20480u, 384u), make_gpu(1, 110000u, 20480u, 384u)},
        false, false, 0u, 0u, false, false, 2
    });
    topologies.push_back({
        "linux-2x24G-RX7900XTX",
        {make_gpu(0, 110000u, 24576u, 384u), make_gpu(1, 110000u, 24576u, 384u)},
        false, false, 0u, 0u, false, false, 2
    });
    topologies.push_back({
        "linux-2xAsym-20G+24G-auto",
        {make_gpu(0, 110000u, 20480u, 384u), make_gpu(1, 110000u, 24576u, 384u)},
        false, false, 0u, 0u, false, false, 2
    });
    topologies.push_back({
        "linux-2xAsym-20G+24G-pinned",
        {make_gpu(0, 110000u, 20480u, 384u), make_gpu(1, 110000u, 24576u, 384u)},
        false, true, 0u, 0u, false, false, 2
    });
    topologies.push_back({
        "linux-2xCrossGen-16G9070XT+20G7900XT",
        {make_gpu(0, 120001u, 16384u, 384u), make_gpu(1, 110000u, 20480u, 384u)},
        false, false, 0u, 0u, false, true, 2
    });
    topologies.push_back({
        "linux-3x20G-RX7900XT",
        {make_gpu(0, 110000u, 20480u, 384u), make_gpu(1, 110000u, 20480u, 384u), make_gpu(2, 110000u, 20480u, 384u)},
        false, false, 0u, 0u, false, false, 3
    });
    topologies.push_back({
        "linux-4x16G-RX9070XT",
        {
            make_gpu(0, 120001u, 16384u, 384u), make_gpu(1, 120001u, 16384u, 384u),
            make_gpu(2, 120001u, 16384u, 384u), make_gpu(3, 120001u, 16384u, 384u),
        },
        false, false, 0u, 0u, false, false, 4
    });
    topologies.push_back({
        "linux-4x24G-RX7900XTX",
        {
            make_gpu(0, 110000u, 24576u, 384u), make_gpu(1, 110000u, 24576u, 384u),
            make_gpu(2, 110000u, 24576u, 384u), make_gpu(3, 110000u, 24576u, 384u),
        },
        false, false, 0u, 0u, false, false, 4
    });
    topologies.push_back({
        "win11-16G9070XT+2G-iGPU",
        {make_gpu(0, 120001u, 16191u, 640u, 15100u), make_gpu(1, 100306u, 2048u, 256u, 1792u)},
        true, false, 0u, 0u, false, false, 1
    });

    uint64_t total_cells = 0u;
    uint64_t supported_cells = 0u;
    uint64_t rejected_cells = 0u;

    // Cross-product: 41 topologies x 14 models x 4 drafters x 4 mmproj = 9,184 cells!
    for (const auto& topo : topologies) {
        const uint64_t ram_total_gib = (topo.fixed_ram_total_gib > 0u) ? topo.fixed_ram_total_gib : 128u;
        const uint64_t ram_total_mib = ram_total_gib * 1024u;
        const uint64_t ram_avail_mib = (ram_total_mib * 9u) / 10u;

        for (const auto& mdl : models) {
            for (const auto& dr : drafters) {
                for (const auto& mm : mmprojs) {
                    AutopilotInput in;
                    in.hw = make_hw(
                        topo.is_windows, 16u, ram_total_mib, ram_avail_mib,
                        topo.gpus, topo.hip_visible_explicit, topo.memd_credit_mib);
                    in.model                  = mdl.summary;
                    in.drafter                = dr.summary;
                    in.overrides.has_mmproj   = mm.has_mmproj;
                    in.overrides.mmproj_bytes = mm.bytes;
                    if (mm.lazy_override.has_value()) {
                        in.overrides.mmproj_lazy_gpu = mm.lazy_override;
                        in.overrides.src_mmproj_lazy = mm.lazy_source;
                    }

                    const AutopilotPlan plan = plan_autopilot(in);
                    ++total_cells;

                    const std::string ctx =
                        topo.label + " | " + mdl.label + " | " + dr.label + " | " + mm.label;
                    check_four_invariants(in, plan, ctx);

                    if (plan.supported) {
                        ++supported_cells;
                        CHECK(plan.is_unified_apu == topo.expect_unified);
                        CHECK(plan.world_size == topo.expected_world_size);
                        CHECK(plan.is_cross_gen_tp == topo.expect_cross_gen);

                        // Multi-GPU transport safety assertions
                        if (plan.world_size == 1) {
                            CHECK(plan.allreduce_transport == AllReduceTransport::None);
                        } else if (topo.is_windows || plan.world_size >= 3 || plan.is_cross_gen_tp) {
                            CHECK(plan.allreduce_transport == AllReduceTransport::CoherentHost);
                        } else {
                            CHECK(plan.allreduce_transport == AllReduceTransport::Bar1P2p);
                        }

                        // Asymmetric auto-sort verification (20G idx 0 + 24G idx 1 -> 24G promoted to Rank 0)
                        if (topo.label == "linux-2xAsym-20G+24G-auto") {
                            CHECK(plan.ranks[0].rocm_ordinal == 1);
                            CHECK(plan.ranks[0].vram_total_mib == 24576u);
                            CHECK(plan.ranks[1].rocm_ordinal == 0);
                            CHECK(plan.ranks[0].shard_weight > plan.ranks[1].shard_weight);
                        } else if (topo.label == "linux-2xAsym-20G+24G-pinned") {
                            CHECK(plan.ranks[0].vram_total_mib == 20480u);
                            CHECK(plan.ranks[1].vram_total_mib == 24576u);
                        }
                    } else {
                        ++rejected_cells;
                    }
                }
            }
        }
    }

    CHECK(total_cells == 9184u);
    CHECK(supported_cells > 5000u);
    CHECK(rejected_cells > 500u);
}

TEST_CASE("WP-H1 Matrix 2: Full RAM Tiers (16..256 GiB) x Pressure (90%/50%/25% free) x Linux/LXC/memd/Win11") {
    const std::vector<uint64_t> ram_tiers_gib = {16u, 24u, 32u, 48u, 64u, 80u, 96u, 128u, 192u, 256u};
    const std::vector<int>      free_pcts     = {90, 50, 25};
    const auto models   = build_models();
    const auto drafters = build_drafters();

    struct HostGpuCase {
        const char*                label;
        bool                       is_windows;
        uint64_t                   memd_credit_mib;
        std::vector<GpuDeviceInfo> gpus;
    };

    const std::vector<HostGpuCase> host_cases = {
        {"linux-bare-1x16G-9070XT",   false,     0u, {make_gpu(0, 120001u, 16384u, 384u)}},
        {"linux-bare-1x20G-7900XT",   false,     0u, {make_gpu(0, 110000u, 20480u, 384u)}},
        {"linux-bare-2x20G-7900XT",   false,     0u, {make_gpu(0, 110000u, 20480u, 384u), make_gpu(1, 110000u, 20480u, 384u)}},
        {"linux-lxc-1x24G-partial",   false,     0u, {make_gpu(0, 110000u, 24576u, 384u, 0u, true), make_gpu(1, 110000u, 24576u, 384u, 0u, false)}},
        {"linux-memd-32G-credit",     false, 32768u, {make_gpu(0, 110000u, 20480u, 384u)}},
        {"win11-tight-1x16G-9070XT",  true,      0u, {make_gpu(0, 120001u, 16191u, 640u, 15100u)}},
        {"win11-tight-1x12G-7700XT",  true,      0u, {make_gpu(0, 110001u, 12288u, 512u, 11300u)}},
        {"linux-uma-StrixHalo",       false,     0u, {make_gpu(0, 110501u, 24576u, 1024u)}},
    };

    // Representative drafters: no-draft and 5-layer DFlash2
    const std::vector<size_t> draft_indices = {0u, 2u};

    uint64_t total_cells = 0u;
    for (const auto& hc : host_cases) {
        for (uint64_t ram_gib : ram_tiers_gib) {
            // Strix Halo starts at 32 GiB unified memory
            if (std::string(hc.label) == "linux-uma-StrixHalo" && ram_gib < 32u) {
                continue;
            }
            const uint64_t ram_total_mib = ram_gib * 1024u;
            for (int pct : free_pcts) {
                const uint64_t ram_avail_mib = (ram_total_mib * static_cast<uint64_t>(pct)) / 100u;
                for (const auto& mdl : models) {
                    for (size_t di : draft_indices) {
                        const auto& dr = drafters[di];
                        AutopilotInput in;
                        std::vector<GpuDeviceInfo> gpus = hc.gpus;
                        if (std::string(hc.label) == "linux-uma-StrixHalo") {
                            const uint64_t pool_mib = std::max<uint64_t>(16384u, (ram_gib * 3u / 4u) * 1024u);
                            gpus = {make_gpu(0, 110501u, pool_mib, 1024u)};
                        }
                        in.hw      = make_hw(hc.is_windows, 16u, ram_total_mib, ram_avail_mib, gpus, false, hc.memd_credit_mib);
                        in.model   = mdl.summary;
                        in.drafter = dr.summary;

                        const AutopilotPlan plan = plan_autopilot(in);
                        ++total_cells;

                        const std::string ctx =
                            std::string(hc.label) + " | RAM=" + std::to_string(ram_gib) + "G@" +
                            std::to_string(pct) + "% | " + mdl.label + " | " + dr.label;
                        check_four_invariants(in, plan, ctx);
                    }
                }
            }
        }
    }

    CHECK(total_cells > 6000u);
}

TEST_CASE("WP-H1 Matrix 3: Diverse Base CPUs (4c..64c, hybrid P+E, ARM64), Edge Topologies, --valinor-auto off & JSON") {
    const std::vector<CpuProfile> cpus = {
        {"4c-laptop",        4u},
        {"6c-desktop",       6u},
        {"8c-desktop",       8u},
        {"12c-consumer",    12u},
        {"14c-hybrid-pe",   14u},
        {"16c-consumer",    16u},
        {"20c-hybrid-pe",   20u},
        {"24c-hedt",        24u},
        {"32c-workstation", 32u},
        {"64c-workstation", 64u},
        {"aarch64-8c",       8u},
        {"aarch64-64c",     64u},
        {"aarch64-128c",   128u},
    };

    const auto models   = build_models();
    const auto drafters = build_drafters();
    uint64_t cpu_cells  = 0u;

    for (const auto& cpu : cpus) {
        for (size_t mi : {size_t{2}, size_t{6}, size_t{8}, size_t{11}, size_t{13}}) {
            AutopilotInput in;
            in.hw = make_hw(
                false, cpu.cores, 64u * 1024u, 52u * 1024u,
                {make_gpu(0, 120001u, 16384u, 384u)});
            in.model   = models[mi].summary;
            in.drafter = drafters[2].summary; // 5-layer DFlash2

            const AutopilotPlan plan = plan_autopilot(in);
            ++cpu_cells;
            check_four_invariants(in, plan, std::string(cpu.label) + " | " + models[mi].label);
            CHECK(plan.hardware_signature.size() == 32u);
        }
    }
    CHECK(cpu_cells == 65u);

    // Distinct core counts produce distinct hardware signatures
    {
        const auto hw4  = make_hw(false,  4u, 64u * 1024u, 52u * 1024u, {make_gpu(0, 120001u, 16384u, 384u)});
        const auto hw64 = make_hw(false, 64u, 64u * 1024u, 52u * 1024u, {make_gpu(0, 120001u, 16384u, 384u)});
        CHECK(compute_hardware_signature(hw4) != compute_hardware_signature(hw64));
    }

    // Edge topology 1: Busy GPU (ignore_busy_gpus == false rejects vs true plans accurately)
    for (uint32_t gfx : {110000u, 120001u}) {
        const bool is_win = (gfx == 120001u);
        GpuDeviceInfo busy = make_gpu(0, gfx, is_win ? 16191u : 20480u, 14500u, is_win ? 15100u : 0u);
        AutopilotInput in;
        in.hw      = make_hw(is_win, 16u, 64u * 1024u, 48u * 1024u, {busy});
        in.model   = models[2].summary; // muse-INT4-Q4_K
        in.drafter = drafters[2].summary;

        in.overrides.ignore_busy_gpus = false;
        const auto p_reject = plan_autopilot(in);
        CHECK_FALSE(p_reject.supported);
        CHECK(p_reject.reject_reason.find("busy") != std::string::npos);

        in.overrides.ignore_busy_gpus = true;
        const auto p_ok = plan_autopilot(in);
        REQUIRE(p_ok.supported);
        check_four_invariants(in, p_ok, "ignore_busy_true");
    }

    // Edge topology 2: /dev/dri/renderD* inaccessible -> clear LXC permission error
    {
        AutopilotInput in;
        in.hw    = make_hw(false, 8u, 64u * 1024u, 56u * 1024u, {make_gpu(0, 110000u, 20480u, 256u, 0u, false)});
        in.model = models[2].summary;
        const auto p = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("renderD") != std::string::npos);
        CHECK(p.reject_reason.find("permission") != std::string::npos);
    }

    // Edge topology 3: RDNA 2 gfx103x clean pre-M5 rejection with Valinor Classic hint
    for (uint32_t rdna2_gfx : {100300u, 100301u, 100302u}) {
        AutopilotInput in;
        in.hw    = make_hw(false, 16u, 64u * 1024u, 56u * 1024u, {make_gpu(0, rdna2_gfx, 16384u, 384u)});
        in.model = models[2].summary;
        const auto p = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("RDNA 2") != std::string::npos);
        CHECK(p.reject_reason.find("Valinor Classic") != std::string::npos);
    }

    // Edge topology 4: Virtual --tp-same-gpu on RDNA 3 AND RDNA 4 (verifies gfx12_native_wmma & invariants!)
    for (uint32_t gfx : {110000u, 120001u}) {
        for (int32_t ranks : {2, 4}) {
            AutopilotInput in;
            in.hw = make_hw(false, 16u, 128u * 1024u, 112u * 1024u, {make_gpu(0, gfx, 32768u, 512u)});
            in.model = models[11].summary; // qwen4exp-35B
            in.drafter = drafters[2].summary;
            in.overrides.tp_same_gpu       = true;
            in.overrides.tp_same_gpu_ranks = ranks;
            in.overrides.src_tp            = SettingSource::Cli;
            const auto p = plan_autopilot(in);
            REQUIRE(p.supported);
            CHECK(p.is_same_gpu_tp);
            CHECK(p.world_size == ranks);
            CHECK(p.allreduce_transport == AllReduceTransport::CoherentHost);
            check_four_invariants(in, p, "same-gpu-tp");
        }
    }

    // Edge topology 5: --valinor-auto off across AllVram, DenseHostStream, MoE, and TP=2..4 (Invariant #2!)
    for (size_t mi : {size_t{2}, size_t{6}, size_t{8}, size_t{11}}) {
        for (int32_t ws : {1, 2, 4}) {
            std::vector<GpuDeviceInfo> gpus;
            for (int32_t r = 0; r < ws; ++r) {
                gpus.push_back(make_gpu(r, 120001u, 16384u, 384u));
            }
            AutopilotInput in;
            in.hw                     = make_hw(false, 16u, 128u * 1024u, 112u * 1024u, gpus);
            in.model                  = models[mi].summary;
            in.drafter                = drafters[2].summary;
            in.overrides.auto_enabled = false;
            in.overrides.tp_world_size = ws;
            in.overrides.src_tp       = SettingSource::Cli;
            if (mi == 2u && ws == 1) {
                in.overrides.dense_host_stream     = true;
                in.overrides.host_embed            = true;
                in.overrides.overflow_ffn_layers   = 4u;
                in.overrides.src_dense_host_stream = SettingSource::Cli;
            }
            const auto p = plan_autopilot(in);
            REQUIRE(p.supported);
            CHECK(p.autopilot_disabled);
            CHECK_FALSE(p.active);
            check_four_invariants(in, p, "valinor-auto-off");

            // Verify JSON formatting matches exact breakdown fields
            const auto j = nlohmann::json::parse(format_autopilot_plan_json(p));
            CHECK(j.at("planned_total_vram_mib").get<uint64_t>() == p.planned_total_vram_mib);
            CHECK(j.at("planned_static_weights_mib").get<uint64_t>() == p.planned_static_weights_mib);
            CHECK(j.at("planned_state_kv_mib").get<uint64_t>() == p.planned_state_kv_mib);
            CHECK(j.at("planned_scratch_mib").get<uint64_t>() == p.planned_scratch_mib);
            CHECK(j.at("planned_dynamic_pool_mib").get<uint64_t>() == p.planned_dynamic_pool_mib);
            CHECK(j.at("planned_vision_extra_mib").get<uint64_t>() == p.planned_vision_extra_mib);
        }
    }
}

TEST_CASE("WP-H1 Matrix 4: Regression Guards for Tight-RAM DenseHostStream, Tight-VRAM ALL_VRAM, Per-Rank Post-Sizing & UMA Floor") {
    const auto models   = build_models();
    const auto drafters = build_drafters();

    // 1. DenseHostStream host RAM exhaustion fallback to ALL_VRAM when model fits in VRAM without streaming:
    //    16G GPU (16000 MiB free), muse-IQ3_S (14336 MiB), 5-layer DFlash2, avail RAM = 8192 MiB with explicit
    //    margin = 7680 MiB -> DenseHostStream cannot pin embed+FFN in remaining 512 MiB host RAM -> falls back to ALL_VRAM!
    {
        AutopilotInput in;
        in.hw = make_hw(false, 8u, 16u * 1024u, 8192u, {make_gpu(0, 120001u, 16384u, 384u)});
        in.model = models[1].summary;   // muse-IQ3_S (14336 MiB)
        in.drafter = drafters[2].summary; // dflash2-5L
        in.overrides.arena_margin_mib = 7680;
        in.overrides.src_margin       = SettingSource::Cli;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.host_arena_mode == HostArenaMode::AllVram);
        CHECK(p.planned_total_vram_mib <= p.planned_vram_budget_mib);
        CHECK_FALSE(p.warnings.empty());
    }

    // 2. DenseHostStream step-down succeeds for muse-BF16-60G on 15,100 MiB, while a model whose
    //    non-FFN + 2-slot FFN staging exceeds budget even at minimal ctx/ubatch is rejected cleanly!
    {
        AutopilotInput in;
        in.hw = make_hw(true, 16u, 128u * 1024u, 112u * 1024u, {make_gpu(0, 120001u, 16191u, 640u, 15100u)});
        in.model = models[5].summary; // muse-BF16-60G (12.8G non-FFN) fits after ctx/ubatch step-down!
        const auto p_step = plan_autopilot(in);
        REQUIRE(p_step.supported);
        CHECK(p_step.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(p_step.planned_total_vram_mib <= 15100u);
        check_four_invariants(in, p_step, "dense-host-stream-bf16-stepdown");

        // Now increase non-FFN to 13,800 MiB (passes coarse free-VRAM guard, but 13,800 + 1,774 staging > 15,100!)
        in.model.dense_bytes        = 62440ULL * kMiB;
        in.model.total_tensor_bytes = in.model.dense_bytes;
        const auto p_oom = plan_autopilot(in);
        CHECK_FALSE(p_oom.supported);
        CHECK(p_oom.reject_reason.find("OOM guard") != std::string::npos);
        CHECK(p_oom.reject_reason.find("FFN layers") != std::string::npos);
    }

    // 3. ALL_VRAM tight-VRAM rejection (low RAM < 8 GiB disables DenseHostStream; model passes coarse OOM guard
    //    at +192+kv, then exact ALL_VRAM scratch+kv even at ctx=2048, ubatch=256 exceeds DXGI budget)
    {
        AutopilotInput in;
        in.hw = make_hw(true, 8u, 16u * 1024u, 4096u, {make_gpu(0, 120001u, 16191u, 640u, 15100u)});
        in.model = models[2].summary; // muse-INT4-Q4_K
        in.model.dense_bytes        = 14750ULL * kMiB; // Coarse 14750+192+140=15082<=15100; exact with parallel=8 > 15100!
        in.model.total_tensor_bytes = in.model.dense_bytes;
        in.overrides.parallel_slots = 8;
        in.overrides.src_parallel   = SettingSource::Cli;
        const auto p = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("OOM guard") != std::string::npos);
    }

    // 4. Post-sizing per-rank VRAM guard for MoE:
    //    4a. 8 GiB GPU + MoE (5100 MiB dense) + huge 2.6 GiB drafter -> post-sizing guard cleanly disables drafter!
    {
        AutopilotInput in;
        in.hw = make_hw(false, 16u, 64u * 1024u, 56u * 1024u, {make_gpu(0, 120000u, 8192u, 256u)});
        in.model = models[9].summary; // nemochonk-IQ3 (5200 MiB dense)
        in.model.dense_bytes = 5100ULL * kMiB;
        GgufModelSummary big_draft;
        big_draft.architecture       = "dflash";
        big_draft.draft_kind         = DraftKind::DFlash2;
        big_draft.block_count        = 5u;
        big_draft.total_tensor_bytes = 2800ULL * kMiB;
        in.drafter = big_draft;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.draft_kind == DraftKind::None);
        CHECK(p.draft_n_max == 0);
        CHECK(p.planned_total_vram_mib <= p.planned_vram_budget_mib);
        check_four_invariants(in, p, "moe-post-sizing-drafter-disable");
    }

    //    4b. 8 GiB GPU + MoE (5300 MiB dense) + high parallel slots (24) -> post-sizing ubatch/ctx step-down
    //        and if still impossible, clean OOM rejection!
    {
        AutopilotInput in;
        in.hw = make_hw(false, 16u, 64u * 1024u, 56u * 1024u, {make_gpu(0, 120000u, 8192u, 256u)});
        in.model = models[13].summary; // hy_v4_flash
        in.model.dense_bytes = 5300ULL * kMiB; // 5300 + 2560 = 7860 <= 7936 passes coarse guard
        in.overrides.parallel_slots = 32; // 80 * 32 = 2560 MiB state alone -> total > 7936 even after step-down!
        in.overrides.src_parallel   = SettingSource::Cli;
        const auto p = plan_autopilot(in);
        CHECK_FALSE(p.supported);
        CHECK(p.reject_reason.find("OOM guard") != std::string::npos);

        // With moderate parallel_slots = 24 (1920 MiB state), stepping down ubatch/ctx makes it fit cleanly!
        in.overrides.parallel_slots = 24;
        const auto p_fit = plan_autopilot(in);
        check_four_invariants(in, p_fit, "moe-post-sizing-stepdown");
    }

    // 5. Strix Halo 32 GiB under ultra-tight free RAM (6 GiB free < 12 GiB) -> arena_margin_mib <= avail_ram_mib
    {
        AutopilotInput in;
        in.hw    = make_hw(false, 16u, 32u * 1024u, 6u * 1024u, {make_gpu(0, 110501u, 24576u, 1024u)});
        in.model = models[11].summary; // qwen4exp-35B
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.is_unified_apu);
        CHECK(p.arena_margin_mib <= 6144);
        check_four_invariants(in, p, "strix-halo-32g-tight-ram");
    }

    // 6. F-AUTO-04 Cross-Layer Runtime Allocation Parity Guard:
    //    Independently verify plan_autopilot() against MuseGlimmerRunner/DFlash2Drafter/TpWorld
    //    runtime formulas (2x SWA ring, 5x tap_bufs_f16, TP P2P scratch + inboxes, Rank-0 codebooks,
    //    and ROCm/WDDM runtime overhead) so planned_total_vram_mib can NEVER drift silently from hardware!
    {
        const auto muse = models[2].summary; // muse-INT4-Q4_K (14,947 MiB, 52L, H=6656, FFN=19968)
        GgufModelSummary real_dflash = drafters[2].summary.value();
        real_dflash.total_tensor_bytes      = 1788ULL * kMiB;
        real_dflash.selector_codebook_bytes = 200ULL * kMiB;
        real_dflash.dflash_fc_bytes         = 119ULL * kMiB;

        // 6a. Linux 2x RX 7900 XT (ALL_VRAM TP=2, 262k F16, ub=4096):
        //     Independent runtime tally:
        //       Static    = (14947 - 722) * 0.5 + 722 = 7,834.5 MiB
        //       KV        = (13 * 16420 + 39 * 772) * 8 KiB = 1,902.9 MiB (EXACT 17,192 blocks)
        //       Scratch   = Arena (~800) + TP P2P/inboxes (~325) + Rank-0 codebooks (200) + ROCm (~340) = ~1,665 MiB
        //       DynPool   = (1588 + 62) / 2 + 4 = 829 MiB
        //       Total     = ~12,232 MiB vs live CT 121 2x actual 12,299 MiB (+0.55% drift!)
        AutopilotInput in_2x;
        in_2x.hw      = make_hw(false, 16u, 128u * 1024u, 100u * 1024u, {
            make_gpu(0, 110000u, 20464u, 29u),
            make_gpu(1, 110000u, 20464u, 29u),
        });
        in_2x.model   = muse;
        in_2x.drafter = real_dflash;
        const auto p2x = plan_autopilot(in_2x);
        REQUIRE(p2x.supported);
        check_four_invariants(in_2x, p2x, "f-auto-04-ct121-2x-parity");
        const uint64_t expected_kv_2x_mib =
            static_cast<uint64_t>(std::llround(((13.0 * 16420.0 + 39.0 * 772.0) * 8192.0) / kBytesPerMibD));
        CHECK(std::abs(static_cast<int64_t>(p2x.planned_state_kv_mib) - static_cast<int64_t>(expected_kv_2x_mib)) <= 4);
        CHECK(p2x.planned_total_vram_mib >= 12050u);
        CHECK(p2x.planned_total_vram_mib <= 12500u);

        // 6b. Windows 1x RX 9070 XT (16,191 total / 15,419 budget, K=6 DenseHostStream):
        //     Independent runtime tally: Static (~12,942) + KV (~245) + ArenaScratch (~254) +
        //     WinDriver (~350) + DynPool (~1,534) = ~15,325 MiB vs live 15,339 MiB (+0.09% drift!)
        AutopilotInput in_win;
        in_win.hw      = make_hw(true, 16u, 64u * 1024u, 48u * 1024u, {
            make_gpu(0, 120001u, 16191u, 2u, 15419u),
        });
        in_win.model   = muse;
        in_win.drafter = real_dflash;
        const auto pwin = plan_autopilot(in_win);
        REQUIRE(pwin.supported);
        check_four_invariants(in_win, pwin, "f-auto-04-win-9070xt-parity");
        CHECK(pwin.host_stream_ffn_layers == 6u);
        CHECK(pwin.planned_total_vram_mib >= 15200u);
        CHECK(pwin.planned_total_vram_mib <= 15419u);

        // 6c. Vision headroom on ALL_VRAM (Ora-2.5bpw on 16 GiB RX 9070 XT) MUST include taps + Win driver (~350 MiB)
        //     so main.cpp's rank0_headroom_bytes never inherits ~493 MiB of phantom headroom!
        AutopilotInput in_vis = in_win;
        in_vis.model                  = models[0].summary; // muse-Ora-2.5bpw (12,288 MiB)
        in_vis.overrides.has_mmproj   = true;
        in_vis.overrides.mmproj_bytes = 1200ULL * kMiB;
        in_vis.overrides.mmproj_lazy_gpu = false;
        in_vis.overrides.src_mmproj_lazy = SettingSource::Cli;
        const auto pvis = plan_autopilot(in_vis);
        REQUIRE(pvis.supported);
        check_four_invariants(in_vis, pvis, "f-auto-04-vision-no-phantom-headroom");
        // Scratch on ALL_VRAM with 5-layer DFlash2 MUST include both taps and Windows runtime overhead!
        if (pvis.host_arena_mode == HostArenaMode::AllVram && pvis.draft_kind != DraftKind::None) {
            CHECK(pvis.planned_scratch_mib >= 600u);
        }
    }
}

TEST_CASE("WP 2.2B Nemotron-H / Cascade-3 Autopilot Matrix: Win11 16 GiB Overflow, Linux 20 GiB ALL_VRAM, 2x TP & Rescue") {
    auto make_c3 = [](uint64_t dense_mib, uint64_t moe_mib, uint64_t emb_mib, GgufQuantType q, uint64_t hash) {
        GgufModelSummary m{};
        m.architecture                     = "nemotron_h_moe";
        m.block_count                      = 52u;
        m.n_attn_layers                    = 6u;
        m.n_moe_layers                     = 23u;
        m.n_mamba_layers                   = 23u;
        m.embedding_length                 = 2688u;
        m.feed_forward_length              = 3712u;
        m.expert_feed_forward_length       = 1856u;
        m.expert_shared_feed_forward_length = 3712u;
        m.head_count                       = 32u;
        m.head_count_kv                    = 2u;
        m.key_length                       = 128u;
        m.value_length                     = 128u;
        m.vocab_size                       = 131072u;
        m.expert_count                     = 128u;
        m.expert_used_count                = 6u;
        m.ssm_conv_kernel                  = 4u;
        m.ssm_state_size                   = 128u;
        m.ssm_group_count                  = 8u;
        m.ssm_inner_size                   = 4096u;
        m.ssm_time_step_rank               = 64u;
        m.context_length                   = 262144u;
        m.dense_bytes                      = dense_mib * kMiB;
        m.embed_bytes                      = emb_mib * kMiB;
        m.moe_expert_bytes                 = moe_mib * kMiB;
        m.total_tensor_bytes               = m.dense_bytes + m.moe_expert_bytes;
        m.dominant_weight_quant            = q;
        m.header_hash                      = hash;
        return m;
    };

    const GgufModelSummary c3_q3_m    = make_c3(3053u, 13189u, 357u, GgufQuantType::Q3_K,   0xC301ULL);
    const GgufModelSummary c3_iq4_nl  = make_c3(2257u, 15758u, 295u, GgufQuantType::IQ4_NL, 0xC302ULL);
    const GgufModelSummary c3_q4_k_m  = make_c3(4219u, 17509u, 672u, GgufQuantType::Q4_K,   0xC303ULL);
    const GgufModelSummary c3_q8_0    = make_c3(6000u, 28000u, 960u, GgufQuantType::Q8_0,   0xC304ULL);

    GgufModelSummary c3_dflash{};
    c3_dflash.architecture            = "dflash";
    c3_dflash.draft_kind              = DraftKind::DSpine; // causal=true DFlash2
    c3_dflash.block_count             = 5u;
    c3_dflash.embedding_length        = 2688u;
    c3_dflash.total_tensor_bytes      = 284ULL * kMiB;
    c3_dflash.selector_codebook_bytes = 36ULL * kMiB;
    c3_dflash.dflash_fc_bytes         = 19ULL * kMiB;
    c3_dflash.header_hash             = 0xC3DFULL;

    // 1. Windows 11 16 GiB RX 9070 XT (15,419 MiB DXGI budget, 64 GiB RAM):
    //    All 3 real Cascade-3 quants (Q3_M, IQ4_NL_M, Q4_K_M) +/- DFlash2-Q4_0 fit with 0.000 MiB WDDM spill
    //    and non-zero VRAM resident MoE expert budget!
    for (const auto& [label, model] : std::vector<std::pair<const char*, GgufModelSummary>>{
             {"Q3_M", c3_q3_m}, {"IQ4_NL_M", c3_iq4_nl}, {"Q4_K_M", c3_q4_k_m}}) {
        for (bool with_draft : {false, true}) {
            AutopilotInput in{};
            in.hw = make_hw(true, 16u, 64u * 1024u, 48u * 1024u, {
                make_gpu(0, 120001u, 16191u, 2u, 15419u),
            });
            in.model = model;
            if (with_draft) in.drafter = c3_dflash;

            const auto p = plan_autopilot(in);
            REQUIRE(p.supported);
            check_four_invariants(in, p, std::string("win16-c3-") + label + (with_draft ? "-dflash" : ""));
            CHECK(p.planned_total_vram_mib <= 15419u);
            CHECK(p.moe_vram_expert_budget_mib > 0u);
            CHECK(p.planned_total_vram_mib <= p.planned_vram_budget_mib);

            const auto json_str = format_autopilot_plan_json(p);
            const auto j = nlohmann::json::parse(json_str);
            CHECK(j.contains("moe_vram_expert_budget_mib"));
            CHECK(j["moe_vram_expert_budget_mib"].get<uint64_t>() == p.moe_vram_expert_budget_mib);
            const auto txt = format_autopilot_plan_text(p);
            CHECK(txt.find("moe_vram_expert") != std::string::npos);
        }
    }

    // 2. Linux 1x 20 GiB RX 7900 XT (ALL_VRAM on Q3_M & IQ4_NL_M!)
    {
        for (const auto& [label, model] : std::vector<std::pair<const char*, GgufModelSummary>>{
                 {"Q3_M", c3_q3_m}, {"IQ4_NL_M", c3_iq4_nl}}) {
            AutopilotInput in{};
            in.hw = make_hw(false, 16u, 128u * 1024u, 100u * 1024u, {
                make_gpu(0, 110000u, 20464u, 29u),
            });
            in.model   = model;
            in.drafter = c3_dflash;
            const auto p = plan_autopilot(in);
            REQUIRE(p.supported);
            check_four_invariants(in, p, std::string("lin20-1x-c3-") + label);
            CHECK(p.host_arena_mode == HostArenaMode::AllVram);
            CHECK(p.moe_vram_expert_budget_mib > 0u);
        }
    }

    // 3. Linux 2x 20 GiB RX 7900 XT TP=2: 100% ALL_VRAM on Q3_M, IQ4_NL_M, Q4_K_M, AND Q8_0!
    {
        for (const auto& [label, model, expect_all_vram] : std::vector<std::tuple<const char*, GgufModelSummary, bool>>{
                 {"Q3_M", c3_q3_m, true},
                 {"IQ4_NL_M", c3_iq4_nl, true},
                 {"Q4_K_M", c3_q4_k_m, true},
                 {"Q8_0", c3_q8_0, true}}) {
            AutopilotInput in{};
            in.hw = make_hw(false, 16u, 128u * 1024u, 100u * 1024u, {
                make_gpu(0, 110000u, 20464u, 29u),
                make_gpu(1, 110000u, 20464u, 29u),
            });
            in.model   = model;
            in.drafter = c3_dflash;
            const auto p = plan_autopilot(in);
            REQUIRE(p.supported);
            CHECK(p.world_size == 2);
            check_four_invariants(in, p, std::string("lin20-2x-c3-") + label);
            if (expect_all_vram) {
                CHECK(p.host_arena_mode == HostArenaMode::AllVram);
            }
            CHECK(p.moe_vram_expert_budget_mib > 0u);
        }
    }

    // 4. Tight 8 GiB GPU + Cascade-3 Q4_K_M / high dense footprint -> exercises host_embed rescue & fallback step-down!
    {
        AutopilotInput in{};
        in.hw = make_hw(true, 16u, 64u * 1024u, 48u * 1024u, {
            make_gpu(0, 120000u, 8192u, 256u, 7400u),
        });
        in.model   = make_c3(4700u, 14000u, 1200u, GgufQuantType::Q4_K, 0xC309ULL);
        in.drafter = c3_dflash;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        check_four_invariants(in, p, "win8g-c3-host-embed-rescue");
        CHECK(p.planned_total_vram_mib <= 7400u);
    }

    // 5. Strix Halo 64 GiB UMA + Cascade-3 IQ4_NL_M + DFlash2
    {
        AutopilotInput in{};
        in.hw = make_hw(false, 16u, 64u * 1024u, 52u * 1024u, {
            make_gpu(0, 110501u, 49152u, 512u),
        });
        in.model   = c3_iq4_nl;
        in.drafter = c3_dflash;
        const auto p = plan_autopilot(in);
        REQUIRE(p.supported);
        CHECK(p.is_unified_apu);
        check_four_invariants(in, p, "strix-halo-64g-c3");
    }

    // 6. Sparse-metadata nemotron_h_moe defaults (block_count/n_attn/n_mamba/ssm/head fields zero) +
    //    explicit --host-embed override + ultra-tight VRAM auto-host-embed rescue & zero-budget fallback.
    {
        GgufModelSummary minimal_c3{};
        minimal_c3.architecture     = "nemotron_h_moe";
        minimal_c3.expert_count     = 128u;
        minimal_c3.dense_bytes      = 3200ULL * kMiB;
        minimal_c3.embed_bytes      = 400ULL * kMiB;
        minimal_c3.moe_expert_bytes = 14000ULL * kMiB;
        minimal_c3.total_tensor_bytes = minimal_c3.dense_bytes + minimal_c3.moe_expert_bytes;
        minimal_c3.dominant_weight_quant = GgufQuantType::IQ4_NL;
        minimal_c3.header_hash      = 0xC310ULL;

        AutopilotInput in{};
        in.hw = make_hw(false, 16u, 64u * 1024u, 48u * 1024u, {
            make_gpu(0, 120000u, 16384u, 256u, 15000u),
        });
        in.model = minimal_c3;
        in.overrides.host_embed     = true;
        in.overrides.src_host_embed = SettingSource::Cli;
        in.overrides.parallel_slots = 4;
        in.overrides.src_parallel   = SettingSource::Cli;
        in.overrides.kv_host_sparse = true;
        in.overrides.src_host_sparse = SettingSource::Cli;
        const auto p_min = plan_autopilot(in);
        REQUIRE(p_min.supported);
        CHECK(p_min.host_embed);
        CHECK(p_min.moe_vram_expert_budget_mib > 0u);
        check_four_invariants(in, p_min, "lin16g-c3-minimal-defaults");

        // Auto host_embed rescue on tight 8 GiB VRAM when dense+KV+scratch+safety > cap_0
        AutopilotInput in_tight{};
        in_tight.hw = make_hw(true, 16u, 64u * 1024u, 48u * 1024u, {
            make_gpu(0, 120000u, 8192u, 256u, 7400u),
        });
        in_tight.model   = make_c3(4700u, 14000u, 1500u, GgufQuantType::Q4_K, 0xC311ULL);
        in_tight.drafter = c3_dflash;
        in_tight.overrides.n_ctx          = 262144;
        in_tight.overrides.src_ctx        = SettingSource::Cli;
        in_tight.overrides.parallel_slots = 14;
        in_tight.overrides.src_parallel   = SettingSource::Cli;
        const auto p_tight = plan_autopilot(in_tight);
        REQUIRE(p_tight.supported);
        CHECK(p_tight.host_embed);
        CHECK(p_tight.planned_total_vram_mib <= 7400u);

        // User forbids host_embed on ultra-tight 8 GiB -> budget gracefully clamps to 0 MiB VRAM experts
        in_tight.overrides.host_embed     = false;
        in_tight.overrides.src_host_embed = SettingSource::Cli;
        const auto p_zero = plan_autopilot(in_tight);
        CHECK(p_zero.moe_vram_expert_budget_mib == 0u);
    }
}

TEST_CASE("WP 2.3C: LoRA VRAM accounting in Autopilot (0-LoRA parity, MoE shrink, tight dense offload & OOM)") {
    const auto models = build_models();
    const auto find_model = [&](std::string_view lbl) -> const GgufModelSummary& {
        for (const auto& m : models) {
            if (m.label == lbl) return m.summary;
        }
        FAIL("Missing test model: " << lbl);
        return models.front().summary;
    };

    GgufModelSummary muse_dflash{};
    muse_dflash.architecture       = "dflash";
    muse_dflash.draft_kind         = DraftKind::DFlash2;
    muse_dflash.block_count        = 5u;
    muse_dflash.total_tensor_bytes = 1925ULL * kMiB;
    muse_dflash.dflash_fc_bytes    = 443ULL * kMiB;

    GgufModelSummary c3_dflash{};
    c3_dflash.architecture       = "dflash";
    c3_dflash.draft_kind         = DraftKind::DFlash2;
    c3_dflash.block_count        = 5u;
    c3_dflash.total_tensor_bytes = 550ULL * kMiB;
    c3_dflash.dflash_fc_bytes    = 19ULL * kMiB;

    // 1. Zero-LoRA parity & JSON/text schema verification
    {
        AutopilotInput in{};
        in.hw = make_hw(true, 16u, 64u * 1024u, 48u * 1024u, {
            make_gpu(0, 120001u, 16191u, 640u, 15100u),
        });
        in.model              = find_model("llama-8B");
        in.lora_weights_bytes = 0u;
        const auto p0 = plan_autopilot(in);
        REQUIRE(p0.supported);
        CHECK(p0.planned_lora_mib == 0u);
        const auto j0 = nlohmann::json::parse(format_autopilot_plan_json(p0));
        CHECK(j0.at("planned_lora_mib").get<uint64_t>() == 0u);
        CHECK(j0.at("vram_fits").get<bool>());
        CHECK(format_autopilot_plan_text(p0).find("LoRA=0 MiB") != std::string::npos);

        // Add 512 MiB LoRA -> planned_lora_mib == 512 and total increases by 512 MiB on ample-headroom 8B model
        in.lora_weights_bytes = 512ULL * kMiB;
        const auto p_lora = plan_autopilot(in);
        REQUIRE(p_lora.supported);
        CHECK(p_lora.planned_lora_mib == 512u);
        CHECK(p_lora.planned_total_vram_mib == p0.planned_total_vram_mib + 512u);
        CHECK(p_lora.planned_total_vram_mib <= p_lora.planned_vram_budget_mib);
        const auto jl = nlohmann::json::parse(format_autopilot_plan_json(p_lora));
        CHECK(jl.at("planned_lora_mib").get<uint64_t>() == 512u);
        CHECK(jl.at("planned_total_vram_mib").get<uint64_t>() == p_lora.planned_total_vram_mib);
        CHECK(format_autopilot_plan_text(p_lora).find("LoRA=512 MiB") != std::string::npos);

        // --valinor-auto off also records planned_lora_mib cleanly
        in.overrides.auto_enabled = false;
        const auto p_manual = plan_autopilot(in);
        REQUIRE(p_manual.supported);
        CHECK(p_manual.autopilot_disabled);
        CHECK(p_manual.planned_lora_mib == 512u);
        CHECK(p_manual.planned_total_vram_mib ==
              p_manual.planned_static_weights_mib + p_manual.planned_state_kv_mib +
              p_manual.planned_scratch_mib + p_manual.planned_dynamic_pool_mib +
              p_manual.planned_vision_extra_mib + p_manual.planned_lora_mib);
    }

    // 2. MoE (nemotron_h_moe on Win11 16 GiB RX 9070 XT): 512 MiB LoRA shrinks resident expert budget cleanly
    {
        AutopilotInput in{};
        in.hw = make_hw(true, 16u, 64u * 1024u, 48u * 1024u, {
            make_gpu(0, 120001u, 16191u, 640u, 15100u),
        });
        in.model   = find_model("nemotron-30B-MoE");
        in.drafter = c3_dflash;

        const auto p_base = plan_autopilot(in);
        REQUIRE(p_base.supported);
        CHECK(p_base.planned_lora_mib == 0u);
        REQUIRE(p_base.moe_vram_expert_budget_mib > 1024u);

        in.lora_weights_bytes = 512ULL * kMiB;
        const auto p_lora = plan_autopilot(in);
        REQUIRE(p_lora.supported);
        CHECK(p_lora.planned_lora_mib == 512u);
        CHECK(p_lora.moe_vram_expert_budget_mib < p_base.moe_vram_expert_budget_mib);
        CHECK(p_base.moe_vram_expert_budget_mib - p_lora.moe_vram_expert_budget_mib >= 480u);
        CHECK(p_lora.planned_total_vram_mib <= p_lora.planned_vram_budget_mib);
        check_four_invariants(in, p_lora, "win16g-c3-lora-512m");
    }

    // 3. Tight 16 GiB Dense (Muse-Glimmer 30B Q4_K + DFlash2 on RX 9070 XT):
    //    512 MiB LoRA increases host_stream_ffn_layers cleanly instead of OOMing!
    {
        AutopilotInput in{};
        in.hw = make_hw(true, 16u, 64u * 1024u, 48u * 1024u, {
            make_gpu(0, 120001u, 16191u, 640u, 15100u),
        });
        in.model   = find_model("muse-INT4-Q4_K");
        in.drafter = muse_dflash;

        const auto p_base = plan_autopilot(in);
        REQUIRE(p_base.supported);
        CHECK(p_base.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(p_base.planned_lora_mib == 0u);

        in.lora_weights_bytes = 512ULL * kMiB;
        const auto p_lora = plan_autopilot(in);
        REQUIRE(p_lora.supported);
        CHECK(p_lora.host_arena_mode == HostArenaMode::DenseHostStream);
        CHECK(p_lora.planned_lora_mib == 512u);
        CHECK(p_lora.host_stream_ffn_layers > p_base.host_stream_ffn_layers);
        CHECK(p_lora.planned_total_vram_mib <= p_lora.planned_vram_budget_mib);
        CHECK(p_lora.planned_total_vram_mib ==
              p_lora.planned_static_weights_mib + p_lora.planned_state_kv_mib +
              p_lora.planned_scratch_mib + p_lora.planned_dynamic_pool_mib +
              p_lora.planned_vision_extra_mib + p_lora.planned_lora_mib);
        check_four_invariants(in, p_lora, "win16g-muse-lora-512m");
    }

    // 4. Tight 16 GiB Dense with --no-dense-host-stream: LoRA pushes over budget -> vram_fits=false / OOM guard
    {
        AutopilotInput in{};
        in.hw = make_hw(true, 16u, 64u * 1024u, 48u * 1024u, {
            make_gpu(0, 120001u, 16191u, 640u, 15100u),
        });
        in.model = find_model("muse-Ora-2.5bpw");
        in.overrides.dense_host_stream     = false;
        in.overrides.src_dense_host_stream = SettingSource::Cli;
        in.overrides.n_ctx                 = 16384;
        in.overrides.src_ctx               = SettingSource::Cli;

        const auto p_base = plan_autopilot(in);
        REQUIRE(p_base.supported);
        const auto j_base = nlohmann::json::parse(format_autopilot_plan_json(p_base));
        CHECK(j_base.at("vram_fits").get<bool>());

        in.lora_weights_bytes = 2560ULL * kMiB;
        const auto p_over = plan_autopilot(in);
        const auto j_over = nlohmann::json::parse(format_autopilot_plan_json(p_over));
        CHECK(j_over.at("planned_lora_mib").get<uint64_t>() == 2560u);
        CHECK_FALSE(j_over.at("vram_fits").get<bool>());

        // Massive LoRA triggers clean OOM guard with LoRA= diagnostics
        in.lora_weights_bytes = 14000ULL * kMiB;
        const auto p_oom = plan_autopilot(in);
        CHECK_FALSE(p_oom.supported);
        CHECK(p_oom.reject_reason.find("LoRA=14000") != std::string::npos);
    }

    // 5. Dual-GPU TP=2 (2x RX 7900 XT): LoRA is replicated per rank and accounted in planned_total_vram_mib
    {
        AutopilotInput in{};
        in.hw = make_hw(false, 16u, 128u * 1024u, 96u * 1024u, {
            make_gpu(0, 110000u, 20480u, 384u),
            make_gpu(1, 110000u, 20480u, 384u),
        });
        in.model              = find_model("muse-INT4-Q4_K");
        in.drafter            = muse_dflash;
        in.lora_weights_bytes = 512ULL * kMiB;
        const auto p_tp = plan_autopilot(in);
        REQUIRE(p_tp.supported);
        CHECK(p_tp.world_size == 2);
        CHECK(p_tp.planned_lora_mib == 512u);
        CHECK(p_tp.planned_total_vram_mib <= p_tp.planned_vram_budget_mib);
        check_four_invariants(in, p_tp, "lin20-2x-muse-lora-512m");
    }

    // 6. Quant parity sweep for LoRA accounting across compact/native quant families on nemotron_h_moe
    {
        for (GgufQuantType qt : {GgufQuantType::Q2_0, GgufQuantType::Q4_0, GgufQuantType::Q4_1,
                                 GgufQuantType::MXFP4, GgufQuantType::NVFP4, GgufQuantType::BF16,
                                 GgufQuantType::F16, GgufQuantType::FP8}) {
            AutopilotInput in{};
            in.hw = make_hw(false, 16u, 128u * 1024u, 96u * 1024u, {
                make_gpu(0, 110000u, 20480u, 128u),
                make_gpu(1, 110000u, 20480u, 128u),
            });
            in.model                       = find_model("nemotron-30B-MoE");
            in.model.dominant_weight_quant = qt;
            in.lora_weights_bytes          = 512ULL * kMiB;
            const auto p_q = plan_autopilot(in);
            REQUIRE(p_q.supported);
            CHECK(p_q.planned_lora_mib == 512u);
            CHECK(p_q.planned_total_vram_mib <= p_q.planned_vram_budget_mib);
            check_four_invariants(in, p_q, "lin20-2x-c3-lora-quant-parity");
        }
    }

    // 7. Tight 16 GiB dense + LoRA with explicit --ubatch-size / --batch-size overrides during step-down
    {
        for (bool use_ubatch : {true, false}) {
            AutopilotInput in{};
            in.hw = make_hw(true, 16u, 24u * 1024u, 14u * 1024u, {
                make_gpu(0, 120001u, 16191u, 640u, 15100u),
            });
            in.model              = find_model("muse-INT4-Q4_K");
            in.drafter            = muse_dflash;
            in.lora_weights_bytes = 512ULL * kMiB;
            if (use_ubatch) {
                in.overrides.n_ubatch   = 512;
                in.overrides.src_ubatch = SettingSource::Cli;
            } else {
                in.overrides.n_batch    = 512;
                in.overrides.src_batch  = SettingSource::Cli;
            }
            const auto p_ov = plan_autopilot(in);
            REQUIRE(p_ov.supported);
            CHECK(p_ov.planned_lora_mib == 512u);
            CHECK(p_ov.planned_total_vram_mib <= p_ov.planned_vram_budget_mib);
        }
    }
}

TEST_CASE("CAT3-R5-H1, CAT3-R5-M1 & CAT3-R5-L2: Mixed-VRAM TP=2 nemotron_h_moe, Override Diagnostics & Linux Driver Overhead") {
    auto make_c3 = [](uint64_t dense_mib, uint64_t moe_mib, uint64_t emb_mib, GgufQuantType q, uint64_t hash) {
        GgufModelSummary m{};
        m.architecture                      = "nemotron_h_moe";
        m.block_count                       = 52u;
        m.n_attn_layers                     = 6u;
        m.n_moe_layers                      = 23u;
        m.n_mamba_layers                    = 23u;
        m.embedding_length                  = 2688u;
        m.feed_forward_length               = 3712u;
        m.expert_feed_forward_length        = 1856u;
        m.expert_shared_feed_forward_length = 3712u;
        m.head_count                        = 32u;
        m.head_count_kv                     = 2u;
        m.key_length                        = 128u;
        m.value_length                      = 128u;
        m.vocab_size                        = 131072u;
        m.expert_count                      = 128u;
        m.expert_used_count                 = 6u;
        m.ssm_conv_kernel                   = 4u;
        m.ssm_state_size                    = 128u;
        m.ssm_group_count                   = 8u;
        m.ssm_inner_size                    = 4096u;
        m.ssm_time_step_rank                = 64u;
        m.context_length                    = 262144u;
        m.dense_bytes                       = dense_mib * kMiB;
        m.embed_bytes                       = emb_mib * kMiB;
        m.moe_expert_bytes                  = moe_mib * kMiB;
        m.total_tensor_bytes                = m.dense_bytes + m.moe_expert_bytes;
        m.dominant_weight_quant             = q;
        m.header_hash                       = hash;
        return m;
    };

    const GgufModelSummary c3_iq4_nl = make_c3(2257u, 15758u,  295u, GgufQuantType::IQ4_NL, 0xCA01ULL);
    const GgufModelSummary c3_q8_0   = make_c3(6000u, 30000u,  960u, GgufQuantType::Q8_0,   0xCA02ULL);
    const GgufModelSummary c3_bf16   = make_c3(12000u, 56000u, 1920u, GgufQuantType::BF16,  0xCA03ULL);

    GgufModelSummary c3_dflash{};
    c3_dflash.architecture            = "dflash";
    c3_dflash.draft_kind              = DraftKind::DSpine;
    c3_dflash.block_count             = 5u;
    c3_dflash.embedding_length        = 2688u;
    c3_dflash.total_tensor_bytes      = 284ULL * kMiB;
    c3_dflash.selector_codebook_bytes = 36ULL * kMiB;
    c3_dflash.dflash_fc_bytes         = 19ULL * kMiB;
    c3_dflash.header_hash             = 0xCADFULL;

    // Independent runtime Rank-1 VRAM estimator matching nemotron_h_moe.cpp:
    //   - Uniform Mamba-2 / Attention / shared-expert dense sharding (1/world_size, NOT scaled down by shard_weight)
    //   - Uniform compute_moe_tp_shards() split: Rank 1 gets 896/1856 = 48.276% of expert_ffn (NOT expert_pct!)
    //   - Identical scalar moe_vram_expert_budget_mib applied verbatim to Rank 1 when host_arena_mode != AllVram!
    auto independent_rank1_runtime_vram_mib = [](const AutopilotPlan& p, const GgufModelSummary& m) -> double {
        const double dense_mib = static_cast<double>(m.dense_bytes) / kBytesPerMibD;
        const double emb_mib   = static_cast<double>(m.embed_bytes) / kBytesPerMibD;
        const double moe_mib   = static_cast<double>(m.moe_expert_bytes) / kBytesPerMibD;
        const double res_dense = p.host_embed ? std::max(0.0, dense_mib - emb_mib) : dense_mib;
        const double repl_emb  = !p.host_embed ? std::min(res_dense, emb_mib) : 0.0;
        const double rank1_dense = ((res_dense - repl_emb) * 0.5 + repl_emb) * 1.075;
        const double rank1_full_moe = moe_mib * (896.0 / 1856.0) * 1.018;
        const double rank1_moe =
            (p.host_arena_mode == HostArenaMode::AllVram)
                ? rank1_full_moe
                : std::min(rank1_full_moe, static_cast<double>(p.moe_vram_expert_budget_mib));
        // StateAndKv + Scratch + DynamicPool + LoRA on Rank 1 match Rank 0 when drafter is TP-sharded (or <= Rank 0)
        return rank1_dense + rank1_moe +
               static_cast<double>(p.planned_state_kv_mib + p.planned_scratch_mib +
                                   p.planned_dynamic_pool_mib + p.planned_lora_mib);
    };

    // 1. CAT3-R5-H1: Mixed-VRAM TP=2 (24 GiB + 16 GiB AND 24 GiB + 20 GiB) loading Cascade-3 Q8_0 / BF16 / IQ4_NL_M
    struct MixedRig {
        const char* label;
        uint64_t    rank0_total_mib;
        uint64_t    rank1_total_mib;
        uint64_t    used_mib;
        bool        pin_small_first;
    };
    const std::vector<MixedRig> rigs = {
        {"24G+16G-auto",   24576u, 16384u, 384u, false},
        {"24G+20G-auto",   24576u, 20480u, 384u, false},
        {"16G+24G-pinned", 16384u, 24576u, 384u, true},
    };
    const std::vector<std::pair<const char*, GgufModelSummary>> c3_models = {
        {"IQ4_NL_M", c3_iq4_nl},
        {"Q8_0",     c3_q8_0},
        {"BF16",     c3_bf16},
    };

    for (const auto& rig : rigs) {
        for (const auto& [mlabel, model] : c3_models) {
            AutopilotInput in{};
            in.hw = make_hw(
                false, 16u, 128u * 1024u, 112u * 1024u,
                {make_gpu(0, 110000u, rig.rank0_total_mib, rig.used_mib),
                 make_gpu(1, 110000u, rig.rank1_total_mib, rig.used_mib)},
                rig.pin_small_first);
            in.model   = model;
            in.drafter = c3_dflash;

            const auto p = plan_autopilot(in);
            const std::string ctx = std::string(rig.label) + " | " + mlabel;
            INFO("CAT3-R5-H1 cell: " << ctx);
            REQUIRE(p.supported);
            REQUIRE(p.world_size == 2);
            REQUIRE(p.ranks.size() == 2u);
            CHECK(p.all_ranks_within_budget);
            check_four_invariants(in, p, ctx);

            const uint64_t r0_cap = p.ranks[0].vram_free_mib;
            const uint64_t r1_cap = p.ranks[1].vram_free_mib;
            const uint64_t min_cap = std::min(r0_cap, r1_cap);

            // Rank 1 MUST never exceed its actual VRAM budget!
            const double r1_est = independent_rank1_runtime_vram_mib(p, model);
            CHECK(r1_est <= static_cast<double>(r1_cap) + 8.0);

            // Specific mixed-VRAM regression assertions:
            if (std::string(rig.label) == "24G+16G-auto" && std::string(mlabel) == "Q8_0") {
                // Q8_0 (30 GiB MoE -> 14.7 GiB on Rank 1 alone) CANNOT fit ALL_VRAM on 16 GiB Rank 1!
                CHECK(p.host_arena_mode != HostArenaMode::AllVram);
                // Shared moe_vram_expert_budget_mib MUST be bounded by 16 GiB Rank 1 (NOT 24 GiB Rank 0 ~18 GiB!)
                CHECK(p.moe_vram_expert_budget_mib > 0u);
                CHECK(p.moe_vram_expert_budget_mib < min_cap);
                CHECK(p.moe_vram_expert_budget_mib <= 12500u);
            } else if (std::string(mlabel) == "BF16") {
                // BF16 (56 GiB MoE -> 27.5 GiB/rank) MUST use Dynamic MoE Cache sized to the smaller GPU!
                CHECK(p.host_arena_mode != HostArenaMode::AllVram);
                CHECK(p.moe_vram_expert_budget_mib > 0u);
                CHECK(p.moe_vram_expert_budget_mib < min_cap);
            } else if (std::string(mlabel) == "IQ4_NL_M") {
                // IQ4_NL_M (~8 GiB MoE/rank) fits 100% ALL_VRAM on both 24+16G and 24+20G!
                CHECK(p.host_arena_mode == HostArenaMode::AllVram);
            }
        }
    }

    // Also verify 24G + 16G BF16 with tight VRAM vs symmetric 16G + 16G BF16:
    // Both must cap moe_vram_expert_budget_mib to ~16 GiB card's expert capacity (within small vocab delta).
    {
        AutopilotInput in_sym{};
        in_sym.hw = make_hw(false, 16u, 128u * 1024u, 112u * 1024u, {
            make_gpu(0, 110000u, 16384u, 384u),
            make_gpu(1, 110000u, 16384u, 384u),
        });
        in_sym.model   = c3_bf16;
        in_sym.drafter = c3_dflash;
        const auto p_sym = plan_autopilot(in_sym);
        REQUIRE(p_sym.supported);

        AutopilotInput in_mix = in_sym;
        in_mix.hw = make_hw(false, 16u, 128u * 1024u, 112u * 1024u, {
            make_gpu(0, 110000u, 24576u, 384u),
            make_gpu(1, 110000u, 16384u, 384u),
        });
        const auto p_mix = plan_autopilot(in_mix);
        REQUIRE(p_mix.supported);
        CHECK(p_mix.moe_vram_expert_budget_mib <= p_sym.moe_vram_expert_budget_mib + 64u);
    }

    // 2. CAT3-R5-L2: Linux nemotron_h_moe compute_rank_vram_zones() includes full 340 MiB ROCm driver overhead
    //    aligned with check_all_ranks_fit(), while Linux 1x 20 GiB RX 7900 XT stays 100% ALL_VRAM on IQ4_NL_M.
    {
        AutopilotInput in_lin{};
        in_lin.hw = make_hw(false, 16u, 128u * 1024u, 100u * 1024u, {
            make_gpu(0, 110000u, 20464u, 29u),
        });
        in_lin.model   = c3_iq4_nl;
        in_lin.drafter = c3_dflash;
        const auto p_lin = plan_autopilot(in_lin);
        REQUIRE(p_lin.supported);
        CHECK(p_lin.host_arena_mode == HostArenaMode::AllVram);
        CHECK(p_lin.planned_total_vram_mib <= p_lin.planned_vram_budget_mib);
        // Full Linux 340 MiB driver overhead raises planned_scratch_mib well above the old 64 MiB underestimate
        CHECK(p_lin.planned_scratch_mib >= 500u);
    }

    // 3. CAT3-R5-M1 (Autopilot override diagnostics):
    //    User overrides (--ctx-size / --ubatch-size / --overflow-ffn-layers / --no-dense-host-stream)
    //    still compute all_ranks_within_budget & emit vram_over_budget warning when ANY rank overflows!
    {
        const auto models = build_models();
        const auto find_model = [&](std::string_view lbl) -> const GgufModelSummary& {
            for (const auto& m : models) {
                if (m.label == lbl) return m.summary;
            }
            FAIL("Missing test model: " << lbl);
            return models.front().summary;
        };

        auto has_over_budget_warning = [](const AutopilotPlan& p) {
            for (const auto& w : p.warnings) {
                if (w.find("vram_over_budget") != std::string::npos) return true;
            }
            return false;
        };

        // 3a. Single-GPU Rank-0 override overflow (--overflow-ffn-layers 1 on 16 GiB Win11 Muse Q4_K + DFlash2)
        {
            AutopilotInput in{};
            in.hw = make_hw(true, 16u, 64u * 1024u, 48u * 1024u, {
                make_gpu(0, 120001u, 16191u, 640u, 15100u),
            });
            in.model = find_model("muse-INT4-Q4_K");
            in.drafter = build_drafters()[2].summary; // 5-layer DFlash2
            in.overrides.overflow_ffn_layers = 1u;    // Needs >= 6 layers -> Rank 0 overflows budget!
            in.overrides.src_overflow_ffn    = SettingSource::Cli;
            const auto p = plan_autopilot(in);
            REQUIRE(p.supported); // Honors explicit user override without hard-rejecting
            CHECK_FALSE(p.all_ranks_within_budget);
            CHECK(has_over_budget_warning(p));
            const auto j = nlohmann::json::parse(format_autopilot_plan_json(p));
            CHECK_FALSE(j.at("vram_fits").get<bool>());
            CHECK(format_autopilot_plan_text(p).find("fits=no") != std::string::npos);
        }

        // 3b. Multi-GPU Rank-1-only override overflow (24G Rank 0 fits, 16G Rank 1 overflows with --ctx-size + LoRA)
        {
            AutopilotInput in{};
            in.hw = make_hw(false, 16u, 128u * 1024u, 100u * 1024u, {
                make_gpu(0, 110000u, 24576u, 256u),
                make_gpu(1, 110000u, 16384u, 256u),
            });
            in.model = find_model("muse-INT4-Q4_K");
            in.overrides.dense_host_stream     = false;
            in.overrides.src_dense_host_stream = SettingSource::Cli;
            in.overrides.n_ctx                 = 262144;
            in.overrides.src_ctx               = SettingSource::Cli;
            in.overrides.n_ubatch              = 4096;
            in.overrides.src_ubatch            = SettingSource::Cli;
            in.overrides.kv_k_dtype            = KvDtype::F16;
            in.overrides.src_kv_k              = SettingSource::Cli;
            in.overrides.kv_v_dtype            = KvDtype::F16;
            in.overrides.src_kv_v              = SettingSource::Cli;
            in.lora_weights_bytes              = 7680ULL * kMiB;
            const auto p = plan_autopilot(in);
            REQUIRE(p.supported);
            // Rank 0 (24 GiB) fits its own budget, yet Rank 1 (16 GiB) overflows!
            CHECK(p.planned_total_vram_mib <= p.planned_vram_budget_mib);
            CHECK_FALSE(p.all_ranks_within_budget);
            CHECK(has_over_budget_warning(p));
            bool mentions_rank1 = false;
            for (const auto& w : p.warnings) {
                if (w.find("Rank 1") != std::string::npos && w.find("vram_over_budget") != std::string::npos) {
                    mentions_rank1 = true;
                }
            }
            CHECK(mentions_rank1);
            const auto j = nlohmann::json::parse(format_autopilot_plan_json(p));
            CHECK_FALSE(j.at("vram_fits").get<bool>());
            CHECK(format_autopilot_plan_text(p).find("fits=no") != std::string::npos);
        }

        // 3b-bis. Exercise nemotron_h_moe_rank_moe_frac() alignment branches (128-aligned & non-64-aligned expert_ffn)
        for (uint32_t eff_dim : {2048u, 100u}) {
            AutopilotInput in{};
            in.hw = make_hw(false, 16u, 128u * 1024u, 100u * 1024u, {
                make_gpu(0, 110000u, 24576u, 256u),
                make_gpu(1, 110000u, 16384u, 256u),
            });
            in.model = c3_iq4_nl;
            in.model.expert_feed_forward_length = eff_dim;
            const auto p = plan_autopilot(in);
            REQUIRE(p.supported);
            CHECK(p.all_ranks_within_budget);
        }

        // 3c. --valinor-auto off with Rank 1 overflow sets all_ranks_within_budget = false
        {
            AutopilotInput in{};
            in.hw = make_hw(false, 16u, 128u * 1024u, 100u * 1024u, {
                make_gpu(0, 110000u, 24576u, 256u),
                make_gpu(1, 110000u,  8192u, 256u),
            });
            in.model = find_model("muse-INT4-Q4_K");
            in.overrides.auto_enabled  = false;
            in.overrides.tp_world_size = 2;
            in.overrides.src_tp        = SettingSource::Cli;
            const auto p = plan_autopilot(in);
            REQUIRE(p.supported);
            CHECK(p.autopilot_disabled);
            CHECK_FALSE(p.all_ranks_within_budget);
            const auto j = nlohmann::json::parse(format_autopilot_plan_json(p));
            CHECK_FALSE(j.at("vram_fits").get<bool>());
        }
    }
}
