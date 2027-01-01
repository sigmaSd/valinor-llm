#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/moe_kernels.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/tp_world.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace valinor::engine::blocks {

// Named fault injection point for MoeExpertPointerTable allocation OOM (ADR-0010 Zone 2).
inline constexpr std::string_view kFaultMoeTableOom = "moe_table_oom";

// ---------------------------------------------------------------------------
// TP Sharding Geometry for MoE Intermediate Dimensions (Zone 1 Pure-C++)
//   Aligns every rank's intermediate slice to lcm(64, max_quant_block_size)
//   (promoting to 128 when base_align==64 and D is divisible by 128 with >= world_size blocks).
//   Example on Cascade-3 TP=2 (Q2_0 / NVFP4 / IQ4_NL, QK <= 64):
//     expert_ffn = 1856 (29 * 64)  -> Rank 0: 960,  Rank 1: 896
//     shared_ffn = 3712 (29 * 128) -> Rank 0: 1920, Rank 1: 1792
// ---------------------------------------------------------------------------
struct MoeTpShard {
    uint32_t rank              = 0u;
    uint32_t expert_ffn_offset = 0u;
    uint32_t expert_ffn_local  = 0u;
    uint32_t shared_ffn_offset = 0u;
    uint32_t shared_ffn_local  = 0u;
};

[[nodiscard]] uint32_t compute_moe_min_col_align(
    kernels::QuantId up_quant,
    kernels::QuantId down_quant,
    kernels::QuantId shared_up_quant = kernels::QuantId::Unknown,
    kernels::QuantId shared_down_quant = kernels::QuantId::Unknown) noexcept;

[[nodiscard]] core::Result<std::vector<MoeTpShard>> compute_moe_tp_shards(
    uint32_t expert_ffn,
    uint32_t shared_ffn,
    uint32_t world_size,
    uint32_t min_col_align = 64u);

// ---------------------------------------------------------------------------
// Unified Per-Expert Pointer Table (VRAM + GPU-Mapped Pinned Host Overflow)
//   Allocates one static device slab inside VramArena::StaticWeights holding
//   [up_ptrs, down_ptrs, up_fp8_scales, down_fp8_scales] so GPU kernels index
//   experts identically whether resident in VRAM or pinned host RAM (0.000 MiB
//   WDDM Shared spill, 100% static HIP Graph capturable!).
// ---------------------------------------------------------------------------
class MoeExpertPointerTable {
public:
    MoeExpertPointerTable() noexcept = default;
    ~MoeExpertPointerTable() noexcept = default;

    MoeExpertPointerTable(const MoeExpertPointerTable&) = delete;
    MoeExpertPointerTable& operator=(const MoeExpertPointerTable&) = delete;
    MoeExpertPointerTable(MoeExpertPointerTable&&) noexcept = default;
    MoeExpertPointerTable& operator=(MoeExpertPointerTable&&) noexcept = default;

    // Allocates device pointer/scale arrays inside VramArena::StaticWeights and uploads them once.
    // expert_in_host_ram: empty (all VRAM) or [E] bytes (0 = VRAM, non-zero = pinned host RAM).
    [[nodiscard]] static core::Result<MoeExpertPointerTable> create_in_arena(
        runtime::VramArena& arena,
        const runtime::HipStream& stream,
        std::span<const kernels::WeightTensor> up_experts,
        std::span<const kernels::WeightTensor> down_experts,
        std::span<const uint8_t> expert_in_host_ram = {});

    // Zone 1 pure-CPU builder (validates metadata, pointers, mixed quants, and residency stats).
    [[nodiscard]] static core::Result<MoeExpertPointerTable> create_cpu(
        std::span<const kernels::WeightTensor> up_experts,
        std::span<const kernels::WeightTensor> down_experts,
        std::span<const uint8_t> expert_in_host_ram = {});

    [[nodiscard]] static uint64_t required_arena_bytes(uint32_t n_experts) noexcept;

    [[nodiscard]] bool valid() const noexcept { return dev_table_.valid(); }
    [[nodiscard]] const kernels::MoeExpertDeviceTable& device_table() const noexcept { return dev_table_; }
    [[nodiscard]] uint32_t n_experts() const noexcept { return dev_table_.n_experts; }
    [[nodiscard]] uint32_t vram_expert_count() const noexcept { return vram_count_; }
    [[nodiscard]] uint32_t host_overflow_expert_count() const noexcept { return host_count_; }
    [[nodiscard]] const std::vector<kernels::WeightTensor>& up_weights() const noexcept { return up_weights_; }
    [[nodiscard]] const std::vector<kernels::WeightTensor>& down_weights() const noexcept { return down_weights_; }
    [[nodiscard]] const std::vector<uint8_t>& expert_in_host_ram() const noexcept { return expert_in_host_ram_; }

    // Updates a single expert's host-tracked device pointers (for DynamicExpertCache promotion/eviction)
    // and uploads the updated pointer arrays in-place onto `stream` without reallocating or invalidating HIP Graphs!
    void set_expert_ptrs_host(uint32_t expert_id, const void* up_dev_ptr, const void* down_dev_ptr, bool in_host) noexcept;
    [[nodiscard]] core::Status sync_pointer_table_async(
        const runtime::HipStream& stream,
        void* pinned_stage_2e_ptrs = nullptr) const;

private:
    kernels::MoeExpertDeviceTable      dev_table_{};
    std::vector<kernels::WeightTensor> up_weights_;
    std::vector<kernels::WeightTensor> down_weights_;
    std::vector<uint8_t>               expert_in_host_ram_;
    std::vector<const void*>           host_up_ptrs_;
    std::vector<const void*>           host_down_ptrs_;
    std::vector<float>                 host_up_scales_;
    std::vector<float>                 host_down_scales_;
    uint32_t                           vram_count_ = 0u;
    uint32_t                           host_count_ = 0u;
};

// ---------------------------------------------------------------------------
// MoeBlock — Composable All-33-Quant MoE + Shared Expert + TP Row-Parallel Block
// ---------------------------------------------------------------------------
struct MoeBlockConfig {
    uint32_t                     layer_idx             = 0u;
    uint32_t                     rank                  = 0u;
    uint32_t                     hidden_size           = 0u;
    uint32_t                     expert_ffn_local      = 0u;
    uint32_t                     expert_ffn_row_offset = 0u;
    uint32_t                     shared_ffn_local      = 0u; // 0 => no shared expert
    uint32_t                     shared_ffn_row_offset = 0u;
    uint32_t                     n_experts             = 0u;
    uint32_t                     top_k                 = 0u;
    kernels::QuantId             expert_up_quant       = kernels::QuantId::Unknown;
    kernels::QuantId             expert_down_quant     = kernels::QuantId::Unknown;
    kernels::MoeRouterActivation router_activation     = kernels::MoeRouterActivation::Sigmoid;
    bool                         normalize_weights     = true;
    float                        weight_scale          = 1.0f; // Cascade-3 uses 2.5f
    uint32_t                     max_slab_tokens       = kernels::kDefaultMoePrefillSlabToks;

    [[nodiscard]] kernels::MoeDispatchConfig dispatch_config() const noexcept {
        kernels::MoeDispatchConfig d{};
        d.hidden_size       = hidden_size;
        d.expert_ffn_local  = expert_ffn_local;
        d.n_experts         = n_experts;
        d.top_k             = top_k;
        d.up_quant          = expert_up_quant;
        d.down_quant        = expert_down_quant;
        d.router_activation = router_activation;
        d.normalize_weights = normalize_weights;
        d.weight_scale      = weight_scale;
        d.max_slab_tokens   = max_slab_tokens;
        return d;
    }
};

struct MoeBlockWeights {
    const float*                  router_w_f32    = nullptr; // [n_experts, hidden_size] FP32
    const float*                  router_bias_f32 = nullptr; // Optional [n_experts] FP32
    kernels::MoeExpertDeviceTable experts{};
    kernels::WeightTensor         shared_up{};   // [shared_ffn_local, hidden_size]
    kernels::WeightTensor         shared_down{}; // [hidden_size, shared_ffn_local]
};

class MoeBlock {
public:
    MoeBlock() noexcept = default;
    MoeBlock(const MoeBlockConfig& cfg, const MoeBlockWeights& weights) noexcept
        : cfg_(cfg), weights_(weights) {}

    [[nodiscard]] core::Status validate() const;

    [[nodiscard]] size_t required_scratch_bytes(
        uint32_t T,
        uint32_t split_k_override = 0u) const noexcept;

    [[nodiscard]] core::Status forward_local(
        const runtime::HipStream& stream,
        const void* x_norm_f16,
        float* out_partial_f32,
        uint32_t T,
        void* scratch_dev,
        size_t scratch_bytes,
        ILoRAHook* lora_hook = nullptr,
        uint32_t split_k_override = 0u,
        bench::RooflineProfiler* profiler = nullptr,
        const kernels::GemmPeerPushF16* peer_push_f16 = nullptr,
        const kernels::GemmPeerPushQ8* peer_push_q8 = nullptr,
        int32_t* router_ids_mirror_dev = nullptr) const;

    [[nodiscard]] static core::Status allreduce_output(
        runtime::TpWorld& tp_world,
        std::span<float* const> rank_partials_f32,
        uint32_t T,
        uint32_t hidden_size,
        uint32_t q8_prefill_threshold = 0u);

    [[nodiscard]] const MoeBlockConfig&  config() const noexcept { return cfg_; }
    [[nodiscard]] const MoeBlockWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] bool has_routed_work() const noexcept { return cfg_.expert_ffn_local > 0u; }
    [[nodiscard]] bool has_shared_expert() const noexcept { return cfg_.shared_ffn_local > 0u; }
    [[nodiscard]] bool has_local_work() const noexcept { return has_routed_work() || has_shared_expert(); }

private:
    MoeBlockConfig  cfg_{};
    MoeBlockWeights weights_{};
};

} // namespace valinor::engine::blocks
