#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace valinor::engine::kernels {

struct GemmPeerPushF16;

inline constexpr uint32_t kMaxMoeExperts             = 1024u;
inline constexpr uint32_t kMaxMoeTopK                = 16u;
inline constexpr uint32_t kDefaultMoePrefillSlabToks = 1024u;
inline constexpr uint32_t kMoeGfx12Fp8MinTokens      = 64u;
inline constexpr uint32_t kMoeBucketChunkPairs       = 2048u;

enum class MoeRouterActivation : uint8_t {
    Sigmoid = 0, // Cascade-3 / Nemotron-H: sigmoid(logit) + optional bias for top-K, unbiased sigmoid weights
    Softmax = 1, // Standard softmax routing (M3/M4 readiness)
};

[[nodiscard]] std::string_view moe_router_activation_name(MoeRouterActivation act) noexcept;

struct MoeRouterConfig {
    uint32_t            hidden_size       = 0u;
    uint32_t            n_experts         = 0u;
    uint32_t            top_k             = 0u;
    MoeRouterActivation activation        = MoeRouterActivation::Sigmoid;
    bool                normalize_weights = true;
    float               weight_scale      = 1.0f; // Cascade-3 uses 2.5f
};

struct MoeDispatchConfig {
    uint32_t            hidden_size       = 0u;
    uint32_t            expert_ffn_local  = 0u;
    uint32_t            n_experts         = 0u;
    uint32_t            top_k             = 0u;
    QuantId             up_quant          = QuantId::Unknown;
    QuantId             down_quant        = QuantId::Unknown;
    MoeRouterActivation router_activation = MoeRouterActivation::Sigmoid;
    bool                normalize_weights = true;
    float               weight_scale      = 1.0f;
    uint32_t            max_slab_tokens   = kDefaultMoePrefillSlabToks;
};

// Device-accessible unified per-expert pointer table:
// Each pointer independently addresses EITHER VramArena::StaticWeights OR GPU-mapped
// HipPinnedBuffer::device_ptr() (0.000 MiB WDDM spill, 100% static HIP Graph capturable!).
struct MoeExpertDeviceTable {
    const void* const* up_ptrs_dev          = nullptr; // [n_experts] device array of Tile32x256 pointers
    const void* const* down_ptrs_dev        = nullptr; // [n_experts] device array of Tile32x256 pointers
    const float*       up_fp8_scales_dev    = nullptr; // Optional [n_experts] per-expert FP8 weight pre-scales
    const float*       down_fp8_scales_dev  = nullptr; // Optional [n_experts] per-expert FP8 weight pre-scales
    uint32_t           n_experts            = 0u;
    uint32_t           expert_ffn_local     = 0u;
    uint32_t           hidden_size          = 0u;
    uint32_t           up_row_tile_stride   = 0u;      // 0 => full padded stride; else compact tail row-tile stride
    uint32_t           down_row_tile_stride = 0u;      // 0 => full padded stride; else compact tail row-tile stride
    QuantId            up_quant             = QuantId::Unknown;
    QuantId            down_quant           = QuantId::Unknown;

    [[nodiscard]] bool valid() const noexcept {
        return up_ptrs_dev != nullptr && down_ptrs_dev != nullptr &&
               n_experts > 0u && n_experts <= kMaxMoeExperts &&
               expert_ffn_local > 0u && hidden_size > 0u &&
               is_valid_quant_id(up_quant) && is_valid_quant_id(down_quant);
    }
};

// Deterministic pre-planned workspace layout (all offsets 128B-aligned; zero mid-loop hipMalloc).
struct MoeScratchLayout {
    size_t   router_logits_off   = 0u; // [slab_T, E] FP32
    size_t   topk_ids_off        = 0u; // [slab_T, K] int32
    size_t   topk_weights_off    = 0u; // [slab_T, K] float
    size_t   expert_counts_off   = 0u; // [E] uint32
    size_t   expert_offsets_off  = 0u; // [E + 1] uint32
    size_t   sorted_pair_idx_off = 0u; // [M] uint32
    size_t   pair_to_sorted_off  = 0u; // [M] uint32
    size_t   tile_count_off      = 0u; // [1] uint32
    size_t   tile_expert_id_off  = 0u; // [max_m_tiles] uint32
    size_t   tile_m_start_off    = 0u; // [max_m_tiles] uint32
    size_t   tile_m_count_off    = 0u; // [max_m_tiles] uint32
    size_t   block_hist_off      = 0u; // [n_bucket_blocks * E] uint32 (when M > kMoeBucketChunkPairs)
    // Aliased I/O region (non-overlapping lifetimes):
    //   UP phase:   x_sorted_f16 [M, H] (FP16) OR x_sorted_fp8 [M, align32(H)] + sx_sorted [M]
    //   DOWN phase: down_sorted_f32 [M, H] (FP32)
    size_t   io_alias_off        = 0u;
    size_t   x_sorted_sx_rel_off = 0u; // Relative to io_alias_off for sx_sorted [M]
    // Persistent intermediate across UP -> DOWN:
    size_t   inter_f16_off       = 0u; // [M, N_local] FP16
    size_t   inter_fp8_off       = 0u; // [M, align32(N_local)] uint8 (gfx12 FP8 prefill)
    size_t   sx_inter_off        = 0u; // [M] float (gfx12 FP8 prefill)
    size_t   total_bytes         = 0u;
    uint32_t slab_tokens         = 0u;
    uint32_t max_m_tiles         = 0u;
    uint32_t n_bucket_blocks     = 0u;
    uint32_t tile_bm             = 16u;
};

// Pure-C++ Zone 1 validation & planning helpers.
[[nodiscard]] core::Status     validate_moe_router_config(const MoeRouterConfig& cfg);
[[nodiscard]] core::Status     validate_moe_dispatch_config(const MoeDispatchConfig& cfg);
[[nodiscard]] MoeScratchLayout plan_moe_scratch(const MoeDispatchConfig& cfg, uint32_t T) noexcept;
[[nodiscard]] size_t           moe_required_scratch_bytes(const MoeDispatchConfig& cfg, uint32_t T) noexcept;

// Standalone GPU router launch: computes top-K expert IDs and weights with zero atomics &
// deterministic lowest-expert-ID tie-breaking.
[[nodiscard]] core::Status launch_moe_router_topk(
    const runtime::HipStream& stream,
    const MoeRouterConfig& cfg,
    const void* x_norm_f16,
    const float* router_w_f32,
    const float* router_bias_f32,
    uint32_t T,
    float* router_logits_scratch_f32,
    int32_t* topk_ids_out,
    float* topk_weights_out);

// In-place ReLU² activation on FP16 tensor: v = max(0, v)^2 (used by Cascade-3 shared expert).
[[nodiscard]] core::Status launch_relu2_inplace_f16(
    const runtime::HipStream& stream,
    void* data_f16,
    uint64_t count);

// Full GPU routed MoE forward across ALL 33 active Tier-A quants (mixed up/down quants supported!):
//   router -> zero-atomic bucketing -> Up+ReLU² -> Down -> deterministic weighted reduce.
//   accumulate_out = false overwrites out_partial_f32; true adds onto existing values (e.g. shared expert).
[[nodiscard]] core::Status moe_routed_forward_f16_in_f32_out(
    const runtime::HipStream& stream,
    const MoeDispatchConfig& cfg,
    const MoeExpertDeviceTable& experts,
    const void* x_norm_f16,
    const float* router_w_f32,
    const float* router_bias_f32,
    float* out_partial_f32,
    uint32_t T,
    void* scratch_dev,
    size_t scratch_bytes,
    bool accumulate_out = false,
    int32_t* router_ids_mirror_dev = nullptr,
    const GemmPeerPushF16* peer_push_f16 = nullptr);

// Pre-loads the moe_kernels HIP code object onto stream.device_id() during model load.
[[nodiscard]] core::Status preload_moe_kernels_module(const runtime::HipStream& stream);

// ---------------------------------------------------------------------------
// Zone 1 Pure-C++ FP64 CPU References (for Unit & Layer-2 GPU Parity Tests)
// ---------------------------------------------------------------------------
[[nodiscard]] core::Status moe_router_reference_cpu(
    const MoeRouterConfig& cfg,
    std::span<const uint16_t> x_norm_f16,
    std::span<const float> router_w_f32,
    std::span<const float> router_bias_f32,
    uint32_t T,
    std::span<int32_t> topk_ids_out,
    std::span<float> topk_weights_out);

struct MoeCpuReferenceParams {
    MoeRouterConfig               router{};
    uint32_t                      expert_ffn_local = 0u;
    uint32_t                      shared_ffn_local = 0u; // 0 => no shared expert
    std::span<const uint16_t>     x_norm_f16;            // [T, H]
    std::span<const float>        router_w_f32;          // [E, H]
    std::span<const float>        router_bias_f32;       // empty or [E]
    // Dequantized FP32 expert weights: [E] views of [expert_ffn_local * H] / [H * expert_ffn_local]
    std::span<const std::span<const float>> up_experts_f32;
    std::span<const std::span<const float>> down_experts_f32;
    // Optional dequantized FP32 shared expert weights: [shared_ffn_local * H] / [H * shared_ffn_local]
    std::span<const float>        shared_up_f32;
    std::span<const float>        shared_down_f32;
    uint32_t                      T = 0u;
};

[[nodiscard]] core::Status moe_reference_cpu(
    const MoeCpuReferenceParams& params,
    std::span<float> out_f32,
    std::span<int32_t> optional_topk_ids_out = {},
    std::span<float> optional_topk_weights_out = {});

} // namespace valinor::engine::kernels
