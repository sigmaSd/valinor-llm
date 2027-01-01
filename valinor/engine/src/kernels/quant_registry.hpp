#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <cstdint>

namespace valinor::engine::kernels::detail {

// Descriptor for up to 12 matrices in a single-launch fused Q+K+V(+gate) / multi-KV projection.
inline constexpr uint32_t kMaxQkvgMats = 12u;

struct QkvgMatDesc {
    const void* data          = nullptr;
    void*       y_out         = nullptr;
    float*      partials      = nullptr;
    uint32_t    rows          = 0;
    uint32_t    row_tiles     = 0;
    uint32_t    tile_offset   = 0; // Cumulative workgroup tile offset (decode 32-row / prefill 64-row)
    uint32_t    tile128_offset = 0; // Cumulative 128-row prefill tile offset (gfx12 native FP8 WMMA)
    uint32_t    tile_stride   = 0; // Bytes per 32x256 tile
    float       fp8_w_scale   = 1.0f; // Power-of-two weight pre-scale for gfx12 native FP8 WMMA
    QuantId     quant         = QuantId::Unknown;
};

struct QkvgLaunchPack {
    QkvgMatDesc mats[kMaxQkvgMats]{};
    uint32_t    n_mats              = 0;
    uint32_t    total_row_tiles     = 0; // Used for decode (32-row tiles)
    uint32_t    total_pref_tiles    = 0; // Used for prefill (64-row tiles)
    uint32_t    total_pref128_tiles = 0; // Used for gfx12 native FP8 prefill (128-row tiles)
    uint32_t    K                   = 0;
    uint32_t    n_col_tiles         = 0;
    uint32_t    T                   = 0;
    uint32_t    split_k             = 1;
    uint16_t*   fp8_straggler_buf   = nullptr; // Optional FP16 [n_strag, ways-1, 128, 128] partials for straggler K-split
    uint32_t    fp8_split_base_tile = 0;       // First linear tile index split across K (when fp8_straggler_buf != nullptr)
    uint32_t    fp8_straggler_ways  = 2;       // Number of K splits per straggler tile (2 on gfx12 FP8, 2..4 on gfx11 FP16)
};

struct MoeGroupedSchedule {
    const uint32_t* tile_count_dev        = nullptr; // [1] active tile count <= max_m_tiles
    const uint32_t* tile_expert_id        = nullptr; // [max_m_tiles]
    const uint32_t* tile_m_start          = nullptr; // [max_m_tiles]
    const uint32_t* tile_m_count          = nullptr; // [max_m_tiles]
    const uint32_t* sorted_pair_idx       = nullptr; // Optional [M] pair index for gather-free decode UP (T <= 16)
    uint32_t        max_m_tiles           = 0u;      // Static grid.y bound (100% HIP Graph capturable)
    uint32_t        row_tile_stride_bytes = 0u;      // 0 => default n_col_tiles * kTileBytes; else compact row-tile stride
    uint32_t        tile_bm               = 64u;     // Active M-tile height (16 decode/verify, 64/128 prefill)
};

// Per-quant homogeneous kernel entry-point table (registered by each quants/<name>.hip TU).
struct QuantKernelOps {
    QuantId quant = QuantId::Unknown;

    core::Status (*gemm_f32)(
        const runtime::HipStream& stream,
        const WeightTensor& W,
        const void* x_f16,
        float* y_f32,
        uint32_t T,
        float* scratch_partials,
        uint32_t split_k,
        bool accumulate) = nullptr;

    core::Status (*gemm_f16)(
        const runtime::HipStream& stream,
        const WeightTensor& W,
        const void* x_f16,
        void* y_f16,
        uint32_t T,
        float* scratch_partials,
        uint32_t split_k,
        bool accumulate,
        bool silu_gate_mul) = nullptr;

    core::Status (*swiglu_f16)(
        const runtime::HipStream& stream,
        const WeightTensor& W_gate,
        const WeightTensor& W_up,
        const void* x_f16,
        void* y_f16,
        uint32_t T,
        float* scratch_partials,
        uint32_t split_k) = nullptr;

    core::Status (*qkvg_f16)(
        const runtime::HipStream& stream,
        const QkvgLaunchPack& pack,
        const void* x_f16) = nullptr;

    core::Status (*embed_lookup)(
        const runtime::HipStream& stream,
        const WeightTensor& W_embd,
        const int32_t* token_ids_dev,
        uint32_t T,
        float* out_f32,
        float scale) = nullptr;

    core::Status (*gemm_f32_peer_f16)(
        const runtime::HipStream& stream,
        const WeightTensor& W,
        const void* x_f16,
        float* y_f32,
        uint32_t T,
        const GemmPeerPushF16& peer) = nullptr;

    core::Status (*gemm_f32_peer_q8)(
        const runtime::HipStream& stream,
        const WeightTensor& W,
        const void* x_f16,
        uint32_t T,
        const GemmPeerPushQ8& peer) = nullptr;

    // Optional RDNA 4 (gfx12) native OCP FP8 E4M3FN WMMA prefill fast paths (nullptr when unsupported).
    core::Status (*gemm_f32_gfx12_fp8)(
        const runtime::HipStream& stream,
        const WeightTensor& W,
        const uint8_t* x_fp8,
        const float* sx_tok,
        float* y_f32,
        uint32_t T,
        bool accumulate) = nullptr;

    core::Status (*gemm_f16_gfx12_fp8)(
        const runtime::HipStream& stream,
        const WeightTensor& W,
        const uint8_t* x_fp8,
        const float* sx_tok,
        void* y_f16,
        uint32_t T,
        bool accumulate,
        bool silu_gate_mul) = nullptr;

    core::Status (*swiglu_f16_gfx12_fp8)(
        const runtime::HipStream& stream,
        const WeightTensor& W_gate,
        const WeightTensor& W_up,
        const uint8_t* x_fp8,
        const float* sx_tok,
        void* y_f16,
        uint32_t T) = nullptr;

    core::Status (*qkvg_f16_gfx12_fp8)(
        const runtime::HipStream& stream,
        const QkvgLaunchPack& pack,
        const uint8_t* x_fp8,
        const float* sx_tok) = nullptr;

    // Equal-citizenship All-33-Quant MoE routed expert kernels (decode T=1, grouped T=2..16,
    // grouped FP16 prefill T>=17, and RDNA 4 gfx12 native OCP FP8 grouped prefill).
    core::Status (*moe_up_relu2_f16)(
        const runtime::HipStream& stream,
        const void* const* expert_ptrs_dev,
        const int32_t* topk_ids_dev,
        const MoeGroupedSchedule& sched,
        const void* x_f16,
        void* inter_f16,
        uint32_t T,
        uint32_t top_k,
        uint32_t N_local,
        uint32_t K) = nullptr;

    core::Status (*moe_down_f32)(
        const runtime::HipStream& stream,
        const void* const* expert_ptrs_dev,
        const int32_t* topk_ids_dev,
        const MoeGroupedSchedule& sched,
        const void* inter_f16,
        float* down_f32,
        uint32_t T,
        uint32_t top_k,
        uint32_t N_out,
        uint32_t K_local) = nullptr;

    core::Status (*moe_up_relu2_f16_gfx12_fp8)(
        const runtime::HipStream& stream,
        const void* const* expert_ptrs_dev,
        const float* fp8_scales_dev,
        const MoeGroupedSchedule& sched,
        const uint8_t* x_fp8,
        const float* sx_sorted,
        void* inter_f16,
        uint32_t N_local,
        uint32_t K,
        uint32_t K_pad32) = nullptr;

    core::Status (*moe_down_f32_gfx12_fp8)(
        const runtime::HipStream& stream,
        const void* const* expert_ptrs_dev,
        const float* fp8_scales_dev,
        const MoeGroupedSchedule& sched,
        const uint8_t* inter_fp8,
        const float* sx_inter,
        float* down_f32,
        uint32_t N_out,
        uint32_t K_local,
        uint32_t K_local_pad32) = nullptr;

    core::Status (*preload_module)(const runtime::HipStream& stream) = nullptr;
};

// Lookup compiled QuantKernelOps (returns nullptr when disabled or HIP OFF).
[[nodiscard]] const QuantKernelOps* find_quant_ops(QuantId quant) noexcept;

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP

// Deterministic fixed-order split-K reduction launchers (implemented in splitk_reduce.hip).
[[nodiscard]] core::Status launch_splitk_reduce_f32(
    const runtime::HipStream& stream,
    const float* partials,
    float* y_f32,
    uint32_t T,
    uint32_t N,
    uint32_t split_k,
    bool accumulate);

[[nodiscard]] core::Status launch_splitk_reduce_f16(
    const runtime::HipStream& stream,
    const float* partials,
    void* y_f16,
    uint32_t T,
    uint32_t N,
    uint32_t split_k,
    bool accumulate);

[[nodiscard]] core::Status launch_splitk_reduce_swiglu_f16(
    const runtime::HipStream& stream,
    const float* partials_gate,
    const float* partials_up,
    void* y_f16,
    uint32_t T,
    uint32_t N,
    uint32_t split_k);

[[nodiscard]] core::Status launch_splitk_reduce_qkvg_f16(
    const runtime::HipStream& stream,
    const QkvgLaunchPack& pack);

[[nodiscard]] core::Status launch_qkvg_fp8_straggler_add_f16(
    const runtime::HipStream& stream,
    const QkvgLaunchPack& pack);

// RDNA 4 (gfx12) per-token OCP FP8 E4M3FN activation pre-quantizer (implemented in splitk_reduce.hip).
[[nodiscard]] core::Status launch_quantize_act_fp8_tok(
    const runtime::HipStream& stream,
    const void* x_f16,
    uint8_t* x_fp8,
    float* sx_tok,
    uint32_t T,
    uint32_t K,
    bool tiled_layout = false);

[[nodiscard]] core::Status hip_preload_splitk_reduce_module(const runtime::HipStream& stream);

// Auxiliary zero-atomic MoE kernels (implemented in moe_kernels.hip).
[[nodiscard]] core::Status hip_launch_moe_router_topk(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    const float* router_w_f32,
    const float* router_bias_f32,
    uint32_t T,
    uint32_t H,
    uint32_t E,
    uint32_t K,
    uint32_t activation_kind,
    bool normalize_weights,
    float weight_scale,
    float* logits_scratch_f32,
    int32_t* topk_ids_out,
    float* topk_weights_out,
    int32_t* mirror_ids_out = nullptr);

[[nodiscard]] core::Status hip_launch_moe_router_topk_and_bucket(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    const float* router_w_f32,
    const float* router_bias_f32,
    uint32_t T,
    uint32_t H,
    uint32_t E,
    uint32_t K,
    uint32_t tile_bm,
    uint32_t activation_kind,
    bool normalize_weights,
    float weight_scale,
    float* logits_scratch_f32,
    int32_t* topk_ids_out,
    float* topk_weights_out,
    int32_t* mirror_ids_out,
    uint32_t* expert_counts_dev,
    uint32_t* expert_offsets_dev,
    uint32_t* sorted_pair_idx_dev,
    uint32_t* pair_to_sorted_dev,
    uint32_t* tile_count_dev,
    uint32_t* tile_expert_id_dev,
    uint32_t* tile_m_start_dev,
    uint32_t* tile_m_count_dev);

[[nodiscard]] core::Status hip_launch_moe_bucket_tokens(
    const runtime::HipStream& stream,
    const int32_t* topk_ids_dev,
    uint32_t M,
    uint32_t E,
    uint32_t tile_bm,
    uint32_t n_bucket_blocks,
    uint32_t* block_hist_dev,
    uint32_t* expert_counts_dev,
    uint32_t* expert_offsets_dev,
    uint32_t* sorted_pair_idx_dev,
    uint32_t* pair_to_sorted_dev,
    uint32_t* tile_count_dev,
    uint32_t* tile_expert_id_dev,
    uint32_t* tile_m_start_dev,
    uint32_t* tile_m_count_dev);

[[nodiscard]] core::Status hip_launch_moe_gather_f16(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    const uint32_t* sorted_pair_idx_dev,
    void* x_sorted_f16,
    uint32_t M,
    uint32_t top_k,
    uint32_t H);

[[nodiscard]] core::Status hip_launch_moe_gather_quantize_fp8(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    const uint32_t* sorted_pair_idx_dev,
    uint8_t* x_sorted_fp8,
    float* sx_sorted_f32,
    uint32_t M,
    uint32_t top_k,
    uint32_t H,
    uint32_t H_pad32);

[[nodiscard]] core::Status hip_launch_moe_quantize_f16_to_fp8(
    const runtime::HipStream& stream,
    const void* src_f16,
    uint8_t* dst_fp8,
    float* sx_out_f32,
    uint32_t M,
    uint32_t K,
    uint32_t K_pad32);

[[nodiscard]] core::Status hip_launch_moe_scatter_weighted_reduce(
    const runtime::HipStream& stream,
    const float* down_sorted_f32,
    const uint32_t* pair_to_sorted_dev,
    const float* topk_weights_dev,
    float* out_partial_f32,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    bool accumulate_out,
    const GemmPeerPushF16* peer_push_f16 = nullptr);

[[nodiscard]] core::Status hip_launch_relu2_inplace_f16(
    const runtime::HipStream& stream,
    void* data_f16,
    uint64_t count);

[[nodiscard]] core::Status hip_preload_moe_kernels_module(const runtime::HipStream& stream);

// Explicit per-TU getters (prevents static-library dead-stripping on Windows & Linux).
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
[[nodiscard]] const QuantKernelOps* get_quant_ops_q4k() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
[[nodiscard]] const QuantKernelOps* get_quant_ops_q5k() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
[[nodiscard]] const QuantKernelOps* get_quant_ops_q6k() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
[[nodiscard]] const QuantKernelOps* get_quant_ops_q8_0() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
[[nodiscard]] const QuantKernelOps* get_quant_ops_bf16() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
[[nodiscard]] const QuantKernelOps* get_quant_ops_f16() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
[[nodiscard]] const QuantKernelOps* get_quant_ops_q2k() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
[[nodiscard]] const QuantKernelOps* get_quant_ops_q3k() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
[[nodiscard]] const QuantKernelOps* get_quant_ops_q2_0() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
[[nodiscard]] const QuantKernelOps* get_quant_ops_q4_0() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
[[nodiscard]] const QuantKernelOps* get_quant_ops_q5_0() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
[[nodiscard]] const QuantKernelOps* get_quant_ops_mxfp4() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
[[nodiscard]] const QuantKernelOps* get_quant_ops_nvfp4() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
[[nodiscard]] const QuantKernelOps* get_quant_ops_fp8() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XXS) && VALINOR_QUANT_ENABLE_IQ2_XXS
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq2_xxs() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XS) && VALINOR_QUANT_ENABLE_IQ2_XS
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq2_xs() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_S) && VALINOR_QUANT_ENABLE_IQ2_S
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq2_s() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_M) && VALINOR_QUANT_ENABLE_IQ2_M
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq2_m() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XXS) && VALINOR_QUANT_ENABLE_IQ3_XXS
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq3_xxs() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XS) && VALINOR_QUANT_ENABLE_IQ3_XS
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq3_xs() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_S) && VALINOR_QUANT_ENABLE_IQ3_S
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq3_s() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_K) && VALINOR_QUANT_ENABLE_IQ3_K
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq3_k() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_KS) && VALINOR_QUANT_ENABLE_IQ3_KS
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq3_ks() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_NL) && VALINOR_QUANT_ENABLE_IQ4_NL
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq4_nl() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_XS) && VALINOR_QUANT_ENABLE_IQ4_XS
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq4_xs() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_K) && VALINOR_QUANT_ENABLE_IQ4_K
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq4_k() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_KS) && VALINOR_QUANT_ENABLE_IQ4_KS
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq4_ks() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ5_K) && VALINOR_QUANT_ENABLE_IQ5_K
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq5_k() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ6_K) && VALINOR_QUANT_ENABLE_IQ6_K
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq6_k() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_1) && VALINOR_QUANT_ENABLE_Q4_1
[[nodiscard]] const QuantKernelOps* get_quant_ops_q4_1() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_1) && VALINOR_QUANT_ENABLE_Q5_1
[[nodiscard]] const QuantKernelOps* get_quant_ops_q5_1() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_S) && VALINOR_QUANT_ENABLE_IQ1_S
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq1_s() noexcept;
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_M) && VALINOR_QUANT_ENABLE_IQ1_M
[[nodiscard]] const QuantKernelOps* get_quant_ops_iq1_m() noexcept;
#endif

#endif // VALINOR_HAS_HIP

} // namespace valinor::engine::kernels::detail
