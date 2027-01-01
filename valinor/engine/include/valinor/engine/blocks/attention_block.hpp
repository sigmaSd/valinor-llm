#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/engine/runtime/tp_world.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace valinor::engine::blocks {

// ---------------------------------------------------------------------------
// AttentionBlock — Composable GQA/SWA/Gated Paged-Attention Block (ADR-0008)
//   Per-rank weights + fused QKVG -> qkv_prep -> PagedFA2 -> W_o -> LoRA -> TP AllReduce.
// ---------------------------------------------------------------------------
struct AttentionBlockWeights {
    kernels::WeightTensor W_q{};
    kernels::WeightTensor W_k{};
    kernels::WeightTensor W_v{};
    kernels::WeightTensor W_gate{};       // Optional (has_gate == true on Muse-Glimmer)
    kernels::WeightTensor W_o{};          // Row-parallel [H, n_head_q_local * head_dim]
    const float*          q_norm_w_f32   = nullptr; // Optional [head_dim] per-head Q RMSNorm
    const float*          k_norm_w_f32   = nullptr; // Optional [head_dim] per-head K RMSNorm
    const float*          q_bias_f32     = nullptr; // Optional [n_head_q_local * head_dim] FP32 Q bias
    const float*          k_bias_f32     = nullptr; // Optional [n_head_kv_local * head_dim] FP32 K bias
    const float*          v_bias_f32     = nullptr; // Optional [n_head_kv_local * head_dim] FP32 V bias
    const float*          rope_freqs_f32 = nullptr; // Optional [rope_dim / 2] FP32 RoPE frequency divisors
    bool                  has_gate       = false;
};

struct AttentionBlockConfig {
    uint32_t          layer_idx        = 0;
    uint32_t          rank             = 0;
    uint32_t          hidden_size      = 0;
    uint32_t          n_head_q_local   = 0;
    uint32_t          n_head_kv_local  = 0;
    uint32_t          q_head_start     = 0;
    uint32_t          kv_head_start    = 0;
    uint32_t          gqa_ratio_global = 1; // Global n_head_q / n_head_kv
    uint32_t          head_dim         = 0;
    uint32_t          rope_dim         = 0;
    uint32_t          swa_window       = 0; // 0 = Full attention; >0 = SWA window
    uint32_t          swa_ring_blocks  = 0; // 0 = Full; >0 = ring block count
    float             rms_eps          = 1e-5f;
    float             freq_base        = 500000.0f;
    float             freq_scale       = 1.0f;
    float             attn_scale       = 0.0f; // <=0 => 1/sqrt(head_dim)
    kernels::RopeMode rope_mode        = kernels::RopeMode::NeoX;
    kernels::KvDtype  k_dtype          = kernels::KvDtype::F16;
    kernels::KvDtype  v_dtype          = kernels::KvDtype::F16;
    bool              causal           = true;
};

struct AttentionScratchBuffers {
    void*  q_f16         = nullptr; // [T, n_head_q_local * head_dim] FP16
    void*  k_f16         = nullptr; // [T, n_head_kv_local * head_dim] FP16
    void*  v_f16         = nullptr; // [T, n_head_kv_local * head_dim] FP16
    void*  gate_f16      = nullptr; // Optional [T, n_head_q_local * head_dim] FP16
    void*  attn_out_f16  = nullptr; // [T, n_head_q_local * head_dim] FP16
    void*  gemm_scratch  = nullptr; // Split-K scratch for QKVG / W_o
    size_t gemm_bytes    = 0;
    void*  fa2_scratch   = nullptr; // Split-KV scratch for PagedFA2
    size_t fa2_bytes     = 0;
};

struct AttentionForwardInputs {
    const void*                x_norm_f16      = nullptr; // [T, H] FP16
    float*                     out_partial_f32 = nullptr; // [T, H] FP32
    void*                      k_pool_dev      = nullptr;
    void*                      v_pool_dev      = nullptr;
    const runtime::StepParams* step_params_dev = nullptr;
    const int32_t*             block_table_dev = nullptr; // Explicit override (Full or SWA ring table)
    const int32_t*             write_slots_dev = nullptr;
    const int32_t*             positions_dev   = nullptr;
    const uint32_t*            tree_mask_dev   = nullptr;
    uint32_t                   T               = 0;
    uint32_t                   n_kv            = 0;       // Fallback when step_params_dev == nullptr
    uint32_t                   pos_base        = 0;       // Fallback when step_params_dev == nullptr
    uint32_t                   max_n_kv_hint       = 0;   // Fixed hint for static HIP Graph parity
    uint32_t                   split_k_override    = 0;   // 0 = auto, >0 = explicit split-K override
    uint32_t                   fa2_splits_override = 0;   // 0 = auto, >0 = explicit Split-KV override
    ILoRAHook*                 lora_hook           = nullptr;
    bench::RooflineProfiler*   profiler        = nullptr;
    const kernels::GemmPeerPushF16* peer_push_f16 = nullptr; // Optional fused W_o epilogue BAR1 FP16 push+signal (lora_hook == nullptr)
    const kernels::GemmPeerPushQ8*  peer_push_q8  = nullptr; // Optional fused W_o epilogue Q8 BAR1 push (lora_hook == nullptr)
    const uint8_t*                  x_fp8_prequant  = nullptr; // Optional pre-quantized [T, H] OCP FP8 (fused from preceding k_m_turn)
    const float*                    sx_tok_prequant = nullptr; // Optional [T] per-token FP8 scale paired with x_fp8_prequant
    const void*                     far_k_pool_dev  = nullptr; // Optional Elastic KV far-tier K pool (nullptr = disabled, 0 overhead)
    const void*                     far_v_pool_dev  = nullptr; // Optional Elastic KV far-tier V pool (nullptr = disabled, 0 overhead)
    kernels::KvDtype                far_k_dtype     = kernels::KvDtype::Q6;
    kernels::KvDtype                far_v_dtype     = kernels::KvDtype::Q4;
};

struct AttentionBatchedForwardInputs {
    const void*                     x_norm_f16          = nullptr; // [B, H] FP16
    float*                          out_partial_f32     = nullptr; // [B, H] FP32
    void*                           k_pool_dev          = nullptr;
    void*                           v_pool_dev          = nullptr;
    const runtime::BatchStepParams* batch_params_dev    = nullptr;
    uint32_t                        B                   = 0;       // 1..32
    uint32_t                        max_n_kv_hint       = 0;       // Fixed hint for static HIP Graph split-KV
    uint32_t                        split_k_override    = 0;
    uint32_t                        fa2_splits_override = 0;
    ILoRAHook*                      lora_hook           = nullptr;
    bench::RooflineProfiler*        profiler            = nullptr;
    const kernels::GemmPeerPushF16* peer_push_f16       = nullptr;
    const void*                     far_k_pool_dev      = nullptr; // Optional Elastic KV far-tier K pool (nullptr = disabled, 0 overhead)
    const void*                     far_v_pool_dev      = nullptr; // Optional Elastic KV far-tier V pool (nullptr = disabled, 0 overhead)
    kernels::KvDtype                far_k_dtype         = kernels::KvDtype::Q6;
    kernels::KvDtype                far_v_dtype         = kernels::KvDtype::Q4;
};

class AttentionBlock {
public:
    AttentionBlock() noexcept = default;
    AttentionBlock(const AttentionBlockConfig& cfg, const AttentionBlockWeights& weights) noexcept
        : cfg_(cfg), weights_(weights) {}

    [[nodiscard]] core::Status validate() const;

    // Pure-C++ Zone 1 scratch size helpers.
    [[nodiscard]] size_t required_gemm_scratch_bytes(uint32_t T, uint32_t split_k_override = 0) const noexcept;
    [[nodiscard]] size_t required_fa2_scratch_bytes(uint32_t T, uint32_t max_n_kv, bool elastic_kv = false) const noexcept;
    [[nodiscard]] size_t required_fa2_batched_scratch_bytes(uint32_t B, uint32_t max_n_kv, bool elastic_kv = false) const noexcept;

    // Executes local per-rank attention (QKVG -> qkv_prep -> PagedFA2 -> W_o -> optional LoRA).
    [[nodiscard]] core::Status forward_local(
        const runtime::HipStream& stream,
        const AttentionForwardInputs& in,
        const AttentionScratchBuffers& scratch) const;

    // Executes local per-rank batched multi-slot decode attention (B = 1..32) in 1 forward pass.
    [[nodiscard]] core::Status forward_local_batched(
        const runtime::HipStream& stream,
        const AttentionBatchedForwardInputs& in,
        const AttentionScratchBuffers& scratch) const;

    // Deterministic TP AllReduce across ranks for row-parallel W_o output partials.
    [[nodiscard]] static core::Status allreduce_output(
        runtime::TpWorld& tp_world,
        std::span<float* const> rank_partials_f32,
        uint32_t T,
        uint32_t hidden_size,
        uint32_t q8_prefill_threshold = 0u);

    [[nodiscard]] const AttentionBlockConfig&  config() const noexcept { return cfg_; }
    [[nodiscard]] const AttentionBlockWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] bool                         has_local_work() const noexcept { return cfg_.n_head_q_local > 0u; }

private:
    AttentionBlockConfig  cfg_{};
    AttentionBlockWeights weights_{};
};

} // namespace valinor::engine::blocks
