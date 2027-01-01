#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace valinor::engine::kernels {

// ---------------------------------------------------------------------------
// Golden Pure-C++20 CPU Reference Implementations (Zone 1 & Layer 2 Parity)
// ---------------------------------------------------------------------------

// 1. Reference k_m_turn (FP64 internal accumulation for norm precision)
void cpu_reference_m_turn(
    std::span<float> residual_f32,
    std::span<const float> delta_f32,       // empty => no delta add
    std::span<const float> post_norm_w_f32, // empty => no post-norm
    std::span<uint16_t> tap_out_f16,        // empty => skip f16 tap
    std::span<float> tap_out_f32,           // empty => skip f32 tap
    std::span<const float> pre_norm_w_f32,  // empty => no pre-norm
    std::span<uint16_t> norm_out_f16,       // empty => skip norm output
    uint32_t T,
    uint32_t H,
    float rms_eps,
    bool capture_taps);

// 2. Reference logit scale + softcap
void cpu_reference_logit_scale_softcap(
    std::span<float> logits_f32,
    float logit_scale,
    float softcap);

// 3. Reference k_qkv_prep (per-head Q/K RMSNorm + NeoX/Interleaved RoPE + paged KV scatter)
[[nodiscard]] core::Status cpu_reference_qkv_prep(
    std::span<const uint16_t> q_in_f16,
    std::span<const uint16_t> k_in_f16,
    std::span<const uint16_t> v_in_f16,
    std::span<uint16_t> q_out_f16,
    std::span<uint8_t> k_pool,
    std::span<uint8_t> v_pool,
    std::span<const float> q_norm_w_f32,
    std::span<const float> k_norm_w_f32,
    std::span<const int32_t> block_table,
    std::span<const int32_t> write_slots,  // empty => pos_base + t
    std::span<const int32_t> positions,    // empty => write_slot or pos_base + t
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t pos_base,
    uint32_t swa_ring_blocks,
    float rms_eps,
    float freq_base,
    float freq_scale,
    RopeMode rope_mode,
    KvDtype k_dtype,
    KvDtype v_dtype);

// 4. Reference Paged Split-Scale FlashAttention (FP64 internal dot/softmax accumulation!)
// Reads quantized K/V directly from paged pools via kv_dequantize_vec_cpu so tolerances
// verify exact kernel fidelity (as well as end-to-end quantized error bounds).
[[nodiscard]] core::Status cpu_reference_paged_attention(
    std::span<const uint16_t> q_f16,
    std::span<const uint8_t> k_pool,
    std::span<const uint8_t> v_pool,
    std::span<const uint16_t> gate_f16_opt, // empty => no gate
    std::span<const int32_t> block_table,
    std::span<const uint32_t> tree_mask,    // empty => no tree mask
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t n_kv,
    uint32_t q_pos_base,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    float scale,
    bool causal,
    KvDtype k_dtype,
    KvDtype v_dtype,
    std::span<float> out_f32);

// 5. Reference k_kv_compact_tail
[[nodiscard]] core::Status cpu_reference_kv_compact_tail(
    std::span<uint8_t> k_pool,
    std::span<uint8_t> v_pool,
    std::span<const int32_t> block_table,
    std::span<const int32_t> accepted_slots,
    uint32_t base_slot,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t swa_ring_blocks,
    KvDtype k_dtype,
    KvDtype v_dtype);

// 6. Reference tp_add_peer (deterministic rank order 0..N-1 + optional post-norm + residual)
void cpu_reference_tp_add_peer(
    std::span<const float* const> partials_f32, // non-empty when inputs are FP32
    std::span<const uint16_t* const> partials_f16, // non-empty when inputs are FP16
    std::span<const float> post_norm_w_f32,
    std::span<float> residual_f32,
    std::span<float> out_f32,
    std::span<uint16_t> out_f16,
    uint32_t T,
    uint32_t H,
    float rms_eps);

// 7. Reference grammar bitmask application
void cpu_reference_apply_grammar_bitmask(
    std::span<float> logits_f32,
    std::span<const uint32_t> bitmask,
    uint32_t T,
    uint32_t vocab_local,
    uint32_t vocab_offset,
    uint32_t vocab_total,
    uint32_t bitmask_stride_words);

// 8. Reference exact split-row VTopK + rank merge
[[nodiscard]] VTopKRow cpu_reference_vtopk_local_row(
    std::span<const float> logits_row,
    uint32_t vocab_offset,
    uint32_t k);

[[nodiscard]] VTopKRow cpu_reference_vtopk_merge_ranks_row(
    std::span<const VTopKRow> rank_rows,
    uint32_t k);

// 9. Reference on-GPU DFS tree rejection + Gumbel-Max sampler (exact Philox4x32 parity)
struct CpuDfsSampleConfig {
    uint64_t step_seq          = 1;
    uint32_t n_nodes           = 1;
    float    temperature       = 0.0f;
    int32_t  top_k             = 0;
    float    top_p             = 1.0f;
    float    min_p             = 0.0f;
    float    typical_p         = 1.0f;
    float    repeat_penalty    = 1.0f;
    int32_t  repeat_last_n     = -1; // -1 => full history, 0 => disabled, >0 => last N tokens
    float    presence_penalty  = 0.0f;
    float    frequency_penalty = 0.0f;
    uint64_t rng_seed          = 0;
    uint64_t rng_counter       = 0;
};

[[nodiscard]] runtime::CoherentMailbox cpu_reference_dfs_reject_sample(
    std::span<const VTopKRow> vtopk_rows,
    std::span<const int32_t> draft_tokens,
    std::span<const int32_t> tree_parent,
    std::span<const float> draft_probs,
    std::span<const int32_t> history_tokens,
    const CpuDfsSampleConfig& cfg);

// 10. Reference row-major matrix-vector multiply (FP64 accumulation) with optional
//     IEEE FP16-input WMMA operand rounding (matching unified T=1..16 Wave32 WMMA).
void cpu_reference_round_fp16_inplace(std::span<double> vec) noexcept;

void cpu_reference_matvec_f64(
    std::span<const float> weights_row_major,
    std::span<const double> x_in,
    std::span<double> y_out,
    uint32_t N,
    uint32_t K,
    bool fp16_wmma_input_rounding = false) noexcept;

} // namespace valinor::engine::kernels
