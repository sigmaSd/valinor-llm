#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstdint>

namespace valinor::engine::kernels {

// ---------------------------------------------------------------------------
// k_m_turn — Single-Launch Fused Layer Boundary (ADR-0004, ADR-0006)
//
// Per token t in [0, T):
//   1. If delta_f32 != nullptr:
//        if post_norm_w_f32 != nullptr:
//          residual[t] += RMSNorm(delta[t], post_norm_w_f32, rms_eps)
//        else:
//          residual[t] += delta[t]
//   2. Tap capture (do_tap = step_params_dev ? (step_params_dev->capture_taps != 0) : capture_taps):
//        if do_tap && tap_out_f16 != nullptr: tap_out_f16[t] = fp16(residual[t])
//        if do_tap && tap_out_f32 != nullptr: tap_out_f32[t] = residual[t]
//   3. Pre-norm + compact FP16 emission (if norm_out_f16 != nullptr):
//        if pre_norm_w_f32 != nullptr:
//          norm_out_f16[t] = fp16(RMSNorm(residual[t], pre_norm_w_f32, rms_eps))
//        else:
//          norm_out_f16[t] = fp16(residual[t])
// ---------------------------------------------------------------------------
struct MTurnParams {
    float*                     residual_f32     = nullptr; // [T, H] FP32 (in/out when delta != nullptr)
    const float*               delta_f32        = nullptr; // Optional [T, H] FP32 (nullptr on layer 0 pre-norm)
    const float*               delta_peer_f32   = nullptr; // Optional [T, H] FP32 BAR1 P2P peer delta (fused TP=2 AllReduce!)
    const void*                delta_peer_f16   = nullptr; // Optional [T, H] FP16 BAR1 P2P peer delta (2x less PCIe/uncached traffic!)
    const int8_t*              delta_local_q8        = nullptr; // Optional [T, H] INT8 local symmetric Q8 partial
    const uint16_t*            delta_local_q8_scales = nullptr; // Optional [ceil(T*H/32)] FP16 scales for delta_local_q8
    const int8_t*              delta_peer_q8         = nullptr; // Optional [T, H] INT8 BAR1 P2P peer Q8 partial (3.76x less PCIe!)
    const uint16_t*            delta_peer_q8_scales  = nullptr; // Optional [ceil(T*H/32)] FP16 scales for delta_peer_q8
    const float*               post_norm_w_f32  = nullptr; // Optional [H] FP32 (e.g. Muse post_attention_norm / post_ffw_norm)
    void*                      tap_out_f16      = nullptr; // Optional [T, H] FP16 drafter tap output
    float*                     tap_out_f32      = nullptr; // Optional [T, H] FP32 drafter tap output
    const float*               pre_norm_w_f32   = nullptr; // Optional [H] FP32 (e.g. ffn_norm / attn_norm / output_norm)
    void*                      norm_out_f16     = nullptr; // Optional [T, H] FP16 output ready for QuantTrait<Q> GEMM
    const runtime::StepParams* step_params_dev  = nullptr; // Optional: reads capture_taps dynamically (static HIP Graph)
    uint32_t                   T                           = 0;
    uint32_t                   H                           = 0;
    float                      rms_eps                     = 1e-6f;
    bool                       capture_taps                = false;   // Used when step_params_dev == nullptr
    bool                       normalize_residual_in_place = false;   // Weightless RMSNorm on residual (Muse embed_norm)
    bool                       peer_first_order            = false;   // When delta_peer_f32 != nullptr: false => delta+peer, true => peer+delta
    bool                       local_delta_is_f16          = false;   // When true: delta_f32 actually points to [T, H] FP16 (from fused GEMM epilogue!)
    bool                       replace_residual            = false;   // When true: r = delta (no residual read; residual_f32 may be nullptr)
    const uint64_t*            wait_signal_dev             = nullptr; // Optional uncached BAR1 signal to acquire-wait before reading delta_peer_f32
    uint32_t                   wait_phase_id               = 0;       // Phase ID paired with StepParams.step_seq
    uint8_t*                   x_fp8_out                   = nullptr; // Optional [T, H] OCP FP8 E4M3FN pre-norm output (gfx12 fused prefill)
    float*                     sx_tok_out                  = nullptr; // Optional [T] per-token FP8 scale (amax / 240.0f) paired with x_fp8_out
};

[[nodiscard]] core::Status launch_m_turn(
    const runtime::HipStream& stream,
    const MTurnParams& params);

// Convenience wrapper: out_f16[t] = fp16(RMSNorm(x_f32[t], norm_w_f32, rms_eps)).
[[nodiscard]] core::Status launch_rmsnorm_f32_to_f16(
    const runtime::HipStream& stream,
    const float* x_f32,
    const float* norm_w_f32,
    void* out_f16,
    uint32_t T,
    uint32_t H,
    float rms_eps = 1e-6f);

// Posted 128-bit BAR1 P2P write: copies `count` FP32 elements from local src_f32
// into peer GPU's peer_dst_f32 (saturates PCIe Gen4/5 x16 posted write bandwidth!).
[[nodiscard]] core::Status launch_push_peer_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count);

// Posted 128-bit BAR1 P2P write: converts `count` FP32 elements from local src_f32
// into FP16 and writes to peer GPU's peer_dst_f16 (unsignaled fallback for non-fused GEMM).
[[nodiscard]] core::Status launch_push_peer_f32_to_f16(
    const runtime::HipStream& stream,
    const float* src_f32,
    void* peer_dst_f16,
    uint64_t count);

// Single-launch symmetric per-32-element subblock INT8 + FP16-scale quantize + coalesced
// 128-bit posted BAR1 P2P write (3.76x less PCIe traffic than FP32, bit-identical r0 == r1!).
struct PushPeerQ8Params {
    const float* src_f32          = nullptr; // Local [count] FP32 partial
    int8_t*      local_dst_q      = nullptr; // Optional local cached INT8 [count]
    uint16_t*    local_dst_scales = nullptr; // Optional local cached FP16 scales [ceil(count/32)]
    int8_t*      peer_dst_q       = nullptr; // Optional peer BAR1 INT8 [count]
    uint16_t*    peer_dst_scales  = nullptr; // Optional peer BAR1 FP16 scales [ceil(count/32)]
    uint64_t     count            = 0;
    uint32_t     max_grid_wgs     = 0;       // 0 = full grid; >0 = capped persistent grid for stream overlap
};

[[nodiscard]] core::Status launch_push_peer_q8(
    const runtime::HipStream& stream,
    const PushPeerQ8Params& params);

// Fused posted 128-bit BAR1 P2P write + system-scope atomic release signal on last WG
// (eliminates 104 standalone signal kernel dispatches per TP=2 decode step!).
[[nodiscard]] core::Status launch_push_peer_and_signal_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id);

// Fused FP32->FP16 128-bit BAR1 P2P write + system-scope atomic release signal (halves PCIe traffic!).
[[nodiscard]] core::Status launch_push_peer_and_signal_f32_to_f16(
    const runtime::HipStream& stream,
    const float* src_f32,
    void* peer_dst_f16,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id);

// System-scope BAR1 atomic peer signal / wait for whole-model TP=2 static HIP Graphs
// (replaces 210 per-layer hipEventRecord/hipStreamWaitEvent/hipGraphLaunch driver calls!).
[[nodiscard]] core::Status launch_signal_peer_u64(
    const runtime::HipStream& stream,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id);

[[nodiscard]] core::Status launch_wait_peer_signal_u64(
    const runtime::HipStream& stream,
    const uint64_t* local_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id);

// Single-graph DENSE_HOST_STREAM coherent SDMA handshake kernels (1 Wave32, 0 spills):
//   - wait_dma spins acquire on dma_done_dev until >= *target_seq_dev (written by async SDMA H2D)
//   - signal_compute stores *target_seq_dev release to comp_done_dev (polled by host to issue next H2D)
[[nodiscard]] core::Status launch_dense_stream_wait_dma(
    const runtime::HipStream& stream,
    const uint64_t* dma_done_dev,
    const uint64_t* target_seq_dev);

[[nodiscard]] core::Status launch_dense_stream_signal_compute(
    const runtime::HipStream& stream,
    uint64_t* comp_done_dev,
    const uint64_t* target_seq_dev);

// Logit epilogue: for each element x in [T, vocab_local]:
//   x = logit_scale * x;
//   if (softcap > 0.0f) x = softcap * tanhf(x / softcap);
[[nodiscard]] core::Status launch_logit_scale_softcap(
    const runtime::HipStream& stream,
    float* logits_f32,
    uint32_t T,
    uint32_t vocab_local,
    float logit_scale = 1.0f,
    float softcap = 0.0f);

// ---------------------------------------------------------------------------
// k_qkv_prep — 1-Launch Fused Q/K RMSNorm + RoPE + Split-Scale Planar Paged KV Write
// ---------------------------------------------------------------------------
enum class RopeMode : uint8_t {
    NeoX        = 0, // Split-half: (i, i + rope_dim / 2)
    Interleaved = 1, // Adjacent pairs: (2i, 2i + 1)
    None        = 2, // NoPE: skip rotary embedding completely (e.g. Muse global full-attention layers)
};

struct QkvPrepParams {
    const void*                q_in_f16        = nullptr; // [T, n_head_q, head_dim] FP16 (may alias q_out_f16)
    const void*                k_in_f16        = nullptr; // [T, n_head_kv, head_dim] FP16
    const void*                v_in_f16        = nullptr; // [T, n_head_kv, head_dim] FP16
    void*                      q_out_f16       = nullptr; // [T, n_head_q, head_dim] FP16
    void*                      k_pool          = nullptr; // Paged K pool (k_dtype)
    void*                      v_pool          = nullptr; // Paged V pool (v_dtype)
    const float*               q_norm_w_f32    = nullptr; // Optional [head_dim] FP32 per-head Q RMSNorm
    const float*               k_norm_w_f32    = nullptr; // Optional [head_dim] FP32 per-head K RMSNorm
    const float*               q_bias_f32      = nullptr; // Optional [n_head_q * head_dim] FP32 Q projection bias
    const float*               k_bias_f32      = nullptr; // Optional [n_head_kv * head_dim] FP32 K projection bias
    const float*               v_bias_f32      = nullptr; // Optional [n_head_kv * head_dim] FP32 V projection bias
    const float*               rope_freqs_f32  = nullptr; // Optional [rope_dim / 2] FP32 per-freq RoPE divisors (Llama-3.2)
    const runtime::StepParams* step_params_dev = nullptr; // Optional: reads pos, kv_block_table_dev, kv_write_slots_dev
    const int32_t*             block_table_dev = nullptr; // Fallback (or override) logical->physical block map
    const int32_t*             write_slots_dev = nullptr; // Optional [T] KV write slots (negative slot skips KV write)
    const int32_t*             positions_dev   = nullptr; // Optional [T] explicit RoPE token positions (for DFS tree depths)
    uint32_t                   T               = 0;
    uint32_t                   n_head_q        = 0;
    uint32_t                   n_head_kv       = 0;
    uint32_t                   head_dim        = 0;       // Multiple of 32, <= 512
    uint32_t                   rope_dim        = 0;       // Even, <= head_dim (0 => head_dim)
    uint32_t                   pos_base        = 0;       // Used when step_params_dev == nullptr
    uint32_t                   swa_ring_blocks = 0;       // 0 => block_table[slot/16]; >0 => block_table[(slot/16) % swa_ring_blocks]
    float                      rms_eps         = 1e-6f;
    float                      freq_base       = 10000.0f;
    float                      freq_scale      = 1.0f;
    RopeMode                   rope_mode       = RopeMode::NeoX;
    KvDtype                    k_dtype         = KvDtype::F16;
    KvDtype                    v_dtype         = KvDtype::F16;
};

[[nodiscard]] core::Status launch_qkv_prep(
    const runtime::HipStream& stream,
    const QkvPrepParams& params);

struct QkvPrepBatchedParams {
    const void*                     q_in_f16         = nullptr; // [B, n_head_q, head_dim] FP16 (may alias q_out_f16)
    const void*                     k_in_f16         = nullptr; // [B, n_head_kv, head_dim] FP16
    const void*                     v_in_f16         = nullptr; // [B, n_head_kv, head_dim] FP16
    void*                           q_out_f16        = nullptr; // [B, n_head_q, head_dim] FP16
    void*                           k_pool           = nullptr; // Paged K pool (k_dtype)
    void*                           v_pool           = nullptr; // Paged V pool (v_dtype)
    const float*                    q_norm_w_f32     = nullptr; // Optional [head_dim] FP32
    const float*                    k_norm_w_f32     = nullptr; // Optional [head_dim] FP32
    const float*                    q_bias_f32       = nullptr; // Optional [n_head_q * head_dim] FP32
    const float*                    k_bias_f32       = nullptr; // Optional [n_head_kv * head_dim] FP32
    const float*                    v_bias_f32       = nullptr; // Optional [n_head_kv * head_dim] FP32
    const float*                    rope_freqs_f32   = nullptr; // Optional [rope_dim / 2] FP32 per-freq RoPE divisors
    const runtime::BatchStepParams* batch_params_dev = nullptr; // Device BatchStepParams (positions, write pages/offsets)
    uint32_t                        B                = 0;       // Active batch size (1..32)
    uint32_t                        n_head_q         = 0;
    uint32_t                        n_head_kv        = 0;
    uint32_t                        head_dim         = 0;       // Multiple of 32, <= 512
    uint32_t                        rope_dim         = 0;       // Even, <= head_dim (0 => head_dim)
    bool                            is_swa           = false;   // Selects swa_write_pages vs full_write_pages
    float                           rms_eps          = 1e-6f;
    float                           freq_base        = 10000.0f;
    float                           freq_scale       = 1.0f;
    RopeMode                        rope_mode        = RopeMode::NeoX;
    KvDtype                         k_dtype          = KvDtype::F16;
    KvDtype                         v_dtype          = KvDtype::F16;
};

[[nodiscard]] core::Status launch_qkv_prep_batched(
    const runtime::HipStream& stream,
    const QkvPrepBatchedParams& params);

// ---------------------------------------------------------------------------
// k_loop_iter_condition — Zero-Spill Wave32 Per-Iteration Looping Adapter Kernel
//   Fuses optional entry save, residual input mixing, per-iter RMSNorm, per-iter
//   residual scaling, low-rank down/up residual adapter, and next-layer pre-norm!
// ---------------------------------------------------------------------------
struct LoopIterConditionParams {
    float*       residual_f32    = nullptr; // [T, H] FP32 (in/out)
    float*       save_entry_f32  = nullptr; // Optional [T, H] FP32: saves residual_f32 before conditioning
    const float* entry_f32       = nullptr; // Optional [T, H] FP32: loop-entry residual for input mixing
    float*       scratch_x_f32   = nullptr; // Required [T, H] FP32 when down_w/up_w low-rank adapter active
    const float* mix_vec_f32     = nullptr; // Optional [H] FP32 per-channel input mix alpha
    float        mix_scalar      = 0.0f;    // Scalar input mix alpha (used when mix_vec_f32 == nullptr)
    const float* iter_norm_w_f32 = nullptr; // Optional [H] FP32 per-iteration RMSNorm gain
    const float* scale_vec_f32   = nullptr; // Optional [H] FP32 per-channel residual scale
    float        scale_scalar    = 1.0f;    // Scalar residual scale (used when scale_vec_f32 == nullptr)
    const float* down_w_f32      = nullptr; // Optional [rank, H] FP32 low-rank down projection
    const float* up_w_f32        = nullptr; // Optional [H, rank] FP32 low-rank up projection
    uint32_t     rank            = 0u;      // Low-rank dim (0 => disabled)
    const float* pre_norm_w_f32  = nullptr; // Optional [H] FP32 next-layer pre-attn RMSNorm weight
    void*        norm_out_f16    = nullptr; // Optional [T, H] FP16 re-normalized output for next Attention
    uint32_t     T               = 0u;
    uint32_t     H               = 0u;
    float        rms_eps         = 1e-5f;
    float        iter_rms_eps    = 1e-5f;
};

[[nodiscard]] core::Status launch_loop_iter_condition(
    const runtime::HipStream& stream,
    const LoopIterConditionParams& params);

// Elementwise in-place SwiGLU activation on FP16 buffers:
//   gate_inout_f16[i] = fp16(silu(fp32(gate_inout_f16[i])) * fp32(up_f16[i]))
[[nodiscard]] core::Status launch_swiglu_mul_f16(
    const runtime::HipStream& stream,
    void* gate_inout_f16,
    const void* up_f16,
    uint64_t count);

// Pre-loads the fused_ops HIP code object onto stream.device_id() during model load.
[[nodiscard]] core::Status preload_fused_ops_module(const runtime::HipStream& stream);

} // namespace valinor::engine::kernels
