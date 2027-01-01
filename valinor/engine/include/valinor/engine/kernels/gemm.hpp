#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace valinor::engine::kernels {

// Returns true when `quant` was compiled into the active GPU kernel registry
// (honors -DVALINOR_QUANTS=ALL or semicolon-separated subset).
[[nodiscard]] bool is_quant_compiled(QuantId quant) noexcept;

// Pure-C++ deterministic split-K selector (Zone 1 testable).
// For decode (T <= 16), chooses split_k in [1, min(n_col_tiles, 16)] (or honors
// split_k_override clamped to [1, min(n_col_tiles, 32)]). For prefill (T > 16),
// always returns 1.
[[nodiscard]] uint32_t select_gemm_split_k(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override = 0) noexcept;

// Exact scratch size in bytes for deterministic split-K partials (allocated once
// inside ActivationScratch; zero mid-run hipMalloc).
[[nodiscard]] size_t gemm_required_scratch_bytes(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override = 0) noexcept;

// Exact scratch size in bytes for fused SwiGLU (gate + up partials when split_k > 1).
[[nodiscard]] size_t gemm_swiglu_required_scratch_bytes(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override = 0) noexcept;

// Maximum number of shared-input matrices fused in a single gemm_multi_f16_in_f16_out launch.
inline constexpr uint32_t kMaxMultiGemmMats = 12u;

// Exact scratch size in bytes for fused 3-mat (Q+K+V) or 4-mat (Q+K+V+gate) projection.
[[nodiscard]] size_t gemm_qkvg_required_scratch_bytes(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t N_v,
    uint32_t N_gate,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override = 0) noexcept;

// Exact scratch size in bytes for fused multi-matrix projection (up to kMaxMultiGemmMats matrices).
[[nodiscard]] size_t gemm_multi_required_scratch_bytes(
    std::span<const uint32_t> rows_list,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override = 0) noexcept;

// Single-matrix quantized GEMM: Y[T, N] (FP32) = X[T, K] (FP16) @ W[N, K]^T (+ Y if accumulate).
[[nodiscard]] core::Status gemm_f16_in_f32_out(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    float* y_f32,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    bool accumulate = false,
    uint32_t split_k_override = 0,
    bool allow_gfx12_fp8 = true);

// Epilogue dual-write + hardware BAR1 signal config for T <= 16 TP=2 decode/verify GEMMs
// (W_o, W_down, DFlash2 fc/conv_proj): writes 128-bit coalesced FP16 directly to peer BAR1 inbox
// while remaining WGs still compute on GDDR6, eliminating 104 standalone push launches/update!
struct GemmPeerPushF16 {
    void*                      peer_dst_f16       = nullptr; // Uncached BAR1 peer [T, N] FP16 buffer
    uint32_t*                  local_done_counter = nullptr; // Local WG atomic completion counter (reset by last WG)
    uint64_t*                  peer_signal_dev    = nullptr; // Uncached BAR1 peer signal counter
    const runtime::StepParams* step_params_dev    = nullptr; // Carries monotonic step_seq
    uint32_t                   phase_id           = 0u;      // Sublayer phase ID in [1, 4095]
    bool                       local_also_f16     = false;   // Also store local y_out as FP16 (halves local DRAM traffic!)
};

// Epilogue symmetric per-32 Q8 quantize + 128-bit coalesced BAR1 peer push for T > 128 TP=2 prefill
// (W_o, W_down): eliminates 54.5 MB FP32 round-trip and overlaps ~90% of BAR1 traffic with WMMA!
struct GemmPeerPushQ8 {
    int8_t*                    local_dst_q        = nullptr; // Local cached [T, N] INT8 buffer
    uint16_t*                  local_dst_scales   = nullptr; // Local cached [T, N/32] FP16 scales
    int8_t*                    peer_dst_q         = nullptr; // Uncached BAR1 peer [T, N] INT8 buffer
    uint16_t*                  peer_dst_scales    = nullptr; // Uncached BAR1 peer [T, N/32] FP16 scales
    uint32_t*                  local_done_counter = nullptr; // Optional atomic WG completion counter (reset to 0 by last WG)
    uint64_t*                  peer_signal_dev    = nullptr; // Optional peer uncached BAR1 signal word
    const runtime::StepParams* step_params_dev    = nullptr; // Reads step_seq for (step_seq << 12 | phase_id)
    uint32_t                   phase_id           = 0u;
};

// Pure-C++ Zone 1 eligibility predicates for fused GEMM epilogue peer-push paths.
[[nodiscard]] bool can_fuse_gemm_peer_push_f16(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    bool accumulate = false,
    uint32_t split_k_override = 0) noexcept;

[[nodiscard]] bool can_fuse_gemm_prefill_peer_push_f16(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    bool accumulate = false) noexcept;

[[nodiscard]] bool can_fuse_gemm_peer_push_q8(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    bool accumulate = false) noexcept;

[[nodiscard]] bool can_fuse_gemm_prefill_128_peer_push_q8(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    bool accumulate = false) noexcept;

// RDNA 4 (gfx12) native OCP FP8 E4M3FN WMMA prefill path (ADR-0003, Gate G1C / WP 1D.2):
// Pure-C++ Zone 1 scratch sizing, eligibility predicate, and Tier-1 runtime kill switches.
inline constexpr uint32_t kGfx12NativeWmmaMinTokens = 128u;

[[nodiscard]] inline constexpr uint32_t gfx12_act_fp8_padded_tokens(uint32_t T) noexcept {
    return (T == 0u) ? 0u : ((T + 127u) & ~127u);
}

[[nodiscard]] size_t gfx12_act_fp8_required_bytes(uint32_t T, uint32_t K) noexcept;
[[nodiscard]] size_t gfx12_act_fp8_sx_offset(uint32_t T, uint32_t K) noexcept;
[[nodiscard]] bool   is_gfx12_device(int device_id) noexcept;

[[nodiscard]] bool is_gfx12_native_prefill_quant(QuantId quant) noexcept;

[[nodiscard]] bool can_use_gfx12_native_prefill(
    QuantId quant,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    size_t scratch_bytes,
    bool enabled,
    bool is_gfx12_device) noexcept;

void               set_gfx12_native_wmma_enabled(bool enabled) noexcept;
[[nodiscard]] bool is_gfx12_native_wmma_enabled() noexcept;

void               set_gfx12_tiled_act_enabled(bool enabled) noexcept;
[[nodiscard]] bool is_gfx12_tiled_act_enabled() noexcept;

// Move-only RAII scope guard for clean A/B toggling (e.g. Layer-2 parity tests).
class ScopedGfx12NativeWmma {
public:
    explicit ScopedGfx12NativeWmma(bool enabled) noexcept
        : prev_(is_gfx12_native_wmma_enabled()) {
        set_gfx12_native_wmma_enabled(enabled);
    }
    ~ScopedGfx12NativeWmma() noexcept {
        set_gfx12_native_wmma_enabled(prev_);
    }
    ScopedGfx12NativeWmma(const ScopedGfx12NativeWmma&)            = delete;
    ScopedGfx12NativeWmma& operator=(const ScopedGfx12NativeWmma&) = delete;

private:
    bool prev_ = false;
};

// RAII scope guard for clean A/B toggling of WP 1D.2 contiguous-tiled x_fp8 activations.
class ScopedGfx12TiledAct {
public:
    explicit ScopedGfx12TiledAct(bool enabled) noexcept
        : prev_(is_gfx12_tiled_act_enabled()) {
        set_gfx12_tiled_act_enabled(enabled);
    }
    ~ScopedGfx12TiledAct() noexcept {
        set_gfx12_tiled_act_enabled(prev_);
    }
    ScopedGfx12TiledAct(const ScopedGfx12TiledAct&)            = delete;
    ScopedGfx12TiledAct& operator=(const ScopedGfx12TiledAct&) = delete;

private:
    bool prev_ = false;
};

// Fused decode GEMM + 128-bit BAR1 FP16 peer write + atomic signal.
// Automatically falls back to standard gemm_f16_in_f32_out + launch_push_peer_and_signal_f32_to_f16
// when !can_fuse_gemm_peer_push_f16 (requiring local_also_f16 == false on fallback).
[[nodiscard]] core::Status gemm_f16_in_f32_out_peer_push_f16(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    float* y_f32,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    const GemmPeerPushF16& peer,
    bool accumulate = false,
    uint32_t split_k_override = 0);

// Fused prefill GEMM + per-32 Q8 quantize + 128-bit BAR1 peer push.
// Automatically falls back to standard gemm_f16_in_f32_out + launch_push_peer_q8 when !can_fuse_gemm_peer_push_q8.
[[nodiscard]] core::Status gemm_f16_in_f32_out_peer_push_q8(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    float* y_f32,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    const GemmPeerPushQ8& peer,
    bool accumulate = false,
    uint32_t split_k_override = 0);

// Single-matrix quantized GEMM: Y[T, N] (FP16) = X[T, K] (FP16) @ W[N, K]^T (+ Y if accumulate).
// When relu2_epilogue == true (requires T <= 16, !accumulate, split_k == 1), fuses ReLU^2 directly into the store!
[[nodiscard]] core::Status gemm_f16_in_f16_out(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    void* y_f16,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    bool accumulate = false,
    uint32_t split_k_override = 0,
    bool allow_gfx12_fp8 = true,
    bool relu2_epilogue = false);

// Fused SwiGLU: Y[T, N] (FP16) = silu(X @ W_gate^T) * (X @ W_up^T).
// Supports BOTH homogeneous fast path (W_gate.quant == W_up.quant) AND
// workgroup-uniform mixed-quant single-launch fusion (W_gate.quant != W_up.quant).
[[nodiscard]] core::Status gemm_swiglu_f16_in_f16_out(
    const runtime::HipStream& stream,
    const WeightTensor& W_gate,
    const WeightTensor& W_up,
    const void* x_f16,
    void* y_f16,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    uint32_t split_k_override = 0,
    const uint8_t* x_fp8_prequant = nullptr,
    const float* sx_tok_prequant = nullptr);

// Fused 3-mat (Q+K+V) or 4-mat (Q+K+V+gate) single-launch projection.
// Supports BOTH homogeneous fast path AND workgroup-uniform mixed-quant single-launch fusion.
[[nodiscard]] core::Status gemm_qkvg_f16_in_f16_out(
    const runtime::HipStream& stream,
    const WeightTensor& W_q,
    const WeightTensor& W_k,
    const WeightTensor& W_v,
    const WeightTensor* W_gate_opt,
    const void* x_f16,
    void* y_q,
    void* y_k,
    void* y_v,
    void* y_gate_opt,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    uint32_t split_k_override = 0,
    const uint8_t* x_fp8_prequant = nullptr,
    const float* sx_tok_prequant = nullptr);

// Fused multi-matrix single-launch projection (1..kMaxMultiGemmMats matrices sharing X[T, K] FP16).
// Supports BOTH homogeneous fast path AND workgroup-uniform mixed-quant single-launch fusion.
[[nodiscard]] core::Status gemm_multi_f16_in_f16_out(
    const runtime::HipStream& stream,
    std::span<const WeightTensor* const> weights,
    const void* x_f16,
    std::span<void* const> outs,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    uint32_t split_k_override = 0,
    const uint8_t* x_fp8_prequant = nullptr,
    const float* sx_tok_prequant = nullptr);

// Embedding lookup directly from RdnaTile32x256 repacked W_embd into FP32 residual stream:
//   out_f32[t * K + k] = dequant(W_embd[token_ids_dev[t], k]) * scale
[[nodiscard]] core::Status embed_lookup_repacked(
    const runtime::HipStream& stream,
    const WeightTensor& W_embd,
    const int32_t* token_ids_dev,
    uint32_t T,
    float* out_f32,
    float scale = 1.0f);

// Pre-loads the HIP code object for a compiled quant TU (or splitk_reduce) onto stream.device_id() during load.
[[nodiscard]] core::Status preload_quant_module(
    const runtime::HipStream& stream,
    QuantId quant);

[[nodiscard]] core::Status preload_splitk_reduce_module(const runtime::HipStream& stream);

} // namespace valinor::engine::kernels
