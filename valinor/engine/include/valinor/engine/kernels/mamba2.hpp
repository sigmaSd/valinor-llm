#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace valinor::engine::kernels {

// ---------------------------------------------------------------------------
// Clean-Room Mamba-2 / Nemotron-H Selective State-Space Kernel Contract
//   - Wave32-only RDNA3 (gfx11) & RDNA4 (gfx12), 0 B VGPR spill, 0 GPU atomicAdd
//   - Exact match for Cascade-3 (nemotron_h_moe):
//       d_model=2688, n_heads=64, head_dim=64, d_inner=4096, d_state=128,
//       n_groups=8, d_conv=4, rms_eps=1e-5, norm_before_gate=false, A = -exp(A_log) < 0
//   - Unbounded slab-streaming Chunked SSD prefill (Q = 64) with subtraction-free
//     segsum decays (immune to extreme Cascade-3 A values down to -1752)
//   - Fused decode / linear-chain / DFS speculative tree verify (T = 1..16)
//   - Multi-slot batched decode (B = 1..32, static HIP Graph compatible)
//   - O(1) K-tail speculative commit replay (0 ULP state parity with 1-by-1 decode)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kMamba2SsdChunkSize      = 64u;
inline constexpr uint32_t kMamba2DefaultSlabChunks = 8u;   // 512 tokens per bounded SSD slab
inline constexpr uint32_t kMamba2MaxSlabChunks     = 32u;  // Max chunks per slab (s_chunk_decay LDS cap)
inline constexpr uint32_t kMamba2MinConvKernel     = 2u;
inline constexpr uint32_t kMamba2MaxConvKernel     = 8u;
inline constexpr uint32_t kMamba2MaxSpecNodes      = 16u;
inline constexpr uint32_t kMamba2MaxStateDim       = 256u;

struct Mamba2Config {
    uint32_t d_model          = 0u;
    uint32_t n_heads          = 0u;   // Local SSM heads on this TP rank
    uint32_t head_dim         = 0u;   // Per-head value dimension P (e.g. 64)
    uint32_t d_state          = 0u;   // State dimension N (e.g. 128)
    uint32_t n_groups         = 0u;   // Local B/C/norm groups G (e.g. 8 or 4)
    uint32_t d_conv           = 4u;   // Causal depthwise conv1d kernel size (e.g. 4)
    float    rms_eps          = 1e-5f;
    bool     norm_before_gate = false; // false => GroupRMSNorm(y * silu(z)), true => GroupRMSNorm(y) * silu(z)

    [[nodiscard]] constexpr uint32_t d_inner() const noexcept {
        return n_heads * head_dim;
    }
    [[nodiscard]] constexpr uint32_t heads_per_group() const noexcept {
        return (n_groups > 0u) ? (n_heads / n_groups) : 0u;
    }
    [[nodiscard]] constexpr uint32_t group_size() const noexcept {
        return (n_groups > 0u) ? (d_inner() / n_groups) : 0u;
    }
    [[nodiscard]] constexpr uint32_t conv_dim() const noexcept {
        return d_inner() + 2u * n_groups * d_state;
    }
    [[nodiscard]] constexpr uint32_t proj_dim() const noexcept {
        return d_inner() + conv_dim() + n_heads;
    }
    [[nodiscard]] constexpr uint32_t conv_hist() const noexcept {
        return (d_conv > 1u) ? (d_conv - 1u) : 0u;
    }
    [[nodiscard]] constexpr uint64_t conv_state_elems() const noexcept {
        return static_cast<uint64_t>(conv_hist()) * static_cast<uint64_t>(conv_dim());
    }
    [[nodiscard]] constexpr uint64_t ssm_state_elems() const noexcept {
        return static_cast<uint64_t>(n_heads) *
               static_cast<uint64_t>(head_dim) *
               static_cast<uint64_t>(d_state);
    }
    [[nodiscard]] constexpr uint64_t conv_state_bytes() const noexcept {
        return conv_state_elems() * sizeof(float);
    }
    [[nodiscard]] constexpr uint64_t ssm_state_bytes() const noexcept {
        return ssm_state_elems() * sizeof(float);
    }

    [[nodiscard]] core::Status validate() const;
};

// Pure-C++ Zone 1 bounded SSD slab scratch layout (256B-aligned offsets).
struct Mamba2SsdScratchLayout {
    uint32_t slab_chunks      = 0u;
    uint32_t slab_tokens      = 0u;
    size_t   conv_out_off     = 0u; // [slab_tokens, conv_dim] FP32
    size_t   dt_off           = 0u; // [slab_tokens, n_heads] FP32
    size_t   a_off            = 0u; // [slab_tokens, n_heads] FP32 (dt * A)
    size_t   chunk_states_off = 0u; // [slab_chunks, n_heads, head_dim, d_state] FP32
    size_t   y_pre_norm_off   = 0u; // [slab_tokens, d_inner] FP32
    size_t   total_bytes      = 0u;
};

// Pure-C++ Zone 1 decode / speculative-step scratch layout (256B-aligned offsets).
struct Mamba2StepScratchLayout {
    uint32_t T              = 0u;
    size_t   conv_out_off   = 0u; // [T, conv_dim] FP32
    size_t   y_pre_norm_off = 0u; // [T, d_inner] FP32
    size_t   total_bytes    = 0u;
};

[[nodiscard]] Mamba2SsdScratchLayout compute_mamba2_ssd_scratch_layout(
    const Mamba2Config& cfg,
    uint32_t T,
    uint32_t max_slab_chunks = kMamba2DefaultSlabChunks) noexcept;

[[nodiscard]] Mamba2StepScratchLayout compute_mamba2_step_scratch_layout(
    const Mamba2Config& cfg,
    uint32_t T) noexcept;

[[nodiscard]] size_t mamba2_step_required_scratch_bytes(
    const Mamba2Config& cfg,
    uint32_t T) noexcept;

[[nodiscard]] size_t mamba2_batched_required_scratch_bytes(
    const Mamba2Config& cfg,
    uint32_t B) noexcept;

[[nodiscard]] size_t mamba2_prefill_required_scratch_bytes(
    const Mamba2Config& cfg,
    uint32_t T,
    uint32_t max_slab_chunks = kMamba2DefaultSlabChunks) noexcept;

[[nodiscard]] size_t mamba2_required_scratch_bytes(
    const Mamba2Config& cfg,
    uint32_t max_T,
    uint32_t max_slab_chunks = kMamba2DefaultSlabChunks) noexcept;

[[nodiscard]] size_t mamba2_commit_tail_required_scratch_bytes(
    const Mamba2Config& cfg,
    uint32_t max_accepted = kMamba2MaxSpecNodes) noexcept;

[[nodiscard]] size_t mamba2_spec_tail_conv_bytes(
    const Mamba2Config& cfg,
    uint32_t max_nodes = kMamba2MaxSpecNodes) noexcept;

[[nodiscard]] size_t mamba2_spec_tail_dt_bytes(
    const Mamba2Config& cfg,
    uint32_t max_nodes = kMamba2MaxSpecNodes) noexcept;

[[nodiscard]] size_t mamba2_spec_tail_total_bytes(
    const Mamba2Config& cfg,
    uint32_t max_nodes = kMamba2MaxSpecNodes) noexcept;

// ---------------------------------------------------------------------------
// GPU Kernel Parameter Structs
// ---------------------------------------------------------------------------

// Fused decode / linear-chain / speculative DFS tree step (T in [1, 16]).
struct Mamba2StepParams {
    Mamba2Config   cfg{};
    const void*    proj_f16           = nullptr; // [T, proj_dim] FP16: [z, x, B, C, dt_raw]
    const float*   conv_w_f32         = nullptr; // [conv_dim, d_conv] FP32 (k=0 oldest .. d_conv-1 newest)
    const float*   conv_bias_f32      = nullptr; // Optional [conv_dim] FP32
    const float*   A_f32              = nullptr; // [n_heads] FP32 (negative -exp(A_log))
    const float*   D_f32              = nullptr; // [n_heads] FP32 skip connection
    const float*   dt_bias_f32        = nullptr; // Optional [n_heads] FP32
    const float*   norm_w_f32         = nullptr; // [d_inner] FP32 group-contiguous [n_groups, group_size]
    float*         conv_state_f32     = nullptr; // [d_conv - 1, conv_dim] FP32
    float*         ssm_state_f32      = nullptr; // [n_heads, head_dim, d_state] FP32
    void*          y_norm_f16         = nullptr; // [T, d_inner] FP16
    void*          scratch            = nullptr;
    size_t         scratch_bytes      = 0u;
    uint32_t       T                  = 0u;      // 1..16
    const int32_t* tree_parents_dev   = nullptr; // Optional [T] DFS parents (root=-1, i>0: 0<=p<i)
    bool           update_state       = true;    // false => speculative verify (keeps anchor state untouched)
    uint16_t*      spec_tail_conv_f16 = nullptr; // Optional [T, conv_dim] FP16 K-tail capture
    uint16_t*      spec_tail_dt_f16   = nullptr; // Optional [T, n_heads] FP16 K-tail capture
};

// Fused multi-slot batched decode (B in [1, 32], static HIP Graph compatible).
struct Mamba2BatchedDecodeParams {
    Mamba2Config    cfg{};
    const void*     proj_f16                = nullptr; // [B, proj_dim] FP16
    const float*    conv_w_f32              = nullptr; // [conv_dim, d_conv] FP32
    const float*    conv_bias_f32           = nullptr; // Optional [conv_dim] FP32
    const float*    A_f32                   = nullptr; // [n_heads] FP32
    const float*    D_f32                   = nullptr; // [n_heads] FP32
    const float*    dt_bias_f32             = nullptr; // Optional [n_heads] FP32
    const float*    norm_w_f32              = nullptr; // [d_inner] FP32
    float*          conv_state_pool_f32     = nullptr; // Base ptr for layer at seq 0
    float*          ssm_state_pool_f32      = nullptr; // Base ptr for layer at seq 0
    uint64_t        state_seq_stride_floats = 0u;      // Float stride between consecutive seq slots
    const uint32_t* seq_ids_dev             = nullptr; // [B] device seq IDs
    void*           y_norm_f16              = nullptr; // [B, d_inner] FP16
    void*           scratch                 = nullptr;
    size_t          scratch_bytes           = 0u;
    uint32_t        B                       = 0u;      // 1..32
};

// Bounded slab-streaming Chunked SSD prefill (arbitrary T >= 1, chunk size Q = 64).
struct Mamba2PrefillParams {
    Mamba2Config cfg{};
    const void*  proj_f16        = nullptr; // [T, proj_dim] FP16
    const float* conv_w_f32      = nullptr; // [conv_dim, d_conv] FP32
    const float* conv_bias_f32   = nullptr; // Optional [conv_dim] FP32
    const float* A_f32           = nullptr; // [n_heads] FP32
    const float* D_f32           = nullptr; // [n_heads] FP32
    const float* dt_bias_f32     = nullptr; // Optional [n_heads] FP32
    const float* norm_w_f32      = nullptr; // [d_inner] FP32
    float*       conv_state_f32  = nullptr; // [d_conv - 1, conv_dim] FP32
    float*       ssm_state_f32   = nullptr; // [n_heads, head_dim, d_state] FP32
    void*        y_norm_f16      = nullptr; // [T, d_inner] FP16
    void*        scratch         = nullptr;
    size_t       scratch_bytes   = 0u;
    uint32_t     T               = 0u;      // Arbitrary >= 1
    uint32_t     max_slab_chunks = kMamba2DefaultSlabChunks;
};

// O(1) K-tail speculative commit replay (advances anchor state along accepted_slots[0..n_accepted-1]).
struct Mamba2CommitTailParams {
    Mamba2Config    cfg{};
    const uint16_t* spec_tail_conv_f16 = nullptr; // [recorded_T, conv_dim] FP16
    const uint16_t* spec_tail_dt_f16   = nullptr; // [recorded_T, n_heads] FP16
    const int32_t*  accepted_slots_dev = nullptr; // [n_accepted] device indices into [0, recorded_T)
    const float*    conv_w_f32         = nullptr; // [conv_dim, d_conv] FP32
    const float*    conv_bias_f32      = nullptr; // Optional [conv_dim] FP32
    const float*    A_f32              = nullptr; // [n_heads] FP32
    const float*    dt_bias_f32        = nullptr; // Optional [n_heads] FP32
    float*          conv_state_f32     = nullptr; // [d_conv - 1, conv_dim] FP32 (in/out)
    float*          ssm_state_f32      = nullptr; // [n_heads, head_dim, d_state] FP32 (in/out)
    void*           scratch            = nullptr; // >= n_accepted * conv_dim * sizeof(float)
    size_t          scratch_bytes      = 0u;
    uint32_t        n_accepted         = 0u;      // 1..16
};

// Per-layer static descriptor for batched all-layer speculative commit replay (46 launches -> 2!).
struct Mamba2CommitTailLayerDesc {
    const uint16_t* spec_tail_conv_f16  = nullptr; // [recorded_T, conv_dim] FP16
    const uint16_t* spec_tail_dt_f16    = nullptr; // [recorded_T, n_heads] FP16
    const float*    conv_w_f32          = nullptr; // [conv_dim, d_conv] FP32
    const float*    conv_bias_f32       = nullptr; // Optional [conv_dim] FP32
    const float*    A_f32               = nullptr; // [n_heads] FP32
    const float*    dt_bias_f32         = nullptr; // Optional [n_heads] FP32
    float*          conv_state_base_f32 = nullptr; // Seq-0 conv_state base for this layer
    float*          ssm_state_base_f32  = nullptr; // Seq-0 ssm_state base for this layer
};

struct Mamba2CommitTailBatchedParams {
    Mamba2Config                     cfg{};
    const Mamba2CommitTailLayerDesc* layers_dev              = nullptr; // [n_layers] device descriptors
    const int32_t*                   accepted_slots_dev      = nullptr; // [n_accepted] device slot indices
    void*                            conv_out_scratch        = nullptr; // >= n_layers * align256(n_acc * conv_dim * 4)
    size_t                           conv_out_scratch_bytes  = 0u;
    uint64_t                         state_seq_stride_floats = 0u;      // Float stride between sequence slots
    uint32_t                         seq_id                  = 0u;
    uint32_t                         n_layers                = 0u;
    uint32_t                         n_accepted              = 0u;      // 1..16
};

// ---------------------------------------------------------------------------
// GPU Kernel Launchers (validated host wrappers in mamba2_dispatch.cpp)
// ---------------------------------------------------------------------------
[[nodiscard]] core::Status launch_mamba2_decode_step(
    const runtime::HipStream& stream,
    const Mamba2StepParams& params);

[[nodiscard]] core::Status launch_mamba2_batched_decode(
    const runtime::HipStream& stream,
    const Mamba2BatchedDecodeParams& params);

[[nodiscard]] core::Status launch_mamba2_prefill_ssd(
    const runtime::HipStream& stream,
    const Mamba2PrefillParams& params);

[[nodiscard]] core::Status launch_mamba2_commit_tail(
    const runtime::HipStream& stream,
    const Mamba2CommitTailParams& params);

[[nodiscard]] core::Status launch_mamba2_commit_tail_batched(
    const runtime::HipStream& stream,
    const Mamba2CommitTailBatchedParams& params);

[[nodiscard]] core::Status preload_mamba2_module(const runtime::HipStream& stream);

// ---------------------------------------------------------------------------
// Golden Pure-C++20 CPU Reference Implementations (Zone 1 & Layer 2 Parity)
//   Uses FP64 accumulation for conv1d, SSM recurrence, and GroupRMSNorm while
//   honoring exact FP16 input/output boundaries.
// ---------------------------------------------------------------------------
[[nodiscard]] core::Status mamba2_reference_cpu(
    const Mamba2Config& cfg,
    std::span<const uint16_t> proj_f16,
    std::span<const float> conv_w_f32,
    std::span<const float> conv_bias_f32, // empty => no bias
    std::span<const float> A_f32,
    std::span<const float> D_f32,
    std::span<const float> dt_bias_f32,   // empty => no dt bias
    std::span<const float> norm_w_f32,
    std::span<float> conv_state_f32,
    std::span<float> ssm_state_f32,
    std::span<uint16_t> y_norm_f16,
    uint32_t T,
    std::span<const int32_t> tree_parents = {}, // empty => sequential chain
    bool update_state = true,
    std::span<uint16_t> spec_tail_conv_f16 = {},
    std::span<uint16_t> spec_tail_dt_f16 = {});

[[nodiscard]] core::Status mamba2_commit_tail_reference_cpu(
    const Mamba2Config& cfg,
    std::span<const uint16_t> spec_tail_conv_f16,
    std::span<const uint16_t> spec_tail_dt_f16,
    std::span<const int32_t> accepted_slots,
    std::span<const float> conv_w_f32,
    std::span<const float> conv_bias_f32,
    std::span<const float> A_f32,
    std::span<const float> dt_bias_f32,
    std::span<float> conv_state_f32,
    std::span<float> ssm_state_f32);

// Internal HIP kernel launchers implemented in mamba2.hip (VALINOR_HAS_HIP == 1).
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
namespace detail {

[[nodiscard]] core::Status hip_launch_mamba2_decode_step(
    const runtime::HipStream& stream,
    const Mamba2StepParams& params);

[[nodiscard]] core::Status hip_launch_mamba2_batched_decode(
    const runtime::HipStream& stream,
    const Mamba2BatchedDecodeParams& params);

[[nodiscard]] core::Status hip_launch_mamba2_prefill_ssd(
    const runtime::HipStream& stream,
    const Mamba2PrefillParams& params);

[[nodiscard]] core::Status hip_launch_mamba2_commit_tail(
    const runtime::HipStream& stream,
    const Mamba2CommitTailParams& params);

[[nodiscard]] core::Status hip_launch_mamba2_commit_tail_batched(
    const runtime::HipStream& stream,
    const Mamba2CommitTailBatchedParams& params);

[[nodiscard]] core::Status hip_preload_mamba2_module(
    const runtime::HipStream& stream);

} // namespace detail
#endif

} // namespace valinor::engine::kernels
