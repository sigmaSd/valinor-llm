#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace valinor::engine::kv {

// ---------------------------------------------------------------------------
// Elastic KV Cache — Near-F16 / Far-Q6/Q4 Precision Tiering Under VRAM Pressure
//   Zone 1 Pure C++20 Policy + Wave32 Mixed-Tier GPU Kernels (ADR-0005, M2 WP 2.3)
// ---------------------------------------------------------------------------

enum class KvBlockTier : uint8_t {
    Near = 0, // High-precision recent window (e.g. F16/F16)
    Far  = 1, // Compact lower-precision distant blocks (e.g. Q6/Q4)
};

[[nodiscard]] std::string_view kv_block_tier_name(KvBlockTier tier) noexcept;

enum class ElasticKvMode : uint8_t {
    DualTierPool = 0, // Migrates near F16 block -> compact far pool, freeing F16 block capacity
    InPlace      = 1, // Re-encodes near block in-place inside its existing slot (0 extra pool)
};

[[nodiscard]] std::string_view elastic_kv_mode_name(ElasticKvMode mode) noexcept;

struct ElasticKvConfig {
    bool             enabled                = false;
    ElasticKvMode    mode                   = ElasticKvMode::DualTierPool;
    kernels::KvDtype near_k_dtype           = kernels::KvDtype::F16;
    kernels::KvDtype near_v_dtype           = kernels::KvDtype::F16;
    kernels::KvDtype far_k_dtype            = kernels::KvDtype::Q6;
    kernels::KvDtype far_v_dtype            = kernels::KvDtype::Q4;
    uint32_t         near_window_tokens     = 1024u; // Most recent tokens kept in near tier (multiple of 16)
    float            pressure_trigger_ratio = 0.80f; // Trigger down-quantization when utilization >= threshold
    float            pressure_target_ratio  = 0.65f; // Hysteresis release target
    uint32_t         max_ops_per_step       = 0u;    // 0 = unlimited up to target ratio

    [[nodiscard]] core::Status validate() const;
};

// Pure Zone 1 helper: derives a valid ElasticKvConfig from near KV dtypes + near window.
// Automatically selects strictly lower-precision far K/V dtypes (e.g. F16/Fp8/Q8 -> Q6/Q4;
// Q6 -> Q5/Q4; Q5 -> Q4/Q4). Returns InvalidArgument if near K or V is already Q4 or invalid.
[[nodiscard]] core::Result<ElasticKvConfig> make_elastic_kv_config(
    kernels::KvDtype near_k_dtype,
    kernels::KvDtype near_v_dtype,
    uint32_t near_window_tokens = 1024u,
    ElasticKvMode mode = ElasticKvMode::DualTierPool);

struct ElasticKvPoolPlan {
    uint32_t near_full_blocks = 0u;
    uint32_t far_full_blocks  = 0u;
};

// Pure Zone 1 helper: plans near/far full-attention KV pool block counts for a runner.
// Returns {total_full_blocks, 0u} (0 B extra VRAM) when disabled or in InPlace mode.
[[nodiscard]] ElasticKvPoolPlan plan_elastic_kv_pool_blocks(
    const ElasticKvConfig& cfg,
    uint32_t total_full_blocks,
    uint32_t max_ctx,
    uint32_t max_parallel_slots = 1u) noexcept;

// Pure Zone 1 helper: clamps a prefill chunk to fit safely inside currently available
// near-tier KV blocks so DualTierPool chunked prefill can migrate older blocks between chunks
// without running out of near-tier capacity.
[[nodiscard]] uint32_t compute_elastic_kv_prefill_chunk(
    uint32_t requested_chunk,
    uint32_t available_near_blocks) noexcept;

struct ElasticDownquantOp {
    int32_t  src_block   = -1;   // Physical block ID in near pool
    int32_t  dst_block   = -1;   // Physical block ID in far pool (or == src_block when in_place)
    uint32_t logical_pos = 0u;   // Lowest logical starting token position across referencing seqs
    uint32_t owner_seq   = 0u;   // Representative sequence ID
    bool     in_place    = false;
};

struct ElasticKvStats {
    uint64_t blocks_downquantized = 0u;
    uint64_t bytes_saved_estimate = 0u;
    uint64_t pressure_events      = 0u;
    uint32_t active_near_blocks   = 0u;
    uint32_t active_far_blocks    = 0u;
    bool     under_pressure       = false;
};

// ---------------------------------------------------------------------------
// ElasticKvController — Pure Zone 1 Tiering Policy & Hysteresis Planner
// ---------------------------------------------------------------------------
class ElasticKvController {
public:
    ElasticKvController() = default;

    [[nodiscard]] static core::Result<ElasticKvController> create(
        const ElasticKvConfig& cfg,
        uint32_t total_near_blocks,
        uint32_t n_full_layers,
        uint32_t n_head_kv,
        uint32_t head_dim);

    [[nodiscard]] const ElasticKvConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const ElasticKvStats&  stats() const noexcept { return stats_; }
    [[nodiscard]] bool                   enabled() const noexcept { return cfg_.enabled; }
    [[nodiscard]] uint64_t               bytes_saved_per_block() const noexcept { return bytes_saved_per_block_; }

    // Per-physical-near-block pinning & tier tracking
    [[nodiscard]] core::Status pin_near_block(int32_t near_block_id);
    [[nodiscard]] core::Status unpin_near_block(int32_t near_block_id);
    [[nodiscard]] bool         is_pinned_near(int32_t near_block_id) const noexcept;
    [[nodiscard]] KvBlockTier  block_tier(int32_t block_entry) const noexcept;

    // Lifecycle notifications when a near physical block is freed or freshly re-allocated
    void on_near_block_reset(int32_t near_block_id) noexcept;
    void reset_all() noexcept;

    // Evaluates current near-tier utilization against hysteresis [target, trigger] thresholds.
    [[nodiscard]] float current_near_utilization(const PagedKvManager& mgr) const noexcept;
    [[nodiscard]] bool  evaluate_pressure(const PagedKvManager& mgr) noexcept;

    // Selects deterministic oldest-first batch of eligible far blocks strictly outside EVERY
    // active sequence's near window (protecting shared prefixes and pinned blocks).
    // In DualTierPool mode, acquires far blocks from `mgr` (rollback-safe on OOM/FaultInjector).
    [[nodiscard]] core::Result<std::vector<ElasticDownquantOp>> plan_downquant_batch(
        PagedKvManager& mgr);

    // Commits a planned batch after GPU down-quantization completes:
    //   - DualTierPool: migrates sequence block tables near -> encoded far, freeing near F16 blocks!
    //   - InPlace: marks blocks as KvBlockTier::Far in the controller ledger.
    [[nodiscard]] core::Status commit_downquant_batch(
        PagedKvManager& mgr,
        std::span<const ElasticDownquantOp> ops);

    // Rolls back uncommitted DualTierPool far-block acquisitions if GPU execution fails.
    void abort_downquant_batch(
        PagedKvManager& mgr,
        std::span<const ElasticDownquantOp> ops) noexcept;

    // Populates explicit [block_table.size()] per-block tier bytes (0=Near, 1=Far) for a sequence.
    void build_block_tiers(
        std::span<const int32_t> block_table,
        std::vector<uint8_t>& out_tiers) const;

private:
    struct NearBlockState {
        KvBlockTier tier        = KvBlockTier::Near;
        uint32_t    pin_refs    = 0u;
        uint32_t    last_pos    = 0u;
        uint64_t    migrations  = 0u;
    };

    void refresh_active_counts(const PagedKvManager& mgr) noexcept;

    ElasticKvConfig             cfg_{};
    uint32_t                    total_near_blocks_     = 0u;
    uint32_t                    n_full_layers_         = 0u;
    uint32_t                    n_head_kv_             = 0u;
    uint32_t                    head_dim_              = 0u;
    uint64_t                    bytes_saved_per_block_ = 0u;
    std::vector<NearBlockState> near_states_;
    ElasticKvStats              stats_{};
};

// ---------------------------------------------------------------------------
// GPU Kernel Parameter Contracts (Wave32, Zero-Spill, Zero-Atomic, Graph-Safe)
// ---------------------------------------------------------------------------
struct ElasticBlockPair {
    int32_t src_block = 0;
    int32_t dst_block = 0;
};

struct ElasticKvDownquantParams {
    const void*             near_k_pool  = nullptr;
    const void*             near_v_pool  = nullptr;
    void*                   far_k_pool   = nullptr; // == near_k_pool (or nullptr) for in-place
    void*                   far_v_pool   = nullptr; // == near_v_pool (or nullptr) for in-place
    const ElasticBlockPair* pairs_dev    = nullptr; // [num_pairs] device array of (src_block, dst_block)
    uint32_t                num_pairs    = 0u;
    uint32_t                n_head_kv    = 0u;
    uint32_t                head_dim     = 0u;
    kernels::KvDtype        near_k_dtype = kernels::KvDtype::F16;
    kernels::KvDtype        near_v_dtype = kernels::KvDtype::F16;
    kernels::KvDtype        far_k_dtype  = kernels::KvDtype::Q6;
    kernels::KvDtype        far_v_dtype  = kernels::KvDtype::Q4;
    bool                    in_place     = false;
};

[[nodiscard]] core::Status launch_elastic_kv_downquant(
    const runtime::HipStream& stream,
    const ElasticKvDownquantParams& params);

struct ElasticKvAttentionParams {
    const void*                q_f16               = nullptr; // [T, n_head_q, head_dim] FP16
    const void*                near_k_pool         = nullptr;
    const void*                near_v_pool         = nullptr;
    const void*                far_k_pool          = nullptr; // nullptr or == near_k_pool => in-place far blocks
    const void*                far_v_pool          = nullptr; // nullptr or == near_v_pool => in-place far blocks
    const void*                gate_f16_opt        = nullptr; // Optional [T, n_head_q, head_dim] FP16
    void*                      out_f16             = nullptr; // Optional [T, n_head_q, head_dim] FP16
    float*                     out_f32             = nullptr; // Optional [T, n_head_q, head_dim] FP32
    const runtime::StepParams* step_params_dev     = nullptr; // Optional dynamic StepParams for static HIP Graph
    const int32_t*             block_table_dev     = nullptr; // Logical->physical (bit 30 = far tier)
    const uint8_t*             block_tiers_dev     = nullptr; // Optional explicit [n_blocks] tier flags (0=near, 1=far)
    const uint32_t*            tree_mask_dev       = nullptr; // Optional [T] DFS tree mask
    void*                      scratch             = nullptr; // Optional split-KV partial buffer
    size_t                     scratch_bytes       = 0u;
    uint32_t                   T                   = 0u;
    uint32_t                   n_head_q            = 0u;
    uint32_t                   n_head_kv           = 0u;
    uint32_t                   head_dim            = 0u;      // Multiple of 32, <= 256
    uint32_t                   n_kv                = 0u;
    uint32_t                   q_pos_base          = 0u;
    uint32_t                   swa_window          = 0u;
    uint32_t                   swa_ring_blocks     = 0u;
    uint32_t                   max_n_kv_hint       = 0u;
    uint32_t                   num_splits_override = 0u;
    uint32_t                   gqa_ratio_override  = 0u;    // Optional global GQA ratio for straddling TP ranks (0 = n_head_q / n_head_kv)
    uint32_t                   gqa_q_offset        = 0u;    // Global Q-head start offset on this TP rank
    uint32_t                   gqa_kv_offset       = 0u;    // Global KV-head start offset on this TP rank
    float                      scale               = 0.0f;    // <= 0 => 1/sqrt(head_dim)
    bool                       causal              = true;
    kernels::KvDtype           near_k_dtype        = kernels::KvDtype::F16;
    kernels::KvDtype           near_v_dtype        = kernels::KvDtype::F16;
    kernels::KvDtype           far_k_dtype         = kernels::KvDtype::Q6;
    kernels::KvDtype           far_v_dtype         = kernels::KvDtype::Q4;
};

[[nodiscard]] size_t elastic_kv_attention_required_scratch_bytes(
    uint32_t T,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t n_kv_hint,
    uint32_t num_splits_override = 0u) noexcept;

[[nodiscard]] core::Status launch_elastic_kv_paged_attention_decode(
    const runtime::HipStream& stream,
    const ElasticKvAttentionParams& params);

struct ElasticKvAttentionBatchedParams {
    const void*                     q_f16               = nullptr; // [B, n_head_q, head_dim] FP16
    const void*                     near_k_pool         = nullptr;
    const void*                     near_v_pool         = nullptr;
    const void*                     far_k_pool          = nullptr; // nullptr or == near_k_pool => in-place far blocks
    const void*                     far_v_pool          = nullptr; // nullptr or == near_v_pool => in-place far blocks
    const void*                     gate_f16_opt        = nullptr; // Optional [B, n_head_q, head_dim] FP16
    void*                           out_f16             = nullptr; // Optional [B, n_head_q, head_dim] FP16
    float*                          out_f32             = nullptr; // Optional [B, n_head_q, head_dim] FP32
    const runtime::BatchStepParams* batch_params_dev    = nullptr; // Device BatchStepParams
    void*                           scratch             = nullptr; // Optional split-KV partial buffer
    size_t                          scratch_bytes       = 0u;
    uint32_t                        B                   = 0u;      // 1..kMaxParallelSlots
    uint32_t                        n_head_q            = 0u;
    uint32_t                        n_head_kv           = 0u;
    uint32_t                        head_dim            = 0u;      // Multiple of 32, <= 256
    uint32_t                        swa_window          = 0u;
    uint32_t                        swa_ring_blocks     = 0u;
    uint32_t                        max_n_kv_hint       = 0u;
    uint32_t                        num_splits_override = 0u;
    uint32_t                        gqa_ratio_override  = 0u;
    uint32_t                        gqa_q_offset        = 0u;
    uint32_t                        gqa_kv_offset       = 0u;
    float                           scale               = 0.0f;    // <= 0 => 1/sqrt(head_dim)
    bool                            causal              = true;
    kernels::KvDtype                near_k_dtype        = kernels::KvDtype::F16;
    kernels::KvDtype                near_v_dtype        = kernels::KvDtype::F16;
    kernels::KvDtype                far_k_dtype         = kernels::KvDtype::Q6;
    kernels::KvDtype                far_v_dtype         = kernels::KvDtype::Q4;
};

[[nodiscard]] size_t elastic_kv_attention_batched_required_scratch_bytes(
    uint32_t B,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t max_n_kv_hint,
    uint32_t num_splits_override = 0u) noexcept;

[[nodiscard]] core::Status launch_elastic_kv_paged_attention_batched(
    const runtime::HipStream& stream,
    const ElasticKvAttentionBatchedParams& params);

// Pure Zone 1 CPU reference for mixed-tier Elastic KV attention (FP64 internal softmax/dot).
[[nodiscard]] core::Status cpu_reference_elastic_kv_attention(
    std::span<const uint16_t> q_f16,
    std::span<const uint8_t> near_k_pool,
    std::span<const uint8_t> near_v_pool,
    std::span<const uint8_t> far_k_pool, // Empty => in-place mode inside near_k_pool
    std::span<const uint8_t> far_v_pool, // Empty => in-place mode inside near_v_pool
    std::span<const uint16_t> gate_f16_opt,
    std::span<const int32_t> block_table,
    std::span<const uint8_t> block_tiers_opt,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t n_kv,
    uint32_t q_pos_base,
    uint32_t swa_window,
    float scale,
    bool causal,
    kernels::KvDtype near_k_dtype,
    kernels::KvDtype near_v_dtype,
    kernels::KvDtype far_k_dtype,
    kernels::KvDtype far_v_dtype,
    std::span<float> out_f32);

namespace detail {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
[[nodiscard]] core::Status hip_launch_elastic_kv_downquant(
    const runtime::HipStream& stream,
    const ElasticKvDownquantParams& params);

[[nodiscard]] core::Status hip_launch_elastic_kv_paged_attention_decode(
    const runtime::HipStream& stream,
    const ElasticKvAttentionParams& params,
    uint32_t num_splits);

[[nodiscard]] core::Status hip_launch_elastic_kv_paged_attention_batched(
    const runtime::HipStream& stream,
    const ElasticKvAttentionBatchedParams& params,
    uint32_t num_splits);
#endif
} // namespace detail

} // namespace valinor::engine::kv
