#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sha256.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/mamba2.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/tp_world.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace valinor::engine::blocks {

// Named fault injection point for RecurrentStatePool allocation tests (ADR-0010 Zone 1/2).
inline constexpr std::string_view kFaultRecurrentStateOom = "recurrent_state_oom";

// Cryptographic host-serialization format for --cache-disk recurrent checkpoints (WP 2.2).
inline constexpr std::string_view kValrecMagic         = "VALREC01";
inline constexpr uint32_t         kValrecFormatVersion = 1u;
inline constexpr size_t           kValrecHeaderBytes   = 80u;

// ---------------------------------------------------------------------------
// TP Sharding Geometry Helper (Zone 1 Pure-C++)
//   Partitions n_groups (and heads_per_group * n_groups_local heads) across
//   world_size TP ranks so each rank holds independent B/C/GroupNorm groups.
// ---------------------------------------------------------------------------
struct Mamba2TpShard {
    uint32_t rank           = 0u;
    uint32_t group_start    = 0u;
    uint32_t n_groups_local = 0u;
    uint32_t head_start     = 0u;
    uint32_t n_heads_local  = 0u;
    uint32_t d_inner_start  = 0u;
    uint32_t d_inner_local  = 0u;
    uint32_t conv_dim_local = 0u;
    uint32_t proj_dim_local = 0u;

    [[nodiscard]] kernels::Mamba2Config local_config(const kernels::Mamba2Config& global_cfg) const noexcept;
};

[[nodiscard]] core::Result<std::vector<Mamba2TpShard>> compute_mamba2_tp_shards(
    const kernels::Mamba2Config& global_cfg,
    uint32_t world_size);

// Pure Zone 1 helper returning the exact 5 global row spans [z_r, x_r, B_r, C_r, dt_r]
// gathered by TP rank `shard` from global `ssm_in` ([proj_dim_g, d_model]).
[[nodiscard]] core::Result<std::vector<LoraIndexSpan>> compute_mamba2_ssm_in_row_spans(
    const kernels::Mamba2Config& global_cfg,
    const Mamba2TpShard& shard);

// ---------------------------------------------------------------------------
// RecurrentStatePool — Fixed-Address Upfront Arena Pool Implementing ISpeculativeState
//   - Single contiguous VramArena::StateAndKv slab (zero mid-loop hipMalloc!)
//   - O(1) direct multi-slot checkpointing (save_checkpoint / rollback_to)
//   - Memory-efficient K-tail speculative verify/commit replay (zero re-prefill,
//     tiny ~4.4 MiB VRAM across 23 Cascade-3 layers, 0 ULP bit-identical state!)
//   - Cryptographic SHA-256 export_seq_state() / import_seq_state() for --cache-disk
//   - Pure CPU mode (create_cpu) for exhaustive Zone 1 unit testing
// ---------------------------------------------------------------------------
struct RecurrentStatePoolConfig {
    kernels::Mamba2Config mamba{};
    uint32_t              n_layers                = 0u;
    uint32_t              max_seqs                = 1u;
    uint32_t              max_checkpoints_per_seq = 1u;
    uint32_t              max_spec_nodes          = kernels::kMamba2MaxSpecNodes;
    bool                  enable_spec_tail        = true;

    [[nodiscard]] core::Status validate() const;
};

struct RecurrentStatePoolLayout {
    uint64_t conv_state_bytes       = 0u; // 256B-aligned per-layer conv_state bytes
    uint64_t ssm_state_bytes        = 0u; // 256B-aligned per-layer ssm_state bytes
    uint64_t layer_state_bytes      = 0u; // conv_state_bytes + ssm_state_bytes
    uint64_t seq_state_bytes        = 0u; // n_layers * layer_state_bytes (1 contiguous memcpy/seq)
    uint64_t live_states_off        = 0u;
    uint64_t live_states_bytes      = 0u;
    uint64_t checkpoints_off        = 0u;
    uint64_t checkpoints_bytes      = 0u;
    uint64_t spec_tail_off          = 0u;
    uint64_t spec_tail_conv_stride  = 0u; // Per-layer conv_in K-tail bytes (256B-aligned)
    uint64_t spec_tail_dt_stride    = 0u; // Per-layer dt_raw K-tail bytes (256B-aligned)
    uint64_t spec_tail_layer_bytes  = 0u; // conv_stride + dt_stride
    uint64_t spec_tail_bytes        = 0u;
    uint64_t commit_scratch_off     = 0u; // Pre-allocated conv_out scratch for commit_accepted
    uint64_t commit_scratch_bytes   = 0u;
    uint64_t commit_slots_dev_off   = 0u; // Device int32_t[max_spec_nodes]
    uint64_t batched_seq_ids_off    = 0u; // Device uint32_t[max_seqs]
    uint64_t commit_layer_descs_off = 0u; // Device Mamba2CommitTailLayerDesc[n_layers]
    uint64_t total_vram_bytes       = 0u;
};

[[nodiscard]] core::Result<RecurrentStatePoolLayout> compute_recurrent_state_pool_layout(
    const RecurrentStatePoolConfig& cfg);

// Per-layer static parameter pointers needed by commit_accepted K-tail replay.
struct RecurrentLayerStaticParams {
    const float* conv_w_f32    = nullptr; // [conv_dim, d_conv]
    const float* conv_bias_f32 = nullptr; // Optional [conv_dim]
    const float* A_f32         = nullptr; // [n_heads]
    const float* dt_bias_f32   = nullptr; // Optional [n_heads]
};

class RecurrentStatePool final : public ISpeculativeState {
public:
    RecurrentStatePool() noexcept = default;
    ~RecurrentStatePool() override = default;

    RecurrentStatePool(const RecurrentStatePool&)            = delete;
    RecurrentStatePool& operator=(const RecurrentStatePool&) = delete;
    RecurrentStatePool(RecurrentStatePool&&) noexcept        = default;
    RecurrentStatePool& operator=(RecurrentStatePool&&) noexcept = default;

    // Allocates fixed-address recurrent state + checkpoint + K-tail slab in VramArena::StateAndKv.
    [[nodiscard]] static core::Result<RecurrentStatePool> create_in_arena(
        const RecurrentStatePoolConfig& cfg,
        runtime::VramArena& arena,
        const runtime::HipStream* bound_stream = nullptr);

    // Pure-CPU host-backed pool with identical layout & semantics (Zone 1 unit tests).
    [[nodiscard]] static core::Result<RecurrentStatePool> create_cpu(
        const RecurrentStatePoolConfig& cfg);

    void bind_stream(const runtime::HipStream* stream) noexcept { bound_stream_ = stream; }
    [[nodiscard]] const runtime::HipStream* bound_stream() const noexcept { return bound_stream_; }

    [[nodiscard]] core::Status register_layer_params(
        uint32_t layer_idx,
        const RecurrentLayerStaticParams& params);

    // Sequence slot lifecycle (zero mid-loop hipMalloc).
    [[nodiscard]] core::Result<uint32_t> allocate_seq();
    [[nodiscard]] core::Status           acquire_seq(uint32_t seq_id);
    [[nodiscard]] core::Status           free_seq(uint32_t seq_id);
    [[nodiscard]] core::Status           reset_seq(uint32_t seq_id);
    [[nodiscard]] core::Status           reset_seq_async(const runtime::HipStream& stream, uint32_t seq_id);
    [[nodiscard]] core::Status           fork_seq(uint32_t src_seq_id, uint32_t dst_seq_id);
    [[nodiscard]] core::Status           fork_seq_async(
        const runtime::HipStream& stream,
        uint32_t src_seq_id,
        uint32_t dst_seq_id);
    [[nodiscard]] core::Status           clear_all();
    [[nodiscard]] core::Status           clear_all_async(const runtime::HipStream& stream);

    // ISpeculativeState contract (ADR-0006, ADR-0009): O(1) rollback & K-tail/slot commit.
    [[nodiscard]] core::Status save_checkpoint(uint32_t seq_id, uint32_t slot_id) override;
    [[nodiscard]] core::Status rollback_to(uint32_t seq_id, uint32_t slot_id) override;
    [[nodiscard]] core::Status commit_accepted(
        uint32_t seq_id,
        std::span<const int32_t> accepted_slots) override;

    // Explicit stream overloads for async GPU execution & HIP Graph integration.
    [[nodiscard]] core::Status save_checkpoint_async(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        uint32_t slot_id);
    [[nodiscard]] core::Status save_layer_checkpoint_async(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        uint32_t slot_id,
        uint32_t layer_idx);
    [[nodiscard]] core::Status mark_checkpoint_valid(
        uint32_t seq_id,
        uint32_t slot_id);
    [[nodiscard]] core::Status rollback_to_async(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        uint32_t slot_id);
    [[nodiscard]] core::Status commit_accepted_async(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        std::span<const int32_t> accepted_slots,
        void* scratch_override = nullptr,
        size_t scratch_override_bytes = 0u,
        bool clear_spec_tail = true);

    // Marks that speculative verify wrote n_nodes into layer's K-tail slab for seq_id.
    [[nodiscard]] core::Status mark_spec_tail_recorded(
        uint32_t seq_id,
        uint32_t layer_idx,
        uint32_t n_nodes);
    void clear_spec_tail_for_seq(uint32_t seq_id) noexcept;

    // Host serialization for --cache-disk recurrent checkpointing (SHA-256 verified).
    [[nodiscard]] uint64_t serialized_seq_state_bytes() const noexcept;
    [[nodiscard]] core::Result<std::vector<uint8_t>> export_seq_state(uint32_t seq_id) const;
    [[nodiscard]] core::Result<std::vector<uint8_t>> export_seq_state(
        const runtime::HipStream& stream,
        uint32_t seq_id) const;
    [[nodiscard]] core::Status import_seq_state(
        uint32_t seq_id,
        std::span<const uint8_t> blob);
    [[nodiscard]] core::Status import_seq_state(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        std::span<const uint8_t> blob);

    // Fast unhashed raw state transfer for in-memory hybrid prefix caching (zero SHA-256 overhead).
    // Optional pinned staging buffer eliminates pageable-host stalls on GPU D2H/H2D transfers.
    [[nodiscard]] core::Result<std::vector<uint8_t>> export_seq_state_raw(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        void* pinned_stage = nullptr,
        uint64_t pinned_stage_bytes = 0u) const;
    [[nodiscard]] core::Result<std::vector<uint8_t>> export_checkpoint_raw(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        uint32_t slot_id,
        void* pinned_stage = nullptr,
        uint64_t pinned_stage_bytes = 0u) const;
    [[nodiscard]] core::Status export_seq_state_raw_into(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        void* pinned_stage,
        uint64_t pinned_stage_bytes,
        std::vector<uint8_t>& out) const;
    [[nodiscard]] core::Status export_checkpoint_raw_into(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        uint32_t slot_id,
        void* pinned_stage,
        uint64_t pinned_stage_bytes,
        std::vector<uint8_t>& out) const;
    [[nodiscard]] core::Status export_seq_state_raw_into(
        uint32_t seq_id,
        std::vector<uint8_t>& out) const;
    [[nodiscard]] core::Status export_checkpoint_raw_into(
        uint32_t seq_id,
        uint32_t slot_id,
        std::vector<uint8_t>& out) const;
    [[nodiscard]] core::Status import_seq_state_raw(
        const runtime::HipStream& stream,
        uint32_t seq_id,
        std::span<const uint8_t> raw_bytes,
        void* pinned_stage = nullptr,
        uint64_t pinned_stage_bytes = 0u);
    [[nodiscard]] core::Result<std::vector<uint8_t>> export_seq_state_raw(uint32_t seq_id) const;
    [[nodiscard]] core::Result<std::vector<uint8_t>> export_checkpoint_raw(uint32_t seq_id, uint32_t slot_id) const;
    [[nodiscard]] core::Status import_seq_state_raw(uint32_t seq_id, std::span<const uint8_t> raw_bytes);
    [[nodiscard]] core::Result<std::vector<uint8_t>> wrap_raw_state_to_valrec(
        std::span<const uint8_t> raw_bytes) const;
    [[nodiscard]] core::Result<std::vector<uint8_t>> unwrap_valrec_to_raw(
        std::span<const uint8_t> blob) const;

    // Direct fixed-address state pointers (HotLoopGuard & static HIP Graph safe).
    [[nodiscard]] float*    layer_conv_state(uint32_t seq_id, uint32_t layer_idx) const noexcept;
    [[nodiscard]] float*    layer_ssm_state(uint32_t seq_id, uint32_t layer_idx) const noexcept;
    [[nodiscard]] float*    layer_conv_pool_base(uint32_t layer_idx) const noexcept;
    [[nodiscard]] float*    layer_ssm_pool_base(uint32_t layer_idx) const noexcept;
    [[nodiscard]] uint64_t  seq_state_stride_floats() const noexcept;
    [[nodiscard]] uint16_t* layer_spec_tail_conv_f16(uint32_t layer_idx) const noexcept;
    [[nodiscard]] uint16_t* layer_spec_tail_dt_f16(uint32_t layer_idx) const noexcept;
    [[nodiscard]] uint32_t* batched_seq_ids_dev() const noexcept;
    [[nodiscard]] core::Status upload_batched_seq_ids_async(
        const runtime::HipStream& stream,
        std::span<const uint32_t> seq_ids);

    [[nodiscard]] bool                            valid() const noexcept { return base_ptr_ != nullptr; }
    [[nodiscard]] bool                            is_gpu_backed() const noexcept { return gpu_backed_; }
    [[nodiscard]] int                             device_id() const noexcept { return device_id_; }
    [[nodiscard]] const RecurrentStatePoolConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const RecurrentStatePoolLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] bool                            is_seq_active(uint32_t seq_id) const noexcept;
    [[nodiscard]] uint32_t                        active_seq_count() const noexcept;
    [[nodiscard]] bool                            has_checkpoint(uint32_t seq_id, uint32_t slot_id) const noexcept;
    [[nodiscard]] uint32_t                        spec_tail_recorded_nodes(uint32_t seq_id, uint32_t layer_idx) const noexcept;

private:
    [[nodiscard]] uint8_t* live_seq_ptr(uint32_t seq_id) const noexcept;
    [[nodiscard]] uint8_t* ckpt_seq_ptr(uint32_t seq_id, uint32_t slot_id) const noexcept;
    [[nodiscard]] core::Status validate_active_seq(uint32_t seq_id, std::string_view op) const;
    [[nodiscard]] core::Status reset_seq_impl(const runtime::HipStream* stream, uint32_t seq_id);
    [[nodiscard]] core::Status fork_seq_impl(const runtime::HipStream* stream, uint32_t src_seq_id, uint32_t dst_seq_id);
    [[nodiscard]] core::Status clear_all_impl(const runtime::HipStream* stream);
    [[nodiscard]] core::Status save_checkpoint_impl(const runtime::HipStream* stream, uint32_t seq_id, uint32_t slot_id);
    [[nodiscard]] core::Status rollback_to_impl(const runtime::HipStream* stream, uint32_t seq_id, uint32_t slot_id);
    [[nodiscard]] core::Status commit_accepted_impl(
        const runtime::HipStream* stream,
        uint32_t seq_id,
        std::span<const int32_t> accepted_slots,
        void* scratch_override = nullptr,
        size_t scratch_override_bytes = 0u,
        bool clear_spec_tail = true);
    [[nodiscard]] core::Status export_raw_ptr_into_impl(
        const runtime::HipStream* stream,
        const uint8_t* src_ptr,
        void* pinned_stage,
        uint64_t pinned_stage_bytes,
        std::string_view op,
        std::vector<uint8_t>& out) const;
    [[nodiscard]] core::Result<std::vector<uint8_t>> export_raw_ptr_impl(
        const runtime::HipStream* stream,
        const uint8_t* src_ptr,
        void* pinned_stage,
        uint64_t pinned_stage_bytes,
        std::string_view op) const;
    [[nodiscard]] core::Status import_raw_ptr_impl(
        const runtime::HipStream* stream,
        uint32_t seq_id,
        std::span<const uint8_t> raw_bytes,
        void* pinned_stage,
        uint64_t pinned_stage_bytes,
        std::string_view op);
    [[nodiscard]] core::Result<std::vector<uint8_t>> export_seq_state_impl(
        const runtime::HipStream* stream,
        uint32_t seq_id) const;
    [[nodiscard]] core::Status import_seq_state_impl(
        const runtime::HipStream* stream,
        uint32_t seq_id,
        std::span<const uint8_t> blob);
    [[nodiscard]] core::Status copy_bytes_internal(
        const runtime::HipStream* stream,
        void* dst,
        const void* src,
        uint64_t bytes,
        std::string_view op) const;
    [[nodiscard]] core::Status zero_bytes_internal(
        const runtime::HipStream* stream,
        void* dst,
        uint64_t bytes,
        std::string_view op) const;

    RecurrentStatePoolConfig   cfg_{};
    RecurrentStatePoolLayout   layout_{};
    uint8_t*                   base_ptr_     = nullptr;
    bool                       gpu_backed_   = false;
    int                        device_id_    = -1;
    const runtime::HipStream*  bound_stream_ = nullptr;
    std::vector<uint8_t>       cpu_storage_;
    std::vector<uint8_t>       seq_active_;
    std::vector<uint8_t>       ckpt_valid_;       // [max_seqs * max_checkpoints_per_seq]
    std::vector<uint32_t>      spec_tail_nodes_;  // [n_layers], 0 = none recorded
    uint32_t                   spec_tail_owner_seq_ = UINT32_MAX;
    std::vector<RecurrentLayerStaticParams> layer_params_;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    std::array<std::array<int32_t, kernels::kMamba2MaxSpecNodes>, 2> host_commit_slots_{};
    std::vector<kernels::Mamba2CommitTailLayerDesc>                   host_commit_descs_;
    bool                                                              commit_descs_dirty_ = true;
#endif
    std::array<uint32_t, runtime::kMaxParallelSlots>   host_batched_seq_ids_{};
};

// ---------------------------------------------------------------------------
// RecurrentBlock — Composable Mamba-2 Sequence-Mixing Block (ADR-0008)
//   Mirrors AttentionBlock / DenseFfnBlock:
//     W_in (shared gemm_dispatch, all 33 quants + gfx12 FP8) -> optional LoRA
//     -> Mamba-2 core (decode step / DFS tree / batched / Chunked SSD prefill)
//     -> row-parallel W_out (optional fused BAR1 FP16/Q8 peer push) -> optional LoRA
//     -> TP AllReduce.
// ---------------------------------------------------------------------------
struct RecurrentBlockWeights {
    kernels::WeightTensor W_in{};                // [proj_dim_local, d_model]
    kernels::WeightTensor W_out{};               // Row-parallel [d_model, d_inner_local]
    const float*          conv_w_f32    = nullptr; // [conv_dim_local, d_conv] FP32
    const float*          conv_bias_f32 = nullptr; // Optional [conv_dim_local] FP32
    const float*          A_f32         = nullptr; // [n_heads_local] FP32 (-exp(A_log))
    const float*          D_f32         = nullptr; // [n_heads_local] FP32
    const float*          dt_bias_f32   = nullptr; // Optional [n_heads_local] FP32
    const float*          norm_w_f32    = nullptr; // [d_inner_local] FP32
};

struct RecurrentBlockConfig {
    uint32_t              layer_idx           = 0u; // Global model layer index
    uint32_t              recurrent_layer_idx = 0u; // Index into RecurrentStatePool
    uint32_t              rank                = 0u;
    uint32_t              group_start         = 0u;
    uint32_t              head_start          = 0u;
    kernels::Mamba2Config mamba{};
    ProjectionKind        lora_in_kind        = ProjectionKind::AttnQ;
    ProjectionKind        lora_out_kind       = ProjectionKind::AttnO;
};

struct RecurrentScratchRequirements {
    size_t proj_f16_bytes   = 0u;
    size_t y_norm_f16_bytes = 0u;
    size_t gemm_bytes       = 0u;
    size_t mamba_bytes      = 0u;
    size_t total_bytes      = 0u;
};

struct RecurrentScratchBuffers {
    void*  proj_f16      = nullptr; // [T, proj_dim_local] FP16
    void*  y_norm_f16    = nullptr; // [T, d_inner_local] FP16
    void*  gemm_scratch  = nullptr; // Split-K / gfx12 FP8 activation scratch
    size_t gemm_bytes    = 0u;
    void*  mamba_scratch = nullptr; // Mamba-2 step / SSD slab scratch
    size_t mamba_bytes   = 0u;
};

struct RecurrentForwardInputs {
    const void*                     x_norm_f16       = nullptr; // [T, d_model] FP16
    float*                          out_partial_f32  = nullptr; // [T, d_model] FP32
    float*                          conv_state_f32   = nullptr; // Direct ptr OR resolved via state_pool
    float*                          ssm_state_f32    = nullptr; // Direct ptr OR resolved via state_pool
    RecurrentStatePool*             state_pool       = nullptr; // Optional pool for state + K-tail resolution
    uint32_t                        seq_id           = 0u;
    uint32_t                        T                = 0u;
    const int32_t*                  tree_parents_dev = nullptr; // Optional [T] DFS parents (T <= 16)
    bool                            update_state     = true;    // false => speculative verify
    bool                            record_spec_tail = false;   // true => capture K-tail into state_pool
    uint32_t                        max_slab_chunks  = kernels::kMamba2DefaultSlabChunks;
    bool                            force_ssd_prefill = false;  // Force SSD even for T <= 16
    uint32_t                        split_k_override = 0u;
    ILoRAHook*                      lora_hook        = nullptr;
    bench::RooflineProfiler*        profiler         = nullptr;
    const kernels::GemmPeerPushF16* peer_push_f16    = nullptr; // Optional fused W_out BAR1 FP16 push
    const kernels::GemmPeerPushQ8*  peer_push_q8     = nullptr; // Optional fused W_out BAR1 Q8 push
    const uint8_t*                  x_fp8_prequant   = nullptr; // Optional pre-quantized [T, d_model] OCP FP8
    const float*                    sx_tok_prequant  = nullptr; // Optional [T] FP8 per-token scale
    uint32_t                        mid_checkpoint_tokens = 0u; // If 0 < K < T: save layer state into mid_checkpoint_slot after token K
    uint32_t                        mid_checkpoint_slot   = UINT32_MAX;
};

struct RecurrentBatchedForwardInputs {
    const void*                     x_norm_f16              = nullptr; // [B, d_model] FP16
    float*                          out_partial_f32         = nullptr; // [B, d_model] FP32
    float*                          conv_state_pool_f32     = nullptr; // Direct base OR resolved via state_pool
    float*                          ssm_state_pool_f32      = nullptr; // Direct base OR resolved via state_pool
    uint64_t                        state_seq_stride_floats = 0u;      // Direct stride OR resolved via state_pool
    const uint32_t*                 seq_ids_dev             = nullptr; // [B] device seq IDs
    RecurrentStatePool*             state_pool              = nullptr;
    uint32_t                        B                       = 0u;      // 1..32
    uint32_t                        split_k_override        = 0u;
    ILoRAHook*                      lora_hook               = nullptr;
    bench::RooflineProfiler*        profiler                = nullptr;
    const kernels::GemmPeerPushF16* peer_push_f16           = nullptr;
};

class RecurrentBlock {
public:
    RecurrentBlock() noexcept = default;
    RecurrentBlock(const RecurrentBlockConfig& cfg, const RecurrentBlockWeights& weights) noexcept
        : cfg_(cfg), weights_(weights) {}

    [[nodiscard]] core::Status validate() const;

    // Pure-C++ Zone 1 scratch size planners.
    [[nodiscard]] size_t required_gemm_scratch_bytes(
        uint32_t T,
        uint32_t split_k_override = 0u) const noexcept;

    [[nodiscard]] size_t required_mamba_scratch_bytes(
        uint32_t T,
        uint32_t max_slab_chunks = kernels::kMamba2DefaultSlabChunks) const noexcept;

    [[nodiscard]] RecurrentScratchRequirements required_scratch_bytes(
        uint32_t T,
        uint32_t split_k_override = 0u,
        uint32_t max_slab_chunks = kernels::kMamba2DefaultSlabChunks) const noexcept;

    // Executes local per-rank Mamba-2 forward (prefill / decode / speculative DFS tree).
    [[nodiscard]] core::Status forward_local(
        const runtime::HipStream& stream,
        const RecurrentForwardInputs& in,
        const RecurrentScratchBuffers& scratch) const;

    // Executes local per-rank batched multi-slot decode (B = 1..32) in 1 forward pass.
    [[nodiscard]] core::Status forward_local_batched(
        const runtime::HipStream& stream,
        const RecurrentBatchedForwardInputs& in,
        const RecurrentScratchBuffers& scratch) const;

    // Deterministic TP AllReduce across ranks for row-parallel W_out output partials.
    [[nodiscard]] static core::Status allreduce_output(
        runtime::TpWorld& tp_world,
        std::span<float* const> rank_partials_f32,
        uint32_t T,
        uint32_t d_model,
        uint32_t q8_prefill_threshold = 0u);

    [[nodiscard]] const RecurrentBlockConfig&  config() const noexcept { return cfg_; }
    [[nodiscard]] const RecurrentBlockWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] bool                         has_local_work() const noexcept {
        return cfg_.mamba.n_heads > 0u && cfg_.mamba.n_groups > 0u;
    }

private:
    RecurrentBlockConfig  cfg_{};
    RecurrentBlockWeights weights_{};
};

} // namespace valinor::engine::blocks
