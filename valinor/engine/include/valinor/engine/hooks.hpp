#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace valinor::engine {

// Re-export Day-1 per-layer KV backing mode (Vram vs. HostMappedSparse) (ADR-0005, ADR-0009).
using runtime::KvBackingMode;
using runtime::kv_backing_mode_name;

// ---------------------------------------------------------------------------
// 1. Native Looping Models / Adapters Hook (ADR-0009)
//    Zero overhead when loop_count == 1.
// ---------------------------------------------------------------------------
enum class LoopKvMode : uint8_t {
    Shared  = 0, // Looped iterations share the same KV cache layer slot
    PerIter = 1, // Each iteration gets a dedicated KV cache layer slot
};

[[nodiscard]] std::string_view loop_kv_mode_name(LoopKvMode mode) noexcept;
[[nodiscard]] std::optional<LoopKvMode> parse_loop_kv_mode(std::string_view name) noexcept;

struct LoopConfig {
    uint32_t   loop_start      = 0;
    uint32_t   loop_end        = 0;
    uint32_t   loop_count      = 1;
    LoopKvMode kv_mode         = LoopKvMode::Shared;
    uint32_t   max_loop_count  = 0; // 0 => derived: Shared ? max(8, loop_count) : loop_count
    float      input_mix_alpha = 0.0f;
    float      halt_threshold  = 0.0f;

    [[nodiscard]] bool is_active() const noexcept {
        return loop_count > 1u && loop_end > loop_start;
    }

    [[nodiscard]] uint32_t effective_max_loop_count() const noexcept {
        if (max_loop_count > 0u) {
            return (max_loop_count >= loop_count) ? max_loop_count : loop_count;
        }
        if (kv_mode == LoopKvMode::Shared) {
            return (loop_count > 8u) ? loop_count : 8u;
        }
        return (loop_count > 1u) ? loop_count : 1u;
    }

    [[nodiscard]] core::Status validate(uint32_t n_layers) const;

    // Returns active KV layer slots needed for current loop_count (equals n_layers when Shared or inactive).
    [[nodiscard]] uint32_t total_kv_layer_slots(uint32_t n_layers) const noexcept;

    // Returns maximum KV layer slots to allocate at load time (honors max_loop_count in PerIter mode).
    [[nodiscard]] uint32_t max_kv_layer_slots(uint32_t n_layers) const noexcept;

    // Maps (layer_idx, iter) to its KV layer slot index in [0, total_kv_layer_slots(n_layers)).
    [[nodiscard]] uint32_t kv_slot_for(
        uint32_t layer_idx,
        uint32_t iter,
        uint32_t n_layers) const noexcept;
};

// ---------------------------------------------------------------------------
// 2. Optional Low-Rank Side-Branch Hook (ADR-0009, M2 per-request LoRA)
//    Zero cost when pointer is nullptr.
// ---------------------------------------------------------------------------
enum class ProjectionKind : uint8_t {
    AttnQ     = 0,
    AttnK     = 1,
    AttnV     = 2,
    AttnGate  = 3,
    AttnO     = 4,
    FfnGate   = 5,
    FfnUp     = 6,
    FfnDown   = 7,
    LmHead    = 8,
    SsmIn     = 9,
    SsmOut    = 10,
    MoeUp     = 11,
    MoeDown   = 12,
    TokenEmbd = 13,
};

inline constexpr size_t kProjectionKindCount = 14u;

[[nodiscard]] std::string_view projection_kind_name(ProjectionKind kind) noexcept;

// Contiguous global index span [start, start + count) for TP LoRA weight slicing/gathering.
struct LoraIndexSpan {
    uint32_t start = 0u;
    uint32_t count = 0u;

    bool operator==(const LoraIndexSpan&) const noexcept = default;
};

// Describes how a single (layer_idx, ProjectionKind) LoRA weight pair is sharded on one TP rank:
//   - Row-parallel (AttnO, FfnDown, SsmOut, MoeDown): A columns sliced to [a_col_start, +a_col_count).
//   - Col-parallel contiguous (AttnQ/K/V/Gate, FfnGate/Up, MoeUp, LmHead): B rows sliced to 1 span.
//   - Col-parallel gathered (Mamba-2 SsmIn): B rows gathered across 5 spans [z_r, x_r, B_r, C_r, dt_r].
struct LoraProjectionShard {
    bool                       a_col_sharded = false;
    uint32_t                   a_col_start   = 0u;
    uint32_t                   a_col_count   = 0u;
    bool                       b_row_sharded = false;
    bool                       b_is_gathered = false;
    std::vector<LoraIndexSpan> b_row_spans;

    [[nodiscard]] static LoraProjectionShard make_col_parallel_contiguous(
        uint32_t out_row_start,
        uint32_t out_row_count) {
        LoraProjectionShard s{};
        s.b_row_sharded = true;
        s.b_is_gathered = false;
        s.b_row_spans.push_back(LoraIndexSpan{out_row_start, out_row_count});
        return s;
    }

    [[nodiscard]] static LoraProjectionShard make_col_parallel_gathered(
        std::vector<LoraIndexSpan> spans) {
        LoraProjectionShard s{};
        s.b_row_sharded = true;
        s.b_is_gathered = true;
        s.b_row_spans   = std::move(spans);
        return s;
    }

    [[nodiscard]] static LoraProjectionShard make_row_parallel(
        uint32_t in_col_start,
        uint32_t in_col_count) {
        LoraProjectionShard s{};
        s.a_col_sharded = true;
        s.a_col_start   = in_col_start;
        s.a_col_count   = in_col_count;
        return s;
    }

    [[nodiscard]] uint32_t total_b_rows() const noexcept {
        uint32_t sum = 0u;
        for (const auto& sp : b_row_spans) {
            sum += sp.count;
        }
        return sum;
    }
};

struct LoraLayerShardOverride {
    uint32_t            layer_idx = 0u;
    ProjectionKind      proj      = ProjectionKind::AttnQ;
    LoraProjectionShard shard{};
};

struct LoraRankShardPlan {
    uint32_t                                                      rank      = 0u;
    int                                                           device_id = 0;
    std::array<std::optional<LoraProjectionShard>, kProjectionKindCount> defaults{};
    std::vector<LoraLayerShardOverride>                           layer_overrides;

    void set_default(ProjectionKind proj, LoraProjectionShard shard) {
        const size_t idx = static_cast<size_t>(proj);
        if (idx < defaults.size()) {
            defaults[idx] = std::move(shard);
        }
    }

    void add_layer_override(uint32_t layer_idx, ProjectionKind proj, LoraProjectionShard shard) {
        for (auto& ov : layer_overrides) {
            if (ov.layer_idx == layer_idx && ov.proj == proj) {
                ov.shard = std::move(shard);
                return;
            }
        }
        layer_overrides.push_back(LoraLayerShardOverride{layer_idx, proj, std::move(shard)});
    }

    [[nodiscard]] const LoraProjectionShard* find(uint32_t layer_idx, ProjectionKind proj) const noexcept {
        for (const auto& ov : layer_overrides) {
            if (ov.layer_idx == layer_idx && ov.proj == proj) {
                return &ov.shard;
            }
        }
        const size_t idx = static_cast<size_t>(proj);
        if (idx < defaults.size() && defaults[idx].has_value()) {
            return &(*defaults[idx]);
        }
        return nullptr;
    }
};

struct LoraTpShardPlan {
    std::vector<LoraRankShardPlan> ranks;

    [[nodiscard]] uint32_t world_size() const noexcept {
        return static_cast<uint32_t>(ranks.size());
    }
    [[nodiscard]] bool empty() const noexcept { return ranks.empty(); }
};

class ILoRAHook {
public:
    virtual ~ILoRAHook() = default;

    // Fast O(1)-when-inactive query: returns true iff at least one currently active adapter
    // (with non-zero effective scale) contains a weight pair for (layer_idx, proj).
    [[nodiscard]] virtual bool has_active_pair(
        uint32_t /*layer_idx*/,
        ProjectionKind /*proj*/) const noexcept {
        return false;
    }

    // Optional static per-rank FP16 scratch [max_T, max_ffn_local] pre-allocated at load time
    // for split FfnGate/FfnUp LoRA paths (nullptr when unavailable; zero mid-loop hipMalloc).
    [[nodiscard]] virtual void* ffn_up_scratch_f16(
        uint32_t /*rank*/,
        uint32_t /*T*/,
        uint32_t /*ffn_local_size*/) const noexcept {
        return nullptr;
    }

    // Validates registered adapters against the loaded model architecture (M8).
    [[nodiscard]] virtual core::Status validate_against_model_arch(
        std::string_view /*model_arch*/) const {
        return core::Status::Ok();
    }

    // Accumulates low-rank delta directly into output_buf ([T, out_dim], FP32 if output_is_f32 else FP16).
    [[nodiscard]] virtual core::Status apply_delta(
        const runtime::HipStream& stream,
        uint32_t rank,
        uint32_t layer_idx,
        ProjectionKind proj,
        const void* input_f16,
        void* output_buf,
        bool output_is_f32,
        uint32_t T,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t out_row_offset) = 0;

    // Accumulates token_embd LoRA delta directly into residual_f32_dev ([T, hidden_size], FP32).
    [[nodiscard]] virtual core::Status apply_embedding_delta(
        const runtime::HipStream& stream,
        const int32_t* token_ids_dev,
        uint32_t T,
        float* residual_f32_dev,
        uint32_t hidden_size,
        uint32_t vocab_size) = 0;

    // Accumulates token_embd LoRA delta on host into residual_f32 ([T, hidden_size], FP32)
    // for CPU / host_embed lookup paths and Zone-1 verification.
    [[nodiscard]] virtual core::Status apply_embedding_delta_host(
        std::span<const int32_t> token_ids,
        std::span<float> residual_f32,
        uint32_t hidden_size,
        uint32_t vocab_size) = 0;
};

// ---------------------------------------------------------------------------
// 3. O(1) K-Tail Speculative State Rollback Contract (ADR-0006, ADR-0009)
//    Ready for M2/M3/M4 hybrid recurrent states (Mamba-2, GDN, GDP).
// ---------------------------------------------------------------------------
class ISpeculativeState {
public:
    virtual ~ISpeculativeState() = default;

    [[nodiscard]] virtual core::Status save_checkpoint(uint32_t seq_id, uint32_t slot_id) = 0;
    [[nodiscard]] virtual core::Status rollback_to(uint32_t seq_id, uint32_t slot_id) = 0;
    [[nodiscard]] virtual core::Status commit_accepted(
        uint32_t seq_id,
        std::span<const int32_t> accepted_slots) = 0;
};

// ---------------------------------------------------------------------------
// 4. Lazy-GPU Modality Encoder Contract (ADR-0005, ADR-0009)
//    Leases VRAM transiently from VramArena::DynamicPool for vision encoders.
// ---------------------------------------------------------------------------
class IModalityEncoder {
public:
    virtual ~IModalityEncoder() = default;

    [[nodiscard]] virtual core::Status acquire_gpu_lease(runtime::VramArena& arena) = 0;
    virtual void release_gpu_lease() noexcept = 0;
    [[nodiscard]] virtual bool is_gpu_resident() const noexcept = 0;
    [[nodiscard]] virtual uint64_t required_vram_bytes() const noexcept = 0;
};

// ---------------------------------------------------------------------------
// 5. Speculative DFS Draft Tree & IDrafter Contract (ADR-0006, WP 1.7 ready)
// ---------------------------------------------------------------------------
struct TreeConfig {
    static constexpr uint32_t kMaxExcludedDraftTokens = 8u;

    float    alpha     = 1.0f;
    float    min_p     = 0.0f;
    uint32_t max_nodes = 15u;
    uint32_t pad_to    = 16u;
    std::array<int32_t, kMaxExcludedDraftTokens> exclude_draft_tokens{};
    uint32_t exclude_draft_token_count = 0u;

    [[nodiscard]] core::Status validate() const;
};

struct DraftTree {
    static constexpr uint32_t kMaxNodes = 16u;

    std::array<int32_t,  kMaxNodes> tokens{};
    std::array<int32_t,  kMaxNodes> parents{};
    std::array<uint32_t, kMaxNodes> depths{};
    std::array<uint32_t, kMaxNodes> tree_masks{};
    std::array<float,    kMaxNodes> draft_probs{};
    uint32_t                        n_nodes = 0u;
    uint32_t                        pad_to  = kMaxNodes;

    // Builds a single-root (n_nodes = 1) or linear chain DFS tree cleanly.
    [[nodiscard]] static DraftTree make_chain(
        std::span<const int32_t> chain_tokens,
        std::span<const float> probs = {},
        uint32_t pad_to_len = kMaxNodes);

    // Populates depths[] and ancestor bitmasks tree_masks[] from parents[0..n_nodes-1].
    // Validates strict DFS topology (root 0 has parent -1, every node i > 0 has 0 <= parents[i] < i).
    [[nodiscard]] core::Status finalize_and_validate();

    // Removes any non-root nodes matching `excluded` along with their subtrees, compacting the
    // DFS pre-order tree and recomputing depths/tree_masks. Used to keep EOG tokens out of draft
    // proposals so end-of-turn / premature-think-EOG recovery always runs on the final token.
    void prune_excluded_tokens(std::span<const int32_t> excluded) noexcept;
};

class IDrafter {
public:
    virtual ~IDrafter() = default;

    [[nodiscard]] virtual std::span<const uint32_t> target_tap_layers() const noexcept = 0;

    // Maximum trailing prompt window (in tokens) needed for prefill tap ingestion (e.g. DFlash2 SWA window).
    [[nodiscard]] virtual uint32_t tap_tail_window() const noexcept { return 2048u; }

    // Optional prompt/tap lifecycle hooks (default no-op for stateless or non-tap drafters).
    virtual void reset_state() noexcept {}

    [[nodiscard]] virtual core::Status observe_prompt(std::span<const int32_t> /*prompt_tokens*/) {
        return core::Status::Ok();
    }

    [[nodiscard]] virtual core::Status ingest_taps(
        const runtime::HipStream& /*stream*/,
        const void* const* /*tap_ptrs_dev*/,
        uint32_t /*n_taps*/,
        uint32_t /*n_tokens*/,
        const int32_t* /*accepted_slots_opt*/ = nullptr) {
        return core::Status::Ok();
    }

    [[nodiscard]] virtual core::Status propose_tree(
        const runtime::HipStream& stream,
        int32_t anchor_token,
        const void* tapped_hidden_dev,
        const TreeConfig& cfg,
        DraftTree& out_tree) = 0;

    [[nodiscard]] virtual core::Status commit_accepted(
        std::span<const int32_t> accepted_tokens,
        std::span<const int32_t> accepted_slots) = 0;

    [[nodiscard]] virtual core::Status evict_for_prefill() = 0;

    [[nodiscard]] virtual core::Status restore_after_prefill(
        const runtime::HipStream& stream,
        runtime::VramArena& arena) = 0;

    [[nodiscard]] virtual bool is_evicted() const noexcept = 0;

    [[nodiscard]] virtual uint64_t resident_vram_bytes() const noexcept { return 0u; }

    // Optional tight-VRAM host-resident fc.weight tail-prefetch hooks (WP 1C.4)
    [[nodiscard]] virtual const void* host_fc_src_ptr() const noexcept { return nullptr; }
    [[nodiscard]] virtual void*       host_fc_stage_dst_ptr() const noexcept { return nullptr; }
    [[nodiscard]] virtual uint64_t    host_fc_bytes() const noexcept { return 0u; }
    virtual void                      set_fc_staged_ready(bool /*ready*/) noexcept {}
    virtual void                      set_fc_staged_ptr(void* /*dev_ptr*/) noexcept {}

    virtual void set_graphs_enabled(bool /*enabled*/) noexcept {}
    virtual void reset_graphs() noexcept {}
};

} // namespace valinor::engine
