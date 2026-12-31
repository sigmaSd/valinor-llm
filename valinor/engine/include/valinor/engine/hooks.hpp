#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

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
    AttnQ    = 0,
    AttnK    = 1,
    AttnV    = 2,
    AttnGate = 3,
    AttnO    = 4,
    FfnGate  = 5,
    FfnUp    = 6,
    FfnDown  = 7,
    LmHead   = 8,
};

[[nodiscard]] std::string_view projection_kind_name(ProjectionKind kind) noexcept;

class ILoRAHook {
public:
    virtual ~ILoRAHook() = default;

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

    // Same for the word table: adds the delta of each token's row to the looked-up rows ([T, hidden_size] FP32),
    // before image embeddings and norms.
    [[nodiscard]] virtual core::Status apply_embedding_delta(
        const runtime::HipStream& /*stream*/,
        const int32_t* /*token_ids_dev*/,
        float* /*out_f32*/,
        uint32_t /*T*/,
        uint32_t /*hidden_size*/) {
        return core::Status::Ok();
    }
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
    float    alpha     = 1.0f;
    float    min_p     = 0.0f;
    uint32_t max_nodes = 15u;
    uint32_t pad_to    = 16u;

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
