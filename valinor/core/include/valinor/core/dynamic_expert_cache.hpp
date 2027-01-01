#pragma once

#include "valinor/core/result.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace valinor::core {

// Explicit sentinel for unlimited ALL-VRAM MoE expert placement.
// Distinct from 0 bytes, which strictly requests 0 VRAM experts (100% host RAM).
inline constexpr uint64_t kUnlimitedMoeVramBudget = std::numeric_limits<uint64_t>::max();

// ---------------------------------------------------------------------------
// DynamicExpertCache — Clean-Room Zone-1 Adaptive LFU+LRU VRAM Expert Cache
//
// Tracks per-layer residency of MoE experts across a fixed-capacity VRAM slot
// pool vs pinned host RAM:
//   - Zero GPU atomicAdd, zero extra VRAM allocation (0.000 MiB WDDM spill),
//     zero HIP Graph invalidation (device kernels dereference up_ptrs[e]/down_ptrs[e]!).
//   - Hybrid recency-decayed LFU + LRU tie-breaking with same-step pin protection
//     (never evicts an expert that was routed in the current step).
//   - Optional warm-start from pre-computed ranking order (e.g. moe-cache-ranking*.bin),
//     while converging to 94-99%+ hit rates even with no sidecar ranking file.
// ---------------------------------------------------------------------------

struct DynamicExpertCacheConfig {
    uint32_t              n_layers                = 0u;
    uint32_t              n_experts               = 0u;
    std::vector<uint32_t> layer_vram_slots;                // [n_layers] fixed VRAM slots per layer (<= n_experts)
    uint32_t              max_promotions_per_step = 16u;   // Cap async H2D expert copies per step
    uint32_t              decay_interval_steps    = 256u;  // Halve frequency counters periodically for shift adaptation
    uint32_t              min_admit_freq          = 1u;    // Minimum frequency before promoting a missed expert
};

struct ExpertSwapOp {
    uint32_t layer_idx      = 0u;
    uint32_t vram_slot      = 0u;
    uint32_t evict_expert   = 0u; // Previous resident expert returned to pinned host pointer
    uint32_t promote_expert = 0u; // Newly promoted expert copied H2D into vram_slot
};

struct DynamicExpertCacheStats {
    uint64_t total_lookups       = 0u;
    uint64_t vram_hits           = 0u;
    uint64_t host_misses         = 0u;
    uint64_t promotions_total    = 0u;
    uint64_t steps_recorded      = 0u;
    uint32_t total_vram_slots    = 0u;
    uint32_t total_host_experts  = 0u;
    double   hit_rate_pct        = 100.0;
};

class DynamicExpertCache {
public:
    DynamicExpertCache() noexcept = default;

    // Initializes the per-layer VRAM slot tables from an explicit initial placement
    // (`initial_vram_experts[layer]` lists up to `layer_vram_slots[layer]` expert IDs
    // placed in VRAM slots 0..k-1 at load time; remaining slots if any are filled in
    // ascending expert ID order).
    [[nodiscard]] core::Status initialize(
        const DynamicExpertCacheConfig& cfg,
        const std::vector<std::vector<uint32_t>>& initial_vram_experts);

    // Helper: distributes a byte budget across layers given per-layer expert pair bytes
    // and optional global priority order `(layer_idx, expert_id)`.
    // Pass `kUnlimitedMoeVramBudget` for unlimited ALL-VRAM placement; pass `0` for
    // strictly 0 VRAM experts (100% host-RAM placement).
    // Produces both `out_layer_vram_slots` and `out_initial_vram_experts`.
    [[nodiscard]] static core::Status plan_initial_placement(
        uint32_t n_layers,
        uint32_t n_experts,
        std::span<const uint64_t> layer_pair_bytes,
        uint64_t vram_budget_bytes,
        std::span<const std::pair<uint32_t, uint32_t>> priority_order,
        std::vector<uint32_t>& out_layer_vram_slots,
        std::vector<std::vector<uint32_t>>& out_initial_vram_experts);

    // Records routed expert IDs for one step (`layer_routed_ids[m]` holds T * top_k
    // expert IDs for MoE layer `m`) and returns bounded `ExpertSwapOp` promotions to
    // execute asynchronously before the next step.
    void record_step_and_plan(
        std::span<const std::span<const int32_t>> layer_routed_ids,
        std::vector<ExpertSwapOp>& out_swaps);

    [[nodiscard]] bool     initialized() const noexcept { return initialized_; }
    [[nodiscard]] uint32_t n_layers() const noexcept { return cfg_.n_layers; }
    [[nodiscard]] uint32_t n_experts() const noexcept { return cfg_.n_experts; }
    [[nodiscard]] int32_t  expert_vram_slot(uint32_t layer_idx, uint32_t expert_id) const noexcept;
    [[nodiscard]] int32_t  slot_resident_expert(uint32_t layer_idx, uint32_t vram_slot) const noexcept;
    [[nodiscard]] uint32_t layer_vram_slots(uint32_t layer_idx) const noexcept;
    [[nodiscard]] DynamicExpertCacheStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct LayerState {
        uint32_t             n_slots = 0u;
        std::vector<int32_t> expert_to_slot;  // [n_experts], -1 = pinned host RAM
        std::vector<int32_t> slot_to_expert;  // [n_slots], resident expert ID
        std::vector<uint32_t> freq;           // [n_experts], decayed LFU score
        std::vector<uint64_t> last_step;      // [n_experts], LRU step timestamp
        std::vector<uint64_t> seen_step_mark; // [n_experts], deduplicates within one step
    };

    bool                     initialized_      = false;
    DynamicExpertCacheConfig cfg_{};
    std::vector<LayerState>  layers_;
    uint64_t                 step_counter_     = 0u;
    uint64_t                 total_lookups_    = 0u;
    uint64_t                 vram_hits_        = 0u;
    uint64_t                 host_misses_      = 0u;
    uint64_t                 promotions_total_ = 0u;
    uint32_t                 total_vram_slots_ = 0u;
};

} // namespace valinor::core
