#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/hooks.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace valinor::engine::spec {

// ---------------------------------------------------------------------------
// Always-On Zero-VRAM Suffix / N-Gram Drafter (ADR-0009, Zone 1 Pure C++20)
//
// Maintains a pre-allocated rolling LZ77-style hash-chain index over recent
// prompt + generated tokens with ZERO GPU VRAM and ZERO hot-loop heap churn.
// Delivers free 1.3-2.5x speedups on code, edits, JSON, and repetitive text
// even without a neural -md draft GGUF, and composes seamlessly with DFlash2.
// ---------------------------------------------------------------------------
struct SuffixDrafterConfig {
    uint32_t min_match_len     = 3u;     // Minimum suffix match length to emit drafts (1..16)
    uint32_t max_match_len     = 32u;    // Maximum backward match length compared per candidate
    uint32_t max_draft_len     = 14u;    // Max continuation tokens drafted (<= 15)
    uint32_t max_window_tokens = 65536u; // Bounded token history window
    uint32_t max_chain_steps   = 32u;    // Bounded hash-chain walk per lookup -> O(1) amortized
    uint32_t hash_table_bits   = 16u;    // 2^16 = 65536 buckets (pre-allocated once)
    float    draft_prob_base   = 1.0f;   // Point-mass 1.0f for deterministic exact suffix matches (lossless temp > 0)

    [[nodiscard]] core::Status validate() const;
};

struct SuffixDrafterStats {
    uint64_t queries_total       = 0u;
    uint64_t hits_total          = 0u;
    uint64_t drafted_tokens_sum  = 0u;
    uint32_t last_match_len      = 0u;
    uint32_t last_draft_len      = 0u;
    uint32_t history_len         = 0u;
};

class SuffixDrafter final : public IDrafter {
public:
    explicit SuffixDrafter(const SuffixDrafterConfig& cfg = {});

    [[nodiscard]] static core::Result<SuffixDrafter> create(const SuffixDrafterConfig& cfg = {});

    // Pure-C++ history & rollback controls (zero heap allocations once initialized!)
    void reset_state() noexcept override;
    [[nodiscard]] core::Status observe_prompt(std::span<const int32_t> prompt_tokens) override;
    void observe_token(int32_t token_id) noexcept;
    void rollback(uint32_t n_tokens) noexcept;

    // IDrafter contract (0 VRAM, never evicts)
    [[nodiscard]] std::span<const uint32_t> target_tap_layers() const noexcept override { return {}; }

    [[nodiscard]] core::Status propose_tree(
        const runtime::HipStream& stream,
        int32_t anchor_token,
        const void* tapped_hidden_dev,
        const TreeConfig& cfg,
        DraftTree& out_tree) override;

    // Pure-C++ direct proposal helper (callable without HipStream in Zone 1 tests).
    [[nodiscard]] core::Status propose_tree_cpu(
        int32_t anchor_token,
        const TreeConfig& cfg,
        DraftTree& out_tree);

    [[nodiscard]] core::Status commit_accepted(
        std::span<const int32_t> accepted_tokens,
        std::span<const int32_t> accepted_slots) override;

    [[nodiscard]] core::Status evict_for_prefill() override { return core::Status::Ok(); }
    [[nodiscard]] core::Status restore_after_prefill(
        const runtime::HipStream& /*stream*/,
        runtime::VramArena& /*arena*/) override { return core::Status::Ok(); }
    [[nodiscard]] bool     is_evicted() const noexcept override { return false; }
    [[nodiscard]] uint64_t resident_vram_bytes() const noexcept override { return 0u; }

    void set_max_draft_len(uint32_t max_len) noexcept {
        cfg_.max_draft_len = (max_len < DraftTree::kMaxNodes) ? max_len : (DraftTree::kMaxNodes - 1u);
    }

    [[nodiscard]] const SuffixDrafterConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] SuffixDrafterStats         stats() const noexcept { return stats_; }
    [[nodiscard]] uint32_t                   history_size() const noexcept { return history_len_; }
    [[nodiscard]] std::span<const int32_t>   history() const noexcept {
        return std::span<const int32_t>(history_.data(), history_len_);
    }

private:
    void compact_window_if_full() noexcept;
    void index_position(uint32_t end_pos) noexcept;
    [[nodiscard]] uint32_t hash_ngram_ending_at(
        const int32_t* data,
        uint32_t end_pos) const noexcept;
    [[nodiscard]] uint32_t hash_virtual_suffix(int32_t trailing_token) const noexcept;

    SuffixDrafterConfig  cfg_{};
    std::vector<int32_t> history_;       // Fixed capacity = max_window_tokens
    std::vector<int32_t> prev_pos_;      // Fixed capacity = max_window_tokens (-1 = end of chain)
    std::vector<int32_t> bucket_head_;   // Fixed size = (1 << hash_table_bits) (-1 = empty)
    uint32_t             history_len_ = 0u;
    uint32_t             hash_mask_   = 0u;
    SuffixDrafterStats   stats_{};
};

// ---------------------------------------------------------------------------
// CompositeDrafter — Composes Always-On SuffixDrafter + Neural IDrafter (DFlash2)
//   Uses zero-latency suffix match whenever match_len >= min_override_match_len,
//   otherwise delegates transparently to the neural drafter.
// ---------------------------------------------------------------------------
struct CompositeDrafterConfig {
    uint32_t min_override_match_len = 4u; // Suffix match length threshold to bypass neural step
    uint32_t min_override_draft_len = 2u; // Minimum drafted continuation tokens required to override
};

struct CompositeDrafterStats {
    uint64_t suffix_proposals = 0u;
    uint64_t neural_proposals = 0u;
};

class CompositeDrafter final : public IDrafter {
public:
    CompositeDrafter(
        SuffixDrafter* suffix,
        IDrafter* neural,
        const CompositeDrafterConfig& cfg = {}) noexcept;

    void reset_state() noexcept override;
    [[nodiscard]] core::Status observe_prompt(std::span<const int32_t> prompt_tokens) override;
    [[nodiscard]] core::Status ingest_taps(
        const runtime::HipStream& stream,
        const void* const* tap_ptrs_dev,
        uint32_t n_taps,
        uint32_t n_tokens,
        const int32_t* accepted_slots_opt = nullptr) override;

    [[nodiscard]] std::span<const uint32_t> target_tap_layers() const noexcept override;
    [[nodiscard]] uint32_t tap_tail_window() const noexcept override;

    [[nodiscard]] core::Status propose_tree(
        const runtime::HipStream& stream,
        int32_t anchor_token,
        const void* tapped_hidden_dev,
        const TreeConfig& cfg,
        DraftTree& out_tree) override;

    [[nodiscard]] core::Status commit_accepted(
        std::span<const int32_t> accepted_tokens,
        std::span<const int32_t> accepted_slots) override;

    [[nodiscard]] core::Status evict_for_prefill() override;
    [[nodiscard]] core::Status restore_after_prefill(
        const runtime::HipStream& stream,
        runtime::VramArena& arena) override;
    [[nodiscard]] bool     is_evicted() const noexcept override;
    [[nodiscard]] uint64_t resident_vram_bytes() const noexcept override;

    [[nodiscard]] const void* host_fc_src_ptr() const noexcept override;
    [[nodiscard]] void*       host_fc_stage_dst_ptr() const noexcept override;
    [[nodiscard]] uint64_t    host_fc_bytes() const noexcept override;
    void                      set_fc_staged_ready(bool ready) noexcept override;
    void                      set_fc_staged_ptr(void* dev_ptr) noexcept override;

    void set_graphs_enabled(bool enabled) noexcept override;
    void reset_graphs() noexcept override;

    void set_suffix_enabled(bool enabled) noexcept { suffix_enabled_ = enabled; }
    [[nodiscard]] bool suffix_enabled() const noexcept { return suffix_enabled_; }
    [[nodiscard]] SuffixDrafter* suffix_drafter() const noexcept { return suffix_; }
    [[nodiscard]] IDrafter*      neural_drafter() const noexcept { return neural_; }

    [[nodiscard]] CompositeDrafterStats stats() const noexcept { return stats_; }

private:
    SuffixDrafter*         suffix_         = nullptr;
    IDrafter*              neural_         = nullptr;
    CompositeDrafterConfig cfg_{};
    CompositeDrafterStats  stats_{};
    bool                   suffix_enabled_ = true;
};

} // namespace valinor::engine::spec
