#include "valinor/engine/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace valinor::engine::spec {

namespace {

inline uint64_t mix_token_hash(uint64_t h, int32_t tok) noexcept {
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9E3779B97F4A7C15ULL;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 31u);
    return h;
}

} // namespace

core::Status SuffixDrafterConfig::validate() const {
    if (min_match_len == 0u || min_match_len > 16u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "SuffixDrafterConfig::min_match_len must be in [1, 16]");
    }
    if (max_match_len < min_match_len || max_match_len > 256u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "SuffixDrafterConfig::max_match_len must be in [min_match_len, 256]");
    }
    if (max_draft_len == 0u || max_draft_len >= DraftTree::kMaxNodes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "SuffixDrafterConfig::max_draft_len must be in [1, 15]");
    }
    if (max_window_tokens < min_match_len + 2u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "SuffixDrafterConfig::max_window_tokens too small");
    }
    if (max_chain_steps == 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "SuffixDrafterConfig::max_chain_steps must be > 0");
    }
    if (hash_table_bits < 4u || hash_table_bits > 20u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "SuffixDrafterConfig::hash_table_bits must be in [4, 20]");
    }
    if (!std::isfinite(draft_prob_base) || draft_prob_base <= 0.0f || draft_prob_base > 1.0f) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "SuffixDrafterConfig::draft_prob_base must be in (0, 1]");
    }
    return core::Status::Ok();
}

SuffixDrafter::SuffixDrafter(const SuffixDrafterConfig& cfg)
    : cfg_(cfg),
      history_(cfg.max_window_tokens, 0),
      prev_pos_(cfg.max_window_tokens, -1),
      bucket_head_(size_t{1u} << cfg.hash_table_bits, -1),
      history_len_(0u),
      hash_mask_((1u << cfg.hash_table_bits) - 1u) {}

core::Result<SuffixDrafter> SuffixDrafter::create(const SuffixDrafterConfig& cfg) {
    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }
    return SuffixDrafter(cfg);
}

void SuffixDrafter::reset_state() noexcept {
    history_len_ = 0u;
    std::fill(bucket_head_.begin(), bucket_head_.end(), -1);
    stats_.last_match_len = 0u;
    stats_.last_draft_len = 0u;
    stats_.history_len    = 0u;
}

uint32_t SuffixDrafter::hash_ngram_ending_at(const int32_t* data, uint32_t end_pos) const noexcept {
    uint64_t h = 14695981039346656037ULL;
    const uint32_t start = end_pos + 1u - cfg_.min_match_len;
    for (uint32_t i = start; i <= end_pos; ++i) {
        h = mix_token_hash(h, data[i]);
    }
    return static_cast<uint32_t>(h) & hash_mask_;
}

uint32_t SuffixDrafter::hash_virtual_suffix(int32_t trailing_token) const noexcept {
    uint64_t h = 14695981039346656037ULL;
    const uint32_t take_from_hist = cfg_.min_match_len - 1u;
    const uint32_t start          = history_len_ - take_from_hist;
    for (uint32_t i = start; i < history_len_; ++i) {
        h = mix_token_hash(h, history_[i]);
    }
    h = mix_token_hash(h, trailing_token);
    return static_cast<uint32_t>(h) & hash_mask_;
}

void SuffixDrafter::index_position(uint32_t end_pos) noexcept {
    if (end_pos + 1u < cfg_.min_match_len) {
        prev_pos_[end_pos] = -1;
        return;
    }
    const uint32_t bucket = hash_ngram_ending_at(history_.data(), end_pos);
    prev_pos_[end_pos]    = bucket_head_[bucket];
    bucket_head_[bucket]  = static_cast<int32_t>(end_pos);
}

void SuffixDrafter::compact_window_if_full() noexcept {
    if (history_len_ < cfg_.max_window_tokens) {
        return;
    }
    // Keep the most recent half of the window and rebuild the hash index in-place (zero heap alloc!).
    const uint32_t keep = cfg_.max_window_tokens / 2u;
    const uint32_t drop = history_len_ - keep;
    std::memmove(history_.data(), history_.data() + drop, static_cast<size_t>(keep) * sizeof(int32_t));
    history_len_ = keep;
    std::fill(bucket_head_.begin(), bucket_head_.end(), -1);
    for (uint32_t pos = 0u; pos < history_len_; ++pos) {
        index_position(pos);
    }
}

void SuffixDrafter::observe_token(int32_t token_id) noexcept {
    compact_window_if_full();
    const uint32_t pos = history_len_++;
    history_[pos]      = token_id;
    index_position(pos);
    stats_.history_len = history_len_;
}

core::Status SuffixDrafter::observe_prompt(std::span<const int32_t> prompt_tokens) {
    reset_state();
    // If prompt exceeds window, only retain the trailing max_window_tokens.
    const size_t start = (prompt_tokens.size() > cfg_.max_window_tokens)
                             ? (prompt_tokens.size() - cfg_.max_window_tokens)
                             : 0u;
    for (size_t i = start; i < prompt_tokens.size(); ++i) {
        observe_token(prompt_tokens[i]);
    }
    return core::Status::Ok();
}

void SuffixDrafter::rollback(uint32_t n_tokens) noexcept {
    if (n_tokens == 0u || history_len_ == 0u) {
        return;
    }
    const uint32_t new_len = (n_tokens >= history_len_) ? 0u : (history_len_ - n_tokens);
    // Unlink rolled-back positions from bucket heads in reverse order so hash chains stay exact!
    for (uint32_t pos = history_len_; pos > new_len; --pos) {
        const uint32_t idx = pos - 1u;
        if (idx + 1u >= cfg_.min_match_len) {
            const uint32_t bucket = hash_ngram_ending_at(history_.data(), idx);
            if (bucket_head_[bucket] == static_cast<int32_t>(idx)) {
                bucket_head_[bucket] = prev_pos_[idx];
            }
        }
        prev_pos_[idx] = -1;
    }
    history_len_       = new_len;
    stats_.history_len = history_len_;
}

core::Status SuffixDrafter::propose_tree_cpu(
    int32_t anchor_token,
    const TreeConfig& cfg,
    DraftTree& out_tree) {
    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }
    ++stats_.queries_total;
    stats_.last_match_len = 0u;
    stats_.last_draft_len = 0u;

    // Determine whether anchor_token is already at history_.back() or forms a virtual trailing token.
    const bool anchor_is_back = (history_len_ > 0u && history_[history_len_ - 1u] == anchor_token);
    const uint32_t query_len  = anchor_is_back ? history_len_ : (history_len_ + 1u);

    auto query_at = [&](uint32_t idx) noexcept -> int32_t {
        if (!anchor_is_back && idx == history_len_) {
            return anchor_token;
        }
        return history_[idx];
    };

    const uint32_t max_continuations = std::min<uint32_t>(
        cfg_.max_draft_len,
        (cfg.max_nodes > 1u) ? (cfg.max_nodes - 1u) : 0u);

    uint32_t best_match_len = 0u;
    int32_t  best_end_pos   = -1;

    if (max_continuations > 0u && query_len >= cfg_.min_match_len && history_len_ >= cfg_.min_match_len + 1u) {
        const uint32_t bucket = anchor_is_back
                                    ? hash_ngram_ending_at(history_.data(), history_len_ - 1u)
                                    : hash_virtual_suffix(anchor_token);
        const uint32_t max_valid_end = history_len_ - 2u;
        const uint32_t q_end         = query_len - 1u;

        int32_t  cand  = bucket_head_[bucket];
        uint32_t steps = 0u;
        while (cand >= 0 && steps < cfg_.max_chain_steps) {
            const uint32_t c_end = static_cast<uint32_t>(cand);
            cand = prev_pos_[c_end];

            // Candidate must have at least 1 continuation token after c_end in history_
            if (c_end > max_valid_end || c_end + 1u >= history_len_) {
                continue;
            }
            ++steps;

            // Measure exact backward suffix match length up to max_match_len
            const uint32_t limit = std::min<uint32_t>(cfg_.max_match_len, c_end + 1u);
            uint32_t mlen = 0u;
            while (mlen < limit && history_[c_end - mlen] == query_at(q_end - mlen)) {
                ++mlen;
            }

            // Strictly prefer longest exact match; hash chain visits most recent first so strict '>' breaks ties by recency!
            if (mlen >= cfg_.min_match_len && mlen > best_match_len) {
                best_match_len = mlen;
                best_end_pos   = static_cast<int32_t>(c_end);
                if (best_match_len == cfg_.max_match_len) {
                    break;
                }
            }
        }
    }

    std::array<int32_t, DraftTree::kMaxNodes> chain{};
    std::array<float,   DraftTree::kMaxNodes> probs{};
    chain[0] = anchor_token;
    probs[0] = 1.0f;
    uint32_t n_chain = 1u;

    if (best_end_pos >= 0 && best_match_len >= cfg_.min_match_len) {
        const uint32_t start_cont = static_cast<uint32_t>(best_end_pos) + 1u;
        const uint32_t avail_cont = history_len_ - start_cont;
        const uint32_t n_draft    = std::min<uint32_t>(max_continuations, avail_cont);
        for (uint32_t i = 0u; i < n_draft; ++i) {
            chain[1u + i] = history_[start_cont + i];
            probs[1u + i] = cfg_.draft_prob_base;
        }
        n_chain = 1u + n_draft;
        ++stats_.hits_total;
        stats_.drafted_tokens_sum += n_draft;
        stats_.last_match_len      = best_match_len;
        stats_.last_draft_len      = n_draft;
    }

    out_tree = DraftTree::make_chain(
        std::span<const int32_t>(chain.data(), n_chain),
        std::span<const float>(probs.data(), n_chain),
        cfg.pad_to);
    return out_tree.finalize_and_validate();
}

core::Status SuffixDrafter::propose_tree(
    const runtime::HipStream& /*stream*/,
    int32_t anchor_token,
    const void* /*tapped_hidden_dev*/,
    const TreeConfig& cfg,
    DraftTree& out_tree) {
    return propose_tree_cpu(anchor_token, cfg, out_tree);
}

core::Status SuffixDrafter::commit_accepted(
    std::span<const int32_t> accepted_tokens,
    std::span<const int32_t> /*accepted_slots*/) {
    for (int32_t tok : accepted_tokens) {
        observe_token(tok);
    }
    return core::Status::Ok();
}

// ---------------------------------------------------------------------------
// CompositeDrafter
// ---------------------------------------------------------------------------
CompositeDrafter::CompositeDrafter(
    SuffixDrafter* suffix,
    IDrafter* neural,
    const CompositeDrafterConfig& cfg) noexcept
    : suffix_(suffix), neural_(neural), cfg_(cfg) {}

void CompositeDrafter::reset_state() noexcept {
    if (suffix_ != nullptr) {
        suffix_->reset_state();
    }
    if (neural_ != nullptr) {
        neural_->reset_state();
    }
}

core::Status CompositeDrafter::observe_prompt(std::span<const int32_t> prompt_tokens) {
    if (suffix_ != nullptr) {
        if (auto st = suffix_->observe_prompt(prompt_tokens); !st.ok()) {
            return st;
        }
    }
    if (neural_ != nullptr) {
        return neural_->observe_prompt(prompt_tokens);
    }
    return core::Status::Ok();
}

core::Status CompositeDrafter::ingest_taps(
    const runtime::HipStream& stream,
    const void* const* tap_ptrs_dev,
    uint32_t n_taps,
    uint32_t n_tokens,
    const int32_t* accepted_slots_opt) {
    if (neural_ != nullptr) {
        return neural_->ingest_taps(stream, tap_ptrs_dev, n_taps, n_tokens, accepted_slots_opt);
    }
    return core::Status::Ok();
}

std::span<const uint32_t> CompositeDrafter::target_tap_layers() const noexcept {
    return (neural_ != nullptr) ? neural_->target_tap_layers() : std::span<const uint32_t>{};
}

uint32_t CompositeDrafter::tap_tail_window() const noexcept {
    return (neural_ != nullptr) ? neural_->tap_tail_window() : 0u;
}

core::Status CompositeDrafter::propose_tree(
    const runtime::HipStream& stream,
    int32_t anchor_token,
    const void* tapped_hidden_dev,
    const TreeConfig& cfg,
    DraftTree& out_tree) {
    if (suffix_ == nullptr && neural_ == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "CompositeDrafter has neither suffix nor neural drafter attached");
    }

    if (suffix_ != nullptr && suffix_enabled_ && suffix_->config().max_draft_len > 0u) {
        DraftTree suffix_tree{};
        if (auto st = suffix_->propose_tree(stream, anchor_token, nullptr, cfg, suffix_tree); !st.ok()) {
            return st;
        }
        const auto s = suffix_->stats();
        const bool strong_suffix_hit =
            (s.last_match_len >= cfg_.min_override_match_len) &&
            (s.last_draft_len >= cfg_.min_override_draft_len);
        if (strong_suffix_hit || neural_ == nullptr || neural_->is_evicted()) {
            out_tree = suffix_tree;
            ++stats_.suffix_proposals;
            return core::Status::Ok();
        }
    }
    if (neural_ == nullptr) {
        const int32_t root_tok = anchor_token;
        const float   root_p   = 1.0f;
        out_tree = DraftTree::make_chain(
            std::span<const int32_t>(&root_tok, 1u),
            std::span<const float>(&root_p, 1u),
            cfg.pad_to);
        return out_tree.finalize_and_validate();
    }

    ++stats_.neural_proposals;
    return neural_->propose_tree(stream, anchor_token, tapped_hidden_dev, cfg, out_tree);
}

core::Status CompositeDrafter::commit_accepted(
    std::span<const int32_t> accepted_tokens,
    std::span<const int32_t> accepted_slots) {
    if (suffix_ != nullptr) {
        if (auto st = suffix_->commit_accepted(accepted_tokens, accepted_slots); !st.ok()) {
            return st;
        }
    }
    if (neural_ != nullptr) {
        return neural_->commit_accepted(accepted_tokens, accepted_slots);
    }
    return core::Status::Ok();
}

core::Status CompositeDrafter::evict_for_prefill() {
    return (neural_ != nullptr) ? neural_->evict_for_prefill() : core::Status::Ok();
}

core::Status CompositeDrafter::restore_after_prefill(
    const runtime::HipStream& stream,
    runtime::VramArena& arena) {
    return (neural_ != nullptr) ? neural_->restore_after_prefill(stream, arena) : core::Status::Ok();
}

bool CompositeDrafter::is_evicted() const noexcept {
    return (neural_ != nullptr) && neural_->is_evicted();
}

uint64_t CompositeDrafter::resident_vram_bytes() const noexcept {
    return (neural_ != nullptr) ? neural_->resident_vram_bytes() : 0u;
}

const void* CompositeDrafter::host_fc_src_ptr() const noexcept {
    return (neural_ != nullptr) ? neural_->host_fc_src_ptr() : nullptr;
}

void* CompositeDrafter::host_fc_stage_dst_ptr() const noexcept {
    return (neural_ != nullptr) ? neural_->host_fc_stage_dst_ptr() : nullptr;
}

uint64_t CompositeDrafter::host_fc_bytes() const noexcept {
    return (neural_ != nullptr) ? neural_->host_fc_bytes() : 0u;
}

void CompositeDrafter::set_fc_staged_ready(bool ready) noexcept {
    if (neural_ != nullptr) {
        neural_->set_fc_staged_ready(ready);
    }
}

void CompositeDrafter::set_fc_staged_ptr(void* dev_ptr) noexcept {
    if (neural_ != nullptr) {
        neural_->set_fc_staged_ptr(dev_ptr);
    }
}

void CompositeDrafter::set_graphs_enabled(bool enabled) noexcept {
    if (neural_ != nullptr) {
        neural_->set_graphs_enabled(enabled);
    }
}

void CompositeDrafter::reset_graphs() noexcept {
    if (neural_ != nullptr) {
        neural_->reset_graphs();
    }
}

} // namespace valinor::engine::spec
