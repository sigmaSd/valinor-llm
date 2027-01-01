#include "valinor/engine/hooks.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

namespace valinor::engine {

namespace {

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

} // namespace

std::string_view loop_kv_mode_name(LoopKvMode mode) noexcept {
    switch (mode) {
        case LoopKvMode::Shared:  return "shared";
        case LoopKvMode::PerIter: return "per_iter";
    }
    return "unknown";
}

std::optional<LoopKvMode> parse_loop_kv_mode(std::string_view name) noexcept {
    const std::string low = to_lower_ascii(name);
    if (low == "shared") {
        return LoopKvMode::Shared;
    }
    if (low == "per_iter" || low == "per-iter" || low == "periter" ||
        low == "per_loop" || low == "per-loop" || low == "perloop") {
        return LoopKvMode::PerIter;
    }
    return std::nullopt;
}

core::Status LoopConfig::validate(uint32_t n_layers) const {
    if (loop_count == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoopConfig::loop_count must be >= 1");
    }
    if (kv_mode != LoopKvMode::Shared && kv_mode != LoopKvMode::PerIter) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoopConfig invalid kv_mode");
    }
    if (max_loop_count > 0u && loop_count > max_loop_count) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoopConfig::loop_count exceeds max_loop_count");
    }
    if (!std::isfinite(input_mix_alpha) || input_mix_alpha < 0.0f || input_mix_alpha > 1.0f) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoopConfig::input_mix_alpha must be in [0, 1]");
    }
    if (!std::isfinite(halt_threshold) || halt_threshold < 0.0f || halt_threshold > 1.0f) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoopConfig::halt_threshold must be in [0, 1]");
    }
    if (loop_count == 1u && loop_start == 0u && loop_end == 0u) {
        return core::Status::Ok();
    }
    if (n_layers == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoopConfig requires n_layers > 0");
    }
    if (loop_start >= loop_end || loop_end > n_layers) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoopConfig range [loop_start, loop_end) out of layer bounds");
    }
    return core::Status::Ok();
}

uint32_t LoopConfig::total_kv_layer_slots(uint32_t n_layers) const noexcept {
    if (!is_active() || kv_mode == LoopKvMode::Shared || loop_end > n_layers) {
        return n_layers;
    }
    const uint32_t looped_span = loop_end - loop_start;
    return n_layers + (loop_count - 1u) * looped_span;
}

uint32_t LoopConfig::max_kv_layer_slots(uint32_t n_layers) const noexcept {
    const uint32_t eff_max = effective_max_loop_count();
    if (eff_max <= 1u || kv_mode == LoopKvMode::Shared || loop_end <= loop_start || loop_end > n_layers) {
        return n_layers;
    }
    const uint32_t looped_span = loop_end - loop_start;
    return n_layers + (eff_max - 1u) * looped_span;
}

uint32_t LoopConfig::kv_slot_for(
    uint32_t layer_idx,
    uint32_t iter,
    uint32_t n_layers) const noexcept {
    if (!is_active() || kv_mode == LoopKvMode::Shared || iter == 0u ||
        layer_idx < loop_start || layer_idx >= loop_end || loop_end > n_layers) {
        return layer_idx;
    }
    const uint32_t looped_span = loop_end - loop_start;
    const uint32_t clamped_iter = std::min(iter, loop_count - 1u);
    return n_layers + (clamped_iter - 1u) * looped_span + (layer_idx - loop_start);
}

std::string_view projection_kind_name(ProjectionKind kind) noexcept {
    switch (kind) {
        case ProjectionKind::AttnQ:    return "attn_q";
        case ProjectionKind::AttnK:    return "attn_k";
        case ProjectionKind::AttnV:    return "attn_v";
        case ProjectionKind::AttnGate: return "attn_gate";
        case ProjectionKind::AttnO:    return "attn_output";
        case ProjectionKind::FfnGate:  return "ffn_gate";
        case ProjectionKind::FfnUp:    return "ffn_up";
        case ProjectionKind::FfnDown:  return "ffn_down";
        case ProjectionKind::LmHead:   return "lm_head";
        case ProjectionKind::SsmIn:    return "ssm_in";
        case ProjectionKind::SsmOut:   return "ssm_out";
        case ProjectionKind::MoeUp:     return "ffn_up_shexp";
        case ProjectionKind::MoeDown:   return "ffn_down_shexp";
        case ProjectionKind::TokenEmbd: return "token_embd";
    }
    return "unknown";
}

core::Status TreeConfig::validate() const {
    if (!std::isfinite(alpha) || alpha <= 0.0f) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "TreeConfig::alpha must be finite and > 0");
    }
    if (!std::isfinite(min_p) || min_p < 0.0f || min_p > 1.0f) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "TreeConfig::min_p must be in [0, 1]");
    }
    if (max_nodes == 0u || max_nodes > DraftTree::kMaxNodes) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "TreeConfig::max_nodes must be in [1, 16]");
    }
    if (pad_to == 0u || pad_to > DraftTree::kMaxNodes || pad_to < max_nodes) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "TreeConfig::pad_to must be in [max_nodes, 16]");
    }
    return core::Status::Ok();
}

DraftTree DraftTree::make_chain(
    std::span<const int32_t> chain_tokens,
    std::span<const float> probs,
    uint32_t pad_to_len) {
    DraftTree tree{};
    const uint32_t count = static_cast<uint32_t>(
        std::min<size_t>(chain_tokens.size(), static_cast<size_t>(kMaxNodes)));
    tree.n_nodes = count;
    tree.pad_to  = std::clamp<uint32_t>(pad_to_len, std::max<uint32_t>(1u, count), kMaxNodes);
    for (uint32_t i = 0u; i < kMaxNodes; ++i) {
        tree.tokens[i]      = (i < count) ? chain_tokens[i] : 0;
        tree.parents[i]     = (i == 0u) ? -1 : ((i < count) ? static_cast<int32_t>(i - 1u) : -1);
        tree.depths[i]      = (i < count) ? i : 0u;
        tree.tree_masks[i]  = 0u;
        tree.draft_probs[i] = (i < count) ? ((i < probs.size()) ? probs[i] : 1.0f) : 0.0f;
    }
    if (count > 0u) {
        (void)tree.finalize_and_validate();
    }
    return tree;
}

core::Status DraftTree::finalize_and_validate() {
    if (n_nodes == 0u || n_nodes > kMaxNodes) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DraftTree::n_nodes must be in [1, 16]");
    }
    if (pad_to < n_nodes || pad_to > kMaxNodes) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DraftTree::pad_to must be in [n_nodes, 16]");
    }
    if (parents[0] != -1) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DraftTree root node 0 must have parent == -1");
    }

    depths[0]     = 0u;
    tree_masks[0] = 1u;
    if (!std::isfinite(draft_probs[0]) || draft_probs[0] < 0.0f || draft_probs[0] > 1.0f) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DraftTree root draft_prob out of [0, 1]");
    }

    for (uint32_t i = 1u; i < n_nodes; ++i) {
        const int32_t p = parents[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "DraftTree requires strict DFS parent ordering (0 <= parent[i] < i)");
        }
        if (!std::isfinite(draft_probs[i]) || draft_probs[i] < 0.0f || draft_probs[i] > 1.0f) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "DraftTree draft_prob out of [0, 1]");
        }
        const uint32_t pu = static_cast<uint32_t>(p);
        depths[i]         = depths[pu] + 1u;
        tree_masks[i]     = tree_masks[pu] | (1u << i);
    }

    for (uint32_t i = n_nodes; i < kMaxNodes; ++i) {
        depths[i]     = 0u;
        tree_masks[i] = 0u;
    }
    return core::Status::Ok();
}

void DraftTree::prune_excluded_tokens(std::span<const int32_t> excluded) noexcept {
    if (excluded.empty() || n_nodes <= 1u) {
        return;
    }
    const uint32_t orig_n = std::min<uint32_t>(n_nodes, kMaxNodes);
    std::array<int32_t, kMaxNodes> remap{};
    remap.fill(-1);
    remap[0] = 0;

    uint32_t out_n      = 1u;
    bool     pruned_any = false;
    for (uint32_t i = 1u; i < orig_n; ++i) {
        const int32_t old_p = parents[i];
        bool drop = (old_p < 0 || static_cast<uint32_t>(old_p) >= i ||
                     remap[static_cast<uint32_t>(old_p)] < 0);
        if (!drop) {
            const int32_t tok = tokens[i];
            for (int32_t ex : excluded) {
                if (tok == ex) {
                    drop = true;
                    break;
                }
            }
        }
        if (drop) {
            pruned_any = true;
            continue;
        }
        const uint32_t dst = out_n++;
        remap[i]         = static_cast<int32_t>(dst);
        tokens[dst]      = tokens[i];
        parents[dst]     = remap[static_cast<uint32_t>(old_p)];
        draft_probs[dst] = draft_probs[i];
    }
    if (!pruned_any) {
        return;
    }
    n_nodes = out_n;
    for (uint32_t i = out_n; i < kMaxNodes; ++i) {
        tokens[i]      = tokens[0];
        parents[i]     = -1;
        depths[i]      = 0u;
        tree_masks[i]  = 0u;
        draft_probs[i] = 0.0f;
    }
    (void)finalize_and_validate();
}

} // namespace valinor::engine
