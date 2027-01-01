#include "valinor/engine/spec/tree_builder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace valinor::engine::spec {

namespace {

struct ExpansionNode {
    int32_t  token_id    = 0;
    int32_t  parent      = -1;
    uint32_t depth       = 0u; // 0 = root anchor, 1 = slots[0], ..., d = slots[d-1]
    uint32_t cand_index  = 0u; // Index within slots[depth-1] (0 for root)
    float    cond_prob   = 1.0f;
    float    priority    = 1.0f;
};

struct CandidateEdge {
    uint32_t parent_idx = 0u;
    uint32_t depth      = 1u;
    uint32_t cand_idx   = 0u;
    int32_t  token_id   = 0;
    float    cond_prob  = 0.0f;
    float    priority   = 0.0f;
};

bool edge_better(const CandidateEdge& a, const CandidateEdge& b) noexcept {
    if (a.priority != b.priority) {
        return a.priority > b.priority;
    }
    if (a.cond_prob != b.cond_prob) {
        return a.cond_prob > b.cond_prob;
    }
    if (a.depth != b.depth) {
        return a.depth < b.depth;
    }
    return a.token_id < b.token_id;
}

void compute_softmax_probs(
    const float* scores,
    uint32_t k,
    std::array<float, kMaxSelectorTopK>& out_probs) noexcept {
    float max_s = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0u; i < k; ++i) {
        if (std::isfinite(scores[i])) {
            max_s = std::max(max_s, scores[i]);
        }
    }
    if (!std::isfinite(max_s)) {
        const float uniform = (k > 0u) ? (1.0f / static_cast<float>(k)) : 0.0f;
        for (uint32_t i = 0u; i < k; ++i) {
            out_probs[i] = uniform;
        }
        return;
    }
    double sum_e = 0.0;
    for (uint32_t i = 0u; i < k; ++i) {
        const double e = std::isfinite(scores[i])
                             ? std::exp(static_cast<double>(scores[i] - max_s))
                             : 0.0;
        out_probs[i] = static_cast<float>(e);
        sum_e += e;
    }
    const double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
    for (uint32_t i = 0u; i < k; ++i) {
        out_probs[i] = static_cast<float>(static_cast<double>(out_probs[i]) * inv_sum);
    }
}

constexpr uint32_t kMaxFrontierEdges = DraftTree::kMaxNodes * kMaxSelectorTopK;

struct FixedFrontier {
    std::array<CandidateEdge, kMaxFrontierEdges> data{};
    uint32_t                                     size = 0u;

    void push_back(const CandidateEdge& e) noexcept {
        data[size++] = e;
    }
};

struct FixedChildren {
    std::array<std::array<uint32_t, DraftTree::kMaxNodes>, DraftTree::kMaxNodes> items{};
    std::array<uint32_t, DraftTree::kMaxNodes>                                   counts{};
};

void push_children_for_node(
    uint32_t parent_idx,
    const ExpansionNode& parent_node,
    std::span<const CandidateSlot> slots,
    std::span<const float> transition_scores,
    uint32_t transition_stride_k,
    const TreeConfig& cfg,
    FixedFrontier& frontier) {
    const uint32_t slot_idx = parent_node.depth;
    if (slot_idx >= slots.size()) {
        return;
    }
    const CandidateSlot& slot = slots[slot_idx];
    const uint32_t k = std::min<uint32_t>(slot.k, kMaxSelectorTopK);
    if (k == 0u) {
        return;
    }

    const bool use_transitions =
        !transition_scores.empty() &&
        transition_stride_k >= k &&
        parent_node.cand_index < transition_stride_k;

    std::array<float, kMaxSelectorTopK> raw_scores{};
    if (use_transitions) {
        const size_t base = (static_cast<size_t>(slot_idx) * transition_stride_k +
                             static_cast<size_t>(parent_node.cand_index)) *
                            transition_stride_k;
        for (uint32_t b = 0u; b < k; ++b) {
            raw_scores[b] = transition_scores[base + b];
        }
    } else {
        for (uint32_t b = 0u; b < k; ++b) {
            raw_scores[b] = slot.unary_logits[b];
        }
    }

    std::array<float, kMaxSelectorTopK> probs{};
    compute_softmax_probs(raw_scores.data(), k, probs);

    float max_p = 0.0f;
    for (uint32_t b = 0u; b < k; ++b) {
        max_p = std::max(max_p, probs[b]);
    }
    const float p_thresh = cfg.min_p * max_p;

    for (uint32_t b = 0u; b < k; ++b) {
        const float p = probs[b];
        if (p <= 0.0f || p < p_thresh) {
            continue;
        }
        const int32_t tok = slot.token_ids[b];
        if (tok < 0) {
            continue;
        }
        CandidateEdge e{};
        e.parent_idx = parent_idx;
        e.depth      = parent_node.depth + 1u;
        e.cand_idx   = b;
        e.token_id   = tok;
        e.cond_prob  = std::clamp(p, 0.0f, 1.0f);
        e.priority   = parent_node.priority * cfg.alpha * e.cond_prob;
        frontier.push_back(e);
    }
}

void dfs_emit_preorder(
    uint32_t old_idx,
    int32_t new_parent,
    const std::array<ExpansionNode, DraftTree::kMaxNodes>& nodes,
    const FixedChildren& children,
    DraftTree& out_tree) noexcept {
    const uint32_t new_idx = out_tree.n_nodes++;
    out_tree.tokens[new_idx]      = nodes[old_idx].token_id;
    out_tree.parents[new_idx]     = new_parent;
    // Best-first DFS trees are deterministic candidate sets (not stochastic samples from q);
    // emitting point-mass 1.0f activates exact lossless sequential tree verification on temp > 0.
    out_tree.draft_probs[new_idx] = 1.0f;

    const uint32_t n_ch = children.counts[old_idx];
    for (uint32_t ci = 0u; ci < n_ch; ++ci) {
        dfs_emit_preorder(children.items[old_idx][ci], static_cast<int32_t>(new_idx), nodes, children, out_tree);
    }
}

} // namespace

bool is_primary_spine(std::span<const int32_t> accepted_slots) noexcept {
    for (size_t i = 0; i < accepted_slots.size(); ++i) {
        if (accepted_slots[i] != static_cast<int32_t>(i)) {
            return false;
        }
    }
    return true;
}

uint32_t primary_spine_length(const DraftTree& tree) noexcept {
    if (tree.n_nodes == 0u) {
        return 0u;
    }
    uint32_t len = 1u;
    while (len < tree.n_nodes && tree.parents[len] == static_cast<int32_t>(len - 1u)) {
        ++len;
    }
    return len;
}

core::Result<DraftTree> build_dfs_draft_tree(
    int32_t anchor_token,
    std::span<const CandidateSlot> slots,
    std::span<const float> transition_scores,
    uint32_t transition_stride_k,
    const TreeConfig& cfg) {
    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }
    if (!transition_scores.empty()) {
        if (transition_stride_k == 0u || transition_stride_k > kMaxSelectorTopK) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "build_dfs_draft_tree: invalid transition_stride_k");
        }
        const size_t needed =
            slots.size() * static_cast<size_t>(transition_stride_k) * static_cast<size_t>(transition_stride_k);
        if (transition_scores.size() < needed) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "build_dfs_draft_tree: transition_scores buffer smaller than slots * K * K");
        }
    }

    // 1. Zero-heap-allocation best-first expansion from root node 0 (anchor_token) up to cfg.max_nodes
    std::array<ExpansionNode, DraftTree::kMaxNodes> nodes{};
    uint32_t n_nodes = 1u;
    nodes[0] = ExpansionNode{anchor_token, -1, 0u, 0u, 1.0f, 1.0f};

    FixedChildren children{};
    FixedFrontier frontier{};

    if (cfg.max_nodes > 1u && !slots.empty()) {
        push_children_for_node(0u, nodes[0], slots, transition_scores, transition_stride_k, cfg, frontier);
    }

    while (n_nodes < cfg.max_nodes && frontier.size > 0u) {
        uint32_t best_i = 0u;
        for (uint32_t fi = 1u; fi < frontier.size; ++fi) {
            if (edge_better(frontier.data[fi], frontier.data[best_i])) {
                best_i = fi;
            }
        }
        const CandidateEdge best = frontier.data[best_i];
        frontier.data[best_i] = frontier.data[--frontier.size];

        // Deduplicate sibling token IDs under the same parent
        bool duplicate = false;
        const uint32_t p_cnt = children.counts[best.parent_idx];
        for (uint32_t ci = 0u; ci < p_cnt; ++ci) {
            if (nodes[children.items[best.parent_idx][ci]].token_id == best.token_id) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            continue;
        }

        const uint32_t new_idx = n_nodes++;
        nodes[new_idx] = ExpansionNode{
            best.token_id,
            static_cast<int32_t>(best.parent_idx),
            best.depth,
            best.cand_idx,
            best.cond_prob,
            best.priority};
        children.items[best.parent_idx][children.counts[best.parent_idx]++] = new_idx;

        if (n_nodes < cfg.max_nodes) {
            push_children_for_node(new_idx, nodes[new_idx], slots, transition_scores, transition_stride_k, cfg, frontier);
        }
    }

    // 2. Sort each node's children descending by (cond_prob, priority, -token_id)
    //    so pre-order DFS places the primary spine in contiguous slots 0, 1, ..., k!
    for (uint32_t i = 0u; i < n_nodes; ++i) {
        auto* ch_beg = children.items[i].data();
        auto* ch_end = ch_beg + children.counts[i];
        std::sort(ch_beg, ch_end, [&](uint32_t a, uint32_t b) {
            if (nodes[a].cond_prob != nodes[b].cond_prob) {
                return nodes[a].cond_prob > nodes[b].cond_prob;
            }
            if (nodes[a].priority != nodes[b].priority) {
                return nodes[a].priority > nodes[b].priority;
            }
            return nodes[a].token_id < nodes[b].token_id;
        });
    }

    // 3. Emit strict DFS pre-order into DraftTree and pad cleanly to cfg.pad_to
    DraftTree out{};
    out.n_nodes = 0u;
    out.pad_to  = cfg.pad_to;
    out.tokens.fill(anchor_token);
    out.parents.fill(-1);
    out.depths.fill(0u);
    out.tree_masks.fill(0u);
    out.draft_probs.fill(0.0f);

    dfs_emit_preorder(0u, -1, nodes, children, out);

    if (auto st = out.finalize_and_validate(); !st.ok()) {
        return st;
    }
    return out;
}

} // namespace valinor::engine::spec
