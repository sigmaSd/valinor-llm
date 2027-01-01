#include "valinor/engine/kv/radix_prefix_tree.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace valinor::engine::kv {

namespace {

uint64_t splitmix64_step(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

} // namespace

uint64_t hash_token_block_16(std::span<const int32_t> tokens) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    const size_t n = std::min<size_t>(tokens.size(), static_cast<size_t>(kernels::kKvBlockSize));
    for (size_t i = 0; i < n; ++i) {
        const uint64_t v = static_cast<uint32_t>(tokens[i]);
        h ^= splitmix64_step(v ^ (static_cast<uint64_t>(i) * 0x517CC1B727220A95ULL));
        h *= 0x100000001B3ULL;
    }
    return splitmix64_step(h ^ static_cast<uint64_t>(n));
}

RadixPrefixTree::RadixPrefixTree(PagedKvManager* kv_manager, BlockHashFn hash_fn)
    : kv_manager_(kv_manager),
      hash_fn_(std::move(hash_fn)) {
    roots_.emplace(0ull, std::make_unique<Node>());
    if (!hash_fn_) {
        hash_fn_ = [](std::span<const int32_t> blk) { return hash_token_block_16(blk); };
    }
    if (kv_manager_ != nullptr) {
        kv_manager_->set_full_block_evict_callback([this](int32_t blk_id) {
            on_block_evicted(blk_id);
        });
    }
}

RadixPrefixTree::Node* RadixPrefixTree::find_root(uint64_t ns) const noexcept {
    const auto it = roots_.find(ns);
    return (it == roots_.end()) ? nullptr : it->second.get();
}

RadixPrefixTree::Node* RadixPrefixTree::get_or_create_root(uint64_t ns) {
    auto it = roots_.find(ns);
    if (it != roots_.end()) {
        return it->second.get();
    }
    while (ns != 0ull && roots_.size() >= kMaxNamespaces) {
        if (!evict_oldest_idle_namespace()) {
            break;
        }
    }
    auto root          = std::make_unique<Node>();
    root->namespace_id = ns;
    auto [ins, _]      = roots_.emplace(ns, std::move(root));
    return ins->second.get();
}

void RadixPrefixTree::prune_empty_namespace(uint64_t ns) noexcept {
    if (ns == 0ull) {
        return;
    }
    auto it = roots_.find(ns);
    if (it != roots_.end() && it->second && it->second->children.empty()) {
        roots_.erase(it);
    }
}

bool RadixPrefixTree::evict_oldest_idle_namespace() {
    uint64_t victim_ns = 0ull;
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    bool     found     = false;

    std::vector<const Node*> stack;
    for (const auto& [ns, root_ptr] : roots_) {
        if (ns == 0ull || !root_ptr) {
            continue;
        }
        if (root_ptr->children.empty()) {
            roots_.erase(ns);
            return true;
        }
        stack.clear();
        stack.push_back(root_ptr.get());
        bool     idle     = true;
        uint64_t max_tick = 0u;
        while (!stack.empty() && idle) {
            const Node* cur = stack.back();
            stack.pop_back();
            for (const auto& [h, bucket] : cur->children) {
                (void)h;
                for (const auto& child_ptr : bucket) {
                    const Node* ch = child_ptr.get();
                    if (ch->pinned_leaf || (ch->full_pin_refs | ch->swa_pin_refs) != 0u) {
                        idle = false;
                        break;
                    }
                    if (kv_manager_ != nullptr && ch->full_block_id >= 0 &&
                        kv_manager_->block_ref_count(ch->full_block_id) > 0u) {
                        idle = false;
                        break;
                    }
                    if (ch->lru_tick > max_tick) {
                        max_tick = ch->lru_tick;
                    }
                    stack.push_back(ch);
                }
                if (!idle) {
                    break;
                }
            }
        }
        if (idle && (!found || max_tick < best_tick)) {
            found     = true;
            best_tick = max_tick;
            victim_ns = ns;
        }
    }

    if (!found) {
        return false;
    }
    auto vit = roots_.find(victim_ns);
    if (vit == roots_.end()) {
        return false;
    }
    const size_t before = node_count_;
    detach_and_unmark_subtree(vit->second.get());
    stats_.evictions += static_cast<uint64_t>(before - node_count_);
    roots_.erase(vit);
    return true;
}

RadixPrefixTree::~RadixPrefixTree() {
    if (kv_manager_ != nullptr) {
        kv_manager_->set_full_block_evict_callback({});
    }
    clear();
}

void RadixPrefixTree::attach_kv_manager(PagedKvManager* kv_manager) {
    if (kv_manager_ != nullptr) {
        kv_manager_->set_full_block_evict_callback({});
    }
    clear();
    kv_manager_ = kv_manager;
    if (kv_manager_ != nullptr) {
        kv_manager_->set_full_block_evict_callback([this](int32_t blk_id) {
            on_block_evicted(blk_id);
        });
    }
}

uint32_t RadixPrefixTree::swa_tail_start_block(uint32_t n_blocks) const noexcept {
    if (kv_manager_ == nullptr || !kv_manager_->config().has_swa_layers()) {
        return n_blocks;
    }
    constexpr uint64_t kBs       = kernels::kKvBlockSize;
    const uint64_t     n_toks    = static_cast<uint64_t>(n_blocks) * kBs;
    const uint64_t     swa_win   = kv_manager_->config().swa_window;
    const uint64_t     first_tok = (n_toks > swa_win) ? (n_toks - swa_win) : 0u;
    return static_cast<uint32_t>(first_tok / kBs);
}

uint32_t RadixPrefixTree::find_longest_valid_swa_prefix_blocks(
    std::span<const Node* const> matched_nodes) const noexcept {
    // O(L) exact backward backtracking: since swa_tail_start_block(c) is monotonically
    // non-decreasing in c, if block `bad_blk` in [first_blk(cand), cand) has an evicted or
    // missing SWA generation, EVERY candidate length in (bad_blk, cand] also includes bad_blk
    // in its SWA tail and cannot be valid. Jumping directly to cand = bad_blk visits each
    // block at most once while returning the longest matched ancestor with a 100% live SWA tail.
    uint32_t cand = static_cast<uint32_t>(matched_nodes.size());
    while (cand > 0u) {
        const uint32_t first_blk = swa_tail_start_block(cand);
        uint32_t       bad_blk   = cand;
        for (uint32_t b = cand; b-- > first_blk;) {
            const Node* node = matched_nodes[b];
            if (node->swa_block_id < 0 ||
                kv_manager_->swa_block_generation(node->swa_block_id) != node->swa_gen) {
                bad_blk = b;
                break;
            }
        }
        if (bad_blk == cand) {
            return cand;
        }
        cand = bad_blk;
    }
    return 0u;
}

RadixPrefixTree::Node* RadixPrefixTree::find_exact_child(
    Node* parent,
    std::span<const int32_t> blk_span,
    uint64_t* collisions) const noexcept {
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint64_t     h   = hash_fn_(blk_span);
    auto it = parent->children.find(h);
    if (it == parent->children.end()) {
        return nullptr;
    }
    for (const auto& cand_ptr : it->second) {
        if (std::memcmp(cand_ptr->tokens.data(), blk_span.data(), kBs * sizeof(int32_t)) == 0) {
            return cand_ptr.get();
        }
        if (collisions != nullptr) {
            ++(*collisions);
        }
    }
    return nullptr;
}

bool RadixPrefixTree::find_exact_path(
    std::span<const int32_t> tokens,
    std::vector<Node*>& out_path) const {
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint32_t n_blocks = static_cast<uint32_t>(tokens.size() / kBs);
    if (n_blocks == 0u) {
        return false;
    }
    out_path.clear();
    out_path.reserve(n_blocks);
    Node* cur = find_root(active_namespace_);
    if (cur == nullptr) {
        return false;
    }
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto blk_span = tokens.subspan(static_cast<size_t>(b) * kBs, kBs);
        Node* found = find_exact_child(cur, blk_span);
        if (found == nullptr) {
            return false;
        }
        out_path.push_back(found);
        cur = found;
    }
    return true;
}

PrefixMatchResult RadixPrefixTree::match_prefix(
    std::span<const int32_t> tokens,
    uint32_t min_swa_prefix_tokens) {
    ++stats_.match_calls;

    PrefixMatchResult res{};
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint32_t n_blocks = static_cast<uint32_t>(tokens.size() / kBs);
    if (n_blocks == 0u) {
        return res;
    }

    std::vector<const Node*> matched_nodes;
    matched_nodes.reserve(n_blocks);

    Node* cur = find_root(active_namespace_);
    if (cur == nullptr) {
        return res;
    }
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto blk_span = tokens.subspan(static_cast<size_t>(b) * kBs, kBs);
        Node* found = find_exact_child(cur, blk_span, &stats_.hash_collisions_seen);
        if (found == nullptr) {
            break;
        }

        // Guard against stale generation if full block was externally recycled
        if (kv_manager_ != nullptr && found->full_block_id >= 0 &&
            kv_manager_->full_block_generation(found->full_block_id) != found->full_gen) {
            break;
        }

        found->lru_tick = ++tick_;
        matched_nodes.push_back(found);
        res.full_block_ids.push_back(found->full_block_id);
        cur = found;
    }

    res.matched_tokens = static_cast<uint32_t>(matched_nodes.size()) * kBs;

    // Verify SWA tail validity for hybrid SWA models (ADR-0005 / WP 1.5).
    // If the deepest full-attention match has stale/recycled SWA blocks, backtrack in O(L)
    // to the longest ancestor whose SWA tail is still 100% live (e.g. a pinned system prompt).
    if (kv_manager_ != nullptr && kv_manager_->config().has_swa_layers() && res.matched_tokens > 0u) {
        const uint32_t valid_blocks = find_longest_valid_swa_prefix_blocks(matched_nodes);
        if (valid_blocks > 0u) {
            uint32_t first_blk = swa_tail_start_block(valid_blocks);
            if (min_swa_prefix_tokens > 0u && min_swa_prefix_tokens < valid_blocks * kBs) {
                const uint32_t min_blocks = min_swa_prefix_tokens / kBs;
                const uint32_t floor_blk  = swa_tail_start_block(min_blocks);
                const uint32_t ring       = kv_manager_->config().swa_ring_blocks();
                if (floor_blk < first_blk && (ring == 0u || (valid_blocks - floor_blk) <= ring)) {
                    bool span_live = true;
                    for (uint32_t b = floor_blk; b < first_blk; ++b) {
                        const Node* n = matched_nodes[b];
                        if (n->swa_block_id < 0 ||
                            kv_manager_->swa_block_generation(n->swa_block_id) != n->swa_gen) {
                            span_live = false;
                            break;
                        }
                    }
                    if (span_live) {
                        first_blk = floor_blk;
                    }
                }
            }
            if (min_swa_prefix_tokens > 0u && first_blk > 0u) {
                const uint32_t ring = kv_manager_->config().swa_ring_blocks();
                const Node* prev_n  = matched_nodes[first_blk - 1u];
                if ((ring == 0u || (valid_blocks - (first_blk - 1u)) <= ring) &&
                    prev_n->swa_block_id >= 0 &&
                    kv_manager_->swa_block_generation(prev_n->swa_block_id) == prev_n->swa_gen) {
                    --first_blk;
                }
            }
            res.full_block_ids.resize(valid_blocks);
            res.matched_tokens        = valid_blocks * kBs;
            res.swa_tail_valid        = true;
            res.swa_start_logical_blk = first_blk;
            res.swa_block_ids.clear();
            res.swa_block_ids.reserve(valid_blocks - first_blk);
            for (uint32_t b = first_blk; b < valid_blocks; ++b) {
                res.swa_block_ids.push_back(matched_nodes[b]->swa_block_id);
            }
            res.swa_recompute_start = res.matched_tokens;
        } else {
            const uint32_t first_blk = swa_tail_start_block(static_cast<uint32_t>(matched_nodes.size()));
            res.swa_tail_valid       = false;
            res.swa_recompute_start  = first_blk * kBs;
        }
    }

    stats_.matched_tokens_total += res.matched_tokens;
    return res;
}

uint32_t RadixPrefixTree::peek_prefix_match_tokens(std::span<const int32_t> tokens) const noexcept {
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint32_t n_blocks = static_cast<uint32_t>(tokens.size() / kBs);
    if (n_blocks == 0u) {
        return 0u;
    }

    std::vector<const Node*> matched_nodes;
    matched_nodes.reserve(n_blocks);

    Node* cur = find_root(active_namespace_);
    if (cur == nullptr) {
        return 0u;
    }
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto blk_span = tokens.subspan(static_cast<size_t>(b) * kBs, kBs);
        Node* found = find_exact_child(cur, blk_span);
        if (found == nullptr) {
            break;
        }
        if (kv_manager_ != nullptr && found->full_block_id >= 0 &&
            kv_manager_->full_block_generation(found->full_block_id) != found->full_gen) {
            break;
        }
        matched_nodes.push_back(found);
        cur = found;
    }

    const uint32_t matched_tokens = static_cast<uint32_t>(matched_nodes.size()) * kBs;
    if (matched_tokens == 0u) {
        return 0u;
    }
    if (kv_manager_ != nullptr && kv_manager_->config().has_swa_layers()) {
        return find_longest_valid_swa_prefix_blocks(matched_nodes) * kBs;
    }
    return matched_tokens;
}

core::Status RadixPrefixTree::pin_prefix(std::span<const int32_t> tokens) {
    std::vector<Node*> path;
    if (!find_exact_path(tokens, path)) {
        return core::Status::Error(core::ErrorCode::NotFound, "pin_prefix: prefix not present in tree");
    }

    const uint32_t n_blocks = static_cast<uint32_t>(path.size());
    if (!path.back()->pinned_leaf) {
        path.back()->pinned_leaf     = true;
        path.back()->pinned_leaf_swa = false;
        ++pinned_prefix_count_;
        for (Node* n : path) {
            if (n->full_pin_refs == 0u && kv_manager_ != nullptr && n->full_block_id >= 0) {
                (void)kv_manager_->pin_block(n->full_block_id);
            }
            ++n->full_pin_refs;
        }
    }
    if (path.back()->pinned_leaf_swa) {
        return core::Status::Ok();
    }

    // For hybrid SWA models, pin ONLY the exact SWA tail [tail_start, n_blocks) and ONLY when
    // all tail blocks are live and fit strictly within available_swa_pin_budget().
    const uint32_t tail_start = swa_tail_start_block(n_blocks);
    if (tail_start < n_blocks) {
        bool all_swa_valid = true;
        std::unordered_set<int32_t> newly_needed_ids;
        newly_needed_ids.reserve(n_blocks - tail_start);
        for (uint32_t b = tail_start; b < n_blocks; ++b) {
            const Node* n = path[b];
            if (n->swa_block_id < 0 ||
                kv_manager_->swa_block_generation(n->swa_block_id) != n->swa_gen) {
                all_swa_valid = false;
                break;
            }
            if (!kv_manager_->is_swa_block_pinned(n->swa_block_id)) {
                newly_needed_ids.insert(n->swa_block_id);
            }
        }
        if (all_swa_valid &&
            static_cast<uint32_t>(newly_needed_ids.size()) <= kv_manager_->available_swa_pin_budget()) {
            for (uint32_t b = tail_start; b < n_blocks; ++b) {
                Node* n = path[b];
                if (n->swa_pin_refs == 0u) {
                    (void)kv_manager_->pin_swa_block(n->swa_block_id);
                }
                ++n->swa_pin_refs;
            }
            path.back()->pinned_leaf_swa = true;
        }
    }
    return core::Status::Ok();
}

void RadixPrefixTree::unpin_path(const std::vector<Node*>& path) noexcept {
    Node* const leaf = path.back();
    leaf->pinned_leaf = false;
    --pinned_prefix_count_;
    for (Node* n : path) {
        --n->full_pin_refs;
        if (n->full_pin_refs == 0u && kv_manager_ != nullptr && n->full_block_id >= 0) {
            (void)kv_manager_->unpin_block(n->full_block_id);
        }
    }
    if (leaf->pinned_leaf_swa) {
        leaf->pinned_leaf_swa     = false;
        const uint32_t n_blocks   = static_cast<uint32_t>(path.size());
        const uint32_t tail_start = swa_tail_start_block(n_blocks);
        for (uint32_t b = tail_start; b < n_blocks; ++b) {
            Node* n = path[b];
            --n->swa_pin_refs;
            if (n->swa_pin_refs == 0u &&
                kv_manager_->swa_block_generation(n->swa_block_id) == n->swa_gen) {
                (void)kv_manager_->unpin_swa_block(n->swa_block_id);
            }
        }
    }
}

core::Status RadixPrefixTree::unpin_prefix(std::span<const int32_t> tokens) {
    std::vector<Node*> path;
    if (!find_exact_path(tokens, path) || !path.back()->pinned_leaf) {
        return core::Status::Ok();
    }
    unpin_path(path);
    return core::Status::Ok();
}

RadixPrefixTree::Node::~Node() {
    if (children.empty()) {
        return;
    }
    std::vector<std::unique_ptr<Node>> stack;
    auto drain = [&stack](Node& n) {
        for (auto& [h, bucket] : n.children) {
            (void)h;
            for (auto& ch : bucket) {
                stack.push_back(std::move(ch));
            }
        }
        n.children.clear();
    };
    drain(*this);
    while (!stack.empty()) {
        auto cur = std::move(stack.back());
        stack.pop_back();
        drain(*cur);
    }
}

void RadixPrefixTree::find_oldest_unreferenced_pinned_path(
    Node* start,
    std::vector<Node*>& cur_path,
    std::vector<Node*>& best_path,
    uint64_t& best_tick) const {
    std::vector<Node*> stack;
    stack.push_back(start);
    while (!stack.empty()) {
        Node* node = stack.back();
        stack.pop_back();
        for (const auto& [h, bucket] : node->children) {
            (void)h;
            for (const auto& child_ptr : bucket) {
                Node* child = child_ptr.get();
                if (child->pinned_leaf) {
                    cur_path.clear();
                    for (Node* p = child; !is_root_node(p); p = p->parent) {
                        cur_path.push_back(p);
                    }
                    std::reverse(cur_path.begin(), cur_path.end());

                    bool referenced = false;
                    if (kv_manager_ != nullptr) {
                        for (const Node* p : cur_path) {
                            if (p->full_block_id >= 0 &&
                                kv_manager_->block_ref_count(p->full_block_id) > 0u) {
                                referenced = true;
                                break;
                            }
                        }
                        if (!referenced && child->pinned_leaf_swa) {
                            const uint32_t n_blocks   = static_cast<uint32_t>(cur_path.size());
                            const uint32_t tail_start = swa_tail_start_block(n_blocks);
                            for (uint32_t b = tail_start; b < n_blocks; ++b) {
                                const Node* p = cur_path[b];
                                if (kv_manager_->swa_block_generation(p->swa_block_id) == p->swa_gen &&
                                    kv_manager_->swa_block_ref_count(p->swa_block_id) > 0u) {
                                    referenced = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!referenced && (best_path.empty() || child->lru_tick < best_tick)) {
                        best_tick = child->lru_tick;
                        best_path = cur_path;
                    }
                }
                stack.push_back(child);
            }
        }
    }
}

bool RadixPrefixTree::unpin_oldest_unreferenced_prefix() {
    if (pinned_prefix_count_ == 0u) {
        return false;
    }
    std::vector<Node*> cur_path;
    std::vector<Node*> best_path;
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    for (const auto& [ns, root_ptr] : roots_) {
        (void)ns;
        find_oldest_unreferenced_pinned_path(root_ptr.get(), cur_path, best_path, best_tick);
    }
    if (best_path.empty()) {
        return false;
    }
    unpin_path(best_path);
    return true;
}

bool RadixPrefixTree::is_prefix_pinned(std::span<const int32_t> tokens) const noexcept {
    std::vector<Node*> path;
    return find_exact_path(tokens, path) && path.back()->pinned_leaf;
}

bool RadixPrefixTree::is_prefix_swa_pinned(std::span<const int32_t> tokens) const noexcept {
    std::vector<Node*> path;
    return find_exact_path(tokens, path) && path.back()->pinned_leaf_swa;
}

core::Status RadixPrefixTree::insert_prefix(
    std::span<const int32_t> tokens,
    std::span<const int32_t> full_block_ids,
    std::span<const int32_t> swa_block_table) {
    constexpr uint32_t kBs = kernels::kKvBlockSize;
    const uint32_t n_blocks = static_cast<uint32_t>(tokens.size() / kBs);
    if (n_blocks == 0u) {
        return core::Status::Ok();
    }
    if (full_block_ids.size() < n_blocks) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "RadixPrefixTree::insert_prefix: full_block_ids shorter than complete token blocks");
    }

    const bool     has_swa = (kv_manager_ != nullptr && kv_manager_->config().has_swa_layers() && !swa_block_table.empty());
    const uint32_t ring    = has_swa ? kv_manager_->config().swa_ring_blocks() : 0u;
    const uint32_t alloc_blocks = static_cast<uint32_t>((tokens.size() + kBs - 1u) / kBs);
    const uint32_t swa_live_start = (has_swa && alloc_blocks > ring) ? (alloc_blocks - ring) : 0u;

    Node* cur = get_or_create_root(active_namespace_);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const auto     blk_span = tokens.subspan(static_cast<size_t>(b) * kBs, kBs);
        const uint64_t h        = hash_fn_(blk_span);

        Node* found = nullptr;
        if (auto bit = cur->children.find(h); bit != cur->children.end()) {
            for (const auto& cand_ptr : bit->second) {
                if (std::memcmp(cand_ptr->tokens.data(), blk_span.data(), kBs * sizeof(int32_t)) == 0) {
                    found = cand_ptr.get();
                    break;
                }
            }
        }

        if (found != nullptr) {
            found->lru_tick = ++tick_;
            // Refresh SWA tail binding if previously missing or stale
            if (has_swa && b >= swa_live_start) {
                const int32_t swa_blk = swa_block_table[b % ring];
                if (swa_blk >= 0) {
                    const uint64_t new_gen = kv_manager_->swa_block_generation(swa_blk);
                    if (found->swa_block_id < 0 ||
                        kv_manager_->swa_block_generation(found->swa_block_id) != found->swa_gen) {
                        found->swa_block_id = swa_blk;
                        found->swa_gen      = new_gen;
                        (void)kv_manager_->mark_swa_block_cached(swa_blk);
                    }
                }
            }
            cur = found;
            continue;
        }

        const int32_t fblk = full_block_ids[b];
        if (is_encoded_far_block(fblk)) {
            break;
        }
        if (kv_manager_ != nullptr && fblk >= 0) {
            if (auto st = kv_manager_->mark_block_cached(fblk); !st.ok()) {
                prune_empty_namespace(active_namespace_);
                return st;
            }
        }

        auto node           = std::make_unique<Node>();
        node->block_hash    = h;
        std::memcpy(node->tokens.data(), blk_span.data(), kBs * sizeof(int32_t));
        node->full_block_id = fblk;
        node->full_gen      = (kv_manager_ != nullptr && fblk >= 0)
                                  ? kv_manager_->full_block_generation(fblk)
                                  : 0u;
        node->lru_tick      = ++tick_;
        node->parent        = cur;

        if (has_swa && b >= swa_live_start) {
            const int32_t swa_blk = swa_block_table[b % ring];
            if (swa_blk >= 0) {
                node->swa_block_id = swa_blk;
                node->swa_gen      = kv_manager_->swa_block_generation(swa_blk);
                (void)kv_manager_->mark_swa_block_cached(swa_blk);
            }
        }

        Node* raw_ptr = node.get();
        cur->children[h].push_back(std::move(node));
        if (fblk >= 0) {
            block_to_node_[fblk] = raw_ptr;
        }
        ++node_count_;
        cur = raw_ptr;
    }

    prune_empty_namespace(active_namespace_);
    return core::Status::Ok();
}

void RadixPrefixTree::detach_and_unmark_subtree(
    Node* node,
    bool skip_unmark_id,
    int32_t already_evicted_id) {
    // Iterative subtree teardown: O(1) call stack even on 200K+ token (13,000+ block) chains!
    std::vector<std::unique_ptr<Node>> owned;
    auto steal_children = [&owned](Node* n) {
        for (auto& [h, bucket] : n->children) {
            (void)h;
            for (auto& child : bucket) {
                owned.push_back(std::move(child));
            }
        }
        n->children.clear();
    };

    steal_children(node);
    for (size_t i = 0u; i < owned.size(); ++i) {
        steal_children(owned[i].get());
    }

    auto unmark_node = [this, skip_unmark_id, already_evicted_id](Node* n) {
        if (is_root_node(n)) {
            return;
        }
        if (n->pinned_leaf && pinned_prefix_count_ > 0u) {
            --pinned_prefix_count_;
        }
        n->pinned_leaf     = false;
        n->pinned_leaf_swa = false;
        n->full_pin_refs   = 0u;
        n->swa_pin_refs    = 0u;
        if (n->full_block_id >= 0) {
            auto bit = block_to_node_.find(n->full_block_id);
            if (bit != block_to_node_.end() && bit->second == n) {
                block_to_node_.erase(bit);
            }
            if (kv_manager_ != nullptr &&
                !(skip_unmark_id && n->full_block_id == already_evicted_id)) {
                (void)kv_manager_->unmark_block_cached(n->full_block_id);
            }
        }
        if (n->swa_block_id >= 0 && kv_manager_ != nullptr &&
            kv_manager_->swa_block_generation(n->swa_block_id) == n->swa_gen) {
            (void)kv_manager_->unmark_swa_block_cached(n->swa_block_id);
        }
        --node_count_;
    };

    for (size_t i = owned.size(); i-- > 0u;) {
        unmark_node(owned[i].get());
    }
    unmark_node(node);
}

void RadixPrefixTree::collect_evictable_leaves(Node* start, std::vector<Node*>& out) const {
    std::vector<Node*> stack;
    stack.push_back(start);
    while (!stack.empty()) {
        Node* node = stack.back();
        stack.pop_back();
        bool has_children = false;
        for (const auto& [h, bucket] : node->children) {
            (void)h;
            has_children = true;
            for (const auto& child : bucket) {
                stack.push_back(child.get());
            }
        }
        if (!has_children && !is_root_node(node) && (node->full_pin_refs | node->swa_pin_refs) == 0u) {
            const bool unreferenced = (kv_manager_ == nullptr) ||
                                      (node->full_block_id < 0) ||
                                      (kv_manager_->block_ref_count(node->full_block_id) == 0u);
            if (unreferenced) {
                out.push_back(node);
            }
        }
    }
}

void RadixPrefixTree::remove_node_from_parent(Node* node) {
    Node* parent = node->parent;
    auto  it     = parent->children.find(node->block_hash);
    auto& bucket = it->second;
    for (size_t i = 0; i < bucket.size(); ++i) {
        if (bucket[i].get() == node) {
            bucket.erase(bucket.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
    if (bucket.empty()) {
        parent->children.erase(it);
    }
    if (is_root_node(parent) && parent->children.empty() && parent->namespace_id != 0ull) {
        roots_.erase(parent->namespace_id);
    }
}

uint32_t RadixPrefixTree::evict_lru_blocks(uint32_t count) {
    uint32_t evicted = 0u;
    std::vector<Node*> leaves;
    while (evicted < count) {
        leaves.clear();
        for (const auto& [ns, root_ptr] : roots_) {
            (void)ns;
            collect_evictable_leaves(root_ptr.get(), leaves);
        }
        if (leaves.empty()) {
            break;
        }
        auto victim_it = std::min_element(leaves.begin(), leaves.end(), [](const Node* a, const Node* b) {
            return a->lru_tick < b->lru_tick;
        });
        Node* victim = *victim_it;
        detach_and_unmark_subtree(victim);
        remove_node_from_parent(victim);
        ++evicted;
        ++stats_.evictions;
    }
    return evicted;
}

void RadixPrefixTree::on_block_evicted(int32_t full_block_id) {
    auto it = block_to_node_.find(full_block_id);
    if (it == block_to_node_.end()) {
        return;
    }
    Node* node = it->second;
    const size_t before = node_count_;
    detach_and_unmark_subtree(node, true, full_block_id);
    remove_node_from_parent(node);
    stats_.evictions += static_cast<uint64_t>(before - node_count_);
}

void RadixPrefixTree::clear() {
    for (auto& [ns, root_ptr] : roots_) {
        (void)ns;
        detach_and_unmark_subtree(root_ptr.get());
    }
    roots_.clear();
    roots_.emplace(0ull, std::make_unique<Node>());
    block_to_node_.clear();
    node_count_          = 0u;
    pinned_prefix_count_ = 0u;
}

RadixTreeStats RadixPrefixTree::stats() const noexcept {
    RadixTreeStats s = stats_;
    s.cached_nodes   = node_count_;
    return s;
}

} // namespace valinor::engine::kv
