#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace valinor::engine::kv {

using BlockHashFn = std::function<uint64_t(std::span<const int32_t>)>;

// Collision-resistant 64-bit SplitMix/FNV-1a block hash over BLOCK_SIZE=16 tokens (Zone 1).
[[nodiscard]] uint64_t hash_token_block_16(std::span<const int32_t> tokens) noexcept;

struct PrefixMatchResult {
    uint32_t             matched_tokens      = 0;
    std::vector<int32_t> full_block_ids;
    std::vector<int32_t> swa_block_ids;         // Ring-indexed SWA block IDs if swa_tail_valid
    uint32_t             swa_start_logical_blk = 0;
    bool                 swa_tail_valid      = true;
    uint32_t             swa_recompute_start = 0; // If !swa_tail_valid, token offset where SWA tail must recompute
};

struct RadixTreeStats {
    size_t   cached_nodes         = 0;
    uint64_t match_calls          = 0;
    uint64_t matched_tokens_total = 0;
    uint64_t hash_collisions_seen = 0;
    uint64_t evictions            = 0;
};

// ---------------------------------------------------------------------------
// RadixPrefixTree — Block-Aligned (BLOCK_SIZE=16) Prefix Sharing & LRU Eviction
//   Pure C++20 Zone 1 logic with exact token array verification against hash collisions.
// ---------------------------------------------------------------------------
class RadixPrefixTree {
public:
    explicit RadixPrefixTree(
        PagedKvManager* kv_manager = nullptr,
        BlockHashFn hash_fn = {});

    ~RadixPrefixTree();

    RadixPrefixTree(const RadixPrefixTree&) = delete;
    RadixPrefixTree& operator=(const RadixPrefixTree&) = delete;

    void attach_kv_manager(PagedKvManager* kv_manager);

    static constexpr size_t kMaxNamespaces = 256u;

    // Partitions prefix roots by logical namespace (0ull = base model, non-zero = LoRA fingerprint).
    // All namespaces share the same physical PagedKvManager LRU eviction & unpinning pool.
    void                   set_active_namespace(uint64_t ns) noexcept { active_namespace_ = ns; }
    [[nodiscard]] uint64_t active_namespace() const noexcept { return active_namespace_; }
    [[nodiscard]] size_t   namespace_count() const noexcept { return roots_.size(); }

    // Matches complete 16-token blocks of `tokens` from root.
    // Never returns a false match even on identical 64-bit hashes (exact 16-token verification!).
    // Respects SWA boundary cleanly: verifies SWA tail block generations for hybrid SWA models.
    // When `min_swa_prefix_tokens > 0` (used by KV snapshot export), extends the returned SWA
    // block range backwards down to `swa_tail_start_block(min_swa_prefix_tokens / 16)` whenever
    // those preceding SWA blocks are still live in `kv_manager_` and fit within the SWA ring.
    [[nodiscard]] PrefixMatchResult match_prefix(
        std::span<const int32_t> tokens,
        uint32_t min_swa_prefix_tokens = 0u);

    // Side-effect-free read-only probe of how many complete 16-token prefix blocks (with valid SWA tail)
    // are currently hot in VRAM without mutating stats or LRU timestamps.
    [[nodiscard]] uint32_t peek_prefix_match_tokens(std::span<const int32_t> tokens) const noexcept;

    // Pins / unpins all Full-Attention blocks and (when within SWA headroom budget) the exact SWA
    // tail along an exact block-aligned prefix currently stored in the tree (idempotent per exact prefix).
    [[nodiscard]] core::Status pin_prefix(std::span<const int32_t> tokens);
    [[nodiscard]] core::Status unpin_prefix(std::span<const int32_t> tokens);
    [[nodiscard]] bool         unpin_oldest_unreferenced_prefix();
    [[nodiscard]] bool         is_prefix_pinned(std::span<const int32_t> tokens) const noexcept;
    [[nodiscard]] bool         is_prefix_swa_pinned(std::span<const int32_t> tokens) const noexcept;
    [[nodiscard]] size_t       pinned_prefix_count() const noexcept { return pinned_prefix_count_; }

    // Inserts complete 16-token blocks of `tokens` mapped to `full_block_ids`.
    // Optional `swa_block_table` (ring-indexed by logical_blk % swa_ring_blocks) records
    // live SWA tail blocks + their generations for zero-recompute hybrid prefix reuse.
    [[nodiscard]] core::Status insert_prefix(
        std::span<const int32_t> tokens,
        std::span<const int32_t> full_block_ids,
        std::span<const int32_t> swa_block_table = {});

    // Evicts up to `count` oldest unreferenced (active_refs == 0) leaf nodes in LRU order,
    // releasing their cached marks back to PagedKvManager. Returns number of evicted blocks.
    uint32_t evict_lru_blocks(uint32_t count);

    // Invoked when PagedKvManager evicts a physical full block directly under pool pressure.
    void on_block_evicted(int32_t full_block_id);

    void clear();

    [[nodiscard]] RadixTreeStats stats() const noexcept;
    [[nodiscard]] size_t         cached_block_count() const noexcept { return node_count_; }

private:
    struct Node {
        uint64_t                                          namespace_id  = 0;
        uint64_t                                          block_hash    = 0;
        std::array<int32_t, kernels::kKvBlockSize>        tokens{};
        int32_t                                           full_block_id = -1;
        uint64_t                                          full_gen      = 0;
        int32_t                                           swa_block_id  = -1;
        uint64_t                                          swa_gen       = 0;
        uint64_t                                          lru_tick        = 0;
        uint32_t                                          full_pin_refs   = 0;
        uint32_t                                          swa_pin_refs    = 0;
        bool                                              pinned_leaf     = false;
        bool                                              pinned_leaf_swa = false;
        Node*                                             parent          = nullptr;
        // Bucketed by 64-bit hash so hash collisions coexist cleanly without clobbering!
        std::unordered_map<uint64_t, std::vector<std::unique_ptr<Node>>> children;

        ~Node();
    };

    [[nodiscard]] uint32_t swa_tail_start_block(uint32_t n_blocks) const noexcept;
    [[nodiscard]] uint32_t find_longest_valid_swa_prefix_blocks(
        std::span<const Node* const> matched_nodes) const noexcept;
    Node* find_exact_child(
        Node* parent,
        std::span<const int32_t> blk_span,
        uint64_t* collisions = nullptr) const noexcept;
    bool find_exact_path(std::span<const int32_t> tokens, std::vector<Node*>& out_path) const;
    void unpin_path(const std::vector<Node*>& path) noexcept;
    void find_oldest_unreferenced_pinned_path(
        Node* node,
        std::vector<Node*>& cur_path,
        std::vector<Node*>& best_path,
        uint64_t& best_tick) const;
    void detach_and_unmark_subtree(Node* node, bool skip_unmark_id = false, int32_t already_evicted_id = -1);
    void collect_evictable_leaves(Node* node, std::vector<Node*>& out) const;
    void remove_node_from_parent(Node* node);

    [[nodiscard]] static bool is_root_node(const Node* n) noexcept {
        return n == nullptr || n->parent == nullptr;
    }
    [[nodiscard]] Node* find_root(uint64_t ns) const noexcept;
    [[nodiscard]] Node* get_or_create_root(uint64_t ns);
    void                prune_empty_namespace(uint64_t ns) noexcept;
    [[nodiscard]] bool  evict_oldest_idle_namespace();

    PagedKvManager*                                    kv_manager_ = nullptr;
    BlockHashFn                                        hash_fn_;
    std::unordered_map<uint64_t, std::unique_ptr<Node>> roots_;
    uint64_t                                           active_namespace_    = 0ull;
    std::unordered_map<int32_t, Node*>                 block_to_node_;
    size_t                                             node_count_          = 0;
    size_t                                             pinned_prefix_count_ = 0;
    uint64_t                                           tick_                = 1;
    RadixTreeStats                                     stats_{};
};

} // namespace valinor::engine::kv
