#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace valinor::engine::kv {

inline constexpr std::string_view kFaultKvBlockOom = "kv_block_oom";

// Bit-30 tag used in block tables to distinguish compact far-tier Elastic KV physical blocks
// from standard near-tier blocks while keeping all valid entries non-negative (never -1).
inline constexpr int32_t kElasticFarBlockBit = 0x40000000;

[[nodiscard]] constexpr int32_t encode_far_block_id(int32_t far_block_id) noexcept {
    return (far_block_id >= 0) ? (far_block_id | kElasticFarBlockBit) : -1;
}

[[nodiscard]] constexpr bool is_encoded_far_block(int32_t block_entry) noexcept {
    return (block_entry >= 0) && ((block_entry & kElasticFarBlockBit) != 0);
}

[[nodiscard]] constexpr int32_t decode_physical_block_id(int32_t block_entry) noexcept {
    return (block_entry >= 0) ? (block_entry & ~kElasticFarBlockBit) : -1;
}

// ---------------------------------------------------------------------------
// Configuration & Pure Geometry Helpers (Zone 1)
// ---------------------------------------------------------------------------
struct PagedKvConfig {
    uint32_t                         n_layers          = 0;
    uint32_t                         n_head_kv         = 0;
    uint32_t                         head_dim          = 0;
    kernels::KvDtype                 k_dtype           = kernels::KvDtype::F16;
    kernels::KvDtype                 v_dtype           = kernels::KvDtype::F16;
    uint32_t                         block_size        = kernels::kKvBlockSize; // 16
    uint32_t                         total_full_blocks = 0;
    uint32_t                         total_far_full_blocks = 0; // Optional compact far-tier pool for Elastic KV (0 => disabled)
    kernels::KvDtype                 far_k_dtype           = kernels::KvDtype::Q6;
    kernels::KvDtype                 far_v_dtype           = kernels::KvDtype::Q4;
    uint32_t                         total_swa_blocks      = 0;
    uint32_t                         swa_window            = 0;
    uint32_t                         swa_extra_ring_blocks = 0; // Extra ring headroom for large prefill chunks past swa_window
    uint32_t                         min_unpinned_swa_blocks = 0; // Reserved unpinned SWA blocks for active sequences (0 => swa_ring_blocks)
    std::vector<bool>                layer_is_swa;    // Empty => all full; else length n_layers
    std::vector<KvBackingMode>       layer_backing;   // Empty => all Vram; else length n_layers

    [[nodiscard]] core::Status validate() const;
    [[nodiscard]] bool has_full_layers() const noexcept;
    [[nodiscard]] bool has_far_full_pool() const noexcept;
    [[nodiscard]] bool has_swa_layers() const noexcept;
    [[nodiscard]] bool is_layer_swa(uint32_t layer_idx) const noexcept;
    [[nodiscard]] KvBackingMode backing_for_layer(uint32_t layer_idx) const noexcept;

    // Strictly bounded steady-state SWA ring size per sequence: ceil(swa_window / block_size) + 2.
    [[nodiscard]] uint32_t swa_base_ring_blocks() const noexcept;

    // Total per-sequence SWA ring slots (steady-state base ring + active prefill chunk headroom).
    [[nodiscard]] uint32_t swa_ring_blocks() const noexcept;

    // Maximum collision-free prefill chunk size at start_pos given the SWA ring size.
    [[nodiscard]] uint32_t max_safe_prefill_chunk(uint32_t start_pos, uint32_t max_chunk) const noexcept;

    [[nodiscard]] uint64_t layer_k_pool_bytes(uint32_t layer_idx) const noexcept;
    [[nodiscard]] uint64_t layer_v_pool_bytes(uint32_t layer_idx) const noexcept;
    [[nodiscard]] uint64_t layer_far_k_pool_bytes(uint32_t layer_idx) const noexcept;
    [[nodiscard]] uint64_t layer_far_v_pool_bytes(uint32_t layer_idx) const noexcept;
    [[nodiscard]] uint64_t total_vram_pool_bytes(uint64_t align = runtime::kDefaultVramAlignment) const noexcept;
    [[nodiscard]] uint64_t total_host_mapped_pool_bytes(uint64_t align = runtime::kDefaultVramAlignment) const noexcept;
};

struct BlockCopyOp {
    int32_t  src_block    = -1;
    int32_t  dst_block    = -1;
    uint32_t valid_tokens = 0; // Tokens [0..valid_tokens) to preserve in dst_block
    bool     is_swa       = false;
};

struct SlotAllocationResult {
    uint32_t                 start_pos                  = 0;
    uint32_t                 new_len                    = 0;
    std::vector<int32_t>     write_slots;
    std::vector<int32_t>     full_block_table;
    std::vector<int32_t>     swa_block_table;
    std::vector<BlockCopyOp> cow_copies;
    uint32_t                 newly_allocated_full_blocks = 0;
    uint32_t                 newly_allocated_swa_blocks  = 0;
    uint32_t                 swa_recycled_count          = 0;
};

// Serializable block-table snapshot hook (ready for M1B --cache-ram / --cache-disk).
struct SeqBlockSnapshot {
    uint32_t              seq_id  = 0;
    uint32_t              seq_len = 0;
    std::vector<int32_t>  full_block_table;
    std::vector<int32_t>  swa_block_table;
    std::vector<uint64_t> swa_block_generations;
};

struct PagedKvStats {
    uint32_t total_full_blocks      = 0;
    uint32_t free_full_blocks       = 0;
    uint32_t active_full_blocks     = 0;
    uint32_t cached_full_blocks     = 0;
    uint32_t total_far_full_blocks  = 0;
    uint32_t free_far_full_blocks   = 0;
    uint32_t active_far_full_blocks = 0;
    uint32_t total_swa_blocks       = 0;
    uint32_t free_swa_blocks        = 0;
    uint32_t active_swa_blocks      = 0;
    uint32_t cached_swa_blocks      = 0;
    uint32_t active_sequences       = 0;
    uint64_t full_evictions         = 0;
    uint64_t swa_evictions          = 0;
    uint64_t swa_recycled_blocks    = 0;
};

// ---------------------------------------------------------------------------
// PagedKvManager — Pure C++20 Zone 1 Ref-Counted Block Pool & Sequence Tables
// ---------------------------------------------------------------------------
class PagedKvManager {
public:
    using FullBlockEvictCallback = std::function<void(int32_t full_block_id)>;

    PagedKvManager() = default;

    [[nodiscard]] static core::Result<PagedKvManager> create(const PagedKvConfig& config);

    // Register optional callback invoked right before an unreferenced cached Full block is evicted.
    void set_full_block_evict_callback(FullBlockEvictCallback cb);

    // --- Low-level Full-pool ref-counted block primitives ---
    [[nodiscard]] core::Result<int32_t> acquire_block();
    [[nodiscard]] core::Status          retain_block(int32_t block_id);
    [[nodiscard]] core::Status          release_block(int32_t block_id);
    [[nodiscard]] core::Status          mark_block_cached(int32_t block_id);
    [[nodiscard]] core::Status          unmark_block_cached(int32_t block_id);
    [[nodiscard]] core::Status          pin_block(int32_t block_id);
    [[nodiscard]] core::Status          unpin_block(int32_t block_id);
    [[nodiscard]] uint32_t              block_ref_count(int32_t block_id) const noexcept;
    [[nodiscard]] bool                  is_block_cached(int32_t block_id) const noexcept;
    [[nodiscard]] bool                  is_block_pinned(int32_t block_id) const noexcept;
    [[nodiscard]] uint64_t              full_block_generation(int32_t block_id) const noexcept;

    // --- Low-level Far-tier Elastic KV ref-counted block primitives ---
    [[nodiscard]] core::Result<int32_t> acquire_far_block();
    [[nodiscard]] core::Status          retain_far_block(int32_t far_block_id);
    [[nodiscard]] core::Status          release_far_block(int32_t far_block_id);
    [[nodiscard]] uint32_t              far_block_ref_count(int32_t far_block_id) const noexcept;
    [[nodiscard]] bool                  is_far_block_free(int32_t far_block_id) const noexcept;
    [[nodiscard]] uint32_t              total_far_full_blocks() const noexcept {
        return static_cast<uint32_t>(far_full_pool_.size());
    }
    [[nodiscard]] uint32_t              free_far_full_blocks() const noexcept {
        return static_cast<uint32_t>(far_full_free_.size());
    }
    [[nodiscard]] float                 near_full_utilization() const noexcept;
    [[nodiscard]] std::vector<uint32_t> active_seq_ids() const;

    // Atomically replaces all sequence references to `near_block_id` with `encode_far_block_id(far_block_id)`,
    // transferring refcounts cleanly and returning `near_block_id` to the near free list if unreferenced.
    // Expects `far_block_id` to be freshly acquired (active_refs == 1) by the caller.
    [[nodiscard]] core::Status          migrate_full_block_to_far(int32_t near_block_id, int32_t far_block_id);

    // --- Low-level SWA-pool ref-counted block primitives ---
    [[nodiscard]] core::Result<int32_t> acquire_swa_block();
    [[nodiscard]] core::Status          retain_swa_block(int32_t block_id);
    [[nodiscard]] core::Status          release_swa_block(int32_t block_id);
    [[nodiscard]] core::Status          mark_swa_block_cached(int32_t block_id);
    [[nodiscard]] core::Status          unmark_swa_block_cached(int32_t block_id);
    [[nodiscard]] core::Status          pin_swa_block(int32_t block_id);
    [[nodiscard]] core::Status          unpin_swa_block(int32_t block_id);
    [[nodiscard]] uint32_t              swa_block_ref_count(int32_t block_id) const noexcept;
    [[nodiscard]] bool                  is_swa_block_pinned(int32_t block_id) const noexcept;
    [[nodiscard]] uint64_t              swa_block_generation(int32_t block_id) const noexcept;
    [[nodiscard]] uint64_t              swa_block_lru_tick(int32_t block_id) const noexcept;

    // --- Sequence lifecycle & O(1) prefix sharing ---
    [[nodiscard]] core::Status attach_prefix(
        uint32_t seq_id,
        uint32_t matched_tokens,
        std::span<const int32_t> full_prefix_blocks,
        std::span<const int32_t> swa_prefix_blocks = {},
        uint32_t swa_start_logical_block = 0);

    [[nodiscard]] core::Result<SlotAllocationResult> allocate_slots(
        uint32_t seq_id,
        uint32_t n_tokens);

    // Fork an existing sequence into a new seq_id sharing all physical blocks via refcounting (CoW on write).
    [[nodiscard]] core::Status fork_seq(uint32_t src_seq_id, uint32_t dst_seq_id);

    [[nodiscard]] core::Status truncate_seq(uint32_t seq_id, uint32_t new_len);
    [[nodiscard]] core::Status free_seq(uint32_t seq_id);

    // Release expired SWA ring slots strictly older than the live swa_base_ring_blocks() window
    // after a step/chunk completes so multi-slot pools only hold swa_extra_ring_blocks ONCE
    // for the single actively prefilling sequence (CAT5-R2-B1).
    uint32_t trim_expired_swa_blocks(uint32_t seq_id) noexcept;

    // Free blocks plus unreferenced cached blocks that can be evicted cleanly without OOM.
    [[nodiscard]] uint32_t reclaimable_full_blocks() const noexcept;
    [[nodiscard]] uint32_t reclaimable_swa_blocks() const noexcept;

    // Pinned-block accounting and SWA pin budget headroom enforcement.
    [[nodiscard]] uint32_t pinned_full_blocks() const noexcept;
    [[nodiscard]] uint32_t pinned_swa_blocks() const noexcept;
    [[nodiscard]] uint32_t effective_min_unpinned_swa_blocks() const noexcept;
    [[nodiscard]] uint32_t available_swa_pin_budget() const noexcept;

    // Clear all sequences and cached marks, returning every physical block to free lists.
    void reset_all() noexcept;

    [[nodiscard]] bool                        has_seq(uint32_t seq_id) const noexcept;
    [[nodiscard]] uint32_t                    seq_len(uint32_t seq_id) const noexcept;
    [[nodiscard]] std::span<const int32_t>    full_block_table(uint32_t seq_id) const noexcept;
    [[nodiscard]] std::span<const int32_t>    swa_block_table(uint32_t seq_id) const noexcept;
    [[nodiscard]] core::Result<SeqBlockSnapshot> export_seq_snapshot(uint32_t seq_id) const;

    [[nodiscard]] const PagedKvConfig& config() const noexcept { return config_; }
    [[nodiscard]] PagedKvStats         stats() const noexcept;
    [[nodiscard]] bool                 check_invariants() const noexcept;

private:
    struct BlockMeta {
        uint32_t active_refs = 0;
        uint32_t pin_refs    = 0;
        bool     cached      = false;
        bool     in_free     = true;
        uint64_t lru_tick    = 0;
        uint64_t generation  = 1;
    };

    struct SeqState {
        uint32_t             seq_len = 0;
        std::vector<int32_t> full_blocks;
        std::vector<int32_t> swa_blocks; // Indexed by logical_blk % swa_ring_blocks
    };

    [[nodiscard]] core::Result<int32_t> acquire_from_pool(
        std::vector<BlockMeta>& pool,
        std::vector<int32_t>& free_list,
        bool is_swa);

    void release_to_pool(
        std::vector<BlockMeta>& pool,
        std::vector<int32_t>& free_list,
        int32_t block_id);

    [[nodiscard]] bool has_older_reclaimable_swa_block(uint64_t than_tick) const noexcept;

    PagedKvConfig                         config_{};
    std::vector<BlockMeta>                full_pool_;
    std::vector<int32_t>                  full_free_;
    std::vector<BlockMeta>                far_full_pool_;
    std::vector<int32_t>                  far_full_free_;
    std::vector<BlockMeta>                swa_pool_;
    std::vector<int32_t>                  swa_free_;
    std::unordered_map<uint32_t, SeqState> seqs_;
    FullBlockEvictCallback                on_full_evict_;
    uint64_t                              tick_                = 1;
    uint64_t                              full_evictions_      = 0;
    uint64_t                              swa_evictions_       = 0;
    uint64_t                              swa_recycled_blocks_ = 0;
};

// ---------------------------------------------------------------------------
// KvPoolBuffers — GPU-Allocated Static Pools Inside VramArena::StateAndKv
//   Zero mid-run hipMalloc / hipFree (ADR-0005).
// ---------------------------------------------------------------------------
struct KvLayerPoolPtrs {
    void*         k_pool_dev     = nullptr;
    void*         v_pool_dev     = nullptr;
    uint64_t      k_bytes        = 0;
    uint64_t      v_bytes        = 0;
    void*         far_k_pool_dev = nullptr;
    void*         far_v_pool_dev = nullptr;
    uint64_t      far_k_bytes    = 0;
    uint64_t      far_v_bytes    = 0;
    bool          is_swa         = false;
    KvBackingMode backing        = KvBackingMode::Vram;
};

class KvPoolBuffers {
public:
    KvPoolBuffers() noexcept = default;
    ~KvPoolBuffers() noexcept = default;

    KvPoolBuffers(const KvPoolBuffers&) = delete;
    KvPoolBuffers& operator=(const KvPoolBuffers&) = delete;
    KvPoolBuffers(KvPoolBuffers&&) noexcept = default;
    KvPoolBuffers& operator=(KvPoolBuffers&&) noexcept = default;

    // Allocates all per-layer K/V pools + static device block tables inside VramArena once at load.
    [[nodiscard]] static core::Result<KvPoolBuffers> allocate(
        const PagedKvConfig& config,
        uint32_t max_full_blocks_per_seq,
        uint32_t max_write_slots,
        runtime::VramArena& arena,
        uint32_t max_parallel_slots = 1u);

    // Async H2D update of static device block tables & write slots (HotLoopGuard-safe!).
    [[nodiscard]] core::Status upload_step_tables_async(
        const runtime::HipStream& stream,
        std::span<const int32_t> full_bt,
        std::span<const int32_t> swa_bt,
        std::span<const int32_t> write_slots);

    // Async H2D update of packed multi-slot block tables for batched decode (HotLoopGuard-safe!).
    [[nodiscard]] core::Status upload_batch_tables_async(
        const runtime::HipStream& stream,
        std::span<const int32_t> packed_full_bt,
        std::span<const int32_t> packed_swa_bt);

    [[nodiscard]] const KvLayerPoolPtrs& layer(uint32_t layer_idx) const { return layers_.at(layer_idx); }
    [[nodiscard]] uint32_t               num_layers() const noexcept { return static_cast<uint32_t>(layers_.size()); }
    [[nodiscard]] int32_t*               full_block_table_dev() const noexcept { return full_bt_dev_; }
    [[nodiscard]] int32_t*               swa_block_table_dev() const noexcept { return swa_bt_dev_; }
    [[nodiscard]] int32_t*               batch_full_block_tables_dev() const noexcept { return batch_full_bt_dev_; }
    [[nodiscard]] int32_t*               batch_swa_block_tables_dev() const noexcept { return batch_swa_bt_dev_; }
    [[nodiscard]] int32_t*               write_slots_dev() const noexcept { return write_slots_dev_; }
    [[nodiscard]] uint32_t               max_full_blocks_per_seq() const noexcept { return max_full_blocks_per_seq_; }
    [[nodiscard]] uint32_t               swa_ring_blocks() const noexcept { return swa_ring_blocks_; }
    [[nodiscard]] uint32_t               max_write_slots() const noexcept { return max_write_slots_; }
    [[nodiscard]] uint32_t               max_parallel_slots() const noexcept { return max_parallel_slots_; }

private:
    std::vector<KvLayerPoolPtrs> layers_;
    int32_t*                     full_bt_dev_             = nullptr;
    int32_t*                     swa_bt_dev_              = nullptr;
    int32_t*                     batch_full_bt_dev_       = nullptr;
    int32_t*                     batch_swa_bt_dev_        = nullptr;
    int32_t*                     write_slots_dev_         = nullptr;
    runtime::HipPinnedBuffer     staging_pinned_;
    runtime::HipPinnedBuffer     batch_staging_pinned_;
    uint32_t                     max_full_blocks_per_seq_ = 0;
    uint32_t                     swa_ring_blocks_         = 0;
    uint32_t                     max_write_slots_         = 0;
    uint32_t                     max_parallel_slots_      = 1;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    size_t                       cached_full_bt_len_      = 0;
    size_t                       cached_swa_bt_len_       = 0;
#endif
};

} // namespace valinor::engine::kv
