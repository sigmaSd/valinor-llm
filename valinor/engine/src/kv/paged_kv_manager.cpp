#include "valinor/engine/kv/paged_kv_manager.hpp"

#include "valinor/core/fault_injector.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace valinor::engine::kv {

namespace {

uint64_t align_up_checked(uint64_t val, uint64_t align) noexcept {
    auto res = runtime::align_up_u64(val, align);
    return res.value_or(val);
}

} // namespace

// ---------------------------------------------------------------------------
// PagedKvConfig
// ---------------------------------------------------------------------------
core::Status PagedKvConfig::validate() const {
    if (n_layers == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "PagedKvConfig: n_layers must be > 0");
    }
    if (n_head_kv == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "PagedKvConfig: n_head_kv must be > 0");
    }
    if (head_dim == 0u || (head_dim % kernels::kKvSubBlock) != 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "PagedKvConfig: head_dim must be a positive multiple of 32");
    }
    if (block_size != kernels::kKvBlockSize) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "PagedKvConfig: block_size must be 16 (ADR-0005)");
    }
    if (!kernels::is_valid_kv_dtype(k_dtype) || !kernels::is_valid_kv_dtype(v_dtype)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "PagedKvConfig: invalid K/V dtype");
    }
    if (!layer_is_swa.empty() && layer_is_swa.size() != n_layers) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "PagedKvConfig: layer_is_swa length must be 0 or n_layers");
    }
    if (!layer_backing.empty() && layer_backing.size() != n_layers) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "PagedKvConfig: layer_backing length must be 0 or n_layers");
    }
    if (has_full_layers() && total_full_blocks == 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "PagedKvConfig: total_full_blocks must be > 0 when full-attention layers exist");
    }
    if (total_far_full_blocks > 0u) {
        if (!has_full_layers()) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "PagedKvConfig: total_far_full_blocks requires full-attention layers");
        }
        if (!kernels::is_valid_kv_dtype(far_k_dtype) || !kernels::is_valid_kv_dtype(far_v_dtype)) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "PagedKvConfig: invalid far K/V dtype");
        }
    }
    if (has_swa_layers()) {
        if (swa_window == 0u) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "PagedKvConfig: swa_window must be > 0 when SWA layers exist");
        }
        if (total_swa_blocks < swa_ring_blocks()) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "PagedKvConfig: total_swa_blocks must be >= swa_ring_blocks");
        }
    }
    return core::Status::Ok();
}

bool PagedKvConfig::has_full_layers() const noexcept {
    if (layer_is_swa.empty()) {
        return n_layers > 0u;
    }
    for (bool swa : layer_is_swa) {
        if (!swa) {
            return true;
        }
    }
    return false;
}

bool PagedKvConfig::has_far_full_pool() const noexcept {
    return total_far_full_blocks > 0u && has_full_layers();
}

bool PagedKvConfig::has_swa_layers() const noexcept {
    for (bool swa : layer_is_swa) {
        if (swa) {
            return true;
        }
    }
    return false;
}

bool PagedKvConfig::is_layer_swa(uint32_t layer_idx) const noexcept {
    if (layer_idx >= layer_is_swa.size()) {
        return false;
    }
    return layer_is_swa[layer_idx];
}

KvBackingMode PagedKvConfig::backing_for_layer(uint32_t layer_idx) const noexcept {
    if (layer_idx >= layer_backing.size()) {
        return KvBackingMode::Vram;
    }
    return layer_backing[layer_idx];
}

uint32_t PagedKvConfig::swa_base_ring_blocks() const noexcept {
    if (!has_swa_layers() || swa_window == 0u) {
        return 0u;
    }
    const uint32_t bs = (block_size > 0u) ? block_size : kernels::kKvBlockSize;
    return ((swa_window + bs - 1u) / bs) + 2u;
}

uint32_t PagedKvConfig::swa_ring_blocks() const noexcept {
    const uint32_t base = swa_base_ring_blocks();
    if (base == 0u) {
        return 0u;
    }
    return base + swa_extra_ring_blocks;
}

uint32_t PagedKvConfig::max_safe_prefill_chunk(uint32_t start_pos, uint32_t max_chunk) const noexcept {
    if (max_chunk == 0u) {
        return 0u;
    }
    const uint32_t ring = swa_ring_blocks();
    if (ring == 0u) {
        return max_chunk;
    }
    const uint32_t bs         = (block_size > 0u) ? block_size : kernels::kKvBlockSize;
    const uint32_t kv_min     = (start_pos >= swa_window) ? (start_pos - swa_window + 1u) : 0u;
    const uint32_t b_read_min = kv_min / bs;
    const uint32_t max_slot_excl = (b_read_min + ring) * bs;
    if (max_slot_excl <= start_pos) {
        return 1u;
    }
    return std::min<uint32_t>(max_chunk, max_slot_excl - start_pos);
}

uint64_t PagedKvConfig::layer_k_pool_bytes(uint32_t layer_idx) const noexcept {
    const uint32_t n_blocks = is_layer_swa(layer_idx) ? total_swa_blocks : total_full_blocks;
    return kernels::kv_block_bytes(k_dtype, n_head_kv, head_dim) * static_cast<uint64_t>(n_blocks);
}

uint64_t PagedKvConfig::layer_v_pool_bytes(uint32_t layer_idx) const noexcept {
    const uint32_t n_blocks = is_layer_swa(layer_idx) ? total_swa_blocks : total_full_blocks;
    return kernels::kv_block_bytes(v_dtype, n_head_kv, head_dim) * static_cast<uint64_t>(n_blocks);
}

uint64_t PagedKvConfig::layer_far_k_pool_bytes(uint32_t layer_idx) const noexcept {
    if (is_layer_swa(layer_idx) || total_far_full_blocks == 0u) {
        return 0u;
    }
    return kernels::kv_block_bytes(far_k_dtype, n_head_kv, head_dim) * static_cast<uint64_t>(total_far_full_blocks);
}

uint64_t PagedKvConfig::layer_far_v_pool_bytes(uint32_t layer_idx) const noexcept {
    if (is_layer_swa(layer_idx) || total_far_full_blocks == 0u) {
        return 0u;
    }
    return kernels::kv_block_bytes(far_v_dtype, n_head_kv, head_dim) * static_cast<uint64_t>(total_far_full_blocks);
}

uint64_t PagedKvConfig::total_vram_pool_bytes(uint64_t align) const noexcept {
    uint64_t total = 0u;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        if (backing_for_layer(l) == KvBackingMode::Vram) {
            total += align_up_checked(layer_k_pool_bytes(l), align);
            total += align_up_checked(layer_v_pool_bytes(l), align);
            const uint64_t fk = layer_far_k_pool_bytes(l);
            const uint64_t fv = layer_far_v_pool_bytes(l);
            if (fk > 0u) {
                total += align_up_checked(fk, align);
            }
            if (fv > 0u) {
                total += align_up_checked(fv, align);
            }
        }
    }
    return total;
}

uint64_t PagedKvConfig::total_host_mapped_pool_bytes(uint64_t align) const noexcept {
    uint64_t total = 0u;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        if (backing_for_layer(l) == KvBackingMode::HostMappedSparse) {
            total += align_up_checked(layer_k_pool_bytes(l), align);
            total += align_up_checked(layer_v_pool_bytes(l), align);
            const uint64_t fk = layer_far_k_pool_bytes(l);
            const uint64_t fv = layer_far_v_pool_bytes(l);
            if (fk > 0u) {
                total += align_up_checked(fk, align);
            }
            if (fv > 0u) {
                total += align_up_checked(fv, align);
            }
        }
    }
    return total;
}

// ---------------------------------------------------------------------------
// PagedKvManager
// ---------------------------------------------------------------------------
core::Result<PagedKvManager> PagedKvManager::create(const PagedKvConfig& config) {
    if (auto st = config.validate(); !st.ok()) {
        return st;
    }

    PagedKvManager mgr;
    mgr.config_ = config;
    mgr.full_pool_.resize(config.total_full_blocks);
    mgr.full_free_.reserve(config.total_full_blocks);
    // Push in reverse so lowest block IDs (0, 1, 2, ...) are allocated contiguously first (ADR-0005 S=1!).
    for (uint32_t i = config.total_full_blocks; i > 0u; --i) {
        mgr.full_free_.push_back(static_cast<int32_t>(i - 1u));
    }

    mgr.far_full_pool_.resize(config.total_far_full_blocks);
    mgr.far_full_free_.reserve(config.total_far_full_blocks);
    for (uint32_t i = config.total_far_full_blocks; i > 0u; --i) {
        mgr.far_full_free_.push_back(static_cast<int32_t>(i - 1u));
    }

    mgr.swa_pool_.resize(config.total_swa_blocks);
    mgr.swa_free_.reserve(config.total_swa_blocks);
    for (uint32_t i = config.total_swa_blocks; i > 0u; --i) {
        mgr.swa_free_.push_back(static_cast<int32_t>(i - 1u));
    }

    return mgr;
}

void PagedKvManager::set_full_block_evict_callback(FullBlockEvictCallback cb) {
    on_full_evict_ = std::move(cb);
}

core::Result<int32_t> PagedKvManager::acquire_from_pool(
    std::vector<BlockMeta>& pool,
    std::vector<int32_t>& free_list,
    bool is_swa) {
    if (auto fault = core::FaultInjector::instance().check(kFaultKvBlockOom); !fault.ok()) {
        return fault;
    }

    if (!free_list.empty()) {
        const int32_t blk = free_list.back();
        free_list.pop_back();
        auto& meta       = pool[static_cast<size_t>(blk)];
        meta.active_refs = 1u;
        meta.pin_refs    = 0u;
        meta.in_free     = false;
        meta.cached      = false;
        meta.lru_tick    = ++tick_;
        meta.generation += 1u;
        return blk;
    }

    // Free list empty: find LRU unreferenced, unpinned cached block to evict.
    int32_t  victim_blk  = -1;
    uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto& meta = pool[i];
        if (meta.active_refs == 0u && meta.cached && !meta.in_free && meta.pin_refs == 0u) {
            if (meta.lru_tick < oldest_tick) {
                oldest_tick = meta.lru_tick;
                victim_blk  = static_cast<int32_t>(i);
            }
        }
    }

    if (victim_blk < 0) {
        const uint32_t total_blks = static_cast<uint32_t>(pool.size());
        const uint32_t free_blks  = static_cast<uint32_t>(free_list.size());
        const uint32_t used_blks  = (total_blks >= free_blks) ? (total_blks - free_blks) : total_blks;
        std::string msg = is_swa
                              ? "PagedKvManager: SWA physical block pool exhausted ("
                              : "PagedKvManager: Full-Attention physical block pool exhausted (";
        msg += "blocks_used=" + std::to_string(used_blks) + "/" + std::to_string(total_blks);
        msg += " active_seqs=" + std::to_string(seqs_.size());
        if (config_.swa_window > 0u) {
            msg += " swa_window=" + std::to_string(config_.swa_window);
        }
        msg += "); retry after active slots finish or reduce --ctx-size / --parallel / use -ctk q8 -ctv q4";
        return core::Status::Error(core::ErrorCode::OutOfMemory, std::move(msg));
    }

    if (!is_swa) {
        ++full_evictions_;
        if (on_full_evict_) {
            on_full_evict_(victim_blk);
        }
    } else {
        ++swa_evictions_;
    }

    auto& meta       = pool[static_cast<size_t>(victim_blk)];
    // If callback returned victim_blk to free_list, remove it cleanly.
    if (meta.in_free) {
        auto it = std::find(free_list.begin(), free_list.end(), victim_blk);
        if (it != free_list.end()) {
            free_list.erase(it);
        }
        meta.in_free = false;
    }
    meta.cached      = false;
    meta.active_refs = 1u;
    meta.lru_tick    = ++tick_;
    meta.generation += 1u;
    return victim_blk;
}

void PagedKvManager::release_to_pool(
    std::vector<BlockMeta>& pool,
    std::vector<int32_t>& free_list,
    int32_t block_id) {
    auto& meta = pool[static_cast<size_t>(block_id)];
    --meta.active_refs;
    if (meta.active_refs == 0u) {
        meta.lru_tick = ++tick_;
        if (!meta.cached) {
            meta.pin_refs = 0u;
            meta.in_free  = true;
            free_list.push_back(block_id);
        }
    }
}

core::Result<int32_t> PagedKvManager::acquire_block() {
    return acquire_from_pool(full_pool_, full_free_, false);
}

core::Status PagedKvManager::retain_block(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "retain_block: block_id out of range");
    }
    auto& meta = full_pool_[static_cast<size_t>(block_id)];
    if (meta.in_free) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "retain_block: cannot retain free block");
    }
    ++meta.active_refs;
    meta.lru_tick = ++tick_;
    return core::Status::Ok();
}

core::Status PagedKvManager::release_block(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "release_block: block_id out of range");
    }
    auto& meta = full_pool_[static_cast<size_t>(block_id)];
    if (meta.active_refs == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "release_block: active_refs already 0");
    }
    release_to_pool(full_pool_, full_free_, block_id);
    return core::Status::Ok();
}

core::Status PagedKvManager::mark_block_cached(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "mark_block_cached: block_id out of range");
    }
    auto& meta = full_pool_[static_cast<size_t>(block_id)];
    if (meta.in_free) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "mark_block_cached: cannot cache free block");
    }
    meta.cached   = true;
    meta.lru_tick = ++tick_;
    return core::Status::Ok();
}

core::Status PagedKvManager::unmark_block_cached(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "unmark_block_cached: block_id out of range");
    }
    auto& meta    = full_pool_[static_cast<size_t>(block_id)];
    meta.cached   = false;
    meta.pin_refs = 0u;
    if (meta.active_refs == 0u && !meta.in_free) {
        meta.in_free = true;
        full_free_.push_back(block_id);
    }
    return core::Status::Ok();
}

core::Status PagedKvManager::pin_block(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "pin_block: block_id out of range");
    }
    auto& meta = full_pool_[static_cast<size_t>(block_id)];
    if (meta.in_free) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "pin_block: cannot pin free block");
    }
    ++meta.pin_refs;
    return core::Status::Ok();
}

core::Status PagedKvManager::unpin_block(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "unpin_block: block_id out of range");
    }
    auto& meta = full_pool_[static_cast<size_t>(block_id)];
    if (meta.pin_refs > 0u) {
        --meta.pin_refs;
    }
    return core::Status::Ok();
}

uint32_t PagedKvManager::block_ref_count(int32_t block_id) const noexcept {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return 0u;
    }
    return full_pool_[static_cast<size_t>(block_id)].active_refs;
}

bool PagedKvManager::is_block_cached(int32_t block_id) const noexcept {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return false;
    }
    return full_pool_[static_cast<size_t>(block_id)].cached;
}

bool PagedKvManager::is_block_pinned(int32_t block_id) const noexcept {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return false;
    }
    return full_pool_[static_cast<size_t>(block_id)].pin_refs > 0u;
}

uint64_t PagedKvManager::full_block_generation(int32_t block_id) const noexcept {
    if (block_id < 0 || static_cast<size_t>(block_id) >= full_pool_.size()) {
        return 0u;
    }
    return full_pool_[static_cast<size_t>(block_id)].generation;
}

core::Result<int32_t> PagedKvManager::acquire_far_block() {
    if (auto fault = core::FaultInjector::instance().check(kFaultKvBlockOom); !fault.ok()) {
        return fault;
    }
    if (far_full_free_.empty()) {
        return core::Status::Error(
            core::ErrorCode::OutOfMemory,
            "PagedKvManager: Elastic KV far-tier physical block pool exhausted (total_far_full_blocks=" +
                std::to_string(far_full_pool_.size()) + ")");
    }
    const int32_t blk = far_full_free_.back();
    far_full_free_.pop_back();
    auto& meta       = far_full_pool_[static_cast<size_t>(blk)];
    meta.active_refs = 1u;
    meta.pin_refs    = 0u;
    meta.in_free     = false;
    meta.cached      = false;
    meta.lru_tick    = ++tick_;
    meta.generation += 1u;
    return blk;
}

core::Status PagedKvManager::retain_far_block(int32_t far_block_id) {
    if (far_block_id < 0 || static_cast<size_t>(far_block_id) >= far_full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "retain_far_block: far_block_id out of range");
    }
    auto& meta = far_full_pool_[static_cast<size_t>(far_block_id)];
    if (meta.in_free) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "retain_far_block: cannot retain free far block");
    }
    ++meta.active_refs;
    meta.lru_tick = ++tick_;
    return core::Status::Ok();
}

core::Status PagedKvManager::release_far_block(int32_t far_block_id) {
    if (far_block_id < 0 || static_cast<size_t>(far_block_id) >= far_full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "release_far_block: far_block_id out of range");
    }
    auto& meta = far_full_pool_[static_cast<size_t>(far_block_id)];
    if (meta.active_refs == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "release_far_block: active_refs already 0");
    }
    release_to_pool(far_full_pool_, far_full_free_, far_block_id);
    return core::Status::Ok();
}

uint32_t PagedKvManager::far_block_ref_count(int32_t far_block_id) const noexcept {
    if (far_block_id < 0 || static_cast<size_t>(far_block_id) >= far_full_pool_.size()) {
        return 0u;
    }
    return far_full_pool_[static_cast<size_t>(far_block_id)].active_refs;
}

bool PagedKvManager::is_far_block_free(int32_t far_block_id) const noexcept {
    if (far_block_id < 0 || static_cast<size_t>(far_block_id) >= far_full_pool_.size()) {
        return true;
    }
    return far_full_pool_[static_cast<size_t>(far_block_id)].in_free;
}

float PagedKvManager::near_full_utilization() const noexcept {
    if (full_pool_.empty()) {
        return 0.0f;
    }
    const uint32_t total = static_cast<uint32_t>(full_pool_.size());
    const uint32_t free  = static_cast<uint32_t>(full_free_.size());
    const uint32_t used  = (total >= free) ? (total - free) : total;
    return static_cast<float>(used) / static_cast<float>(total);
}

std::vector<uint32_t> PagedKvManager::active_seq_ids() const {
    std::vector<uint32_t> ids;
    ids.reserve(seqs_.size());
    for (const auto& [sid, seq] : seqs_) {
        (void)seq;
        ids.push_back(sid);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

core::Status PagedKvManager::migrate_full_block_to_far(int32_t near_block_id, int32_t far_block_id) {
    if (near_block_id < 0 || static_cast<size_t>(near_block_id) >= full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "migrate_full_block_to_far: near_block_id out of range");
    }
    if (far_block_id < 0 || static_cast<size_t>(far_block_id) >= far_full_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "migrate_full_block_to_far: far_block_id out of range");
    }
    const auto& near_meta = full_pool_[static_cast<size_t>(near_block_id)];
    if (near_meta.in_free || near_meta.pin_refs > 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "migrate_full_block_to_far: near block is free or pinned");
    }
    const auto& far_meta = far_full_pool_[static_cast<size_t>(far_block_id)];
    if (far_meta.in_free || far_meta.active_refs != 1u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "migrate_full_block_to_far: far block must be freshly acquired with active_refs == 1");
    }

    const int32_t encoded_far = encode_far_block_id(far_block_id);
    uint32_t replaced_refs = 0u;
    for (auto& [sid, seq] : seqs_) {
        (void)sid;
        for (int32_t& blk : seq.full_blocks) {
            if (blk == near_block_id) {
                blk = encoded_far;
                ++replaced_refs;
            }
        }
    }
    if (replaced_refs == 0u) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "migrate_full_block_to_far: no active sequence references near_block_id");
    }

    // far_block_id already holds 1 ref from acquire_far_block(); retain (replaced_refs - 1) additional refs.
    for (uint32_t i = 1u; i < replaced_refs; ++i) {
        (void)retain_far_block(far_block_id);
    }
    // If near block was marked cached, notify prefix-tree eviction listener before clearing
    // cache mark so RadixPrefixTree detaches stale nodes and releasing all sequence refs
    // returns near_block_id cleanly to full_free_.
    if (full_pool_[static_cast<size_t>(near_block_id)].cached) {
        if (on_full_evict_) {
            on_full_evict_(near_block_id);
        }
        (void)unmark_block_cached(near_block_id);
    }
    for (uint32_t i = 0u; i < replaced_refs; ++i) {
        (void)release_block(near_block_id);
    }
    return core::Status::Ok();
}

core::Result<int32_t> PagedKvManager::acquire_swa_block() {
    return acquire_from_pool(swa_pool_, swa_free_, true);
}

core::Status PagedKvManager::retain_swa_block(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "retain_swa_block: block_id out of range");
    }
    auto& meta = swa_pool_[static_cast<size_t>(block_id)];
    if (meta.in_free) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "retain_swa_block: cannot retain free block");
    }
    ++meta.active_refs;
    meta.lru_tick = ++tick_;
    return core::Status::Ok();
}

core::Status PagedKvManager::release_swa_block(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "release_swa_block: block_id out of range");
    }
    auto& meta = swa_pool_[static_cast<size_t>(block_id)];
    if (meta.active_refs == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "release_swa_block: active_refs already 0");
    }
    release_to_pool(swa_pool_, swa_free_, block_id);
    return core::Status::Ok();
}

core::Status PagedKvManager::mark_swa_block_cached(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "mark_swa_block_cached: block_id out of range");
    }
    auto& meta = swa_pool_[static_cast<size_t>(block_id)];
    if (meta.in_free) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "mark_swa_block_cached: cannot cache free block");
    }
    meta.cached   = true;
    meta.lru_tick = ++tick_;
    return core::Status::Ok();
}

core::Status PagedKvManager::unmark_swa_block_cached(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "unmark_swa_block_cached: block_id out of range");
    }
    auto& meta    = swa_pool_[static_cast<size_t>(block_id)];
    meta.cached   = false;
    meta.pin_refs = 0u;
    if (meta.active_refs == 0u && !meta.in_free) {
        meta.in_free = true;
        swa_free_.push_back(block_id);
    }
    return core::Status::Ok();
}

core::Status PagedKvManager::pin_swa_block(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "pin_swa_block: block_id out of range");
    }
    auto& meta = swa_pool_[static_cast<size_t>(block_id)];
    if (meta.in_free) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "pin_swa_block: cannot pin free block");
    }
    ++meta.pin_refs;
    return core::Status::Ok();
}

core::Status PagedKvManager::unpin_swa_block(int32_t block_id) {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "unpin_swa_block: block_id out of range");
    }
    auto& meta = swa_pool_[static_cast<size_t>(block_id)];
    if (meta.pin_refs > 0u) {
        --meta.pin_refs;
    }
    return core::Status::Ok();
}

uint32_t PagedKvManager::swa_block_ref_count(int32_t block_id) const noexcept {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return 0u;
    }
    return swa_pool_[static_cast<size_t>(block_id)].active_refs;
}

bool PagedKvManager::is_swa_block_pinned(int32_t block_id) const noexcept {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return false;
    }
    return swa_pool_[static_cast<size_t>(block_id)].pin_refs > 0u;
}

uint64_t PagedKvManager::swa_block_generation(int32_t block_id) const noexcept {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return 0u;
    }
    return swa_pool_[static_cast<size_t>(block_id)].generation;
}

uint64_t PagedKvManager::swa_block_lru_tick(int32_t block_id) const noexcept {
    if (block_id < 0 || static_cast<size_t>(block_id) >= swa_pool_.size()) {
        return 0u;
    }
    return swa_pool_[static_cast<size_t>(block_id)].lru_tick;
}

bool PagedKvManager::has_older_reclaimable_swa_block(uint64_t than_tick) const noexcept {
    for (const auto& m : swa_pool_) {
        if (m.active_refs == 0u && m.cached && m.pin_refs == 0u && m.lru_tick < than_tick) {
            return true;
        }
    }
    return false;
}

core::Status PagedKvManager::attach_prefix(
    uint32_t seq_id,
    uint32_t matched_tokens,
    std::span<const int32_t> full_prefix_blocks,
    std::span<const int32_t> swa_prefix_blocks,
    uint32_t swa_start_logical_block) {
    if (seqs_.find(seq_id) != seqs_.end()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "attach_prefix: sequence already exists");
    }
    if (matched_tokens % config_.block_size != 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "attach_prefix: matched_tokens must be a multiple of block_size");
    }
    const uint32_t n_blocks = matched_tokens / config_.block_size;
    if (config_.has_full_layers() && full_prefix_blocks.size() != n_blocks) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "attach_prefix: full_prefix_blocks count mismatch");
    }

    // Validate all block IDs first before retaining any (transactional)
    for (int32_t blk : full_prefix_blocks) {
        if (blk < 0 || static_cast<size_t>(blk) >= full_pool_.size() || full_pool_[static_cast<size_t>(blk)].in_free) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "attach_prefix: invalid full block ID");
        }
    }
    const uint32_t ring = config_.swa_ring_blocks();
    if (!swa_prefix_blocks.empty()) {
        if (ring == 0u || swa_prefix_blocks.size() > ring) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "attach_prefix: invalid swa_prefix_blocks size");
        }
        for (int32_t blk : swa_prefix_blocks) {
            if (blk < 0 || static_cast<size_t>(blk) >= swa_pool_.size() || swa_pool_[static_cast<size_t>(blk)].in_free) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "attach_prefix: invalid SWA block ID");
            }
        }
    }

    SeqState st{};
    st.seq_len = matched_tokens;
    st.full_blocks.assign(full_prefix_blocks.begin(), full_prefix_blocks.end());
    for (int32_t blk : st.full_blocks) {
        (void)retain_block(blk);
    }

    if (ring > 0u) {
        st.swa_blocks.assign(ring, -1);
        for (size_t i = 0; i < swa_prefix_blocks.size(); ++i) {
            const uint32_t ring_idx = (swa_start_logical_block + static_cast<uint32_t>(i)) % ring;
            st.swa_blocks[ring_idx] = swa_prefix_blocks[i];
            (void)retain_swa_block(swa_prefix_blocks[i]);
        }
    }

    seqs_.emplace(seq_id, std::move(st));
    return core::Status::Ok();
}

core::Result<SlotAllocationResult> PagedKvManager::allocate_slots(
    uint32_t seq_id,
    uint32_t n_tokens) {
    if (n_tokens == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "allocate_slots: n_tokens must be > 0");
    }

    auto [it, inserted] = seqs_.try_emplace(seq_id, SeqState{});
    auto& seq           = it->second;
    const uint32_t ring = config_.swa_ring_blocks();
    if (inserted && ring > 0u) {
        seq.swa_blocks.assign(ring, -1);
    }

    const uint32_t old_len    = seq.seq_len;
    const uint32_t new_len    = old_len + n_tokens;
    const uint32_t old_blocks = (old_len + config_.block_size - 1u) / config_.block_size;
    const uint32_t new_blocks = (new_len + config_.block_size - 1u) / config_.block_size;

    std::vector<int32_t> acquired_full;
    std::vector<std::pair<uint32_t, int32_t>> acquired_swa; // (ring_idx, new_blk)
    std::vector<int32_t> released_swa_on_cow;
    std::vector<int32_t> recycled_swa_in_place;
    std::vector<BlockCopyOp> cow_copies;
    int32_t cow_full_old = -1;
    int32_t cow_full_new = -1;
    uint32_t cow_full_lb = 0;

    auto rollback = [&]() {
        if (cow_full_new >= 0) {
            (void)release_block(cow_full_new);
        }
        for (int32_t b : acquired_full) {
            (void)release_block(b);
        }
        for (const auto& [ridx, b] : acquired_swa) {
            (void)ridx;
            (void)release_swa_block(b);
        }
        if (inserted) {
            seqs_.erase(it);
        }
    };

    // Mid-block Copy-on-Write when diverging inside a shared or cached partial tail block.
    const uint32_t tail_valid = old_len % config_.block_size;
    if (old_len > 0u && tail_valid != 0u) {
        const uint32_t tail_lb = old_len / config_.block_size;
        if (config_.has_full_layers() && tail_lb < seq.full_blocks.size()) {
            const int32_t cur_full = seq.full_blocks[tail_lb];
            if (!is_encoded_far_block(cur_full)) {
                const auto& meta = full_pool_[static_cast<size_t>(cur_full)];
                if (meta.active_refs > 1u || meta.cached) {
                    auto blk = acquire_block();
                    if (!blk.ok()) {
                        rollback();
                        return blk.status();
                    }
                    cow_full_old = cur_full;
                    cow_full_new = blk.value();
                    cow_full_lb  = tail_lb;
                    cow_copies.push_back(BlockCopyOp{cur_full, cow_full_new, tail_valid, false});
                }
            }
        }
        if (ring > 0u) {
            const uint32_t tail_ridx = tail_lb % ring;
            const int32_t  cur_swa   = seq.swa_blocks[tail_ridx];
            if (cur_swa >= 0) {
                const auto& meta = swa_pool_[static_cast<size_t>(cur_swa)];
                if (meta.active_refs > 1u || meta.cached) {
                    auto blk = acquire_swa_block();
                    if (!blk.ok()) {
                        rollback();
                        return blk.status();
                    }
                    acquired_swa.emplace_back(tail_ridx, blk.value());
                    released_swa_on_cow.push_back(cur_swa);
                    cow_copies.push_back(BlockCopyOp{cur_swa, blk.value(), tail_valid, true});
                }
            }
        }
    }

    // Acquire required new Full blocks
    if (config_.has_full_layers() && new_blocks > seq.full_blocks.size()) {
        const size_t need = new_blocks - seq.full_blocks.size();
        acquired_full.reserve(need);
        for (size_t i = 0; i < need; ++i) {
            auto blk = acquire_block();
            if (!blk.ok()) {
                rollback();
                return blk.status();
            }
            acquired_full.push_back(blk.value());
        }
    }

    // Acquire or recycle SWA ring blocks for logical blocks [old_blocks, new_blocks)
    if (ring > 0u && new_blocks > old_blocks) {
        for (uint32_t lb = old_blocks; lb < new_blocks; ++lb) {
            const uint32_t ridx = lb % ring;
            const int32_t  cur  = seq.swa_blocks[ridx];
            // Check if already staged in this call (e.g. n_tokens > ring * 16 — caller should chunk!)
            int32_t staged_blk = -1;
            for (const auto& [sr, sb] : acquired_swa) {
                if (sr == ridx) {
                    staged_blk = sb;
                    break;
                }
            }
            if (staged_blk >= 0) {
                recycled_swa_in_place.push_back(staged_blk);
                continue;
            }
            if (cur < 0) {
                auto blk = acquire_swa_block();
                if (!blk.ok()) {
                    rollback();
                    return blk.status();
                }
                acquired_swa.emplace_back(ridx, blk.value());
            } else {
                // Recycling existing SWA ring slot!
                const auto& meta = swa_pool_[static_cast<size_t>(cur)];
                const bool preserve_cached_swa =
                    meta.cached && (!swa_free_.empty() || has_older_reclaimable_swa_block(meta.lru_tick));
                if (meta.active_refs > 1u || meta.pin_refs > 0u || preserve_cached_swa) {
                    // Copy-on-recycle: preserve shared or cached prefix SWA block cleanly
                    auto blk = acquire_swa_block();
                    if (!blk.ok()) {
                        rollback();
                        return blk.status();
                    }
                    acquired_swa.emplace_back(ridx, blk.value());
                    released_swa_on_cow.push_back(cur);
                } else {
                    // Recycle physical SWA block in-place (strictly bounded ring VRAM!)
                    recycled_swa_in_place.push_back(cur);
                }
            }
        }
    }

    // Commit transactional updates
    if (cow_full_new >= 0) {
        seq.full_blocks[cow_full_lb] = cow_full_new;
        (void)release_block(cow_full_old);
    }
    for (int32_t b : acquired_full) {
        seq.full_blocks.push_back(b);
    }
    for (int32_t old_b : released_swa_on_cow) {
        (void)release_swa_block(old_b);
    }
    for (const auto& [ridx, new_b] : acquired_swa) {
        seq.swa_blocks[ridx] = new_b;
    }
    for (int32_t rec_b : recycled_swa_in_place) {
        auto& meta = swa_pool_[static_cast<size_t>(rec_b)];
        meta.generation += 1u;
        meta.cached      = false;
        meta.lru_tick    = ++tick_;
        ++swa_recycled_blocks_;
    }

    seq.seq_len = new_len;

    SlotAllocationResult out{};
    out.start_pos                   = old_len;
    out.new_len                     = new_len;
    out.write_slots.resize(n_tokens);
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        out.write_slots[i] = static_cast<int32_t>(old_len + i);
    }
    out.full_block_table            = seq.full_blocks;
    out.swa_block_table             = seq.swa_blocks;
    out.cow_copies                  = std::move(cow_copies);
    out.newly_allocated_full_blocks = static_cast<uint32_t>(acquired_full.size()) + (cow_full_new >= 0 ? 1u : 0u);
    out.newly_allocated_swa_blocks  = static_cast<uint32_t>(acquired_swa.size());
    out.swa_recycled_count          = static_cast<uint32_t>(recycled_swa_in_place.size());
    return out;
}

core::Status PagedKvManager::fork_seq(uint32_t src_seq_id, uint32_t dst_seq_id) {
    auto it = seqs_.find(src_seq_id);
    if (it == seqs_.end()) {
        return core::Status::Error(core::ErrorCode::NotFound, "fork_seq: unknown src_seq_id");
    }
    if (seqs_.find(dst_seq_id) != seqs_.end()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "fork_seq: dst_seq_id already exists");
    }
    SeqState dst = it->second;
    for (int32_t blk : dst.full_blocks) {
        if (is_encoded_far_block(blk)) {
            (void)retain_far_block(decode_physical_block_id(blk));
        } else {
            (void)retain_block(blk);
        }
    }
    for (int32_t blk : dst.swa_blocks) {
        if (blk >= 0) {
            (void)retain_swa_block(blk);
        }
    }
    seqs_.emplace(dst_seq_id, std::move(dst));
    return core::Status::Ok();
}

core::Status PagedKvManager::truncate_seq(uint32_t seq_id, uint32_t new_len) {
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) {
        return core::Status::Error(core::ErrorCode::NotFound, "truncate_seq: unknown seq_id");
    }
    auto& seq = it->second;
    if (new_len > seq.seq_len) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "truncate_seq: new_len exceeds seq_len");
    }
    if (new_len == seq.seq_len) {
        return core::Status::Ok();
    }

    const uint32_t keep_blocks = (new_len + config_.block_size - 1u) / config_.block_size;
    while (seq.full_blocks.size() > keep_blocks) {
        const int32_t blk = seq.full_blocks.back();
        seq.full_blocks.pop_back();
        if (is_encoded_far_block(blk)) {
            (void)release_far_block(decode_physical_block_id(blk));
        } else {
            (void)release_block(blk);
        }
    }

    const uint32_t ring = config_.swa_ring_blocks();
    if (ring > 0u && !seq.swa_blocks.empty()) {
        if (new_len == 0u) {
            for (int32_t& blk : seq.swa_blocks) {
                if (blk >= 0) {
                    (void)release_swa_block(blk);
                    blk = -1;
                }
            }
        } else if (seq.seq_len <= ring * config_.block_size) {
            // Ring has not wrapped yet: trailing SWA slots >= keep_blocks can be freed cleanly.
            for (uint32_t idx = keep_blocks; idx < seq.swa_blocks.size(); ++idx) {
                if (seq.swa_blocks[idx] >= 0) {
                    (void)release_swa_block(seq.swa_blocks[idx]);
                    seq.swa_blocks[idx] = -1;
                }
            }
        }
    }

    seq.seq_len = new_len;
    return core::Status::Ok();
}

core::Status PagedKvManager::free_seq(uint32_t seq_id) {
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) {
        return core::Status::Error(core::ErrorCode::NotFound, "free_seq: unknown seq_id");
    }
    auto& seq = it->second;
    for (int32_t blk : seq.full_blocks) {
        if (is_encoded_far_block(blk)) {
            (void)release_far_block(decode_physical_block_id(blk));
        } else {
            (void)release_block(blk);
        }
    }
    // Release SWA ring blocks in ascending logical-block chronological order (F-R3-KV-01A)
    // so older wrapped logical blocks receive lower lru_tick and the youngest SWA tail
    // (including logical block `ring`, which wraps to slot 0!) stays protected at the MRU end.
    const uint32_t ring = static_cast<uint32_t>(seq.swa_blocks.size());
    if (ring > 0u) {
        const uint32_t bs           = (config_.block_size > 0u) ? config_.block_size : kernels::kKvBlockSize;
        const uint32_t alloc_blocks = (seq.seq_len + bs - 1u) / bs;
        if (alloc_blocks < ring) {
            // Release any obsolete post-truncation slots >= alloc_blocks first (lowest lru_tick).
            for (uint32_t r = alloc_blocks; r < ring; ++r) {
                if (seq.swa_blocks[r] >= 0) {
                    (void)release_swa_block(seq.swa_blocks[r]);
                    seq.swa_blocks[r] = -1;
                }
            }
        }
        const uint32_t oldest_lb = (alloc_blocks > ring) ? (alloc_blocks - ring) : 0u;
        for (uint32_t lb = oldest_lb; lb < alloc_blocks; ++lb) {
            const uint32_t ridx = lb % ring;
            if (seq.swa_blocks[ridx] >= 0) {
                (void)release_swa_block(seq.swa_blocks[ridx]);
                seq.swa_blocks[ridx] = -1;
            }
        }
    }
    seqs_.erase(it);
    return core::Status::Ok();
}

uint32_t PagedKvManager::trim_expired_swa_blocks(uint32_t seq_id) noexcept {
    if (!config_.has_swa_layers() || config_.swa_extra_ring_blocks == 0u) {
        return 0u;
    }
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) {
        return 0u;
    }
    auto&          seq       = it->second;
    const uint32_t ring      = config_.swa_ring_blocks();
    const uint32_t base_ring = config_.swa_base_ring_blocks();
    if (ring == 0u || base_ring == 0u || seq.swa_blocks.size() != ring) {
        return 0u;
    }
    const uint32_t bs           = (config_.block_size > 0u) ? config_.block_size : kernels::kKvBlockSize;
    const uint32_t alloc_blocks = (seq.seq_len + bs - 1u) / bs;
    if (alloc_blocks <= base_ring) {
        return 0u;
    }
    const uint32_t keep_start = alloc_blocks - base_ring;
    const uint32_t oldest_lb  = (alloc_blocks > ring) ? (alloc_blocks - ring) : 0u;
    uint32_t       freed      = 0u;
    if (alloc_blocks < ring) {
        for (uint32_t r = alloc_blocks; r < ring; ++r) {
            if (seq.swa_blocks[r] >= 0) {
                const int32_t blk = seq.swa_blocks[r];
                seq.swa_blocks[r] = -1;
                (void)release_swa_block(blk);
                ++freed;
            }
        }
    }
    for (uint32_t lb = oldest_lb; lb < keep_start; ++lb) {
        const uint32_t ridx = lb % ring;
        if (seq.swa_blocks[ridx] >= 0) {
            const int32_t blk = seq.swa_blocks[ridx];
            seq.swa_blocks[ridx] = -1;
            (void)release_swa_block(blk);
            ++freed;
        }
    }
    return freed;
}

uint32_t PagedKvManager::reclaimable_full_blocks() const noexcept {
    uint32_t count = static_cast<uint32_t>(full_free_.size());
    for (const auto& m : full_pool_) {
        if (m.active_refs == 0u && m.cached && !m.in_free && m.pin_refs == 0u) {
            ++count;
        }
    }
    return count;
}

uint32_t PagedKvManager::reclaimable_swa_blocks() const noexcept {
    uint32_t count = static_cast<uint32_t>(swa_free_.size());
    for (const auto& m : swa_pool_) {
        if (m.active_refs == 0u && m.cached && !m.in_free && m.pin_refs == 0u) {
            ++count;
        }
    }
    return count;
}

uint32_t PagedKvManager::pinned_full_blocks() const noexcept {
    uint32_t count = 0u;
    for (const auto& m : full_pool_) {
        if (m.pin_refs > 0u) {
            ++count;
        }
    }
    return count;
}

uint32_t PagedKvManager::pinned_swa_blocks() const noexcept {
    uint32_t count = 0u;
    for (const auto& m : swa_pool_) {
        if (m.pin_refs > 0u) {
            ++count;
        }
    }
    return count;
}

uint32_t PagedKvManager::effective_min_unpinned_swa_blocks() const noexcept {
    if (!config_.has_swa_layers()) {
        return 0u;
    }
    const uint32_t raw = (config_.min_unpinned_swa_blocks > 0u)
                             ? config_.min_unpinned_swa_blocks
                             : config_.swa_ring_blocks();
    return std::min<uint32_t>(raw, static_cast<uint32_t>(swa_pool_.size()));
}

uint32_t PagedKvManager::available_swa_pin_budget() const noexcept {
    const uint64_t total                = static_cast<uint64_t>(swa_pool_.size());
    const uint64_t reserved_plus_pinned = static_cast<uint64_t>(effective_min_unpinned_swa_blocks()) +
                                          static_cast<uint64_t>(pinned_swa_blocks());
    return (total > reserved_plus_pinned)
               ? static_cast<uint32_t>(total - reserved_plus_pinned)
               : 0u;
}

void PagedKvManager::reset_all() noexcept {
    seqs_.clear();
    full_free_.clear();
    for (uint32_t i = config_.total_full_blocks; i > 0u; --i) {
        const uint32_t idx = i - 1u;
        auto& meta         = full_pool_[idx];
        meta.active_refs   = 0u;
        meta.pin_refs      = 0u;
        meta.cached        = false;
        meta.in_free       = true;
        meta.lru_tick      = 0u;
        meta.generation   += 1u;
        full_free_.push_back(static_cast<int32_t>(idx));
    }
    far_full_free_.clear();
    for (uint32_t i = config_.total_far_full_blocks; i > 0u; --i) {
        const uint32_t idx = i - 1u;
        auto& meta         = far_full_pool_[idx];
        meta.active_refs   = 0u;
        meta.pin_refs      = 0u;
        meta.cached        = false;
        meta.in_free       = true;
        meta.lru_tick      = 0u;
        meta.generation   += 1u;
        far_full_free_.push_back(static_cast<int32_t>(idx));
    }
    swa_free_.clear();
    for (uint32_t i = config_.total_swa_blocks; i > 0u; --i) {
        const uint32_t idx = i - 1u;
        auto& meta         = swa_pool_[idx];
        meta.active_refs   = 0u;
        meta.pin_refs      = 0u;
        meta.cached        = false;
        meta.in_free       = true;
        meta.lru_tick      = 0u;
        meta.generation   += 1u;
        swa_free_.push_back(static_cast<int32_t>(idx));
    }
}

bool PagedKvManager::has_seq(uint32_t seq_id) const noexcept {
    return seqs_.find(seq_id) != seqs_.end();
}

uint32_t PagedKvManager::seq_len(uint32_t seq_id) const noexcept {
    auto it = seqs_.find(seq_id);
    return (it == seqs_.end()) ? 0u : it->second.seq_len;
}

std::span<const int32_t> PagedKvManager::full_block_table(uint32_t seq_id) const noexcept {
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) {
        return {};
    }
    return it->second.full_blocks;
}

std::span<const int32_t> PagedKvManager::swa_block_table(uint32_t seq_id) const noexcept {
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) {
        return {};
    }
    return it->second.swa_blocks;
}

core::Result<SeqBlockSnapshot> PagedKvManager::export_seq_snapshot(uint32_t seq_id) const {
    auto it = seqs_.find(seq_id);
    if (it == seqs_.end()) {
        return core::Status::Error(core::ErrorCode::NotFound, "export_seq_snapshot: unknown seq_id");
    }
    SeqBlockSnapshot snap{};
    snap.seq_id           = seq_id;
    snap.seq_len          = it->second.seq_len;
    snap.full_block_table = it->second.full_blocks;
    snap.swa_block_table  = it->second.swa_blocks;
    snap.swa_block_generations.reserve(snap.swa_block_table.size());
    for (int32_t blk : snap.swa_block_table) {
        snap.swa_block_generations.push_back(swa_block_generation(blk));
    }
    return snap;
}

PagedKvStats PagedKvManager::stats() const noexcept {
    PagedKvStats s{};
    s.total_full_blocks   = static_cast<uint32_t>(full_pool_.size());
    s.free_full_blocks    = static_cast<uint32_t>(full_free_.size());
    for (const auto& m : full_pool_) {
        if (m.active_refs > 0u) {
            ++s.active_full_blocks;
        }
        if (m.cached) {
            ++s.cached_full_blocks;
        }
    }
    s.total_far_full_blocks = static_cast<uint32_t>(far_full_pool_.size());
    s.free_far_full_blocks  = static_cast<uint32_t>(far_full_free_.size());
    for (const auto& m : far_full_pool_) {
        if (m.active_refs > 0u) {
            ++s.active_far_full_blocks;
        }
    }
    s.total_swa_blocks    = static_cast<uint32_t>(swa_pool_.size());
    s.free_swa_blocks     = static_cast<uint32_t>(swa_free_.size());
    for (const auto& m : swa_pool_) {
        if (m.active_refs > 0u) {
            ++s.active_swa_blocks;
        }
        if (m.cached) {
            ++s.cached_swa_blocks;
        }
    }
    s.active_sequences    = static_cast<uint32_t>(seqs_.size());
    s.full_evictions      = full_evictions_;
    s.swa_evictions       = swa_evictions_;
    s.swa_recycled_blocks = swa_recycled_blocks_;
    return s;
}

bool PagedKvManager::check_invariants() const noexcept {
    auto count_pool_violations = [](const std::vector<BlockMeta>& pool, const std::vector<int32_t>& free_list) -> uint32_t {
        uint32_t violations    = 0u;
        size_t   expected_free = 0;
        for (const auto& m : pool) {
            const bool should_be_free = (m.active_refs == 0u) && (!m.cached);
            violations += static_cast<uint32_t>(m.in_free != should_be_free);
            violations += static_cast<uint32_t>(m.in_free) & static_cast<uint32_t>(m.pin_refs > 0u);
            expected_free += static_cast<size_t>(m.in_free);
        }
        violations += static_cast<uint32_t>(free_list.size() != expected_free);
        std::unordered_set<int32_t> seen;
        seen.reserve(free_list.size());
        for (int32_t blk : free_list) {
            const bool in_bounds = (blk >= 0) && (static_cast<size_t>(blk) < pool.size());
            violations += static_cast<uint32_t>(!in_bounds);
            if (in_bounds) {
                violations += static_cast<uint32_t>(!pool[static_cast<size_t>(blk)].in_free);
                violations += static_cast<uint32_t>(!seen.insert(blk).second);
            }
        }
        return violations;
    };

    uint32_t violations = count_pool_violations(full_pool_, full_free_) +
                          count_pool_violations(far_full_pool_, far_full_free_) +
                          count_pool_violations(swa_pool_, swa_free_);

    std::vector<uint32_t> full_seq_refs(full_pool_.size(), 0u);
    std::vector<uint32_t> far_full_seq_refs(far_full_pool_.size(), 0u);
    std::vector<uint32_t> swa_seq_refs(swa_pool_.size(), 0u);
    const uint32_t ring = config_.swa_ring_blocks();
    for (const auto& [sid, seq] : seqs_) {
        (void)sid;
        violations += static_cast<uint32_t>(ring > 0u && seq.swa_blocks.size() > ring);
        for (int32_t blk : seq.full_blocks) {
            if (is_encoded_far_block(blk)) {
                const int32_t fblk = decode_physical_block_id(blk);
                const bool in_bounds = (fblk >= 0) && (static_cast<size_t>(fblk) < far_full_pool_.size());
                violations += static_cast<uint32_t>(!in_bounds);
                if (in_bounds) {
                    ++far_full_seq_refs[static_cast<size_t>(fblk)];
                }
            } else {
                const bool in_bounds = (blk >= 0) && (static_cast<size_t>(blk) < full_pool_.size());
                violations += static_cast<uint32_t>(!in_bounds);
                if (in_bounds) {
                    ++full_seq_refs[static_cast<size_t>(blk)];
                }
            }
        }
        for (int32_t blk : seq.swa_blocks) {
            if (blk >= 0) {
                const bool in_bounds = (static_cast<size_t>(blk) < swa_pool_.size());
                violations += static_cast<uint32_t>(!in_bounds);
                if (in_bounds) {
                    ++swa_seq_refs[static_cast<size_t>(blk)];
                }
            }
        }
    }
    for (size_t i = 0; i < full_pool_.size(); ++i) {
        violations += static_cast<uint32_t>(full_seq_refs[i] > full_pool_[i].active_refs);
    }
    for (size_t i = 0; i < far_full_pool_.size(); ++i) {
        violations += static_cast<uint32_t>(far_full_seq_refs[i] > far_full_pool_[i].active_refs);
    }
    for (size_t i = 0; i < swa_pool_.size(); ++i) {
        violations += static_cast<uint32_t>(swa_seq_refs[i] > swa_pool_[i].active_refs);
    }
    return violations == 0u;
}

} // namespace valinor::engine::kv
