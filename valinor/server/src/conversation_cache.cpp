#include "valinor/server/conversation_cache.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/core/log.hpp"
#include "valinor/core/sha256.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <system_error>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace valinor::server {

namespace {

int64_t epoch_sec_from_clock(const core::IClock* clk) {
    if (clk != nullptr) {
        return clk->system_epoch_ns() / 1'000'000'000LL;
    }
    core::RealClock rc;
    return rc.system_epoch_ns() / 1'000'000'000LL;
}

core::Status atomic_write_bytes(
    const std::filesystem::path& final_path,
    std::span<const uint8_t> data) {
    core::RealFileSystem fs;
    if (auto st = fs.create_directories(final_path.parent_path()); !st.ok()) {
        return st;
    }
    std::filesystem::path tmp_path = final_path;
    tmp_path += ".tmp";
    if (auto st = fs.write_all(tmp_path, data); !st.ok()) {
        return st;
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return core::Status::Error(
            core::ErrorCode::IoError,
            "atomic rename failed for " + final_path.string() + ": " + ec.message());
    }
    return core::Status::Ok();
}

size_t common_prefix_len(
    std::span<const int32_t> a,
    std::span<const int32_t> b) noexcept {
    const size_t lim = std::min(a.size(), b.size());
    size_t i = 0u;
    while (i < lim && a[i] == b[i]) {
        ++i;
    }
    return i;
}

} // namespace

// ---------------------------------------------------------------------------
// RealHostMemoryProbe
// ---------------------------------------------------------------------------
std::optional<uint64_t> RealHostMemoryProbe::available_ram_bytes() const {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        return std::nullopt;
    }
    uint64_t avail = static_cast<uint64_t>(ms.ullAvailPhys);
    if (ms.ullAvailPageFile > 0u) {
        avail = std::min<uint64_t>(avail, static_cast<uint64_t>(ms.ullAvailPageFile));
    }
    return avail;
#else
    std::ifstream ifs("/proc/meminfo");
    if (!ifs) {
        return std::nullopt;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        constexpr const char* kKey = "MemAvailable:";
        if (line.rfind(kKey, 0u) == 0u) {
            const char* p = line.c_str() + std::strlen(kKey);
            char* end = nullptr;
            const unsigned long long kb = std::strtoull(p, &end, 10);
            if (end != p) {
                return static_cast<uint64_t>(kb) * 1024ull;
            }
        }
    }
    return std::nullopt;
#endif
}

std::optional<uint64_t> RealHostMemoryProbe::available_disk_bytes(
    const std::filesystem::path& dir) const {
    std::error_code ec;
    std::filesystem::path probe_path = dir;
    if (probe_path.empty()) {
        probe_path = std::filesystem::current_path(ec);
    }
    while (!probe_path.empty() && !std::filesystem::exists(probe_path, ec)) {
        const auto parent = probe_path.parent_path();
        if (parent == probe_path) {
            break;
        }
        probe_path = parent;
    }
    const auto si = std::filesystem::space(probe_path, ec);
    if (ec) {
        return std::nullopt;
    }
    return static_cast<uint64_t>(si.available);
}

// ---------------------------------------------------------------------------
// Pure Usable-Prefix Geometry Helper
// ---------------------------------------------------------------------------
const engine::kv::KvCacheFingerprint* fp_or_null(const engine::kv::KvCacheFingerprint& fp) {
    return fp.is_valid() ? &fp : nullptr;
}

uint32_t compute_usable_prefix_tokens(
    std::span<const int32_t> query_tokens,
    std::span<const int32_t> cached_tokens,
    uint32_t swa_window,
    uint32_t swa_start_logical_blk,
    uint32_t num_swa_blocks) noexcept {
    constexpr uint32_t kBs = engine::kernels::kKvBlockSize;
    if (query_tokens.size() <= kBs || cached_tokens.size() < kBs) {
        return 0u;
    }
    const size_t   lcp     = common_prefix_len(query_tokens, cached_tokens);
    const uint32_t matched = static_cast<uint32_t>((lcp / kBs) * kBs);
    if (matched == 0u) {
        return 0u;
    }
    // Always leave >= 1 trailing token for LM head so prefill produces valid next-token logits.
    const uint32_t usable = (matched == query_tokens.size()) ? (matched - kBs) : matched;
    if (usable == 0u) {
        return 0u;
    }
    if (swa_window > 0u) {
        const uint32_t first_tok     = (usable > swa_window) ? (usable - swa_window) : 0u;
        const uint32_t req_first_blk = first_tok / kBs;
        const uint32_t req_end_blk   = usable / kBs;
        if (swa_start_logical_blk > req_first_blk ||
            (static_cast<uint64_t>(swa_start_logical_blk) + static_cast<uint64_t>(num_swa_blocks)) <
                static_cast<uint64_t>(req_end_blk)) {
            return 0u;
        }
    }
    return usable;
}

// ---------------------------------------------------------------------------
// Tier 2: RamKvCachePool
// ---------------------------------------------------------------------------
RamKvCachePool::RamKvCachePool(
    uint64_t budget_bytes,
    uint64_t oom_margin_bytes,
    const IHostMemoryProbe* mem_probe)
    : budget_bytes_(budget_bytes),
      oom_margin_bytes_(oom_margin_bytes),
      mem_probe_(mem_probe) {}

bool RamKvCachePool::evict_one_lru_locked(
    bool allow_pinned,
    const std::vector<std::string>* skip_keys,
    std::vector<engine::kv::KvPrefixSnapshot>* out_evicted) {
    auto victim = entries_.end();
    uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (!allow_pinned && it->second.pinned) {
            continue;
        }
        if (skip_keys != nullptr &&
            std::find(skip_keys->begin(), skip_keys->end(), it->first) != skip_keys->end()) {
            continue;
        }
        if (it->second.lru_tick < oldest_tick) {
            oldest_tick = it->second.lru_tick;
            victim      = it;
        }
    }
    if (victim == entries_.end()) {
        return false;
    }
    used_bytes_ -= victim->second.bytes;
    if (out_evicted != nullptr && !victim->second.pinned) {
        out_evicted->push_back(std::move(victim->second.snapshot));
    }
    entries_.erase(victim);
    ++evictions_total_;
    return true;
}

bool RamKvCachePool::put(
    engine::kv::KvPrefixSnapshot snap,
    bool pinned,
    std::vector<engine::kv::KvPrefixSnapshot>* out_evicted) {
    if (budget_bytes_ == 0u || !snap.validate().ok()) {
        return false;
    }
    const uint64_t    entry_bytes = snap.approx_memory_bytes();
    const std::string key         = snap.prefix_key_hex();

    std::lock_guard<std::mutex> lk(mu_);
    if (entry_bytes > budget_bytes_) {
        return false;
    }

    // Update in place if exact prefix key already cached
    if (auto it = entries_.find(key); it != entries_.end()) {
        it->second.lru_tick = ++tick_;
        it->second.pinned   = it->second.pinned || pinned;
        return true;
    }

    // When inserting an unpinned snapshot that strictly extends an existing unpinned
    // conversation prefix (same chat advancing Turn N -> Turn N+1), identify superseded
    // ancestor entries to replace in-place (zero eviction churn & zero SSD spill!).
    std::vector<std::string> ancestor_keys;
    uint64_t                 ancestor_bytes = 0u;
    if (!pinned) {
        const auto& new_toks = snap.tokens;
        for (const auto& [k, entry] : entries_) {
            if (entry.pinned || entry.snapshot.fingerprint != snap.fingerprint) {
                continue;
            }
            const auto& old_toks = entry.snapshot.tokens;
            if (!old_toks.empty() && old_toks.size() < new_toks.size() &&
                std::memcmp(old_toks.data(), new_toks.data(), old_toks.size() * sizeof(int32_t)) == 0) {
                ancestor_keys.push_back(k);
                ancestor_bytes += entry.bytes;
            }
        }
    }

    const std::vector<std::string>* skip_ptr = ancestor_keys.empty() ? nullptr : &ancestor_keys;

    // Live OS free-RAM OOM guard: proactively evict unrelated unpinned entries if free host RAM is tight!
    if (mem_probe_ != nullptr) {
        if (auto avail = mem_probe_->available_ram_bytes(); avail.has_value()) {
            const uint64_t required = oom_margin_bytes_ + (pinned ? 0u : entry_bytes);
            if ((*avail + ancestor_bytes) < required) {
                uint64_t freed = ancestor_bytes;
                while ((*avail + freed) < required) {
                    const uint64_t before = used_bytes_;
                    if (!evict_one_lru_locked(/*allow_pinned=*/false, skip_ptr, out_evicted)) {
                        break;
                    }
                    freed += (before - used_bytes_);
                }
                if (!pinned && (*avail + freed) < required) {
                    ++oom_rejections_;
                    return false;
                }
            }
        }
    }

    // Enforce configured RAM budget via LRU eviction (pinned entries protected from unpinned traffic;
    // superseded ancestors are accounted for and replaced in-place rather than evicted to disk).
    while ((used_bytes_ - ancestor_bytes) > (budget_bytes_ - entry_bytes)) {
        if (!evict_one_lru_locked(/*allow_pinned=*/false, skip_ptr, out_evicted)) {
            if (!pinned || !evict_one_lru_locked(/*allow_pinned=*/true, skip_ptr, out_evicted)) {
                return false;
            }
        }
    }

    // Replace superseded same-conversation unpinned ancestors in-place
    for (const auto& ak : ancestor_keys) {
        if (auto ait = entries_.find(ak); ait != entries_.end()) {
            used_bytes_ -= ait->second.bytes;
            entries_.erase(ait);
        }
    }

    Entry e{};
    e.key_hex  = key;
    e.snapshot = std::move(snap);
    e.bytes    = entry_bytes;
    e.lru_tick = ++tick_;
    e.pinned   = pinned;
    used_bytes_ += entry_bytes;
    entries_.emplace(key, std::move(e));
    return true;
}

std::optional<RestoredPrefix> RamKvCachePool::lookup_best(
    std::span<const int32_t> query_tokens,
    uint32_t min_usable_tokens,
    uint32_t swa_window,
    uint64_t lora_fingerprint) {
    std::lock_guard<std::mutex> lk(mu_);
    if (entries_.empty()) {
        return std::nullopt;
    }

    Entry*   best_entry  = nullptr;
    uint32_t best_usable = min_usable_tokens;
    for (auto& [k, entry] : entries_) {
        (void)k;
        if (entry.snapshot.fingerprint.lora_fingerprint != lora_fingerprint) {
            continue;
        }
        const uint32_t usable = compute_usable_prefix_tokens(
            query_tokens,
            entry.snapshot.tokens,
            swa_window,
            entry.snapshot.swa_start_logical_blk,
            entry.snapshot.num_swa_blocks);
        if (usable > best_usable ||
            (usable == best_usable && best_entry != nullptr &&
             ((entry.pinned && !best_entry->pinned) ||
              (entry.pinned == best_entry->pinned && entry.lru_tick > best_entry->lru_tick)))) {
            best_usable = usable;
            best_entry  = &entry;
        }
    }

    if (best_entry == nullptr) {
        return std::nullopt;
    }

    best_entry->lru_tick = ++tick_;
    ++hits_total_;
    RestoredPrefix res{};
    res.snapshot      = best_entry->snapshot;
    res.usable_tokens = best_usable;
    res.pinned        = best_entry->pinned;
    res.from_disk     = false;
    return res;
}

bool RamKvCachePool::has_key(const std::string& key_hex) const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.find(key_hex) != entries_.end();
}

bool RamKvCachePool::is_key_pinned(const std::string& key_hex) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = entries_.find(key_hex);
    return it != entries_.end() && it->second.pinned;
}

bool RamKvCachePool::set_pinned(const std::string& key_hex, bool pinned) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key_hex);
    if (it == entries_.end()) {
        return false;
    }
    it->second.pinned   = pinned;
    it->second.lru_tick = ++tick_;
    return true;
}

void RamKvCachePool::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    entries_.clear();
    used_bytes_ = 0u;
}

std::vector<std::pair<engine::kv::KvPrefixSnapshot, bool>> RamKvCachePool::export_entries_newest_first() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<const Entry*> ordered;
    ordered.reserve(entries_.size());
    for (const auto& [k, entry] : entries_) {
        (void)k;
        ordered.push_back(&entry);
    }
    std::sort(ordered.begin(), ordered.end(), [](const Entry* a, const Entry* b) {
        if (a->pinned != b->pinned) {
            return a->pinned > b->pinned;
        }
        return a->lru_tick > b->lru_tick;
    });
    std::vector<std::pair<engine::kv::KvPrefixSnapshot, bool>> out;
    out.reserve(ordered.size());
    for (const Entry* e : ordered) {
        out.emplace_back(e->snapshot, e->pinned);
    }
    return out;
}

uint64_t RamKvCachePool::used_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return used_bytes_;
}

uint64_t RamKvCachePool::entry_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<uint64_t>(entries_.size());
}

uint64_t RamKvCachePool::hits_total() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return hits_total_;
}

uint64_t RamKvCachePool::evictions_total() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return evictions_total_;
}

uint64_t RamKvCachePool::oom_rejections_total() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return oom_rejections_;
}

// ---------------------------------------------------------------------------
// Tier 3: DiskKvCacheStore
// ---------------------------------------------------------------------------
DiskKvCacheStore::DiskKvCacheStore(
    DiskKvCacheConfig cfg,
    const core::IClock* clock,
    const IHostMemoryProbe* mem_probe)
    : cfg_(std::move(cfg)),
      clock_(clock),
      mem_probe_(mem_probe) {}

DiskKvCacheStore::~DiskKvCacheStore() {
    stop();
}

int64_t DiskKvCacheStore::now_epoch_s() const {
    return epoch_sec_from_clock(clock_);
}

bool DiskKvCacheStore::is_running() const noexcept {
    std::lock_guard<std::mutex> lk(queue_mu_);
    return writer_running_;
}

core::Status DiskKvCacheStore::initialize(const engine::kv::KvCacheFingerprint& expected_fp) {
    std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
    const bool was_running = is_running();
    if (was_running) {
        stop_locked();
    }
    struct RestartGuard {
        DiskKvCacheStore* self;
        bool              restart;
        ~RestartGuard() {
            if (restart) {
                self->start_locked();
            }
        }
    } restart_guard{this, was_running};

    engine::kv::KvCacheFingerprint base_expected_fp = expected_fp;
    base_expected_fp.lora_fingerprint = 0ull;

    {
        std::lock_guard<std::mutex> lk(index_mu_);
        expected_fp_ = base_expected_fp;
        index_.clear();
        used_bytes_                  = 0u;
        hits_total_                  = 0u;
        writes_bytes_total_          = 0u;
        pinned_writes_bytes_total_   = 0u;
        unpinned_writes_bytes_total_ = 0u;
        evictions_total_             = 0u;
        corrupt_skipped_total_       = 0u;
        incompatible_skipped_total_  = 0u;
    }

    if (!cfg_.enabled || cfg_.budget_bytes == 0u || cfg_.dir.empty()) {
        effective_budget_bytes_.store(0u, std::memory_order_release);
        return core::Status::Ok();
    }

    std::error_code ec;
    std::filesystem::create_directories(cfg_.dir, ec);
    if (ec) {
        effective_budget_bytes_.store(0u, std::memory_order_release);
        (void)core::log_diag_warn(
            "server",
            "disk-cache",
            "Failed to create disk KV cache directory; degrading gracefully without disk persistence (server continues serving)",
            "path=" + cfg_.dir.string() + " os_error=" + ec.message(),
            "Check directory permissions or pass --cache-disk-dir <writable_path> or --no-cache-disk.");
        return core::Status::Error(
            core::ErrorCode::IoError,
            "DiskKvCacheStore: failed creating cache directory " + cfg_.dir.string() + ": " + ec.message());
    }

    // Clamp configured disk budget to <= max_free_fraction (default 15%) of live free disk space!
    uint64_t budget = cfg_.budget_bytes;
    if (mem_probe_ != nullptr && cfg_.max_free_fraction > 0.0 && cfg_.max_free_fraction <= 1.0) {
        if (auto avail = mem_probe_->available_disk_bytes(cfg_.dir); avail.has_value()) {
            const uint64_t cap = static_cast<uint64_t>(
                std::floor(static_cast<double>(*avail) * cfg_.max_free_fraction));
            budget = std::min<uint64_t>(budget, cap);
        }
    }
    effective_budget_bytes_.store(budget, std::memory_order_release);

    // Scan existing *.valkv files (and clean up stale *.valkv.tmp files from previous crashes;
    // writer_thread_ is guaranteed stopped & joined above so zero in-flight temp files exist).
    std::vector<DiskEntry> scanned;
    uint64_t               corrupt_skipped      = 0u;
    uint64_t               incompatible_skipped = 0u;

    for (const auto& dent : std::filesystem::directory_iterator(cfg_.dir, ec)) {
        if (!dent.is_regular_file(ec)) {
            continue;
        }
        const auto p    = dent.path();
        const auto name = p.filename().string();
        if (name.size() > 10u && name.compare(name.size() - 10u, 10u, ".valkv.tmp") == 0) {
            std::filesystem::remove(p, ec);
            continue;
        }
        if (p.extension() != ".valkv") {
            continue;
        }

        auto ver = engine::kv::verify_valkv_file(p, nullptr);
        if (!ver.ok()) {
            ++corrupt_skipped;
            (void)core::log_diag_warn(
                "server",
                "disk-cache",
                "Skipping corrupt or unreadable .valkv cache file during startup scan; server continues serving",
                "path=" + p.string() + " reason=" + ver.status().to_string(),
                "Delete the corrupt .valkv file or clear --cache-disk-dir if warnings persist.");
            continue;
        }
        const auto& hdr = ver.value();
        if (base_expected_fp.is_valid() && !hdr.fingerprint.matches_base_layout(base_expected_fp)) {
            ++incompatible_skipped;
            continue;
        }
        const std::string key =
            engine::kv::KvPrefixSnapshot::compute_prefix_key_hex(hdr.fingerprint, hdr.tokens);

        DiskEntry de{};
        de.key_hex               = key;
        de.path                  = p;
        de.tokens                = hdr.tokens;
        de.lora_fingerprint      = hdr.fingerprint.lora_fingerprint;
        de.swa_start_logical_blk = hdr.swa_start_logical_blk;
        de.num_full_blocks       = hdr.num_full_blocks;
        de.num_swa_blocks        = hdr.num_swa_blocks;
        de.file_bytes            = static_cast<uint64_t>(hdr.header_bytes) + hdr.payload_bytes;
        de.last_access_s         = hdr.last_access_unix_s;
        de.pinned                = hdr.pinned;
        scanned.push_back(std::move(de));
    }

    if (incompatible_skipped > 0u) {
        (void)core::log_diag_info(
            "server",
            "disk-cache",
            "Skipped " + std::to_string(incompatible_skipped) +
                " .valkv file(s) from other model/KV configurations (retained on disk for reuse when switching back).",
            "dir=" + cfg_.dir.string() + " compatible=" + std::to_string(scanned.size()) +
                " incompatible=" + std::to_string(incompatible_skipped));
    }

    // Sort oldest -> newest so lru_tick preserves on-disk access recency across restarts!
    std::sort(scanned.begin(), scanned.end(), [](const DiskEntry& a, const DiskEntry& b) {
        return a.last_access_s < b.last_access_s;
    });

    {
        std::lock_guard<std::mutex> lk(index_mu_);
        corrupt_skipped_total_      += corrupt_skipped;
        incompatible_skipped_total_ += incompatible_skipped;
        for (auto& de : scanned) {
            de.lru_tick = ++tick_;
            auto it = index_.find(de.key_hex);
            if (it != index_.end()) {
                used_bytes_ -= it->second.file_bytes;
                it->second   = std::move(de);
                used_bytes_ += it->second.file_bytes;
            } else {
                used_bytes_ += de.file_bytes;
                index_.emplace(de.key_hex, std::move(de));
            }
        }
        enforce_budget_locked(/*allow_pinned=*/false);
    }

    return core::Status::Ok();
}

void DiskKvCacheStore::start_locked() {
    if (!enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (writer_running_) {
        return;
    }
    stop_requested_ = false;
    writer_running_ = true;
    writer_thread_  = std::thread([this]() { writer_loop(); });
}

void DiskKvCacheStore::start() {
    std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
    start_locked();
}

bool DiskKvCacheStore::flush(uint32_t timeout_ms) {
    std::unique_lock<std::mutex> lk(queue_mu_);
    if (!writer_running_) {
        return write_queue_.empty();
    }
    return drained_cv_.wait_for(
        lk,
        std::chrono::milliseconds(timeout_ms),
        [&]() { return write_queue_.empty() && !writing_active_; });
}

void DiskKvCacheStore::stop_locked() {
    {
        std::unique_lock<std::mutex> lk(queue_mu_);
        if (!writer_running_) {
            return;
        }
        // Flush pending writes cleanly within bounded timeout so recent conversations survive restarts!
        (void)drained_cv_.wait_for(
            lk,
            std::chrono::milliseconds(cfg_.flush_timeout_ms),
            [&]() { return write_queue_.empty() && !writing_active_; });
        stop_requested_ = true;
    }
    queue_cv_.notify_all();
    if (writer_thread_.joinable()) {
        writer_thread_.join();
    }
    std::lock_guard<std::mutex> lk(queue_mu_);
    writer_running_ = false;
}

void DiskKvCacheStore::stop() {
    std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
    stop_locked();
}

void DiskKvCacheStore::enqueue_write(engine::kv::KvPrefixSnapshot snap, bool pinned) {
    std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
    if (!enabled() || !snap.validate().ok()) {
        return;
    }
    const std::string key = snap.prefix_key_hex();

    std::optional<PendingWrite> sync_item;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        // Deduplicate if exact key is already queued (upgrading pinned flag if requested)
        for (auto& pending : write_queue_) {
            if (pending.key_hex == key) {
                pending.pinned = pending.pinned || pinned;
                return;
            }
        }

        if (!writer_running_) {
            sync_item = PendingWrite{key, std::move(snap), pinned};
        } else {
            // Bounded queue depth: never block decode, drop oldest unpinned pending write if full!
            const size_t qcap = std::max<size_t>(1u, cfg_.write_queue_max);
            if (write_queue_.size() >= qcap) {
                auto victim = std::find_if(
                    write_queue_.begin(), write_queue_.end(),
                    [](const PendingWrite& pw) { return !pw.pinned; });
                if (victim != write_queue_.end()) {
                    write_queue_.erase(victim);
                } else if (!pinned) {
                    return;
                } else {
                    write_queue_.pop_front();
                }
            }
            write_queue_.push_back(PendingWrite{key, std::move(snap), pinned});
        }
    }
    if (sync_item.has_value()) {
        persist_one(*sync_item);
        return;
    }
    queue_cv_.notify_one();
}

bool DiskKvCacheStore::set_pinned(const std::string& key_hex, bool pinned) {
    std::filesystem::path          existing_path;
    engine::kv::KvCacheFingerprint fp_copy{};
    bool                           changed = false;
    {
        std::lock_guard<std::mutex> lk(index_mu_);
        auto it = index_.find(key_hex);
        if (it == index_.end()) {
            return false;
        }
        changed                  = (it->second.pinned != pinned);
        it->second.pinned        = pinned;
        existing_path            = it->second.path;
        fp_copy                  = expected_fp_;
        fp_copy.lora_fingerprint = it->second.lora_fingerprint;
    }
    if (changed && !existing_path.empty()) {
        auto snap_res = engine::kv::read_valkv_file(existing_path, fp_or_null(fp_copy));
        if (snap_res.ok()) {
            enqueue_write(std::move(snap_res.value()), pinned);
        }
    }
    return true;
}

void DiskKvCacheStore::enforce_budget_locked(bool allow_pinned) {
    const uint64_t budget = effective_budget_bytes_.load(std::memory_order_acquire);
    while (used_bytes_ > budget) {
        auto     victim      = index_.end();
        uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
        for (auto it = index_.begin(); it != index_.end(); ++it) {
            if (!allow_pinned && it->second.pinned) {
                continue;
            }
            if (it->second.lru_tick < oldest_tick) {
                oldest_tick = it->second.lru_tick;
                victim      = it;
            }
        }
        if (victim == index_.end()) {
            break;
        }
        std::error_code ec;
        std::filesystem::remove(victim->second.path, ec);
        used_bytes_ -= victim->second.file_bytes;
        index_.erase(victim);
        ++evictions_total_;
    }
}

void DiskKvCacheStore::persist_one(const PendingWrite& item) {
    const int64_t now_s = now_epoch_s();
    auto blob_res = engine::kv::serialize_valkv(item.snapshot, item.pinned, now_s);
    if (!blob_res.ok()) {
        return;
    }
    const auto&    blob      = blob_res.value();
    const uint64_t file_size = static_cast<uint64_t>(blob.size());
    const uint64_t budget    = effective_budget_bytes_.load(std::memory_order_acquire);
    const std::filesystem::path final_path = cfg_.dir / (item.key_hex + ".valkv");
    auto format_free_space = [&]() -> std::string {
        if (mem_probe_ != nullptr) {
            if (auto avail = mem_probe_->available_disk_bytes(cfg_.dir); avail.has_value()) {
                return std::to_string(*avail / (1024ull * 1024ull)) + " MiB";
            }
        }
        return "unknown";
    };
    if (file_size > budget) {
        (void)core::log_diag_warn(
            "server",
            "disk-cache",
            "Skipping .valkv write exceeding disk cache budget or free-space cap; degrading gracefully (server continues serving)",
            "path=" + final_path.string() + " snapshot_bytes=" + std::to_string(file_size) +
                " budget_bytes=" + std::to_string(budget) + " free_disk=" + format_free_space(),
            "Free disk space, raise --cache-disk <MiB>, or disable disk caching with --no-cache-disk.");
        return;
    }

    if (auto st = atomic_write_bytes(final_path, blob); !st.ok()) {
        (void)core::log_diag_warn(
            "server",
            "disk-cache",
            "Disk KV cache write failed; degrading gracefully without persisting snapshot (server continues serving)",
            "path=" + final_path.string() + " os_error=" + st.to_string() +
                " snapshot_bytes=" + std::to_string(file_size) + " free_disk=" + format_free_space(),
            "Free disk space, verify write permissions on --cache-disk-dir, or disable with --no-cache-disk.");
        return;
    }

    std::lock_guard<std::mutex> lk(index_mu_);
    writes_bytes_total_ += file_size;
    if (item.pinned) {
        pinned_writes_bytes_total_ += file_size;
    } else {
        unpinned_writes_bytes_total_ += file_size;
    }
    DiskEntry de{};
    de.key_hex               = item.key_hex;
    de.path                  = final_path;
    de.tokens                = item.snapshot.tokens;
    de.lora_fingerprint      = item.snapshot.fingerprint.lora_fingerprint;
    de.swa_start_logical_blk = item.snapshot.swa_start_logical_blk;
    de.num_full_blocks       = item.snapshot.num_full_blocks;
    de.num_swa_blocks        = item.snapshot.num_swa_blocks;
    de.file_bytes            = file_size;
    de.last_access_s         = now_s;
    de.lru_tick              = ++tick_;
    de.pinned                = item.pinned;

    if (auto it = index_.find(item.key_hex); it != index_.end()) {
        used_bytes_ -= it->second.file_bytes;
        it->second   = std::move(de);
        used_bytes_ += file_size;
    } else {
        used_bytes_ += file_size;
        index_.emplace(item.key_hex, std::move(de));
    }

    enforce_budget_locked(/*allow_pinned=*/false);
    if (item.pinned && used_bytes_ > effective_budget_bytes_.load(std::memory_order_acquire)) {
        enforce_budget_locked(/*allow_pinned=*/true);
    }
}

void DiskKvCacheStore::writer_loop() {
    while (true) {
        PendingWrite item{};
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [&]() { return stop_requested_ || !write_queue_.empty(); });
            if (write_queue_.empty()) {
                break;
            }
            item = std::move(write_queue_.front());
            write_queue_.pop_front();
            writing_active_   = true;
            active_write_key_ = item.key_hex;
        }

        persist_one(item);

        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            writing_active_ = false;
            active_write_key_.clear();
            if (write_queue_.empty()) {
                drained_cv_.notify_all();
            }
        }
    }
}

std::optional<RestoredPrefix> DiskKvCacheStore::lookup_and_load(
    std::span<const int32_t> query_tokens,
    uint32_t min_usable_tokens,
    uint64_t lora_fingerprint) {
    if (!enabled()) {
        return std::nullopt;
    }

    struct Candidate {
        std::string           key_hex;
        std::filesystem::path path;
        uint32_t              usable = 0u;
        bool                  pinned = false;
        uint64_t              lru    = 0u;
    };

    std::vector<Candidate>         cands;
    engine::kv::KvCacheFingerprint fp_copy{};
    {
        std::lock_guard<std::mutex> lk(index_mu_);
        fp_copy                  = expected_fp_;
        fp_copy.lora_fingerprint = lora_fingerprint;
        for (const auto& [key, entry] : index_) {
            if (entry.lora_fingerprint != lora_fingerprint) {
                continue;
            }
            const uint32_t usable = compute_usable_prefix_tokens(
                query_tokens,
                entry.tokens,
                fp_copy.swa_window,
                entry.swa_start_logical_blk,
                entry.num_swa_blocks);
            if (usable > min_usable_tokens) {
                cands.push_back(Candidate{key, entry.path, usable, entry.pinned, entry.lru_tick});
            }
        }
    }

    if (cands.empty()) {
        return std::nullopt;
    }

    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        if (a.usable != b.usable) return a.usable > b.usable;
        if (a.pinned != b.pinned) return a.pinned && !b.pinned;
        return a.lru > b.lru;
    });

    for (const auto& c : cands) {
        engine::kv::ValkvHeaderInfo hdr{};
        auto snap_res = engine::kv::read_valkv_file(
            c.path, fp_or_null(fp_copy), &hdr);
        if (!snap_res.ok()) {
            // File vanished or corrupted after startup scan: drop cleanly and try next candidate
            (void)core::log_diag_warn(
                "server",
                "disk-cache",
                "Corrupt or unreadable .valkv cache entry evicted on load; degrading gracefully to recompute (server continues serving)",
                "path=" + c.path.string() + " reason=" + snap_res.status().to_string(),
                "Corrupt entry was evicted automatically; check disk health or clear --cache-disk-dir if warnings persist.");
            std::lock_guard<std::mutex> lk(index_mu_);
            ++corrupt_skipped_total_;
            if (auto it = index_.find(c.key_hex); it != index_.end()) {
                used_bytes_ -= it->second.file_bytes;
                index_.erase(it);
            }
            continue;
        }

        {
            std::lock_guard<std::mutex> lk(index_mu_);
            ++hits_total_;
            if (auto it = index_.find(c.key_hex); it != index_.end()) {
                it->second.lru_tick      = ++tick_;
                it->second.last_access_s = now_epoch_s();
            }
        }

        RestoredPrefix out{};
        out.snapshot      = std::move(snap_res.value());
        out.usable_tokens = c.usable;
        out.pinned        = hdr.pinned || c.pinned;
        out.from_disk     = true;
        return out;
    }

    return std::nullopt;
}

core::Result<engine::kv::KvPrefixSnapshot> DiskKvCacheStore::load_by_key(
    const std::string& key_hex,
    bool* out_pinned) {
    if (!enabled()) {
        return core::Status::Error(core::ErrorCode::NotFound, "DiskKvCacheStore disabled");
    }
    std::filesystem::path          target_path;
    engine::kv::KvCacheFingerprint fp_copy{};
    bool                           idx_pinned = false;
    {
        std::lock_guard<std::mutex> lk(index_mu_);
        auto it = index_.find(key_hex);
        if (it == index_.end()) {
            return core::Status::Error(core::ErrorCode::NotFound, "disk key not found: " + key_hex);
        }
        target_path              = it->second.path;
        idx_pinned               = it->second.pinned;
        fp_copy                  = expected_fp_;
        fp_copy.lora_fingerprint = it->second.lora_fingerprint;
    }

    engine::kv::ValkvHeaderInfo hdr{};
    auto res = engine::kv::read_valkv_file(
        target_path, fp_or_null(fp_copy), &hdr);
    if (!res.ok()) {
        (void)core::log_diag_warn(
            "server",
            "disk-cache",
            "Corrupt or unreadable pinned .valkv cache file evicted; degrading gracefully (server continues serving)",
            "path=" + target_path.string() + " reason=" + res.status().to_string(),
            "Corrupt entry was evicted automatically; server will rebuild it on next prompt promotion.");
        std::lock_guard<std::mutex> lk(index_mu_);
        ++corrupt_skipped_total_;
        if (auto it = index_.find(key_hex); it != index_.end()) {
            used_bytes_ -= it->second.file_bytes;
            index_.erase(it);
        }
        return res.status();
    }

    {
        std::lock_guard<std::mutex> lk(index_mu_);
        if (auto it = index_.find(key_hex); it != index_.end()) {
            it->second.lru_tick      = ++tick_;
            it->second.last_access_s = now_epoch_s();
        }
    }
    if (out_pinned != nullptr) {
        *out_pinned = hdr.pinned || idx_pinned;
    }
    return res;
}

bool DiskKvCacheStore::has_key(const std::string& key_hex) const {
    {
        std::lock_guard<std::mutex> lk(index_mu_);
        if (index_.find(key_hex) != index_.end()) {
            return true;
        }
    }
    std::lock_guard<std::mutex> qlk(queue_mu_);
    if (writing_active_ && active_write_key_ == key_hex) {
        return true;
    }
    for (const auto& pw : write_queue_) {
        if (pw.key_hex == key_hex) {
            return true;
        }
    }
    return false;
}

bool DiskKvCacheStore::is_key_pinned(const std::string& key_hex) const {
    {
        std::lock_guard<std::mutex> lk(index_mu_);
        if (const auto it = index_.find(key_hex); it != index_.end()) {
            return it->second.pinned;
        }
    }
    std::lock_guard<std::mutex> qlk(queue_mu_);
    for (const auto& pw : write_queue_) {
        if (pw.key_hex == key_hex && pw.pinned) {
            return true;
        }
    }
    return false;
}

uint64_t DiskKvCacheStore::used_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(index_mu_);
    return used_bytes_;
}

uint64_t DiskKvCacheStore::entry_count() const noexcept {
    std::lock_guard<std::mutex> lk(index_mu_);
    return static_cast<uint64_t>(index_.size());
}

uint64_t DiskKvCacheStore::hits_total() const noexcept {
    std::lock_guard<std::mutex> lk(index_mu_);
    return hits_total_;
}

uint64_t DiskKvCacheStore::writes_bytes_total() const noexcept {
    std::lock_guard<std::mutex> lk(index_mu_);
    return writes_bytes_total_;
}

uint64_t DiskKvCacheStore::pinned_writes_bytes_total() const noexcept {
    std::lock_guard<std::mutex> lk(index_mu_);
    return pinned_writes_bytes_total_;
}

uint64_t DiskKvCacheStore::unpinned_writes_bytes_total() const noexcept {
    std::lock_guard<std::mutex> lk(index_mu_);
    return unpinned_writes_bytes_total_;
}

uint64_t DiskKvCacheStore::evictions_total() const noexcept {
    std::lock_guard<std::mutex> lk(index_mu_);
    return evictions_total_;
}

uint64_t DiskKvCacheStore::corrupt_skipped_total() const noexcept {
    std::lock_guard<std::mutex> lk(index_mu_);
    return corrupt_skipped_total_;
}

uint64_t DiskKvCacheStore::incompatible_skipped_total() const noexcept {
    std::lock_guard<std::mutex> lk(index_mu_);
    return incompatible_skipped_total_;
}

// ---------------------------------------------------------------------------
// SystemPromptLearner (<data_dir>/learned-prefixes.json)
// ---------------------------------------------------------------------------
SystemPromptLearner::SystemPromptLearner(
    PromptLearnerConfig cfg,
    const core::IClock* clock)
    : cfg_(std::move(cfg)),
      clock_(clock) {
    constexpr uint32_t kBs = engine::kernels::kKvBlockSize;
    cfg_.min_tokens           = (std::max<uint32_t>(cfg_.min_tokens, kBs) / kBs) * kBs;
    cfg_.min_hits             = std::max<uint32_t>(cfg_.min_hits, 1u);
    cfg_.max_pinned           = std::max<uint32_t>(cfg_.max_pinned, 1u);
    cfg_.history_cap          = std::max<size_t>(cfg_.history_cap, 1u);
    cfg_.max_lora_namespaces  = std::max<size_t>(cfg_.max_lora_namespaces, 1u);
    cfg_.max_unpinned_records = std::max<size_t>(cfg_.max_unpinned_records, 1u);
}

SystemPromptLearner::~SystemPromptLearner() {
    (void)flush_if_dirty();
}

int64_t SystemPromptLearner::now_epoch_s() const {
    return epoch_sec_from_clock(clock_);
}

core::Status SystemPromptLearner::load(const engine::kv::KvCacheFingerprint& fp) {
    std::lock_guard<std::mutex> lk(mu_);
    fp_                  = fp;
    fp_.lora_fingerprint = 0ull;
    fp_hash_             = fp_.is_valid() ? fp_.fingerprint_hash() : std::string{};
    records_.clear();
    other_records_.clear();
    recent_prompts_by_lora_.clear();
    observe_tick_ = 0u;
    dirty_       = false;
    last_save_s_ = now_epoch_s();

    if (!cfg_.enabled || cfg_.store_path.empty()) {
        return core::Status::Ok();
    }

    std::error_code ec;
    if (!std::filesystem::exists(cfg_.store_path, ec)) {
        return core::Status::Ok();
    }

    core::RealFileSystem fs;
    auto raw = fs.read_all(cfg_.store_path);
    if (!raw.ok()) {
        return core::Status::Ok(); // Non-fatal on missing/unreadable file
    }

    const std::string_view sv(reinterpret_cast<const char*>(raw.value().data()), raw.value().size());
    auto j = nlohmann::json::parse(sv.begin(), sv.end(), nullptr, false);
    if (j.is_discarded() || !j.is_object() || !j.contains("prefixes") || !j["prefixes"].is_array()) {
        (void)core::log_diag_warn(
            "server",
            "disk-cache",
            "Ignoring malformed learned-prefixes.json; degrading gracefully with empty table (server continues serving)",
            "path=" + cfg_.store_path.string(),
            "Delete or repair learned-prefixes.json, or pass --no-prompt-learn to disable prefix learning.");
        return core::Status::Ok();
    }

    for (const auto& item : j["prefixes"]) {
        if (!item.is_object()) {
            continue;
        }
        LearnedPrefixRecord rec{};
        rec.prefix_key_hex    = item.value("prefix_hash", std::string{});
        rec.model_fingerprint = item.value("model_fingerprint", std::string{});
        rec.fingerprint_hash  = item.value("fingerprint_hash", std::string{});
        rec.lora_fingerprint  = item.value("lora_fingerprint", uint64_t{0ull});
        rec.token_count       = item.value("token_count", uint32_t{0u});
        rec.hit_count         = item.value("hit_count", uint32_t{0u});
        rec.last_seen_s       = item.value("last_seen_s", int64_t{0});
        rec.pinned            = item.value("pinned", false);
        if (item.contains("tokens") && item["tokens"].is_array()) {
            rec.tokens.reserve(item["tokens"].size());
            for (const auto& t : item["tokens"]) {
                if (t.is_number_integer()) {
                    rec.tokens.push_back(t.get<int32_t>());
                }
            }
        }
        if (rec.prefix_key_hex.empty() || rec.tokens.empty() ||
            rec.tokens.size() != rec.token_count ||
            (rec.token_count % engine::kernels::kKvBlockSize) != 0u) {
            continue;
        }

        std::string expected_rec_fp_hash;
        if (!fp_hash_.empty()) {
            if (rec.lora_fingerprint == 0ull) {
                expected_rec_fp_hash = fp_hash_;
            } else {
                engine::kv::KvCacheFingerprint fp_lora = fp_;
                fp_lora.lora_fingerprint               = rec.lora_fingerprint;
                expected_rec_fp_hash                   = fp_lora.fingerprint_hash();
            }
        }
        if (!expected_rec_fp_hash.empty() && rec.fingerprint_hash == expected_rec_fp_hash) {
            records_.emplace(rec.prefix_key_hex, std::move(rec));
        } else {
            other_records_.push_back(std::move(rec));
        }
    }
    if (enforce_max_unpinned_locked("")) {
        dirty_ = true;
    }
    return core::Status::Ok();
}

void SystemPromptLearner::enforce_max_pinned_locked(
    const std::string& protect_key,
    std::vector<std::pair<std::string, std::vector<int32_t>>>& out_unpinned,
    std::vector<uint64_t>& out_unpinned_lora_fps) {
    while (true) {
        uint32_t pinned_now = 0u;
        LearnedPrefixRecord* oldest = nullptr;
        for (auto& [k, rec] : records_) {
            if (!rec.pinned) {
                continue;
            }
            ++pinned_now;
            if (k != protect_key && (oldest == nullptr || rec.last_seen_s < oldest->last_seen_s)) {
                oldest = &rec;
            }
        }
        if (pinned_now <= cfg_.max_pinned || oldest == nullptr) {
            break;
        }
        oldest->pinned = false;
        out_unpinned.emplace_back(oldest->prefix_key_hex, oldest->tokens);
        out_unpinned_lora_fps.push_back(oldest->lora_fingerprint);
    }
    (void)enforce_max_unpinned_locked(protect_key);
}

void SystemPromptLearner::enforce_max_lora_namespaces_locked(uint64_t protect_lora_fp) {
    while (recent_prompts_by_lora_.size() > cfg_.max_lora_namespaces) {
        auto victim = recent_prompts_by_lora_.end();
        for (auto it = recent_prompts_by_lora_.begin(); it != recent_prompts_by_lora_.end(); ++it) {
            if (it->first == protect_lora_fp || it->first == 0ull) {
                continue;
            }
            if (victim == recent_prompts_by_lora_.end() ||
                it->second.last_tick < victim->second.last_tick) {
                victim = it;
            }
        }
        if (victim == recent_prompts_by_lora_.end()) {
            // Fallback only if max_lora_namespaces==1 and both base (0) and a non-base namespace exist
            for (auto it = recent_prompts_by_lora_.begin(); it != recent_prompts_by_lora_.end(); ++it) {
                if (it->first == protect_lora_fp) {
                    continue;
                }
                if (victim == recent_prompts_by_lora_.end() ||
                    it->second.last_tick < victim->second.last_tick) {
                    victim = it;
                }
            }
        }
        if (victim == recent_prompts_by_lora_.end()) {
            break;
        }
        recent_prompts_by_lora_.erase(victim);
    }
}

bool SystemPromptLearner::enforce_max_unpinned_locked(const std::string& protect_key) {
    bool evicted_any = false;
    while (true) {
        size_t unpinned_now = 0u;
        auto victim = records_.end();
        for (auto it = records_.begin(); it != records_.end(); ++it) {
            if (it->second.pinned) {
                continue;
            }
            ++unpinned_now;
            if (it->first == protect_key) {
                continue;
            }
            if (victim == records_.end() ||
                it->second.hit_count < victim->second.hit_count ||
                (it->second.hit_count == victim->second.hit_count &&
                 it->second.last_seen_s < victim->second.last_seen_s) ||
                (it->second.hit_count == victim->second.hit_count &&
                 it->second.last_seen_s == victim->second.last_seen_s &&
                 it->first < victim->first)) {
                victim = it;
            }
        }
        if (unpinned_now <= cfg_.max_unpinned_records || victim == records_.end()) {
            break;
        }
        records_.erase(victim);
        evicted_any = true;
    }
    return evicted_any;
}

PromptLearnDecision SystemPromptLearner::observe_prompt(
    std::span<const int32_t> prompt_tokens,
    bool explicit_ephemeral_hint,
    uint64_t lora_fingerprint) {
    PromptLearnDecision dec{};
    if (!cfg_.enabled || !fp_.is_valid()) {
        return dec;
    }

    constexpr uint32_t kBs = engine::kernels::kKvBlockSize;
    const uint32_t aligned_len = static_cast<uint32_t>((prompt_tokens.size() / kBs) * kBs);
    if (aligned_len < cfg_.min_tokens) {
        return dec;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const int64_t now_s = now_epoch_s();

    engine::kv::KvCacheFingerprint fp_eff = fp_;
    fp_eff.lora_fingerprint               = lora_fingerprint;
    const std::string eff_fp_hash         = (lora_fingerprint == 0ull) ? fp_hash_ : fp_eff.fingerprint_hash();

    // 1. Check longest existing tracked record matching a prefix of `prompt_tokens` within this LoRA namespace
    LearnedPrefixRecord* best_match = nullptr;
    for (auto& [k, rec] : records_) {
        (void)k;
        if (rec.lora_fingerprint != lora_fingerprint) {
            continue;
        }
        if (rec.token_count <= aligned_len &&
            std::memcmp(rec.tokens.data(), prompt_tokens.data(), static_cast<size_t>(rec.token_count) * sizeof(int32_t)) == 0) {
            if (best_match == nullptr || rec.token_count > best_match->token_count) {
                best_match = &rec;
            }
        }
    }

    bool structural_change = false;
    auto maybe_promote = [&](LearnedPrefixRecord& rec) {
        if (rec.hit_count >= cfg_.min_hits) {
            rec.pinned                = true;
            dec.should_promote_pin    = true;
            dec.promote_prefix_tokens = rec.token_count;
            dec.prefix_key_hex        = rec.prefix_key_hex;
            enforce_max_pinned_locked(
                rec.prefix_key_hex, dec.unpinned_evictions, dec.unpinned_eviction_lora_fingerprints);
            structural_change         = true;
        }
    };

    auto insert_new_candidate = [&](uint32_t tok_len, uint32_t init_hits) {
        const auto        pspan = prompt_tokens.subspan(0u, tok_len);
        const std::string key   = engine::kv::KvPrefixSnapshot::compute_prefix_key_hex(fp_eff, pspan);
        LearnedPrefixRecord rec{};
        rec.prefix_key_hex    = key;
        rec.model_fingerprint = fp_.model_fingerprint;
        rec.fingerprint_hash  = eff_fp_hash;
        rec.lora_fingerprint  = lora_fingerprint;
        rec.tokens.assign(pspan.begin(), pspan.end());
        rec.token_count       = tok_len;
        rec.hit_count         = init_hits;
        rec.last_seen_s       = now_s;
        auto [it, _]          = records_.emplace(key, std::move(rec));
        structural_change     = true;
        maybe_promote(it->second);
        (void)enforce_max_unpinned_locked(key);
    };

    auto& lora_bucket      = recent_prompts_by_lora_[lora_fingerprint];
    lora_bucket.last_tick  = ++observe_tick_;
    enforce_max_lora_namespaces_locked(lora_fingerprint);
    auto& recent_prompts   = lora_bucket.prompts;
    if (best_match != nullptr) {
        ++best_match->hit_count;
        best_match->last_seen_s = now_s;
        if (best_match->pinned) {
            dec.matched_pinned_prefix = true;
            dec.promote_prefix_tokens = best_match->token_count;
            dec.prefix_key_hex        = best_match->prefix_key_hex;
            ++hits_total_;
        } else {
            maybe_promote(*best_match);
        }
    } else {
        // 2. Discover shared prefix via exact LCP against recent prompts in the same LoRA namespace
        uint32_t best_lcp_aligned = 0u;
        for (const auto& prev : recent_prompts) {
            const size_t   lcp = common_prefix_len(prompt_tokens, prev);
            const uint32_t blk = static_cast<uint32_t>((lcp / kBs) * kBs);
            if (blk > best_lcp_aligned) {
                best_lcp_aligned = blk;
            }
        }

        if (best_lcp_aligned >= cfg_.min_tokens) {
            insert_new_candidate(best_lcp_aligned, /*init_hits=*/2u);
        } else if (explicit_ephemeral_hint) {
            // Explicit Anthropic cache_control: ephemeral hint seeds tracking immediately on hit #1
            insert_new_candidate(aligned_len, /*init_hits=*/1u);
        }
    }

    // Record current prompt in bounded recent history ring
    std::vector<int32_t> aligned_copy(
        prompt_tokens.begin(), prompt_tokens.begin() + static_cast<std::ptrdiff_t>(aligned_len));
    recent_prompts.push_back(std::move(aligned_copy));
    while (recent_prompts.size() > cfg_.history_cap) {
        recent_prompts.pop_front();
    }

    // Defer disk persistence out of TTFT critical path! Mark dirty immediately on structural
    // changes (new candidate / promotion / eviction), or at most once every 60s for hit ticks.
    if (structural_change ||
        (best_match != nullptr && (now_s - last_save_s_) >= kHitSaveThrottleSec)) {
        dirty_ = true;
    }
    return dec;
}

std::vector<LearnedPrefixRecord> SystemPromptLearner::pinned_records_for_current_model() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<LearnedPrefixRecord> out;
    for (const auto& [k, rec] : records_) {
        (void)k;
        if (rec.pinned) {
            out.push_back(rec);
        }
    }
    std::sort(out.begin(), out.end(), [](const LearnedPrefixRecord& a, const LearnedPrefixRecord& b) {
        return a.last_seen_s > b.last_seen_s;
    });
    return out;
}

core::Status SystemPromptLearner::save_locked() const {
    if (cfg_.store_path.empty()) {
        return core::Status::Ok();
    }
    nlohmann::json arr = nlohmann::json::array();
    auto push_rec = [&](const LearnedPrefixRecord& rec) {
        nlohmann::json item{
            {"prefix_hash",       rec.prefix_key_hex},
            {"model_fingerprint", rec.model_fingerprint},
            {"fingerprint_hash",  rec.fingerprint_hash},
            {"token_count",       rec.token_count},
            {"hit_count",         rec.hit_count},
            {"last_seen_s",       rec.last_seen_s},
            {"pinned",            rec.pinned},
            {"tokens",            rec.tokens},
        };
        if (rec.lora_fingerprint != 0ull) {
            item["lora_fingerprint"] = rec.lora_fingerprint;
        }
        arr.push_back(std::move(item));
    };
    for (const auto& rec : other_records_) {
        push_rec(rec);
    }
    for (const auto& [k, rec] : records_) {
        (void)k;
        push_rec(rec);
    }

    nlohmann::json root{
        {"version",  1},
        {"prefixes", std::move(arr)},
    };
    const std::string text = root.dump();
    auto st = atomic_write_bytes(
        cfg_.store_path,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()));
    if (st.ok()) {
        dirty_       = false;
        last_save_s_ = now_epoch_s();
    } else {
        (void)core::log_diag_warn(
            "server",
            "disk-cache",
            "Failed writing learned-prefixes.json; degrading gracefully (server continues serving)",
            "path=" + cfg_.store_path.string() + " os_error=" + st.to_string(),
            "Check disk space and write permissions on the data directory, or pass --no-prompt-learn.");
    }
    return st;
}

core::Status SystemPromptLearner::save() const {
    std::lock_guard<std::mutex> lk(mu_);
    return save_locked();
}

core::Status SystemPromptLearner::flush_if_dirty() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!dirty_ || cfg_.store_path.empty()) {
        return core::Status::Ok();
    }
    return save_locked();
}

bool SystemPromptLearner::is_dirty() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return dirty_;
}

uint64_t SystemPromptLearner::pinned_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t n = 0u;
    for (const auto& [k, rec] : records_) {
        (void)k;
        if (rec.pinned) {
            ++n;
        }
    }
    return n;
}

uint64_t SystemPromptLearner::hits_total() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return hits_total_;
}

uint64_t SystemPromptLearner::tracked_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<uint64_t>(records_.size());
}

size_t SystemPromptLearner::lora_namespace_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return recent_prompts_by_lora_.size();
}

size_t SystemPromptLearner::unpinned_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0u;
    for (const auto& [k, rec] : records_) {
        (void)k;
        if (!rec.pinned) {
            ++n;
        }
    }
    return n;
}

// ---------------------------------------------------------------------------
// ConversationCacheManager
// ---------------------------------------------------------------------------
ConversationCacheManager::ConversationCacheManager(
    ConversationCacheConfig cfg,
    const core::IClock* clock,
    const IHostMemoryProbe* mem_probe)
    : cfg_(std::move(cfg)),
      mem_probe_(mem_probe != nullptr ? mem_probe : &default_mem_probe_),
      ram_pool_(cfg_.ram_budget_bytes, cfg_.ram_oom_margin_bytes, mem_probe_),
      disk_store_(
          DiskKvCacheConfig{
              cfg_.disk_enabled,
              cfg_.disk_budget_bytes,
              cfg_.disk_max_free_fraction,
              cfg_.disk_dir,
              cfg_.disk_write_queue_max,
              cfg_.disk_flush_timeout_ms,
          },
          clock,
          mem_probe_),
      learner_(
          PromptLearnerConfig{
              cfg_.prompt_learn_enabled,
              cfg_.learned_prefixes_path,
              cfg_.prompt_learn_min_tokens,
              cfg_.prompt_learn_min_hits,
              cfg_.prompt_learn_max_pinned,
              cfg_.prompt_learn_history_cap,
              cfg_.prompt_learn_max_lora_namespaces,
              cfg_.prompt_learn_max_unpinned_records,
          },
          clock) {}

ConversationCacheManager::~ConversationCacheManager() {
    stop();
}

core::Status ConversationCacheManager::initialize(const engine::kv::KvCacheFingerprint& fp) {
    ram_pool_.clear();
    prewarmed_count_.store(0u, std::memory_order_release);
    fp_                  = fp;
    fp_.lora_fingerprint = 0ull;
    if (auto st = disk_store_.initialize(fp_); !st.ok()) {
        initialized_ = false;
        return st;
    }
    (void)learner_.load(fp_);
    initialized_ = true;
    return core::Status::Ok();
}

void ConversationCacheManager::detach_model() {
    (void)flush_to_disk(cfg_.disk_flush_timeout_ms);
    ram_pool_.clear();
    prewarmed_count_.store(0u, std::memory_order_release);
    fp_          = {};
    initialized_ = false;
}

void ConversationCacheManager::start() {
    disk_store_.start();
}

void ConversationCacheManager::stop() {
    if (initialized_) {
        (void)flush_to_disk(cfg_.disk_flush_timeout_ms);
    } else {
        (void)learner_.flush_if_dirty();
    }
    disk_store_.stop();
}

bool ConversationCacheManager::flush_disk(uint32_t timeout_ms) {
    (void)learner_.flush_if_dirty();
    return disk_store_.flush(timeout_ms);
}

bool ConversationCacheManager::flush_to_disk(uint32_t timeout_ms) {
    (void)learner_.flush_if_dirty();
    if (!initialized_ || !disk_store_.enabled()) {
        return true;
    }
    if (cfg_.ram_budget_bytes > 0u) {
        auto ram_entries        = ram_pool_.export_entries_newest_first();
        const uint64_t budget_b = disk_store_.budget_bytes();
        uint64_t enqueued_b     = 0u;
        for (auto& [snap, is_pinned] : ram_entries) {
            const std::string key = snap.prefix_key_hex();
            if (disk_store_.has_key(key)) {
                continue;
            }
            const uint64_t sz = snap.approx_memory_bytes();
            if (budget_b > 0u && !is_pinned && enqueued_b + sz > budget_b) {
                continue;
            }
            disk_store_.enqueue_write(std::move(snap), is_pinned);
            enqueued_b += sz;
        }
    }
    return disk_store_.flush(timeout_ms);
}

void ConversationCacheManager::flush_learned_prefixes() {
    (void)learner_.flush_if_dirty();
}

uint32_t ConversationCacheManager::prewarm_learned_prefixes(engine::IModelRunner& runner) {
    if (!initialized_ || !cfg_.prompt_learn_enabled) {
        return 0u;
    }
    const auto pinned = learner_.pinned_records_for_current_model();
    const uint64_t orig_lora_fp = runner.active_lora_fingerprint();
    uint32_t warmed = 0u;
    for (const auto& rec : pinned) {
        bool disk_pinned = false;
        auto snap_res    = disk_store_.load_by_key(rec.prefix_key_hex, &disk_pinned);
        if (!snap_res.ok()) {
            continue;
        }
        auto snap = std::move(snap_res.value());
        runner.set_active_lora_fingerprint(snap.fingerprint.lora_fingerprint);
        auto imp  = runner.import_prefix_kv(snap, /*pin_in_radix=*/true);
        if (!imp.ok()) {
            continue;
        }
        if (cfg_.ram_budget_bytes > 0u) {
            (void)ram_pool_.put(std::move(snap), /*pinned=*/true);
        }
        ++warmed;
    }
    runner.set_active_lora_fingerprint(orig_lora_fp);
    prewarmed_count_.store(warmed, std::memory_order_release);
    return warmed;
}

std::optional<RestoredPrefix> ConversationCacheManager::lookup_best_prefix(
    std::span<const int32_t> query_tokens,
    uint32_t min_usable_tokens,
    uint64_t lora_fingerprint) {
    if (!initialized_) {
        return std::nullopt;
    }
    std::optional<RestoredPrefix> best;
    if (cfg_.ram_budget_bytes > 0u) {
        best = ram_pool_.lookup_best(query_tokens, min_usable_tokens, fp_.swa_window, lora_fingerprint);
    }

    const uint32_t floor_tokens = best.has_value() ? best->usable_tokens : min_usable_tokens;
    if (disk_store_.enabled()) {
        if (auto disk_hit = disk_store_.lookup_and_load(query_tokens, floor_tokens, lora_fingerprint);
            disk_hit.has_value()) {
            if (cfg_.ram_budget_bytes > 0u) {
                (void)ram_pool_.put(disk_hit->snapshot, disk_hit->pinned);
            }
            best = std::move(disk_hit);
        }
    }
    return best;
}

void ConversationCacheManager::park_snapshot(engine::kv::KvPrefixSnapshot snap, bool pinned) {
    if (!initialized_ || !snap.validate().ok()) {
        return;
    }
    if (cfg_.ram_budget_bytes > 0u) {
        std::vector<engine::kv::KvPrefixSnapshot> evicted;
        if (pinned) {
            const std::string key       = snap.prefix_key_hex();
            const bool        need_disk = disk_store_.enabled() && !disk_store_.has_key(key);
            engine::kv::KvPrefixSnapshot disk_copy;
            if (need_disk) {
                disk_copy = snap;
            }
            (void)ram_pool_.put(std::move(snap), /*pinned=*/true, &evicted);
            if (need_disk) {
                disk_store_.enqueue_write(std::move(disk_copy), /*pinned=*/true);
            }
        } else {
            // Unpinned active conversation turn: keep in RAM only (replacing superseded
            // same-conversation ancestors in-place); spill to Disk ONLY on genuine RAM eviction!
            (void)ram_pool_.put(std::move(snap), /*pinned=*/false, &evicted);
        }
        if (disk_store_.enabled()) {
            for (auto& ev : evicted) {
                if (!disk_store_.has_key(ev.prefix_key_hex())) {
                    disk_store_.enqueue_write(std::move(ev), /*pinned=*/false);
                }
            }
        }
    } else if (disk_store_.enabled()) {
        if (!disk_store_.has_key(snap.prefix_key_hex())) {
            disk_store_.enqueue_write(std::move(snap), pinned);
        }
    }
}

bool ConversationCacheManager::has_exact_prefix(
    std::span<const int32_t> block_aligned_tokens,
    uint64_t lora_fingerprint) const {
    if (!initialized_ || !fp_.is_valid() || block_aligned_tokens.empty()) {
        return false;
    }
    engine::kv::KvCacheFingerprint fp_eff = fp_;
    fp_eff.lora_fingerprint               = lora_fingerprint;
    const std::string key = engine::kv::KvPrefixSnapshot::compute_prefix_key_hex(fp_eff, block_aligned_tokens);
    const bool in_ram  = (cfg_.ram_budget_bytes > 0u) && ram_pool_.has_key(key);
    const bool in_disk = disk_store_.enabled() && disk_store_.has_key(key);
    return in_ram || in_disk;
}

bool ConversationCacheManager::has_pinned_prefix(
    std::span<const int32_t> block_aligned_tokens,
    uint64_t lora_fingerprint) const {
    if (!initialized_ || !fp_.is_valid() || block_aligned_tokens.empty()) {
        return false;
    }
    engine::kv::KvCacheFingerprint fp_eff = fp_;
    fp_eff.lora_fingerprint               = lora_fingerprint;
    const std::string key = engine::kv::KvPrefixSnapshot::compute_prefix_key_hex(fp_eff, block_aligned_tokens);
    const bool in_ram  = (cfg_.ram_budget_bytes > 0u) && ram_pool_.is_key_pinned(key);
    const bool in_disk = disk_store_.enabled() && disk_store_.is_key_pinned(key);
    return in_ram || in_disk;
}

PromptLearnDecision ConversationCacheManager::observe_prompt(
    std::span<const int32_t> prompt_tokens,
    bool explicit_ephemeral_hint,
    uint64_t lora_fingerprint) {
    if (!initialized_ || !cfg_.prompt_learn_enabled) {
        return PromptLearnDecision{};
    }
    return learner_.observe_prompt(prompt_tokens, explicit_ephemeral_hint, lora_fingerprint);
}

void ConversationCacheManager::unpin_prefix_key(const std::string& key_hex) {
    (void)ram_pool_.set_pinned(key_hex, false);
    (void)disk_store_.set_pinned(key_hex, false);
}

ConversationCacheStats ConversationCacheManager::stats() const {
    ConversationCacheStats s{};
    s.ram_used_bytes             = ram_pool_.used_bytes();
    s.ram_budget_bytes           = ram_pool_.budget_bytes();
    s.ram_entries                = ram_pool_.entry_count();
    s.ram_hits_total             = ram_pool_.hits_total();
    s.ram_evictions_total        = ram_pool_.evictions_total();
    s.ram_oom_rejections_total   = ram_pool_.oom_rejections_total();

    s.disk_used_bytes                  = disk_store_.used_bytes();
    s.disk_budget_bytes                = disk_store_.budget_bytes();
    s.disk_entries                     = disk_store_.entry_count();
    s.disk_hits_total                  = disk_store_.hits_total();
    s.disk_writes_bytes_total          = disk_store_.writes_bytes_total();
    s.disk_pinned_writes_bytes_total   = disk_store_.pinned_writes_bytes_total();
    s.disk_unpinned_writes_bytes_total = disk_store_.unpinned_writes_bytes_total();
    s.disk_evictions_total             = disk_store_.evictions_total();
    s.disk_corrupt_skipped_total       = disk_store_.corrupt_skipped_total();
    s.disk_incompatible_skipped_total  = disk_store_.incompatible_skipped_total();

    s.learned_prefixes_pinned    = learner_.pinned_count();
    s.learned_prefixes_prewarmed = prewarmed_count_.load(std::memory_order_acquire);
    s.learned_prefix_hits_total  = learner_.hits_total();
    return s;
}

} // namespace valinor::server
