#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/kv/kv_snapshot.hpp"
#include "valinor/engine/model_runner.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Injectable Host RAM & Disk Space Probe (Zone 1 Testable, FaultInjector-Safe)
// ---------------------------------------------------------------------------
class IHostMemoryProbe {
public:
    virtual ~IHostMemoryProbe() = default;

    // Live free/available host RAM in bytes (nullopt if unavailable).
    [[nodiscard]] virtual std::optional<uint64_t> available_ram_bytes() const = 0;

    // Live free disk space in bytes on the filesystem containing `dir` (nullopt if unavailable).
    [[nodiscard]] virtual std::optional<uint64_t> available_disk_bytes(
        const std::filesystem::path& dir) const = 0;
};

class RealHostMemoryProbe final : public IHostMemoryProbe {
public:
    [[nodiscard]] std::optional<uint64_t> available_ram_bytes() const override;
    [[nodiscard]] std::optional<uint64_t> available_disk_bytes(
        const std::filesystem::path& dir) const override;
};

// ---------------------------------------------------------------------------
// Configuration & Telemetry Snapshots (ADR-0009, WP 1B.4)
// ---------------------------------------------------------------------------
struct ConversationCacheConfig {
    // Tier 2: Host RAM Pool (--cache-ram)
    uint64_t ram_budget_bytes     = 0u;                      // 0 disables RAM tier
    uint64_t ram_oom_margin_bytes = 1024ull * 1024ull * 1024ull; // 1024 MiB safety margin

    // Tier 3: Persistent Disk Parking (--cache-disk, ON by default — ADR-0009)
    bool                  disk_enabled           = true;
    uint64_t              disk_budget_bytes      = 16384ull * 1024ull * 1024ull; // 16384 MiB default
    double                disk_max_free_fraction = 0.15;                         // Clamped <= 15% of free disk
    std::filesystem::path disk_dir;                                              // Default: <data_dir>/kv-cache
    size_t                disk_write_queue_max   = 16u;
    uint32_t              disk_flush_timeout_ms  = 5000u;

    // System Prompt Learning (<data_dir>/learned-prefixes.json — ADR-0009)
    bool                  prompt_learn_enabled     = true;
    std::filesystem::path learned_prefixes_path; // Default: <data_dir>/learned-prefixes.json
    uint32_t              prompt_learn_min_tokens  = 256u;
    uint32_t              prompt_learn_min_hits    = 2u;
    uint32_t              prompt_learn_max_pinned  = 8u;
    size_t                prompt_learn_history_cap = 64u;
    size_t                prompt_learn_max_lora_namespaces = 64u;
    size_t                prompt_learn_max_unpinned_records = 256u;
};

struct ConversationCacheStats {
    uint64_t ram_used_bytes             = 0u;
    uint64_t ram_budget_bytes           = 0u;
    uint64_t ram_entries                = 0u;
    uint64_t ram_hits_total             = 0u;
    uint64_t ram_evictions_total        = 0u;
    uint64_t ram_oom_rejections_total   = 0u;

    uint64_t disk_used_bytes                 = 0u;
    uint64_t disk_budget_bytes               = 0u;
    uint64_t disk_entries                    = 0u;
    uint64_t disk_hits_total                 = 0u;
    uint64_t disk_writes_bytes_total         = 0u;
    uint64_t disk_pinned_writes_bytes_total  = 0u;
    uint64_t disk_unpinned_writes_bytes_total = 0u;
    uint64_t disk_evictions_total            = 0u;
    uint64_t disk_corrupt_skipped_total      = 0u;
    uint64_t disk_incompatible_skipped_total = 0u;

    uint64_t learned_prefixes_pinned    = 0u;
    uint64_t learned_prefixes_prewarmed = 0u;
    uint64_t learned_prefix_hits_total  = 0u;
};

struct RestoredPrefix {
    engine::kv::KvPrefixSnapshot snapshot;
    uint32_t                     usable_tokens = 0u;
    bool                         pinned        = false;
    bool                         from_disk     = false;
};

// Pure Zone 1 helper: computes exact block-aligned usable prefix length for `query` against `cached`,
// leaving >= 1 trailing token for LM head and enforcing SWA window coverage.
[[nodiscard]] uint32_t compute_usable_prefix_tokens(
    std::span<const int32_t> query_tokens,
    std::span<const int32_t> cached_tokens,
    uint32_t swa_window,
    uint32_t swa_start_logical_blk,
    uint32_t num_swa_blocks) noexcept;

// Pure Zone 1 helper: guards RAM/Disk -> VRAM H2D KV re-upload so we never pay a
// multi-ten-MB PCIe H2D transfer (or pollute tight VRAM) to save a trivial token delta
// (including a 32-token shared chat-template preamble when vram_matched_tokens == 0).
inline constexpr uint32_t kDefaultMinExternalPrefixImportGain = 256u;

[[nodiscard]] inline bool should_import_external_prefix(
    uint32_t vram_matched_tokens,
    uint32_t candidate_usable_tokens,
    uint32_t min_gain_tokens = kDefaultMinExternalPrefixImportGain) noexcept {
    if (candidate_usable_tokens <= vram_matched_tokens) {
        return false;
    }
    return (candidate_usable_tokens - vram_matched_tokens) >= min_gain_tokens;
}

// ---------------------------------------------------------------------------
// Tier 2: OOM-Safe Host RAM KV Cache Pool (--cache-ram)
// ---------------------------------------------------------------------------
class RamKvCachePool {
public:
    RamKvCachePool(
        uint64_t budget_bytes,
        uint64_t oom_margin_bytes = 1024ull * 1024ull * 1024ull,
        const IHostMemoryProbe* mem_probe = nullptr);

    // Inserts `snap` into RAM. When inserting an unpinned strict extension of an existing
    // unpinned conversation prefix, replaces the superseded ancestor(s) in-place (0 evictions!).
    // Any genuinely displaced (non-ancestor) unpinned entries evicted for capacity are
    // appended to `out_evicted` when non-null so the caller can spill them to Disk.
    [[nodiscard]] bool put(
        engine::kv::KvPrefixSnapshot snap,
        bool pinned,
        std::vector<engine::kv::KvPrefixSnapshot>* out_evicted = nullptr);

    [[nodiscard]] std::optional<RestoredPrefix> lookup_best(
        std::span<const int32_t> query_tokens,
        uint32_t min_usable_tokens,
        uint32_t swa_window,
        uint64_t lora_fingerprint = 0ull);

    [[nodiscard]] bool has_key(const std::string& key_hex) const;
    [[nodiscard]] bool is_key_pinned(const std::string& key_hex) const;
    bool               set_pinned(const std::string& key_hex, bool pinned);
    void               clear();

    // Exports cached snapshots ordered pinned-first, then newest LRU tick first (for clean shutdown flush).
    [[nodiscard]] std::vector<std::pair<engine::kv::KvPrefixSnapshot, bool>> export_entries_newest_first() const;

    [[nodiscard]] uint64_t used_bytes() const noexcept;
    [[nodiscard]] uint64_t budget_bytes() const noexcept { return budget_bytes_; }
    [[nodiscard]] uint64_t entry_count() const noexcept;
    [[nodiscard]] uint64_t hits_total() const noexcept;
    [[nodiscard]] uint64_t evictions_total() const noexcept;
    [[nodiscard]] uint64_t oom_rejections_total() const noexcept;

private:
    struct Entry {
        std::string                  key_hex;
        engine::kv::KvPrefixSnapshot snapshot;
        uint64_t                     bytes    = 0u;
        uint64_t                     lru_tick = 0u;
        bool                         pinned   = false;
    };

    bool evict_one_lru_locked(
        bool allow_pinned,
        const std::vector<std::string>* skip_keys,
        std::vector<engine::kv::KvPrefixSnapshot>* out_evicted);

    uint64_t                               budget_bytes_        = 0u;
    uint64_t                               oom_margin_bytes_    = 0u;
    const IHostMemoryProbe*                mem_probe_           = nullptr;
    mutable std::mutex                     mu_;
    std::unordered_map<std::string, Entry> entries_;
    uint64_t                               used_bytes_          = 0u;
    uint64_t                               tick_                = 1u;
    uint64_t                               hits_total_          = 0u;
    uint64_t                               evictions_total_     = 0u;
    uint64_t                               oom_rejections_      = 0u;
};

// ---------------------------------------------------------------------------
// Tier 3: Persistent Cryptographic Disk Conversation Parking (--cache-disk)
//   - Atomic .valkv.tmp -> .valkv writes on bounded background I/O worker
//   - Startup SHA-256 + fingerprint verification & corrupt-file recovery
//   - Strict LRU budget clamped <= 15% of free disk space; pinned protection
// ---------------------------------------------------------------------------
struct DiskKvCacheConfig {
    bool                  enabled           = true;
    uint64_t              budget_bytes      = 16384ull * 1024ull * 1024ull;
    double                max_free_fraction = 0.15;
    std::filesystem::path dir;
    size_t                write_queue_max   = 16u;
    uint32_t              flush_timeout_ms  = 5000u;
};

class DiskKvCacheStore {
public:
    DiskKvCacheStore(
        DiskKvCacheConfig cfg,
        const core::IClock* clock = nullptr,
        const IHostMemoryProbe* mem_probe = nullptr);

    ~DiskKvCacheStore();

    DiskKvCacheStore(const DiskKvCacheStore&) = delete;
    DiskKvCacheStore& operator=(const DiskKvCacheStore&) = delete;

    [[nodiscard]] core::Status initialize(const engine::kv::KvCacheFingerprint& expected_fp);

    void start();
    void stop();
    bool flush(uint32_t timeout_ms = 5000u);

    // Non-blocking O(1) enqueue onto bounded background disk writer.
    void enqueue_write(engine::kv::KvPrefixSnapshot snap, bool pinned);

    // Marks an indexed disk entry as pinned/unpinned (re-queues header rewrite if already on disk).
    bool set_pinned(const std::string& key_hex, bool pinned);

    [[nodiscard]] std::optional<RestoredPrefix> lookup_and_load(
        std::span<const int32_t> query_tokens,
        uint32_t min_usable_tokens,
        uint64_t lora_fingerprint = 0ull);

    [[nodiscard]] core::Result<engine::kv::KvPrefixSnapshot> load_by_key(
        const std::string& key_hex,
        bool* out_pinned = nullptr);

    [[nodiscard]] bool     has_key(const std::string& key_hex) const;
    [[nodiscard]] bool     is_key_pinned(const std::string& key_hex) const;
    [[nodiscard]] bool     is_running() const noexcept;
    [[nodiscard]] bool     enabled() const noexcept {
        return cfg_.enabled && effective_budget_bytes_.load(std::memory_order_acquire) > 0u;
    }
    [[nodiscard]] uint64_t used_bytes() const noexcept;
    [[nodiscard]] uint64_t budget_bytes() const noexcept {
        return effective_budget_bytes_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t entry_count() const noexcept;
    [[nodiscard]] uint64_t hits_total() const noexcept;
    [[nodiscard]] uint64_t writes_bytes_total() const noexcept;
    [[nodiscard]] uint64_t pinned_writes_bytes_total() const noexcept;
    [[nodiscard]] uint64_t unpinned_writes_bytes_total() const noexcept;
    [[nodiscard]] uint64_t evictions_total() const noexcept;
    [[nodiscard]] uint64_t corrupt_skipped_total() const noexcept;
    [[nodiscard]] uint64_t incompatible_skipped_total() const noexcept;

private:
    struct DiskEntry {
        std::string           key_hex;
        std::filesystem::path path;
        std::vector<int32_t>  tokens;
        uint64_t              lora_fingerprint      = 0ull;
        uint32_t              swa_start_logical_blk = 0u;
        uint32_t              num_full_blocks       = 0u;
        uint32_t              num_swa_blocks        = 0u;
        uint64_t              file_bytes            = 0u;
        int64_t               last_access_s         = 0;
        uint64_t              lru_tick              = 0u;
        bool                  pinned                = false;
    };

    struct PendingWrite {
        std::string                  key_hex;
        engine::kv::KvPrefixSnapshot snapshot;
        bool                         pinned = false;
    };

    void start_locked();
    void stop_locked();
    void writer_loop();
    void persist_one(const PendingWrite& item);
    void enforce_budget_locked(bool allow_pinned);
    [[nodiscard]] int64_t now_epoch_s() const;

    DiskKvCacheConfig                          cfg_{};
    const core::IClock*                        clock_                  = nullptr;
    const IHostMemoryProbe*                    mem_probe_              = nullptr;
    engine::kv::KvCacheFingerprint             expected_fp_{};
    std::atomic<uint64_t>                      effective_budget_bytes_{0u};

    mutable std::mutex                         lifecycle_mu_;
    mutable std::mutex                         index_mu_;
    std::unordered_map<std::string, DiskEntry> index_;
    uint64_t                                   used_bytes_             = 0u;
    uint64_t                                   tick_                   = 1u;
    uint64_t                                   hits_total_                 = 0u;
    uint64_t                                   writes_bytes_total_         = 0u;
    uint64_t                                   pinned_writes_bytes_total_  = 0u;
    uint64_t                                   unpinned_writes_bytes_total_ = 0u;
    uint64_t                                   evictions_total_            = 0u;
    uint64_t                                   corrupt_skipped_total_      = 0u;
    uint64_t                                   incompatible_skipped_total_ = 0u;

    mutable std::mutex                         queue_mu_;
    std::condition_variable                    queue_cv_;
    std::condition_variable                    drained_cv_;
    std::deque<PendingWrite>                   write_queue_;
    bool                                       writer_running_         = false;
    bool                                       stop_requested_         = false;
    bool                                       writing_active_         = false;
    std::string                                active_write_key_;
    std::thread                                writer_thread_;
};

// ---------------------------------------------------------------------------
// System Prompt Learner (<data_dir>/learned-prefixes.json — ADR-0009)
//   - Automatic LCP discovery across incoming prompts (Hermes / OpenCode workflow)
//   - Promotes shared prefixes >= min_tokens on hit >= min_hits to Pinned
//   - Preserves records across models & restarts; atomic JSON persistence
// ---------------------------------------------------------------------------
struct PromptLearnerConfig {
    bool                  enabled             = true;
    std::filesystem::path store_path;
    uint32_t              min_tokens          = 256u;
    uint32_t              min_hits            = 2u;
    uint32_t              max_pinned          = 8u;
    size_t                history_cap         = 64u;
    size_t                max_lora_namespaces = 64u;
    size_t                max_unpinned_records = 256u;
};

struct LearnedPrefixRecord {
    std::string          prefix_key_hex;
    std::string          model_fingerprint;
    std::string          fingerprint_hash;
    uint64_t             lora_fingerprint = 0ull;
    std::vector<int32_t> tokens;
    uint32_t             token_count = 0u;
    uint32_t             hit_count   = 0u;
    int64_t              last_seen_s = 0;
    bool                 pinned      = false;
};

struct PromptLearnDecision {
    bool                                                 should_promote_pin    = false;
    uint32_t                                             promote_prefix_tokens = 0u;
    bool                                                 matched_pinned_prefix = false;
    std::string                                          prefix_key_hex;
    std::vector<std::pair<std::string, std::vector<int32_t>>> unpinned_evictions;
    std::vector<uint64_t>                                unpinned_eviction_lora_fingerprints;
};

class SystemPromptLearner {
public:
    static constexpr int64_t kHitSaveThrottleSec = 60;

    explicit SystemPromptLearner(
        PromptLearnerConfig cfg,
        const core::IClock* clock = nullptr);

    ~SystemPromptLearner();

    [[nodiscard]] core::Status load(const engine::kv::KvCacheFingerprint& fp);

    [[nodiscard]] PromptLearnDecision observe_prompt(
        std::span<const int32_t> prompt_tokens,
        bool explicit_ephemeral_hint = false,
        uint64_t lora_fingerprint = 0ull);

    [[nodiscard]] std::vector<LearnedPrefixRecord> pinned_records_for_current_model() const;
    [[nodiscard]] core::Status                     save() const;
    [[nodiscard]] core::Status                     flush_if_dirty();
    [[nodiscard]] bool                             is_dirty() const noexcept;

    [[nodiscard]] uint64_t pinned_count() const noexcept;
    [[nodiscard]] uint64_t hits_total() const noexcept;
    [[nodiscard]] uint64_t tracked_count() const noexcept;
    [[nodiscard]] size_t   lora_namespace_count() const noexcept;
    [[nodiscard]] size_t   unpinned_count() const noexcept;

private:
    struct LoraHistoryBucket {
        std::deque<std::vector<int32_t>> prompts;
        uint64_t                         last_tick = 0u;
    };

    void enforce_max_pinned_locked(
        const std::string& protect_key,
        std::vector<std::pair<std::string, std::vector<int32_t>>>& out_unpinned,
        std::vector<uint64_t>& out_unpinned_lora_fps);
    void enforce_max_lora_namespaces_locked(uint64_t protect_lora_fp);
    bool enforce_max_unpinned_locked(const std::string& protect_key);
    [[nodiscard]] core::Status save_locked() const;
    [[nodiscard]] int64_t      now_epoch_s() const;

    PromptLearnerConfig                                  cfg_{};
    const core::IClock*                                  clock_ = nullptr;
    engine::kv::KvCacheFingerprint                       fp_{};
    std::string                                          fp_hash_;

    mutable std::mutex                                   mu_;
    std::unordered_map<uint64_t, LoraHistoryBucket>      recent_prompts_by_lora_;
    uint64_t                                             observe_tick_ = 0u;
    std::unordered_map<std::string, LearnedPrefixRecord> records_;       // Current model/fp records (base + LoRA)
    std::vector<LearnedPrefixRecord>                               other_records_; // Preserved records from other models
    uint64_t                                             hits_total_  = 0u;
    mutable bool                                         dirty_       = false;
    mutable int64_t                                      last_save_s_ = 0;
};

// ---------------------------------------------------------------------------
// ConversationCacheManager — Unified Tiered VRAM/RAM/Disk + Prompt Learning Facade
// ---------------------------------------------------------------------------
class ConversationCacheManager {
public:
    explicit ConversationCacheManager(
        ConversationCacheConfig cfg,
        const core::IClock* clock = nullptr,
        const IHostMemoryProbe* mem_probe = nullptr);

    ~ConversationCacheManager();

    ConversationCacheManager(const ConversationCacheManager&) = delete;
    ConversationCacheManager& operator=(const ConversationCacheManager&) = delete;

    [[nodiscard]] core::Status initialize(const engine::kv::KvCacheFingerprint& fp);
    void                       detach_model();
    void                       start();
    void                       stop();
    bool                       flush_disk(uint32_t timeout_ms = 5000u);
    // Flushes top active RAM snapshots (not already on disk) + dirty learned-prefixes.json to disk.
    // Called automatically on detach_model() and stop() so chats survive restarts with 1 clean write!
    bool                       flush_to_disk(uint32_t timeout_ms = 5000u);
    void                       flush_learned_prefixes();

    // Startup Pre-Warm: restores pinned learned prefixes matching loaded model into RAM + VRAM.
    [[nodiscard]] uint32_t prewarm_learned_prefixes(engine::IModelRunner& runner);

    // Queries Tier 2 (RAM) then Tier 3 (Disk) for a prefix strictly longer than `min_usable_tokens`
    // matching `lora_fingerprint` (0ull = base model, non-zero = active LoRA configuration).
    [[nodiscard]] std::optional<RestoredPrefix> lookup_best_prefix(
        std::span<const int32_t> query_tokens,
        uint32_t min_usable_tokens,
        uint64_t lora_fingerprint = 0ull);

    // Parks a KV prefix snapshot into RAM (if enabled), replacing superseded same-conversation
    // ancestors in-place. Writes to Disk ONLY on pinned promotion (once), genuine RAM eviction,
    // or disk-only mode (ram_budget_bytes == 0).
    void park_snapshot(engine::kv::KvPrefixSnapshot snap, bool pinned);

    [[nodiscard]] bool has_exact_prefix(
        std::span<const int32_t> block_aligned_tokens,
        uint64_t lora_fingerprint = 0ull) const;
    [[nodiscard]] bool has_pinned_prefix(
        std::span<const int32_t> block_aligned_tokens,
        uint64_t lora_fingerprint = 0ull) const;

    [[nodiscard]] PromptLearnDecision observe_prompt(
        std::span<const int32_t> prompt_tokens,
        bool explicit_ephemeral_hint = false,
        uint64_t lora_fingerprint = 0ull);

    void unpin_prefix_key(const std::string& key_hex);

    [[nodiscard]] ConversationCacheStats stats() const;
    [[nodiscard]] bool                   is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool                   is_parking_enabled() const noexcept {
        return initialized_ && (cfg_.ram_budget_bytes > 0u || disk_store_.enabled());
    }
    [[nodiscard]] const ConversationCacheConfig& config() const noexcept { return cfg_; }

private:
    ConversationCacheConfig        cfg_{};
    RealHostMemoryProbe            default_mem_probe_{};
    const IHostMemoryProbe*        mem_probe_ = nullptr;
    engine::kv::KvCacheFingerprint fp_{};
    bool                           initialized_ = false;

    RamKvCachePool                 ram_pool_;
    DiskKvCacheStore               disk_store_;
    SystemPromptLearner            learner_;
    std::atomic<uint64_t>          prewarmed_count_{0u};
};

} // namespace valinor::server
