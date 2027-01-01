#pragma once

#include "valinor/core/health_guard.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/bench/auto_tuner.hpp"
#include "valinor/engine/bench/bench_runner.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/hooks/lora_hook.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/spec/grammar_sampler.hpp"
#include "valinor/engine/vision/muse_vision.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/conversation_cache.hpp"
#include "valinor/server/monitor_store.hpp"
#include "valinor/server/output_parser.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Pure Zone 1 Scheduling & Concurrency-Adaptive Speculative Policies
// ---------------------------------------------------------------------------
struct AdaptiveDraftCurve {
    uint32_t single_slot_max      = 15u; // S == 1: full DFlash2 speed
    uint32_t two_slot_max         = 0u;  // S == 2: 0 => pure batched decode (or configurable e.g. 7)
    uint32_t high_concurrency_max = 0u;  // S >= 3: pure batched decode (highest aggregate t/s & lowest p99 ITL)
};

[[nodiscard]] uint32_t compute_adaptive_draft_n_max(
    uint32_t base_n_max,
    uint32_t active_decode_slots,
    uint32_t pressure_cap,
    const AdaptiveDraftCurve& curve = {}) noexcept;

struct QueueCandidateInfo {
    ApiKeyPriority priority   = ApiKeyPriority::Normal;
    int64_t        enqueue_ns = 0;
};

// Priority-lane admission selector with deterministic anti-starvation aging.
[[nodiscard]] size_t select_next_queued_job_index(
    std::span<const QueueCandidateInfo> candidates,
    int64_t now_ns,
    int64_t aging_step_ns = 5'000'000'000LL) noexcept;

// Dynamic prefill chunk cap when interleaving with active decode slots under --decode-deadline-ms.
// Closed-loop hysteresis controller: uses conservative ~64 tok @ 50 ms when unmeasured, and adapts
// smoothly in 16-token KV-block steps based on observed full-slice latency vs decode_deadline_ms.
[[nodiscard]] uint32_t compute_interleave_prefill_chunk(
    uint32_t configured_chunk,
    uint32_t decode_deadline_ms,
    double last_slice_ms = 0.0,
    uint32_t last_slice_tokens = 0u,
    double last_decode_ms = 0.0) noexcept;

struct PrefillCandidateInfo {
    uint32_t remaining_tokens = 0u;
    uint32_t deferred_turns   = 0u;
    int64_t  t_start_ns       = 0;
};

// Shortest-Remaining-Prefill-First (SRPF) selector with deterministic anti-starvation aging.
[[nodiscard]] size_t select_next_prefill_slot_index(
    std::span<const PrefillCandidateInfo> candidates,
    uint32_t max_deferrals = 8u) noexcept;

// ---------------------------------------------------------------------------
// Continuous-Batching Slot-Indexed ServerScheduler (ADR-0007, ADR-0009, TSan-Clean)
//   - SlotContext[S] array (S = 1..32 concurrent slots, --parallel / -np)
//   - Priority-lane admission + anti-starvation aging + KV budget admission guard
//   - --decode-deadline-ms prefill/decode interleaving (hot-reloadable via /dev/reconfigure)
//   - Concurrency-adaptive speculative n_max & Thermal/VRAM SystemHealthGuard
//   - Dedicated single-worker owner for GPU execution (0 data races under TSan)
// ---------------------------------------------------------------------------

struct StreamEvent {
    enum class Kind : uint8_t {
        Delta     = 0,
        Completed = 1,
        Error     = 2,
    };

    Kind            kind = Kind::Delta;
    OutputDelta     delta{};
    InferenceResult result{};
    core::Status    error = core::Status::Ok();
};

class JobHandle {
public:
    struct Channel {
        std::string             request_id;
        std::mutex              mu;
        std::condition_variable cv;
        std::deque<StreamEvent> events;
        bool                    closed = false;
        std::atomic<bool>       cancelled{false};
    };

    explicit JobHandle(std::shared_ptr<Channel> ch) noexcept : ch_(std::move(ch)) {}

    [[nodiscard]] const std::string& request_id() const noexcept {
        static const std::string kEmpty;
        return ch_ ? ch_->request_id : kEmpty;
    }

    // Pops next StreamEvent, blocking until available. Returns false once channel closes empty.
    [[nodiscard]] bool pop_event(StreamEvent& out);

    // Blocks until completion for non-streaming requests.
    [[nodiscard]] core::Result<InferenceResult> wait_for_result();

    // Immediately signals the scheduler to abort this request cleanly.
    void cancel() noexcept;

    [[nodiscard]] bool is_cancelled() const noexcept {
        return ch_ && ch_->cancelled.load(std::memory_order_acquire);
    }

private:
    std::shared_ptr<Channel> ch_;
};

enum class AsyncTaskState : uint8_t {
    Idle      = 0,
    Running   = 1,
    Completed = 2,
    Failed    = 3,
};

[[nodiscard]] std::string_view async_task_state_name(AsyncTaskState state) noexcept;

struct BenchJobStatus {
    AsyncTaskState state  = AsyncTaskState::Idle;
    uint64_t       run_id = 0u;
    std::string    error;
    std::string    report_json;
    std::string    markdown;
};

struct AutoTuneJobStatus {
    AsyncTaskState state  = AsyncTaskState::Idle;
    uint64_t       run_id = 0u;
    std::string    error;
    std::string    report_json;
    std::string    saved_profile_path;
};

struct LoadedModelBundle {
    std::shared_ptr<engine::hooks::LoraHook>          lora_hook; // Destroyed AFTER runner (runner holds non-owning ILoRAHook*)
    std::unique_ptr<engine::IModelRunner>             runner;
    std::shared_ptr<engine::vision::MuseVisionEncoder> vision_encoder; // Destroyed BEFORE runner!
    std::unique_ptr<engine::IDrafter>                 drafter;
    std::shared_ptr<void>                             aux_owner; // Optional helper owners (destroyed after drafter, before runner)
    engine::vocab::Tokenizer                          tokenizer;
    ChatTemplateEngine                                chat_template;
    std::string                                       model_id;
    std::string                                       model_path;
    std::string                                       draft_model_path;
    std::string                                       mmproj_path;
    std::string                                               loop_adapter_path;
    ModelLoadSpec                                             load_options{};
    std::optional<std::vector<engine::hooks::ActiveLoraRef>>  default_lora_adapters;
};

using ModelLoaderFn    = std::function<core::Result<LoadedModelBundle>(const ModelLoadSpec&)>;
using ModelPreflightFn = std::function<core::Status(const ModelLoadSpec&)>;

struct SchedulerConfig {
    std::string           model_id;
    std::string           model_path;
    std::string           draft_model_path;
    std::string           mmproj_path;
    std::string           loop_adapter_path;
    std::filesystem::path config_dir;
    ModelLoadSpec         initial_load_spec{};
    uint32_t           num_slots                = 1u;   // Clamped [1, 32]
    uint32_t           interleave_prefill_chunk = 128u; // Bounded prefill slice when interleaving with active decode
    int64_t            priority_aging_step_ns   = 5'000'000'000LL;
    AdaptiveDraftCurve adaptive_draft_curve{};
    bool               enable_grammar_cache     = true;
    bool               enable_prompt_cache      = true;
    ParserFormat       forced_parser_format     = ParserFormat::Plain;
    bool               auto_detect_parser       = true;
    uint32_t           idle_unload_sec          = 0u;
    bool               auto_reload_on_request   = true;
    uint32_t           idle_park_delay_ms       = 2000u; // Deferred idle D2H KV park delay (0 = immediate)
    std::vector<engine::hooks::ActiveLoraRef> default_lora_adapters; // Startup --lora-default adapters
    ModelPreflightFn   model_preflight{};       // Optional preflight validator run BEFORE unload_model_on_worker()
};

struct PreTtftHeaderCandidates {
    std::vector<std::vector<int32_t>> sequences;
};

// Dynamically probes hidden parser-header token sequences from the loaded Tokenizer (0 hardcoded IDs!).
[[nodiscard]] PreTtftHeaderCandidates probe_pre_ttft_header_candidates(
    const engine::vocab::Tokenizer& tokenizer,
    ParserFormat format);

// Merges all probed header sequences rooted at `anchor_token` into a DFS-ordered DraftTree
// (primary spine = thinking/self header, side branches = user/commentary; uniform valid sibling
// draft_probs = 1.0f / sibling_count so Leviathan-Chen rejection sampling is exact for temperature > 0).
[[nodiscard]] engine::DraftTree build_pre_ttft_header_tree(
    int32_t anchor_token,
    const PreTtftHeaderCandidates& candidates,
    uint32_t pad_to = engine::DraftTree::kMaxNodes);

// Pure Zone 1 RAII guard for transient Vision GPU leasing:
// Acquires `encoder->acquire_gpu_lease(*arena)` and, on OutOfMemory when a resident
// drafter occupies DynamicPool (e.g. 16 GiB GPU with DFlash2), temporarily releases
// optional dense staging and evicts the drafter, then releases vision & restores the
// drafter unconditionally on scope exit. When a drafter is already evicted on entry
// (e.g. after a >= spec_prefill_evict_tokens prompt), always releases the vision lease
// on scope exit so DynamicPool stays free for deferred drafter restoration!
class ScopedVisionLeaseGuard {
public:
    ScopedVisionLeaseGuard(
        engine::IModalityEncoder* encoder,
        engine::IDrafter* drafter,
        engine::runtime::VramArena* arena,
        const engine::runtime::HipStream* stream,
        std::function<void()> release_staging_cb = {}) noexcept;

    ~ScopedVisionLeaseGuard() noexcept;

    ScopedVisionLeaseGuard(const ScopedVisionLeaseGuard&) = delete;
    ScopedVisionLeaseGuard& operator=(const ScopedVisionLeaseGuard&) = delete;

    [[nodiscard]] bool acquired_gpu_lease() const noexcept { return gpu_ready_; }
    [[nodiscard]] bool evicted_drafter() const noexcept { return evicted_drafter_; }

private:
    engine::IModalityEncoder*         encoder_         = nullptr;
    engine::IDrafter*                 drafter_         = nullptr;
    engine::runtime::VramArena*       arena_           = nullptr;
    const engine::runtime::HipStream* stream_          = nullptr;
    bool                              gpu_ready_       = false;
    bool                              evicted_drafter_ = false;
    bool                              release_on_exit_ = false;
};

// Pure Zone 1 defense-in-depth policy:
// Releases a lingering lazy GPU modality lease before prefill / speculative_step
// whenever an evicted drafter may need DynamicPool to restore or stage overflow layers.
[[nodiscard]] bool release_vision_lease_if_drafter_evicted(
    engine::IModalityEncoder* encoder,
    bool encoder_lazy_gpu,
    const engine::IDrafter* drafter) noexcept;

struct OomDiagnosticRoute {
    std::string_view subsystem;
    std::string_view summary;
    std::string_view fix_hint;
};

// Pure Zone 1 OutOfMemory diagnostic router for ServerScheduler::fail_slot().
[[nodiscard]] OomDiagnosticRoute classify_slot_oom_diagnostic(std::string_view err_msg) noexcept;

class ServerScheduler {
public:
    ServerScheduler(
        SchedulerConfig cfg,
        std::unique_ptr<engine::IModelRunner> runner,
        std::unique_ptr<engine::IDrafter> drafter,
        engine::vocab::Tokenizer tokenizer,
        ChatTemplateEngine chat_template,
        RuntimeConfigStore* runtime_config,
        const core::IClock* clock = nullptr,
        std::shared_ptr<core::SystemHealthGuard> health_guard = nullptr,
        const ApiKeyStore* api_keys = nullptr,
        std::shared_ptr<ConversationCacheManager> conversation_cache = nullptr,
        ModelLoaderFn model_loader = {},
        std::shared_ptr<void> initial_aux_owner = nullptr,
        std::shared_ptr<engine::vision::MuseVisionEncoder> initial_vision_encoder = nullptr,
        MonitorStore* monitor_store = nullptr,
        std::shared_ptr<engine::IModalityEncoder> initial_modality_encoder = nullptr,
        std::shared_ptr<engine::hooks::LoraHook> initial_lora_hook = nullptr);

    ~ServerScheduler();

    ServerScheduler(const ServerScheduler&) = delete;
    ServerScheduler& operator=(const ServerScheduler&) = delete;

    void start();
    void stop();

    [[nodiscard]] JobHandle submit(InferenceRequest req);

    // Synchronously applies /dev/reconfigure runner mutations on the worker thread (TSan-clean).
    [[nodiscard]] core::Status apply_reconfigure(const ReconfigureActions& actions);

    // Zero-restart model hot-swap (executed exclusively on the worker thread; 0 data races).
    [[nodiscard]] core::Status load_model(const ModelLoadSpec& spec);
    [[nodiscard]] core::Status unload_model(bool force = false);

    // Non-blocking one-click built-in benchmark & live auto-tune (executed exclusively on worker thread).
    [[nodiscard]] core::Status      start_benchmark(engine::bench::BenchConfig cfg = {});
    [[nodiscard]] BenchJobStatus    benchmark_status() const;
    [[nodiscard]] core::Status      start_auto_tune(engine::bench::AutoTuneConfig cfg = {});
    [[nodiscard]] AutoTuneJobStatus auto_tune_status() const;

    // Wakes worker thread immediately to evaluate idle unload TTL (useful with injectable fake IClock).
    void trigger_idle_check() noexcept;

    [[nodiscard]] bool is_busy() const noexcept;
    [[nodiscard]] bool is_model_loaded() const noexcept;

    [[nodiscard]] ModelStatusSnapshot   model_status() const;
    [[nodiscard]] ServerMetricsSnapshot metrics_snapshot() const;

    [[nodiscard]] std::string model_id() const;
    [[nodiscard]] std::string architecture() const;
    [[nodiscard]] uint32_t    max_ctx() const noexcept;
    [[nodiscard]] uint32_t    world_size() const noexcept;
    [[nodiscard]] uint32_t    num_slots() const noexcept { return static_cast<uint32_t>(slots_.size()); }
    [[nodiscard]] std::vector<std::string> registered_lora_ids() const;

private:
    struct SlotContext {
        uint32_t    slot_id          = 0u;
        uint32_t    seq_id           = 0u;
        SlotPhase   phase            = SlotPhase::Idle;
        std::string request_id;
        std::string api_key_name;
        uint32_t    prompt_tokens        = 0u;
        uint32_t    prefix_cached_tokens = 0u;
        uint32_t    prompt_processed     = 0u;
        uint32_t    generated_tokens     = 0u;
        double      prompt_tok_per_s     = 0.0;
        double      decode_tok_per_s     = 0.0;
        double      spec_tok_per_upd     = 0.0;
        int64_t     t_start_epoch_ms     = 0;
        double      ttft_s               = -1.0;
        bool        has_vision           = false;
        uint32_t    vision_images        = 0u;
        uint64_t    spec_steps_start          = 0u;
        uint64_t    spec_accepted_start       = 0u;
        uint64_t    spec_drafted_start        = 0u;
        uint64_t    spec_accepted_draft_start = 0u;

        // Per-slot continuous-batching execution state (owned exclusively by worker thread)
        InferenceRequest                                   req{};
        std::shared_ptr<JobHandle::Channel>                ch;
        std::vector<int32_t>                               prompt_tokens_vec;
        std::string                                        rendered_prompt_text;
        std::string                                        raw_generated_text;
        std::vector<int32_t>                               raw_generated_tokens;
        std::vector<std::shared_ptr<const engine::vision::CachedVisionEmbedding>> slot_vision_embeds;
        std::vector<engine::ImageEmbeddingSpan>            slot_image_spans;
        uint32_t                                           prompt_cursor          = 0u;
        uint32_t                                           prefill_deferred_turns = 0u;
        uint32_t                                           effective_max_tokens   = 0u;
        uint32_t                                           seq_len_current      = 0u;
        std::vector<int32_t>                               full_history;
        int32_t                                            cur_tok              = -1;
        uint64_t                                           decode_step_counter  = 0u;
        bool                                               use_cpu_fallback     = false;
        bool                                               has_non_empty_stop   = false;
        bool                                               hit_stop_seq         = false;
        bool                                               hit_eog              = false;
        bool                                               stopped_on_grammar   = false;
        bool                                               has_emitted_visible_sse = false;
        bool                                               restored_loop        = false;
        uint32_t                                           restored_loop_base   = 1u;
        bool                                               allow_prompt_cache   = true;
        uint64_t                                           lora_fingerprint     = 0ull;
        uint32_t                                           pending_learned_prefix_tokens = 0u;
        bool                                               should_park_on_finish = false;
        bool                                               skip_pre_ttft_header  = false;
        std::deque<int32_t>                                forced_tokens_queue;
        int32_t                                            effective_reasoning_budget = -1;
        bool                                               think_close_forced         = false;
        bool                                               think_close_started_pop    = false;
        std::string                                        stop_pending;
        ParserFormat                                       effective_parser_fmt = ParserFormat::Plain;
        std::unique_ptr<StreamingOutputParser>             parser;
        std::unique_ptr<engine::vocab::StreamingDetokenizer> detok;
        std::unique_ptr<engine::spec::GrammarMatcher>      matcher;
        std::vector<uint32_t>                              mask_buf;
        InferenceResult                                    final_res{};
        int64_t                                            t_start_ns           = 0;
        int64_t                                            t_first_ns           = 0;
    };

    struct QueuedJob {
        InferenceRequest                    req;
        std::shared_ptr<JobHandle::Channel> ch;
        int64_t                             enqueue_ns = 0;
    };

    struct ControlOp {
        enum class Kind : uint8_t {
            Reconfigure = 0,
            LoadModel   = 1,
            UnloadModel = 2,
            RunBench    = 3,
            RunAutoTune = 4,
        };

        Kind                          kind  = Kind::Reconfigure;
        ReconfigureActions            actions{};
        ModelLoadSpec                 load_spec{};
        engine::bench::BenchConfig    bench_cfg{};
        engine::bench::AutoTuneConfig autotune_cfg{};
        bool                          force = false;
        std::mutex                    done_mu;
        std::condition_variable       done_cv;
        bool                          done   = false;
        core::Status                  status = core::Status::Ok();
    };

    void worker_loop();
    void execute_control(ControlOp& op);
    void run_bench_on_worker(const engine::bench::BenchConfig& cfg);
    void run_autotune_on_worker(const engine::bench::AutoTuneConfig& cfg);
    [[nodiscard]] core::Status load_model_on_worker(const ModelLoadSpec& spec, bool is_auto_reload);
    void unload_model_on_worker(bool force, bool is_idle_unload);
    void install_active_model_locked_or_worker(
        std::string model_id,
        std::string model_path,
        std::string draft_model_path,
        std::string mmproj_path,
        std::string loop_adapter_path,
        bool sync_cache_manager);
    void rebuild_grammar_cache_for_tokenizer();
    void park_slot_kv_on_finish(SlotContext& slot);
    void enqueue_pending_idle_park(
        std::vector<int32_t> tokens,
        uint32_t l_full,
        uint32_t l_prompt,
        bool pinned = false,
        uint64_t lora_fingerprint = 0ull);
    [[nodiscard]] int64_t next_idle_park_due_ns() const noexcept;
    void flush_pending_idle_parks(bool force_all);
    void sync_cached_model_state();
    [[nodiscard]] core::Status enqueue_control_and_wait(std::shared_ptr<ControlOp> op);
    void admit_queued_jobs(const RuntimeConfigSnapshot& rc, uint32_t max_allowed_slots);
    bool try_start_slot(SlotContext& slot, QueuedJob& job, const RuntimeConfigSnapshot& rc);
    void step_prefill_slot(SlotContext& slot, bool use_bounded_slice, uint32_t slice_tokens);
    void on_slot_prefill_complete(SlotContext& slot);
    void step_decode_slots(
        const std::vector<uint32_t>& decode_indices,
        const RuntimeConfigSnapshot& rc,
        uint32_t effective_draft_n_max);
    bool handle_slot_token(
        SlotContext& slot,
        int32_t tok_id,
        const engine::spec::CpuSampleResult* cpu_detail);
    void try_recover_premature_think_eog(SlotContext& slot, int32_t& tok);
    void populate_tree_eog_exclusions(engine::TreeConfig& tcfg) const;
    void dispatch_slot_deltas(SlotContext& slot, std::vector<OutputDelta>&& deltas);
    void feed_slot_stop_holdback(SlotContext& slot, std::string_view piece, bool is_final_flush);
    void finish_slot_ok(SlotContext& slot);
    void record_cancelled_slot(const SlotContext& slot);
    void fail_slot(SlotContext& slot, core::Status err);
    void reset_slot_idle(SlotContext& slot);
    uint32_t count_active_slots() const noexcept;
    void push_event(const std::shared_ptr<JobHandle::Channel>& ch, StreamEvent ev, bool close_after);
    void update_slot_snapshot(const SlotContext& slot);
    void refresh_cached_telemetry();
    void release_lazy_vision_for_drafter_if_needed() noexcept;
    [[nodiscard]] core::Status bind_active_lora(std::span<const engine::hooks::ActiveLoraRef> adapters);

    SchedulerConfig                           cfg_{};
    // Strict member destruction order: drafter_ -> aux_owner_ -> modality_encoder_ -> vision_encoder_ -> runner_ -> lora_hook_ -> grammar_cache_ -> tokenizer_
    engine::vocab::Tokenizer                           tokenizer_;
    ChatTemplateEngine                                 chat_template_;
    engine::spec::GrammarCompilerCache                 grammar_cache_;
    std::shared_ptr<engine::hooks::LoraHook>           lora_hook_;
    std::vector<engine::hooks::ActiveLoraRef>          last_bound_lora_;
    uint64_t                                           last_bound_lora_fp_ = 0ull;
    std::unique_ptr<engine::IModelRunner>              runner_;
    std::shared_ptr<engine::vision::MuseVisionEncoder> vision_encoder_;
    std::shared_ptr<engine::IModalityEncoder>          modality_encoder_;
    bool                                               modality_lazy_gpu_ = true;
    std::shared_ptr<void>                              aux_owner_;
    std::unique_ptr<engine::IDrafter>                  drafter_;
    ModelLoaderFn                             model_loader_;
    RuntimeConfigStore*                       runtime_config_ = nullptr;
    const core::IClock*                       clock_          = nullptr;
    std::shared_ptr<core::SystemHealthGuard>  health_guard_;
    const ApiKeyStore*                        api_keys_       = nullptr;
    std::shared_ptr<ConversationCacheManager> cache_manager_;
    MonitorStore*                             monitor_store_  = nullptr;
    ParserFormat                              parser_format_  = ParserFormat::Plain;
    PreTtftHeaderCandidates                   pre_ttft_header_candidates_{};

    struct PendingIdlePark {
        std::vector<int32_t> tokens;
        uint32_t             l_full           = 0u;
        uint32_t             l_prompt         = 0u;
        int64_t              ready_at_ns      = 0;
        bool                 pinned           = false;
        uint64_t             lora_fingerprint = 0ull;
    };

    struct RecentTurnTokens {
        std::string          exact_text;
        std::vector<int32_t> exact_tokens;
    };

    // Worker-owned hot-swap & idle-TTL tracking
    bool                                      ever_loaded_      = false;
    bool                                      idle_unloaded_    = false;
    ModelLoadSpec                             last_load_spec_{};
    int64_t                                   last_activity_ns_ = 0;
    std::vector<PendingIdlePark>              pending_idle_parks_;
    std::deque<RecentTurnTokens>              recent_turn_tokens_;

    std::vector<SlotContext>                  slots_;
    uint32_t                                  drafter_owner_seq_id_  = 0u;
    uint32_t                                  last_applied_tree_n_   = 0u;
    uint32_t                                  prefill_rr_cursor_            = 0u;
    double                                    ema_interleave_slice_ms_      = 0.0;
    uint32_t                                  last_interleave_slice_tokens_ = 0u;
    double                                    ema_decode_step_ms_           = 0.0;
    int64_t                                   last_decode_tick_ns_          = 0;
    core::ThrottleLevel                       last_logged_throttle_level_ = core::ThrottleLevel::Normal;

    mutable std::mutex                        queue_mu_;
    std::condition_variable                   queue_cv_;
    std::deque<QueuedJob>                     job_queue_;
    std::deque<std::shared_ptr<ControlOp>>    control_queue_;
    bool                                      running_              = false;
    bool                                      stop_requested_       = false;
    bool                                      idle_check_requested_ = false;
    std::atomic<uint32_t>                     active_slot_count_{0u};
    std::thread                               worker_;

    // Metrics, cached model metadata & live slot snapshot (protected by state_mu_; ZERO unsynchronized runner_ reads!)
    mutable std::mutex                        state_mu_;
    ModelState                                cached_model_state_        = ModelState::Unloaded;
    bool                                      cached_idle_unloaded_      = false;
    std::string                               cached_model_id_;
    std::string                               cached_model_path_;
    std::string                               cached_draft_model_path_;
    std::string                               cached_mmproj_path_;
    std::string                               cached_loop_adapter_path_;
    std::shared_ptr<engine::vision::MuseVisionEncoder> cached_vision_ref_;
    std::vector<std::string>                  cached_lora_ids_;
    BenchJobStatus                            bench_status_{};
    AutoTuneJobStatus                         autotune_status_{};
    std::string                               cached_architecture_       = "none";
    uint32_t                                  cached_max_ctx_            = 0u;
    uint32_t                                  cached_world_size_         = 0u;
    engine::LoopConfig                        cached_loop_config_{};
    uint32_t                                  cached_loop_count_active_  = 1u;
    int64_t                                   cached_last_activity_ns_   = 0;
    uint64_t                                  hot_swap_count_            = 0u;
    uint64_t                                  idle_unload_count_         = 0u;
    uint64_t                                  auto_reload_count_         = 0u;
    std::optional<engine::bench::RooflineSnapshot> cached_roofline_;
    std::vector<SlotSnapshot>                 slot_snapshots_;
    engine::RunnerTelemetry                   cached_tel_{};
    core::HealthDecision                      cached_health_{};
    uint32_t                                  active_draft_n_max_         = 0u;
    uint64_t                                  requests_total_             = 0u;
    uint64_t                                  prompt_tokens_total_        = 0u;
    uint64_t                                  cached_tokens_total_        = 0u;
    uint64_t                                  generated_tokens_total_     = 0u;
    double                                    prompt_ms_total_            = 0.0;
    double                                    predicted_ms_total_         = 0.0;
    std::string                               cached_drafter_name_;
    uint64_t                                  ephemeral_cache_hints_      = 0u;
    uint64_t                                  prefill_interleaves_total_  = 0u;
    uint64_t                                  spec_steps_offset_          = 0u;
    uint64_t                                  spec_accepted_offset_       = 0u;
    uint64_t                                  spec_drafted_offset_        = 0u;
    uint64_t                                  spec_accepted_draft_offset_ = 0u;
    uint64_t                                  batched_decode_offset_      = 0u;
    std::atomic<uint64_t>                     next_req_seq_{1u};
};

} // namespace valinor::server
