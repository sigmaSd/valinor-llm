#pragma once

#include "gguf-scanner.h"
#include "hw-monitor.h"
#include "log-parser.h"
#include "updater.h"
#include "valinor-autopilot.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

struct LoraEntry {
    std::string id;                // Unique adapter id (derived from filename stem if blank)
    std::string path;              // Absolute path to LoRA .gguf
    double      scale      = 1.0;  // Finite scale in [0.0, 100.0]
    bool        enabled    = true; // Register with server (--lora)
    bool        default_on = true; // Active by default on requests omitting "lora" (--lora-default)

    bool operator==(const LoraEntry & o) const {
        return id == o.id &&
               path == o.path &&
               std::fabs(scale - o.scale) < 1e-6 &&
               enabled == o.enabled &&
               default_on == o.default_on;
    }
    bool operator!=(const LoraEntry & o) const { return !(*this == o); }
};

struct LauncherConfig {
    // Files
    std::string model_path;
    std::string draft_path;
    std::string vocab_path;
    std::string mmproj_path;
    std::string loop_adapter_path;
    std::vector<LoraEntry> loras;

    // Core settings (main panel)
    bool        autopilot   = true;
    int         ple_ram     = 0;             // 0=Auto, 1=Force RAM, 2=Force Disk
    int         n_ctx       = 65536;
    int         cache_disk_mib = 16384;      // Valinor Native persistent smart KV disk cache cap in MiB (0 = Off)
    int         cache_ram   = 1024;
    std::string kv_type_k   = "q8_0";        // "auto", "f16", "q8_0", "q6_0", "q4_0"
    std::string kv_type_v   = "q4_0";        // "auto", "f16", "q8_0", "q6_0", "q4_0"
    std::string kv_preset   = "q8_0 / q4_0"; // Synchronized legacy alias: "<kv_type_k> / <kv_type_v>"
    int         topology    = 0;             // 0=Auto, 1=Single GPU, 2=Dual-GPU TP=2, 3=Same-GPU TP=2
    std::string draft_nmax  = "Auto";        // "Auto", "7", "5", "4", "0" (hot-reloadable when <= boot n_max)
    std::string host        = "127.0.0.1";
    int         port        = 18480;

    // Thinking & Reasoning (shown/hidden based on model family capabilities — hot-reloadable!)
    std::string reasoning          = "auto";    // "auto", "on", "off"
    std::string reasoning_effort   = "default"; // "default", "none", "minimal", "low", "medium", "high", "xhigh"
    int         reasoning_budget   = -1;        // -1=unrestricted, 0=immediate end, >0 token budget
    std::string reasoning_preserve = "auto";    // "auto", "on", "off"

    // Advanced Model Configuration submenu
    int         n_batch              = 8192;
    int         n_ubatch             = 8192;
    int         n_gpu_layers         = 99;
    std::string extra_args;

    // High-value Valinor advanced flags ("auto" / "on" / "off", or -1 = Auto)
    std::string flash_attn           = "on";   // "auto", "on", "off"
    int         parallel             = 0;      // 0=Auto, 1..16
    int         threads              = 0;      // 0=Auto, >0 explicit
    std::string kv_host_sparse       = "auto"; // "auto", "on", "off"
    std::string ubatch_fit_nkv       = "auto"; // "auto", "on", "off"
    int         spec_prefill_evict   = -1;     // -1=Auto, 0=Off, >0 token threshold
    std::string spec_skip_taps       = "auto"; // "auto", "on", "off"
    std::string mmproj_lazy_gpu      = "auto"; // "auto", "on", "off"
    std::string moe_cache            = "auto"; // "auto", "on", "off"
    int         moe_tail_skip        = -1;     // -1=Auto, 0=Off, 1..16
    std::string cpu_moe              = "auto"; // "auto", "on", "off"
    int         decode_deadline_ms   = -1;     // -1=Auto, 0=Off, >0 ms (hot-reloadable!)
    int         loop_count           = 0;      // 0=Auto/Model default, >=1 explicit (hot-reloadable!)
    int         loop_start           = -1;     // -1=Auto, >=0 explicit start layer
    int         loop_end             = -1;     // -1=Auto, >0 explicit end layer (exclusive)
    std::string loop_kv_mode         = "auto"; // "auto", "shared", "per_iter"
    int         idle_unload_sec      = 0;      // 0=Off, >0 auto-unload idle TTL seconds (hot-reloadable!)
    bool        mlock                = false;
    bool        no_mmap              = false;

    // Sampling defaults (empty string = Auto / Engine Default — all hot-reloadable!)
    std::string samp_temp;              // --temp (default 0.80)
    std::string samp_top_p;             // --top-p (default 0.95)
    std::string samp_top_k;             // --top-k (default 40)
    std::string samp_min_p;             // --min-p (default 0.05)
    std::string samp_repeat_penalty;    // --repeat-penalty (default 1.00)
    std::string samp_repeat_last_n;     // --repeat-last-n (default 64)
    std::string samp_presence_penalty;  // --presence-penalty (default 0.00)
    std::string samp_frequency_penalty; // --frequency-penalty (default 0.00)
    std::string samp_dry_multiplier;    // --dry-multiplier (default 0.00)
    std::string samp_xtc_probability;   // --xtc-probability (default 0.00)
    std::string samp_typical_p;         // --typical (default 1.00)
    std::string samp_seed;              // --seed (default -1 / random)

    // Live Kernel / Rapid-Dev Toggles (hot-reloadable via POST /dev/reconfigure!)
    std::string env_disable_graphs   = "auto"; // GGML_CUDA_DISABLE_GRAPHS ("auto", "0", "1")
    std::string env_disable_fusion   = "auto"; // GGML_CUDA_DISABLE_FUSION
    std::string env_dense_f16        = "auto"; // GGML_CUDA_DENSE_F16
    std::string env_wres_fuse        = "auto"; // GGML_CUDA_WRES_FUSE
    std::string env_moe_shadow_patch = "auto"; // GGML_CUDA_MOE_SHADOW_PATCH
};

struct LauncherAppSettings {
    std::string              theme                  = "classic";
    std::string              engine_mode            = "classic"; // "classic" (default) | "native" (Developer Preview)
    std::string              rocm_dir;
    std::vector<std::string> scan_dirs;
    std::string              update_repo            = "chaples55/valinor-llm";
    bool                     auto_check_updates     = true;
    bool                     enable_hot_reload      = true;
    bool                     log_collapsed          = false;
    std::string              memd_socket;           // Linux optional valinor-memd socket path
    bool                     use_memd               = false;
};

struct NativeEngineEligibility {
    bool        eligible         = false;
    bool        binary_present   = false;
    bool        gpu_supported    = false;
    bool        model_supported  = false;
    bool        quant_supported  = false;
    bool        addons_supported = true;
    std::string native_exe_path;
    std::string lock_reason;
};

struct ValinorVramEstimate {
    bool        available              = false;
    bool        pending                = false;
    bool        fits                   = true;
    std::string source;                // "native-dry-run" | "classic-plan"
    uint64_t    total_vram_mib         = 0;
    uint64_t    budget_vram_mib        = 0;
    uint64_t    gpu_total_mib          = 0;
    uint64_t    idle_budget_mib        = 0;    // budget_vram_mib if no other app used the GPU
    uint64_t    other_vram_mib         = 0;    // used by other apps when this was estimated
    uint64_t    weights_mib            = 0;
    uint64_t    kv_mib                 = 0;
    uint64_t    kv_host_mib            = 0;    // KV kept in system RAM, all GPUs together (0 = none or not reported)
    uint64_t    scratch_mib            = 0;
    uint64_t    dynamic_mib            = 0;
    uint64_t    vision_mib             = 0;
    uint64_t    lora_mib               = 0;
    int         world_size             = 1;
    int         host_stream_ffn_layers = 0;
    bool        host_embed             = false;
    bool        kv_host_sparse         = false;
    bool        mmproj_lazy_gpu        = true;
    bool        has_mmproj             = false;
    std::string arena_mode;
    std::string summary;
    std::string fingerprint;
};

struct ApiKeyEntry {
    std::string id;
    std::string name;
    std::string key;
    bool        enabled = true;
    std::string created_at;
};

struct LaunchSpec {
    std::string server_exe;
    std::vector<std::string> args;
    std::vector<std::pair<std::string, std::string>> env_overrides;
};

struct ConfigDiffSummary {
    bool                     has_changes         = false;
    bool                     can_hot_reload      = false;
    bool                     requires_restart    = false;
    std::vector<std::string> hot_fields;
    std::vector<std::string> cold_fields;
};

class ValinorLauncherCore {
public:
    ValinorLauncherCore();
    ~ValinorLauncherCore();

    // Initialize ROCm discovery, load settings/profiles, probe hardware, scan models
    void init(bool simulate_no_rocm = false);
    void shutdown();

    // State snapshots (thread-safe JSON for HTTP API)
    nlohmann::json get_full_state_json();
    nlohmann::json get_telemetry_json();
    nlohmann::json get_logs_json(uint64_t since_seq);
    nlohmann::json get_models_json();
    nlohmann::json get_profiles_json();
    nlohmann::json get_settings_json();
    nlohmann::json get_update_json();
    nlohmann::json get_cli_preview_json();
    nlohmann::json get_vram_estimate_json();

    // Testability & override hooks (used by --self-test-live, CLI --update-repo, and CI)
    void           set_native_server_override(const std::string & path);
    void           set_update_repo_override(const std::string & repo);
    void           force_refresh_vram_estimate();
    uint32_t       last_server_pid() const;

    // Config updates & Autopilot
    nlohmann::json update_config(const nlohmann::json & patch, bool recompute_plan = true, bool overwrite_safe = false);
    nlohmann::json reset_safe_defaults();
    nlohmann::json update_settings(const nlohmann::json & patch);

    // Profiles
    nlohmann::json save_profile(const std::string & name);
    nlohmann::json load_profile(const std::string & name);
    nlohmann::json delete_profile(const std::string & name);

    // Managed Named API Keys
    nlohmann::json get_api_keys_json();
    nlohmann::json generate_api_key_json();
    nlohmann::json set_api_keys_require_auth(bool require_auth);
    nlohmann::json add_api_key(const std::string & name, const std::string & key);
    nlohmann::json update_api_key(const std::string & id, const nlohmann::json & patch);
    nlohmann::json delete_api_key(const std::string & id);
    nlohmann::json get_api_key_secret(const std::string & id);

    // Self-test helpers (isolated without touching user config or GPU)
    static bool run_api_keys_self_test(std::string & report_out);
    static bool run_health_probe_self_test(
        int mock_port,
        std::atomic<int> & stage,
        const std::atomic<int> & health_hits,
        std::string & report_out);
    static bool run_hot_reload_self_test(
        int mock_port,
        std::vector<nlohmann::json> & received_payloads,
        std::mutex & payloads_mu,
        std::string & report_out);
    static bool run_legacy_migration_self_test(std::string & report_out);
    static bool run_native_routing_self_test(std::string & report_out);

    // Local GGUF auto-discovery
    nlohmann::json rescan_local_models();

    // ROCm management
    nlohmann::json set_rocm_dir(const std::string & dir);
    nlohmann::json recheck_rocm();
    nlohmann::json start_therock_download(const std::string & gpu_family);

    // Server lifecycle & Hot Reload
    nlohmann::json start_server();
    nlohmann::json stop_server();
    nlohmann::json restart_server();
    nlohmann::json trigger_hot_reload(bool clear_kv = false, bool clear_prompt_cache = false);
    void           clear_logs();

    // Updates & Rollback
    nlohmann::json check_for_updates_now();
    nlohmann::json start_apply_update();
    nlohmann::json trigger_rollback();

    // Detected primary AMD GPU family ("gfx103X", "gfx110X", "gfx120X", or "")
    std::string detected_rocm_family() const;

    // Exit signaling (e.g. when self-updater takes over)
    bool should_exit() const { return should_exit_.load(); }
    void request_exit() { should_exit_.store(true); }

private:
    mutable std::mutex mu_;

    // ROCm & hardware state
    bool                rocm_available_   = false;
    bool                simulate_no_rocm_ = false;
    std::string         rocm_error_;
    std::string         rocm_error_kind_;
    std::string         rocm_detected_dir_;
    valinor_hw_snapshot hw_snap_;
    valinor_plan        current_plan_;
    ValinorModelCaps    current_model_caps_;
    std::map<std::string, std::string> missing_files_; // config key -> name of the file that is not there

    // Config, settings, profiles
    LauncherConfig             cfg_;
    LauncherConfig             launched_cfg_;
    bool                       has_launched_cfg_ = false;
    int                        launched_boot_draft_nmax_ = -1;
    std::string                launched_engine_  = "classic";
    std::string                active_engine_;   // Confirmed via /health or /api/snapshot ("classic" | "valinor-native")
    int                        active_loop_count_   = 1;
    bool                       active_model_loaded_ = false;
    uint64_t                   launch_generation_   = 0;
    LauncherAppSettings        settings_;
    std::string                active_profile_;
    std::vector<std::string>   profile_names_;

    // Managed API keys (global across profiles; persisted in api-keys.json, exported to api-keys.active.txt)
    bool                       api_keys_require_auth_ = false;
    std::vector<ApiKeyEntry>   api_keys_;
    std::string                launched_api_keys_fingerprint_;
    std::string                launched_internal_api_key_;

    // Local GGUFs
    std::vector<ValinorLocalFileEntry> local_files_;
    uint64_t                           models_revision_ = 0;
    bool                               models_scanning_ = false;

    // Pre-load estimated VRAM state (computed asynchronously for Native dry-run)
    ValinorVramEstimate         vram_estimate_;
    std::string                 vram_estimate_target_fp_;
    ValinorVramEstimate         launched_estimate_;             // as the running server was started
    bool                        showing_launched_estimate_ = false;
    std::map<int, uint64_t>     vram_budget_seen_;              // kfd_index -> highest budget Windows reported
    std::vector<uint64_t>       plan_other_vram_;               // other apps' VRAM per GPU, when the plan was made
    std::vector<uint64_t>       prev_other_vram_;               // the same, one second ago
    std::chrono::steady_clock::time_point last_vram_replan_{};
    uint64_t                    vram_estimate_request_seq_ = 0;
    uint64_t                    vram_estimate_revision_    = 0;
    std::condition_variable     vram_cv_;
    std::thread                 vram_thread_;

    // Live hardware monitor & telemetry history
    ValinorHwMonitor            hw_mon_;
    ValinorHwTelemetry          hw_telem_;
    uint64_t                    engine_ram_mib_ = 0;
    std::deque<double>          hist_cpu_;
    std::deque<double>          hist_ram_;
    std::deque<double>          hist_arena_;
    std::deque<double>          hist_vram_;
    std::deque<double>          hist_gpu_;
    std::deque<double>          hist_disk_r_;
    std::deque<double>          hist_disk_w_;
    std::thread                 telem_thread_;
    std::atomic<bool>           stop_bg_{ false };

    // Server process state
    std::atomic<bool>           server_running_{ false };
    std::string                 native_server_override_;
    uint32_t                    last_server_pid_ = 0;
    ValinorLogState             log_state_;
    struct LogLine {
        uint64_t    seq = 0;
        std::string text;
    };
    std::deque<LogLine>         log_lines_;
    uint64_t                    next_log_seq_ = 1;
    std::thread                 proc_reader_thread_;
#if defined(_WIN32)
    void *                      h_job_  = nullptr;
    void *                      h_proc_ = nullptr;
    void *                      h_pipe_ = nullptr;
#else
    int                         child_pid_ = -1;
    int                         pipe_fd_   = -1;
#endif

    // Updater & TheRock download state
    ValinorUpdateInfo           update_info_;
    ValinorUpdateState          update_state_;
    ValinorUpdateState          rocm_dl_state_;
    std::atomic<bool>           update_busy_{ false };
    std::atomic<bool>           rocm_dl_busy_{ false };
    std::atomic<bool>           cancel_dl_{ false };
    std::atomic<bool>           should_exit_{ false };
    std::thread                 update_thread_;
    std::thread                 rocm_dl_thread_;

    // Helpers
    void load_persisted_state();
    void save_persisted_state();
    void load_api_keys_locked();
    bool save_api_keys_locked() const;
    bool sync_active_api_key_file_locked() const;
    size_t count_active_api_keys_locked() const;
    bool is_api_auth_active_locked() const;
    std::string api_keys_fingerprint_locked() const;
    nlohmann::json get_api_keys_json_unlocked() const;
    void maybe_import_legacy_win_ini();
    void refresh_profile_list_locked();
    bool probe_rocm_locked(const std::string & manual_dir = "");
    void recompute_plan_locked(bool overwrite_fields);
    bool refresh_missing_files_locked(); // true if missing_files_ changed
    NativeEngineEligibility evaluate_native_eligibility_locked(const LauncherConfig & c) const;
    std::string effective_engine_locked(const LauncherConfig & c) const;
    LaunchSpec build_launch_spec_locked(const LauncherConfig & c) const;
    ConfigDiffSummary compute_diff_locked() const;
    std::string format_plan_summary_locked() const;
    std::string format_hw_banner_locked() const;
    std::string compute_vram_estimate_fingerprint_locked() const;
    ValinorVramEstimate compute_classic_vram_estimate_locked() const;
    void schedule_vram_estimate_locked();
    void track_other_vram_locked(ValinorHwTelemetry & sample) const;
    void apply_other_vram_locked();
    bool other_vram_moved_locked();
    void apply_usable_limit_locked(ValinorVramEstimate & est) const;
    const valinor_gpu_info * main_gpu_locked() const;
    void vram_estimate_loop();
    nlohmann::json get_full_state_json_unlocked() const;
    nlohmann::json get_models_json_unlocked() const;
    void append_log_locked(const std::string & line);
    void stop_server_internal();
    void telemetry_loop();
};

// JSON helpers for LauncherConfig
nlohmann::json launcher_config_to_json(const LauncherConfig & c);
void           launcher_config_apply_patch(LauncherConfig & c, const nlohmann::json & j);

// Pure probe/state helpers for /health and /api/snapshot polling (unit-tested in --self-test)
std::string valinor_normalize_probe_host(const std::string & host);
bool        valinor_apply_health_json(
    const nlohmann::json & hj,
    const std::string & probe_host,
    int probe_port,
    ValinorLogState & log_state,
    std::string & active_engine,
    bool & active_model_loaded);
bool        valinor_apply_snapshot_json(
    const nlohmann::json & snap,
    const std::string & probe_host,
    int probe_port,
    ValinorLogState & log_state,
    std::string & active_engine,
    int & active_loop_count,
    bool & active_model_loaded);
bool        valinor_apply_requests_json(
    const nlohmann::json & reqs_arr,
    ValinorLogState & log_state);
// Puts what other apps use into a GPU snapshot: free memory, and how much of it a server started now can have.
// budget_seen holds the highest budget Windows reported for this GPU: that number jumps around, and the lowest value is not
// about free memory. It is only used for the part Windows always keeps for itself.
void        valinor_apply_other_vram(
    valinor_gpu_info & g,
    uint64_t other_mib,
    uint64_t & budget_seen);
// Classic: the request list comes from the log, which does not say who sent a request. Fills in the sender from
// /api/requests, matching rows of this server process by task id. Returns true if any request gained a sender.
bool        valinor_apply_request_senders_json(
    const nlohmann::json & reqs_arr,
    uint32_t server_pid,
    ValinorLogState & log_state);

// Pure Valinor Native architecture eligibility, CLI builder & dry-run VRAM estimate parser (unit-tested in --self-test)
bool        valinor_is_native_supported_arch(const std::string & arch);
bool        valinor_is_pid_running(uint32_t pid);
void        valinor_append_native_launch_args(
    const LauncherConfig & c,
    bool enable_hot_reload,
    const std::string & api_key_file,
    bool use_memd,
    const std::string & memd_socket,
    std::vector<std::string> & args,
    std::vector<std::pair<std::string, std::string>> & env_overrides,
    bool dry_run = false);
bool        valinor_parse_native_dry_run_vram_estimate(
    const nlohmann::json & dry_json,
    bool has_mmproj,
    ValinorVramEstimate & out);
nlohmann::json valinor_vram_estimate_to_json(const ValinorVramEstimate & est);

// KV cache part of the Classic pre-load estimate (pure, unit-tested in --self-test)
struct ValinorKvEstimate {
    uint64_t vram_mib = 0;    // per GPU
    uint64_t host_mib = 0;    // all GPUs together
};
struct ValinorKvQuery {
    std::string arch;
    uint32_t    expert_count     = 0;
    uint32_t    block_count      = 0;
    uint32_t    embedding_length = 0;
    int         n_ctx            = 0;
    int         world            = 1;
    int         parallel         = 1;
    std::string kv_type_k        = "q8_0";
    std::string kv_type_v        = "q4_0";
    bool        auto_v_is_q8     = false;    // Autopilot picked q8_0 / q8_0 for "auto"
    bool        native_engine    = false;    // Classic has no q6 KV and uses q8_0 instead
    bool        host_sparse      = false;    // the plan keeps sparse-attention KV in system RAM
    bool        host_all         = false;    // dense model told to keep its KV in system RAM
};
ValinorKvEstimate valinor_estimate_kv(const ValinorKvQuery & q);
