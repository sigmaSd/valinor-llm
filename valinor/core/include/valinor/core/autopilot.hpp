#pragma once

#include "valinor/core/calibration.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::core {

enum class SettingSource : uint8_t {
    Default      = 0,
    Autopilot    = 1,
    TunedProfile = 2,
    Env          = 3,
    Cli          = 4,
};

[[nodiscard]] std::string_view setting_source_name(SettingSource src) noexcept;

enum class KvDtype : uint8_t {
    F16 = 0,
    Fp8 = 1,
    Q8  = 2,
    Q6  = 3,
    Q5  = 4,
    Q4  = 5,
};

[[nodiscard]] std::string_view kv_dtype_name(KvDtype dt) noexcept;
[[nodiscard]] std::optional<KvDtype> parse_kv_dtype(std::string_view name) noexcept;

enum class HostArenaMode : uint8_t {
    AllVram          = 0,
    DenseHostStream  = 1, // Windows 16 GiB dense streaming (0 MiB WDDM Shared spill)
    LinuxPinAll      = 2,
    LinuxPartialLru  = 3,
    WinPageCache     = 4,
    WinDirectIoArena = 5,
};

[[nodiscard]] std::string_view host_arena_mode_name(HostArenaMode mode) noexcept;

enum class AllReduceTransport : uint8_t {
    None         = 0, // Single GPU
    Bar1P2p      = 1, // Direct BAR1 P2P (2-GPU Linux / verified P2P)
    CoherentHost = 2, // Coherent pinned-host gather-reduce (Windows / cross-gen / N>=3 / P2P unavailable)
};

[[nodiscard]] std::string_view allreduce_transport_name(AllReduceTransport t) noexcept;

enum class ModelSupportTier : uint8_t {
    NativeFlagship = 0, // muse-glimmer, nemotron_h_moe, nemochonk, qwen4exp, hy_v4_flash
    GenericDense   = 1, // llama, qwen2, qwen3, mistral (M1B generic dense runner)
    Unsupported    = 2,
};

[[nodiscard]] ModelSupportTier classify_model_architecture(std::string_view arch) noexcept;

struct RankPlan {
    int      rank                 = 0;
    int      rocm_ordinal         = 0;
    GpuArch  arch                 = GpuArch::Unknown;
    uint32_t gfx_target_version   = 0;
    uint64_t vram_total_mib       = 0;
    uint64_t vram_free_mib        = 0;
    uint64_t vram_budget_mib      = 0;
    double   bandwidth_gbps       = 0.0;
    double   shard_weight         = 1.0;   // Sums to 1.0 across all ranks
    double   expert_pct           = 100.0; // Sums to 100.0 across all ranks
    uint32_t kv_heads_on_rank     = 0;
    bool     kv_head_replicated   = false;
    bool     virtual_same_gpu     = false;
};

struct TunedProfile {
    std::string                  hardware_signature;
    uint64_t                     model_header_hash   = 0;
    uint64_t                     drafter_header_hash = 0;
    std::optional<int32_t>       n_batch;
    std::optional<int32_t>       n_ubatch;
    std::optional<int32_t>       draft_n_max;
    std::optional<double>        tree_alpha;
    std::optional<double>        tree_min_p;
    std::optional<int32_t>       suffix_lookup_depth; // 0 = off, >0 = suffix max draft len
    std::optional<int32_t>       gemm_split_k;        // 0 = auto, >0 = explicit split-K override
    std::optional<int32_t>       tp_q8_prefill_threshold; // 0 = off, >0 = Q8 prefill AllReduce threshold T
    std::optional<bool>          tp_draft_shard;      // Optional TP-sharded multi-layer drafter preference
    std::optional<int32_t>       moe_tail_skip;
    std::vector<double>          shard_weights;
    std::vector<double>          expert_pcts;
    // Informative provenance metadata persisted by AutoTuner (non-keying)
    std::string                  model_name;
    double                       baseline_decode_tps = 0.0;
    double                       tuned_decode_tps    = 0.0;
    double                       speedup_pct         = 0.0;
};

struct UserOverrides {
    // Controls
    std::optional<bool>          auto_enabled;      // --valinor-auto on|off / VALINOR_AUTO
    bool                         dry_run            = false;
    bool                         dry_run_json       = false;
    bool                         ignore_busy_gpus   = false; // --ignore-busy (dry-run pre-load VRAM estimation while busy)

    // Parallelism & TP
    std::optional<bool>          tp_enabled;        // VALINOR_TP
    std::optional<int32_t>       tp_world_size;     // --tp-size N / VALINOR_TP_SIZE
    std::optional<bool>          tp_same_gpu;       // --tp-same-gpu / VALINOR_TP_SAME_GPU
    std::optional<int32_t>       tp_same_gpu_ranks; // --tp-same-gpu-ranks N
    bool                         layer_split_explicit = false; // -sm layer blocks auto-TP
    std::optional<int32_t>       parallel_slots;    // --parallel N

    // Context / batch / KV
    std::optional<int32_t>       n_ctx;
    std::optional<int32_t>       n_batch;
    std::optional<int32_t>       n_ubatch;
    std::optional<KvDtype>       kv_k_dtype;
    std::optional<KvDtype>       kv_v_dtype;

    // Memory & caches
    std::optional<int64_t>       arena_margin_mib;
    std::optional<int64_t>       cache_ram_mib;
    std::optional<int64_t>       cache_disk_mib;
    std::optional<bool>          ple_in_ram;

    // Long-context & prefill reclamation knobs
    std::optional<bool>          kv_host_sparse;
    std::optional<bool>          ubatch_fit_nkv;
    std::optional<bool>          spec_skip_prefill_taps;
    std::optional<int32_t>       spec_prefill_evict_tokens;
    std::optional<bool>          mmproj_lazy_gpu;
    std::optional<int32_t>       mmproj_gpu_ttl_sec;
    bool                         has_mmproj         = false;
    uint64_t                     mmproj_bytes       = 0;

    // Dense host streaming overrides (WP 1B.2 & WP 1C.4)
    std::optional<bool>          dense_host_stream;
    std::optional<bool>          host_embed;
    std::optional<bool>          host_drafter_fc;
    std::optional<uint32_t>      overflow_ffn_layers;

    // Speculative & MoE
    std::optional<int32_t>       draft_n_max;
    std::optional<double>        tree_alpha;
    std::optional<double>        tree_min_p;
    std::optional<int32_t>       suffix_lookup_depth;
    std::optional<int32_t>       gemm_split_k;
    std::optional<int32_t>       tp_q8_prefill_threshold;
    std::optional<bool>          tp_draft_shard;    // --tp-draft-shard auto|on|off / VALINOR_TP_DRAFT_SHARD
    std::optional<bool>          gfx12_native_wmma; // --gfx12-native-wmma auto|on|off / VALINOR_GFX12_NATIVE_WMMA
    std::optional<bool>          gfx12_tiled_act;   // --gfx12-tiled-act auto|on|off / VALINOR_GFX12_TILED_ACT
    std::optional<int32_t>       moe_tail_skip;
    std::optional<int32_t>       loop_count;

    // Explicit provenance tracking (CLI vs Env)
    SettingSource src_tp          = SettingSource::Default;
    SettingSource src_ctx         = SettingSource::Default;
    SettingSource src_batch       = SettingSource::Default;
    SettingSource src_ubatch      = SettingSource::Default;
    SettingSource src_kv_k        = SettingSource::Default;
    SettingSource src_kv_v        = SettingSource::Default;
    SettingSource src_margin      = SettingSource::Default;
    SettingSource src_cache_ram   = SettingSource::Default;
    SettingSource src_cache_disk  = SettingSource::Default;
    SettingSource src_ple_ram     = SettingSource::Default;
    SettingSource src_host_sparse = SettingSource::Default;
    SettingSource src_ubatch_fit  = SettingSource::Default;
    SettingSource src_skip_taps   = SettingSource::Default;
    SettingSource src_spec_evict  = SettingSource::Default;
    SettingSource src_mmproj_lazy = SettingSource::Default;
    SettingSource src_draft_n_max = SettingSource::Default;
    SettingSource src_tree_alpha  = SettingSource::Default;
    SettingSource src_tree_min_p  = SettingSource::Default;
    SettingSource src_suffix_depth = SettingSource::Default;
    SettingSource src_gemm_split_k = SettingSource::Default;
    SettingSource src_tp_q8_prefill_threshold = SettingSource::Default;
    SettingSource src_tp_draft_shard = SettingSource::Default;
    SettingSource src_gfx12_native_wmma = SettingSource::Default;
    SettingSource src_gfx12_tiled_act   = SettingSource::Default;
    SettingSource src_tail_skip   = SettingSource::Default;
    SettingSource src_parallel    = SettingSource::Default;
    SettingSource src_dense_host_stream = SettingSource::Default;
    SettingSource src_host_embed        = SettingSource::Default;
    SettingSource src_host_drafter_fc   = SettingSource::Default;
    SettingSource src_overflow_ffn      = SettingSource::Default;
};

struct AutopilotInput {
    HardwareSnapshot                 hw;
    GgufModelSummary                 model;
    std::optional<GgufModelSummary>  drafter;
    std::optional<HardwareCalibration> calibration;
    std::optional<TunedProfile>      tuned_profile;
    UserOverrides                    overrides;
    std::filesystem::path            config_dir; // Optional auto-load of tuned-profiles/<sig>.json
    uint64_t                         lora_weights_bytes = 0; // Per-rank GPU LoRA weights + scratch bytes
};

struct AutopilotPlan {
    bool                             active               = false;
    bool                             autopilot_disabled   = false;
    bool                             supported            = false;
    std::string                      reject_reason;
    std::vector<std::string>         notes;
    std::vector<std::string>         warnings;

    std::string                      hardware_signature;
    ModelSupportTier                 model_tier           = ModelSupportTier::Unsupported;

    // TP & Rank layout (arbitrary N >= 1)
    int32_t                          world_size           = 1;
    bool                             is_cross_gen_tp      = false;
    bool                             is_same_gpu_tp       = false;
    bool                             is_unified_apu       = false;
    AllReduceTransport               allreduce_transport  = AllReduceTransport::None;
    std::vector<RankPlan>            ranks;

    // Context / batch / KV / parallelism
    int32_t                          n_ctx                = 8192;
    int32_t                          n_batch              = 2048;
    int32_t                          n_ubatch             = 2048;
    int32_t                          parallel_slots       = 1;
    KvDtype                          kv_k_dtype           = KvDtype::Q8;
    KvDtype                          kv_v_dtype           = KvDtype::Q4;

    // Memory & arenas
    HostArenaMode                    host_arena_mode             = HostArenaMode::AllVram;
    bool                             host_embed                  = false; // Place token_embd.weight in mapped pinned host RAM
    bool                             host_drafter_fc             = false; // Place DFlash2 fc.weight in mapped pinned host RAM + tail prefetch
    bool                             prefill_slab_decode_staging = false; // Reuse idle prefill_slab as decode Staging Slot 0 (WP 1C.4)
    uint32_t                         host_stream_ffn_layers      = 0;     // Overflow FFN layers for DenseHostStream
    uint64_t                         moe_vram_expert_budget_mib  = 0;     // Per-rank VRAM budget for resident MoE experts
    uint64_t                         dynamic_pool_bytes          = 0;     // Planned DynamicPool size (drafter + staging)
    uint64_t                         planned_static_weights_mib  = 0;     // Planned Rank-0 StaticWeights zone MiB
    uint64_t                         planned_state_kv_mib        = 0;     // Planned Rank-0 StateAndKv zone MiB
    uint64_t                         planned_scratch_mib         = 0;     // Planned Rank-0 ActivationScratch zone MiB
    uint64_t                         planned_dynamic_pool_mib    = 0;     // Planned Rank-0 DynamicPool zone MiB
    uint64_t                         planned_vision_extra_mib    = 0;     // Planned Rank-0 extra vision DynamicPool MiB
    uint64_t                         planned_lora_mib            = 0;     // Planned per-rank LoRA adapters + scratch MiB
    uint64_t                         planned_total_vram_mib      = 0;     // Sum of planned Rank-0 VRAM zones + vision extra + LoRA
    uint64_t                         planned_vram_budget_mib     = 0;     // Rank-0 usable local VRAM cap MiB
    uint64_t                         planned_vram_total_mib      = 0;     // Rank-0 physical VRAM total MiB
    bool                             all_ranks_within_budget     = true;  // True iff every active rank fits its local VRAM budget
    int64_t                          arena_margin_mib       = 4096;
    int64_t                          vram_reserve_mib     = 768;
    int64_t                          oom_spare_mib        = 512;
    int64_t                          cache_ram_mib        = 0;
    int64_t                          cache_disk_mib       = 16384; // ON by default (ADR-0009)
    int32_t                          ctx_checkpoints      = 8;
    int32_t                          cache_ram_park_ckpts = 2;
    bool                             ple_in_ram           = false;

    // Long-context & prefill reclamation
    bool                             kv_host_sparse            = false;
    bool                             ubatch_fit_nkv            = false;
    bool                             spec_skip_prefill_taps    = false;
    int32_t                          spec_prefill_evict_tokens = 0;
    bool                             mmproj_lazy_gpu           = false;
    int32_t                          mmproj_gpu_ttl_sec        = 60;

    // Speculative, Kernel & MoE
    DraftKind                        draft_kind           = DraftKind::None;
    int32_t                          draft_n_max          = 0;
    double                           tree_alpha           = 0.7;
    double                           tree_min_p           = 0.02;
    int32_t                          suffix_lookup_depth  = 0;
    int32_t                          gemm_split_k         = 0;
    int32_t                          tp_q8_prefill_threshold = 64;
    bool                             tp_draft_shard       = false; // True when world_size>=2 & drafter_n_layers>=3 (auto) or forced on
    bool                             gfx12_native_wmma    = false; // True on RDNA4 (gfx12) prefill T>=128 (auto) or forced on
    bool                             gfx12_tiled_act      = false; // True on RDNA4 (gfx12) contiguous-tiled x_fp8 prefill (auto) or forced on
    int32_t                          moe_tail_skip        = 0;
    int32_t                          loop_count           = 1;
    bool                             tuned_profile_applied = false;
    std::string                      tuned_profile_key;

    // Effective provenance per resolved field
    SettingSource                    src_tp               = SettingSource::Default;
    SettingSource                    src_ctx              = SettingSource::Default;
    SettingSource                    src_batch            = SettingSource::Default;
    SettingSource                    src_ubatch           = SettingSource::Default;
    SettingSource                    src_kv_k             = SettingSource::Default;
    SettingSource                    src_kv_v             = SettingSource::Default;
    SettingSource                    src_margin           = SettingSource::Default;
    SettingSource                    src_cache_ram        = SettingSource::Default;
    SettingSource                    src_cache_disk       = SettingSource::Default;
    SettingSource                    src_ple_ram          = SettingSource::Default;
    SettingSource                    src_host_sparse      = SettingSource::Default;
    SettingSource                    src_ubatch_fit       = SettingSource::Default;
    SettingSource                    src_skip_taps        = SettingSource::Default;
    SettingSource                    src_spec_evict       = SettingSource::Default;
    SettingSource                    src_mmproj_lazy      = SettingSource::Default;
    SettingSource                    src_draft_n_max      = SettingSource::Default;
    SettingSource                    src_tree_alpha       = SettingSource::Default;
    SettingSource                    src_tree_min_p       = SettingSource::Default;
    SettingSource                    src_suffix_depth     = SettingSource::Default;
    SettingSource                    src_gemm_split_k     = SettingSource::Default;
    SettingSource                    src_tp_q8_prefill_threshold = SettingSource::Default;
    SettingSource                    src_tp_draft_shard   = SettingSource::Default;
    SettingSource                    src_gfx12_native_wmma = SettingSource::Default;
    SettingSource                    src_gfx12_tiled_act   = SettingSource::Default;
    SettingSource                    src_tail_skip        = SettingSource::Default;
    SettingSource                    src_parallel         = SettingSource::Default;
    SettingSource                    src_dense_host_stream = SettingSource::Default;
    SettingSource                    src_host_embed        = SettingSource::Default;
    SettingSource                    src_host_drafter_fc   = SettingSource::Default;
    SettingSource                    src_overflow_ffn      = SettingSource::Default;
};

struct ParsedTpEnv {
    bool                   enabled = false;
    std::optional<int32_t> explicit_world_size;
};

enum class TpDraftShardMode : uint8_t {
    Auto = 0,
    On   = 1,
    Off  = 2,
};

enum class Gfx12NativeWmmaMode : uint8_t {
    Auto = 0,
    On   = 1,
    Off  = 2,
};

enum class Gfx12TiledActMode : uint8_t {
    Auto = 0,
    On   = 1,
    Off  = 2,
};

inline constexpr uint32_t kTpDraftShardMinLayers = 3u;

// Unified parser for --tp-draft-shard / VALINOR_TP_DRAFT_SHARD:
//   - "auto"                         -> TpDraftShardMode::Auto
//   - "on"  / "1" / "true"  / "yes"  -> TpDraftShardMode::On
//   - "off" / "0" / "false" / "no"   -> TpDraftShardMode::Off
[[nodiscard]] std::optional<TpDraftShardMode> parse_tp_draft_shard_mode(std::string_view value) noexcept;

// Unified parser for --gfx12-native-wmma / VALINOR_GFX12_NATIVE_WMMA:
//   - "auto"                         -> Gfx12NativeWmmaMode::Auto
//   - "on"  / "1" / "true"  / "yes"  -> Gfx12NativeWmmaMode::On
//   - "off" / "0" / "false" / "no"   -> Gfx12NativeWmmaMode::Off
[[nodiscard]] std::optional<Gfx12NativeWmmaMode> parse_gfx12_native_wmma_mode(std::string_view value) noexcept;

// Unified parser for --gfx12-tiled-act / VALINOR_GFX12_TILED_ACT:
//   - "auto"                         -> Gfx12TiledActMode::Auto
//   - "on"  / "1" / "true"  / "yes"  -> Gfx12TiledActMode::On
//   - "off" / "0" / "false" / "no"   -> Gfx12TiledActMode::Off
[[nodiscard]] std::optional<Gfx12TiledActMode> parse_gfx12_tiled_act_mode(std::string_view value) noexcept;

// Returns true when any active rank uses RDNA 4 (GpuArch::Gfx12).
[[nodiscard]] bool should_auto_gfx12_native_wmma(const std::vector<RankPlan>& ranks) noexcept;

// Returns true when RDNA 4 contiguous-tiled x_fp8 activation layout should auto-enable
// (gfx12_native_wmma active and at least one rank is GpuArch::Gfx12).
[[nodiscard]] bool should_auto_gfx12_tiled_act(
    const std::vector<RankPlan>& ranks,
    bool gfx12_native_wmma) noexcept;

// Default auto-sharding threshold (ADR-0011 §4): shard drafter body across TP ranks when
// world_size >= 2 and drafter has >= kTpDraftShardMinLayers (3) transformer layers
// (e.g. 5-layer Muse DFlash2 1.88 GB); 1-layer/2-layer drafters stay Rank-0 only by default.
[[nodiscard]] bool should_auto_tp_shard_drafter(int32_t world_size, uint32_t drafter_n_layers) noexcept;

// Unified parser for VALINOR_TP across Autopilot, valinor-server, and valinor-engine:
//   - "0" / "off" / "false" / "no"  -> { enabled = false, explicit_world_size = 1 }
//   - "1" / "on"  / "true"  / "yes" -> { enabled = true,  explicit_world_size = nullopt } (auto-count >= 2 GPUs)
//   - integer N >= 2 (e.g. "2".."N") -> { enabled = true,  explicit_world_size = N }
//   - empty / invalid                -> nullopt
[[nodiscard]] std::optional<ParsedTpEnv> parse_valinor_tp_env(std::string_view value) noexcept;

// Honors Autopilot's drafter disable decision (plan.active && plan.supported &&
// plan.draft_kind == DraftKind::None) by clearing draft_path in-place so constrained
// local-VRAM hosts boot standalone instead of failing with OOM. Returns true if cleared.
[[nodiscard]] bool apply_autopilot_draft_decision(
    const AutopilotPlan& plan,
    std::filesystem::path& draft_path) noexcept;

[[nodiscard]] UserOverrides parse_user_overrides(
    const std::vector<std::string>& args,
    const IEnvProvider& env);

[[nodiscard]] std::string compute_tuned_profile_key(
    const std::string& hardware_signature,
    uint64_t model_header_hash,
    uint64_t drafter_header_hash = 0);

[[nodiscard]] std::filesystem::path tuned_profile_path(
    const std::filesystem::path& config_dir,
    const std::string& hardware_signature);

[[nodiscard]] std::filesystem::path tuned_profile_path(
    const std::filesystem::path& config_dir,
    const std::string& hardware_signature,
    uint64_t model_header_hash,
    uint64_t drafter_header_hash = 0);

[[nodiscard]] std::filesystem::path default_config_dir(const IEnvProvider& env);
[[nodiscard]] std::filesystem::path default_data_dir(const IEnvProvider& env);

[[nodiscard]] Result<TunedProfile> load_tuned_profile(
    const std::filesystem::path& path,
    const IFileSystem* fs = nullptr);

[[nodiscard]] Status save_tuned_profile(
    const std::filesystem::path& path,
    const TunedProfile& profile,
    const IFileSystem* fs = nullptr);

[[nodiscard]] AutopilotPlan plan_autopilot(
    const AutopilotInput& input,
    const IFileSystem* fs = nullptr);

[[nodiscard]] std::string format_autopilot_plan_text(const AutopilotPlan& plan);
[[nodiscard]] std::string format_autopilot_plan_json(const AutopilotPlan& plan);

} // namespace valinor::core
