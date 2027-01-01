#pragma once

#include "valinor/core/autopilot.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace valinor::engine::bench {

// ---------------------------------------------------------------------------
// Built-In Live Auto-Tuner (`valinor-engine --auto-tune`) — ADR-0009
//   - Coordinate-descent + smart pruning live against loaded model (0 disk reloads!)
//   - Sweeps speculative knobs (draft_n_max, tree_alpha, tree_min_p, suffix_depth),
//     kernel gemm_split_k override, and N-GPU TP shard balance perturbations
//   - Strict numerical sanity & VRAM guard (NaN/VRAM/greedy-mismatch rejected)
//   - Persists winning profile to <config_dir>/tuned-profiles/<profile_key>.json
//     directly consumable by core::Autopilot with CLI > Env > Tuned > Autopilot > Default
// ---------------------------------------------------------------------------

struct AutoTuneCandidate {
    int32_t             draft_n_max         = 15;
    double              tree_alpha          = 0.7;
    double              tree_min_p          = 0.02;
    int32_t             suffix_lookup_depth     = 8;
    int32_t             gemm_split_k            = 0;
    int32_t             tp_q8_prefill_threshold = 64;
    bool                tp_draft_shard          = false;
    std::vector<double> shard_weights;

    [[nodiscard]] bool operator==(const AutoTuneCandidate& o) const noexcept;
    [[nodiscard]] std::string compact_label() const;
};

struct AutoTuneProbeMetrics {
    double               decode_tok_s     = 0.0;
    double               tok_per_update   = 1.0;
    double               p50_ms           = 0.0;
    double               p99_ms           = 0.0;
    double               ttft_ms          = 0.0;
    uint64_t             vram_used_bytes  = 0u;
    uint64_t             vram_limit_bytes = 0u;
    bool                 outputs_finite   = true;
    bool                 vram_safe        = true;
    std::vector<int32_t> greedy_tokens;
    std::string          eval_error;
};

struct AutoTuneEvalRecord {
    uint32_t             trial_index   = 0u;
    std::string          phase_axis;
    AutoTuneCandidate    candidate{};
    AutoTuneProbeMetrics metrics{};
    bool                 accepted      = false;
    bool                 pruned        = false;
    std::string          reject_reason;
    double               speedup_pct   = 0.0;
};

struct AutoTuneConfig {
    std::string           hardware_signature;
    uint64_t              model_header_hash    = 0u;
    uint64_t              drafter_header_hash  = 0u;
    std::string           model_name;
    uint32_t              world_size           = 1u;
    bool                  has_drafter          = false;
    uint32_t              drafter_n_layers     = 0u;
    bool                  has_suffix_drafter   = false;
    bool                  quick_mode           = false;
    uint32_t              probe_decode_tokens  = 24u;
    uint32_t              probe_prompt_tokens  = 16u;
    double                prune_drop_threshold = 0.25; // Prune axis tail if >25% slower than best
    uint64_t              max_vram_bytes       = 0u;   // 0 = use evaluator's vram_limit_bytes
    std::filesystem::path config_dir;                  // Saves <config_dir>/tuned-profiles/<key>.json if non-empty
    AutoTuneCandidate     baseline{};
    // Optional custom search grids (empty = canonical defaults)
    std::vector<int32_t>  grid_draft_n_max;
    std::vector<double>   grid_tree_alpha;
    std::vector<double>   grid_tree_min_p;
    std::vector<int32_t>  grid_suffix_depth;
    std::vector<int32_t>  grid_gemm_split_k;
    std::vector<int32_t>  grid_tp_q8_prefill_threshold;
    std::vector<bool>     grid_tp_draft_shard;
};

struct AutoTuneReport {
    std::string                     hardware_signature;
    uint64_t                        model_header_hash   = 0u;
    uint64_t                        drafter_header_hash = 0u;
    std::string                     profile_key;
    std::filesystem::path           saved_profile_path;
    uint32_t                        disk_reloads        = 0u; // Always 0 for live tuning!
    uint32_t                        trials_evaluated    = 0u;
    uint32_t                        trials_pruned       = 0u;
    uint32_t                        trials_rejected     = 0u;
    AutoTuneEvalRecord              baseline{};
    AutoTuneEvalRecord              winner{};
    double                          speedup_pct         = 0.0;
    std::vector<AutoTuneEvalRecord> ranked_trials;
    core::TunedProfile              profile{};
};

using AutoTuneEvalFn = std::function<AutoTuneProbeMetrics(const AutoTuneCandidate&)>;

// Pure-C++ Zone 1 coordinate-descent auto-tuner with smart pruning, sanity guard & persistence.
[[nodiscard]] core::Result<AutoTuneReport> run_auto_tune(
    const AutoTuneConfig& cfg,
    const AutoTuneEvalFn& evaluator,
    const core::IFileSystem* fs = nullptr);

[[nodiscard]] core::TunedProfile build_tuned_profile(
    const AutoTuneConfig& cfg,
    const AutoTuneEvalRecord& baseline,
    const AutoTuneEvalRecord& winner);

[[nodiscard]] std::string format_auto_tune_report_text(const AutoTuneReport& report);
[[nodiscard]] std::string auto_tune_report_to_json(const AutoTuneReport& report);

// Creates a live zero-reload evaluator bound to an already-loaded GPU IModelRunner.
[[nodiscard]] AutoTuneEvalFn make_live_runner_evaluator(
    IModelRunner& runner,
    const vocab::Tokenizer* tokenizer,
    spec::SuffixDrafter* suffix_drafter,
    spec::CompositeDrafter* composite_drafter,
    const AutoTuneConfig& cfg);

// Applies the winning AutoTuneCandidate live onto runner + drafters (0 disk reloads).
void apply_candidate_live(
    IModelRunner& runner,
    spec::SuffixDrafter* suffix_drafter,
    spec::CompositeDrafter* composite_drafter,
    const AutoTuneCandidate& cand);

} // namespace valinor::engine::bench
