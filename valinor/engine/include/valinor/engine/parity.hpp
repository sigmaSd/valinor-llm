#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace valinor::engine {

// ---------------------------------------------------------------------------
// Deterministic Golden Parity Dump & Comparison Logic (Zone 1 Pure C++20)
//   Used by valinor-engine --parity-check and valinor-test-e2e (ADR-0009, ADR-0010).
// ---------------------------------------------------------------------------
struct TopLogprobEntry {
    int32_t token_id = -1;
    float   logprob  = 0.0f;
};

struct ParitySample {
    std::string                  model_name              = {};
    std::vector<int32_t>         prompt_tokens           = {};
    std::vector<int32_t>         generated_tokens        = {};
    std::vector<float>           first_step_logits       = {};
    std::vector<TopLogprobEntry> first_step_top_logprobs = {};
};

struct ParityThresholds {
    float  max_logit_diff       = 5e-2f;
    double min_cosine           = 0.999;
    bool   require_exact_tokens = true;
    bool   require_logits       = false;
    float  max_top_logprob_diff = 0.5f;
};

struct ParityComparisonResult {
    bool        passed                = false;
    size_t      tokens_compared       = 0;
    size_t      first_mismatch_index  = static_cast<size_t>(-1);
    bool        tokens_exact_match    = false;
    bool        logits_compared       = false;
    size_t      checked_logits        = 0;
    bool        top_logprobs_compared = false;
    size_t      checked_top_logprobs  = 0;
    bool        argmax_match          = true;
    int32_t     ref_argmax            = -1;
    int32_t     actual_argmax         = -1;
    float       max_abs_logit_diff    = 0.0f;
    float       mean_abs_logit_diff   = 0.0f;
    double      cosine_similarity     = 1.0;
    float       max_abs_logprob_diff  = 0.0f;
    float       mean_abs_logprob_diff = 0.0f;
    std::string summary;
};

[[nodiscard]] core::Result<ParityComparisonResult> compare_parity(
    const ParitySample& reference,
    const ParitySample& actual,
    const ParityThresholds& thresholds = {});

// Deterministic JSON or binary (.bin / .vpar) golden parity dump I/O (zero HTTP deps).
[[nodiscard]] core::Status save_parity_dump(
    const std::filesystem::path& path,
    const ParitySample& sample,
    const core::IFileSystem* fs = nullptr);

[[nodiscard]] core::Result<ParitySample> load_parity_dump(
    const std::filesystem::path& path,
    const core::IFileSystem* fs = nullptr);

// Parse comma-separated integer list (e.g. "1,2,3,4") for --prompt-ids.
[[nodiscard]] core::Result<std::vector<int32_t>> parse_token_id_csv(std::string_view csv);

// Parse comma-separated positive double list (e.g. "0.6,0.4") for --shard-weights.
[[nodiscard]] core::Result<std::vector<double>> parse_double_csv(std::string_view csv);

// Parse comma-separated file path list (e.g. "ref_2k.json,ref_8k.json") for --refs.
[[nodiscard]] core::Result<std::vector<std::filesystem::path>> parse_path_csv(std::string_view csv);

} // namespace valinor::engine
