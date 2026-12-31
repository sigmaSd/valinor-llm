#pragma once

#include "valinor/core/health_guard.hpp"
#include "valinor/core/result.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/spec/grammar_sampler.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/output_parser.hpp"
#include "valinor/server/reconfigure.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Multi-Protocol Request/Response & Control-Plane Formatters (ADR-0007, ADR-0009)
//   Pure C++20 Zone 1 logic backing:
//     - OpenAI: /v1/models, /v1/completions, /v1/chat/completions
//     - Anthropic: /v1/messages (thinking + tool_use + cache_control)
//     - OpenAI Responses: /v1/responses (input items + text.format + reasoning)
//     - Control Plane: /health, /metrics (Prometheus), /api/snapshot
// ---------------------------------------------------------------------------

inline constexpr uint32_t kUnlimitedMaxTokens = std::numeric_limits<uint32_t>::max();

enum class ApiProtocol : uint8_t {
    OpenAiCompletions     = 0,
    OpenAiChatCompletions = 1,
    AnthropicMessages     = 2,
    OpenAiResponses       = 3,
};

struct InferenceRequest {
    ApiProtocol                                protocol                 = ApiProtocol::OpenAiChatCompletions;
    std::string                                request_id;
    std::string                                model;
    std::string                                api_key_name             = "anonymous";
    std::string                                client_ip;
    std::string                                client_via;
    std::string                                client_site;
    std::string                                client_country;
    ApiKeyPriority                             priority                 = ApiKeyPriority::Normal;
    bool                                       stream                   = false;
    bool                                       is_chat                  = true;
    std::string                                raw_prompt;
    std::vector<int32_t>                       raw_prompt_tokens;
    ChatTemplateInput                          chat_input{};
    bool                                       has_ephemeral_cache_hint = false;
    bool                                       cache_prompt             = true;
    bool                                       has_vision_inputs        = false;
    std::vector<std::vector<uint8_t>>          images;
    uint32_t                                   max_tokens               = kUnlimitedMaxTokens;
    engine::spec::ExtendedSamplingConfig       sampling{};
    bool                                       has_explicit_seed        = false;
    std::vector<std::string>                   stop_sequences;
    std::optional<engine::spec::GrammarSpec>   grammar_spec;
    int32_t                                    reasoning_budget_tokens  = -1; // -1=unrestricted, 0=immediate end, >0=cap
    std::optional<uint32_t>                    loop_count_override;
    std::string                                tool_choice              = "auto";
};

struct TokenLogprobEntry {
    std::string token;
    int32_t     token_id = -1;
    float       logprob  = 0.0f;
    std::vector<std::pair<std::string, float>> top_alternatives;
};

struct InferenceResult {
    std::string                    request_id;
    std::string                    model;
    int64_t                        created_unix         = 0;
    std::string                    content;
    std::string                    reasoning_content;
    std::string                    commentary;
    std::vector<ToolCallDelta>     tool_calls;
    std::string                    finish_reason        = "stop"; // "stop" | "length" | "tool_calls"
    uint32_t                       prompt_tokens        = 0u;
    uint32_t                       completion_tokens    = 0u;
    uint32_t                       prefix_cached_tokens = 0u;
    double                         prompt_ms            = 0.0;
    double                         predicted_ms         = 0.0;
    uint64_t                       draft_tokens         = 0u; // guessed ahead
    uint64_t                       draft_accepted       = 0u; // of those, kept
    std::vector<TokenLogprobEntry> logprobs;
};

enum class SlotPhase : uint8_t {
    Idle    = 0,
    Prefill = 1,
    Decode  = 2,
};

[[nodiscard]] std::string_view slot_phase_name(SlotPhase phase) noexcept;

struct SlotSnapshot {
    uint32_t    slot_id              = 0u;
    SlotPhase   phase                = SlotPhase::Idle;
    std::string request_id;
    std::string api_key_name;
    uint32_t    prompt_tokens        = 0u;
    uint32_t    prompt_processed     = 0u;
    uint32_t    generated_tokens     = 0u;
    double      prompt_tok_per_s     = 0.0;
    double      decode_tok_per_s     = 0.0;
    double      spec_tok_per_upd     = 0.0;
    bool        has_vision           = false;
    uint32_t    prefix_cached_tokens = 0u;
    int64_t     t_start_epoch_ms     = 0;
    double      elapsed_s            = 0.0;
    double      ttft_s               = -1.0;
    uint32_t    vision_images        = 0u;
    std::string client_ip;
    std::string client_via;
    std::string client_site;
    std::string client_country;
};

enum class ModelState : uint8_t {
    Unloaded = 0,
    Loaded   = 1,
};

[[nodiscard]] std::string_view model_state_name(ModelState state) noexcept;

struct ModelLoadSpec {
    std::string                      model_path;
    std::string                      draft_model_path;
    std::string                      mmproj_path;
    std::string                      loop_adapter_path;
    std::string                      lora_path;
    float                            lora_scale = 1.0f;
    std::optional<uint32_t>          loop_count;
    std::optional<uint32_t>          loop_start;
    std::optional<uint32_t>          loop_end;
    std::optional<uint32_t>          loop_max_count;
    std::optional<engine::LoopKvMode> loop_kv_mode;
    std::optional<uint32_t>          ctx;
    std::optional<uint32_t>          tp;
    std::optional<uint32_t>          parallel;
    std::optional<std::string>       kv_k;
    std::optional<std::string>       kv_v;
    std::optional<bool>              kv_host_sparse;
    std::optional<uint32_t>          idle_unload_sec;
    bool                             force = false;
};

struct ModelStatusSnapshot {
    ModelState         state                  = ModelState::Unloaded;
    bool               model_loaded           = false;
    bool               idle_unloaded          = false;
    std::string        model_id;
    std::string        model_path;
    std::string        draft_model_path;
    std::string        mmproj_path;
    std::string        loop_adapter_path;
    bool               vision_loaded          = false;
    std::string        architecture;
    uint32_t           world_size             = 0u;
    engine::LoopConfig loop_config{};
    uint32_t           idle_unload_sec        = 0u;
    bool               auto_reload_on_request = true;
    double             idle_seconds           = 0.0;
    uint64_t           hot_swap_count         = 0u;
    uint64_t           idle_unload_count      = 0u;
    uint64_t           auto_reload_count      = 0u;
    uint64_t           vram_used_bytes        = 0u;
};

struct ServerMetricsSnapshot {
    bool                      model_loaded               = true;
    std::string               model_id;
    std::string               architecture;
    uint32_t                  world_size                 = 1u;
    uint32_t                  max_ctx                    = 0u;
    std::string               drafter_name;
    std::string               topology;
    uint32_t                  loop_count_active          = 1u;
    uint64_t                  hot_swap_count             = 0u;
    uint64_t                  idle_unload_count          = 0u;
    uint64_t                  auto_reload_count          = 0u;
    uint64_t                  requests_total             = 0u;
    uint64_t                  prompt_tokens_total        = 0u;
    uint64_t                  cached_tokens_total        = 0u;
    uint64_t                  generated_tokens_total     = 0u;
    double                    prompt_ms_total            = 0.0;
    double                    predicted_ms_total         = 0.0;
    uint64_t                  spec_accepted_tokens_total       = 0u;
    uint64_t                  spec_steps_total                 = 0u;
    uint64_t                  spec_drafted_tokens_total        = 0u;
    uint64_t                  spec_accepted_draft_tokens_total = 0u;
    uint32_t                  kv_blocks_used             = 0u;
    uint32_t                  kv_blocks_total            = 0u;
    uint64_t                  vram_used_bytes            = 0u;
    uint64_t                  vram_total_bytes           = 0u;
    uint64_t                  ram_used_bytes             = 0u;
    uint64_t                  prompt_cache_hits          = 0u;
    uint64_t                  prompt_cache_entries       = 0u;
    uint64_t                  prompt_cache_evictions     = 0u;
    uint64_t                  ephemeral_cache_hints      = 0u;
    uint64_t                  queued_requests            = 0u;
    uint32_t                  active_slots               = 0u;
    uint32_t                  active_draft_n_max         = 0u;
    uint32_t                  decode_deadline_ms         = 0u;
    double                    aggregate_decode_tok_per_s = 0.0;
    core::ThrottleLevel       thermal_throttle_level     = core::ThrottleLevel::Normal;
    bool                      thermal_throttle_active    = false;
    double                    max_temp_c                 = 0.0;
    bool                      temp_available             = false;
    double                    vram_pressure_ratio        = 0.0;
    bool                      vram_pressure_available    = false;
    uint64_t                  os_vram_used_bytes         = 0u;
    uint64_t                  os_vram_total_bytes        = 0u;
    uint64_t                  vram_baseline_bytes        = 0u;
    uint64_t                  quota_rejections_total     = 0u;
    uint64_t                  batched_decode_steps_total = 0u;
    uint64_t                  prefill_interleaves_total  = 0u;

    // Tiered RAM/Disk KV cache & System Prompt Learning telemetry (WP 1B.4 / ADR-0009)
    uint64_t                  cache_ram_used_bytes             = 0u;
    uint64_t                  cache_ram_budget_bytes           = 0u;
    uint64_t                  cache_ram_entries                = 0u;
    uint64_t                  cache_ram_hits_total             = 0u;
    uint64_t                  cache_ram_evictions_total        = 0u;
    uint64_t                  cache_disk_used_bytes            = 0u;
    uint64_t                  cache_disk_budget_bytes          = 0u;
    uint64_t                  cache_disk_entries               = 0u;
    uint64_t                  cache_disk_hits_total            = 0u;
    uint64_t                  cache_disk_writes_bytes_total          = 0u;
    uint64_t                  cache_disk_pinned_writes_bytes_total   = 0u;
    uint64_t                  cache_disk_unpinned_writes_bytes_total = 0u;
    uint64_t                  cache_disk_evictions_total             = 0u;
    uint64_t                  cache_disk_corrupt_skipped_total       = 0u;
    uint64_t                  cache_disk_incompatible_skipped_total  = 0u;
    uint64_t                  learned_prefixes_pinned          = 0u;
    uint64_t                  learned_prefixes_prewarmed       = 0u;
    uint64_t                  learned_prefix_hits_total        = 0u;

    // Multimodal Vision Encoder & SHA-256 RAM Cache telemetry (WP 1B.6)
    bool                      vision_loaded                    = false;
    uint64_t                  vision_encodes_total             = 0u;
    uint64_t                  vision_cache_hits_total          = 0u;
    uint64_t                  vision_gpu_resident_bytes        = 0u;
    uint64_t                  vision_gpu_leases_total          = 0u;
    uint64_t                  vision_cache_entries             = 0u;
    uint64_t                  vision_cache_used_bytes          = 0u;
    uint64_t                  vision_cache_budget_bytes        = 0u;

    std::vector<SlotSnapshot> slots;
    std::optional<engine::bench::RooflineSnapshot> roofline_profile;
};

// --- Pure Request Parsers ---
[[nodiscard]] core::Result<InferenceRequest> parse_openai_completions_request(
    const nlohmann::json& body,
    const RuntimeConfigSnapshot& defaults,
    std::string_view default_model);

[[nodiscard]] core::Result<InferenceRequest> parse_openai_chat_request(
    const nlohmann::json& body,
    const RuntimeConfigSnapshot& defaults,
    std::string_view default_model);

[[nodiscard]] core::Result<InferenceRequest> parse_anthropic_messages_request(
    const nlohmann::json& body,
    const RuntimeConfigSnapshot& defaults,
    std::string_view default_model);

[[nodiscard]] core::Result<InferenceRequest> parse_openai_responses_request(
    const nlohmann::json& body,
    const RuntimeConfigSnapshot& defaults,
    std::string_view default_model);

// --- Pure Non-Streaming Response Formatters ---
[[nodiscard]] nlohmann::json format_openai_completions_json(const InferenceResult& res);
[[nodiscard]] nlohmann::json format_openai_chat_json(const InferenceResult& res);
[[nodiscard]] nlohmann::json format_anthropic_message_json(const InferenceResult& res);
[[nodiscard]] nlohmann::json format_openai_responses_json(const InferenceResult& res);

// --- Pure SSE Streaming Frame Formatters ---
[[nodiscard]] std::string format_sse_data(const nlohmann::json& payload);
[[nodiscard]] std::string format_sse_event(std::string_view event_name, const nlohmann::json& payload);
[[nodiscard]] std::string format_openai_completion_chunk(
    std::string_view request_id,
    std::string_view model,
    int64_t created_unix,
    std::string_view text_delta,
    const std::optional<std::string>& finish_reason = std::nullopt,
    const InferenceResult* final_usage = nullptr);

[[nodiscard]] std::string format_openai_chat_chunk(
    std::string_view request_id,
    std::string_view model,
    int64_t created_unix,
    const nlohmann::json& delta_obj,
    const std::optional<std::string>& finish_reason = std::nullopt,
    const InferenceResult* final_usage = nullptr);

// --- Control-Plane Parsers & Formatters ---
[[nodiscard]] core::Result<ModelLoadSpec> parse_model_load_spec(const nlohmann::json& body);
[[nodiscard]] nlohmann::json              format_model_status_json(const ModelStatusSnapshot& st);

[[nodiscard]] nlohmann::json format_health_json(
    std::string_view model_id,
    std::string_view architecture,
    uint32_t world_size,
    bool model_loaded = true);

[[nodiscard]] nlohmann::json format_models_json(
    std::string_view model_id,
    std::string_view architecture,
    uint32_t max_ctx,
    int64_t created_unix,
    bool model_loaded = true);

[[nodiscard]] std::string format_prometheus_metrics(const ServerMetricsSnapshot& m);
[[nodiscard]] nlohmann::json format_snapshot_json(const ServerMetricsSnapshot& m);
[[nodiscard]] nlohmann::json format_error_json(std::string_view error_type, std::string_view message);

} // namespace valinor::server
