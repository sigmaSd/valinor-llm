#include "valinor/server/protocol.hpp"

#include "valinor/engine/vision/image_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <string>

namespace valinor::server {

namespace {

nlohmann::ordered_json to_ordered(const nlohmann::json& j) {
    return nlohmann::ordered_json::parse(j.dump());
}

void apply_default_sampling(
    InferenceRequest& req,
    const RuntimeConfigSnapshot& defaults) {
    auto& dst = req.sampling;
    dst.base.temperature       = defaults.default_temp;
    dst.base.top_p             = defaults.default_top_p;
    dst.base.top_k             = defaults.default_top_k;
    dst.base.min_p             = defaults.default_min_p;
    dst.base.typical_p         = defaults.default_typical_p;
    dst.base.repeat_penalty    = defaults.default_repeat_penalty;
    dst.base.repeat_last_n     = defaults.default_repeat_last_n;
    dst.base.presence_penalty  = defaults.default_presence_penalty;
    dst.base.frequency_penalty = defaults.default_frequency_penalty;
    dst.dry_multiplier         = defaults.default_dry_multiplier;
    dst.xtc_probability        = defaults.default_xtc_probability;
    if (defaults.default_seed >= 0) {
        dst.base.rng_seed     = static_cast<uint64_t>(defaults.default_seed);
        req.has_explicit_seed = true;
    } else {
        dst.base.rng_seed     = 0u;
        req.has_explicit_seed = false;
    }
}

core::Status parse_common_sampling(
    const nlohmann::json& body,
    InferenceRequest& req) {
    if (body.contains("temperature") && body["temperature"].is_number()) {
        req.sampling.base.temperature = std::max(0.0f, body["temperature"].get<float>());
    }
    if (body.contains("top_p") && body["top_p"].is_number()) {
        req.sampling.base.top_p = std::clamp(body["top_p"].get<float>(), 0.0f, 1.0f);
    }
    if (body.contains("top_k") && body["top_k"].is_number_integer()) {
        req.sampling.base.top_k = std::max(0, body["top_k"].get<int32_t>());
    }
    if (body.contains("min_p") && body["min_p"].is_number()) {
        req.sampling.base.min_p = std::clamp(body["min_p"].get<float>(), 0.0f, 1.0f);
    }
    if (body.contains("typical_p") && body["typical_p"].is_number()) {
        const float tp = body["typical_p"].get<float>();
        req.sampling.base.typical_p = (tp > 0.0f) ? std::min(1.0f, tp) : 1.0f;
    }
    if (body.contains("repeat_penalty") && body["repeat_penalty"].is_number()) {
        req.sampling.base.repeat_penalty = std::max(0.1f, body["repeat_penalty"].get<float>());
    }
    if (body.contains("repeat_last_n") && body["repeat_last_n"].is_number_integer()) {
        req.sampling.base.repeat_last_n = std::max<int32_t>(-1, static_cast<int32_t>(body["repeat_last_n"].get<int64_t>()));
    }
    if (body.contains("presence_penalty") && body["presence_penalty"].is_number()) {
        req.sampling.base.presence_penalty = body["presence_penalty"].get<float>();
    }
    if (body.contains("frequency_penalty") && body["frequency_penalty"].is_number()) {
        req.sampling.base.frequency_penalty = body["frequency_penalty"].get<float>();
    }
    if (body.contains("dry_multiplier") && body["dry_multiplier"].is_number()) {
        req.sampling.dry_multiplier = std::max(0.0f, body["dry_multiplier"].get<float>());
    }
    if (body.contains("xtc_probability") && body["xtc_probability"].is_number()) {
        req.sampling.xtc_probability = std::clamp(body["xtc_probability"].get<float>(), 0.0f, 1.0f);
    }
    if (body.contains("seed") && body["seed"].is_number_integer()) {
        const int64_t sd = body["seed"].get<int64_t>();
        if (sd >= 0) {
            req.sampling.base.rng_seed = static_cast<uint64_t>(sd);
            req.has_explicit_seed      = true;
        } else {
            req.has_explicit_seed      = false;
        }
    }
    if (body.contains("stream") && body["stream"].is_boolean()) {
        req.stream = body["stream"].get<bool>();
    }
    if (body.contains("cache_prompt") && !body["cache_prompt"].is_null()) {
        if (!body["cache_prompt"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "cache_prompt must be boolean");
        }
        req.cache_prompt = body["cache_prompt"].get<bool>();
    }
    if (body.contains("loop_count") && !body["loop_count"].is_null()) {
        if (!body["loop_count"].is_number_integer() || body["loop_count"].get<int64_t>() < 1) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop_count must be >= 1");
        }
        req.loop_count_override = static_cast<uint32_t>(body["loop_count"].get<int64_t>());
    }
    if (body.contains("valinor") && !body["valinor"].is_null()) {
        if (!body["valinor"].is_object()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "valinor extension must be a JSON object");
        }
        const auto& vext = body["valinor"];
        if (vext.contains("loop_count") && !vext["loop_count"].is_null()) {
            if (!vext["loop_count"].is_number_integer() || vext["loop_count"].get<int64_t>() < 1) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "valinor.loop_count must be >= 1");
            }
            req.loop_count_override = static_cast<uint32_t>(vext["loop_count"].get<int64_t>());
        }
    }
    if (body.contains("logit_bias") && body["logit_bias"].is_object()) {
        for (auto it = body["logit_bias"].begin(); it != body["logit_bias"].end(); ++it) {
            if (!it.value().is_number()) continue;
            try {
                const int32_t tid = std::stoi(it.key());
                req.sampling.logit_bias[tid] = it.value().get<float>();
            } catch (...) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "invalid token id in logit_bias: " + it.key());
            }
        }
    }
    if (body.contains("logprobs")) {
        if (body["logprobs"].is_boolean() && body["logprobs"].get<bool>()) {
            req.sampling.top_logprobs = std::max<uint32_t>(req.sampling.top_logprobs, 1u);
        } else if (body["logprobs"].is_number_integer() && body["logprobs"].get<int64_t>() > 0) {
            req.sampling.top_logprobs = static_cast<uint32_t>(
                std::min<int64_t>(body["logprobs"].get<int64_t>(), 20));
        }
    }
    if (body.contains("top_logprobs") && body["top_logprobs"].is_number_integer() &&
        body["top_logprobs"].get<int64_t>() > 0) {
        req.sampling.top_logprobs = static_cast<uint32_t>(
            std::min<int64_t>(body["top_logprobs"].get<int64_t>(), 20));
    }
    if (body.contains("stop")) {
        if (body["stop"].is_string()) {
            const std::string s = body["stop"].get<std::string>();
            if (!s.empty()) req.stop_sequences.push_back(s);
        } else if (body["stop"].is_array()) {
            for (const auto& item : body["stop"]) {
                if (item.is_string()) {
                    const std::string s = item.get<std::string>();
                    if (!s.empty()) req.stop_sequences.push_back(s);
                }
            }
        }
    }
    return core::Status::Ok();
}

core::Status parse_response_format_grammar(
    const nlohmann::json& rf,
    InferenceRequest& req) {
    if (!rf.is_object()) {
        return core::Status::Ok();
    }
    req.chat_input.response_format = to_ordered(rf);
    const std::string type = rf.value("type", std::string{});
    if (type == "json_object") {
        req.grammar_spec = engine::spec::GrammarSpec::json_builtin();
    } else if (type == "json_schema") {
        const nlohmann::json* schema_obj = nullptr;
        if (rf.contains("json_schema") && rf["json_schema"].is_object() &&
            rf["json_schema"].contains("schema") && rf["json_schema"]["schema"].is_object()) {
            schema_obj = &rf["json_schema"]["schema"];
        } else if (rf.contains("schema") && rf["schema"].is_object()) {
            schema_obj = &rf["schema"];
        }
        if (schema_obj == nullptr) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "response_format json_schema missing schema object");
        }
        req.grammar_spec = engine::spec::GrammarSpec::json_schema(schema_obj->dump());
    }
    return core::Status::Ok();
}

nlohmann::json build_timings_json(const InferenceResult& res) {
    const uint32_t uncached_prompt =
        (res.prompt_tokens > res.prefix_cached_tokens)
            ? (res.prompt_tokens - res.prefix_cached_tokens)
            : 0u;
    const double prompt_per_sec =
        (res.prompt_ms > 0.0 && uncached_prompt > 0u)
            ? (static_cast<double>(uncached_prompt) * 1000.0 / res.prompt_ms)
            : 0.0;
    const double pred_per_sec =
        (res.predicted_ms > 0.0) ? (static_cast<double>(res.completion_tokens) * 1000.0 / res.predicted_ms) : 0.0;
    const double pred_per_tok_ms =
        (res.completion_tokens > 0u) ? (res.predicted_ms / static_cast<double>(res.completion_tokens)) : 0.0;
    nlohmann::json timings{
        {"cache_n",                res.prefix_cached_tokens},
        {"prompt_n",               uncached_prompt},
        {"prompt_ms",              res.prompt_ms},
        {"prompt_per_second",      prompt_per_sec},
        {"predicted_n",            res.completion_tokens},
        {"predicted_ms",           res.predicted_ms},
        {"predicted_per_token_ms", pred_per_tok_ms},
        {"predicted_per_second",   pred_per_sec},
    };
    if (res.draft_tokens > 0u) {
        timings["draft_n"]          = res.draft_tokens;
        timings["draft_n_accepted"] = res.draft_accepted;
    }
    return timings;
}

std::string map_anthropic_stop_reason(std::string_view finish_reason) {
    if (finish_reason == "tool_calls") return "tool_use";
    if (finish_reason == "length")     return "max_tokens";
    return "end_turn";
}

core::Result<std::vector<uint8_t>> extract_openai_image_bytes(const nlohmann::json& part) {
    std::string uri;
    if (part.contains("image_url")) {
        const auto& iu = part["image_url"];
        if (iu.is_string()) {
            uri = iu.get<std::string>();
        } else if (iu.is_object() && iu.contains("url") && iu["url"].is_string()) {
            uri = iu["url"].get<std::string>();
        }
    } else if (part.contains("url") && part["url"].is_string()) {
        uri = part["url"].get<std::string>();
    }
    if (uri.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "image part missing image_url data URI");
    }
    auto parsed = engine::vision::parse_image_data_uri(uri);
    if (!parsed.ok()) {
        return parsed.status();
    }
    return parsed;
}

core::Result<std::vector<uint8_t>> extract_anthropic_image_bytes(const nlohmann::json& blk) {
    if (!blk.contains("source") || !blk["source"].is_object()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "anthropic image block missing source object");
    }
    const auto& src = blk["source"];
    const std::string stype = src.value("type", std::string{});
    if (stype == "base64") {
        if (!src.contains("data") || !src["data"].is_string()) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "anthropic base64 image missing data string");
        }
        return engine::vision::decode_base64(src["data"].get<std::string>());
    }
    if (stype == "url" && src.contains("url") && src["url"].is_string()) {
        auto parsed = engine::vision::parse_image_data_uri(src["url"].get<std::string>());
        if (!parsed.ok()) {
            return parsed.status();
        }
        return parsed;
    }
    return core::Status::Error(
        core::ErrorCode::InvalidArgument,
        "unsupported anthropic image source type: " + stype);
}

uint32_t parse_optional_max_tokens(
    const nlohmann::json& body,
    std::initializer_list<const char*> keys,
    uint32_t min_nonneg) noexcept {
    for (const char* key : keys) {
        if (body.contains(key) && body[key].is_number_integer()) {
            const int64_t val = body[key].get<int64_t>();
            if (val < 0) {
                return kUnlimitedMaxTokens;
            }
            const uint64_t uval = static_cast<uint64_t>(val);
            const uint64_t lo   = static_cast<uint64_t>(min_nonneg);
            const uint64_t hi   = static_cast<uint64_t>(kUnlimitedMaxTokens);
            return static_cast<uint32_t>(std::clamp(uval, lo, hi));
        }
    }
    return kUnlimitedMaxTokens;
}

} // namespace

std::string_view model_state_name(ModelState state) noexcept {
    switch (state) {
        case ModelState::Unloaded: return "unloaded";
        case ModelState::Loaded:   return "loaded";
    }
    return "unloaded";
}

std::string_view slot_phase_name(SlotPhase phase) noexcept {
    switch (phase) {
        case SlotPhase::Idle:    return "idle";
        case SlotPhase::Prefill: return "prefill";
        case SlotPhase::Decode:  return "decode";
    }
    return "idle";
}

core::Result<InferenceRequest> parse_openai_completions_request(
    const nlohmann::json& body,
    const RuntimeConfigSnapshot& defaults,
    std::string_view default_model) {
    if (!body.is_object()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "request body must be a JSON object");
    }
    if (!body.contains("prompt")) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "missing required field: prompt");
    }

    InferenceRequest req{};
    req.protocol = ApiProtocol::OpenAiCompletions;
    req.is_chat  = false;
    req.model    = body.value("model", std::string(default_model));
    apply_default_sampling(req, defaults);

    const auto& p = body["prompt"];
    if (p.is_string()) {
        req.raw_prompt = p.get<std::string>();
    } else if (p.is_array() && !p.empty()) {
        if (p[0].is_number_integer()) {
            req.raw_prompt_tokens.reserve(p.size());
            for (const auto& tok : p) {
                if (!tok.is_number_integer()) {
                    return core::Status::Error(core::ErrorCode::InvalidArgument, "prompt token array must contain integers");
                }
                req.raw_prompt_tokens.push_back(tok.get<int32_t>());
            }
        } else if (p[0].is_string()) {
            req.raw_prompt = p[0].get<std::string>();
        } else {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "unsupported prompt array element type");
        }
    } else {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "prompt must be a string or non-empty array");
    }

    req.max_tokens = parse_optional_max_tokens(body, {"max_tokens", "n_predict"}, 0u);

    if (auto st = parse_common_sampling(body, req); !st.ok()) {
        return st;
    }
    if (body.contains("response_format")) {
        if (auto st = parse_response_format_grammar(body["response_format"], req); !st.ok()) {
            return st;
        }
    } else if (body.contains("json_schema") && body["json_schema"].is_object()) {
        req.grammar_spec = engine::spec::GrammarSpec::json_schema(body["json_schema"].dump());
    }

    return req;
}

core::Result<InferenceRequest> parse_openai_chat_request(
    const nlohmann::json& body,
    const RuntimeConfigSnapshot& defaults,
    std::string_view default_model) {
    if (!body.is_object()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "request body must be a JSON object");
    }
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "messages must be a non-empty array");
    }

    InferenceRequest req{};
    req.protocol                = ApiProtocol::OpenAiChatCompletions;
    req.is_chat                 = true;
    req.model                   = body.value("model", std::string(default_model));
    req.reasoning_budget_tokens = defaults.reasoning_budget;
    apply_default_sampling(req, defaults);

    nlohmann::ordered_json norm_msgs = nlohmann::ordered_json::array();
    for (const auto& m : body["messages"]) {
        if (!m.is_object()) {
            norm_msgs.push_back(to_ordered(m));
            continue;
        }
        nlohmann::ordered_json om = to_ordered(m);
        if (m.contains("content") && m["content"].is_array()) {
            nlohmann::ordered_json norm_parts = nlohmann::ordered_json::array();
            for (const auto& part : m["content"]) {
                if (!part.is_object()) {
                    continue;
                }
                const std::string ptype = part.value("type", std::string{});
                if (ptype == "image_url" || ptype == "input_image" || ptype == "image") {
                    auto img_res = extract_openai_image_bytes(part);
                    if (!img_res.ok()) {
                        return img_res.status();
                    }
                    req.images.push_back(std::move(img_res.value()));
                    req.has_vision_inputs = true;
                    norm_parts.push_back(nlohmann::ordered_json{{"type", "image"}});
                } else {
                    norm_parts.push_back(to_ordered(part));
                }
            }
            om["content"] = std::move(norm_parts);
        }
        norm_msgs.push_back(std::move(om));
    }

    req.chat_input.messages              = std::move(norm_msgs);
    req.chat_input.add_generation_prompt = true;
    req.chat_input.reasoning_mode        = defaults.reasoning;
    req.chat_input.reasoning_preserve    = defaults.reasoning_preserve;
    req.chat_input.reasoning_effort      = body.value("reasoning_effort", defaults.reasoning_effort);
    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        req.chat_input.reasoning_mode = body["enable_thinking"].get<bool>() ? "on" : "off";
    }
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& ctk = body["chat_template_kwargs"];
        if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_boolean()) {
            req.chat_input.reasoning_mode = ctk["enable_thinking"].get<bool>() ? "on" : "off";
        }
        if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
            req.chat_input.reasoning_effort = ctk["reasoning_effort"].get<std::string>();
        }
    }

    if (body.contains("reasoning_budget") && body["reasoning_budget"].is_number_integer()) {
        const int64_t rb = body["reasoning_budget"].get<int64_t>();
        if (rb >= -1 && rb <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            req.reasoning_budget_tokens = static_cast<int32_t>(rb);
        }
    }
    if (body.contains("tools") && body["tools"].is_array()) {
        req.chat_input.tools = to_ordered(body["tools"]);
    }
    if (body.contains("tool_choice") && body["tool_choice"].is_string()) {
        req.tool_choice = body["tool_choice"].get<std::string>();
    }
    req.max_tokens = parse_optional_max_tokens(body, {"max_completion_tokens", "max_tokens", "n_predict"}, 0u);

    if (auto st = parse_common_sampling(body, req); !st.ok()) {
        return st;
    }
    if (body.contains("response_format")) {
        if (auto st = parse_response_format_grammar(body["response_format"], req); !st.ok()) {
            return st;
        }
    }
    return req;
}

core::Result<InferenceRequest> parse_anthropic_messages_request(
    const nlohmann::json& body,
    const RuntimeConfigSnapshot& defaults,
    std::string_view default_model) {
    if (!body.is_object()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "request body must be a JSON object");
    }
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "messages must be a non-empty array");
    }

    InferenceRequest req{};
    req.protocol                = ApiProtocol::AnthropicMessages;
    req.is_chat                 = true;
    req.model                   = body.value("model", std::string(default_model));
    req.reasoning_budget_tokens = defaults.reasoning_budget;
    apply_default_sampling(req, defaults);

    req.max_tokens = parse_optional_max_tokens(body, {"max_tokens"}, 1u);

    nlohmann::ordered_json msgs = nlohmann::ordered_json::array();

    // Translate Anthropic `system` (string OR array of blocks with cache_control)
    if (body.contains("system")) {
        const auto& sys = body["system"];
        if (sys.is_string()) {
            msgs.push_back(nlohmann::ordered_json{
                {"role", "system"},
                {"content", sys.get<std::string>()},
            });
        } else if (sys.is_array()) {
            std::string combined;
            for (const auto& blk : sys) {
                if (!blk.is_object()) continue;
                if (blk.contains("cache_control") && blk["cache_control"].is_object() &&
                    blk["cache_control"].value("type", std::string{}) == "ephemeral") {
                    req.has_ephemeral_cache_hint = true;
                }
                if (blk.contains("text") && blk["text"].is_string()) {
                    if (!combined.empty()) combined += "\n\n";
                    combined += blk["text"].get<std::string>();
                }
            }
            if (!combined.empty()) {
                msgs.push_back(nlohmann::ordered_json{
                    {"role", "system"},
                    {"content", combined},
                });
            }
        }
    }

    // Translate Anthropic messages (text, thinking, tool_use, tool_result)
    for (const auto& m : body["messages"]) {
        if (!m.is_object()) continue;
        const std::string role = m.value("role", std::string("user"));
        if (!m.contains("content") || m["content"].is_string()) {
            msgs.push_back(nlohmann::ordered_json{
                {"role", role},
                {"content", m.contains("content") ? m["content"].get<std::string>() : std::string{}},
            });
            continue;
        }
        if (!m["content"].is_array()) {
            continue;
        }

        std::string text_accum;
        std::string thinking_accum;
        nlohmann::ordered_json content_parts = nlohmann::ordered_json::array();
        bool has_msg_images = false;
        nlohmann::ordered_json tool_calls = nlohmann::ordered_json::array();
        std::vector<nlohmann::ordered_json> tool_results;

        for (const auto& blk : m["content"]) {
            if (!blk.is_object()) continue;
            if (blk.contains("cache_control") && blk["cache_control"].is_object() &&
                blk["cache_control"].value("type", std::string{}) == "ephemeral") {
                req.has_ephemeral_cache_hint = true;
            }
            const std::string btype = blk.value("type", std::string{});
            if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                const std::string t = blk["text"].get<std::string>();
                text_accum += t;
                content_parts.push_back(nlohmann::ordered_json{{"type", "text"}, {"text", t}});
            } else if (btype == "image") {
                auto img_res = extract_anthropic_image_bytes(blk);
                if (!img_res.ok()) {
                    return img_res.status();
                }
                req.images.push_back(std::move(img_res.value()));
                req.has_vision_inputs = true;
                has_msg_images        = true;
                content_parts.push_back(nlohmann::ordered_json{{"type", "image"}});
            } else if (btype == "thinking" && blk.contains("thinking") && blk["thinking"].is_string()) {
                thinking_accum += blk["thinking"].get<std::string>();
            } else if (btype == "tool_use") {
                nlohmann::ordered_json input_obj =
                    blk.contains("input") ? to_ordered(blk["input"]) : nlohmann::ordered_json::object();
                tool_calls.push_back(nlohmann::ordered_json{
                    {"id", blk.value("id", std::string("call_0"))},
                    {"type", "function"},
                    {"function", {
                        {"name", blk.value("name", std::string{})},
                        {"arguments", std::move(input_obj)},
                    }},
                });
            } else if (btype == "tool_result") {
                std::string result_text;
                if (blk.contains("content")) {
                    if (blk["content"].is_string()) {
                        result_text = blk["content"].get<std::string>();
                    } else if (blk["content"].is_array()) {
                        for (const auto& part : blk["content"]) {
                            if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                                result_text += part["text"].get<std::string>();
                            }
                        }
                    } else {
                        result_text = blk["content"].dump();
                    }
                }
                tool_results.push_back(nlohmann::ordered_json{
                    {"role", "tool"},
                    {"tool_call_id", blk.value("tool_call_id", std::string{})},
                    {"content", std::move(result_text)},
                });
            }
        }

        for (auto& tr : tool_results) {
            msgs.push_back(std::move(tr));
        }
        if (has_msg_images || !text_accum.empty() || !thinking_accum.empty() || !tool_calls.empty() || tool_results.empty()) {
            nlohmann::ordered_json cm = nlohmann::ordered_json::object();
            cm["role"]    = role;
            cm["content"] = has_msg_images ? std::move(content_parts) : nlohmann::ordered_json(text_accum);
            if (!thinking_accum.empty()) {
                cm["reasoning_content"] = thinking_accum;
            }
            if (!tool_calls.empty()) {
                cm["tool_calls"] = std::move(tool_calls);
            }
            msgs.push_back(std::move(cm));
        }
    }

    req.chat_input.messages              = std::move(msgs);
    req.chat_input.add_generation_prompt = true;
    req.chat_input.reasoning_mode        = defaults.reasoning;
    req.chat_input.reasoning_preserve    = defaults.reasoning_preserve;
    req.chat_input.reasoning_effort      = defaults.reasoning_effort;

    // Translate Anthropic `tools` ({name, description, input_schema})
    if (body.contains("tools") && body["tools"].is_array()) {
        nlohmann::ordered_json tools = nlohmann::ordered_json::array();
        for (const auto& t : body["tools"]) {
            if (!t.is_object()) continue;
            nlohmann::ordered_json params =
                t.contains("input_schema") ? to_ordered(t["input_schema"]) : nlohmann::ordered_json::object();
            tools.push_back(nlohmann::ordered_json{
                {"type", "function"},
                {"function", {
                    {"name", t.value("name", std::string{})},
                    {"description", t.value("description", std::string{})},
                    {"parameters", std::move(params)},
                }},
            });
        }
        req.chat_input.tools = std::move(tools);
    }

    // Translate Anthropic `thinking: {"type":"enabled", "budget_tokens": N}`
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const auto& th = body["thinking"];
        const std::string ttype = th.value("type", std::string{});
        if (ttype == "enabled") {
            req.chat_input.reasoning_mode = "on";
            if (th.contains("budget_tokens") && th["budget_tokens"].is_number_integer() &&
                th["budget_tokens"].get<int64_t>() > 0) {
                const int64_t bt = std::min<int64_t>(
                    th["budget_tokens"].get<int64_t>(),
                    static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
                req.reasoning_budget_tokens = static_cast<int32_t>(bt);
                if (req.reasoning_budget_tokens <= 256) {
                    req.chat_input.reasoning_effort = "low";
                } else if (req.reasoning_budget_tokens <= 1024) {
                    req.chat_input.reasoning_effort = "medium";
                } else {
                    req.chat_input.reasoning_effort = "high";
                }
            } else {
                req.reasoning_budget_tokens = -1;
            }
        } else if (ttype == "disabled") {
            req.chat_input.reasoning_mode   = "off";
            req.chat_input.reasoning_effort = "low";
            req.reasoning_budget_tokens     = 0;
        }
    }

    if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
        for (const auto& s : body["stop_sequences"]) {
            if (s.is_string() && !s.get<std::string>().empty()) {
                req.stop_sequences.push_back(s.get<std::string>());
            }
        }
    }

    if (auto st = parse_common_sampling(body, req); !st.ok()) {
        return st;
    }
    return req;
}

core::Result<InferenceRequest> parse_openai_responses_request(
    const nlohmann::json& body,
    const RuntimeConfigSnapshot& defaults,
    std::string_view default_model) {
    if (!body.is_object()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "request body must be a JSON object");
    }
    if (!body.contains("input")) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "missing required field: input");
    }

    InferenceRequest req{};
    req.protocol                = ApiProtocol::OpenAiResponses;
    req.is_chat                 = true;
    req.model                   = body.value("model", std::string(default_model));
    req.reasoning_budget_tokens = defaults.reasoning_budget;
    apply_default_sampling(req, defaults);

    nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
    if (body.contains("instructions") && body["instructions"].is_string() &&
        !body["instructions"].get<std::string>().empty()) {
        msgs.push_back(nlohmann::ordered_json{
            {"role", "system"},
            {"content", body["instructions"].get<std::string>()},
        });
    }

    const auto& inp = body["input"];
    if (inp.is_string()) {
        msgs.push_back(nlohmann::ordered_json{
            {"role", "user"},
            {"content", inp.get<std::string>()},
        });
    } else if (inp.is_array()) {
        for (const auto& item : inp) {
            if (item.is_string()) {
                msgs.push_back(nlohmann::ordered_json{
                    {"role", "user"},
                    {"content", item.get<std::string>()},
                });
                continue;
            }
            if (!item.is_object()) continue;
            const std::string itype = item.value("type", std::string("message"));
            if (itype == "function_call_output") {
                msgs.push_back(nlohmann::ordered_json{
                    {"role", "tool"},
                    {"tool_call_id", item.value("call_id", std::string{})},
                    {"content", item.value("output", std::string{})},
                });
                continue;
            }
            if (itype == "input_image") {
                auto img_res = extract_openai_image_bytes(item);
                if (!img_res.ok()) {
                    return img_res.status();
                }
                req.images.push_back(std::move(img_res.value()));
                req.has_vision_inputs = true;
                msgs.push_back(nlohmann::ordered_json{
                    {"role", "user"},
                    {"content", nlohmann::ordered_json::array({nlohmann::ordered_json{{"type", "image"}}})},
                });
                continue;
            }
            const std::string role = item.value("role", std::string("user"));
            std::string text;
            nlohmann::ordered_json parts = nlohmann::ordered_json::array();
            bool has_item_images = false;
            if (item.contains("content")) {
                if (item["content"].is_string()) {
                    text = item["content"].get<std::string>();
                } else if (item["content"].is_array()) {
                    for (const auto& part : item["content"]) {
                        if (!part.is_object()) continue;
                        const std::string ptype = part.value("type", std::string{});
                        if (ptype == "input_image" || ptype == "image_url" || ptype == "image") {
                            auto img_res = extract_openai_image_bytes(part);
                            if (!img_res.ok()) {
                                return img_res.status();
                            }
                            req.images.push_back(std::move(img_res.value()));
                            req.has_vision_inputs = true;
                            has_item_images       = true;
                            parts.push_back(nlohmann::ordered_json{{"type", "image"}});
                        } else if (part.contains("text") && part["text"].is_string()) {
                            const std::string t = part["text"].get<std::string>();
                            text += t;
                            parts.push_back(nlohmann::ordered_json{{"type", "text"}, {"text", t}});
                        }
                    }
                }
            }
            msgs.push_back(nlohmann::ordered_json{
                {"role", role},
                {"content", has_item_images ? std::move(parts) : nlohmann::ordered_json(std::move(text))},
            });
        }
    } else {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "input must be a string or array");
    }

    if (msgs.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "responses input produced zero messages");
    }

    req.chat_input.messages              = std::move(msgs);
    req.chat_input.add_generation_prompt = true;
    req.chat_input.reasoning_mode        = defaults.reasoning;
    req.chat_input.reasoning_preserve    = defaults.reasoning_preserve;
    req.chat_input.reasoning_effort      = defaults.reasoning_effort;

    if (body.contains("reasoning") && body["reasoning"].is_object()) {
        if (body["reasoning"].contains("effort") && body["reasoning"]["effort"].is_string()) {
            req.chat_input.reasoning_effort = body["reasoning"]["effort"].get<std::string>();
        }
    }
    if (body.contains("tools") && body["tools"].is_array()) {
        nlohmann::ordered_json tools = nlohmann::ordered_json::array();
        for (const auto& t : body["tools"]) {
            if (!t.is_object()) continue;
            if (t.contains("function") && t["function"].is_object()) {
                tools.push_back(to_ordered(t));
            } else {
                tools.push_back(nlohmann::ordered_json{
                    {"type", "function"},
                    {"function", {
                        {"name", t.value("name", std::string{})},
                        {"description", t.value("description", std::string{})},
                        {"parameters", t.contains("parameters") ? to_ordered(t["parameters"]) : nlohmann::ordered_json::object()},
                    }},
                });
            }
        }
        req.chat_input.tools = std::move(tools);
    }
    if (body.contains("text") && body["text"].is_object() && body["text"].contains("format")) {
        if (auto st = parse_response_format_grammar(body["text"]["format"], req); !st.ok()) {
            return st;
        }
    }
    req.max_tokens = parse_optional_max_tokens(body, {"max_output_tokens", "max_tokens"}, 0u);

    if (auto st = parse_common_sampling(body, req); !st.ok()) {
        return st;
    }
    return req;
}

nlohmann::json format_openai_completions_json(const InferenceResult& res) {
    nlohmann::json choice{
        {"text",          res.content},
        {"index",         0},
        {"finish_reason", res.finish_reason},
    };
    if (!res.logprobs.empty()) {
        nlohmann::json tokens     = nlohmann::json::array();
        nlohmann::json token_lps  = nlohmann::json::array();
        nlohmann::json top_lps    = nlohmann::json::array();
        for (const auto& lp : res.logprobs) {
            tokens.push_back(lp.token);
            token_lps.push_back(lp.logprob);
            nlohmann::json top_map = nlohmann::json::object();
            for (const auto& [alt_tok, alt_lp] : lp.top_alternatives) {
                top_map[alt_tok] = alt_lp;
            }
            top_lps.push_back(std::move(top_map));
        }
        choice["logprobs"] = nlohmann::json{
            {"tokens",        std::move(tokens)},
            {"token_logprobs", std::move(token_lps)},
            {"top_logprobs",  std::move(top_lps)},
        };
    } else {
        choice["logprobs"] = nullptr;
    }

    return nlohmann::json{
        {"id",      res.request_id},
        {"object",  "text_completion"},
        {"created", res.created_unix},
        {"model",   res.model},
        {"choices", nlohmann::json::array({std::move(choice)})},
        {"usage", {
            {"prompt_tokens",         res.prompt_tokens},
            {"completion_tokens",     res.completion_tokens},
            {"total_tokens",          res.prompt_tokens + res.completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", res.prefix_cached_tokens}}},
        }},
        {"timings", build_timings_json(res)},
    };
}

nlohmann::json format_openai_chat_json(const InferenceResult& res) {
    nlohmann::json msg{
        {"role",    "assistant"},
        {"content", res.content},
    };
    if (!res.reasoning_content.empty()) {
        msg["reasoning_content"] = res.reasoning_content;
    }
    if (!res.commentary.empty()) {
        msg["commentary"] = res.commentary;
    }
    if (!res.tool_calls.empty()) {
        nlohmann::json tcs = nlohmann::json::array();
        for (const auto& tc : res.tool_calls) {
            tcs.push_back(nlohmann::json{
                {"id",   tc.id},
                {"type", "function"},
                {"function", {
                    {"name",      tc.name},
                    {"arguments", tc.arguments},
                }},
            });
        }
        msg["tool_calls"] = std::move(tcs);
    }

    nlohmann::json choice{
        {"index",         0},
        {"message",       std::move(msg)},
        {"finish_reason", res.finish_reason},
    };
    if (!res.logprobs.empty()) {
        nlohmann::json lp_arr = nlohmann::json::array();
        for (const auto& lp : res.logprobs) {
            nlohmann::json alts = nlohmann::json::array();
            for (const auto& [alt_tok, alt_lp] : lp.top_alternatives) {
                alts.push_back(nlohmann::json{{"token", alt_tok}, {"logprob", alt_lp}});
            }
            lp_arr.push_back(nlohmann::json{
                {"token",        lp.token},
                {"logprob",      lp.logprob},
                {"top_logprobs", std::move(alts)},
            });
        }
        choice["logprobs"] = nlohmann::json{{"content", std::move(lp_arr)}};
    }

    return nlohmann::json{
        {"id",      res.request_id},
        {"object",  "chat.completion"},
        {"created", res.created_unix},
        {"model",   res.model},
        {"choices", nlohmann::json::array({std::move(choice)})},
        {"usage", {
            {"prompt_tokens",         res.prompt_tokens},
            {"completion_tokens",     res.completion_tokens},
            {"total_tokens",          res.prompt_tokens + res.completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", res.prefix_cached_tokens}}},
        }},
        {"timings", build_timings_json(res)},
    };
}

nlohmann::json format_anthropic_message_json(const InferenceResult& res) {
    nlohmann::json blocks = nlohmann::json::array();
    if (!res.reasoning_content.empty()) {
        blocks.push_back(nlohmann::json{
            {"type",     "thinking"},
            {"thinking", res.reasoning_content},
        });
    }
    std::string combined_text;
    if (!res.commentary.empty() || !res.content.empty()) {
        combined_text.reserve(res.commentary.size() + res.content.size());
        combined_text.append(res.commentary);
        combined_text.append(res.content);
    }
    if (!combined_text.empty() || (res.reasoning_content.empty() && res.tool_calls.empty())) {
        blocks.push_back(nlohmann::json{
            {"type", "text"},
            {"text", std::move(combined_text)},
        });
    }
    for (const auto& tc : res.tool_calls) {
        auto parsed_args = nlohmann::json::parse(tc.arguments, nullptr, false);
        if (parsed_args.is_discarded() || !parsed_args.is_object()) {
            parsed_args = nlohmann::json::object();
        }
        blocks.push_back(nlohmann::json{
            {"type",  "tool_use"},
            {"id",    tc.id},
            {"name",  tc.name},
            {"input", std::move(parsed_args)},
        });
    }

    return nlohmann::json{
        {"id",            res.request_id},
        {"type",          "message"},
        {"role",          "assistant"},
        {"model",         res.model},
        {"content",       std::move(blocks)},
        {"stop_reason",   map_anthropic_stop_reason(res.finish_reason)},
        {"stop_sequence", nullptr},
        {"usage", {
            {"input_tokens",            res.prompt_tokens},
            {"output_tokens",           res.completion_tokens},
            {"cache_read_input_tokens", res.prefix_cached_tokens},
        }},
    };
}

nlohmann::json format_openai_responses_json(const InferenceResult& res) {
    nlohmann::json output = nlohmann::json::array();
    if (!res.reasoning_content.empty()) {
        output.push_back(nlohmann::json{
            {"id",      res.request_id + "_rsn"},
            {"type",    "reasoning"},
            {"summary", nlohmann::json::array({
                nlohmann::json{{"type", "summary_text"}, {"text", res.reasoning_content}},
            })},
        });
    }
    if (!res.content.empty() || res.tool_calls.empty()) {
        output.push_back(nlohmann::json{
            {"id",     res.request_id + "_msg"},
            {"type",   "message"},
            {"role",   "assistant"},
            {"status", "completed"},
            {"content", nlohmann::json::array({
                nlohmann::json{
                    {"type",        "output_text"},
                    {"text",        res.content},
                    {"annotations", nlohmann::json::array()},
                },
            })},
        });
    }
    for (const auto& tc : res.tool_calls) {
        output.push_back(nlohmann::json{
            {"id",        res.request_id + "_fc_" + std::to_string(tc.index)},
            {"type",      "function_call"},
            {"call_id",   tc.id},
            {"name",      tc.name},
            {"arguments", tc.arguments},
            {"status",    "completed"},
        });
    }

    return nlohmann::json{
        {"id",          res.request_id},
        {"object",      "response"},
        {"created_at",  res.created_unix},
        {"status",      "completed"},
        {"model",       res.model},
        {"output",      std::move(output)},
        {"output_text", res.content},
        {"usage", {
            {"input_tokens",         res.prompt_tokens},
            {"output_tokens",        res.completion_tokens},
            {"total_tokens",         res.prompt_tokens + res.completion_tokens},
            {"input_tokens_details", {{"cached_tokens", res.prefix_cached_tokens}}},
        }},
    };
}

std::string format_sse_data(const nlohmann::json& payload) {
    return "data: " + payload.dump() + "\n\n";
}

std::string format_sse_event(std::string_view event_name, const nlohmann::json& payload) {
    std::string out;
    out.append("event: ");
    out.append(event_name);
    out.append("\ndata: ");
    out.append(payload.dump());
    out.append("\n\n");
    return out;
}

std::string format_openai_completion_chunk(
    std::string_view request_id,
    std::string_view model,
    int64_t created_unix,
    std::string_view text_delta,
    const std::optional<std::string>& finish_reason,
    const InferenceResult* final_usage) {
    nlohmann::json j{
        {"id",      std::string(request_id)},
        {"object",  "text_completion"},
        {"created", created_unix},
        {"model",   std::string(model)},
        {"choices", nlohmann::json::array({
            nlohmann::json{
                {"text",          std::string(text_delta)},
                {"index",         0},
                {"logprobs",      nullptr},
                {"finish_reason", finish_reason.has_value() ? nlohmann::json(*finish_reason) : nlohmann::json(nullptr)},
            },
        })},
    };
    if (final_usage != nullptr) {
        j["usage"] = nlohmann::json{
            {"prompt_tokens",         final_usage->prompt_tokens},
            {"completion_tokens",     final_usage->completion_tokens},
            {"total_tokens",          final_usage->prompt_tokens + final_usage->completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", final_usage->prefix_cached_tokens}}},
        };
        j["timings"] = build_timings_json(*final_usage);
    }
    return format_sse_data(j);
}

std::string format_openai_chat_chunk(
    std::string_view request_id,
    std::string_view model,
    int64_t created_unix,
    const nlohmann::json& delta_obj,
    const std::optional<std::string>& finish_reason,
    const InferenceResult* final_usage) {
    nlohmann::json j{
        {"id",      std::string(request_id)},
        {"object",  "chat.completion.chunk"},
        {"created", created_unix},
        {"model",   std::string(model)},
        {"choices", nlohmann::json::array({
            nlohmann::json{
                {"index",         0},
                {"delta",         delta_obj},
                {"finish_reason", finish_reason.has_value() ? nlohmann::json(*finish_reason) : nlohmann::json(nullptr)},
            },
        })},
    };
    if (final_usage != nullptr) {
        j["usage"] = nlohmann::json{
            {"prompt_tokens",         final_usage->prompt_tokens},
            {"completion_tokens",     final_usage->completion_tokens},
            {"total_tokens",          final_usage->prompt_tokens + final_usage->completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", final_usage->prefix_cached_tokens}}},
        };
        j["timings"] = build_timings_json(*final_usage);
    }
    return format_sse_data(j);
}

core::Result<ModelLoadSpec> parse_model_load_spec(const nlohmann::json& body) {
    if (!body.is_object()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "model load body must be a JSON object");
    }
    ModelLoadSpec spec{};
    if (body.contains("model")) {
        if (!body["model"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "model must be a string path");
        }
        spec.model_path = body["model"].get<std::string>();
    }
    if (spec.model_path.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "model path is required");
    }
    if (body.contains("draft_model") && !body["draft_model"].is_null()) {
        if (!body["draft_model"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "draft_model must be a string path");
        }
        spec.draft_model_path = body["draft_model"].get<std::string>();
    }
    if (body.contains("mmproj") && !body["mmproj"].is_null()) {
        if (!body["mmproj"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "mmproj must be a string path");
        }
        spec.mmproj_path = body["mmproj"].get<std::string>();
    }
    if (body.contains("loop_adapter") && !body["loop_adapter"].is_null()) {
        if (!body["loop_adapter"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop_adapter must be a string path");
        }
        spec.loop_adapter_path = body["loop_adapter"].get<std::string>();
    }

    auto read_opt_u32 = [&](const char* key, int64_t min_val, std::optional<uint32_t>& dst) -> core::Status {
        if (!body.contains(key) || body[key].is_null()) {
            return core::Status::Ok();
        }
        if (!body[key].is_number_integer() || body[key].get<int64_t>() < min_val) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                std::string(key) + " must be integer >= " + std::to_string(min_val));
        }
        dst = static_cast<uint32_t>(body[key].get<int64_t>());
        return core::Status::Ok();
    };

    if (auto st = read_opt_u32("loop_count", 1, spec.loop_count); !st.ok()) return st;
    if (auto st = read_opt_u32("loop_start", 0, spec.loop_start); !st.ok()) return st;
    if (auto st = read_opt_u32("loop_end", 0, spec.loop_end); !st.ok()) return st;
    if (auto st = read_opt_u32("loop_max_count", 1, spec.loop_max_count); !st.ok()) return st;
    if (auto st = read_opt_u32("ctx", 64, spec.ctx); !st.ok()) return st;
    if (auto st = read_opt_u32("tp", 1, spec.tp); !st.ok()) return st;
    if (auto st = read_opt_u32("parallel", 1, spec.parallel); !st.ok()) return st;
    if (auto st = read_opt_u32("idle_unload_sec", 0, spec.idle_unload_sec); !st.ok()) return st;

    if (body.contains("loop_kv_mode") && !body["loop_kv_mode"].is_null()) {
        if (!body["loop_kv_mode"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop_kv_mode must be a string");
        }
        auto m = engine::parse_loop_kv_mode(body["loop_kv_mode"].get<std::string>());
        if (!m.has_value()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid loop_kv_mode");
        }
        spec.loop_kv_mode = *m;
    }
    if (body.contains("kv_k") && !body["kv_k"].is_null()) {
        if (!body["kv_k"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_k must be a string");
        }
        spec.kv_k = body["kv_k"].get<std::string>();
    }
    if (body.contains("kv_v") && !body["kv_v"].is_null()) {
        if (!body["kv_v"].is_string()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_v must be a string");
        }
        spec.kv_v = body["kv_v"].get<std::string>();
    }
    if (body.contains("kv_host_sparse") && !body["kv_host_sparse"].is_null()) {
        if (!body["kv_host_sparse"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "kv_host_sparse must be boolean");
        }
        spec.kv_host_sparse = body["kv_host_sparse"].get<bool>();
    }
    if (body.contains("force")) {
        if (!body["force"].is_boolean()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "force must be boolean");
        }
        spec.force = body["force"].get<bool>();
    }
    return spec;
}

nlohmann::json format_model_status_json(const ModelStatusSnapshot& st) {
    return nlohmann::json{
        {"state",                  std::string(model_state_name(st.state))},
        {"model_loaded",           st.model_loaded},
        {"loaded",                 st.model_loaded},
        {"idle_unloaded",          st.idle_unloaded},
        {"model_id",               st.model_id},
        {"model_path",             st.model_path},
        {"draft_model_path",       st.draft_model_path},
        {"mmproj_path",            st.mmproj_path},
        {"vision_loaded",          st.vision_loaded},
        {"loop_adapter_path",      st.loop_adapter_path},
        {"architecture",           st.architecture},
        {"world_size",             st.world_size},
        {"loop_config", {
            {"loop_start",      st.loop_config.loop_start},
            {"loop_end",        st.loop_config.loop_end},
            {"loop_count",      st.loop_config.loop_count},
            {"max_loop_count",  st.loop_config.effective_max_loop_count()},
            {"kv_mode",         std::string(engine::loop_kv_mode_name(st.loop_config.kv_mode))},
            {"input_mix_alpha", st.loop_config.input_mix_alpha},
            {"halt_threshold",  st.loop_config.halt_threshold},
            {"active",          st.loop_config.is_active()},
        }},
        {"idle_unload_sec",        st.idle_unload_sec},
        {"auto_reload_on_request", st.auto_reload_on_request},
        {"idle_seconds",           st.idle_seconds},
        {"hot_swap_count",         st.hot_swap_count},
        {"idle_unload_count",      st.idle_unload_count},
        {"auto_reload_count",      st.auto_reload_count},
        {"vram_used_bytes",        st.vram_used_bytes},
    };
}

nlohmann::json format_health_json(
    std::string_view model_id,
    std::string_view architecture,
    uint32_t world_size,
    bool model_loaded) {
    return nlohmann::json{
        {"status",       "ok"},
        {"engine",       "valinor-native"},
        {"model_loaded", model_loaded},
        {"model",        std::string(model_id)},
        {"arch",         std::string(architecture)},
        {"world_size",   world_size},
    };
}

nlohmann::json format_models_json(
    std::string_view model_id,
    std::string_view architecture,
    uint32_t max_ctx,
    int64_t created_unix,
    bool model_loaded) {
    nlohmann::json data = nlohmann::json::array();
    if (model_loaded && !model_id.empty()) {
        data.push_back(nlohmann::json{
            {"id",            std::string(model_id)},
            {"object",        "model"},
            {"created",       created_unix},
            {"owned_by",      "valinor-native"},
            {"max_model_len", max_ctx},
            {"meta", {
                {"architecture", std::string(architecture)},
                {"context_length", max_ctx},
            }},
        });
    }
    return nlohmann::json{
        {"object", "list"},
        {"data",   std::move(data)},
    };
}

std::string format_prometheus_metrics(const ServerMetricsSnapshot& m) {
    std::ostringstream oss;
    oss << "# HELP valinor:engine_info Valinor Native engine metadata\n"
        << "# TYPE valinor:engine_info gauge\n"
        << "valinor:engine_info{engine=\"valinor-native\",arch=\"" << m.architecture
        << "\",world_size=\"" << m.world_size << "\"} 1\n"
        << "# TYPE valinor:requests_total counter\n"
        << "valinor:requests_total " << m.requests_total << "\n"
        << "# TYPE valinor:prompt_tokens_total counter\n"
        << "valinor:prompt_tokens_total " << m.prompt_tokens_total << "\n"
        << "# TYPE valinor:generated_tokens_total counter\n"
        << "valinor:generated_tokens_total " << m.generated_tokens_total << "\n"
        // llama-server's names, for what already reads its /metrics
        << "# TYPE llamacpp:prompt_tokens_total counter\n"
        << "llamacpp:prompt_tokens_total " << (m.prompt_tokens_total - m.cached_tokens_total) << "\n"
        << "# TYPE llamacpp:prompt_seconds_total counter\n"
        << "llamacpp:prompt_seconds_total " << (m.prompt_ms_total / 1000.0) << "\n"
        << "# TYPE llamacpp:tokens_predicted_total counter\n"
        << "llamacpp:tokens_predicted_total " << m.generated_tokens_total << "\n"
        << "# TYPE llamacpp:tokens_predicted_seconds_total counter\n"
        << "llamacpp:tokens_predicted_seconds_total " << (m.predicted_ms_total / 1000.0) << "\n"
        << "# TYPE llamacpp:requests_processing gauge\n"
        << "llamacpp:requests_processing " << m.active_slots << "\n"
        << "# TYPE valinor:spec_accepted_tokens_total counter\n"
        << "valinor:spec_accepted_tokens_total " << m.spec_accepted_tokens_total << "\n"
        << "# TYPE valinor:spec_steps_total counter\n"
        << "valinor:spec_steps_total " << m.spec_steps_total << "\n"
        << "# TYPE valinor:spec_drafted_tokens_total counter\n"
        << "valinor:spec_drafted_tokens_total " << m.spec_drafted_tokens_total << "\n"
        << "# TYPE valinor:spec_accepted_draft_tokens_total counter\n"
        << "valinor:spec_accepted_draft_tokens_total " << m.spec_accepted_draft_tokens_total << "\n"
        << "# TYPE valinor:kv_blocks_used gauge\n"
        << "valinor:kv_blocks_used " << m.kv_blocks_used << "\n"
        << "# TYPE valinor:kv_blocks_total gauge\n"
        << "valinor:kv_blocks_total " << m.kv_blocks_total << "\n"
        << "# TYPE valinor:vram_used_bytes gauge\n"
        << "valinor:vram_used_bytes " << m.vram_used_bytes << "\n"
        << "# TYPE valinor:prompt_cache_hits_total counter\n"
        << "valinor:prompt_cache_hits_total " << m.prompt_cache_hits << "\n"
        << "# TYPE valinor:prompt_cache_entries gauge\n"
        << "valinor:prompt_cache_entries " << m.prompt_cache_entries << "\n"
        << "# TYPE valinor:prompt_cache_evictions_total counter\n"
        << "valinor:prompt_cache_evictions_total " << m.prompt_cache_evictions << "\n"
        << "# TYPE valinor:prompt_cache_ephemeral_hints_total counter\n"
        << "valinor:prompt_cache_ephemeral_hints_total " << m.ephemeral_cache_hints << "\n"
        << "# TYPE valinor_active_slots gauge\n"
        << "valinor_active_slots " << m.active_slots << "\n"
        << "# TYPE valinor_queued_requests gauge\n"
        << "valinor_queued_requests " << m.queued_requests << "\n"
        << "# TYPE valinor_active_draft_n_max gauge\n"
        << "valinor_active_draft_n_max " << m.active_draft_n_max << "\n"
        << "# TYPE valinor_thermal_throttle_active gauge\n"
        << "valinor_thermal_throttle_active " << (m.thermal_throttle_active ? 1 : 0) << "\n"
        << "# TYPE valinor_thermal_max_temp_celsius gauge\n"
        << "valinor_thermal_max_temp_celsius " << m.max_temp_c << "\n"
        << "# TYPE valinor_vram_pressure_ratio gauge\n"
        << "valinor_vram_pressure_ratio " << m.vram_pressure_ratio << "\n"
        << "# TYPE valinor_quota_rejections_total counter\n"
        << "valinor_quota_rejections_total " << m.quota_rejections_total << "\n"
        << "# TYPE valinor_batched_decode_steps_total counter\n"
        << "valinor_batched_decode_steps_total " << m.batched_decode_steps_total << "\n"
        << "# TYPE valinor_prefill_interleaves_total counter\n"
        << "valinor_prefill_interleaves_total " << m.prefill_interleaves_total << "\n"
        << "# TYPE valinor_cache_ram_used_bytes gauge\n"
        << "valinor_cache_ram_used_bytes " << m.cache_ram_used_bytes << "\n"
        << "# TYPE valinor_cache_ram_budget_bytes gauge\n"
        << "valinor_cache_ram_budget_bytes " << m.cache_ram_budget_bytes << "\n"
        << "# TYPE valinor_cache_ram_entries gauge\n"
        << "valinor_cache_ram_entries " << m.cache_ram_entries << "\n"
        << "# TYPE valinor_cache_ram_hits_total counter\n"
        << "valinor_cache_ram_hits_total " << m.cache_ram_hits_total << "\n"
        << "# TYPE valinor_cache_ram_evictions_total counter\n"
        << "valinor_cache_ram_evictions_total " << m.cache_ram_evictions_total << "\n"
        << "# TYPE valinor_cache_disk_used_bytes gauge\n"
        << "valinor_cache_disk_used_bytes " << m.cache_disk_used_bytes << "\n"
        << "# TYPE valinor_cache_disk_budget_bytes gauge\n"
        << "valinor_cache_disk_budget_bytes " << m.cache_disk_budget_bytes << "\n"
        << "# TYPE valinor_cache_disk_entries gauge\n"
        << "valinor_cache_disk_entries " << m.cache_disk_entries << "\n"
        << "# TYPE valinor_cache_disk_hits_total counter\n"
        << "valinor_cache_disk_hits_total " << m.cache_disk_hits_total << "\n"
        << "# TYPE valinor_cache_disk_writes_bytes_total counter\n"
        << "valinor_cache_disk_writes_bytes_total " << m.cache_disk_writes_bytes_total << "\n"
        << "# TYPE valinor_cache_disk_pinned_writes_bytes_total counter\n"
        << "valinor_cache_disk_pinned_writes_bytes_total " << m.cache_disk_pinned_writes_bytes_total << "\n"
        << "# TYPE valinor_cache_disk_unpinned_writes_bytes_total counter\n"
        << "valinor_cache_disk_unpinned_writes_bytes_total " << m.cache_disk_unpinned_writes_bytes_total << "\n"
        << "# TYPE valinor_cache_disk_evictions_total counter\n"
        << "valinor_cache_disk_evictions_total " << m.cache_disk_evictions_total << "\n"
        << "# TYPE valinor_cache_disk_corrupt_skipped_total counter\n"
        << "valinor_cache_disk_corrupt_skipped_total " << m.cache_disk_corrupt_skipped_total << "\n"
        << "# TYPE valinor_cache_disk_incompatible_skipped_total counter\n"
        << "valinor_cache_disk_incompatible_skipped_total " << m.cache_disk_incompatible_skipped_total << "\n"
        << "# TYPE valinor_learned_prefixes_pinned gauge\n"
        << "valinor_learned_prefixes_pinned " << m.learned_prefixes_pinned << "\n"
        << "# TYPE valinor_learned_prefixes_prewarmed gauge\n"
        << "valinor_learned_prefixes_prewarmed " << m.learned_prefixes_prewarmed << "\n"
        << "# TYPE valinor_learned_prefix_hits_total counter\n"
        << "valinor_learned_prefix_hits_total " << m.learned_prefix_hits_total << "\n"
        << "# TYPE valinor_model_loaded gauge\n"
        << "valinor_model_loaded " << (m.model_loaded ? 1 : 0) << "\n"
        << "# TYPE valinor_model_hotswaps_total counter\n"
        << "valinor_model_hotswaps_total " << m.hot_swap_count << "\n"
        << "# TYPE valinor_model_idle_unloads_total counter\n"
        << "valinor_model_idle_unloads_total " << m.idle_unload_count << "\n"
        << "# TYPE valinor_model_auto_reloads_total counter\n"
        << "valinor_model_auto_reloads_total " << m.auto_reload_count << "\n"
        << "# TYPE valinor_loop_count_active gauge\n"
        << "valinor_loop_count_active " << m.loop_count_active << "\n"
        << "# TYPE valinor_vision_encodes_total counter\n"
        << "valinor_vision_encodes_total " << m.vision_encodes_total << "\n"
        << "# TYPE valinor_vision_cache_hits_total counter\n"
        << "valinor_vision_cache_hits_total " << m.vision_cache_hits_total << "\n"
        << "# TYPE valinor_vision_gpu_resident_bytes gauge\n"
        << "valinor_vision_gpu_resident_bytes " << m.vision_gpu_resident_bytes << "\n"
        << "# TYPE valinor_vision_gpu_leases_total counter\n"
        << "valinor_vision_gpu_leases_total " << m.vision_gpu_leases_total << "\n";
    return oss.str();
}

nlohmann::json format_snapshot_json(const ServerMetricsSnapshot& m) {
    nlohmann::json slots_arr        = nlohmann::json::array();
    nlohmann::json active_slots_arr = nlohmann::json::array();
    for (const auto& s : m.slots) {
        const double progress = (s.prompt_tokens > 0u)
                                    ? std::min(1.0, static_cast<double>(s.prompt_processed) /
                                                        static_cast<double>(s.prompt_tokens))
                                    : 0.0;
        const uint32_t new_total =
            (s.prompt_tokens > s.prefix_cached_tokens)
                ? (s.prompt_tokens - s.prefix_cached_tokens)
                : 0u;
        const uint32_t new_done =
            (s.prompt_processed > s.prefix_cached_tokens)
                ? (s.prompt_processed - s.prefix_cached_tokens)
                : 0u;
        slots_arr.push_back(nlohmann::json{
            {"slot_id",          s.slot_id},
            {"state",            std::string(slot_phase_name(s.phase))},
            {"request_id",       s.request_id},
            {"api_key",          s.api_key_name},
            {"prompt_tokens",    s.prompt_tokens},
            {"cached_tokens",    s.prefix_cached_tokens},
            {"prompt_processed", s.prompt_processed},
            {"prompt_progress",  progress},
            {"generated_tokens", s.generated_tokens},
            {"prompt_tok_per_s", s.prompt_tok_per_s},
            {"decode_tok_per_s", s.decode_tok_per_s},
            {"tok_per_upd",      s.spec_tok_per_upd},
            {"vision",           s.has_vision},
        });
        if (s.phase != SlotPhase::Idle) {
            const bool is_dec = (s.phase == SlotPhase::Decode);
            active_slots_arr.push_back(nlohmann::json{
                {"slot",                  s.slot_id},
                {"task",                  s.request_id},
                {"phase",                 std::string(slot_phase_name(s.phase))},
                {"t_start",               static_cast<double>(s.t_start_epoch_ms) / 1000.0},
                {"elapsed_s",             s.elapsed_s},
                {"cached",                s.prefix_cached_tokens},
                {"new_done",              is_dec ? new_total : new_done},
                {"new_done_est",          is_dec ? new_total : new_done},
                {"chunk_end",             is_dec ? nlohmann::json(nullptr) : nlohmann::json(new_total)},
                {"new_total",             new_total},
                {"chunks_done",           is_dec ? 1u : 0u},
                {"chunks_total",          1u},
                {"prefill_rate",          s.prompt_tok_per_s > 0.0 ? nlohmann::json(s.prompt_tok_per_s) : nlohmann::json(nullptr)},
                {"prefill_rate_measured", s.prompt_tok_per_s > 0.0},
                {"decoded",               s.generated_tokens},
                {"decode_rate",           (is_dec && s.decode_tok_per_s > 0.0) ? nlohmann::json(s.decode_tok_per_s) : nlohmann::json(nullptr)},
                {"ttft_s",                s.ttft_s >= 0.0 ? nlohmann::json(s.ttft_s) : nlohmann::json(nullptr)},
                {"has_vision",            s.has_vision || s.vision_images > 0u},
                {"vision_images",         s.vision_images > 0u ? s.vision_images : (s.has_vision ? 1u : 0u)},
                {"client",                s.client_ip.empty() ? nlohmann::json(nullptr) : nlohmann::json(s.client_ip)},
                {"client_name",           nullptr},
                {"via",                   s.client_via.empty() ? nlohmann::json(nullptr) : nlohmann::json(s.client_via)},
                {"site",                  s.client_site.empty() ? nlohmann::json(nullptr) : nlohmann::json(s.client_site)},
                {"country",               s.client_country.empty() ? nlohmann::json(nullptr) : nlohmann::json(s.client_country)},
            });
        }
    }
    nlohmann::json out{
        {"engine",                     "valinor-native"},
        {"loaded",                     m.model_loaded},
        {"model_loaded",               m.model_loaded},
        {"model",                      m.model_id},
        {"arch",                       m.architecture},
        {"world_size",                 m.world_size},
        {"loop_count",                 m.loop_count_active},
        {"hot_swap_count",             m.hot_swap_count},
        {"idle_unload_count",          m.idle_unload_count},
        {"auto_reload_count",          m.auto_reload_count},
        {"active_slots",               std::move(active_slots_arr)},
        {"active_slot_count",          m.active_slots},
        {"queued_requests",            m.queued_requests},
        {"active_draft_n_max",         m.active_draft_n_max},
        {"decode_deadline_ms",         m.decode_deadline_ms},
        {"aggregate_decode_tok_per_s", m.aggregate_decode_tok_per_s},
        {"throttle_state",             std::string(core::throttle_level_name(m.thermal_throttle_level))},
        {"thermal_throttle_active",    m.thermal_throttle_active},
        {"max_temp_c",                 m.max_temp_c},
        {"temp_available",             m.temp_available},
        {"vram_pressure_ratio",        m.vram_pressure_ratio},
        {"vram_pressure_available",    m.vram_pressure_available},
        {"os_vram_used_bytes",         m.os_vram_used_bytes},
        {"os_vram_total_bytes",        m.os_vram_total_bytes},
        {"vram_baseline_bytes",        m.vram_baseline_bytes},
        {"quota_rejections_total",     m.quota_rejections_total},
        {"batched_decode_steps_total", m.batched_decode_steps_total},
        {"prefill_interleaves_total",  m.prefill_interleaves_total},
        {"vram_used_bytes",            m.vram_used_bytes},
        {"vram_total_bytes",           m.vram_total_bytes},
        {"ram_used_bytes",                  m.ram_used_bytes},
        {"cache_ram_used_bytes",            m.cache_ram_used_bytes},
        {"cache_ram_budget_bytes",          m.cache_ram_budget_bytes},
        {"cache_ram_entries",               m.cache_ram_entries},
        {"cache_ram_hits_total",            m.cache_ram_hits_total},
        {"cache_ram_evictions_total",       m.cache_ram_evictions_total},
        {"cache_disk_used_bytes",           m.cache_disk_used_bytes},
        {"cache_disk_budget_bytes",         m.cache_disk_budget_bytes},
        {"cache_disk_entries",              m.cache_disk_entries},
        {"cache_disk_hits_total",           m.cache_disk_hits_total},
        {"cache_disk_writes_bytes_total",          m.cache_disk_writes_bytes_total},
        {"cache_disk_pinned_writes_bytes_total",   m.cache_disk_pinned_writes_bytes_total},
        {"cache_disk_unpinned_writes_bytes_total", m.cache_disk_unpinned_writes_bytes_total},
        {"cache_disk_evictions_total",             m.cache_disk_evictions_total},
        {"cache_disk_corrupt_skipped_total",       m.cache_disk_corrupt_skipped_total},
        {"cache_disk_incompatible_skipped_total",  m.cache_disk_incompatible_skipped_total},
        {"learned_prefixes_pinned",         m.learned_prefixes_pinned},
        {"learned_prefixes_prewarmed",      m.learned_prefixes_prewarmed},
        {"learned_prefix_hits_total",       m.learned_prefix_hits_total},
        {"vision_loaded",                   m.vision_loaded},
        {"vision_encodes_total",            m.vision_encodes_total},
        {"vision_cache_hits_total",         m.vision_cache_hits_total},
        {"vision_gpu_resident_bytes",       m.vision_gpu_resident_bytes},
        {"vision_gpu_leases_total",         m.vision_gpu_leases_total},
        {"vision_cache_entries",            m.vision_cache_entries},
        {"vision_cache_used_bytes",         m.vision_cache_used_bytes},
        {"vision_cache_budget_bytes",       m.vision_cache_budget_bytes},
        {"kv_blocks_used",                  m.kv_blocks_used},
        {"kv_blocks_total",            m.kv_blocks_total},
        {"slots",                      std::move(slots_arr)},
    };
    if (m.roofline_profile.has_value()) {
        out["roofline_profile"] = nlohmann::json::parse(
            engine::bench::format_roofline_json(*m.roofline_profile));
    }
    return out;
}

nlohmann::json format_error_json(std::string_view error_type, std::string_view message) {
    return nlohmann::json{
        {"error", {
            {"type",    std::string(error_type)},
            {"message", std::string(message)},
        }},
    };
}

} // namespace valinor::server
