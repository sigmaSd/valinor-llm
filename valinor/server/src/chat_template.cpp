#include "valinor/server/chat_template.hpp"

#include <minja/minja.hpp>

#include <algorithm>
#include <cctype>
#include <ctime>
#include <exception>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace valinor::server {

namespace {

bool is_expr_ident_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) != 0 || c == '_' || c == '.';
}

// Rewrites `EXPR is [not] sameas (false|true|none)` cleanly via linear scan.
std::string rewrite_sameas_expressions(std::string_view src) {
    struct Pattern {
        std::string_view needle;
        const char*      prefix;
        const char*      mid;
        const char*      suffix;
    };
    static constexpr Pattern kPatterns[] = {
        {" is not sameas false", "(", " is not boolean or ", ")"},
        {" is sameas false",     "(", " is boolean and not ", ")"},
        {" is not sameas true",  "(", " is not boolean or not ", ")"},
        {" is sameas true",      "(", " is boolean and ", ")"},
        {" is not sameas none",  "(", " is not none", ")"},
        {" is sameas none",      "(", " is none", ")"},
    };

    std::string cur(src);
    for (const auto& pat : kPatterns) {
        std::string next;
        next.reserve(cur.size() + 32u);
        size_t pos = 0u;
        while (pos < cur.size()) {
            const size_t hit = cur.find(pat.needle, pos);
            if (hit == std::string::npos) {
                next.append(cur, pos, std::string::npos);
                break;
            }
            // Walk back from `hit` over a simple identifier / dotted attribute expression
            size_t expr_end = hit;
            while (expr_end > pos && cur[expr_end - 1u] == ' ') {
                --expr_end;
            }
            size_t expr_start = expr_end;
            while (expr_start > pos && is_expr_ident_char(cur[expr_start - 1u])) {
                --expr_start;
            }
            if (expr_start < expr_end) {
                next.append(cur, pos, expr_start - pos);
                const std::string_view expr(cur.data() + expr_start, expr_end - expr_start);
                next.append(pat.prefix);
                next.append(expr);
                next.append(pat.mid);
                if (pat.needle.find("none") == std::string_view::npos) {
                    next.append(expr);
                }
                next.append(pat.suffix);
            } else {
                next.append(cur, pos, hit - pos);
                next.append(pat.needle);
            }
            pos = hit + pat.needle.size();
        }
        cur = std::move(next);
    }
    return cur;
}

// Strips HuggingFace `{%-? generation -?%}` / `{%-? endgeneration -?%}` block tags cleanly.
std::string strip_generation_tags(std::string_view src) {
    std::string out;
    out.reserve(src.size());
    size_t pos = 0u;
    while (pos < src.size()) {
        const size_t open = src.find("{%", pos);
        if (open == std::string_view::npos) {
            out.append(src.substr(pos));
            break;
        }
        const size_t close = src.find("%}", open + 2u);
        if (close == std::string_view::npos) {
            out.append(src.substr(pos));
            break;
        }
        std::string_view inner = src.substr(open + 2u, close - (open + 2u));
        bool strip_left = false;
        if (!inner.empty() && inner.front() == '-') {
            strip_left = true;
            inner.remove_prefix(1u);
        }
        bool strip_right = false;
        if (!inner.empty() && inner.back() == '-') {
            strip_right = true;
            inner.remove_suffix(1u);
        }
        while (!inner.empty() && std::isspace(static_cast<unsigned char>(inner.front()))) {
            inner.remove_prefix(1u);
        }
        while (!inner.empty() && std::isspace(static_cast<unsigned char>(inner.back()))) {
            inner.remove_suffix(1u);
        }

        if (inner == "generation" || inner == "endgeneration") {
            std::string_view before = src.substr(pos, open - pos);
            if (strip_left) {
                while (!before.empty() && std::isspace(static_cast<unsigned char>(before.back()))) {
                    before.remove_suffix(1u);
                }
            }
            out.append(before);
            pos = close + 2u;
            if (strip_right) {
                while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) {
                    ++pos;
                }
            }
            continue;
        }

        out.append(src.substr(pos, (close + 2u) - pos));
        pos = close + 2u;
    }
    return out;
}

std::string to_lower_copy(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string format_utc_strftime(int64_t epoch_sec, const std::string& fmt) {
    const std::time_t tt = static_cast<std::time_t>(epoch_sec);
    std::tm tm_buf{};
#if defined(_WIN32)
    gmtime_s(&tm_buf, &tt);
#else
    gmtime_r(&tt, &tm_buf);
#endif
    char out[256]{};
    const size_t n = std::strftime(out, sizeof(out), fmt.c_str(), &tm_buf);
    return std::string(out, n);
}

std::string strip_leading_think_blocks(const std::string& text) {
    std::string out = text;
    while (true) {
        size_t pos = 0u;
        while (pos < out.size() && std::isspace(static_cast<unsigned char>(out[pos]))) {
            ++pos;
        }
        if (out.compare(pos, 7u, "<think>") != 0) {
            break;
        }
        const size_t close = out.find("</think>", pos + 7u);
        if (close == std::string::npos) {
            out.clear();
            break;
        }
        size_t after = close + 8u;
        while (after < out.size() && (out[after] == '\r' || out[after] == '\n')) {
            ++after;
        }
        out.erase(0u, after);
    }
    return out;
}

std::string ordered_string_or_default(
    const nlohmann::ordered_json& obj,
    const char* key,
    std::string_view fallback = "") {
    if (obj.contains(key) && obj[key].is_string()) {
        return obj[key].get<std::string>();
    }
    return std::string(fallback);
}

// Normalizes messages so tool_call.function.arguments strings are deserialized into JSON objects,
// honors reasoning_preserve ("off" strips prior assistant reasoning_content / <think> blocks),
// preserves lossless <think>...</think> whitespace for GenericThink templates whose Jinja trims
// `message.reasoning_content` (preventing multi-turn radix prefix cache misses right after `<think>`),
// and preserves lossless Muse ATEM `to=commentary` + `to=user` boundaries when an assistant turn
// carries both commentary and user content without tool_calls.
nlohmann::ordered_json normalize_messages_for_template(
    const nlohmann::ordered_json& messages,
    std::string_view reasoning_preserve,
    bool fold_trimmed_think_reasoning = false) {
    if (!messages.is_array()) {
        return nlohmann::ordered_json::array();
    }
    const bool strip_prior_reasoning = (reasoning_preserve == "off");
    nlohmann::ordered_json out = nlohmann::ordered_json::array();
    for (const auto& raw_msg : messages) {
        if (!raw_msg.is_object()) {
            out.push_back(raw_msg);
            continue;
        }
        nlohmann::ordered_json msg = raw_msg;
        const bool is_assistant = (ordered_string_or_default(msg, "role") == "assistant");
        if (strip_prior_reasoning && is_assistant) {
            msg.erase("reasoning_content");
            msg.erase("reasoning");
            if (msg.contains("content") && msg["content"].is_string()) {
                msg["content"] = strip_leading_think_blocks(msg["content"].get<std::string>());
            }
        } else if (fold_trimmed_think_reasoning && is_assistant &&
                   msg.contains("reasoning_content") && msg["reasoning_content"].is_string() &&
                   !msg["reasoning_content"].get_ref<const std::string&>().empty()) {
            // Lossless <think> + reasoning_content + </think> + content folding:
            // Templates like Cascade-3 run `(message.reasoning_content | trim)` when passed a
            // separate `reasoning_content` field, stripping the leading `\n` generated right after
            // `<think>` and breaking multi-turn radix prefix hits on every assistant turn. Folding
            // into `content` preserves exact generated whitespace while keeping `truncate_history_thinking`
            // and tool-call rendering intact.
            const bool content_is_plain_or_empty =
                !msg.contains("content") || msg["content"].is_null() || msg["content"].is_string();
            if (content_is_plain_or_empty) {
                const std::string c =
                    (msg.contains("content") && msg["content"].is_string())
                        ? msg["content"].get<std::string>()
                        : std::string{};
                if (c.find("<think>") == std::string::npos && c.find("</think>") == std::string::npos) {
                    const std::string& rc = msg["reasoning_content"].get_ref<const std::string&>();
                    msg["content"]        = "<think>" + rc + "</think>" + c;
                    msg.erase("reasoning_content");
                    msg.erase("reasoning");
                }
            }
        }
        if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
            for (auto& tc : msg["tool_calls"]) {
                if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) {
                    continue;
                }
                auto& fn = tc["function"];
                if (!fn.contains("arguments") || fn["arguments"].is_null()) {
                    fn["arguments"] = nlohmann::ordered_json::object();
                } else if (fn["arguments"].is_string()) {
                    const std::string raw = fn["arguments"].get<std::string>();
                    auto parsed = nlohmann::ordered_json::parse(raw, nullptr, false);
                    if (!parsed.is_discarded() && parsed.is_object()) {
                        fn["arguments"] = std::move(parsed);
                    } else {
                        fn["arguments"] = nlohmann::ordered_json::object();
                    }
                }
            }
        }

        // Lossless Muse ATEM `to=commentary` + `to=user` turn reconstruction (CAT5-R2-H2):
        // when an assistant message has an explicit non-empty `commentary` channel alongside
        // user `content` (and no tool_calls), expand into two consecutive assistant turns so
        // the ATEM template emits `<|start|>assistant to=commentary<|message|>...<|eom|>`
        // followed by `<|start|>assistant to=user<|message|>...<|eot|>`.
        const bool has_tool_calls =
            msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty();
        if (is_assistant && !has_tool_calls &&
            msg.contains("commentary") && msg["commentary"].is_string() &&
            !msg["commentary"].get_ref<const std::string&>().empty()) {
            const std::string comm_text = msg["commentary"].get<std::string>();
            msg.erase("commentary");
            const bool has_user_content =
                msg.contains("content") &&
                ((msg["content"].is_string() && !msg["content"].get_ref<const std::string&>().empty()) ||
                 (msg["content"].is_array() && !msg["content"].empty()));
            if (has_user_content) {
                nlohmann::ordered_json comm_msg = nlohmann::ordered_json::object();
                comm_msg["role"]                = "assistant";
                comm_msg["recipient"]           = "commentary";
                comm_msg["content"]             = comm_text;
                if (msg.contains("reasoning_content")) {
                    comm_msg["reasoning_content"] = std::move(msg["reasoning_content"]);
                    msg.erase("reasoning_content");
                }
                if (msg.contains("reasoning")) {
                    comm_msg["reasoning"] = std::move(msg["reasoning"]);
                    msg.erase("reasoning");
                }
                out.push_back(std::move(comm_msg));
                out.push_back(std::move(msg));
                continue;
            }
            msg["recipient"] = "commentary";
            msg["content"]   = comm_text;
        }
        out.push_back(std::move(msg));
    }
    return out;
}

std::string render_chatml_fallback(const ChatTemplateInput& input, const std::string& bos_token) {
    std::string out;
    if (!bos_token.empty()) {
        out += bos_token;
    }
    const auto normalized = normalize_messages_for_template(input.messages, input.reasoning_preserve);
    if (normalized.is_array()) {
        for (const auto& msg : normalized) {
            if (!msg.is_object()) {
                continue;
            }
            const std::string role = ordered_string_or_default(msg, "role", "user");
            out += "<|im_start|>";
            out += role;
            out += "\n";
            if (msg.contains("content")) {
                if (msg["content"].is_string()) {
                    out += msg["content"].get<std::string>();
                } else if (msg["content"].is_array()) {
                    for (const auto& part : msg["content"]) {
                        if (!part.is_object()) {
                            continue;
                        }
                        const std::string ptype = ordered_string_or_default(part, "type");
                        if (ptype == "image" || ptype == "image_url" || ptype == "input_image") {
                            out += "<|patch|>";
                        } else if (part.contains("text") && part["text"].is_string()) {
                            out += part["text"].get<std::string>();
                        }
                    }
                }
            }
            out += "<|im_end|>\n";
        }
    }
    if (input.add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

void install_valinor_jinja_extensions(
    const std::shared_ptr<minja::Context>& ctx,
    int64_t epoch_seconds) {
    // 1. `replace` filter (Muse esc() calls `value | string | replace(...)`)
    ctx->set("replace", minja::Value::callable(
        [](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) -> minja::Value {
            if (args.args.size() < 3u) {
                throw std::runtime_error("replace filter requires (text, old, new)");
            }
            std::string str         = args.args[0].to_str();
            const std::string from  = args.args[1].to_str();
            const std::string to    = args.args[2].to_str();
            int64_t max_repl        = -1;
            if (args.args.size() >= 4u && !args.args[3].is_null()) {
                max_repl = args.args[3].get<int64_t>();
            }
            if (from.empty()) {
                return minja::Value(str);
            }
            size_t pos = 0u;
            while ((pos = str.find(from, pos)) != std::string::npos) {
                if (max_repl == 0) {
                    break;
                }
                str.replace(pos, from.size(), to);
                pos += to.size();
                if (max_repl > 0) {
                    --max_repl;
                }
            }
            return minja::Value(str);
        }));

    // 2. `unique` filter supporting optional `case_sensitive=bool` (needed by Muse template)
    ctx->set("unique", minja::Value::callable(
        [](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) -> minja::Value {
            if (args.args.empty()) {
                throw std::runtime_error("unique filter requires iterable argument");
            }
            const auto& items = args.args[0];
            if (!items.is_array()) {
                throw std::runtime_error("unique: object is not iterable");
            }
            bool case_sensitive = false;
            if (args.has_named("case_sensitive")) {
                case_sensitive = args.get_named("case_sensitive").to_bool();
            }
            std::unordered_set<std::string> seen_keys;
            auto result = minja::Value::array();
            for (size_t i = 0u, n = items.size(); i < n; ++i) {
                const auto& item = items.at(i);
                std::string key  = item.is_string() ? item.get<std::string>() : item.dump();
                if (!case_sensitive && item.is_string()) {
                    key = to_lower_copy(key);
                }
                if (seen_keys.insert(key).second) {
                    result.push_back(item);
                }
            }
            return result;
        }));

    // 3. `sort` filter supporting optional `reverse=bool`, `case_sensitive=bool`, `attribute=str`
    ctx->set("sort", minja::Value::callable(
        [](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) -> minja::Value {
            if (args.args.empty()) {
                throw std::runtime_error("sort filter requires iterable argument");
            }
            const auto& items = args.args[0];
            if (!items.is_array()) {
                throw std::runtime_error("sort: object is not iterable");
            }
            bool reverse = false;
            if (args.has_named("reverse")) {
                reverse = args.get_named("reverse").to_bool();
            }
            bool case_sensitive = false;
            if (args.has_named("case_sensitive")) {
                case_sensitive = args.get_named("case_sensitive").to_bool();
            }
            std::string attr;
            if (args.has_named("attribute") && args.get_named("attribute").is_string()) {
                attr = args.get_named("attribute").get<std::string>();
            }

            struct Entry {
                minja::Value val;
                std::string  key;
            };
            std::vector<Entry> vec;
            vec.reserve(items.size());
            for (size_t i = 0u, n = items.size(); i < n; ++i) {
                minja::Value item = items.at(i);
                minja::Value k    = attr.empty() ? item : item.get(minja::Value(attr));
                std::string ks   = k.to_str();
                if (!case_sensitive) {
                    ks = to_lower_copy(ks);
                }
                vec.push_back(Entry{item, std::move(ks)});
            }
            std::stable_sort(vec.begin(), vec.end(), [&](const Entry& a, const Entry& b) {
                return reverse ? (a.key > b.key) : (a.key < b.key);
            });
            auto result = minja::Value::array();
            for (auto& e : vec) {
                result.push_back(std::move(e.val));
            }
            return result;
        }));

    // 4. `strftime_now(fmt)` helper
    ctx->set("strftime_now", minja::Value::callable(
        [epoch_seconds](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) -> minja::Value {
            const std::string fmt =
                (!args.args.empty() && args.args[0].is_string())
                    ? args.args[0].get<std::string>()
                    : std::string("%Y-%m-%d");
            return minja::Value(format_utc_strftime(epoch_seconds, fmt));
        }));
}

} // namespace

struct ChatTemplateEngine::Impl {
    std::shared_ptr<minja::TemplateNode> root;
};

std::string preprocess_jinja_template(std::string_view raw_template) {
    std::string step1 = strip_generation_tags(raw_template);
    return rewrite_sameas_expressions(step1);
}

ChatTemplateEngine::ChatTemplateEngine() = default;
ChatTemplateEngine::~ChatTemplateEngine() = default;
ChatTemplateEngine::ChatTemplateEngine(ChatTemplateEngine&&) noexcept = default;
ChatTemplateEngine& ChatTemplateEngine::operator=(ChatTemplateEngine&&) noexcept = default;

core::Result<ChatTemplateEngine> ChatTemplateEngine::create(
    std::string template_source,
    std::string bos_token,
    std::string eos_token,
    const core::IClock* clock) {
    ChatTemplateEngine eng;
    eng.raw_source_ = std::move(template_source);
    eng.bos_token_  = std::move(bos_token);
    eng.eos_token_  = std::move(eos_token);
    eng.clock_      = clock;

    if (eng.raw_source_.empty()) {
        eng.uses_fallback_ = true;
        return eng;
    }

    eng.is_muse_atem_ =
        (eng.raw_source_.find("<atem:function_calls>") != std::string::npos) ||
        (eng.raw_source_.find("<|start|>assistant to=") != std::string::npos);
    eng.has_think_tag_ =
        (eng.raw_source_.find("<think>") != std::string::npos);
    eng.has_tool_call_tag_ =
        (eng.raw_source_.find("<tool_call>") != std::string::npos);
    eng.trims_think_reasoning_ =
        !eng.is_muse_atem_ && eng.has_think_tag_ &&
        ((eng.raw_source_.find("reasoning_content | trim") != std::string::npos) ||
         (eng.raw_source_.find("reasoning_content|trim") != std::string::npos));

    const std::string processed = preprocess_jinja_template(eng.raw_source_);
    try {
        eng.impl_ = std::make_unique<Impl>();
        eng.impl_->root = minja::Parser::parse(processed, minja::Options{
            /* .trim_blocks = */ true,
            /* .lstrip_blocks = */ true,
            /* .keep_trailing_newline = */ false,
        });
    } catch (const std::exception& ex) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            std::string("failed to parse Jinja chat_template: ") + ex.what());
    }
    return eng;
}

ParserFormat ChatTemplateEngine::recommended_parser_format() const noexcept {
    if (is_muse_atem_) {
        return ParserFormat::MuseAtem;
    }
    if (has_think_tag_ || has_tool_call_tag_) {
        return ParserFormat::GenericThink;
    }
    return ParserFormat::Plain;
}

core::Result<std::string> ChatTemplateEngine::render(const ChatTemplateInput& input) const {
    try {
        if (uses_fallback_ || !impl_ || !impl_->root) {
            return render_chatml_fallback(input, bos_token_);
        }

        nlohmann::ordered_json vars = nlohmann::ordered_json::object();
        vars["messages"]              = normalize_messages_for_template(
            input.messages, input.reasoning_preserve, trims_think_reasoning_);
        vars["add_generation_prompt"] = input.add_generation_prompt;
        vars["bos_token"]             = bos_token_;
        vars["eos_token"]             = eos_token_;

        const bool thinking_disabled =
            (input.reasoning_mode == "off") || (input.reasoning_effort == "none");

        if (input.tools.is_array() && !input.tools.empty()) {
            vars["tools"] = input.tools;
        }
        if (!input.reasoning_effort.empty()) {
            if (is_muse_atem_ && (input.reasoning_effort == "none" || input.reasoning_effort == "minimal")) {
                vars["reasoning_effort"] = "low";
            } else {
                vars["reasoning_effort"] = input.reasoning_effort;
            }
        }
        if (thinking_disabled) {
            vars["enable_thinking"] = false;
        } else if (input.reasoning_mode == "on") {
            vars["enable_thinking"] = true;
        }
        if (input.response_format.is_object() && !input.response_format.empty()) {
            vars["response_format"] = input.response_format;
        }
        if (input.extra_context.is_object()) {
            for (auto it = input.extra_context.begin(); it != input.extra_context.end(); ++it) {
                vars[it.key()] = it.value();
            }
        }

        int64_t epoch_sec = 0;
        if (input.epoch_seconds_override.has_value()) {
            epoch_sec = *input.epoch_seconds_override;
        } else if (clock_ != nullptr) {
            epoch_sec = clock_->system_epoch_ns() / 1'000'000'000LL;
        } else {
            core::RealClock rc;
            epoch_sec = rc.system_epoch_ns() / 1'000'000'000LL;
        }

        auto ctx = minja::Context::make(std::move(vars));
        // Break minja MacroNode self-referential shared_ptr<Context> cycles on scope exit
        // (including exceptions) so templates defining `{% macro %}` never leak request context.
        struct CtxCycleBreaker {
            std::shared_ptr<minja::Context>& ctx_ref;
            ~CtxCycleBreaker() {
                for (const auto& k : ctx_ref->keys()) {
                    ctx_ref->set(k, minja::Value());
                }
            }
        } ctx_guard{ctx};
        install_valinor_jinja_extensions(ctx, epoch_sec);
        std::string rendered = impl_->root->render(ctx);
        if (thinking_disabled && input.add_generation_prompt) {
            if (is_muse_atem_) {
                constexpr std::string_view kMuseGenSuffix = "<|start|>assistant";
                if (rendered.size() >= kMuseGenSuffix.size() &&
                    rendered.compare(rendered.size() - kMuseGenSuffix.size(), kMuseGenSuffix.size(), kMuseGenSuffix) == 0) {
                    rendered += " to=user<|message|>";
                }
            } else if (has_think_tag_) {
                if (rendered.size() >= 7u && rendered.compare(rendered.size() - 7u, 7u, "<think>") == 0) {
                    rendered += "</think>\n";
                } else if (rendered.size() >= 8u && rendered.compare(rendered.size() - 8u, 8u, "<think>\n") == 0) {
                    rendered += "</think>\n";
                }
            }
        }
        return rendered;
    } catch (const std::exception& ex) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            std::string("failed to render Jinja chat_template: ") + ex.what());
    }
}

} // namespace valinor::server
