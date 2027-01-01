#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/server/output_parser.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Clean-Room Wrapper over Pinned MIT google/minja Jinja2 Engine (ADR-0007)
//   - Executes embedded GGUF tokenizer.chat_template (including Muse 17 KiB ATEM)
//   - Auto-deserializes JSON-string tool_call.function.arguments into objects
//   - Preprocesses {% generation %}/{% endgeneration %} and Jinja `sameas` tests
//   - Supplies replace, unique(case_sensitive), sort(case_sensitive), strftime_now
//   - Clean ChatML fallback when GGUF has no chat_template
// ---------------------------------------------------------------------------

struct ChatTemplateInput {
    nlohmann::ordered_json  messages;
    nlohmann::ordered_json  tools;
    bool                    add_generation_prompt = true;
    std::string             reasoning_mode        = "auto"; // "auto"|"on"|"off"
    std::string             reasoning_preserve    = "auto"; // "auto"|"on"|"off"
    std::string             reasoning_effort;               // e.g. "none"|"minimal"|"low"|"medium"|"high"|"xhigh"
    nlohmann::ordered_json  response_format;                // Optional OpenAI response_format object
    nlohmann::ordered_json  extra_context;                  // Optional extra Jinja context variables
    std::optional<int64_t>  epoch_seconds_override;         // Deterministic clock override for tests
};

// Public Zone 1 linear-scan preprocessor helper (zero regex engine).
[[nodiscard]] std::string preprocess_jinja_template(std::string_view raw_template);

class ChatTemplateEngine {
public:
    ChatTemplateEngine();
    ~ChatTemplateEngine();

    ChatTemplateEngine(const ChatTemplateEngine&) = delete;
    ChatTemplateEngine& operator=(const ChatTemplateEngine&) = delete;
    ChatTemplateEngine(ChatTemplateEngine&&) noexcept;
    ChatTemplateEngine& operator=(ChatTemplateEngine&&) noexcept;

    [[nodiscard]] static core::Result<ChatTemplateEngine> create(
        std::string template_source,
        std::string bos_token = {},
        std::string eos_token = {},
        const core::IClock* clock = nullptr);

    [[nodiscard]] core::Result<std::string> render(const ChatTemplateInput& input) const;

    [[nodiscard]] bool               uses_fallback() const noexcept { return uses_fallback_; }
    [[nodiscard]] bool               is_muse_atem() const noexcept { return is_muse_atem_; }
    [[nodiscard]] bool               supports_reasoning_effort() const noexcept {
        return raw_source_.find("reasoning_effort") != std::string::npos;
    }
    [[nodiscard]] ParserFormat       recommended_parser_format() const noexcept;
    [[nodiscard]] const std::string& source() const noexcept { return raw_source_; }
    [[nodiscard]] const std::string& bos_token() const noexcept { return bos_token_; }
    [[nodiscard]] const std::string& eos_token() const noexcept { return eos_token_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string           raw_source_;
    std::string           bos_token_;
    std::string           eos_token_;
    const core::IClock*   clock_         = nullptr;
    bool                  uses_fallback_         = false;
    bool                  is_muse_atem_          = false;
    bool                  has_think_tag_         = false;
    bool                  has_tool_call_tag_     = false;
    bool                  trims_think_reasoning_ = false;
};

} // namespace valinor::server
