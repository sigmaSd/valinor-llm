#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace valinor::server {

// ---------------------------------------------------------------------------
// Clean-Room Streaming ATEM / <think> / Tool-Call Output Parser (ADR-0002, ADR-0007)
//   - Zero regex engine, O(N) linear state machine
//   - Invariant to arbitrary chunk splits (including 1 byte at a time!)
//   - Supports Muse ATEM (to=self / to=commentary / to=user / to=<tool> + <atem:function_calls>),
//     Generic <think>...</think> + <tool_call>...</tool_call>, and Plain pass-through.
// ---------------------------------------------------------------------------

enum class ParserFormat : uint8_t {
    Plain        = 0,
    MuseAtem     = 1,
    GenericThink = 2,
};

[[nodiscard]] std::string_view parser_format_name(ParserFormat fmt) noexcept;

enum class DeltaKind : uint8_t {
    Content   = 0,
    Reasoning = 1,
    ToolCall  = 2,
};

struct ToolCallDelta {
    uint32_t    index = 0u;
    std::string id;        // e.g. "call_0"
    std::string name;      // Function name
    std::string arguments; // Canonical serialized JSON arguments object
};

struct OutputDelta {
    DeltaKind     kind          = DeltaKind::Content;
    bool          is_commentary = false; // True when sourced from Muse ATEM `to=commentary`
    std::string   text;
    ToolCallDelta tool_call;
};

enum ToolParamTypeMask : uint8_t {
    kToolParamTypeAny     = 0u,
    kToolParamTypeString  = 1u << 0u,
    kToolParamTypeInteger = 1u << 1u,
    kToolParamTypeNumber  = 1u << 2u,
    kToolParamTypeBoolean = 1u << 3u,
    kToolParamTypeArray   = 1u << 4u,
    kToolParamTypeObject  = 1u << 5u,
    kToolParamTypeNull    = 1u << 6u,
};

using ToolParamSchemaMap =
    std::unordered_map<std::string, std::unordered_map<std::string, uint8_t>>;

struct OutputParserConfig {
    ParserFormat                              format                       = ParserFormat::Plain;
    int32_t                                   reasoning_budget_tokens      = -1; // -1 = unrestricted, 0 = immediate end, > 0 = max thinking tokens
    bool                                      emit_commentary_as_content   = true;
    bool                                      start_in_user_body           = false; // True when Muse prompt prefilled " to=user<|message|>"
    bool                                      start_in_think               = false; // True when GenericThink prompt prefilled "<think>"
    bool                                      suppress_reasoning_on_budget = true;  // False when scheduler actively closes </think>\n so trailing speculative tokens stay lossless
    bool                                      allow_bare_xml_tool_calls    = false; // True when tools are declared (handles bare <function=...> without <tool_call>)
    bool                                      suppress_tool_calls          = false; // True when tool_choice == "none"
    std::shared_ptr<const ToolParamSchemaMap> tool_param_schemas = nullptr;         // Optional schema map[tool_name][param_name] -> ToolParamTypeMask
};

// Public helper for XML entity decoding (&amp;, &quot;, &#39;, &apos;, &lt;, &gt;, numeric refs).
[[nodiscard]] std::string unescape_xml_entities(std::string_view input);

class StreamingOutputParser {
public:
    explicit StreamingOutputParser(OutputParserConfig cfg = {}) noexcept;

    void reset() noexcept;

    // Feed an arbitrary UTF-8 chunk (even 1 byte at a time).
    [[nodiscard]] std::vector<OutputDelta> feed(std::string_view chunk);

    // Notify parser that one generated token arrived (used for reasoning_budget_tokens).
    // Returns true if reasoning budget was just reached or exceeded while in reasoning channel.
    bool note_token_generated() noexcept;

    // Flush any buffered bytes or pending tool-call block at end of generation.
    [[nodiscard]] std::vector<OutputDelta> finish();

    [[nodiscard]] bool     in_reasoning() const noexcept;
    [[nodiscard]] bool     reasoning_budget_exceeded() const noexcept { return reasoning_budget_exceeded_; }
    [[nodiscard]] uint32_t reasoning_tokens_used() const noexcept { return reasoning_tokens_used_; }
    [[nodiscard]] uint32_t tool_calls_emitted() const noexcept { return next_tool_call_index_; }
    [[nodiscard]] ParserFormat format() const noexcept { return cfg_.format; }

private:
    enum class AtemState : uint8_t {
        ExpectHeader = 0,
        InBody       = 1,
        Done         = 2,
    };

    enum class AtemRecipient : uint8_t {
        User       = 0,
        Self       = 1,
        Commentary = 2,
        Tool       = 3,
    };

    enum class ThinkState : uint8_t {
        Normal        = 0,
        InThink       = 1,
        InTool        = 2,
        InBareXmlFunc = 3,
    };

    void feed_muse_atem(std::string_view chunk, std::vector<OutputDelta>& out);
    void finish_muse_atem(std::vector<OutputDelta>& out);
    void flush_atem_tool_buffer(std::vector<OutputDelta>& out);

    void feed_generic_think(std::string_view chunk, std::vector<OutputDelta>& out);
    void finish_generic_think(std::vector<OutputDelta>& out);
    void emit_generic_tool_call(std::string_view body, std::vector<OutputDelta>& out);
    bool try_emit_xml_tool_calls(std::string_view body, std::vector<OutputDelta>& out);
    [[nodiscard]] uint8_t lookup_tool_param_mask(std::string_view fn_name, std::string_view param_name) const noexcept;
    void flush_think_pending_ws(std::vector<OutputDelta>& out);

    void emit_text(DeltaKind kind, std::string_view text, std::vector<OutputDelta>& out, bool is_commentary = false);

    OutputParserConfig cfg_{};

    // Muse ATEM state
    AtemState     atem_state_      = AtemState::ExpectHeader;
    AtemRecipient atem_recipient_  = AtemRecipient::User;
    std::string   atem_buf_;
    std::string   atem_tool_name_;
    std::string   atem_tool_body_;

    // Generic <think> / <tool_call> / XML <function=...> state
    ThinkState    think_state_               = ThinkState::Normal;
    bool          think_at_start_            = false;
    bool          think_hold_ws_             = false;
    bool          consume_orphan_tool_close_ = false;
    std::string   think_buf_;
    std::string   think_pending_ws_;
    std::string   think_tool_body_;

    uint32_t      next_tool_call_index_      = 0u;
    uint32_t      reasoning_tokens_used_     = 0u;
    bool          reasoning_budget_exceeded_ = false;
};

} // namespace valinor::server
