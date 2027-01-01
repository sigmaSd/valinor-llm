#include "valinor/server/output_parser.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <string>
#include <string_view>

namespace valinor::server {

namespace {

constexpr std::string_view kTagStart   = "<|start|>";
constexpr std::string_view kTagMessage = "<|message|>";
constexpr std::string_view kTagEom     = "<|eom|>";
constexpr std::string_view kTagEot     = "<|eot|>";
constexpr std::string_view kTagEndText = "<|end_of_text|>";

constexpr std::string_view kTagThinkOpen  = "<think>";
constexpr std::string_view kTagThinkClose = "</think>";
constexpr std::string_view kTagToolOpen   = "<tool_call>";
constexpr std::string_view kTagToolClose  = "</tool_call>";
constexpr std::string_view kTagFuncOpen   = "<function=";
constexpr std::string_view kTagFuncClose  = "</function>";
constexpr std::string_view kTagParamOpen  = "<parameter=";
constexpr std::string_view kTagParamClose = "</parameter>";

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1u);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1u);
    }
    return s;
}

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.substr(0u, prefix.size()) == prefix;
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool is_prefix_of(std::string_view s, std::string_view target) noexcept {
    return s.size() <= target.size() && target.substr(0u, s.size()) == s;
}

// Returns the length of the longest suffix of `buf` that is a non-empty strict prefix of any tag.
template <size_t N>
size_t trailing_partial_tag_len(
    std::string_view buf,
    const std::array<std::string_view, N>& tags) noexcept {
    size_t max_hold = 0u;
    for (std::string_view tag : tags) {
        const size_t lim = std::min(buf.size(), tag.size() - 1u);
        for (size_t len = lim; len > max_hold; --len) {
            if (buf.substr(buf.size() - len) == tag.substr(0u, len)) {
                max_hold = len;
                break;
            }
        }
    }
    return max_hold;
}

void append_utf8_codepoint(uint32_t cp, std::string& out) {
    if ((cp >= 0xD800u && cp <= 0xDFFFu) || cp > 0x10FFFFu) {
        cp = 0xFFFDu;
    }
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string safe_dump_json(const nlohmann::ordered_json& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

bool is_clean_json_number(std::string_view s) noexcept {
    if (s.empty()) {
        return false;
    }
    size_t i = 0u;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
        if (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false; // Preserve leading-zero strings like "007"
        }
    } else if (std::isdigit(static_cast<unsigned char>(s[i]))) {
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
            ++i;
        }
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
    }
    return i == s.size();
}

nlohmann::ordered_json coerce_atem_parameter_value(std::string_view raw) {
    if (raw == "true") {
        return true;
    }
    if (raw == "false") {
        return false;
    }
    if (raw == "null") {
        return nullptr;
    }
    const std::string_view trimmed = trim_ascii(raw);
    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
        auto parsed = nlohmann::ordered_json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
        if (!parsed.is_discarded()) {
            return parsed;
        }
    }
    // Only coerce exact unpadded JSON numbers (preserving leading/trailing spaces on strings!)
    if (is_clean_json_number(raw)) {
        auto parsed = nlohmann::ordered_json::parse(raw.begin(), raw.end(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_number()) {
            return parsed;
        }
    }
    return std::string(raw);
}

bool is_clean_json_integer(std::string_view s) noexcept {
    if (s.empty()) {
        return false;
    }
    size_t i = 0u;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        return i + 1u == s.size();
    }
    if (!std::isdigit(static_cast<unsigned char>(s[i]))) {
        return false;
    }
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
    return i == s.size();
}

std::string_view strip_single_xml_param_newlines(std::string_view sv) noexcept {
    // Cascade-3 / Qwen3-Coder templates wrap parameter values in one leading & one trailing
    // newline (`<parameter=k>\nVALUE\n</parameter>`). Strip at most one leading and one
    // trailing line break so code indentation, internal newlines, and intentional blank lines
    // stay 100% verbatim.
    if (starts_with(sv, "\r\n")) {
        sv.remove_prefix(2u);
    } else if (!sv.empty() && sv.front() == '\n') {
        sv.remove_prefix(1u);
    }
    if (sv.size() >= 2u && sv[sv.size() - 2u] == '\r' && sv.back() == '\n') {
        sv.remove_suffix(2u);
    } else if (!sv.empty() && sv.back() == '\n') {
        sv.remove_suffix(1u);
    }
    return sv;
}

bool is_valid_xml_ident(std::string_view name) noexcept {
    if (name.empty()) {
        return false;
    }
    for (char c : name) {
        if (c == '<' || c == '>' || c == '"' || c == '\'' ||
            std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

size_t skip_ascii_ws(std::string_view sv, size_t pos) noexcept {
    while (pos < sv.size() && std::isspace(static_cast<unsigned char>(sv[pos]))) {
        ++pos;
    }
    return pos;
}

bool match_xml_named_open(
    std::string_view sv,
    size_t pos,
    std::string_view open_tag,
    size_t& gt_out) noexcept {
    if (!starts_with(sv.substr(pos), open_tag)) {
        return false;
    }
    const size_t gt = sv.find('>', pos + open_tag.size());
    if (gt == std::string_view::npos) {
        return false;
    }
    const std::string_view ident =
        trim_ascii(sv.substr(pos + open_tag.size(), gt - (pos + open_tag.size())));
    if (!is_valid_xml_ident(ident)) {
        return false;
    }
    gt_out = gt;
    return true;
}

bool is_valid_func_close_tail(std::string_view tail) noexcept {
    return tail.empty() || starts_with(tail, kTagFuncOpen) ||
           starts_with(tail, kTagToolOpen) || starts_with(tail, kTagToolClose);
}

bool is_valid_tool_close_tail(std::string_view tail) noexcept {
    return tail.empty() || starts_with(tail, kTagToolOpen) ||
           starts_with(tail, kTagFuncOpen);
}

bool is_valid_param_close_tail(std::string_view tail, bool allow_func_close) noexcept {
    if (tail.empty() || starts_with(tail, kTagParamOpen)) {
        return true;
    }
    if (allow_func_close && starts_with(tail, kTagFuncClose)) {
        const size_t after_fn = skip_ascii_ws(tail, kTagFuncClose.size());
        return is_valid_func_close_tail(tail.substr(after_fn));
    }
    if (starts_with(tail, kTagToolClose)) {
        const size_t after_tc = skip_ascii_ws(tail, kTagToolClose.size());
        return is_valid_tool_close_tail(tail.substr(after_tc));
    }
    return false;
}

struct XmlNestingState {
    int tool_depth  = 0;
    int func_depth  = 0;
    int param_depth = 0;
};

XmlNestingState analyze_xml_nesting(std::string_view text, bool started_in_tool) noexcept {
    XmlNestingState st{};
    st.tool_depth = started_in_tool ? 1 : 0;
    size_t pos    = 0u;
    while (pos < text.size()) {
        const size_t lt = text.find('<', pos);
        if (lt == std::string_view::npos) {
            break;
        }
        const std::string_view rem = text.substr(lt);
        size_t gt = 0u;
        if (starts_with(rem, kTagToolOpen)) {
            if (st.param_depth > 0) {
                ++st.tool_depth;
            }
            pos = lt + kTagToolOpen.size();
        } else if (starts_with(rem, kTagToolClose)) {
            if (st.tool_depth > (started_in_tool ? 1 : 0)) {
                --st.tool_depth;
            }
            pos = lt + kTagToolClose.size();
        } else if (match_xml_named_open(text, lt, kTagFuncOpen, gt)) {
            ++st.func_depth;
            pos = gt + 1u;
        } else if (starts_with(rem, kTagFuncClose)) {
            if (st.func_depth > 1 || (st.func_depth == 1 && st.param_depth == 0)) {
                --st.func_depth;
            }
            pos = lt + kTagFuncClose.size();
        } else if (match_xml_named_open(text, lt, kTagParamOpen, gt)) {
            ++st.param_depth;
            pos = gt + 1u;
        } else if (starts_with(rem, kTagParamClose)) {
            if (st.param_depth > 1) {
                --st.param_depth;
            } else if (st.param_depth == 1) {
                const size_t after = skip_ascii_ws(text, lt + kTagParamClose.size());
                if (is_valid_param_close_tail(text.substr(after), /*allow_func_close=*/true)) {
                    --st.param_depth;
                }
            }
            pos = lt + kTagParamClose.size();
        } else {
            pos = lt + 1u;
        }
    }
    return st;
}

size_t find_xml_param_close(std::string_view fn_body, size_t start) noexcept {
    size_t first_hit       = std::string_view::npos;
    int    param_depth     = 1;
    bool   saw_nested_open = false;
    size_t pos             = start;
    while (pos < fn_body.size()) {
        const size_t lt = fn_body.find('<', pos);
        if (lt == std::string_view::npos) {
            break;
        }
        size_t gt = 0u;
        if (match_xml_named_open(fn_body, lt, kTagParamOpen, gt)) {
            ++param_depth;
            saw_nested_open = true;
            pos = gt + 1u;
            continue;
        }
        if (starts_with(fn_body.substr(lt), kTagParamClose)) {
            if (first_hit == std::string_view::npos) {
                first_hit = lt;
            }
            if (param_depth > 1) {
                --param_depth;
            } else {
                const size_t after = skip_ascii_ws(fn_body, lt + kTagParamClose.size());
                if (is_valid_param_close_tail(fn_body.substr(after), /*allow_func_close=*/false)) {
                    return lt;
                }
            }
            pos = lt + kTagParamClose.size();
            continue;
        }
        pos = lt + 1u;
    }
    return saw_nested_open ? std::string_view::npos : first_hit;
}

size_t find_xml_func_close(std::string_view sv, size_t start) noexcept {
    size_t first_hit                 = std::string_view::npos;
    size_t first_boundary_hit        = std::string_view::npos;
    size_t closed_param_boundary_hit = std::string_view::npos;
    int    func_depth                = 1;
    int    param_depth               = 0;
    size_t pos                       = start;
    while (pos < sv.size()) {
        const size_t lt = sv.find('<', pos);
        if (lt == std::string_view::npos) {
            break;
        }
        size_t gt = 0u;
        if (match_xml_named_open(sv, lt, kTagFuncOpen, gt)) {
            ++func_depth;
            pos = gt + 1u;
            continue;
        }
        if (match_xml_named_open(sv, lt, kTagParamOpen, gt)) {
            ++param_depth;
            pos = gt + 1u;
            continue;
        }
        const std::string_view rem = sv.substr(lt);
        if (starts_with(rem, kTagParamClose)) {
            if (param_depth > 1) {
                --param_depth;
            } else if (param_depth == 1) {
                const size_t after = skip_ascii_ws(sv, lt + kTagParamClose.size());
                if (is_valid_param_close_tail(sv.substr(after), /*allow_func_close=*/true)) {
                    --param_depth;
                }
            }
            pos = lt + kTagParamClose.size();
            continue;
        }
        if (starts_with(rem, kTagFuncClose)) {
            if (first_hit == std::string_view::npos) {
                first_hit = lt;
            }
            const size_t after = skip_ascii_ws(sv, lt + kTagFuncClose.size());
            const bool valid_boundary = is_valid_func_close_tail(sv.substr(after));
            if (func_depth > 1) {
                --func_depth;
                if (valid_boundary && param_depth == 0) {
                    closed_param_boundary_hit = lt;
                }
            } else if (valid_boundary && param_depth == 0) {
                return lt;
            } else if (valid_boundary && first_boundary_hit == std::string_view::npos) {
                first_boundary_hit = lt;
            }
            pos = lt + kTagFuncClose.size();
            continue;
        }
        pos = lt + 1u;
    }
    if (closed_param_boundary_hit != std::string_view::npos) {
        return closed_param_boundary_hit;
    }
    return (first_boundary_hit != std::string_view::npos) ? first_boundary_hit : first_hit;
}

nlohmann::ordered_json coerce_xml_parameter_value(std::string_view raw, uint8_t type_mask) {
    if (type_mask == kToolParamTypeAny) {
        return coerce_atem_parameter_value(raw);
    }
    if (type_mask == kToolParamTypeString) {
        return std::string(raw);
    }
    const std::string_view trimmed = trim_ascii(raw);
    if ((type_mask & kToolParamTypeNull) != 0u) {
        if (trimmed == "null" || trimmed == "None") {
            return nullptr;
        }
    }
    if ((type_mask & kToolParamTypeBoolean) != 0u) {
        if (trimmed == "true" || trimmed == "True" || trimmed == "TRUE") {
            return true;
        }
        if (trimmed == "false" || trimmed == "False" || trimmed == "FALSE") {
            return false;
        }
    }
    if ((type_mask & kToolParamTypeInteger) != 0u && is_clean_json_integer(trimmed)) {
        auto parsed = nlohmann::ordered_json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_number_integer()) {
            return parsed;
        }
    }
    if ((type_mask & kToolParamTypeNumber) != 0u && is_clean_json_number(trimmed)) {
        auto parsed = nlohmann::ordered_json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_number()) {
            return parsed;
        }
    }
    if ((type_mask & kToolParamTypeArray) != 0u && !trimmed.empty() && trimmed.front() == '[') {
        auto parsed = nlohmann::ordered_json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_array()) {
            return parsed;
        }
    }
    if ((type_mask & kToolParamTypeObject) != 0u && !trimmed.empty() && trimmed.front() == '{') {
        auto parsed = nlohmann::ordered_json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_object()) {
            return parsed;
        }
    }
    return std::string(raw);
}

// Extracts `name="..."` or `name='...'` attribute inside an XML tag header.
bool extract_name_attr(std::string_view tag_attrs, std::string& out_name) {
    size_t pos = 0u;
    while (pos < tag_attrs.size()) {
        const size_t np = tag_attrs.find("name", pos);
        if (np == std::string_view::npos) {
            return false;
        }
        if (np > 0u && (std::isalnum(static_cast<unsigned char>(tag_attrs[np - 1u])) || tag_attrs[np - 1u] == '_')) {
            pos = np + 4u;
            continue;
        }
        size_t i = np + 4u;
        while (i < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[i]))) {
            ++i;
        }
        if (i >= tag_attrs.size() || tag_attrs[i] != '=') {
            pos = np + 4u;
            continue;
        }
        ++i;
        while (i < tag_attrs.size() && std::isspace(static_cast<unsigned char>(tag_attrs[i]))) {
            ++i;
        }
        if (i >= tag_attrs.size() || (tag_attrs[i] != '"' && tag_attrs[i] != '\'')) {
            pos = i;
            continue;
        }
        const char quote = tag_attrs[i++];
        const size_t end_q = tag_attrs.find(quote, i);
        if (end_q == std::string_view::npos) {
            return false;
        }
        out_name = unescape_xml_entities(tag_attrs.substr(i, end_q - i));
        return true;
    }
    return false;
}

std::string serialize_arguments_json(const nlohmann::ordered_json& args) {
    if (args.is_string()) {
        return args.get<std::string>();
    }
    if (args.is_object() || args.is_array()) {
        return safe_dump_json(args);
    }
    return "{}";
}

} // namespace

std::string_view parser_format_name(ParserFormat fmt) noexcept {
    switch (fmt) {
        case ParserFormat::Plain:        return "plain";
        case ParserFormat::MuseAtem:     return "muse_atem";
        case ParserFormat::GenericThink: return "generic_think";
    }
    return "plain";
}

std::string unescape_xml_entities(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    size_t i = 0u;
    while (i < input.size()) {
        if (input[i] != '&') {
            out.push_back(input[i++]);
            continue;
        }
        const size_t semi = input.find(';', i + 1u);
        if (semi == std::string_view::npos || semi - i > 12u) {
            out.push_back(input[i++]);
            continue;
        }
        const std::string_view ent = input.substr(i + 1u, semi - (i + 1u));
        if (ent == "amp") {
            out.push_back('&');
        } else if (ent == "quot") {
            out.push_back('"');
        } else if (ent == "apos" || ent == "#39") {
            out.push_back('\'');
        } else if (ent == "lt") {
            out.push_back('<');
        } else if (ent == "gt") {
            out.push_back('>');
        } else if (ent.size() >= 2u && ent[0] == '#') {
            uint32_t cp = 0u;
            bool ok = false;
            if ((ent[1] == 'x' || ent[1] == 'X') && ent.size() >= 3u) {
                ok = true;
                for (size_t k = 2u; k < ent.size(); ++k) {
                    const char c = ent[k];
                    uint32_t d = 0u;
                    if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
                    else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
                    else { ok = false; break; }
                    if (cp <= 0x10FFFFu) {
                        cp = (cp << 4u) | d;
                    }
                }
            } else {
                ok = true;
                for (size_t k = 1u; k < ent.size(); ++k) {
                    const char c = ent[k];
                    if (c < '0' || c > '9') { ok = false; break; }
                    if (cp <= 0x10FFFFu) {
                        cp = cp * 10u + static_cast<uint32_t>(c - '0');
                    }
                }
            }
            if (ok) {
                append_utf8_codepoint(cp, out);
            } else {
                out.append(input.substr(i, semi - i + 1u));
            }
        } else {
            out.append(input.substr(i, semi - i + 1u));
        }
        i = semi + 1u;
    }
    return out;
}

StreamingOutputParser::StreamingOutputParser(OutputParserConfig cfg) noexcept
    : cfg_(std::move(cfg)),
      reasoning_budget_exceeded_(cfg_.reasoning_budget_tokens == 0) {
    if (cfg_.format == ParserFormat::MuseAtem && cfg_.start_in_user_body) {
        atem_state_     = AtemState::InBody;
        atem_recipient_ = AtemRecipient::User;
    }
    if (cfg_.format == ParserFormat::GenericThink) {
        if (cfg_.start_in_think) {
            think_state_    = ThinkState::InThink;
            think_at_start_ = true;
        } else {
            think_hold_ws_ = !cfg_.suppress_tool_calls;
        }
    }
}

void StreamingOutputParser::reset() noexcept {
    atem_state_                = (cfg_.format == ParserFormat::MuseAtem && cfg_.start_in_user_body)
                                     ? AtemState::InBody
                                     : AtemState::ExpectHeader;
    atem_recipient_            = AtemRecipient::User;
    atem_buf_.clear();
    atem_tool_name_.clear();
    atem_tool_body_.clear();
    think_state_               = (cfg_.format == ParserFormat::GenericThink && cfg_.start_in_think)
                                     ? ThinkState::InThink
                                     : ThinkState::Normal;
    think_at_start_            = (cfg_.format == ParserFormat::GenericThink && cfg_.start_in_think);
    think_hold_ws_             = (cfg_.format == ParserFormat::GenericThink && !cfg_.start_in_think && !cfg_.suppress_tool_calls);
    consume_orphan_tool_close_ = false;
    think_buf_.clear();
    think_pending_ws_.clear();
    think_tool_body_.clear();
    next_tool_call_index_      = 0u;
    reasoning_tokens_used_     = 0u;
    reasoning_budget_exceeded_ = (cfg_.reasoning_budget_tokens == 0);
}

bool StreamingOutputParser::in_reasoning() const noexcept {
    if (cfg_.format == ParserFormat::MuseAtem) {
        if (atem_state_ != AtemState::InBody) {
            return false;
        }
        return atem_recipient_ == AtemRecipient::Self ||
               (atem_recipient_ == AtemRecipient::Commentary && !cfg_.emit_commentary_as_content);
    }
    if (cfg_.format == ParserFormat::GenericThink) {
        return think_state_ == ThinkState::InThink;
    }
    return false;
}

bool StreamingOutputParser::note_token_generated() noexcept {
    if (!in_reasoning()) {
        return false;
    }
    if (cfg_.reasoning_budget_tokens == 0) {
        reasoning_budget_exceeded_ = true;
        return true;
    }
    ++reasoning_tokens_used_;
    if (cfg_.reasoning_budget_tokens > 0 &&
        reasoning_tokens_used_ >= static_cast<uint32_t>(cfg_.reasoning_budget_tokens)) {
        reasoning_budget_exceeded_ = true;
        return true;
    }
    return false;
}

void StreamingOutputParser::emit_text(
    DeltaKind kind,
    std::string_view text,
    std::vector<OutputDelta>& out,
    bool is_commentary) {
    if (text.empty()) {
        return;
    }
    if (kind == DeltaKind::Reasoning && reasoning_budget_exceeded_ && cfg_.suppress_reasoning_on_budget) {
        return;
    }
    if (!out.empty() && out.back().kind == kind && out.back().is_commentary == is_commentary) {
        out.back().text.append(text);
        return;
    }
    OutputDelta d{};
    d.kind          = kind;
    d.is_commentary = is_commentary;
    d.text          = std::string(text);
    out.push_back(std::move(d));
}

std::vector<OutputDelta> StreamingOutputParser::feed(std::string_view chunk) {
    std::vector<OutputDelta> out;
    if (chunk.empty()) {
        return out;
    }
    switch (cfg_.format) {
        case ParserFormat::Plain:
            emit_text(DeltaKind::Content, chunk, out);
            break;
        case ParserFormat::MuseAtem:
            feed_muse_atem(chunk, out);
            break;
        case ParserFormat::GenericThink:
            feed_generic_think(chunk, out);
            break;
    }
    return out;
}

std::vector<OutputDelta> StreamingOutputParser::finish() {
    std::vector<OutputDelta> out;
    switch (cfg_.format) {
        case ParserFormat::Plain:
            break;
        case ParserFormat::MuseAtem:
            finish_muse_atem(out);
            break;
        case ParserFormat::GenericThink:
            finish_generic_think(out);
            break;
    }
    return out;
}

void StreamingOutputParser::flush_atem_tool_buffer(std::vector<OutputDelta>& out) {
    const std::string body = std::move(atem_tool_body_);
    atem_tool_body_.clear();
    const std::string_view sv = trim_ascii(body);
    if (sv.empty()) {
        return;
    }

    // 1. Parse all <atem:invoke name="...">...</atem:invoke> blocks (clean-room linear scan, ZERO regex!)
    constexpr std::string_view kInvokeOpen   = "<atem:invoke";
    constexpr std::string_view kInvokeClose  = "</atem:invoke>";
    constexpr std::string_view kParamOpen    = "<atem:parameter";
    constexpr std::string_view kParamClose   = "</atem:parameter>";

    size_t cursor = 0u;
    bool emitted_any = false;
    while (cursor < sv.size()) {
        const size_t inv_pos = sv.find(kInvokeOpen, cursor);
        if (inv_pos == std::string_view::npos) {
            break;
        }
        const size_t inv_gt = sv.find('>', inv_pos + kInvokeOpen.size());
        if (inv_gt == std::string_view::npos) {
            break;
        }
        std::string fn_name = atem_tool_name_;
        (void)extract_name_attr(sv.substr(inv_pos + kInvokeOpen.size(), inv_gt - (inv_pos + kInvokeOpen.size())), fn_name);

        const size_t inv_end = sv.find(kInvokeClose, inv_gt + 1u);
        const size_t body_end = (inv_end == std::string_view::npos) ? sv.size() : inv_end;
        const std::string_view inv_body = sv.substr(inv_gt + 1u, body_end - (inv_gt + 1u));

        nlohmann::ordered_json args = nlohmann::ordered_json::object();
        size_t pcur = 0u;
        while (pcur < inv_body.size()) {
            const size_t p_pos = inv_body.find(kParamOpen, pcur);
            if (p_pos == std::string_view::npos) {
                break;
            }
            const size_t p_gt = inv_body.find('>', p_pos + kParamOpen.size());
            if (p_gt == std::string_view::npos) {
                break;
            }
            std::string p_name;
            const bool has_name = extract_name_attr(
                inv_body.substr(p_pos + kParamOpen.size(), p_gt - (p_pos + kParamOpen.size())),
                p_name);
            const size_t p_end = inv_body.find(kParamClose, p_gt + 1u);
            if (p_end == std::string_view::npos) {
                break;
            }
            if (has_name) {
                const std::string p_val = unescape_xml_entities(
                    inv_body.substr(p_gt + 1u, p_end - (p_gt + 1u)));
                args[p_name] = coerce_atem_parameter_value(p_val);
            }
            pcur = p_end + kParamClose.size();
        }

        OutputDelta d{};
        d.kind                = DeltaKind::ToolCall;
        d.tool_call.index     = next_tool_call_index_;
        d.tool_call.id        = "call_" + std::to_string(next_tool_call_index_);
        d.tool_call.name      = std::move(fn_name);
        d.tool_call.arguments = safe_dump_json(args);
        ++next_tool_call_index_;
        out.push_back(std::move(d));
        emitted_any = true;

        if (inv_end == std::string_view::npos) {
            break;
        }
        cursor = inv_end + kInvokeClose.size();
    }

    if (emitted_any) {
        return;
    }

    // 2. Fallback: plain JSON body inside to=<tool_name><|message|>{...}<|eom|>
    auto parsed = nlohmann::ordered_json::parse(sv.begin(), sv.end(), nullptr, false);
    if (!parsed.is_discarded() && parsed.is_object()) {
        std::string fn_name = atem_tool_name_;
        std::string fn_args;
        if (parsed.contains("name") && parsed["name"].is_string() && parsed.contains("arguments")) {
            fn_name = parsed["name"].get<std::string>();
            fn_args = serialize_arguments_json(parsed["arguments"]);
        } else {
            fn_args = safe_dump_json(parsed);
        }
        OutputDelta d{};
        d.kind                = DeltaKind::ToolCall;
        d.tool_call.index     = next_tool_call_index_;
        d.tool_call.id        = "call_" + std::to_string(next_tool_call_index_);
        d.tool_call.name      = std::move(fn_name);
        d.tool_call.arguments = std::move(fn_args);
        ++next_tool_call_index_;
        out.push_back(std::move(d));
    }
}

void StreamingOutputParser::feed_muse_atem(std::string_view chunk, std::vector<OutputDelta>& out) {
    atem_buf_.append(chunk);

    static constexpr std::array<std::string_view, 4> kBodyTags = {
        kTagEom, kTagEot, kTagEndText, kTagStart,
    };

    while (!atem_buf_.empty()) {
        if (atem_state_ == AtemState::Done) {
            atem_buf_.clear();
            break;
        }

        if (atem_state_ == AtemState::ExpectHeader) {
            size_t lead = 0u;
            while (lead < atem_buf_.size() && std::isspace(static_cast<unsigned char>(atem_buf_[lead]))) {
                ++lead;
            }
            const std::string_view s = std::string_view(atem_buf_).substr(lead);
            if (s.empty()) {
                if (atem_buf_.size() >= 64u) {
                    atem_recipient_ = AtemRecipient::User;
                    atem_state_     = AtemState::InBody;
                    continue;
                }
                break;
            }

            // Skip stray control boundaries before a header
            if (starts_with(s, kTagEom)) {
                atem_buf_.erase(0u, lead + kTagEom.size());
                continue;
            }
            if (starts_with(s, kTagEot)) {
                atem_buf_.erase(0u, lead + kTagEot.size());
                atem_state_ = AtemState::Done;
                break;
            }
            if (starts_with(s, kTagEndText)) {
                atem_buf_.erase(0u, lead + kTagEndText.size());
                atem_state_ = AtemState::Done;
                break;
            }

            const bool header_started = starts_with(s, kTagStart) || starts_with(s, "to=");
            if (header_started) {
                const size_t msg_pos = atem_buf_.find(kTagMessage);
                if (msg_pos != std::string::npos) {
                    const std::string_view hdr = std::string_view(atem_buf_).substr(0u, msg_pos);
                    std::string_view recipient = "user";
                    if (const size_t to_pos = hdr.rfind("to="); to_pos != std::string_view::npos) {
                        recipient = trim_ascii(hdr.substr(to_pos + 3u));
                    }
                    if (recipient == "self") {
                        atem_recipient_ = AtemRecipient::Self;
                        atem_tool_name_.clear();
                    } else if (recipient == "commentary") {
                        atem_recipient_ = AtemRecipient::Commentary;
                        atem_tool_name_.clear();
                    } else if (recipient == "user" || recipient.empty() || cfg_.suppress_tool_calls) {
                        atem_recipient_ = AtemRecipient::User;
                        atem_tool_name_.clear();
                    } else {
                        atem_recipient_ = AtemRecipient::Tool;
                        atem_tool_name_ = std::string(recipient);
                        atem_tool_body_.clear();
                    }
                    atem_buf_.erase(0u, msg_pos + kTagMessage.size());
                    atem_state_ = AtemState::InBody;
                    continue;
                }
                if (atem_buf_.size() < 256u) {
                    break; // Wait for <|message|>
                }
                // Malformed oversized header -> treat as plain user content
                atem_recipient_ = AtemRecipient::User;
                atem_state_     = AtemState::InBody;
                continue;
            }

            // Still a strict prefix of a valid header/control token? Wait for more bytes.
            if (is_prefix_of(s, kTagStart) || is_prefix_of(s, "to=") ||
                is_prefix_of(s, kTagEom) || is_prefix_of(s, kTagEot) || is_prefix_of(s, kTagEndText)) {
                break;
            }

            // Cannot be a Muse ATEM header (e.g. plain text / Toy-Muse output) -> emit as User body!
            atem_recipient_ = AtemRecipient::User;
            atem_state_     = AtemState::InBody;
            continue;
        }

        // AtemState::InBody: find earliest terminating control tag
        size_t earliest_pos = std::string::npos;
        size_t earliest_idx = 0u;
        for (size_t ti = 0u; ti < kBodyTags.size(); ++ti) {
            const size_t p = atem_buf_.find(kBodyTags[ti]);
            if (p != std::string::npos && p < earliest_pos) {
                earliest_pos = p;
                earliest_idx = ti;
            }
        }

        auto emit_body_span = [&](std::string_view span) {
            if (span.empty()) return;
            switch (atem_recipient_) {
                case AtemRecipient::Self:
                    emit_text(DeltaKind::Reasoning, span, out);
                    break;
                case AtemRecipient::Commentary:
                    emit_text(
                        cfg_.emit_commentary_as_content ? DeltaKind::Content : DeltaKind::Reasoning,
                        span,
                        out,
                        /*is_commentary=*/true);
                    break;
                case AtemRecipient::User:
                    emit_text(DeltaKind::Content, span, out);
                    break;
                case AtemRecipient::Tool:
                    atem_tool_body_.append(span);
                    break;
            }
        };

        if (earliest_pos != std::string::npos) {
            emit_body_span(std::string_view(atem_buf_).substr(0u, earliest_pos));
            if (atem_recipient_ == AtemRecipient::Tool) {
                flush_atem_tool_buffer(out);
            }
            const std::string_view matched_tag = kBodyTags[earliest_idx];
            if (matched_tag == kTagStart) {
                // Leave <|start|> in buffer for ExpectHeader to consume
                atem_buf_.erase(0u, earliest_pos);
                atem_state_ = AtemState::ExpectHeader;
            } else if (matched_tag == kTagEom) {
                atem_buf_.erase(0u, earliest_pos + matched_tag.size());
                atem_state_ = AtemState::ExpectHeader;
            } else {
                // <|eot|> or <|end_of_text|>
                atem_buf_.erase(0u, earliest_pos + matched_tag.size());
                atem_state_ = AtemState::Done;
            }
            continue;
        }

        // No complete tag in atem_buf_: emit everything before trailing partial-tag holdback!
        const size_t hold = trailing_partial_tag_len(atem_buf_, kBodyTags);
        const size_t safe = atem_buf_.size() - hold;
        if (safe > 0u) {
            emit_body_span(std::string_view(atem_buf_).substr(0u, safe));
            atem_buf_.erase(0u, safe);
        }
        break;
    }
}

void StreamingOutputParser::finish_muse_atem(std::vector<OutputDelta>& out) {
    if (atem_state_ == AtemState::Done) {
        atem_buf_.clear();
        return;
    }
    if (!atem_buf_.empty()) {
        if (atem_state_ == AtemState::ExpectHeader) {
            const std::string_view t = trim_ascii(atem_buf_);
            if (t != kTagEom && t != kTagEot && t != kTagEndText) {
                emit_text(DeltaKind::Content, atem_buf_, out);
            }
        } else {
            switch (atem_recipient_) {
                case AtemRecipient::Self:
                    emit_text(DeltaKind::Reasoning, atem_buf_, out);
                    break;
                case AtemRecipient::Commentary:
                    emit_text(
                        cfg_.emit_commentary_as_content ? DeltaKind::Content : DeltaKind::Reasoning,
                        atem_buf_,
                        out,
                        /*is_commentary=*/true);
                    break;
                case AtemRecipient::User:
                    emit_text(DeltaKind::Content, atem_buf_, out);
                    break;
                case AtemRecipient::Tool:
                    atem_tool_body_.append(atem_buf_);
                    break;
            }
        }
        atem_buf_.clear();
    }
    if (atem_recipient_ == AtemRecipient::Tool && !atem_tool_body_.empty()) {
        flush_atem_tool_buffer(out);
    }
}

uint8_t StreamingOutputParser::lookup_tool_param_mask(
    std::string_view fn_name,
    std::string_view param_name) const noexcept {
    if (!cfg_.tool_param_schemas) {
        return kToolParamTypeAny;
    }
    const auto fn_it = cfg_.tool_param_schemas->find(std::string(fn_name));
    if (fn_it == cfg_.tool_param_schemas->end()) {
        return kToolParamTypeAny;
    }
    const auto p_it = fn_it->second.find(std::string(param_name));
    return (p_it == fn_it->second.end()) ? kToolParamTypeAny : p_it->second;
}

void StreamingOutputParser::flush_think_pending_ws(std::vector<OutputDelta>& out) {
    if (!think_pending_ws_.empty()) {
        emit_text(DeltaKind::Content, think_pending_ws_, out);
        think_pending_ws_.clear();
    }
    think_hold_ws_ = false;
}

bool StreamingOutputParser::try_emit_xml_tool_calls(std::string_view body, std::vector<OutputDelta>& out) {
    size_t cursor      = 0u;
    bool   emitted_any = false;
    while (cursor < body.size()) {
        const size_t fn_pos = body.find(kTagFuncOpen, cursor);
        if (fn_pos == std::string_view::npos) {
            break;
        }
        const size_t fn_gt = body.find('>', fn_pos + kTagFuncOpen.size());
        if (fn_gt == std::string_view::npos) {
            break;
        }
        const std::string_view raw_fn_name = trim_ascii(
            body.substr(fn_pos + kTagFuncOpen.size(), fn_gt - (fn_pos + kTagFuncOpen.size())));
        if (!is_valid_xml_ident(raw_fn_name)) {
            cursor = fn_pos + kTagFuncOpen.size();
            continue;
        }

        const size_t fn_end   = find_xml_func_close(body, fn_gt + 1u);
        const size_t body_end = (fn_end == std::string_view::npos) ? body.size() : fn_end;
        const std::string_view fn_body = body.substr(fn_gt + 1u, body_end - (fn_gt + 1u));

        nlohmann::ordered_json args = nlohmann::ordered_json::object();
        size_t pcur = 0u;
        while (pcur < fn_body.size()) {
            const size_t p_pos = fn_body.find(kTagParamOpen, pcur);
            if (p_pos == std::string_view::npos) {
                break;
            }
            const size_t p_gt = fn_body.find('>', p_pos + kTagParamOpen.size());
            if (p_gt == std::string_view::npos) {
                break;
            }
            const std::string_view raw_p_name = trim_ascii(
                fn_body.substr(p_pos + kTagParamOpen.size(), p_gt - (p_pos + kTagParamOpen.size())));
            if (!is_valid_xml_ident(raw_p_name)) {
                pcur = p_pos + kTagParamOpen.size();
                continue;
            }

            const size_t p_end = find_xml_param_close(fn_body, p_gt + 1u);
            size_t val_end     = fn_body.size();
            size_t next_pcur   = fn_body.size();
            if (p_end != std::string_view::npos) {
                val_end   = p_end;
                next_pcur = p_end + kTagParamClose.size();
            } else {
                const size_t next_open = fn_body.find(kTagParamOpen, p_gt + 1u);
                if (next_open != std::string_view::npos) {
                    val_end   = next_open;
                    next_pcur = next_open;
                }
            }

            const std::string_view raw_val = strip_single_xml_param_newlines(
                fn_body.substr(p_gt + 1u, val_end - (p_gt + 1u)));
            const uint8_t mask = lookup_tool_param_mask(raw_fn_name, raw_p_name);
            args[std::string(raw_p_name)] = coerce_xml_parameter_value(raw_val, mask);
            pcur = next_pcur;
        }

        OutputDelta d{};
        d.kind                = DeltaKind::ToolCall;
        d.tool_call.index     = next_tool_call_index_;
        d.tool_call.id        = "call_" + std::to_string(next_tool_call_index_);
        d.tool_call.name      = std::string(raw_fn_name);
        d.tool_call.arguments = safe_dump_json(args);
        ++next_tool_call_index_;
        out.push_back(std::move(d));
        emitted_any = true;

        cursor = (fn_end == std::string_view::npos) ? body.size() : (fn_end + kTagFuncClose.size());
    }
    return emitted_any;
}

void StreamingOutputParser::emit_generic_tool_call(std::string_view body, std::vector<OutputDelta>& out) {
    const std::string_view sv = trim_ascii(body);
    if (sv.empty()) {
        return;
    }

    // 1. Nemotron-3 / Cascade-3 / Qwen3-Coder XML `<function=NAME><parameter=KEY>VALUE</parameter></function>`
    if (sv.find(kTagFuncOpen) != std::string_view::npos && try_emit_xml_tool_calls(body, out)) {
        return;
    }

    // 2. Standard JSON `<tool_call>{"name":..., "arguments":...}</tool_call>`
    auto parsed = nlohmann::ordered_json::parse(sv.begin(), sv.end(), nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        emit_text(DeltaKind::Content, body, out);
        return;
    }
    std::string fn_name;
    std::string fn_args = "{}";
    if (parsed.contains("name") && parsed["name"].is_string()) {
        fn_name = parsed["name"].get<std::string>();
    } else if (parsed.contains("function") && parsed["function"].is_object() &&
               parsed["function"].contains("name") && parsed["function"]["name"].is_string()) {
        fn_name = parsed["function"]["name"].get<std::string>();
        if (parsed["function"].contains("arguments")) {
            fn_args = serialize_arguments_json(parsed["function"]["arguments"]);
        }
    }
    if (parsed.contains("arguments")) {
        fn_args = serialize_arguments_json(parsed["arguments"]);
    }
    if (fn_name.empty()) {
        emit_text(DeltaKind::Content, body, out);
        return;
    }
    OutputDelta d{};
    d.kind                = DeltaKind::ToolCall;
    d.tool_call.index     = next_tool_call_index_;
    d.tool_call.id        = "call_" + std::to_string(next_tool_call_index_);
    d.tool_call.name      = std::move(fn_name);
    d.tool_call.arguments = std::move(fn_args);
    ++next_tool_call_index_;
    out.push_back(std::move(d));
}

void StreamingOutputParser::feed_generic_think(std::string_view chunk, std::vector<OutputDelta>& out) {
    think_buf_.append(chunk);

    static constexpr std::array<std::string_view, 1> kThinkOpenOnly      = {kTagThinkOpen};
    static constexpr std::array<std::string_view, 2> kNormalTags         = {kTagThinkOpen, kTagToolOpen};
    static constexpr std::array<std::string_view, 3> kNormalTagsWithFunc = {kTagThinkOpen, kTagToolOpen, kTagFuncOpen};
    static constexpr std::array<std::string_view, 1> kThinkTags          = {kTagThinkClose};
    static constexpr std::array<std::string_view, 1> kToolTags           = {kTagToolClose};
    static constexpr std::array<std::string_view, 1> kBareFuncTags       = {kTagFuncClose};

    while (!think_buf_.empty()) {
        if (think_state_ == ThinkState::Normal) {
            if (think_hold_ws_) {
                size_t ws = 0u;
                while (ws < think_buf_.size() &&
                       std::isspace(static_cast<unsigned char>(think_buf_[ws])) &&
                       think_pending_ws_.size() + ws < 64u) {
                    ++ws;
                }
                if (ws > 0u) {
                    think_pending_ws_.append(think_buf_.data(), ws);
                    think_buf_.erase(0u, ws);
                }
                if (think_buf_.empty()) {
                    break;
                }
                if (think_pending_ws_.size() >= 64u) {
                    flush_think_pending_ws(out);
                }
            }

            if (consume_orphan_tool_close_) {
                if (starts_with(think_buf_, kTagToolClose)) {
                    think_buf_.erase(0u, kTagToolClose.size());
                    think_pending_ws_.clear();
                    consume_orphan_tool_close_ = false;
                    think_hold_ws_             = true;
                    continue;
                }
                if (is_prefix_of(think_buf_, kTagToolClose)) {
                    break;
                }
                consume_orphan_tool_close_ = false;
            }

            const size_t p_think = think_buf_.find(kTagThinkOpen);
            const size_t p_tool  = cfg_.suppress_tool_calls ? std::string::npos : think_buf_.find(kTagToolOpen);
            const size_t p_func  = (cfg_.allow_bare_xml_tool_calls && !cfg_.suppress_tool_calls)
                                       ? think_buf_.find(kTagFuncOpen)
                                       : std::string::npos;
            const size_t p_min   = std::min({p_think, p_tool, p_func});
            if (p_min != std::string::npos) {
                if (p_min == p_func) {
                    if (p_min > 0u) {
                        flush_think_pending_ws(out);
                        emit_text(DeltaKind::Content, std::string_view(think_buf_).substr(0u, p_min), out);
                        think_buf_.erase(0u, p_min);
                    }
                    const size_t gt = think_buf_.find('>', kTagFuncOpen.size());
                    if (gt == std::string::npos) {
                        const std::string_view partial = std::string_view(think_buf_).substr(kTagFuncOpen.size());
                        if (partial.size() > 128u ||
                            partial.find_first_of("<\n\r\"'") != std::string_view::npos) {
                            flush_think_pending_ws(out);
                            emit_text(DeltaKind::Content, kTagFuncOpen, out);
                            think_buf_.erase(0u, kTagFuncOpen.size());
                            continue;
                        }
                        break;
                    }
                    const std::string_view raw_name = trim_ascii(
                        std::string_view(think_buf_).substr(kTagFuncOpen.size(), gt - kTagFuncOpen.size()));
                    const bool declared =
                        !cfg_.tool_param_schemas || cfg_.tool_param_schemas->empty() ||
                        cfg_.tool_param_schemas->count(std::string(raw_name)) > 0u;
                    if (!is_valid_xml_ident(raw_name) || !declared) {
                        flush_think_pending_ws(out);
                        emit_text(DeltaKind::Content, kTagFuncOpen, out);
                        think_buf_.erase(0u, kTagFuncOpen.size());
                        continue;
                    }
                    think_pending_ws_.clear();
                    think_hold_ws_ = false;
                    think_tool_body_.assign(think_buf_.data(), gt + 1u);
                    think_buf_.erase(0u, gt + 1u);
                    think_state_ = ThinkState::InBareXmlFunc;
                    continue;
                }
                if (p_min > 0u) {
                    flush_think_pending_ws(out);
                    emit_text(DeltaKind::Content, std::string_view(think_buf_).substr(0u, p_min), out);
                } else if (p_min == p_think) {
                    flush_think_pending_ws(out);
                } else {
                    think_pending_ws_.clear();
                    think_hold_ws_ = false;
                }
                if (p_min == p_think) {
                    think_buf_.erase(0u, p_min + kTagThinkOpen.size());
                    think_state_ = ThinkState::InThink;
                } else {
                    think_buf_.erase(0u, p_min + kTagToolOpen.size());
                    think_tool_body_.clear();
                    think_state_ = ThinkState::InTool;
                }
                continue;
            }

            const size_t hold = cfg_.suppress_tool_calls
                                    ? trailing_partial_tag_len(think_buf_, kThinkOpenOnly)
                                    : (cfg_.allow_bare_xml_tool_calls
                                           ? trailing_partial_tag_len(think_buf_, kNormalTagsWithFunc)
                                           : trailing_partial_tag_len(think_buf_, kNormalTags));
            const size_t safe = think_buf_.size() - hold;
            if (safe > 0u) {
                flush_think_pending_ws(out);
                emit_text(DeltaKind::Content, std::string_view(think_buf_).substr(0u, safe), out);
                think_buf_.erase(0u, safe);
            }
            break;
        }

        if (think_state_ == ThinkState::InThink) {
            if (think_at_start_) {
                if (starts_with(think_buf_, kTagThinkOpen)) {
                    think_buf_.erase(0u, kTagThinkOpen.size());
                    think_at_start_ = false;
                    continue;
                }
                if (is_prefix_of(think_buf_, kTagThinkOpen)) {
                    break;
                }
                think_at_start_ = false;
            }
            const size_t p_close = think_buf_.find(kTagThinkClose);
            if (p_close != std::string::npos) {
                if (p_close > 0u) {
                    emit_text(DeltaKind::Reasoning, std::string_view(think_buf_).substr(0u, p_close), out);
                }
                think_buf_.erase(0u, p_close + kTagThinkClose.size());
                think_state_   = ThinkState::Normal;
                think_hold_ws_ = !cfg_.suppress_tool_calls;
                continue;
            }
            const size_t hold = trailing_partial_tag_len(think_buf_, kThinkTags);
            const size_t safe = think_buf_.size() - hold;
            if (safe > 0u) {
                emit_text(DeltaKind::Reasoning, std::string_view(think_buf_).substr(0u, safe), out);
                think_buf_.erase(0u, safe);
            }
            break;
        }

        if (think_state_ == ThinkState::InTool) {
            const size_t p_close = think_buf_.find(kTagToolClose);
            if (p_close != std::string::npos) {
                think_tool_body_.append(think_buf_.data(), p_close);
                const std::string_view trimmed_body = trim_ascii(think_tool_body_);
                if (starts_with(trimmed_body, kTagFuncOpen)) {
                    const XmlNestingState st = analyze_xml_nesting(think_tool_body_, /*started_in_tool=*/true);
                    const bool closed_unclosed_param =
                        (st.tool_depth <= 1 && st.func_depth <= 1 && ends_with(trimmed_body, kTagFuncClose));
                    if (st.tool_depth > 1 || (st.param_depth > 0 && !closed_unclosed_param)) {
                        think_tool_body_.append(kTagToolClose);
                        think_buf_.erase(0u, p_close + kTagToolClose.size());
                        continue;
                    }
                }
                think_buf_.erase(0u, p_close + kTagToolClose.size());
                emit_generic_tool_call(think_tool_body_, out);
                think_tool_body_.clear();
                think_state_   = ThinkState::Normal;
                think_hold_ws_ = true;
                continue;
            }
            const size_t hold = trailing_partial_tag_len(think_buf_, kToolTags);
            const size_t safe = think_buf_.size() - hold;
            if (safe > 0u) {
                think_tool_body_.append(think_buf_.data(), safe);
                think_buf_.erase(0u, safe);
            }
            break;
        }

        // ThinkState::InBareXmlFunc
        // Note on bare-vs-wrapped XML nesting (CAT4-R5-M3):
        //   - Balanced nested `<function=...>...</function>` and embedded literal `</function>` inside
        //     an open parameter are preserved via `still_nested` (`st.func_depth > 1 || st.param_depth > 0`).
        //   - Unbalanced literal `</parameter>\n</function>` inside a parameter payload requires an outer
        //     `<tool_call>...</tool_call>` wrapper (`ThinkState::InTool`) because in 1-byte bare streaming
        //     a bare `</parameter>\n</function>` is byte-for-byte indistinguishable from a completed bare
        //     tool call followed by trailing assistant prose (e.g. `</function>\nDone.`).
        const size_t p_close = think_buf_.find(kTagFuncClose);
        if (p_close != std::string::npos) {
            think_tool_body_.append(think_buf_.data(), p_close);
            const XmlNestingState st = analyze_xml_nesting(think_tool_body_, /*started_in_tool=*/false);
            const bool still_nested  = (st.func_depth > 1 || st.param_depth > 0);
            think_tool_body_.append(kTagFuncClose);
            think_buf_.erase(0u, p_close + kTagFuncClose.size());
            if (still_nested) {
                continue;
            }
            emit_generic_tool_call(think_tool_body_, out);
            think_tool_body_.clear();
            think_state_               = ThinkState::Normal;
            think_hold_ws_             = true;
            consume_orphan_tool_close_ = true;
            continue;
        }
        const size_t hold = trailing_partial_tag_len(think_buf_, kBareFuncTags);
        const size_t safe = think_buf_.size() - hold;
        if (safe > 0u) {
            think_tool_body_.append(think_buf_.data(), safe);
            think_buf_.erase(0u, safe);
        }
        break;
    }
}

void StreamingOutputParser::finish_generic_think(std::vector<OutputDelta>& out) {
    if (think_state_ == ThinkState::Normal) {
        if (!think_buf_.empty() || next_tool_call_index_ == 0u) {
            flush_think_pending_ws(out);
            emit_text(DeltaKind::Content, think_buf_, out);
        } else {
            think_pending_ws_.clear();
            think_hold_ws_ = false;
        }
    } else if (think_state_ == ThinkState::InThink) {
        emit_text(DeltaKind::Reasoning, think_buf_, out);
    } else {
        think_tool_body_.append(think_buf_);
        emit_generic_tool_call(think_tool_body_, out);
        think_tool_body_.clear();
    }
    think_buf_.clear();
    consume_orphan_tool_close_ = false;
}

} // namespace valinor::server
