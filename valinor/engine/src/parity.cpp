#include "valinor/engine/parity.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>

namespace valinor::engine {

namespace {

constexpr uint32_t kParityBinMagic   = 0x52415056u; // "VPAR"
constexpr uint32_t kParityBinVersion = 1u;

int32_t compute_argmax(std::span<const float> logits) noexcept {
    int32_t best_id = 0;
    float   best_v  = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v  = logits[i];
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

template <typename T>
void append_le(std::vector<uint8_t>& dst, T val) {
    const size_t pos = dst.size();
    dst.resize(pos + sizeof(T));
    std::memcpy(dst.data() + pos, &val, sizeof(T));
}

template <typename T>
bool read_le_checked(std::span<const uint8_t> src, size_t& cursor, T& out) noexcept {
    if (cursor + sizeof(T) > src.size()) {
        return false;
    }
    std::memcpy(&out, src.data() + cursor, sizeof(T));
    cursor += sizeof(T);
    return true;
}

} // namespace

core::Result<ParityComparisonResult> compare_parity(
    const ParitySample& reference,
    const ParitySample& actual,
    const ParityThresholds& thresholds) {
    if (!std::isfinite(thresholds.max_logit_diff) || thresholds.max_logit_diff < 0.0f) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "ParityThresholds::max_logit_diff must be >= 0");
    }
    if (!std::isfinite(thresholds.min_cosine) || thresholds.min_cosine < -1.0 || thresholds.min_cosine > 1.0) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "ParityThresholds::min_cosine must be in [-1, 1]");
    }
    if (!std::isfinite(thresholds.max_top_logprob_diff) || thresholds.max_top_logprob_diff < 0.0f) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "ParityThresholds::max_top_logprob_diff must be >= 0");
    }
    if (reference.generated_tokens.empty() && reference.first_step_logits.empty() &&
        reference.first_step_top_logprobs.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "ParitySample reference is empty");
    }

    ParityComparisonResult res{};

    // 1. Compare generated token sequences
    const size_t min_toks = std::min(reference.generated_tokens.size(), actual.generated_tokens.size());
    res.tokens_compared = min_toks;
    bool tok_ok = (reference.generated_tokens.size() == actual.generated_tokens.size());
    for (size_t i = 0; i < min_toks; ++i) {
        if (reference.generated_tokens[i] != actual.generated_tokens[i]) {
            tok_ok                   = false;
            res.first_mismatch_index = i;
            break;
        }
    }
    if (!tok_ok && res.first_mismatch_index == static_cast<size_t>(-1)) {
        res.first_mismatch_index = min_toks;
    }
    res.tokens_exact_match = tok_ok;

    // 2. Compare first-step full logits (or fallback to top-K logprobs when reference comes from HTTP /completion)
    bool logits_ok = true;
    if (!reference.first_step_logits.empty() && !actual.first_step_logits.empty()) {
        if (reference.first_step_logits.size() != actual.first_step_logits.size()) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "ParitySample logit lengths disagree (" +
                std::to_string(reference.first_step_logits.size()) + " vs " +
                std::to_string(actual.first_step_logits.size()) + ")");
        }
        const size_t n = reference.first_step_logits.size();
        res.logits_compared = true;
        res.checked_logits  = n;
        res.ref_argmax      = compute_argmax(reference.first_step_logits);
        res.actual_argmax   = compute_argmax(actual.first_step_logits);
        res.argmax_match    = (res.ref_argmax == res.actual_argmax);

        double sum_abs = 0.0;
        double dot     = 0.0;
        double norm_a  = 0.0;
        double norm_b  = 0.0;
        float  max_d   = 0.0f;
        bool   any_nan = false;

        for (size_t i = 0; i < n; ++i) {
            const float a = reference.first_step_logits[i];
            const float b = actual.first_step_logits[i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                any_nan = true;
                max_d   = std::numeric_limits<float>::infinity();
                break;
            }
            const float diff = std::fabs(a - b);
            if (diff > max_d) {
                max_d = diff;
            }
            sum_abs += static_cast<double>(diff);
            dot     += static_cast<double>(a) * static_cast<double>(b);
            norm_a  += static_cast<double>(a) * static_cast<double>(a);
            norm_b  += static_cast<double>(b) * static_cast<double>(b);
        }

        res.max_abs_logit_diff  = max_d;
        res.mean_abs_logit_diff = any_nan ? std::numeric_limits<float>::infinity()
                                          : static_cast<float>(sum_abs / static_cast<double>(n));
        if (any_nan) {
            res.cosine_similarity = 0.0;
            logits_ok             = false;
        } else {
            const double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
            res.cosine_similarity = (denom > 0.0) ? (dot / denom) : ((max_d == 0.0f) ? 1.0 : 0.0);
            logits_ok = (res.max_abs_logit_diff <= thresholds.max_logit_diff) &&
                        (res.cosine_similarity >= thresholds.min_cosine);
        }
    } else if (!reference.first_step_top_logprobs.empty() && !actual.first_step_logits.empty()) {
        const size_t vocab = actual.first_step_logits.size();
        bool         any_nan = false;
        float        max_v   = -std::numeric_limits<float>::infinity();
        for (float v : actual.first_step_logits) {
            if (!std::isfinite(v)) {
                any_nan = true;
                break;
            }
            if (v > max_v) {
                max_v = v;
            }
        }

        res.top_logprobs_compared = true;
        res.checked_top_logprobs  = reference.first_step_top_logprobs.size();
        res.actual_argmax         = compute_argmax(actual.first_step_logits);

        double log_z = 0.0;
        if (!any_nan) {
            double sum_exp = 0.0;
            for (float v : actual.first_step_logits) {
                sum_exp += std::exp(static_cast<double>(v - max_v));
            }
            log_z = static_cast<double>(max_v) + std::log(sum_exp);
        }

        int32_t best_ref_id    = reference.first_step_top_logprobs[0].token_id;
        float   best_ref_lp    = -std::numeric_limits<float>::infinity();
        double  sum_abs        = 0.0;
        float   max_d          = 0.0f;
        bool    all_entries_ok = true;

        for (const auto& entry : reference.first_step_top_logprobs) {
            if (entry.token_id < 0 || static_cast<size_t>(entry.token_id) >= vocab) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "ParitySample top_logprobs token_id out of vocab range");
            }
            if (!std::isfinite(entry.logprob)) {
                any_nan = true;
                break;
            }
            if (entry.logprob > best_ref_lp) {
                best_ref_lp = entry.logprob;
                best_ref_id = entry.token_id;
            }
            if (!any_nan) {
                const double act_lp = static_cast<double>(actual.first_step_logits[static_cast<size_t>(entry.token_id)]) - log_z;
                const float  diff   = static_cast<float>(std::fabs(act_lp - static_cast<double>(entry.logprob)));
                // Significant tokens (logprob >= -6.0, p >= 0.25%) must satisfy strict max_top_logprob_diff;
                // deep-tail tokens (p < 0.25%) allow 2x logprob margin across FP32 vs FP16 implementations.
                const float  entry_limit = (entry.logprob < -6.0f)
                                               ? (2.0f * thresholds.max_top_logprob_diff)
                                               : thresholds.max_top_logprob_diff;
                if (diff > entry_limit) {
                    all_entries_ok = false;
                }
                if (diff > max_d) {
                    max_d = diff;
                }
                sum_abs += static_cast<double>(diff);
            }
        }

        res.ref_argmax   = best_ref_id;
        res.argmax_match = (res.ref_argmax == res.actual_argmax);
        if (any_nan) {
            res.max_abs_logprob_diff  = std::numeric_limits<float>::infinity();
            res.mean_abs_logprob_diff = std::numeric_limits<float>::infinity();
            logits_ok                 = false;
        } else {
            res.max_abs_logprob_diff  = max_d;
            res.mean_abs_logprob_diff = static_cast<float>(sum_abs / static_cast<double>(res.checked_top_logprobs));
            logits_ok                 = res.argmax_match && all_entries_ok;
        }
    } else if (thresholds.require_logits) {
        logits_ok = false;
    }

    const bool token_gate = !thresholds.require_exact_tokens || res.tokens_exact_match;
    res.passed            = token_gate && logits_ok;

    std::ostringstream oss;
    oss << (res.passed ? "PASS" : "FAIL")
        << " | tokens=" << res.tokens_compared
        << " exact=" << (res.tokens_exact_match ? "true" : "false");
    if (!res.tokens_exact_match) {
        oss << " first_mismatch=" << res.first_mismatch_index;
    }
    if (res.logits_compared) {
        oss << " | checked_logits=" << res.checked_logits
            << " max_logit_diff=" << res.max_abs_logit_diff
            << " mean_logit_diff=" << res.mean_abs_logit_diff
            << " cosine=" << res.cosine_similarity
            << " argmax=" << res.actual_argmax << "/" << res.ref_argmax;
    } else if (res.top_logprobs_compared) {
        oss << " | checked_top_logprobs=" << res.checked_top_logprobs
            << " max_logprob_diff=" << res.max_abs_logprob_diff
            << " mean_logprob_diff=" << res.mean_abs_logprob_diff
            << " argmax=" << res.actual_argmax << "/" << res.ref_argmax;
    } else {
        oss << " | checked_logits=0 (" << (thresholds.require_logits ? "REQUIRED_MISSING" : "SKIPPED") << ")";
    }
    res.summary = oss.str();
    return res;
}

core::Status save_parity_dump(
    const std::filesystem::path& path,
    const ParitySample& sample,
    const core::IFileSystem* fs) {
    core::RealFileSystem real_fs;
    const core::IFileSystem& io = fs ? *fs : real_fs;

    const std::string ext = path.extension().string();
    if (ext == ".bin" || ext == ".vpar") {
        std::vector<uint8_t> bytes;
        bytes.reserve(
            32u + sample.model_name.size() +
            (sample.prompt_tokens.size() + sample.generated_tokens.size()) * sizeof(int32_t) +
            sample.first_step_logits.size() * sizeof(float));
        append_le<uint32_t>(bytes, kParityBinMagic);
        append_le<uint32_t>(bytes, kParityBinVersion);
        append_le<uint32_t>(bytes, static_cast<uint32_t>(sample.model_name.size()));
        bytes.insert(bytes.end(), sample.model_name.begin(), sample.model_name.end());
        append_le<uint32_t>(bytes, static_cast<uint32_t>(sample.prompt_tokens.size()));
        for (int32_t t : sample.prompt_tokens) {
            append_le<int32_t>(bytes, t);
        }
        append_le<uint32_t>(bytes, static_cast<uint32_t>(sample.generated_tokens.size()));
        for (int32_t t : sample.generated_tokens) {
            append_le<int32_t>(bytes, t);
        }
        append_le<uint32_t>(bytes, static_cast<uint32_t>(sample.first_step_logits.size()));
        for (float v : sample.first_step_logits) {
            append_le<float>(bytes, v);
        }
        return io.write_all(path, bytes);
    }

    nlohmann::json j;
    j["version"]           = kParityBinVersion;
    j["model_name"]        = sample.model_name;
    j["prompt_tokens"]     = sample.prompt_tokens;
    j["generated_tokens"]  = sample.generated_tokens;
    j["first_step_logits"] = sample.first_step_logits;
    if (!sample.first_step_top_logprobs.empty()) {
        nlohmann::json tlp = nlohmann::json::array();
        for (const auto& e : sample.first_step_top_logprobs) {
            tlp.push_back({{"id", e.token_id}, {"logprob", e.logprob}});
        }
        j["first_step_top_logprobs"] = std::move(tlp);
    }
    const std::string text = j.dump(2);
    return io.write_all(
        path,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(text.data()), text.size()));
}

core::Result<ParitySample> load_parity_dump(
    const std::filesystem::path& path,
    const core::IFileSystem* fs) {
    core::RealFileSystem real_fs;
    const core::IFileSystem& io = fs ? *fs : real_fs;

    auto bytes_res = io.read_all(path);
    if (!bytes_res.ok()) {
        return bytes_res.status();
    }
    const auto& bytes = bytes_res.value();
    if (bytes.size() >= 8u) {
        uint32_t magic = 0;
        std::memcpy(&magic, bytes.data(), sizeof(uint32_t));
        if (magic == kParityBinMagic) {
            size_t   cur = 4u;
            uint32_t ver = 0, name_len = 0, n_prompt = 0, n_gen = 0, n_logits = 0;
            std::memcpy(&ver, bytes.data() + cur, sizeof(uint32_t));
            cur += sizeof(uint32_t);
            if (ver != kParityBinVersion ||
                !read_le_checked(bytes, cur, name_len) ||
                cur + name_len > bytes.size()) {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "corrupt binary parity dump header");
            }
            ParitySample out{};
            out.model_name.assign(reinterpret_cast<const char*>(bytes.data() + cur), name_len);
            cur += name_len;

            if (!read_le_checked(bytes, cur, n_prompt) ||
                cur + static_cast<size_t>(n_prompt) * sizeof(int32_t) > bytes.size()) {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "corrupt parity dump prompt tokens");
            }
            out.prompt_tokens.resize(n_prompt);
            if (n_prompt > 0u) {
                std::memcpy(out.prompt_tokens.data(), bytes.data() + cur, n_prompt * sizeof(int32_t));
                cur += n_prompt * sizeof(int32_t);
            }

            if (!read_le_checked(bytes, cur, n_gen) ||
                cur + static_cast<size_t>(n_gen) * sizeof(int32_t) > bytes.size()) {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "corrupt parity dump generated tokens");
            }
            out.generated_tokens.resize(n_gen);
            if (n_gen > 0u) {
                std::memcpy(out.generated_tokens.data(), bytes.data() + cur, n_gen * sizeof(int32_t));
                cur += n_gen * sizeof(int32_t);
            }

            if (!read_le_checked(bytes, cur, n_logits) ||
                cur + static_cast<size_t>(n_logits) * sizeof(float) > bytes.size()) {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "corrupt parity dump logits");
            }
            out.first_step_logits.resize(n_logits);
            if (n_logits > 0u) {
                std::memcpy(out.first_step_logits.data(), bytes.data() + cur, n_logits * sizeof(float));
            }
            return out;
        }
    }

    // Otherwise parse JSON
    auto j = nlohmann::json::parse(bytes.begin(), bytes.end(), nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "invalid JSON parity dump");
    }
    ParitySample out{};
    if (j.contains("model_name") && j["model_name"].is_string()) {
        out.model_name = j["model_name"].get<std::string>();
    }
    if (j.contains("prompt_tokens") && j["prompt_tokens"].is_array()) {
        out.prompt_tokens = j["prompt_tokens"].get<std::vector<int32_t>>();
    }
    if (j.contains("generated_tokens") && j["generated_tokens"].is_array()) {
        out.generated_tokens = j["generated_tokens"].get<std::vector<int32_t>>();
    }
    if (j.contains("first_step_logits") && j["first_step_logits"].is_array()) {
        out.first_step_logits = j["first_step_logits"].get<std::vector<float>>();
    }
    auto parse_top_logprobs = [&](const nlohmann::json& arr) {
        if (!arr.is_array()) {
            return;
        }
        for (const auto& item : arr) {
            if (item.is_object() &&
                item.contains("id") && item["id"].is_number_integer() &&
                item.contains("logprob") && item["logprob"].is_number()) {
                out.first_step_top_logprobs.push_back(TopLogprobEntry{
                    item["id"].get<int32_t>(),
                    item["logprob"].get<float>(),
                });
            }
        }
    };
    if (j.contains("first_step_top_logprobs")) {
        parse_top_logprobs(j["first_step_top_logprobs"]);
    } else if (j.contains("completion_probabilities") &&
               j["completion_probabilities"].is_array() &&
               !j["completion_probabilities"].empty() &&
               j["completion_probabilities"][0].is_object() &&
               j["completion_probabilities"][0].contains("top_logprobs")) {
        parse_top_logprobs(j["completion_probabilities"][0]["top_logprobs"]);
    }
    return out;
}

core::Result<std::vector<int32_t>> parse_token_id_csv(std::string_view csv) {
    if (csv.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "empty token ID list");
    }
    std::vector<int32_t> out;
    size_t pos = 0;
    for (;;) {
        size_t comma = csv.find(',', pos);
        if (comma == std::string_view::npos) {
            comma = csv.size();
        }
        std::string item(csv.substr(pos, comma - pos));
        // Trim whitespace
        const size_t s = item.find_first_not_of(" \t\r\n");
        const size_t e = item.find_last_not_of(" \t\r\n");
        if (s == std::string::npos) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "empty token ID element in CSV");
        }
        item = item.substr(s, e - s + 1u);
        try {
            size_t idx = 0;
            const long long val = std::stoll(item, &idx, 10);
            if (idx != item.size() || val < 0 || val > std::numeric_limits<int32_t>::max()) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid token ID: " + item);
            }
            out.push_back(static_cast<int32_t>(val));
        } catch (...) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid integer in token CSV: " + item);
        }
        if (comma == csv.size()) {
            break;
        }
        pos = comma + 1u;
    }
    return out;
}

core::Result<std::vector<double>> parse_double_csv(std::string_view csv) {
    if (csv.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "empty double list");
    }
    std::vector<double> out;
    size_t pos = 0;
    for (;;) {
        size_t comma = csv.find(',', pos);
        if (comma == std::string_view::npos) {
            comma = csv.size();
        }
        std::string item(csv.substr(pos, comma - pos));
        const size_t s = item.find_first_not_of(" \t\r\n");
        const size_t e = item.find_last_not_of(" \t\r\n");
        if (s == std::string::npos) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "empty numeric element in CSV");
        }
        item = item.substr(s, e - s + 1u);
        try {
            size_t idx = 0;
            const double val = std::stod(item, &idx);
            if (idx != item.size() || !std::isfinite(val) || val < 0.0) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid weight value: " + item);
            }
            out.push_back(val);
        } catch (...) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid double in CSV: " + item);
        }
        if (comma == csv.size()) {
            break;
        }
        pos = comma + 1u;
    }
    return out;
}

core::Result<std::vector<std::filesystem::path>> parse_path_csv(std::string_view csv) {
    if (csv.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "empty path list");
    }
    std::vector<std::filesystem::path> out;
    size_t pos = 0;
    for (;;) {
        size_t comma = csv.find(',', pos);
        if (comma == std::string_view::npos) {
            comma = csv.size();
        }
        std::string item(csv.substr(pos, comma - pos));
        const size_t s = item.find_first_not_of(" \t\r\n");
        const size_t e = item.find_last_not_of(" \t\r\n");
        if (s == std::string::npos) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "empty path element in CSV");
        }
        out.emplace_back(item.substr(s, e - s + 1u));
        if (comma == csv.size()) {
            break;
        }
        pos = comma + 1u;
    }
    return out;
}

} // namespace valinor::engine
