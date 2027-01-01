#include "valinor/core/gguf.hpp"
#include "valinor/core/fault_injector.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>

namespace valinor::core {

namespace {

constexpr uint32_t kGgufMagicLE          = 0x46554747u; // "GGUF"
constexpr uint64_t kMaxTensorCount       = 1'000'000ULL;
constexpr uint64_t kMaxKvCount           = 1'000'000ULL;
constexpr uint64_t kMaxStringBytes       = 64ULL * 1024 * 1024;
constexpr uint32_t kMaxArrayNestingDepth = 8;
constexpr size_t   kReadBufferSize       = 64 * 1024;

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool is_power_of_two(uint64_t v) noexcept {
    return v != 0 && (v & (v - 1)) == 0;
}

std::string to_upper_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::toupper(c)));
    }
    return out;
}

size_t scalar_value_size(GgufValueType t) noexcept {
    switch (t) {
        case GgufValueType::Uint8:
        case GgufValueType::Int8:
        case GgufValueType::Bool:    return 1;
        case GgufValueType::Uint16:
        case GgufValueType::Int16:   return 2;
        case GgufValueType::Uint32:
        case GgufValueType::Int32:
        case GgufValueType::Float32: return 4;
        case GgufValueType::Uint64:
        case GgufValueType::Int64:
        case GgufValueType::Float64: return 8;
        case GgufValueType::String:
        case GgufValueType::Array:   return 0;
    }
    return 0;
}

class BufferedFileCursor {
public:
    BufferedFileCursor(const IFileSystem& fs, std::filesystem::path path, uint64_t file_size)
        : fs_(fs), path_(std::move(path)), file_size_(file_size) {}

    [[nodiscard]] uint64_t pos() const noexcept { return pos_; }
    [[nodiscard]] uint64_t remaining() const noexcept { return pos_ <= file_size_ ? (file_size_ - pos_) : 0; }
    [[nodiscard]] uint64_t header_hash() const noexcept { return hash_; }

    Status read_bytes(uint8_t* dst, size_t count) {
        if (count == 0) {
            return Status::Ok();
        }
        if (count > remaining()) {
            return Status::Error(
                ErrorCode::CorruptFormat,
                "unexpected EOF in GGUF file " + path_.string() +
                    " at byte offset " + std::to_string(pos_) +
                    " (needed " + std::to_string(count) + " bytes, remaining " +
                    std::to_string(remaining()) + " of " + std::to_string(file_size_) + ")");
        }

        size_t written = 0;
        while (written < count) {
            if (buf_pos_ >= buf_.size()) {
                const size_t to_fetch = static_cast<size_t>(
                    std::min<uint64_t>(kReadBufferSize, file_size_ - pos_));
                auto res = fs_.read_range(path_, pos_, to_fetch);
                if (!res.ok()) {
                    return res.status();
                }
                buf_          = std::move(res.value());
                buf_file_off_ = pos_;
                buf_pos_      = 0;
                if (buf_.empty()) {
                    return Status::Error(
                        ErrorCode::CorruptFormat,
                        "short read in GGUF file " + path_.string() +
                            " at byte offset " + std::to_string(pos_));
                }
            }
            const size_t avail = buf_.size() - buf_pos_;
            const size_t take  = std::min(avail, count - written);
            std::memcpy(dst + written, buf_.data() + buf_pos_, take);
            hash_ = fnv1a_64(std::span<const uint8_t>(buf_.data() + buf_pos_, take), hash_);
            buf_pos_ += take;
            pos_     += take;
            written  += take;
        }
        return Status::Ok();
    }

    Status skip_bytes(uint64_t count) {
        if (count > remaining()) {
            return Status::Error(
                ErrorCode::CorruptFormat,
                "skip past EOF in GGUF file " + path_.string() +
                    " at byte offset " + std::to_string(pos_) +
                    " (skip=" + std::to_string(count) + ", remaining=" +
                    std::to_string(remaining()) + ")");
        }
        const uint64_t avail = buf_.size() - buf_pos_;
        if (count <= avail) {
            buf_pos_ += static_cast<size_t>(count);
            pos_     += count;
            return Status::Ok();
        }
        pos_ += count;
        buf_.clear();
        buf_pos_ = 0;
        return Status::Ok();
    }

    template <typename T>
    Result<T> read_le() {
        static_assert(std::is_trivially_copyable_v<T>);
        uint8_t raw[sizeof(T)]{};
        if (Status st = read_bytes(raw, sizeof(T)); !st.ok()) {
            return st;
        }
        T val{};
        std::memcpy(&val, raw, sizeof(T));
        return val;
    }

    Result<std::string> read_string() {
        auto len_res = read_le<uint64_t>();
        if (!len_res.ok()) {
            return len_res.status();
        }
        const uint64_t len = len_res.value();
        if (len > kMaxStringBytes || len > remaining()) {
            return Status::Error(
                ErrorCode::CorruptFormat,
                "invalid GGUF string length (" + std::to_string(len) + ") in " + path_.string() +
                    " at byte offset " + std::to_string(pos_));
        }
        std::string s(static_cast<size_t>(len), '\0');
        if (len > 0) {
            if (Status st = read_bytes(reinterpret_cast<uint8_t*>(s.data()), static_cast<size_t>(len)); !st.ok()) {
                return st;
            }
        }
        return s;
    }

    Status skip_string() {
        auto len_res = read_le<uint64_t>();
        if (!len_res.ok()) {
            return len_res.status();
        }
        const uint64_t len = len_res.value();
        if (len > kMaxStringBytes || len > remaining()) {
            return Status::Error(
                ErrorCode::CorruptFormat,
                "invalid GGUF string length in skipped array (" + std::to_string(len) + ") in " +
                    path_.string() + " at byte offset " + std::to_string(pos_));
        }
        return skip_bytes(len);
    }

    Result<std::vector<uint8_t>> sample_range(uint64_t off, size_t len) const {
        if (!buf_.empty() && off >= buf_file_off_ &&
            off <= buf_file_off_ + buf_.size() &&
            len <= (buf_file_off_ + buf_.size()) - off) {
            const size_t rel = static_cast<size_t>(off - buf_file_off_);
            return std::vector<uint8_t>(buf_.begin() + static_cast<ptrdiff_t>(rel),
                                        buf_.begin() + static_cast<ptrdiff_t>(rel + len));
        }
        return fs_.read_range(path_, off, len);
    }

private:
    const IFileSystem&    fs_;
    std::filesystem::path path_;
    uint64_t              file_size_    = 0;
    uint64_t              pos_          = 0;
    std::vector<uint8_t>  buf_;
    uint64_t              buf_file_off_ = 0;
    size_t                buf_pos_      = 0;
    uint64_t              hash_         = 14695981039346656037ULL;
};

Result<GgufValueType> parse_value_type(uint32_t raw) {
    if (raw > static_cast<uint32_t>(GgufValueType::Float64)) {
        return Status::Error(ErrorCode::CorruptFormat,
                             "invalid GGUF value type id: " + std::to_string(raw));
    }
    return static_cast<GgufValueType>(raw);
}

Status skip_value_payload(BufferedFileCursor& cur, GgufValueType type, uint32_t depth);

Result<GgufValue> read_value_payload(
    BufferedFileCursor& cur,
    GgufValueType type,
    const GgufReadOptions& opts,
    uint32_t depth) {
    if (depth > kMaxArrayNestingDepth) {
        return Status::Error(ErrorCode::CorruptFormat, "GGUF nested array exceeds max recursion depth");
    }

    GgufValue v;
    v.type = type;

    const size_t ssz = scalar_value_size(type);
    if (ssz > 0) {
        uint8_t raw[8]{};
        if (Status st = cur.read_bytes(raw, ssz); !st.ok()) {
            return st;
        }
        auto decode = [&](auto tag) {
            using T = decltype(tag);
            T val{};
            std::memcpy(&val, raw, sizeof(T));
            v.data = val;
        };
        switch (type) {
            case GgufValueType::Uint8:   decode(uint8_t{});  return v;
            case GgufValueType::Int8:    decode(int8_t{});   return v;
            case GgufValueType::Uint16:  decode(uint16_t{}); return v;
            case GgufValueType::Int16:   decode(int16_t{});  return v;
            case GgufValueType::Uint32:  decode(uint32_t{}); return v;
            case GgufValueType::Int32:   decode(int32_t{});  return v;
            case GgufValueType::Float32: decode(float{});    return v;
            case GgufValueType::Uint64:  decode(uint64_t{}); return v;
            case GgufValueType::Int64:   decode(int64_t{});  return v;
            case GgufValueType::Float64: decode(double{});   return v;
            case GgufValueType::Bool:
                if (raw[0] > 1) {
                    return Status::Error(ErrorCode::CorruptFormat, "invalid GGUF bool byte (> 1)");
                }
                v.data = (raw[0] != 0);
                return v;
            default:
                break;
        }
    }

    if (type == GgufValueType::String) {
        auto r = cur.read_string();
        if (!r.ok()) return r.status();
        v.data = std::move(r.value());
        return v;
    }

    if (type == GgufValueType::Array) {
        auto elem_raw = cur.read_le<uint32_t>();
        if (!elem_raw.ok()) return elem_raw.status();
        auto elem_type_res = parse_value_type(elem_raw.value());
        if (!elem_type_res.ok()) return elem_type_res.status();
        auto count_res = cur.read_le<uint64_t>();
        if (!count_res.ok()) return count_res.status();

        const GgufValueType et = elem_type_res.value();
        const uint64_t count   = count_res.value();

        const uint64_t min_elem_bytes = (et == GgufValueType::String || et == GgufValueType::Array)
                                            ? 8ULL
                                            : static_cast<uint64_t>(scalar_value_size(et));
        uint64_t min_total = 0;
        if (!checked_mul_u64(count, min_elem_bytes, min_total) || min_total > cur.remaining()) {
            return Status::Error(ErrorCode::CorruptFormat,
                                 "GGUF array element count exceeds remaining file bytes");
        }

        GgufArray arr;
        arr.element_type  = et;
        arr.element_count = count;

        if (opts.skip_large_arrays && count > opts.large_array_threshold) {
            arr.skipped = true;
            const size_t fixed_sz = scalar_value_size(et);
            if (fixed_sz > 0) {
                if (Status st = cur.skip_bytes(min_total); !st.ok()) {
                    return st;
                }
            } else {
                for (uint64_t i = 0; i < count; ++i) {
                    if (Status st = skip_value_payload(cur, et, depth + 1); !st.ok()) {
                        return st;
                    }
                }
            }
            v.data = std::move(arr);
            return v;
        }

        arr.elements.reserve(static_cast<size_t>(count));
        for (uint64_t i = 0; i < count; ++i) {
            auto elem = read_value_payload(cur, et, opts, depth + 1);
            if (!elem.ok()) return elem.status();
            arr.elements.push_back(std::move(elem.value()));
        }
        v.data = std::move(arr);
        return v;
    }

    return Status::Error(ErrorCode::CorruptFormat, "unhandled GGUF value type");
}

Status skip_value_payload(BufferedFileCursor& cur, GgufValueType type, uint32_t depth) {
    if (depth > kMaxArrayNestingDepth) {
        return Status::Error(ErrorCode::CorruptFormat, "GGUF nested array exceeds max recursion depth");
    }
    const size_t fixed_sz = scalar_value_size(type);
    if (fixed_sz > 0) {
        return cur.skip_bytes(fixed_sz);
    }
    if (type == GgufValueType::String) {
        return cur.skip_string();
    }
    if (type == GgufValueType::Array) {
        auto elem_raw = cur.read_le<uint32_t>();
        if (!elem_raw.ok()) return elem_raw.status();
        auto et_res = parse_value_type(elem_raw.value());
        if (!et_res.ok()) return et_res.status();
        auto count_res = cur.read_le<uint64_t>();
        if (!count_res.ok()) return count_res.status();

        const GgufValueType et = et_res.value();
        const uint64_t count   = count_res.value();
        const size_t inner_sz  = scalar_value_size(et);
        if (inner_sz > 0) {
            uint64_t total = 0;
            if (!checked_mul_u64(count, inner_sz, total) || total > cur.remaining()) {
                return Status::Error(ErrorCode::CorruptFormat, "skipped GGUF array overflows file");
            }
            return cur.skip_bytes(total);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (Status st = skip_value_payload(cur, et, depth + 1); !st.ok()) {
                return st;
            }
        }
        return Status::Ok();
    }
    return Status::Error(ErrorCode::CorruptFormat, "unhandled GGUF value type during skip");
}

struct ParsedShardName {
    bool        matched = false;
    std::string prefix;
    std::string suffix;
    uint32_t    shard_1based = 1;
    uint32_t    shard_total  = 1;
    size_t      index_width  = 5;
    size_t      total_width  = 5;
};

ParsedShardName parse_shard_filename(const std::filesystem::path& path) {
    ParsedShardName out;
    const std::string s = path.string();
    const size_t of_pos = s.rfind("-of-");
    if (of_pos == std::string::npos || of_pos < 2) {
        return out;
    }
    const size_t dash_pos = s.rfind('-', of_pos - 1);
    if (dash_pos == std::string::npos || dash_pos + 1 >= of_pos) {
        return out;
    }
    const size_t dot_pos = s.find('.', of_pos + 4);
    if (dot_pos == std::string::npos || dot_pos <= of_pos + 4) {
        return out;
    }

    const std::string idx_str   = s.substr(dash_pos + 1, of_pos - (dash_pos + 1));
    const std::string total_str = s.substr(of_pos + 4, dot_pos - (of_pos + 4));

    auto all_digits = [](std::string_view sv) {
        return !sv.empty() && sv.size() <= 9 &&
               std::all_of(sv.begin(), sv.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
    };
    if (!all_digits(idx_str) || !all_digits(total_str)) {
        return out;
    }

    const uint32_t idx   = static_cast<uint32_t>(std::stoul(idx_str));
    const uint32_t total = static_cast<uint32_t>(std::stoul(total_str));
    if (idx == 0 || total == 0 || idx > total || total > 4096) {
        return out;
    }

    out.matched      = true;
    out.prefix       = s.substr(0, dash_pos);
    out.suffix       = s.substr(dot_pos);
    out.shard_1based = idx;
    out.shard_total  = total;
    out.index_width  = idx_str.size();
    out.total_width  = total_str.size();
    return out;
}

std::filesystem::path format_shard_path(const ParsedShardName& p, uint32_t shard_1based, uint32_t shard_total) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "-%0*u-of-%0*u",
                  static_cast<int>(p.index_width), shard_1based,
                  static_cast<int>(p.total_width), shard_total);
    return std::filesystem::path(p.prefix + buf + p.suffix);
}

bool is_ple_tensor_name(std::string_view name) noexcept {
    return name.find("per_layer_token_embd") != std::string_view::npos;
}

bool is_expert_tensor_name(std::string_view name) noexcept {
    return name.find("_exps") != std::string_view::npos ||
           name.find("ffn_exps_packed") != std::string_view::npos;
}

} // namespace

QuantTypeInfo get_quant_type_info(GgufQuantType type) noexcept {
    switch (type) {
        case GgufQuantType::F32:     return {type, "F32",     1,   4,   0, QuantSupportClass::NonWeightFloatOrInt};
        case GgufQuantType::F16:     return {type, "F16",     1,   2,   0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q4_0:    return {type, "Q4_0",    32,  18,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q4_1:    return {type, "Q4_1",    32,  20,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q5_0:    return {type, "Q5_0",    32,  22,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q5_1:    return {type, "Q5_1",    32,  24,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q8_0:    return {type, "Q8_0",    32,  34,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q8_1:    return {type, "Q8_1",    32,  36,  0, QuantSupportClass::NonWeightFloatOrInt};
        case GgufQuantType::Q2_K:    return {type, "Q2_K",    256, 84,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q3_K:    return {type, "Q3_K",    256, 110, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q4_K:    return {type, "Q4_K",    256, 144, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q5_K:    return {type, "Q5_K",    256, 176, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q6_K:    return {type, "Q6_K",    256, 210, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q8_K:    return {type, "Q8_K",    256, 292, 0, QuantSupportClass::NonWeightFloatOrInt};
        case GgufQuantType::IQ2_XXS: return {type, "IQ2_XXS", 256, 66,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ2_XS:  return {type, "IQ2_XS",  256, 74,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ3_XXS: return {type, "IQ3_XXS", 256, 98,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ1_S:   return {type, "IQ1_S",   256, 50,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ4_NL:  return {type, "IQ4_NL",  32,  18,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ3_S:   return {type, "IQ3_S",   256, 110, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ2_S:   return {type, "IQ2_S",   256, 82,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ4_XS:  return {type, "IQ4_XS",  256, 136, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::I8:      return {type, "I8",      1,   1,   0, QuantSupportClass::NonWeightFloatOrInt};
        case GgufQuantType::I16:     return {type, "I16",     1,   2,   0, QuantSupportClass::NonWeightFloatOrInt};
        case GgufQuantType::I32:     return {type, "I32",     1,   4,   0, QuantSupportClass::NonWeightFloatOrInt};
        case GgufQuantType::I64:     return {type, "I64",     1,   8,   0, QuantSupportClass::NonWeightFloatOrInt};
        case GgufQuantType::F64:     return {type, "F64",     1,   8,   0, QuantSupportClass::DroppedLegacy};
        case GgufQuantType::IQ1_M:   return {type, "IQ1_M",   256, 56,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::BF16:    return {type, "BF16",    1,   2,   0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::TQ1_0:   return {type, "TQ1_0",   256, 54,  0, QuantSupportClass::DroppedLegacy};
        case GgufQuantType::TQ2_0:   return {type, "TQ2_0",   256, 66,  0, QuantSupportClass::DroppedLegacy};
        case GgufQuantType::MXFP4:   return {type, "MXFP4",   32,  17,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::NVFP4:   return {type, "NVFP4",   64,  36,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Q1_0:    return {type, "Q1_0",    128, 18,  0, QuantSupportClass::DroppedLegacy};
        case GgufQuantType::Q2_0:    return {type, "Q2_0",    64,  18,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ3_K:   return {type, "IQ3_K",   256, 110, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ3_KS:  return {type, "IQ3_KS",  256, 104, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ4_K:   return {type, "IQ4_K",   256, 144, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ5_K:   return {type, "IQ5_K",   256, 176, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ6_K:   return {type, "IQ6_K",   256, 212, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ4_KS:  return {type, "IQ4_KS",  256, 140, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::FP8:     return {type, "FP8",     1,   1,   0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ2_M:   return {type, "IQ2_M",   256, 86,  0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::IQ3_XS:  return {type, "IQ3_XS",  256, 104, 0, QuantSupportClass::ActiveTierA};
        case GgufQuantType::Unknown: break;
    }
    return {GgufQuantType::Unknown, "UNKNOWN", 0, 0, 0, QuantSupportClass::Unknown};
}

QuantTypeInfo get_quant_type_info_raw(uint32_t raw_id) noexcept {
    const auto candidate = static_cast<GgufQuantType>(raw_id);
    const QuantTypeInfo info = get_quant_type_info(candidate);
    if (info.type == GgufQuantType::Unknown) {
        return {GgufQuantType::Unknown, "UNKNOWN", 0, 0, 0, QuantSupportClass::Unknown};
    }
    return info;
}

GgufQuantType parse_quant_type_name(std::string_view name) noexcept {
    const std::string up = to_upper_ascii(name);
    for (uint32_t id = 0; id <= 51; ++id) {
        const QuantTypeInfo info = get_quant_type_info_raw(id);
        if (info.type != GgufQuantType::Unknown && info.name == up) {
            return info.type;
        }
    }
    return GgufQuantType::Unknown;
}

bool is_active_tier_a_quant(GgufQuantType type) noexcept {
    return get_quant_type_info(type).support == QuantSupportClass::ActiveTierA;
}

bool is_dropped_legacy_quant(GgufQuantType type) noexcept {
    return get_quant_type_info(type).support == QuantSupportClass::DroppedLegacy;
}

std::optional<uint64_t> GgufValue::as_uint() const noexcept {
    switch (type) {
        case GgufValueType::Uint8:  return static_cast<uint64_t>(std::get<uint8_t>(data));
        case GgufValueType::Uint16: return static_cast<uint64_t>(std::get<uint16_t>(data));
        case GgufValueType::Uint32: return static_cast<uint64_t>(std::get<uint32_t>(data));
        case GgufValueType::Uint64: return std::get<uint64_t>(data);
        case GgufValueType::Int8: {
            const int8_t v = std::get<int8_t>(data);
            return v >= 0 ? std::optional<uint64_t>(static_cast<uint64_t>(v)) : std::nullopt;
        }
        case GgufValueType::Int16: {
            const int16_t v = std::get<int16_t>(data);
            return v >= 0 ? std::optional<uint64_t>(static_cast<uint64_t>(v)) : std::nullopt;
        }
        case GgufValueType::Int32: {
            const int32_t v = std::get<int32_t>(data);
            return v >= 0 ? std::optional<uint64_t>(static_cast<uint64_t>(v)) : std::nullopt;
        }
        case GgufValueType::Int64: {
            const int64_t v = std::get<int64_t>(data);
            return v >= 0 ? std::optional<uint64_t>(static_cast<uint64_t>(v)) : std::nullopt;
        }
        default:
            return std::nullopt;
    }
}

std::optional<int64_t> GgufValue::as_int() const noexcept {
    switch (type) {
        case GgufValueType::Int8:   return static_cast<int64_t>(std::get<int8_t>(data));
        case GgufValueType::Int16:  return static_cast<int64_t>(std::get<int16_t>(data));
        case GgufValueType::Int32:  return static_cast<int64_t>(std::get<int32_t>(data));
        case GgufValueType::Int64:  return std::get<int64_t>(data);
        case GgufValueType::Uint8:  return static_cast<int64_t>(std::get<uint8_t>(data));
        case GgufValueType::Uint16: return static_cast<int64_t>(std::get<uint16_t>(data));
        case GgufValueType::Uint32: return static_cast<int64_t>(std::get<uint32_t>(data));
        case GgufValueType::Uint64: {
            const uint64_t v = std::get<uint64_t>(data);
            if (v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return static_cast<int64_t>(v);
            }
            return std::nullopt;
        }
        default:
            return std::nullopt;
    }
}

std::optional<double> GgufValue::as_double() const noexcept {
    switch (type) {
        case GgufValueType::Float32: return static_cast<double>(std::get<float>(data));
        case GgufValueType::Float64: return std::get<double>(data);
        default: {
            if (auto i = as_int(); i.has_value()) {
                return static_cast<double>(*i);
            }
            return std::nullopt;
        }
    }
}

std::optional<bool> GgufValue::as_bool() const noexcept {
    if (type == GgufValueType::Bool) {
        return std::get<bool>(data);
    }
    return std::nullopt;
}

std::optional<std::string_view> GgufValue::as_string() const noexcept {
    if (type == GgufValueType::String) {
        return std::string_view(std::get<std::string>(data));
    }
    return std::nullopt;
}

const GgufArray* GgufValue::as_array() const noexcept {
    if (type == GgufValueType::Array) {
        return &std::get<GgufArray>(data);
    }
    return nullptr;
}

const GgufValue* GgufFile::find_kv(std::string_view key) const noexcept {
    auto it = kv.find(std::string(key));
    return it == kv.end() ? nullptr : &it->second;
}

const GgufTensorInfo* GgufFile::find_tensor(std::string_view name) const noexcept {
    auto it = tensor_index.find(std::string(name));
    return it == tensor_index.end() ? nullptr : &tensors[it->second];
}

const GgufValue* GgufShardedModel::find_kv(std::string_view key) const noexcept {
    for (const auto& shard : shards) {
        if (const auto* v = shard.find_kv(key)) {
            return v;
        }
    }
    return nullptr;
}

const GgufTensorInfo* GgufShardedModel::find_tensor(std::string_view name) const noexcept {
    auto it = tensor_index.find(std::string(name));
    return it == tensor_index.end() ? nullptr : &tensors[it->second];
}

std::string_view draft_kind_name(DraftKind kind) noexcept {
    switch (kind) {
        case DraftKind::None:    return "none";
        case DraftKind::DFlash2: return "dflash2";
        case DraftKind::DSpine:  return "dspine";
        case DraftKind::DSpine2: return "dspine2";
        case DraftKind::DFly2:   return "dfly2";
        case DraftKind::Mtp:     return "mtp";
        case DraftKind::Other:   return "other";
    }
    return "none";
}

Result<uint64_t> compute_tensor_byte_size(GgufQuantType type, std::span<const uint64_t> dims) {
    const QuantTypeInfo info = get_quant_type_info(type);
    if (info.type == GgufQuantType::Unknown || info.block_size == 0) {
        return Status::Error(ErrorCode::UnsupportedFormat, "unknown GGUF quant type");
    }
    if (dims.empty() || dims.size() > 4) {
        return Status::Error(ErrorCode::CorruptFormat, "tensor dimensions out of range [1..4]");
    }
    const uint64_t ne0 = dims[0];
    if (ne0 == 0) {
        return uint64_t{0};
    }
    if (ne0 % info.block_size != 0) {
        return Status::Error(ErrorCode::CorruptFormat,
                             "tensor inner dimension " + std::to_string(ne0) +
                             " not divisible by block size " + std::to_string(info.block_size) +
                             " for " + std::string(info.name));
    }

    uint64_t row_bytes = 0;
    if (!checked_mul_u64(ne0 / info.block_size, info.block_bytes, row_bytes)) {
        return Status::Error(ErrorCode::Overflow, "tensor row byte size overflow");
    }
    if (!checked_add_u64(row_bytes, info.row_extra_bytes, row_bytes)) {
        return Status::Error(ErrorCode::Overflow, "tensor row extra byte size overflow");
    }

    uint64_t n_rows = 1;
    for (size_t d = 1; d < dims.size(); ++d) {
        if (!checked_mul_u64(n_rows, dims[d], n_rows)) {
            return Status::Error(ErrorCode::Overflow, "tensor row count overflow");
        }
    }

    uint64_t total_bytes = 0;
    if (!checked_mul_u64(row_bytes, n_rows, total_bytes)) {
        return Status::Error(ErrorCode::Overflow, "tensor total byte size overflow");
    }
    return total_bytes;
}

Result<GgufFile> read_gguf_file(
    const std::filesystem::path& path,
    const GgufReadOptions& options,
    const IFileSystem* fs) {
    RealFileSystem real_fs;
    const IFileSystem& io = fs ? *fs : real_fs;

    auto size_res = io.file_size(path);
    if (!size_res.ok()) {
        return size_res.status();
    }
    const uint64_t file_size = size_res.value();
    if (file_size < 24) {
        return Status::Error(
            ErrorCode::CorruptFormat,
            "GGUF file too small (< 24 bytes, size=" + std::to_string(file_size) +
                " bytes at byte offset 0): " + path.string());
    }

    auto mtime_res = io.mtime_ns(path);
    const int64_t mtime_ns = mtime_res.ok() ? mtime_res.value() : 0;

    BufferedFileCursor cur(io, path, file_size);

    auto magic_res = cur.read_le<uint32_t>();
    if (!magic_res.ok()) return magic_res.status();
    if (magic_res.value() != kGgufMagicLE) {
        return Status::Error(
            ErrorCode::CorruptFormat,
            "invalid GGUF magic at byte offset 0 (expected 'GGUF') in " + path.string());
    }

    auto ver_res = cur.read_le<uint32_t>();
    if (!ver_res.ok()) return ver_res.status();
    const uint32_t version = ver_res.value();
    if (version != 2 && version != 3) {
        return Status::Error(ErrorCode::UnsupportedFormat,
                             "unsupported GGUF version " + std::to_string(version) + " (expected 2 or 3)");
    }

    auto nt_res = cur.read_le<uint64_t>();
    if (!nt_res.ok()) return nt_res.status();
    auto nkv_res = cur.read_le<uint64_t>();
    if (!nkv_res.ok()) return nkv_res.status();

    const uint64_t n_tensors = nt_res.value();
    const uint64_t n_kv      = nkv_res.value();
    if (n_tensors > kMaxTensorCount) {
        return Status::Error(
            ErrorCode::CorruptFormat,
            "GGUF tensor count exceeds safety limit (" + std::to_string(n_tensors) +
                ") at byte offset " + std::to_string(cur.pos()) + " in " + path.string());
    }
    if (n_kv > kMaxKvCount) {
        return Status::Error(
            ErrorCode::CorruptFormat,
            "GGUF metadata KV count exceeds safety limit (" + std::to_string(n_kv) +
                ") at byte offset " + std::to_string(cur.pos()) + " in " + path.string());
    }

    GgufFile out;
    out.path      = path;
    out.version   = version;
    out.file_size = file_size;
    out.mtime_ns  = mtime_ns;
    out.kv.reserve(static_cast<size_t>(std::min<uint64_t>(n_kv, 4096)));

    for (uint64_t i = 0; i < n_kv; ++i) {
        auto key_res = cur.read_string();
        if (!key_res.ok()) return key_res.status();
        auto vtype_raw = cur.read_le<uint32_t>();
        if (!vtype_raw.ok()) return vtype_raw.status();
        auto vtype_res = parse_value_type(vtype_raw.value());
        if (!vtype_res.ok()) return vtype_res.status();

        auto val_res = read_value_payload(cur, vtype_res.value(), options, 0);
        if (!val_res.ok()) return val_res.status();

        out.kv.insert_or_assign(std::move(key_res.value()), std::move(val_res.value()));
    }

    // Parse alignment (default 32, must be power of 2 in [1, 65536]).
    out.alignment = 32;
    if (const auto* align_kv = out.find_kv("general.alignment")) {
        auto a = align_kv->as_uint();
        if (!a.has_value() || !is_power_of_two(*a) || *a > 65536) {
            return Status::Error(ErrorCode::CorruptFormat, "invalid general.alignment value in GGUF");
        }
        out.alignment = static_cast<uint32_t>(*a);
    }

    out.tensors.reserve(static_cast<size_t>(n_tensors));
    out.tensor_index.reserve(static_cast<size_t>(n_tensors));

    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto name_res = cur.read_string();
        if (!name_res.ok()) return name_res.status();
        auto ndims_res = cur.read_le<uint32_t>();
        if (!ndims_res.ok()) return ndims_res.status();

        const uint32_t n_dims = ndims_res.value();
        if (n_dims == 0 || n_dims > 4) {
            return Status::Error(ErrorCode::CorruptFormat,
                                 "invalid tensor n_dims (" + std::to_string(n_dims) +
                                 ") for tensor " + name_res.value());
        }

        GgufTensorInfo t;
        t.name   = std::move(name_res.value());
        t.n_dims = n_dims;
        for (uint32_t d = 0; d < n_dims; ++d) {
            auto dim_res = cur.read_le<uint64_t>();
            if (!dim_res.ok()) return dim_res.status();
            t.dims[d] = dim_res.value();
        }

        auto qtype_res = cur.read_le<uint32_t>();
        if (!qtype_res.ok()) return qtype_res.status();
        auto off_res = cur.read_le<uint64_t>();
        if (!off_res.ok()) return off_res.status();

        t.raw_type   = qtype_res.value();
        t.quant_type = get_quant_type_info_raw(t.raw_type).type;
        t.offset     = off_res.value();

        if (out.tensor_index.find(t.name) != out.tensor_index.end()) {
            return Status::Error(ErrorCode::CorruptFormat,
                                 "duplicate tensor name in GGUF shard: " + t.name);
        }

        if (t.quant_type != GgufQuantType::Unknown) {
            auto bs_res = compute_tensor_byte_size(
                t.quant_type, std::span<const uint64_t>(t.dims.data(), t.n_dims));
            if (!bs_res.ok()) {
                return bs_res.status();
            }
            t.byte_size = bs_res.value();
        }

        out.tensor_index.emplace(t.name, out.tensors.size());
        out.tensors.push_back(std::move(t));
    }

    const uint64_t align_mask = static_cast<uint64_t>(out.alignment) - 1ULL;
    uint64_t aligned_pos = 0;
    if (!checked_add_u64(cur.pos(), align_mask, aligned_pos)) {
        return Status::Error(ErrorCode::Overflow, "GGUF data_offset overflow");
    }
    out.data_offset = aligned_pos & ~align_mask;

    if (options.validate_tensor_bounds && out.data_offset > file_size) {
        return Status::Error(
            ErrorCode::CorruptFormat,
            "GGUF data_offset (" + std::to_string(out.data_offset) +
                ") exceeds file size (" + std::to_string(file_size) +
                ") at byte offset " + std::to_string(cur.pos()) + " in " + path.string());
    }

    // Mix file size and deterministic sampled tensor-data bytes into header_hash so
    // identical-header GGUFs with modified weights invalidate KV snapshots & tuned profiles.
    uint64_t content_hash = cur.header_hash();
    {
        uint8_t sz_le[8]{};
        std::memcpy(sz_le, &file_size, sizeof(sz_le));
        content_hash = fnv1a_64(std::span<const uint8_t>(sz_le, sizeof(sz_le)), content_hash);
    }
    if (file_size > out.data_offset) {
        constexpr uint64_t kSampleWindow = 4096ULL;
        const uint64_t data_bytes = file_size - out.data_offset;
        auto mix_sample = [&](uint64_t sample_off, uint64_t sample_len) -> Status {
            uint8_t off_le[8]{};
            std::memcpy(off_le, &sample_off, sizeof(off_le));
            content_hash = fnv1a_64(std::span<const uint8_t>(off_le, sizeof(off_le)), content_hash);
            auto sr = cur.sample_range(sample_off, static_cast<size_t>(sample_len));
            if (!sr.ok()) {
                return sr.status();
            }
            if (!sr.value().empty()) {
                content_hash = fnv1a_64(
                    std::span<const uint8_t>(sr.value().data(), sr.value().size()), content_hash);
            }
            return Status::Ok();
        };
        if (data_bytes <= 3ULL * kSampleWindow) {
            if (Status st = mix_sample(out.data_offset, data_bytes); !st.ok()) {
                return st;
            }
        } else {
            const uint64_t mid_off = out.data_offset + (data_bytes - kSampleWindow) / 2ULL;
            const uint64_t end_off = file_size - kSampleWindow;
            if (Status st = mix_sample(out.data_offset, kSampleWindow); !st.ok()) {
                return st;
            }
            if (Status st = mix_sample(mid_off, kSampleWindow); !st.ok()) {
                return st;
            }
            if (Status st = mix_sample(end_off, kSampleWindow); !st.ok()) {
                return st;
            }
        }
    }
    out.header_hash = content_hash;

    for (auto& t : out.tensors) {
        uint64_t abs_off = 0;
        if (!checked_add_u64(out.data_offset, t.offset, abs_off)) {
            return Status::Error(ErrorCode::Overflow, "tensor absolute file offset overflow: " + t.name);
        }
        t.file_offset = abs_off;

        if (options.validate_tensor_bounds) {
            uint64_t end_off = 0;
            if (!checked_add_u64(abs_off, t.byte_size, end_off) || end_off > file_size) {
                return Status::Error(
                    ErrorCode::CorruptFormat,
                    "tensor data extends past EOF for " + t.name +
                        " at byte offset " + std::to_string(abs_off) +
                        " (required_end=" + std::to_string(end_off) +
                        ", file_size=" + std::to_string(file_size) + ") in " + path.string());
            }
        }
    }

    return out;
}

Result<GgufShardedModel> read_gguf_sharded(
    const std::filesystem::path& path,
    const GgufReadOptions& options,
    const IFileSystem* fs) {
    RealFileSystem real_fs;
    const IFileSystem& io = fs ? *fs : real_fs;

    const ParsedShardName parsed = parse_shard_filename(path);

    // If user passed shard 2..N of a sharded set, start from shard 1 so metadata KVs are loaded first.
    std::filesystem::path primary_path = path;
    if (parsed.matched && parsed.shard_1based != 1) {
        primary_path = format_shard_path(parsed, 1, parsed.shard_total);
    }

    auto first_res = read_gguf_file(primary_path, options, &io);
    if (!first_res.ok()) {
        return first_res.status();
    }

    uint32_t expected_shards = 1;
    if (const auto* sc = first_res.value().find_kv("split.count")) {
        auto v = sc->as_uint();
        if (!v.has_value() || *v == 0 || *v > 4096) {
            return Status::Error(ErrorCode::CorruptFormat, "invalid split.count metadata in GGUF");
        }
        expected_shards = static_cast<uint32_t>(*v);
    } else if (parsed.matched) {
        expected_shards = parsed.shard_total;
    }

    if (parsed.matched && parsed.shard_total != expected_shards) {
        return Status::Error(ErrorCode::CorruptFormat,
                             "shard filename total (" + std::to_string(parsed.shard_total) +
                             ") disagrees with split.count (" + std::to_string(expected_shards) + ")");
    }

    GgufShardedModel model;
    model.shards.reserve(expected_shards);
    model.shards.push_back(std::move(first_res.value()));

    if (expected_shards > 1) {
        if (!parsed.matched) {
            return Status::Error(ErrorCode::CorruptFormat,
                                 "GGUF declares split.count=" + std::to_string(expected_shards) +
                                 " but filename does not match *-NNNNN-of-MMMMM.gguf pattern: " +
                                 primary_path.string());
        }

        for (uint32_t s = 2; s <= expected_shards; ++s) {
            const std::filesystem::path sp = format_shard_path(parsed, s, expected_shards);
            if (!io.exists(sp)) {
                return Status::Error(ErrorCode::NotFound,
                                     "missing GGUF shard " + std::to_string(s) + "/" +
                                     std::to_string(expected_shards) + ": " + sp.string());
            }
            auto shard_res = read_gguf_file(sp, options, &io);
            if (!shard_res.ok()) {
                return shard_res.status();
            }
            if (const auto* sn = shard_res.value().find_kv("split.no")) {
                auto idx0 = sn->as_uint();
                if (!idx0.has_value() || *idx0 != static_cast<uint64_t>(s - 1)) {
                    return Status::Error(ErrorCode::CorruptFormat,
                                         "GGUF shard split.no mismatch in " + sp.string());
                }
            }
            model.shards.push_back(std::move(shard_res.value()));
        }
    }

    size_t total_tensors = 0;
    for (const auto& sh : model.shards) {
        total_tensors += sh.tensors.size();
    }
    model.tensors.reserve(total_tensors);
    model.tensor_index.reserve(total_tensors);

    for (uint32_t s_idx = 0; s_idx < static_cast<uint32_t>(model.shards.size()); ++s_idx) {
        for (const auto& t : model.shards[s_idx].tensors) {
            if (model.tensor_index.find(t.name) != model.tensor_index.end()) {
                return Status::Error(ErrorCode::CorruptFormat,
                                     "duplicate tensor across GGUF shards: " + t.name);
            }
            GgufTensorInfo copy = t;
            copy.shard_index = s_idx;
            model.tensor_index.emplace(copy.name, model.tensors.size());
            model.tensors.push_back(std::move(copy));
        }
    }

    return model;
}

GgufModelSummary summarize_gguf_model(const GgufShardedModel& model) {
    GgufModelSummary s;
    s.shard_count = static_cast<uint32_t>(model.shards.size());
    for (const auto& sh : model.shards) {
        s.shard_paths.push_back(sh.path);
    }
    if (!model.shards.empty()) {
        s.gguf_version      = model.shards[0].version;
        s.primary_file_size = model.shards[0].file_size;
        s.primary_mtime_ns  = model.shards[0].mtime_ns;
        uint64_t combined_hash = model.shards[0].header_hash;
        for (size_t i = 1; i < model.shards.size(); ++i) {
            uint8_t sh_le[8]{};
            std::memcpy(sh_le, &model.shards[i].header_hash, sizeof(sh_le));
            combined_hash = fnv1a_64(std::span<const uint8_t>(sh_le, sizeof(sh_le)), combined_hash);
        }
        s.header_hash       = combined_hash;
    }

    auto read_str = [&](std::string_view key, std::string& out) {
        if (const auto* v = model.find_kv(key)) {
            if (auto sv = v->as_string(); sv.has_value()) {
                out = std::string(*sv);
                return true;
            }
        }
        return false;
    };
    auto read_u32 = [&](std::string_view key, uint32_t& out) {
        if (const auto* v = model.find_kv(key)) {
            if (auto u = v->as_uint(); u.has_value()) {
                out = static_cast<uint32_t>(std::min<uint64_t>(*u, std::numeric_limits<uint32_t>::max()));
                return true;
            }
        }
        return false;
    };
    auto read_f64 = [&](std::string_view key, double& out) {
        if (const auto* v = model.find_kv(key)) {
            if (auto d = v->as_double(); d.has_value()) {
                out = *d;
                return true;
            }
        }
        return false;
    };
    auto read_bool = [&](std::string_view key, bool& out) {
        if (const auto* v = model.find_kv(key)) {
            if (auto b = v->as_bool(); b.has_value()) {
                out = *b;
                return true;
            }
        }
        return false;
    };
    auto read_u32_or_array_max = [&](std::string_view key, uint32_t& out, bool& was_array, uint32_t& nonzero_cnt) {
        was_array   = false;
        nonzero_cnt = 0u;
        if (const auto* v = model.find_kv(key)) {
            if (auto u = v->as_uint(); u.has_value()) {
                out = static_cast<uint32_t>(std::min<uint64_t>(*u, std::numeric_limits<uint32_t>::max()));
                return true;
            }
            if (const auto* arr = v->as_array(); arr != nullptr && !arr->elements.empty()) {
                was_array = true;
                uint32_t max_v = 0u;
                for (const auto& elem : arr->elements) {
                    if (auto u = elem.as_uint(); u.has_value() && *u > 0u) {
                        const uint32_t val =
                            static_cast<uint32_t>(std::min<uint64_t>(*u, std::numeric_limits<uint32_t>::max()));
                        max_v = std::max(max_v, val);
                        ++nonzero_cnt;
                    }
                }
                out = max_v;
                return true;
            }
        }
        return false;
    };

    read_str("general.architecture", s.architecture);
    read_str("general.name", s.model_name);
    read_str("general.type", s.general_type);
    read_u32("general.file_type", s.file_type);

    bool     ffn_was_array     = false;
    uint32_t ffn_array_nonzero = 0u;
    bool     kv_was_array      = false;
    uint32_t kv_array_nonzero  = 0u;

    if (!s.architecture.empty()) {
        const std::string p = s.architecture + ".";
        read_u32(p + "block_count", s.block_count);
        read_u32(p + "embedding_length", s.embedding_length);
        read_u32_or_array_max(p + "feed_forward_length", s.feed_forward_length, ffn_was_array, ffn_array_nonzero);
        read_u32(p + "attention.head_count", s.head_count);
        if (!read_u32_or_array_max(p + "attention.head_count_kv", s.head_count_kv, kv_was_array, kv_array_nonzero)) {
            s.head_count_kv = s.head_count;
        }
        read_u32(p + "attention.key_length", s.key_length);
        read_u32(p + "attention.value_length", s.value_length);
        read_u32(p + "context_length", s.context_length);
        read_u32(p + "vocab_size", s.vocab_size);
        read_u32(p + "expert_count", s.expert_count);
        read_u32(p + "expert_used_count", s.expert_used_count);
        read_u32(p + "expert_feed_forward_length", s.expert_feed_forward_length);
        read_u32(p + "expert_shared_feed_forward_length", s.expert_shared_feed_forward_length);
        read_bool(p + "expert_weights_norm", s.expert_weights_norm);
        read_f64(p + "expert_weights_scale", s.expert_weights_scale);
        read_u32(p + "ssm.conv_kernel", s.ssm_conv_kernel);
        read_u32(p + "ssm.state_size", s.ssm_state_size);
        read_u32(p + "ssm.group_count", s.ssm_group_count);
        read_u32(p + "ssm.inner_size", s.ssm_inner_size);
        read_u32(p + "ssm.time_step_rank", s.ssm_time_step_rank);

        read_u32(p + "attention.sliding_window", s.sliding_window);
        read_f64(p + "rope.freq_base", s.rope_freq_base);
        read_u32(p + "rope.dimension_count", s.rope_dimension_count);
        read_f64(p + "logit_scale", s.logit_scale);
        read_f64(p + "final_logit_softcapping", s.final_logit_softcap);
        read_f64(p + "attn_logit_softcapping", s.attn_logit_softcap);
        read_f64(p + "attention.layer_norm_rms_epsilon", s.rms_norm_eps);
    }

    // Full Native Looping Models & Looping Adapters metadata (ADR-0009, WP 1B.5):
    // Supports canonical `loop.*` keys AND architecture-prefixed fallback keys (e.g. Dory2-style `<arch>.num_loops`).
    {
        auto normalize_kv_mode = [](std::string_view raw) -> std::string {
            std::string low;
            low.reserve(raw.size());
            for (unsigned char c : raw) {
                low.push_back(static_cast<char>(std::tolower(c)));
            }
            if (low == "per_loop" || low == "per-loop" || low == "perloop" ||
                low == "per_iter" || low == "per-iter" || low == "periter") {
                return "per_iter";
            }
            if (low == "shared") {
                return "shared";
            }
            return low;
        };
        auto read_mixing = [&](std::string_view key, bool& has_mix, float& mix_val) -> bool {
            if (const auto* v = model.find_kv(key)) {
                if (auto b = v->as_bool(); b.has_value()) {
                    has_mix = *b;
                    mix_val = *b ? 1.0f : 0.0f;
                    return true;
                }
                if (auto d = v->as_double(); d.has_value()) {
                    mix_val = static_cast<float>(*d);
                    has_mix = (mix_val != 0.0f);
                    return true;
                }
            }
            return false;
        };

        const std::string ap = s.architecture.empty() ? std::string{} : (s.architecture + ".");
        bool any_loop_kv = false;

        if (read_u32("loop.start", s.loop.start)) {
            any_loop_kv = true;
        } else if (!ap.empty() && read_u32(ap + "loop_start", s.loop.start)) {
            any_loop_kv = true;
        }

        if (read_u32("loop.end", s.loop.end)) {
            any_loop_kv = true;
        } else if (!ap.empty() && read_u32(ap + "loop_end", s.loop.end)) {
            any_loop_kv = true;
        }

        if (read_u32("loop.count", s.loop.count)) {
            any_loop_kv = true;
        } else if (!ap.empty() && read_u32(ap + "num_loops", s.loop.count)) {
            any_loop_kv = true;
        }

        if (read_u32("loop.max_count", s.loop.max_count)) {
            any_loop_kv = true;
        } else if (!ap.empty() &&
                   (read_u32(ap + "loop_conditioning.max_loops", s.loop.max_count) ||
                    read_u32(ap + "max_loops", s.loop.max_count))) {
            any_loop_kv = true;
        }

        std::string raw_kv_mode;
        if (read_str("loop.kv_mode", raw_kv_mode) ||
            (!ap.empty() && (read_str(ap + "recurrent_kv_cache_mode", raw_kv_mode) ||
                             read_str(ap + "loop_kv_mode", raw_kv_mode)))) {
            any_loop_kv    = true;
            s.loop.kv_mode = normalize_kv_mode(raw_kv_mode);
        }

        if (read_mixing("loop.input_mixing", s.loop.has_input_mixing, s.loop.input_mixing) ||
            read_mixing("loop.input_mix_alpha", s.loop.has_input_mixing, s.loop.input_mixing) ||
            (!ap.empty() && read_mixing(ap + "loop_input_mixing", s.loop.has_input_mixing, s.loop.input_mixing))) {
            any_loop_kv = true;
        }

        if (read_u32("loop.conditioning_dim", s.loop.conditioning_dim) ||
            (!ap.empty() && (read_u32(ap + "loop_conditioning_dim", s.loop.conditioning_dim) ||
                             read_u32(ap + "loop_conditioning.dim", s.loop.conditioning_dim)))) {
            any_loop_kv = true;
        }

        double halt_d = 0.0;
        if (read_f64("loop.halt_threshold", halt_d) ||
            (!ap.empty() && read_f64(ap + "loop_halt_threshold", halt_d))) {
            any_loop_kv           = true;
            s.loop.halt_threshold = static_cast<float>(halt_d);
        }

        if (any_loop_kv) {
            s.loop.present = true;
            if (s.loop.count == 0u) {
                s.loop.count = 1u;
            }
            if (s.loop.end == 0u && s.block_count > s.loop.start && s.loop.count > 1u) {
                s.loop.end = s.block_count;
            }
            if (s.loop.max_count < s.loop.count) {
                s.loop.max_count = s.loop.count;
            }
            s.has_loop_metadata  = true;
            s.loop_start         = s.loop.start;
            s.loop_end           = s.loop.end;
            s.loop_default_count = s.loop.count;
            s.loop_kv_mode       = s.loop.kv_mode;
        }
    }

    // Drafter detection (DFlash2, DSpine, DSpine2, DFly2, MTP)
    read_str("dflash.kind", s.dflash_kind);
    read_bool("dflash.attention.causal", s.dflash_causal);
    if (const auto* layers_kv = model.find_kv("dflash.target_layers")) {
        if (const auto* arr = layers_kv->as_array()) {
            for (const auto& elem : arr->elements) {
                if (auto u = elem.as_uint(); u.has_value()) {
                    s.dflash_target_layers.push_back(static_cast<uint32_t>(*u));
                }
            }
        }
    }
    read_bool("dfly.confidence_head", s.dfly_has_confidence_head);

    if (s.architecture == "dspine2" || model.find_kv("dspine2.block_count") != nullptr) {
        s.draft_kind = DraftKind::DSpine2;
    } else if (s.architecture == "dflash") {
        if (s.dflash_kind == "dfly2" || s.dfly_has_confidence_head) {
            s.draft_kind = DraftKind::DFly2;
        } else if (s.dflash_causal) {
            s.draft_kind = DraftKind::DSpine;
        } else {
            s.draft_kind = DraftKind::DFlash2;
        }
    } else if (!s.architecture.empty()) {
        uint32_t nextn = 0;
        if (read_u32(s.architecture + ".nextn_predict_layers", nextn) && nextn > 0) {
            s.draft_kind = DraftKind::Mtp;
        }
    }

    // Tensor accounting & quant histogram
    std::set<GgufQuantType> dropped_set;
    std::set<uint32_t>      attn_layer_set;
    std::set<uint32_t>      moe_layer_set;
    std::set<uint32_t>      mamba_layer_set;
    uint64_t best_weight_bytes = 0;

    for (const auto& t : model.tensors) {
        s.total_tensor_bytes += t.byte_size;
        s.quant_tensor_counts[t.quant_type] += 1;
        s.quant_byte_counts[t.quant_type]   += t.byte_size;

        const QuantTypeInfo qi = get_quant_type_info(t.quant_type);
        if (qi.support == QuantSupportClass::DroppedLegacy) {
            dropped_set.insert(t.quant_type);
        } else if (qi.support == QuantSupportClass::Unknown) {
            s.has_unknown_quant = true;
        }

        // Per-layer sublayer classification from tensor names ("blk.<L>.<suffix>").
        if (t.name.rfind("blk.", 0u) == 0u) {
            const size_t dot2 = t.name.find('.', 4u);
            if (dot2 != std::string::npos && dot2 > 4u) {
                uint32_t layer_idx = 0u;
                bool     digits_ok = true;
                for (size_t i = 4u; i < dot2; ++i) {
                    const char c = t.name[i];
                    if (c < '0' || c > '9') {
                        digits_ok = false;
                        break;
                    }
                    layer_idx = layer_idx * 10u + static_cast<uint32_t>(c - '0');
                }
                if (digits_ok) {
                    const std::string_view suffix(t.name.data() + dot2 + 1u, t.name.size() - (dot2 + 1u));
                    if (suffix.rfind("attn_q", 0u) == 0u) {
                        attn_layer_set.insert(layer_idx);
                    } else if (suffix.rfind("ssm_in", 0u) == 0u) {
                        mamba_layer_set.insert(layer_idx);
                    } else if (suffix.rfind("ffn_gate_inp", 0u) == 0u ||
                               suffix.rfind("ffn_up_exps", 0u) == 0u) {
                        moe_layer_set.insert(layer_idx);
                    }
                }
            }
        }

        // Infer vocab size from token_embd.weight or output.weight if KV omitted it.
        if (s.vocab_size == 0 && (t.name == "token_embd.weight" || t.name == "output.weight") && t.n_dims >= 2) {
            s.vocab_size = static_cast<uint32_t>(std::min<uint64_t>(t.dims[1], std::numeric_limits<uint32_t>::max()));
        }

        if (is_ple_tensor_name(t.name)) {
            s.ple_bytes += t.byte_size;
        } else if (is_expert_tensor_name(t.name)) {
            s.moe_expert_bytes += t.byte_size;
        } else {
            s.dense_bytes += t.byte_size;
            if (t.name == "token_embd.weight") {
                s.embed_bytes += t.byte_size;
            } else if (t.name == "selector_predecessor.weight" ||
                       t.name == "selector_successor.weight") {
                s.selector_codebook_bytes += t.byte_size;
            } else if (t.name == "fc.weight") {
                s.dflash_fc_bytes += t.byte_size;
            } else if (t.name.find("ffn_gate.weight") != std::string::npos ||
                       t.name.find("ffn_up.weight") != std::string::npos ||
                       t.name.find("ffn_down.weight") != std::string::npos) {
                s.ffn_dense_bytes += t.byte_size;
            }
            if (t.name.find("token_embd") == std::string::npos && t.quant_type == GgufQuantType::Q4_K) {
                s.q4k_dense_bytes += t.byte_size;
            }
        }
    }

    if (!attn_layer_set.empty() || !moe_layer_set.empty() || !mamba_layer_set.empty()) {
        s.n_attn_layers  = static_cast<uint32_t>(attn_layer_set.size());
        s.n_moe_layers   = static_cast<uint32_t>(moe_layer_set.size());
        s.n_mamba_layers = static_cast<uint32_t>(mamba_layer_set.size());
    } else if (kv_was_array || ffn_was_array) {
        s.n_attn_layers = kv_array_nonzero;
        s.n_moe_layers  = (s.expert_count > 0u) ? ffn_array_nonzero : 0u;
        if (s.ssm_inner_size > 0u && s.block_count > s.n_attn_layers + s.n_moe_layers) {
            s.n_mamba_layers = s.block_count - s.n_attn_layers - s.n_moe_layers;
        }
    } else if (s.block_count > 0u && s.head_count > 0u && s.ssm_inner_size == 0u) {
        s.n_attn_layers = s.block_count;
    }

    for (const auto& [qt, bytes] : s.quant_byte_counts) {
        if (is_active_tier_a_quant(qt) && bytes > best_weight_bytes) {
            best_weight_bytes       = bytes;
            s.dominant_weight_quant = qt;
        }
    }
    s.dropped_legacy_quants.assign(dropped_set.begin(), dropped_set.end());

    return s;
}

Result<GgufModelSummary> read_gguf_summary(
    const std::filesystem::path& path,
    const IFileSystem* fs) {
    GgufReadOptions opts;
    opts.skip_large_arrays      = true;
    opts.large_array_threshold  = 1024;
    opts.validate_tensor_bounds = true;

    auto sharded = read_gguf_sharded(path, opts, fs);
    if (!sharded.ok()) {
        return sharded.status();
    }
    return summarize_gguf_model(sharded.value());
}

} // namespace valinor::core
