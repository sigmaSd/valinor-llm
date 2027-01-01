#include "valinor/engine/hooks/lora_hook.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/sha256.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <unordered_set>

namespace valinor::engine::hooks {

namespace {

constexpr uint32_t kGgufMagicLE   = 0x46554747u; // "GGUF"
constexpr uint32_t kGgufVersion3  = 3u;
constexpr uint32_t kGgufAlignment = 32u;

uint64_t splitmix64_lora(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_lora_f32(uint64_t& state, float stddev) noexcept {
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = static_cast<uint32_t>(splitmix64_lora(state) >> 40);
        s += (static_cast<float>(u) * (1.0f / 16777216.0f)) - 0.5f;
    }
    return s * (stddev * 1.7320508f);
}

std::optional<ProjectionKind> map_proj_suffix(std::string_view p) noexcept {
    if (p == "attn_q")         return ProjectionKind::AttnQ;
    if (p == "attn_k")         return ProjectionKind::AttnK;
    if (p == "attn_v")         return ProjectionKind::AttnV;
    if (p == "attn_gate")      return ProjectionKind::AttnGate;
    if (p == "attn_output")    return ProjectionKind::AttnO;
    if (p == "ffn_gate")       return ProjectionKind::FfnGate;
    if (p == "ffn_up")         return ProjectionKind::FfnUp;
    if (p == "ffn_down")       return ProjectionKind::FfnDown;
    if (p == "ssm_in")         return ProjectionKind::SsmIn;
    if (p == "ssm_out")        return ProjectionKind::SsmOut;
    if (p == "ffn_up_shexp")   return ProjectionKind::MoeUp;
    if (p == "ffn_down_shexp") return ProjectionKind::MoeDown;
    return std::nullopt;
}

std::string lora_tensor_name_for(uint32_t layer_idx, ProjectionKind proj, bool is_b) {
    const std::string_view suffix = is_b ? ".weight.lora_b" : ".weight.lora_a";
    if (proj == ProjectionKind::LmHead) {
        return std::string("output") + std::string(suffix);
    }
    if (proj == ProjectionKind::TokenEmbd) {
        return std::string("token_embd") + std::string(suffix);
    }
    return "blk." + std::to_string(layer_idx) + "." +
           std::string(projection_kind_name(proj)) + std::string(suffix);
}

std::string to_lower_ascii_lora(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

uint64_t digest_prefix_u64_le(const core::Sha256Digest& d) noexcept {
    uint64_t v = 0ull;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(d[static_cast<size_t>(i)]) << (i * 8);
    }
    return v;
}

uint64_t compute_adapter_content_hash(const LoraAdapterWeights& adp) noexcept {
    core::Sha256 h;
    h.update("VALINOR_LORA_CONTENT_V1");
    float alpha_norm = (adp.spec.alpha == 0.0f) ? 0.0f : adp.spec.alpha;
    uint32_t alpha_bits = 0u;
    std::memcpy(&alpha_bits, &alpha_norm, sizeof(uint32_t));
    h.update_u32_le(alpha_bits);

    std::vector<LoraKey> keys;
    keys.reserve(adp.pairs.size());
    for (const auto& [k, p] : adp.pairs) {
        (void)p;
        keys.push_back(k);
    }
    std::sort(keys.begin(), keys.end(), [](const LoraKey& a, const LoraKey& b) {
        if (a.layer_idx != b.layer_idx) {
            return a.layer_idx < b.layer_idx;
        }
        return static_cast<uint8_t>(a.proj) < static_cast<uint8_t>(b.proj);
    });

    h.update_u32_le(static_cast<uint32_t>(keys.size()));
    for (const auto& k : keys) {
        const auto& p = adp.pairs.at(k);
        h.update_u32_le(p.layer_idx);
        h.update_u8(static_cast<uint8_t>(p.proj));
        h.update_u32_le(p.in_dim);
        h.update_u32_le(p.out_dim);
        h.update_u32_le(p.rank);
        if (!p.a_f16.empty()) {
            h.update(p.a_f16.data(), p.a_f16.size() * sizeof(uint16_t));
        }
        if (!p.b_f16.empty()) {
            h.update(p.b_f16.data(), p.b_f16.size() * sizeof(uint16_t));
        }
    }
    const uint64_t v = digest_prefix_u64_le(h.finalize());
    return (v == 0ull) ? 1ull : v;
}

core::Result<std::vector<uint16_t>> decode_lora_tensor_to_f16(
    const core::GgufTensorInfo& info,
    std::span<const uint8_t> raw) {
    const uint64_t elem_count = info.dims[0] * info.dims[1];
    std::vector<uint16_t> out(static_cast<size_t>(elem_count));

    if (info.quant_type == core::GgufQuantType::F16) {
        if (raw.size() < elem_count * 2u) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "LoRA F16 tensor truncated: " + info.name);
        }
        std::memcpy(out.data(), raw.data(), static_cast<size_t>(elem_count * 2u));
        return out;
    }
    if (info.quant_type == core::GgufQuantType::F32) {
        if (raw.size() < elem_count * 4u) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "LoRA F32 tensor truncated: " + info.name);
        }
        for (size_t i = 0u; i < static_cast<size_t>(elem_count); ++i) {
            float v = 0.0f;
            std::memcpy(&v, raw.data() + i * 4u, sizeof(float));
            out[i] = kernels::f32_to_f16(v);
        }
        return out;
    }
    if (info.quant_type == core::GgufQuantType::BF16) {
        if (raw.size() < elem_count * 2u) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "LoRA BF16 tensor truncated: " + info.name);
        }
        for (size_t i = 0u; i < static_cast<size_t>(elem_count); ++i) {
            uint16_t bf = 0u;
            std::memcpy(&bf, raw.data() + i * 2u, sizeof(uint16_t));
            out[i] = kernels::f32_to_f16(kernels::bf16_to_f32(bf));
        }
        return out;
    }
    return core::Status::Error(
        core::ErrorCode::UnsupportedFormat,
        "LoRA tensor '" + info.name + "' uses unsupported quant type '" +
            std::string(core::get_quant_type_info(info.quant_type).name) +
            "' (expected F32, F16, or BF16)");
}

class GgufBinaryWriter {
public:
    template <typename T>
    void write_le(T v) {
        const size_t pos = buf_.size();
        buf_.resize(pos + sizeof(T));
        std::memcpy(buf_.data() + pos, &v, sizeof(T));
    }

    void write_string(std::string_view s) {
        write_le<uint64_t>(s.size());
        buf_.insert(buf_.end(), s.begin(), s.end());
    }

    void write_kv_string(std::string_view k, std::string_view v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(core::GgufValueType::String));
        write_string(v);
        ++kv_count_;
    }

    void write_kv_u32(std::string_view k, uint32_t v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(core::GgufValueType::Uint32));
        write_le<uint32_t>(v);
        ++kv_count_;
    }

    void write_kv_f32(std::string_view k, float v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(core::GgufValueType::Float32));
        write_le<float>(v);
        ++kv_count_;
    }

    void pad_to(size_t align) {
        const size_t rem = buf_.size() % align;
        if (rem != 0u) {
            buf_.resize(buf_.size() + (align - rem), 0u);
        }
    }

    void append_bytes(std::span<const uint8_t> data) {
        buf_.insert(buf_.end(), data.begin(), data.end());
    }

    std::vector<uint8_t>& bytes() noexcept { return buf_; }
    uint64_t              kv_count() const noexcept { return kv_count_; }

private:
    std::vector<uint8_t> buf_;
    uint64_t             kv_count_ = 0u;
};

std::vector<uint8_t> encode_f32_matrix_for_gguf(
    core::GgufQuantType qtype,
    std::span<const float> vals) {
    std::vector<uint8_t> out;
    if (qtype == core::GgufQuantType::F32) {
        out.resize(vals.size() * sizeof(float));
        std::memcpy(out.data(), vals.data(), out.size());
        return out;
    }
    out.resize(vals.size() * sizeof(uint16_t));
    for (size_t i = 0u; i < vals.size(); ++i) {
        const uint16_t bits = (qtype == core::GgufQuantType::BF16)
                                  ? kernels::f32_to_bf16(vals[i])
                                  : kernels::f32_to_f16(vals[i]);
        std::memcpy(out.data() + i * sizeof(uint16_t), &bits, sizeof(uint16_t));
    }
    return out;
}

uint64_t align_up_256(uint64_t v) noexcept {
    return (v + 255ull) & ~255ull;
}

} // namespace

// ---------------------------------------------------------------------------
// Pure Zone 1 Parsers
// ---------------------------------------------------------------------------
std::optional<ParsedLoraTensorName> parse_lora_tensor_name(std::string_view name) noexcept {
    constexpr std::string_view kSuffixA = ".weight.lora_a";
    constexpr std::string_view kSuffixB = ".weight.lora_b";

    bool is_b = false;
    std::string_view stem;
    if (name.ends_with(kSuffixA)) {
        is_b = false;
        stem = name.substr(0u, name.size() - kSuffixA.size());
    } else if (name.ends_with(kSuffixB)) {
        is_b = true;
        stem = name.substr(0u, name.size() - kSuffixB.size());
    } else {
        return std::nullopt;
    }

    if (stem == "output") {
        return ParsedLoraTensorName{0u, ProjectionKind::LmHead, is_b};
    }
    if (stem == "token_embd") {
        return ParsedLoraTensorName{0u, ProjectionKind::TokenEmbd, is_b};
    }

    constexpr std::string_view kBlkPrefix = "blk.";
    if (!stem.starts_with(kBlkPrefix)) {
        return std::nullopt;
    }
    stem.remove_prefix(kBlkPrefix.size());
    const size_t dot = stem.find('.');
    if (dot == std::string_view::npos || dot == 0u || dot + 1u >= stem.size()) {
        return std::nullopt;
    }

    const std::string_view layer_str = stem.substr(0u, dot);
    uint32_t layer_idx = 0u;
    for (char c : layer_str) {
        if (c < '0' || c > '9') {
            return std::nullopt;
        }
        const uint32_t digit = static_cast<uint32_t>(c - '0');
        if (layer_idx > (65535u - digit) / 10u) {
            return std::nullopt;
        }
        layer_idx = layer_idx * 10u + digit;
    }

    const auto proj = map_proj_suffix(stem.substr(dot + 1u));
    if (!proj.has_value()) {
        return std::nullopt;
    }
    return ParsedLoraTensorName{layer_idx, *proj, is_b};
}

core::Result<LoraCliSpec> parse_lora_cli_spec(std::string_view raw) {
    if (raw.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "invalid --lora spec '' (expected <[id=]path[:scale]>)");
    }

    LoraCliSpec out{};
    std::string_view rhs = raw;
    const size_t eq = raw.find('=');
    const bool has_explicit_id =
        (eq != std::string_view::npos) &&
        (raw.substr(0u, eq).find_first_of("/\\:") == std::string_view::npos);
    if (has_explicit_id) {
        if (eq == 0u || eq + 1u >= raw.size()) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "invalid --lora spec '" + std::string(raw) + "' (expected <[id=]path[:scale]>)");
        }
        out.id = std::string(raw.substr(0u, eq));
        rhs    = raw.substr(eq + 1u);
    }

    // Parse optional trailing :scale while preserving Windows drive letters (e.g. C:\path\adapter.gguf).
    const size_t last_colon = rhs.rfind(':');
    const bool is_win_drive_colon =
        (last_colon == 1u) &&
        ((rhs[0] >= 'A' && rhs[0] <= 'Z') || (rhs[0] >= 'a' && rhs[0] <= 'z'));
    if (last_colon != std::string_view::npos && !is_win_drive_colon) {
        const std::string_view tail = rhs.substr(last_colon + 1u);
        const bool tail_has_sep = (tail.find('/') != std::string_view::npos) ||
                                  (tail.find('\\') != std::string_view::npos);
        if (!tail_has_sep) {
            if (tail.empty()) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "empty LoRA scale after ':' in --lora spec '" + std::string(raw) + "'");
            }
            try {
                size_t idx = 0u;
                const std::string tail_s(tail);
                const float parsed = std::stof(tail_s, &idx);
                if (idx != tail_s.size() || !std::isfinite(parsed) || parsed < 0.0f || parsed > kMaxLoraScale) {
                    return core::Status::Error(
                        core::ErrorCode::InvalidArgument,
                        "invalid LoRA scale '" + tail_s + "' in --lora spec (expected finite scale in [0, 100])");
                }
                out.scale = parsed;
                rhs = rhs.substr(0u, last_colon);
            } catch (const std::exception& ex) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "invalid LoRA scale '" + std::string(tail) + "' in --lora spec: " + std::string(ex.what()));
            }
        }
    }

    if (rhs.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "empty LoRA path in --lora spec '" + std::string(raw) + "'");
    }
    out.path = std::filesystem::path(rhs);
    if (out.id.empty()) {
        const size_t sep = rhs.find_last_of("/\\");
        const std::string_view fname =
            (sep == std::string_view::npos) ? rhs : rhs.substr(sep + 1u);
        const size_t dot = fname.rfind('.');
        const std::string_view stem_sv =
            (dot != std::string_view::npos && dot > 0u) ? fname.substr(0u, dot) : fname;
        if (stem_sv.empty() || stem_sv == "." || stem_sv == "..") {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "could not derive adapter id from --lora path '" + std::string(rhs) +
                    "' (specify explicit <id=path[:scale]>)");
        }
        out.id = std::string(stem_sv);
    }
    return out;
}

core::Result<LoraDefaultCliSpec> parse_lora_default_cli_spec(std::string_view raw) {
    if (raw.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "empty --lora-default spec (expected <id>, <id>:<scale>, or 'all')");
    }
    if (to_lower_ascii_lora(raw) == "all") {
        LoraDefaultCliSpec out{};
        out.id                 = "all";
        out.scale              = 1.0f;
        out.has_explicit_scale = false;
        out.is_all             = true;
        return out;
    }

    LoraDefaultCliSpec out{};
    const size_t colon = raw.rfind(':');
    if (colon == std::string_view::npos) {
        out.id                 = std::string(raw);
        out.scale              = 1.0f;
        out.has_explicit_scale = false;
        out.is_all             = false;
        return out;
    }

    const std::string_view id_part   = raw.substr(0u, colon);
    const std::string_view scale_str = raw.substr(colon + 1u);
    if (id_part.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "missing adapter id before ':' in --lora-default spec '" + std::string(raw) + "'");
    }
    if (scale_str.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "empty scale after ':' in --lora-default spec '" + std::string(raw) + "'");
    }
    if (to_lower_ascii_lora(id_part) == "all") {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "invalid --lora-default spec '" + std::string(raw) +
                "' ('all' uses each adapter's configured default scale; pass 'all' without ':scale')");
    }
    try {
        size_t idx = 0u;
        const std::string s_copy(scale_str);
        const float parsed = std::stof(s_copy, &idx);
        if (idx != s_copy.size() || !std::isfinite(parsed) || parsed < 0.0f || parsed > kMaxLoraScale) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "invalid LoRA default scale '" + s_copy + "' (expected finite scale in [0, 100])");
        }
        out.id                 = std::string(id_part);
        out.scale              = parsed;
        out.has_explicit_scale = true;
        out.is_all             = false;
        return out;
    } catch (const std::exception& ex) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "invalid LoRA default scale '" + std::string(scale_str) + "': " + std::string(ex.what()));
    }
}

core::Result<std::vector<ActiveLoraRef>> resolve_default_lora_cli_specs(
    std::span<const LoraCliSpec> lora_specs,
    std::span<const LoraDefaultCliSpec> default_specs) {
    std::vector<ActiveLoraRef> out;
    if (default_specs.empty()) {
        return out;
    }
    if (lora_specs.empty()) {
        (void)core::log_diag_error(
            "server",
            "lora",
            "--lora-default specified without any --lora adapters",
            "lora_defaults=" + std::to_string(default_specs.size()) + " loaded_adapters=0",
            "Register at least one adapter via --lora <[id=]path[:scale]> before passing --lora-default.");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "--lora-default requires at least one --lora adapter to be configured");
    }

    std::unordered_map<std::string, float> by_id;
    std::vector<std::string>               sorted_ids;
    sorted_ids.reserve(lora_specs.size());
    for (const auto& ls : lora_specs) {
        by_id[ls.id] = ls.scale;
        sorted_ids.push_back(ls.id);
    }
    std::sort(sorted_ids.begin(), sorted_ids.end());

    auto upsert = [&out](const std::string& id, float scale) {
        for (auto& existing : out) {
            if (existing.adapter_id == id) {
                existing.scale             = scale;
                existing.use_default_scale = false;
                return;
            }
        }
        out.push_back(ActiveLoraRef{id, scale, false});
    };

    for (const auto& d : default_specs) {
        if (d.is_all) {
            for (const auto& id : sorted_ids) {
                upsert(id, by_id.at(id));
            }
            continue;
        }
        auto it = by_id.find(d.id);
        if (it == by_id.end()) {
            (void)core::log_diag_error(
                "server",
                "lora",
                "Unknown LoRA adapter id referenced by --lora-default",
                "adapter_id=" + d.id + " loaded_adapters=" + std::to_string(lora_specs.size()),
                "Register '" + d.id + "' via --lora " + d.id + "=<path[:scale]> or fix --lora-default.");
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "unknown LoRA adapter id '" + d.id + "' in --lora-default");
        }
        const float eff_scale = d.has_explicit_scale ? d.scale : it->second;
        upsert(d.id, eff_scale);
    }
    return out;
}

// ---------------------------------------------------------------------------
// LoraAdapterWeights
// ---------------------------------------------------------------------------
const LoraTensorPairHost* LoraAdapterWeights::find(uint32_t layer_idx, ProjectionKind proj) const noexcept {
    auto it = pairs.find(LoraKey{layer_idx, proj});
    return (it == pairs.end()) ? nullptr : &it->second;
}

float LoraAdapterWeights::effective_scale(uint32_t rank, float request_scale) const noexcept {
    if (rank == 0u) {
        return 0.0f;
    }
    const float alpha_eff = (spec.alpha > 0.0f) ? spec.alpha : static_cast<float>(rank);
    return request_scale * (alpha_eff / static_cast<float>(rank));
}

// ---------------------------------------------------------------------------
// Clean-Room GGUF LoRA Loader & Synthetic Writer
// ---------------------------------------------------------------------------
core::Result<LoraAdapterWeights> load_lora_adapter_host(
    const std::filesystem::path& path,
    std::string adapter_id,
    float default_scale,
    const core::IFileSystem* fs) {
    if (!std::isfinite(default_scale) || default_scale < 0.0f || default_scale > kMaxLoraScale) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "load_lora_adapter_host: default_scale must be finite and in [0, 100]");
    }

    core::RealFileSystem real_fs;
    const core::IFileSystem& io = (fs != nullptr) ? *fs : real_fs;

    auto gguf_res = core::read_gguf_file(path, {}, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf = gguf_res.value();

    const auto* gen_type = gguf.find_kv("general.type");
    if (gen_type == nullptr || gen_type->as_string().value_or("") != "adapter") {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "LoRA GGUF '" + path.string() + "' missing required general.type == 'adapter'");
    }
    const auto* adp_type = gguf.find_kv("adapter.type");
    if (adp_type == nullptr || adp_type->as_string().value_or("") != "lora") {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "Adapter GGUF '" + path.string() + "' missing required adapter.type == 'lora'");
    }

    float alpha = 0.0f;
    if (const auto* av = gguf.find_kv("adapter.lora.alpha"); av != nullptr) {
        const auto d = av->as_double();
        if (!d.has_value() || !std::isfinite(*d) || *d <= 0.0) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "LoRA GGUF '" + path.string() + "' has invalid adapter.lora.alpha (must be finite and > 0)");
        }
        alpha = static_cast<float>(*d);
    }

    struct RawPairRefs {
        const core::GgufTensorInfo* a = nullptr;
        const core::GgufTensorInfo* b = nullptr;
    };
    std::unordered_map<LoraKey, RawPairRefs, LoraKeyHash> raw_pairs;

    for (const auto& t : gguf.tensors) {
        const auto parsed = parse_lora_tensor_name(t.name);
        if (!parsed.has_value()) {
            if (t.name.ends_with(".lora_a") || t.name.ends_with(".lora_b")) {
                return core::Status::Error(
                    core::ErrorCode::UnsupportedFormat,
                    "LoRA GGUF '" + path.string() + "' contains unrecognized LoRA tensor name: " + t.name);
            }
            continue;
        }
        const LoraKey key{parsed->layer_idx, parsed->proj};
        auto& ref = raw_pairs[key];
        if (parsed->is_b) {
            ref.b = &t;
        } else {
            ref.a = &t;
        }
    }

    if (raw_pairs.empty()) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "LoRA GGUF '" + path.string() + "' contains zero LoRA tensor pairs");
    }

    LoraAdapterWeights out{};
    out.spec.id            = adapter_id.empty() ? path.stem().string() : std::move(adapter_id);
    out.spec.path          = path;
    out.spec.alpha         = alpha;
    out.spec.default_scale = default_scale;
    if (const auto* nm = gguf.find_kv("general.name"); nm != nullptr) {
        out.spec.name = std::string(nm->as_string().value_or(""));
    }
    if (const auto* ar = gguf.find_kv("general.architecture"); ar != nullptr) {
        out.spec.architecture = std::string(ar->as_string().value_or(""));
    }

    for (const auto& [key, ref] : raw_pairs) {
        if (ref.a == nullptr || ref.b == nullptr) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "LoRA GGUF '" + path.string() + "' has unpaired lora_a/lora_b at layer " +
                    std::to_string(key.layer_idx) + " (" + std::string(projection_kind_name(key.proj)) + ")");
        }
        if (ref.a->n_dims != 2u || ref.b->n_dims != 2u) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "LoRA GGUF '" + path.string() + "' requires 2D lora_a/lora_b tensors");
        }
        uint64_t in_dim  = 0u;
        uint64_t rank_a  = 0u;
        uint64_t rank_b  = 0u;
        uint64_t out_dim = 0u;
        if (key.proj == ProjectionKind::TokenEmbd) {
            // token_embd.weight.lora_a: GGUF [ne0=rank, ne1=vocab_size] -> row-major [vocab_size, rank]
            // token_embd.weight.lora_b: GGUF [ne0=rank, ne1=hidden_size] -> row-major [hidden_size, rank]
            rank_a  = ref.a->dims[0];
            in_dim  = ref.a->dims[1];
            rank_b  = ref.b->dims[0];
            out_dim = ref.b->dims[1];
        } else {
            // Standard linear projection:
            // lora_a: GGUF [ne0=in_dim, ne1=rank] -> row-major [rank, in_dim]
            // lora_b: GGUF [ne0=rank, ne1=out_dim] -> row-major [out_dim, rank]
            in_dim  = ref.a->dims[0];
            rank_a  = ref.a->dims[1];
            rank_b  = ref.b->dims[0];
            out_dim = ref.b->dims[1];
        }
        if (in_dim == 0u || out_dim == 0u || rank_a == 0u || rank_a != rank_b || rank_a > kMaxLoraRank) {
            const std::string shape_desc =
                "path=" + path.string() +
                " layer=" + std::to_string(key.layer_idx) +
                " proj=" + std::string(projection_kind_name(key.proj)) +
                " a_dims=[" + std::to_string(ref.a->dims[0]) + "," + std::to_string(ref.a->dims[1]) + "]" +
                " b_dims=[" + std::to_string(ref.b->dims[0]) + "," + std::to_string(ref.b->dims[1]) + "]";
            (void)core::log_diag_error(
                "engine",
                "lora",
                "Invalid LoRA tensor shape or mismatched rank",
                shape_desc,
                "Verify lora_a and lora_b share a positive rank <= 256 (for token_embd: A=[rank,vocab], B=[rank,hidden]).");
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "LoRA GGUF '" + path.string() + "' invalid LoRA tensor shapes at layer " +
                    std::to_string(key.layer_idx) + " (" + std::string(projection_kind_name(key.proj)) +
                    ": A=[" + std::to_string(ref.a->dims[0]) + "," + std::to_string(ref.a->dims[1]) +
                    "], B=[" + std::to_string(ref.b->dims[0]) + "," + std::to_string(ref.b->dims[1]) + "])");
        }

        auto raw_a = io.read_range(path, ref.a->file_offset, static_cast<size_t>(ref.a->byte_size));
        if (!raw_a.ok()) {
            return raw_a.status();
        }
        auto raw_b = io.read_range(path, ref.b->file_offset, static_cast<size_t>(ref.b->byte_size));
        if (!raw_b.ok()) {
            return raw_b.status();
        }

        auto a_f16 = decode_lora_tensor_to_f16(*ref.a, raw_a.value());
        if (!a_f16.ok()) {
            return a_f16.status();
        }
        auto b_f16 = decode_lora_tensor_to_f16(*ref.b, raw_b.value());
        if (!b_f16.ok()) {
            return b_f16.status();
        }

        LoraTensorPairHost pair{};
        pair.layer_idx = key.layer_idx;
        pair.proj      = key.proj;
        pair.in_dim    = static_cast<uint32_t>(in_dim);
        pair.out_dim   = static_cast<uint32_t>(out_dim);
        pair.rank      = static_cast<uint32_t>(rank_a);
        pair.a_f16     = std::move(a_f16.value());
        pair.b_f16     = std::move(b_f16.value());

        out.spec.max_rank          = std::max(out.spec.max_rank, pair.rank);
        out.spec.total_fp16_bytes += static_cast<uint64_t>(pair.a_f16.size() + pair.b_f16.size()) * sizeof(uint16_t);
        out.pairs.emplace(key, std::move(pair));
    }

    out.spec.content_hash = compute_adapter_content_hash(out);
    return out;
}

namespace {

struct LoraGgufVramEstimate {
    uint64_t weight_slab_bytes = 0u;
    uint64_t max_ffn_up_out    = 0u; // Max out_dim across FfnGate/FfnUp lora_b tensors (0 if absent)
};

core::Result<LoraGgufVramEstimate> scan_lora_gguf_vram_estimate(
    const std::filesystem::path& path,
    const core::IFileSystem* fs) {
    core::RealFileSystem real_fs;
    const core::IFileSystem& io = (fs != nullptr) ? *fs : real_fs;

    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.validate_tensor_bounds = true;
    auto gguf_res = core::read_gguf_file(path, opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf = gguf_res.value();

    const auto* gen_type = gguf.find_kv("general.type");
    const auto* adp_type = gguf.find_kv("adapter.type");
    if (gen_type == nullptr || gen_type->as_string().value_or("") != "adapter" ||
        adp_type == nullptr || adp_type->as_string().value_or("") != "lora") {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "LoRA GGUF '" + path.string() + "' missing required general.type=='adapter' and adapter.type=='lora'");
    }

    uint64_t total_bytes    = 0u;
    uint64_t lora_tensors   = 0u;
    uint64_t max_ffn_up_out = 0u;
    for (const auto& t : gguf.tensors) {
        if (!t.name.ends_with(".weight.lora_a") && !t.name.ends_with(".weight.lora_b")) {
            continue;
        }
        if (t.n_dims != 2u || t.dims[0] == 0u || t.dims[1] == 0u) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "LoRA GGUF '" + path.string() + "' requires non-empty 2D shape for tensor '" + t.name + "'");
        }
        if (t.quant_type != core::GgufQuantType::F16 &&
            t.quant_type != core::GgufQuantType::F32 &&
            t.quant_type != core::GgufQuantType::BF16) {
            return core::Status::Error(
                core::ErrorCode::UnsupportedFormat,
                "LoRA GGUF '" + path.string() + "' tensor '" + t.name + "' uses unsupported quant type");
        }
        const uint64_t fp16_bytes = t.dims[0] * t.dims[1] * sizeof(uint16_t);
        total_bytes += align_up_256(fp16_bytes);
        ++lora_tensors;

        const auto parsed = parse_lora_tensor_name(t.name);
        if (parsed.has_value() && parsed->is_b &&
            (parsed->proj == ProjectionKind::FfnGate || parsed->proj == ProjectionKind::FfnUp)) {
            max_ffn_up_out = std::max<uint64_t>(max_ffn_up_out, t.dims[1]);
        }
    }
    if (lora_tensors == 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "LoRA GGUF '" + path.string() + "' contains zero LoRA tensors");
    }
    return LoraGgufVramEstimate{std::max<uint64_t>(total_bytes, 256ull), max_ffn_up_out};
}

constexpr uint64_t compute_ffn_up_scratch_f16_bytes(uint64_t max_T, uint64_t max_ffn_up_out) noexcept {
    if (max_ffn_up_out == 0u || max_T == 0u) {
        return 0ull;
    }
    return std::max<uint64_t>(max_T * max_ffn_up_out * sizeof(uint16_t), 256ull);
}

} // namespace

core::Result<uint64_t> estimate_lora_gguf_vram_bytes(
    const std::filesystem::path& path,
    const core::IFileSystem* fs) {
    auto est = scan_lora_gguf_vram_estimate(path, fs);
    if (!est.ok()) {
        return est.status();
    }
    // Include ffn_up_scratch_f16 (max_T * max_ffn_up_out * sizeof(uint16_t)) matching
    // LoraHook::upload_adapter_to_rank() whenever any adapter tensor targets FfnGate or FfnUp.
    constexpr uint64_t kDefaultEstimateMaxT = 2048ull;
    return est.value().weight_slab_bytes +
           compute_ffn_up_scratch_f16_bytes(kDefaultEstimateMaxT, est.value().max_ffn_up_out);
}

core::Result<uint64_t> estimate_lora_list_vram_bytes(
    std::span<const std::filesystem::path> paths,
    uint32_t max_batch,
    const core::IFileSystem* fs) {
    if (paths.empty()) {
        return uint64_t{0u};
    }
    uint64_t total_bytes    = 0u;
    uint64_t max_ffn_up_out = 0u;
    for (const auto& p : paths) {
        auto one = scan_lora_gguf_vram_estimate(p, fs);
        if (!one.ok()) {
            return one.status();
        }
        total_bytes    += one.value().weight_slab_bytes;
        max_ffn_up_out  = std::max(max_ffn_up_out, one.value().max_ffn_up_out);
    }
    const uint64_t eff_max_t = static_cast<uint64_t>(std::max<uint32_t>(max_batch, 32u));
    const uint64_t mid_scratch_bytes = eff_max_t * kMaxLoraRank * sizeof(float);
    const uint64_t ffn_up_scratch_bytes = compute_ffn_up_scratch_f16_bytes(eff_max_t, max_ffn_up_out);
    return total_bytes + mid_scratch_bytes + ffn_up_scratch_bytes;
}

core::Status write_synthetic_lora_gguf(
    const std::filesystem::path& path,
    const SyntheticLoraSpec& spec,
    const core::IFileSystem* fs) {
    if (spec.pairs.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "write_synthetic_lora_gguf: pairs must be non-empty");
    }

    struct StagedTensor {
        std::string           name;
        std::array<uint64_t, 2> dims{};
        core::GgufQuantType   qtype      = core::GgufQuantType::F16;
        std::vector<uint8_t>  data;
        uint64_t              rel_offset = 0u;
    };

    std::vector<StagedTensor> tensors;
    tensors.reserve(spec.pairs.size() * 2u);
    uint64_t rng = spec.seed ? spec.seed : 1ull;

    for (const auto& p : spec.pairs) {
        if (p.in_dim == 0u || p.out_dim == 0u || p.rank == 0u || p.rank > kMaxLoraRank) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "write_synthetic_lora_gguf: invalid pair dimensions");
        }
        if (p.qtype != core::GgufQuantType::F32 &&
            p.qtype != core::GgufQuantType::F16 &&
            p.qtype != core::GgufQuantType::BF16) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "write_synthetic_lora_gguf: qtype must be F32, F16, or BF16");
        }

        const size_t a_elems = static_cast<size_t>(p.rank) * p.in_dim;
        const size_t b_elems = static_cast<size_t>(p.out_dim) * p.rank;

        std::vector<float> a_vals;
        if (!p.a_f32.empty()) {
            if (p.a_f32.size() != a_elems) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "write_synthetic_lora_gguf: a_f32 size mismatch");
            }
            a_vals = p.a_f32;
        } else {
            a_vals.resize(a_elems);
            const float std_a = 0.5f / std::sqrt(static_cast<float>(p.in_dim));
            for (float& v : a_vals) {
                v = rand_lora_f32(rng, std_a);
            }
        }

        std::vector<float> b_vals;
        if (!p.b_f32.empty()) {
            if (p.b_f32.size() != b_elems) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "write_synthetic_lora_gguf: b_f32 size mismatch");
            }
            b_vals = p.b_f32;
        } else {
            b_vals.resize(b_elems);
            const float std_b = 0.5f / std::sqrt(static_cast<float>(p.rank));
            for (float& v : b_vals) {
                v = rand_lora_f32(rng, std_b);
            }
        }

        StagedTensor ta{};
        ta.name  = lora_tensor_name_for(p.layer_idx, p.proj, false);
        ta.dims  = (p.proj == ProjectionKind::TokenEmbd)
                       ? std::array<uint64_t, 2>{p.rank, p.in_dim} // GGUF [ne0=rank, ne1=vocab_size] -> [vocab_size, rank]
                       : std::array<uint64_t, 2>{p.in_dim, p.rank}; // GGUF [ne0=in_dim, ne1=rank] -> [rank, in_dim]
        ta.qtype = p.qtype;
        ta.data  = encode_f32_matrix_for_gguf(p.qtype, a_vals);
        tensors.push_back(std::move(ta));

        StagedTensor tb{};
        tb.name  = lora_tensor_name_for(p.layer_idx, p.proj, true);
        tb.dims  = {p.rank, p.out_dim}; // GGUF [ne0=rank, ne1=out_dim] -> C++ row-major [out_dim, rank]
        tb.qtype = p.qtype;
        tb.data  = encode_f32_matrix_for_gguf(p.qtype, b_vals);
        tensors.push_back(std::move(tb));
    }

    uint64_t rel_cursor = 0u;
    for (auto& t : tensors) {
        const uint64_t rem = rel_cursor % kGgufAlignment;
        if (rem != 0u) {
            rel_cursor += (kGgufAlignment - rem);
        }
        t.rel_offset = rel_cursor;
        rel_cursor  += t.data.size();
    }

    GgufBinaryWriter kv;
    kv.write_kv_string("general.type", "adapter");
    kv.write_kv_string("adapter.type", "lora");
    kv.write_kv_u32("general.alignment", kGgufAlignment);
    if (!spec.architecture.empty()) {
        kv.write_kv_string("general.architecture", spec.architecture);
    }
    if (!spec.name.empty()) {
        kv.write_kv_string("general.name", spec.name);
    }
    if (spec.alpha > 0.0f) {
        kv.write_kv_f32("adapter.lora.alpha", spec.alpha);
    }

    GgufBinaryWriter file;
    file.write_le<uint32_t>(kGgufMagicLE);
    file.write_le<uint32_t>(kGgufVersion3);
    file.write_le<uint64_t>(tensors.size());
    file.write_le<uint64_t>(kv.kv_count());
    file.append_bytes(kv.bytes());

    for (const auto& t : tensors) {
        file.write_string(t.name);
        file.write_le<uint32_t>(2u);
        file.write_le<uint64_t>(t.dims[0]);
        file.write_le<uint64_t>(t.dims[1]);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.qtype));
        file.write_le<uint64_t>(t.rel_offset);
    }

    file.pad_to(kGgufAlignment);
    const size_t data_base = file.bytes().size();
    file.bytes().resize(data_base + static_cast<size_t>(rel_cursor), 0u);
    for (const auto& t : tensors) {
        std::memcpy(file.bytes().data() + data_base + t.rel_offset, t.data.data(), t.data.size());
    }

    core::RealFileSystem real_fs;
    const core::IFileSystem& io = (fs != nullptr) ? *fs : real_fs;
    return io.write_all(path, file.bytes());
}

// ---------------------------------------------------------------------------
// M8: Architecture Validation & C1: TP LoRA Weight Sharding Helpers (Zone 1)
// ---------------------------------------------------------------------------
core::Status validate_lora_adapter_arch(
    const LoraAdapterSpec& spec,
    std::string_view model_arch) {
    if (model_arch.empty() || spec.architecture.empty()) {
        return core::Status::Ok();
    }
    if (to_lower_ascii_lora(spec.architecture) != to_lower_ascii_lora(model_arch)) {
        (void)core::log_diag_error(
            "engine",
            "lora",
            "LoRA adapter architecture mismatch",
            "code=arch_mismatch adapter_id=" + spec.id +
                " adapter_arch=" + spec.architecture +
                " model_arch=" + std::string(model_arch) +
                " path=" + spec.path.string(),
            "Load a LoRA adapter trained for '" + std::string(model_arch) +
                "' or remove --lora " + spec.id + ".");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoRA adapter '" + spec.id + "' architecture '" + spec.architecture +
                "' does not match loaded model architecture '" + std::string(model_arch) +
                "' (arch_mismatch)");
    }
    return core::Status::Ok();
}

bool projection_requires_tp_shard_plan(ProjectionKind proj) noexcept {
    switch (proj) {
        case ProjectionKind::AttnO:
        case ProjectionKind::FfnDown:
        case ProjectionKind::SsmIn:
        case ProjectionKind::SsmOut:
        case ProjectionKind::MoeDown:
            return true;
        case ProjectionKind::AttnQ:
        case ProjectionKind::AttnK:
        case ProjectionKind::AttnV:
        case ProjectionKind::AttnGate:
        case ProjectionKind::FfnGate:
        case ProjectionKind::FfnUp:
        case ProjectionKind::LmHead:
        case ProjectionKind::MoeUp:
        case ProjectionKind::TokenEmbd:
            return false;
    }
    return false;
}

core::Result<LoraTensorPairShardHost> slice_lora_pair_for_rank(
    const LoraTensorPairHost& pair,
    const LoraRankShardPlan* rank_plan,
    uint32_t world_size) {
    if (pair.rank == 0u || pair.rank > kMaxLoraRank) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "slice_lora_pair_for_rank: invalid rank " + std::to_string(pair.rank));
    }
    const size_t expected_a = static_cast<size_t>(pair.rank) * pair.in_dim;
    const size_t expected_b = static_cast<size_t>(pair.out_dim) * pair.rank;
    if (pair.a_f16.size() != expected_a || pair.b_f16.size() != expected_b) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "slice_lora_pair_for_rank: host matrix buffer size mismatch at layer " +
                std::to_string(pair.layer_idx) + " (" + std::string(projection_kind_name(pair.proj)) + ")");
    }

    LoraTensorPairShardHost out{};
    out.layer_idx = pair.layer_idx;
    out.proj      = pair.proj;
    out.rank      = pair.rank;

    // TokenEmbd is always replicated across all TP ranks (full residual [T, hidden_size]).
    if (pair.proj == ProjectionKind::TokenEmbd) {
        out.in_dim  = pair.in_dim;
        out.out_dim = pair.out_dim;
        out.a_f16   = pair.a_f16;
        out.b_f16   = pair.b_f16;
        return out;
    }

    const LoraProjectionShard* sp =
        (rank_plan != nullptr) ? rank_plan->find(pair.layer_idx, pair.proj) : nullptr;
    if (sp == nullptr) {
        if (world_size > 1u && projection_requires_tp_shard_plan(pair.proj)) {
            (void)core::log_diag_error(
                "engine",
                "lora",
                "Missing TP shard descriptor for multi-GPU LoRA projection",
                "layer=" + std::to_string(pair.layer_idx) +
                    " proj=" + std::string(projection_kind_name(pair.proj)) +
                    " world_size=" + std::to_string(world_size) +
                    " has_rank_plan=" + std::string(rank_plan != nullptr ? "true" : "false"),
                "Supply runner->build_lora_tp_shard_plan() to LoraHook::init_gpu_ranks() after runner->load().");
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "slice_lora_pair_for_rank: projection '" + std::string(projection_kind_name(pair.proj)) +
                    "' at layer " + std::to_string(pair.layer_idx) +
                    " requires a TP shard plan when world_size > 1");
        }
        out.in_dim  = pair.in_dim;
        out.out_dim = pair.out_dim;
        out.a_f16   = pair.a_f16;
        out.b_f16   = pair.b_f16;
        return out;
    }

    // Slice A columns [a_col_start, a_col_start + a_col_count) for row-parallel projections.
    if (sp->a_col_sharded) {
        if (static_cast<uint64_t>(sp->a_col_start) + sp->a_col_count > pair.in_dim) {
            (void)core::log_diag_error(
                "engine",
                "lora",
                "LoRA TP A-column shard exceeds adapter input dimension",
                "layer=" + std::to_string(pair.layer_idx) +
                    " proj=" + std::string(projection_kind_name(pair.proj)) +
                    " a_col_start=" + std::to_string(sp->a_col_start) +
                    " a_col_count=" + std::to_string(sp->a_col_count) +
                    " adapter_in_dim=" + std::to_string(pair.in_dim),
                "Verify the LoRA adapter dimensions match the loaded model.");
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "slice_lora_pair_for_rank: A-column slice out of bounds at layer " +
                    std::to_string(pair.layer_idx) + " (" + std::string(projection_kind_name(pair.proj)) + ")");
        }
        out.in_dim = sp->a_col_count;
        out.a_f16.resize(static_cast<size_t>(pair.rank) * sp->a_col_count);
        if (sp->a_col_count > 0u) {
            for (uint32_t r = 0u; r < pair.rank; ++r) {
                std::memcpy(
                    out.a_f16.data() + static_cast<size_t>(r) * sp->a_col_count,
                    pair.a_f16.data() + static_cast<size_t>(r) * pair.in_dim + sp->a_col_start,
                    static_cast<size_t>(sp->a_col_count) * sizeof(uint16_t));
            }
        }
    } else {
        out.in_dim = pair.in_dim;
        out.a_f16  = pair.a_f16;
    }

    // Slice or gather B rows for column-parallel projections (contiguous or multi-span SsmIn).
    if (sp->b_row_sharded) {
        uint64_t total_rows = 0u;
        for (const auto& span : sp->b_row_spans) {
            if (static_cast<uint64_t>(span.start) + span.count > pair.out_dim) {
                (void)core::log_diag_error(
                    "engine",
                    "lora",
                    "LoRA TP B-row shard exceeds adapter output dimension",
                    "layer=" + std::to_string(pair.layer_idx) +
                        " proj=" + std::string(projection_kind_name(pair.proj)) +
                        " span_start=" + std::to_string(span.start) +
                        " span_count=" + std::to_string(span.count) +
                        " adapter_out_dim=" + std::to_string(pair.out_dim),
                    "Verify the LoRA adapter dimensions match the loaded model.");
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "slice_lora_pair_for_rank: B-row slice out of bounds at layer " +
                        std::to_string(pair.layer_idx) + " (" + std::string(projection_kind_name(pair.proj)) + ")");
            }
            total_rows += span.count;
        }
        out.out_dim = static_cast<uint32_t>(total_rows);
        out.b_f16.resize(static_cast<size_t>(total_rows) * pair.rank);
        size_t dst_row = 0u;
        for (const auto& span : sp->b_row_spans) {
            if (span.count == 0u) {
                continue;
            }
            std::memcpy(
                out.b_f16.data() + dst_row * pair.rank,
                pair.b_f16.data() + static_cast<size_t>(span.start) * pair.rank,
                static_cast<size_t>(span.count) * pair.rank * sizeof(uint16_t));
            dst_row += span.count;
        }
        out.b_is_presliced        = true;
        out.b_is_gathered         = sp->b_is_gathered || (sp->b_row_spans.size() > 1u);
        out.expected_out_row_base = (!out.b_is_gathered && sp->b_row_spans.size() == 1u)
                                        ? sp->b_row_spans[0].start
                                        : 0u;
    } else {
        out.out_dim               = pair.out_dim;
        out.b_f16                 = pair.b_f16;
        out.b_is_presliced        = false;
        out.b_is_gathered         = false;
        out.expected_out_row_base = 0u;
    }

    return out;
}

core::Result<uint32_t> resolve_lora_apply_b_row_offset(
    uint32_t pair_in_dim,
    uint32_t pair_out_dim,
    uint32_t expected_out_row_base,
    bool b_is_gathered,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t out_row_offset,
    std::string_view adapter_id,
    uint32_t layer_idx,
    ProjectionKind proj) {
    if (pair_in_dim != in_dim) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::apply_delta: input shape mismatch on adapter '" + std::string(adapter_id) +
                "' layer " + std::to_string(layer_idx) + " (" + std::string(projection_kind_name(proj)) +
                "): expected in=" + std::to_string(pair_in_dim) + ", got in=" + std::to_string(in_dim));
    }
    if (b_is_gathered) {
        if (out_row_offset != 0u || out_dim != pair_out_dim) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "LoraHook::apply_delta: gathered output shape mismatch on adapter '" + std::string(adapter_id) +
                    "' layer " + std::to_string(layer_idx) + " (" + std::string(projection_kind_name(proj)) +
                    "): expected out_row_offset=0 out=" + std::to_string(pair_out_dim) +
                    ", got out_row_offset=" + std::to_string(out_row_offset) +
                    " out=" + std::to_string(out_dim));
        }
        return uint32_t{0u};
    }
    if (out_row_offset < expected_out_row_base) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::apply_delta: out_row_offset below sharded base on adapter '" + std::string(adapter_id) +
                "' layer " + std::to_string(layer_idx) + " (" + std::string(projection_kind_name(proj)) +
                "): base=" + std::to_string(expected_out_row_base) +
                ", got out_row_offset=" + std::to_string(out_row_offset));
    }
    const uint32_t local_off = out_row_offset - expected_out_row_base;
    if (static_cast<uint64_t>(local_off) + out_dim > pair_out_dim) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::apply_delta: output shape mismatch on adapter '" + std::string(adapter_id) +
                "' layer " + std::to_string(layer_idx) + " (" + std::string(projection_kind_name(proj)) +
                "): local_off+out=" + std::to_string(static_cast<uint64_t>(local_off) + out_dim) +
                " exceeds local adapter_out=" + std::to_string(pair_out_dim));
    }
    return local_off;
}

// ---------------------------------------------------------------------------
// LoraRegistry
// ---------------------------------------------------------------------------
core::Status LoraRegistry::register_adapter(LoraAdapterWeights adapter) {
    if (adapter.spec.id.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoraRegistry: adapter id must be non-empty");
    }
    if (adapter.pairs.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoraRegistry: adapter has zero tensor pairs");
    }
    if (adapters_.find(adapter.spec.id) != adapters_.end()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraRegistry: duplicate adapter id '" + adapter.spec.id + "'");
    }
    if (adapter.spec.content_hash == 0ull) {
        adapter.spec.content_hash = compute_adapter_content_hash(adapter);
    }
    adapters_.emplace(adapter.spec.id, std::move(adapter));
    return core::Status::Ok();
}

core::Status LoraRegistry::load_from_gguf(
    const std::filesystem::path& path,
    std::string adapter_id,
    float default_scale,
    const core::IFileSystem* fs,
    std::string_view expected_model_arch) {
    auto loaded = load_lora_adapter_host(path, std::move(adapter_id), default_scale, fs);
    if (!loaded.ok()) {
        return loaded.status();
    }
    if (!expected_model_arch.empty()) {
        if (auto st = validate_lora_adapter_arch(loaded.value().spec, expected_model_arch); !st.ok()) {
            return st;
        }
    }
    return register_adapter(std::move(loaded.value()));
}

bool LoraRegistry::unregister_adapter(std::string_view adapter_id) noexcept {
    auto it = adapters_.find(std::string(adapter_id));
    if (it == adapters_.end()) {
        return false;
    }
    adapters_.erase(it);
    return true;
}

void LoraRegistry::clear() noexcept {
    adapters_.clear();
}

bool LoraRegistry::has_adapter(std::string_view adapter_id) const noexcept {
    return adapters_.find(std::string(adapter_id)) != adapters_.end();
}

const LoraAdapterWeights* LoraRegistry::find(std::string_view adapter_id) const noexcept {
    auto it = adapters_.find(std::string(adapter_id));
    return (it == adapters_.end()) ? nullptr : &it->second;
}

std::vector<std::string> LoraRegistry::list_ids() const {
    std::vector<std::string> ids;
    ids.reserve(adapters_.size());
    for (const auto& [k, v] : adapters_) {
        (void)v;
        ids.push_back(k);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

uint32_t LoraRegistry::max_rank() const noexcept {
    uint32_t m = 0u;
    for (const auto& [k, v] : adapters_) {
        (void)k;
        m = std::max(m, v.spec.max_rank);
    }
    return m;
}

core::Status LoraRegistry::validate_against_model_arch(std::string_view model_arch) const {
    if (model_arch.empty()) {
        return core::Status::Ok();
    }
    const auto ids = list_ids();
    for (const auto& id : ids) {
        if (const auto* adp = find(id); adp != nullptr) {
            if (auto st = validate_lora_adapter_arch(adp->spec, model_arch); !st.ok()) {
                return st;
            }
        }
    }
    return core::Status::Ok();
}

core::Status LoraRegistry::validate_active_adapters(std::span<const ActiveLoraRef> active) const {
    for (const auto& ref : active) {
        if (ref.adapter_id.empty()) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "LoRA adapter id must be non-empty");
        }
        if (!std::isfinite(ref.scale) || ref.scale < 0.0f || ref.scale > kMaxLoraScale) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "LoRA adapter '" + ref.adapter_id + "' has invalid scale (expected finite value in [0, 100])");
        }
        if (!has_adapter(ref.adapter_id)) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "unknown LoRA adapter id '" + ref.adapter_id + "' (register via --lora [id=]path[:scale])");
        }
    }
    return core::Status::Ok();
}

uint64_t LoraRegistry::compute_lora_fingerprint(std::span<const ActiveLoraRef> active) const noexcept {
    if (active.empty()) {
        return 0ull;
    }

    // Canonicalize: ignore non-positive / non-finite scales, combine duplicate IDs linearly, sort by adapter_id.
    std::map<std::string, double> combined;
    for (const auto& ref : active) {
        if (ref.adapter_id.empty()) {
            continue;
        }
        float s = ref.scale;
        if (ref.use_default_scale) {
            if (const auto* adp = find(ref.adapter_id); adp != nullptr) {
                s = adp->spec.default_scale;
            }
        }
        if (!std::isfinite(s) || s <= 0.0f) {
            continue;
        }
        combined[ref.adapter_id] += static_cast<double>(s);
    }
    if (combined.empty()) {
        return 0ull;
    }

    core::Sha256 h;
    h.update("VALINOR_LORA_FP_V1");
    h.update_u32_le(static_cast<uint32_t>(combined.size()));
    for (const auto& [id, scale_sum] : combined) {
        h.update_u32_le(static_cast<uint32_t>(id.size()));
        h.update(id);
        const auto* adp = find(id);
        const uint64_t content_hash = (adp != nullptr) ? adp->spec.content_hash : 0ull;
        h.update_u64_le(content_hash);
        const float sf = static_cast<float>(scale_sum);
        uint32_t sbits = 0u;
        std::memcpy(&sbits, &sf, sizeof(uint32_t));
        h.update_u32_le(sbits);
    }

    const uint64_t fp = digest_prefix_u64_le(h.finalize());
    return (fp == 0ull) ? 1ull : fp;
}

core::Result<std::vector<ActiveLoraRef>> resolve_default_lora_specs(
    const LoraRegistry& registry,
    std::span<const LoraDefaultCliSpec> default_specs) {
    std::vector<ActiveLoraRef> out;
    if (default_specs.empty()) {
        return out;
    }
    if (registry.empty()) {
        (void)core::log_diag_error(
            "server",
            "lora",
            "--lora-default specified but no LoRA adapters are registered",
            "lora_defaults=" + std::to_string(default_specs.size()) + " registered_adapters=0",
            "Load at least one adapter via --lora <[id=]path[:scale]> before passing --lora-default.");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "--lora-default requires at least one registered --lora adapter");
    }

    const auto sorted_ids = registry.list_ids();
    auto upsert = [&out](const std::string& id, float scale) {
        for (auto& existing : out) {
            if (existing.adapter_id == id) {
                existing.scale             = scale;
                existing.use_default_scale = false;
                return;
            }
        }
        out.push_back(ActiveLoraRef{id, scale, false});
    };

    for (const auto& d : default_specs) {
        if (d.is_all) {
            for (const auto& id : sorted_ids) {
                if (const auto* adp = registry.find(id); adp != nullptr) {
                    upsert(id, adp->spec.default_scale);
                }
            }
            continue;
        }
        const auto* adp = registry.find(d.id);
        if (adp == nullptr) {
            (void)core::log_diag_error(
                "server",
                "lora",
                "Unknown LoRA adapter id referenced by --lora-default",
                "adapter_id=" + d.id + " registered_adapters=" + std::to_string(registry.size()),
                "Register '" + d.id + "' via --lora " + d.id + "=<path[:scale]> or fix --lora-default.");
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "unknown LoRA adapter id '" + d.id + "' in --lora-default");
        }
        const float eff_scale = d.has_explicit_scale ? d.scale : adp->spec.default_scale;
        upsert(d.id, eff_scale);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Pure CPU Reference (FP64 Accumulation)
// ---------------------------------------------------------------------------
core::Status lora_reference_cpu(
    const LoraRegistry& registry,
    std::span<const ActiveLoraRef> active,
    uint32_t layer_idx,
    ProjectionKind proj,
    std::span<const uint16_t> input_f16,
    std::span<float> output_f32,
    std::span<uint16_t> output_f16,
    uint32_t T,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t out_row_offset) {
    if (auto st = registry.validate_active_adapters(active); !st.ok()) {
        return st;
    }
    if (active.empty() || T == 0u || out_dim == 0u) {
        return core::Status::Ok();
    }
    const size_t need_in  = static_cast<size_t>(T) * in_dim;
    const size_t need_out = static_cast<size_t>(T) * out_dim;
    if (input_f16.size() < need_in) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "lora_reference_cpu: input_f16 too small");
    }
    if (!output_f32.empty() && output_f32.size() < need_out) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "lora_reference_cpu: output_f32 too small");
    }
    if (!output_f16.empty() && output_f16.size() < need_out) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "lora_reference_cpu: output_f16 too small");
    }

    for (const auto& ref : active) {
        const auto* adapter = registry.find(ref.adapter_id);
        const auto* pair    = adapter->find(layer_idx, proj);
        if (pair == nullptr) {
            continue;
        }
        const float req_scale = ref.use_default_scale ? adapter->spec.default_scale : ref.scale;
        const double eff_scale = static_cast<double>(adapter->effective_scale(pair->rank, req_scale));
        if (eff_scale == 0.0) {
            continue;
        }
        if (pair->in_dim != in_dim || static_cast<uint64_t>(out_row_offset) + out_dim > pair->out_dim) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "lora_reference_cpu: shape mismatch for adapter '" + ref.adapter_id + "'");
        }

        std::vector<double> mid(static_cast<size_t>(T) * pair->rank, 0.0);
        for (uint32_t t = 0u; t < T; ++t) {
            const uint16_t* x_row = input_f16.data() + static_cast<size_t>(t) * in_dim;
            for (uint32_t r = 0u; r < pair->rank; ++r) {
                const uint16_t* a_row = pair->a_f16.data() + static_cast<size_t>(r) * in_dim;
                double acc = 0.0;
                for (uint32_t k = 0u; k < in_dim; ++k) {
                    acc += static_cast<double>(kernels::f16_to_f32(x_row[k])) *
                           static_cast<double>(kernels::f16_to_f32(a_row[k]));
                }
                mid[static_cast<size_t>(t) * pair->rank + r] = acc;
            }
        }

        for (uint32_t t = 0u; t < T; ++t) {
            const double* m_row = mid.data() + static_cast<size_t>(t) * pair->rank;
            for (uint32_t o = 0u; o < out_dim; ++o) {
                const uint16_t* b_row =
                    pair->b_f16.data() + static_cast<size_t>(out_row_offset + o) * pair->rank;
                double acc = 0.0;
                for (uint32_t r = 0u; r < pair->rank; ++r) {
                    acc += m_row[r] * static_cast<double>(kernels::f16_to_f32(b_row[r]));
                }
                const double delta = acc * eff_scale;
                const size_t idx   = static_cast<size_t>(t) * out_dim + o;
                if (!output_f32.empty()) {
                    output_f32[idx] = static_cast<float>(static_cast<double>(output_f32[idx]) + delta);
                }
                if (!output_f16.empty()) {
                    const double cur = static_cast<double>(kernels::f16_to_f32(output_f16[idx]));
                    output_f16[idx]  = kernels::f32_to_f16(static_cast<float>(cur + delta));
                }
            }
        }
    }

    return core::Status::Ok();
}

core::Status lora_sharded_reference_cpu(
    const LoraRegistry& registry,
    std::span<const ActiveLoraRef> active,
    const LoraRankShardPlan* rank_plan,
    uint32_t world_size,
    uint32_t layer_idx,
    ProjectionKind proj,
    std::span<const uint16_t> input_f16,
    std::span<float> output_f32,
    std::span<uint16_t> output_f16,
    uint32_t T,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t out_row_offset) {
    if (auto st = registry.validate_active_adapters(active); !st.ok()) {
        return st;
    }
    if (active.empty() || T == 0u || out_dim == 0u || in_dim == 0u) {
        return core::Status::Ok();
    }
    const size_t need_in  = static_cast<size_t>(T) * in_dim;
    const size_t need_out = static_cast<size_t>(T) * out_dim;
    if (input_f16.size() < need_in) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "lora_sharded_reference_cpu: input_f16 too small");
    }
    if (!output_f32.empty() && output_f32.size() < need_out) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "lora_sharded_reference_cpu: output_f32 too small");
    }
    if (!output_f16.empty() && output_f16.size() < need_out) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "lora_sharded_reference_cpu: output_f16 too small");
    }

    for (const auto& ref : active) {
        const auto* adapter = registry.find(ref.adapter_id);
        const auto* pair    = adapter->find(layer_idx, proj);
        if (pair == nullptr) {
            continue;
        }
        const float  req_scale = ref.use_default_scale ? adapter->spec.default_scale : ref.scale;
        const double eff_scale = static_cast<double>(adapter->effective_scale(pair->rank, req_scale));
        if (eff_scale == 0.0) {
            continue;
        }
        auto sh_res = slice_lora_pair_for_rank(*pair, rank_plan, world_size);
        if (!sh_res.ok()) {
            return sh_res.status();
        }
        const auto& sh = sh_res.value();
        if (sh.in_dim == 0u || sh.out_dim == 0u) {
            continue;
        }
        auto off_res = resolve_lora_apply_b_row_offset(
            sh.in_dim, sh.out_dim, sh.expected_out_row_base, sh.b_is_gathered,
            in_dim, out_dim, out_row_offset, ref.adapter_id, layer_idx, proj);
        if (!off_res.ok()) {
            return off_res.status();
        }
        const uint32_t local_b_off = off_res.value();

        std::vector<double> mid(static_cast<size_t>(T) * sh.rank, 0.0);
        for (uint32_t t = 0u; t < T; ++t) {
            const uint16_t* x_row = input_f16.data() + static_cast<size_t>(t) * in_dim;
            for (uint32_t r = 0u; r < sh.rank; ++r) {
                const uint16_t* a_row = sh.a_f16.data() + static_cast<size_t>(r) * in_dim;
                double acc = 0.0;
                for (uint32_t k = 0u; k < in_dim; ++k) {
                    acc += static_cast<double>(kernels::f16_to_f32(x_row[k])) *
                           static_cast<double>(kernels::f16_to_f32(a_row[k]));
                }
                mid[static_cast<size_t>(t) * sh.rank + r] = acc;
            }
        }

        for (uint32_t t = 0u; t < T; ++t) {
            const double* m_row = mid.data() + static_cast<size_t>(t) * sh.rank;
            for (uint32_t o = 0u; o < out_dim; ++o) {
                const uint16_t* b_row =
                    sh.b_f16.data() + static_cast<size_t>(local_b_off + o) * sh.rank;
                double acc = 0.0;
                for (uint32_t r = 0u; r < sh.rank; ++r) {
                    acc += m_row[r] * static_cast<double>(kernels::f16_to_f32(b_row[r]));
                }
                const double delta = acc * eff_scale;
                const size_t idx   = static_cast<size_t>(t) * out_dim + o;
                if (!output_f32.empty()) {
                    output_f32[idx] = static_cast<float>(static_cast<double>(output_f32[idx]) + delta);
                }
                if (!output_f16.empty()) {
                    const double cur = static_cast<double>(kernels::f16_to_f32(output_f16[idx]));
                    output_f16[idx]  = kernels::f32_to_f16(static_cast<float>(cur + delta));
                }
            }
        }
    }

    return core::Status::Ok();
}

core::Status lora_embedding_reference_cpu(
    const LoraRegistry& registry,
    std::span<const ActiveLoraRef> active,
    std::span<const int32_t> token_ids,
    std::span<float> residual_f32,
    uint32_t hidden_size,
    uint32_t vocab_size) {
    if (auto st = registry.validate_active_adapters(active); !st.ok()) {
        return st;
    }
    if (active.empty() || token_ids.empty() || hidden_size == 0u) {
        return core::Status::Ok();
    }
    if (vocab_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "lora_embedding_reference_cpu: vocab_size must be > 0");
    }
    const size_t T = token_ids.size();
    const size_t need_out = T * static_cast<size_t>(hidden_size);
    if (residual_f32.size() < need_out) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "lora_embedding_reference_cpu: residual_f32 too small");
    }

    for (const auto& ref : active) {
        const auto* adapter = registry.find(ref.adapter_id);
        const auto* pair    = adapter->find(0u, ProjectionKind::TokenEmbd);
        if (pair == nullptr) {
            continue;
        }
        const float req_scale = ref.use_default_scale ? adapter->spec.default_scale : ref.scale;
        const double eff_scale = static_cast<double>(adapter->effective_scale(pair->rank, req_scale));
        if (eff_scale == 0.0) {
            continue;
        }
        if (pair->in_dim != vocab_size || pair->out_dim != hidden_size) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "lora_embedding_reference_cpu: shape mismatch for adapter '" + ref.adapter_id +
                    "' (expected vocab=" + std::to_string(vocab_size) +
                    " hidden=" + std::to_string(hidden_size) +
                    ", got vocab=" + std::to_string(pair->in_dim) +
                    " hidden=" + std::to_string(pair->out_dim) + ")");
        }

        const uint32_t rank = pair->rank;
        for (size_t t = 0u; t < T; ++t) {
            const int32_t tid = token_ids[t];
            if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) {
                continue;
            }
            const uint16_t* a_row = pair->a_f16.data() + static_cast<size_t>(tid) * rank;
            for (uint32_t h = 0u; h < hidden_size; ++h) {
                const uint16_t* b_row = pair->b_f16.data() + static_cast<size_t>(h) * rank;
                double acc = 0.0;
                for (uint32_t k = 0u; k < rank; ++k) {
                    acc += static_cast<double>(kernels::f16_to_f32(b_row[k])) *
                           static_cast<double>(kernels::f16_to_f32(a_row[k]));
                }
                const size_t idx = t * static_cast<size_t>(hidden_size) + h;
                residual_f32[idx] = static_cast<float>(static_cast<double>(residual_f32[idx]) + acc * eff_scale);
            }
        }
    }
    return core::Status::Ok();
}
const LoraTensorPairGpu* LoraAdapterGpu::find(uint32_t layer_idx, ProjectionKind proj) const noexcept {
    auto it = pairs.find(LoraKey{layer_idx, proj});
    return (it == pairs.end()) ? nullptr : &it->second;
}

core::Status LoraHook::upload_adapter_to_rank(
    RankGpuState& rs,
    const LoraAdapterWeights& host,
    const LoraRankShardPlan* rank_plan,
    uint32_t world_size) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint64_t total_bytes = 0u;
    struct SlicePlan {
        LoraKey                 key{};
        uint64_t                a_off = 0u;
        uint64_t                b_off = 0u;
        LoraTensorPairShardHost sharded{};
    };
    std::vector<SlicePlan> plan;
    plan.reserve(host.pairs.size());
    uint32_t needed_ffn_up_out = 0u;

    for (const auto& [key, p] : host.pairs) {
        auto sh_res = slice_lora_pair_for_rank(p, rank_plan, world_size);
        if (!sh_res.ok()) {
            return sh_res.status();
        }
        auto sh = std::move(sh_res.value());
        if ((key.proj == ProjectionKind::FfnGate || key.proj == ProjectionKind::FfnUp) && sh.out_dim > 0u) {
            needed_ffn_up_out = std::max(needed_ffn_up_out, sh.out_dim);
        }
        SlicePlan sp{};
        sp.key     = key;
        sp.a_off   = total_bytes;
        total_bytes += align_up_256(static_cast<uint64_t>(sh.a_f16.size()) * sizeof(uint16_t));
        sp.b_off   = total_bytes;
        total_bytes += align_up_256(static_cast<uint64_t>(sh.b_f16.size()) * sizeof(uint16_t));
        sp.sharded = std::move(sh);
        plan.push_back(std::move(sp));
    }

    if (needed_ffn_up_out > rs.ffn_up_scratch_max_out && max_T_ > 0u) {
        const size_t ffn_up_bytes = std::max<size_t>(
            static_cast<size_t>(max_T_) * needed_ffn_up_out * sizeof(uint16_t), 256u);
        auto fbuf = runtime::HipDeviceBuffer::allocate(ffn_up_bytes, rs.device_id);
        if (!fbuf.ok()) {
            return fbuf.status();
        }
        rs.ffn_up_scratch_f16     = std::move(fbuf.value());
        rs.ffn_up_scratch_max_out = needed_ffn_up_out;
    }

    auto buf_res = runtime::HipDeviceBuffer::allocate(
        std::max<size_t>(static_cast<size_t>(total_bytes), 256u), rs.device_id);
    if (!buf_res.ok()) {
        return buf_res.status();
    }

    LoraAdapterGpu gpu{};
    gpu.spec        = host.spec;
    gpu.device_id   = rs.device_id;
    gpu.weight_slab = std::move(buf_res.value());

    uint8_t* base = gpu.weight_slab.as<uint8_t>();
    for (const auto& sp : plan) {
        const auto& sh = sp.sharded;
        const size_t a_bytes = sh.a_f16.size() * sizeof(uint16_t);
        const size_t b_bytes = sh.b_f16.size() * sizeof(uint16_t);
        if (a_bytes > 0u) {
            if (auto st = gpu.weight_slab.copy_from_host(sh.a_f16.data(), a_bytes, static_cast<size_t>(sp.a_off)); !st.ok()) {
                return st;
            }
        }
        if (b_bytes > 0u) {
            if (auto st = gpu.weight_slab.copy_from_host(sh.b_f16.data(), b_bytes, static_cast<size_t>(sp.b_off)); !st.ok()) {
                return st;
            }
        }
        LoraTensorPairGpu gp{};
        gp.in_dim                = sh.in_dim;
        gp.out_dim               = sh.out_dim;
        gp.rank                  = sh.rank;
        gp.a_f16_dev             = (a_bytes > 0u) ? (base + sp.a_off) : nullptr;
        gp.b_f16_dev             = (b_bytes > 0u) ? (base + sp.b_off) : nullptr;
        gp.expected_out_row_base = sh.expected_out_row_base;
        gp.b_is_presliced        = sh.b_is_presliced;
        gp.b_is_gathered         = sh.b_is_gathered;
        gpu.pairs.emplace(sp.key, gp);
    }

    rs.adapters[host.spec.id] = std::move(gpu);
    return core::Status::Ok();
#else
    (void)rs;
    (void)host;
    (void)rank_plan;
    (void)world_size;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "LoraHook GPU upload requires HIP");
#endif
}

core::Status LoraHook::init_gpu_ranks(
    std::span<const int> rank_device_ids,
    uint32_t max_T,
    uint32_t max_rank_override,
    const LoraTpShardPlan* shard_plan) {
    if (rank_device_ids.empty() || max_T == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoraHook::init_gpu_ranks: invalid rank list or max_T");
    }
    const uint32_t ws = static_cast<uint32_t>(rank_device_ids.size());
    if (shard_plan != nullptr && shard_plan->world_size() != ws) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::init_gpu_ranks: shard_plan world_size (" + std::to_string(shard_plan->world_size()) +
                ") does not match rank_device_ids size (" + std::to_string(ws) + ")");
    }
    const uint32_t eff_max_rank = std::max<uint32_t>(
        std::max<uint32_t>(registry_.max_rank(), max_rank_override), 16u);
    if (eff_max_rank > kMaxLoraRank) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::init_gpu_ranks: max_rank exceeds kMaxLoraRank (256)");
    }

    // Fail-fast TP shard validation across all registered adapters on every rank BEFORE GPU allocation.
    const auto ids = registry_.list_ids();
    for (uint32_t r = 0u; r < ws; ++r) {
        const LoraRankShardPlan* rp = (shard_plan != nullptr) ? &shard_plan->ranks[r] : nullptr;
        for (const auto& id : ids) {
            const auto* host = registry_.find(id);
            if (host == nullptr) {
                continue;
            }
            for (const auto& [key, p] : host->pairs) {
                (void)key;
                if (auto st = slice_lora_pair_for_rank(p, rp, ws); !st.ok()) {
                    return st.status();
                }
            }
        }
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    std::vector<RankGpuState> new_ranks;
    new_ranks.resize(rank_device_ids.size());
    const size_t scratch_bytes =
        std::max<size_t>(static_cast<size_t>(max_T) * eff_max_rank * sizeof(float), 256u);

    const uint32_t prev_max_T = max_T_;
    max_T_                    = max_T;
    for (size_t r = 0u; r < rank_device_ids.size(); ++r) {
        auto& rs     = new_ranks[r];
        rs.device_id = rank_device_ids[r];
        auto sbuf    = runtime::HipDeviceBuffer::allocate(scratch_bytes, rs.device_id);
        if (!sbuf.ok()) {
            max_T_ = prev_max_T;
            return sbuf.status();
        }
        rs.scratch_f32 = std::move(sbuf.value());

        const LoraRankShardPlan* rp = (shard_plan != nullptr) ? &shard_plan->ranks[r] : nullptr;
        for (const auto& id : ids) {
            const auto* host = registry_.find(id);
            if (host == nullptr) {
                continue;
            }
            if (auto st = upload_adapter_to_rank(rs, *host, rp, ws); !st.ok()) {
                max_T_ = prev_max_T;
                return st;
            }
        }
    }

    rank_states_ = std::move(new_ranks);
    if (shard_plan != nullptr) {
        shard_plan_ = *shard_plan;
    } else {
        shard_plan_.reset();
    }
    max_T_    = max_T;
    max_rank_ = eff_max_rank;
    return core::Status::Ok();
#else
    (void)eff_max_rank;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "LoraHook::init_gpu_ranks requires HIP");
#endif
}

core::Status LoraHook::upload_adapter_to_gpu(std::string_view adapter_id) {
    const auto* host = registry_.find(adapter_id);
    if (host == nullptr) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "LoraHook::upload_adapter_to_gpu: unknown adapter '" + std::string(adapter_id) + "'");
    }
    if (rank_states_.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::upload_adapter_to_gpu: GPU ranks not initialized");
    }
    if (host->spec.max_rank > max_rank_) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::upload_adapter_to_gpu: adapter max_rank exceeds pre-allocated scratch max_rank");
    }
    const uint32_t ws = static_cast<uint32_t>(rank_states_.size());
    for (uint32_t r = 0u; r < ws; ++r) {
        const LoraRankShardPlan* rp =
            (shard_plan_.has_value() && r < shard_plan_->ranks.size()) ? &shard_plan_->ranks[r] : nullptr;
        if (auto st = upload_adapter_to_rank(rank_states_[r], *host, rp, ws); !st.ok()) {
            return st;
        }
    }
    return core::Status::Ok();
}

bool LoraHook::has_active_pair(uint32_t layer_idx, ProjectionKind proj) const noexcept {
    if (resolved_active_.empty()) {
        return false;
    }
    for (const auto& act : resolved_active_) {
        if (act.scale <= 0.0f) {
            continue;
        }
        const auto* host = registry_.find(act.adapter_id);
        if (host != nullptr && host->find(layer_idx, proj) != nullptr) {
            return true;
        }
    }
    return false;
}

void* LoraHook::ffn_up_scratch_f16(
    uint32_t rank,
    uint32_t T,
    uint32_t ffn_local_size) const noexcept {
    if (rank >= rank_states_.size() || T == 0u || T > max_T_ || ffn_local_size == 0u) {
        return nullptr;
    }
    const auto& rs = rank_states_[rank];
    if (!rs.ffn_up_scratch_f16.valid()) {
        return nullptr;
    }
    const uint64_t need_bytes = static_cast<uint64_t>(T) * ffn_local_size * sizeof(uint16_t);
    if (need_bytes > rs.ffn_up_scratch_f16.size_bytes()) {
        return nullptr;
    }
    return rs.ffn_up_scratch_f16.data();
}

core::Status LoraHook::set_active_adapters(std::span<const ActiveLoraRef> active) {
    if (active.empty()) {
        clear_active_adapters();
        return core::Status::Ok();
    }
    if (auto st = registry_.validate_active_adapters(active); !st.ok()) {
        return st;
    }
    active_refs_.clear();
    active_refs_.reserve(active.size());
    resolved_active_.clear();
    resolved_active_.reserve(active.size());
    for (const auto& ref : active) {
        float eff_scale = ref.scale;
        if (ref.use_default_scale) {
            if (const auto* adp = registry_.find(ref.adapter_id); adp != nullptr) {
                eff_scale = adp->spec.default_scale;
            }
        }
        active_refs_.push_back(ActiveLoraRef{ref.adapter_id, eff_scale, false});
        resolved_active_.push_back(ResolvedActiveEntry{ref.adapter_id, eff_scale});
    }
    return core::Status::Ok();
}

void LoraHook::clear_active_adapters() noexcept {
    active_refs_.clear();
    resolved_active_.clear();
}

core::Status LoraHook::apply_delta(
    const runtime::HipStream& stream,
    uint32_t rank,
    uint32_t layer_idx,
    ProjectionKind proj,
    const void* input_f16,
    void* output_buf,
    bool output_is_f32,
    uint32_t T,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t out_row_offset) {
    // Immediate zero-cost no-op when no active adapters are bound.
    if (resolved_active_.empty() || T == 0u || out_dim == 0u || in_dim == 0u) {
        return core::Status::Ok();
    }
    if (input_f16 == nullptr || output_buf == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoraHook::apply_delta: null input/output buffer");
    }
    if (rank >= rank_states_.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "LoraHook::apply_delta: rank out of range or GPU uninitialized");
    }
    if (T > max_T_) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::apply_delta: T (" + std::to_string(T) + ") exceeds pre-allocated scratch max_T (" +
                std::to_string(max_T_) + ")");
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    auto& rs = rank_states_[rank];
    float* mid_scratch = rs.scratch_f32.as<float>();

    for (const auto& act : resolved_active_) {
        auto it = rs.adapters.find(act.adapter_id);
        if (it == rs.adapters.end()) {
            return core::Status::Error(
                core::ErrorCode::NotFound,
                "LoraHook::apply_delta: adapter '" + act.adapter_id + "' not uploaded to rank " + std::to_string(rank));
        }
        const auto& gpu_adp = it->second;
        const auto* pair    = gpu_adp.find(layer_idx, proj);
        if (pair == nullptr) {
            continue;
        }
        const float alpha_eff = (gpu_adp.spec.alpha > 0.0f) ? gpu_adp.spec.alpha : static_cast<float>(pair->rank);
        const float eff_scale = act.scale * (alpha_eff / static_cast<float>(pair->rank));
        if (eff_scale == 0.0f) {
            continue;
        }
        if (pair->in_dim == 0u || pair->out_dim == 0u) {
            continue;
        }
        auto off_res = resolve_lora_apply_b_row_offset(
            pair->in_dim, pair->out_dim, pair->expected_out_row_base, pair->b_is_gathered,
            in_dim, out_dim, out_row_offset, act.adapter_id, layer_idx, proj);
        if (!off_res.ok()) {
            return off_res.status();
        }
        const uint32_t local_b_off = off_res.value();
        if (pair->rank > max_rank_) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "LoraHook::apply_delta: adapter rank exceeds scratch max_rank");
        }

        LoraProjAParams pa{};
        pa.input_f16 = input_f16;
        pa.a_f16     = pair->a_f16_dev;
        pa.mid_f32   = mid_scratch;
        pa.T         = T;
        pa.in_dim    = in_dim;
        pa.rank      = pair->rank;
        if (auto st = detail::hip_launch_lora_proj_a(stream, pa); !st.ok()) {
            return st;
        }

        LoraProjBAddParams pb{};
        pb.mid_f32        = mid_scratch;
        pb.b_f16          = pair->b_f16_dev;
        pb.output_buf     = output_buf;
        pb.output_is_f32  = output_is_f32;
        pb.T              = T;
        pb.rank           = pair->rank;
        pb.out_dim        = out_dim;
        pb.out_row_offset = local_b_off;
        pb.eff_scale      = eff_scale;
        if (auto st = detail::hip_launch_lora_proj_b_add(stream, pb); !st.ok()) {
            return st;
        }
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)layer_idx;
    (void)proj;
    (void)output_is_f32;
    (void)in_dim;
    (void)out_row_offset;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "LoraHook::apply_delta requires HIP");
#endif
}

core::Status LoraHook::apply_embedding_delta(
    const runtime::HipStream& stream,
    const int32_t* token_ids_dev,
    uint32_t T,
    float* residual_f32_dev,
    uint32_t hidden_size,
    uint32_t vocab_size) {
    // Immediate zero-cost no-op when no active adapters are bound.
    if (resolved_active_.empty() || T == 0u || hidden_size == 0u) {
        return core::Status::Ok();
    }
    if (token_ids_dev == nullptr || residual_f32_dev == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::apply_embedding_delta: null token_ids or residual buffer");
    }
    if (vocab_size == 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::apply_embedding_delta: vocab_size must be > 0");
    }
    if (rank_states_.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::apply_embedding_delta: GPU ranks uninitialized");
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    RankGpuState* rs = nullptr;
    const int dev_id = stream.device_id();
    if (dev_id < 0) {
        rs = &rank_states_[0];
    } else {
        for (auto& cand : rank_states_) {
            if (cand.device_id == dev_id) {
                rs = &cand;
                break;
            }
        }
    }
    if (rs == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "LoraHook::apply_embedding_delta: no initialized LoRA rank state for device " +
                std::to_string(dev_id));
    }

    for (const auto& act : resolved_active_) {
        auto it = rs->adapters.find(act.adapter_id);
        if (it == rs->adapters.end()) {
            return core::Status::Error(
                core::ErrorCode::NotFound,
                "LoraHook::apply_embedding_delta: adapter '" + act.adapter_id +
                    "' not uploaded to device " + std::to_string(rs->device_id));
        }
        const auto& gpu_adp = it->second;
        const auto* pair    = gpu_adp.find(0u, ProjectionKind::TokenEmbd);
        if (pair == nullptr) {
            continue;
        }
        const float alpha_eff = (gpu_adp.spec.alpha > 0.0f) ? gpu_adp.spec.alpha : static_cast<float>(pair->rank);
        const float eff_scale = act.scale * (alpha_eff / static_cast<float>(pair->rank));
        if (eff_scale == 0.0f) {
            continue;
        }
        if (pair->in_dim != vocab_size || pair->out_dim != hidden_size) {
            (void)core::log_diag_error(
                "engine",
                "lora",
                "TokenEmbd LoRA shape mismatch against loaded model",
                "adapter_id=" + act.adapter_id +
                    " expected_vocab=" + std::to_string(vocab_size) +
                    " expected_hidden=" + std::to_string(hidden_size) +
                    " adapter_vocab=" + std::to_string(pair->in_dim) +
                    " adapter_hidden=" + std::to_string(pair->out_dim),
                "Verify the LoRA adapter was trained for this model's vocabulary size and hidden dimension.");
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "LoraHook::apply_embedding_delta: shape mismatch on adapter '" + act.adapter_id + "'");
        }
        if (pair->rank > kMaxLoraRank) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "LoraHook::apply_embedding_delta: adapter rank exceeds kMaxLoraRank");
        }

        LoraEmbedAddParams ep{};
        ep.token_ids    = token_ids_dev;
        ep.a_f16        = pair->a_f16_dev;
        ep.b_f16        = pair->b_f16_dev;
        ep.residual_f32 = residual_f32_dev;
        ep.T            = T;
        ep.rank         = pair->rank;
        ep.hidden_size  = hidden_size;
        ep.vocab_size   = vocab_size;
        ep.eff_scale    = eff_scale;
        if (auto st = detail::hip_launch_lora_embed_add_f32(stream, ep); !st.ok()) {
            return st;
        }
    }
    return core::Status::Ok();
#else
    (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "LoraHook::apply_embedding_delta requires HIP");
#endif
}

core::Status LoraHook::apply_embedding_delta_host(
    std::span<const int32_t> token_ids,
    std::span<float> residual_f32,
    uint32_t hidden_size,
    uint32_t vocab_size) {
    if (resolved_active_.empty() || token_ids.empty() || hidden_size == 0u) {
        return core::Status::Ok();
    }
    return lora_embedding_reference_cpu(registry_, active_refs_, token_ids, residual_f32, hidden_size, vocab_size);
}

} // namespace valinor::engine::hooks
