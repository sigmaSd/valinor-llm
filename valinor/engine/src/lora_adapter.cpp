#include "valinor/engine/lora_adapter.hpp"

#include "kernels/lora_kernels.hpp"
#include "valinor/core/sha256.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace valinor::engine {

namespace {

core::Status bad(core::ErrorCode code, std::string msg) {
    return core::Status::Error(code, "LoRA: " + std::move(msg));
}

core::Result<std::vector<float>> read_floats(
    const core::GgufFile& file, const core::IFileSystem& io, const core::GgufTensorInfo& t) {
    const size_t n   = static_cast<size_t>(t.dims[0] * t.dims[1]);
    auto         raw = io.read_range(file.path, t.file_offset, static_cast<size_t>(t.byte_size));
    if (!raw.ok()) {
        return raw.status();
    }
    const auto& bytes = raw.value();
    const bool  f32   = t.quant_type == core::GgufQuantType::F32;
    if (!f32 && t.quant_type != core::GgufQuantType::F16 && t.quant_type != core::GgufQuantType::BF16) {
        return bad(core::ErrorCode::UnsupportedFormat, "tensor '" + t.name + "' must be F32, F16 or BF16");
    }
    if (t.dims[2] != 1u || t.dims[3] != 1u || bytes.size() < n * (f32 ? 4u : 2u)) {
        return bad(core::ErrorCode::CorruptFormat, "tensor '" + t.name + "' has an unexpected size");
    }
    std::vector<float> out(n);
    if (f32) {
        std::memcpy(out.data(), bytes.data(), n * sizeof(float));
        return out;
    }
    const bool f16 = t.quant_type == core::GgufQuantType::F16;
    for (size_t i = 0u; i < n; ++i) {
        uint16_t v = 0u;
        std::memcpy(&v, bytes.data() + i * 2u, 2u);
        out[i] = f16 ? kernels::f16_to_f32(v) : kernels::bf16_to_f32(v);
    }
    return out;
}

// "blk.<N>.<rest>" -> N, only for the given rest.
std::optional<uint32_t> layer_of(std::string_view name, std::string_view rest) {
    constexpr std::string_view kBlk = "blk.";
    if (name.substr(0u, kBlk.size()) != kBlk) {
        return std::nullopt;
    }
    uint32_t n = 0u;
    size_t   i = kBlk.size();
    const size_t first = i;
    for (; i < name.size() && name[i] >= '0' && name[i] <= '9' && i < first + 6u; ++i) {
        n = n * 10u + static_cast<uint32_t>(name[i] - '0');
    }
    if (i == first || name.substr(i) != rest) {
        return std::nullopt;
    }
    return n;
}

} // namespace

core::Result<std::unique_ptr<LoraAdapter>> LoraAdapter::load(
    const std::filesystem::path& path,
    float user_scale,
    const LoraModelDims& dims,
    int device_id,
    const core::IFileSystem& io) {
    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.validate_tensor_bounds = true;
    auto file_res = core::read_gguf_file(path, opts, &io);
    if (!file_res.ok()) {
        return file_res.status();
    }
    const auto& file = file_res.value();

    auto kv_is = [&](const char* key, std::string_view want) {
        const auto* v = file.find_kv(key);
        const auto  s = v != nullptr ? v->as_string() : std::nullopt;
        return s.has_value() && *s == want;
    };
    if (!kv_is("general.type", "adapter") || !kv_is("adapter.type", "lora")) {
        return bad(core::ErrorCode::UnsupportedFormat, "not a LoRA GGUF: " + path.string());
    }
    float alpha = 0.0f;
    if (const auto* v = file.find_kv("adapter.lora_alpha")) {
        alpha = static_cast<float>(v->as_double().value_or(0.0));
    }
    if (!std::isfinite(alpha) || !std::isfinite(user_scale)) {
        return bad(core::ErrorCode::InvalidArgument, "the scale must be a finite number");
    }

    struct Pair {
        const core::GgufTensorInfo* a = nullptr;
        const core::GgufTensorInfo* b = nullptr;
    };
    std::map<std::string, Pair> pairs;
    for (const auto& t : file.tensors) {
        constexpr std::string_view kA = ".lora_a";
        constexpr std::string_view kB = ".lora_b";
        const std::string_view     n  = t.name;
        const bool is_a = n.size() > kA.size() && n.substr(n.size() - kA.size()) == kA;
        const bool is_b = n.size() > kB.size() && n.substr(n.size() - kB.size()) == kB;
        if (!is_a && !is_b) {
            return bad(core::ErrorCode::UnsupportedFormat, "tensor '" + t.name + "' is not supported");
        }
        auto& p = pairs[std::string(n.substr(0u, n.size() - kA.size()))];
        (is_a ? p.a : p.b) = &t;
    }
    if (pairs.empty()) {
        return bad(core::ErrorCode::CorruptFormat, "no tensors in " + path.string());
    }

    auto out = std::make_unique<LoraAdapter>();
    out->attn_out_.resize(dims.n_layers);
    out->ffn_down_.resize(dims.n_layers);

    struct Pending {
        Site*  site  = nullptr;
        size_t a_off = 0u;
        size_t b_off = 0u;
    };
    std::vector<float>   host; // every matrix, each starting on 256 bytes
    std::vector<Pending> pending;
    auto append = [&](const std::vector<float>& m) {
        const size_t off = host.size();
        host.insert(host.end(), m.begin(), m.end());
        host.resize((host.size() + 63u) & ~static_cast<size_t>(63u), 0.0f);
        return off;
    };

    for (const auto& [name, p] : pairs) {
        if (p.a == nullptr || p.b == nullptr) {
            return bad(core::ErrorCode::CorruptFormat, "'" + name + "' lacks one of its two matrices");
        }
        const bool embd    = name == "token_embd.weight";
        Site*      site    = nullptr;
        uint32_t   want_in = 0u;
        if (embd) {
            site    = &out->token_embd_;
            want_in = dims.vocab_size;
        } else if (const auto l = layer_of(name, ".attn_output.weight"); l.has_value() && *l < dims.n_layers) {
            site    = &out->attn_out_[*l];
            want_in = dims.attn_out_in;
        } else if (const auto d = layer_of(name, ".ffn_down.weight"); d.has_value() && *d < dims.n_layers) {
            site    = &out->ffn_down_[*d];
            want_in = dims.ffn_size;
        } else {
            return bad(
                core::ErrorCode::UnsupportedFormat,
                "changes to '" + name + "' are not supported (only attn_output, ffn_down and token_embd are)");
        }
        // The word table's A is [rank, vocab] in GGUF order, the others' [in, rank].
        const uint64_t in   = embd ? p.a->dims[1] : p.a->dims[0];
        const uint64_t rank = embd ? p.a->dims[0] : p.a->dims[1];
        if (in != want_in || p.b->dims[1] != dims.hidden_size || p.b->dims[0] != rank) {
            return bad(core::ErrorCode::InvalidArgument, "'" + name + "' does not fit this model (another base model?)");
        }
        if (rank == 0u || rank > kMaxRank) {
            return bad(core::ErrorCode::UnsupportedFormat, "'" + name + "' has rank " + std::to_string(rank) + ", over 64");
        }
        auto a = read_floats(file, io, *p.a);
        if (!a.ok()) {
            return a.status();
        }
        auto b = read_floats(file, io, *p.b);
        if (!b.ok()) {
            return b.status();
        }
        site->in_dim  = want_in;
        site->out_dim = dims.hidden_size;
        site->rank    = static_cast<uint32_t>(rank);
        site->scale   = (alpha != 0.0f) ? user_scale * alpha / static_cast<float>(rank) : user_scale;
        const size_t a_off = append(a.value());
        const size_t b_off = append(b.value());
        pending.push_back(Pending{site, a_off, b_off});
    }

    auto buf = runtime::HipDeviceBuffer::allocate(host.size() * sizeof(float), device_id);
    if (!buf.ok()) {
        return buf.status();
    }
    out->slab_ = std::move(buf.value());
    if (auto st = out->slab_.copy_from_host(host.data(), host.size() * sizeof(float)); !st.ok()) {
        return st;
    }
    core::Sha256 h;
    h.update(host.data(), host.size() * sizeof(float));
    for (const auto& p : pending) {
        p.site->a = out->slab_.as<float>() + p.a_off;
        p.site->b = out->slab_.as<float>() + p.b_off;
        h.update(&p.site->scale, sizeof(float));
    }
    for (const auto& [name, p] : pairs) {
        (void)p;
        h.update(std::string_view(name));
    }
    const std::string hex = h.hex();
    out->content_hash_    = std::stoull(hex.substr(0u, 16u), nullptr, 16);
    out->n_sites_         = pending.size();
    return out;
}

core::Status LoraAdapter::apply_delta(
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
    const std::vector<Site>* sites = proj == ProjectionKind::AttnO     ? &attn_out_
                                     : proj == ProjectionKind::FfnDown ? &ffn_down_
                                                                       : nullptr;
    if (sites == nullptr || T == 0u) {
        return core::Status::Ok(); // load() refused a file that changes anything else
    }
    if (layer_idx >= sites->size()) {
        return bad(core::ErrorCode::InvalidArgument, "layer out of range");
    }
    const Site& s = (*sites)[layer_idx];
    if (!s.valid()) {
        return core::Status::Ok();
    }
    if (rank != 0u || out_row_offset != 0u || !output_is_f32 || input_f16 == nullptr || output_buf == nullptr ||
        in_dim != s.in_dim || out_dim != s.out_dim) {
        return bad(core::ErrorCode::InvalidArgument, "unexpected buffers for layer " + std::to_string(layer_idx));
    }
    return kernels::detail::hip_launch_lora_delta(
        stream, static_cast<const uint16_t*>(input_f16), s.a, s.b, static_cast<float*>(output_buf),
        T, in_dim, out_dim, s.rank, s.scale);
}

core::Status LoraAdapter::apply_embedding_delta(
    const runtime::HipStream& stream,
    const int32_t* token_ids_dev,
    float* out_f32,
    uint32_t T,
    uint32_t hidden_size) {
    const Site& s = token_embd_;
    if (!s.valid() || T == 0u) {
        return core::Status::Ok();
    }
    if (token_ids_dev == nullptr || out_f32 == nullptr || hidden_size != s.out_dim) {
        return bad(core::ErrorCode::InvalidArgument, "unexpected buffers for the word table");
    }
    return kernels::detail::hip_launch_lora_embedding(
        stream, token_ids_dev, s.a, s.b, out_f32, T, s.in_dim, hidden_size, s.rank, s.scale);
}

} // namespace valinor::engine
