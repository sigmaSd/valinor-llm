#include "valinor/engine/spec/dflash2_drafter.hpp"

#include "spec/dflash2_kernels_internal.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>

namespace valinor::engine::spec {

namespace {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
constexpr uint32_t kDFlashGraphTag         = 7701u;
constexpr uint32_t kDFlashIngestGraphTag   = 7702u;
constexpr uint32_t kDFlashTpDraftGraphTag  = 7703u;
constexpr uint32_t kDFlashTpIngestGraphTag = 7704u;
#endif
constexpr uint32_t kMaxIngestTokens = 512u;

uint32_t dflash_wmma_fa2_splits_for_heads(const DFlash2Spec& sp, uint32_t local_n_head_q) noexcept {
    if (sp.block_size < 8u || sp.block_size > 16u || sp.sliding_window < 256u ||
        (sp.head_dim != 64u && sp.head_dim != 128u) || local_n_head_q == 0u) {
        return 0u;
    }
    const uint32_t gqa_groups =
        (local_n_head_q >= 4u && (local_n_head_q % 4u) == 0u) ? (local_n_head_q / 4u) : local_n_head_q;
    const uint32_t desired = (168u + gqa_groups - 1u) / gqa_groups;
    return std::clamp<uint32_t>(desired, 1u, 16u);
}

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
uint32_t dflash_wmma_fa2_splits(const DFlash2Spec& sp) noexcept {
    return dflash_wmma_fa2_splits_for_heads(sp, sp.n_head_q);
}
#endif

bool is_dflash_col_slice_block_aligned(
    kernels::QuantId quant,
    uint32_t col_start,
    uint32_t col_count) noexcept {
    const uint32_t bs = kernels::gguf_quant_block_size(quant);
    if (bs == 0u) {
        return false;
    }
    return (col_start % bs == 0u) && (col_count % bs == 0u);
}

kernels::QuantId effective_dflash_col_slice_quant(
    kernels::QuantId quant,
    uint32_t col_start,
    uint32_t col_count) noexcept {
    if (is_dflash_col_slice_block_aligned(quant, col_start, col_count)) {
        return quant;
    }
    return kernels::QuantId::F16;
}

inline uint64_t align_up_256_u64(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~255ull;
}

bool ends_with_sv(std::string_view str, std::string_view suffix) noexcept {
    return str.size() >= suffix.size() &&
           str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::optional<int32_t> find_int_by_suffix(
    const core::GgufShardedModel& gguf,
    std::string_view suffix) noexcept {
    if (gguf.shards.empty()) {
        return std::nullopt;
    }
    for (const auto& [k, v] : gguf.shards[0].kv) {
        if (ends_with_sv(k, suffix)) {
            if (auto u = v.as_uint(); u.has_value()) {
                return static_cast<int32_t>(*u);
            }
            if (auto i = v.as_int(); i.has_value()) {
                return static_cast<int32_t>(*i);
            }
        }
    }
    return std::nullopt;
}

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP

core::Status read_gguf_tensor_raw(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    const core::GgufTensorInfo& info,
    std::vector<uint8_t>& out_buf) {
    if (info.shard_index >= gguf.shards.size()) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "DFlash2: shard_index out of range for " + info.name);
    }
    auto res = io.read_range(
        gguf.shards[info.shard_index].path,
        info.file_offset,
        static_cast<size_t>(info.byte_size));
    if (!res.ok()) {
        return res.status();
    }
    out_buf = std::move(res.value());
    if (out_buf.size() < info.byte_size) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "DFlash2: short read for tensor " + info.name);
    }
    return core::Status::Ok();
}

// Loads a selector codebook [V, R] into out_bytes as BF16 or F16 (dequantizing quantized codebooks to BF16).
core::Status load_selector_codebook_bytes(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    const core::GgufTensorInfo& info,
    bool force_bf16,
    bool& out_is_bf16,
    std::vector<uint8_t>& out_bytes,
    std::vector<uint8_t>& raw_buf) {
    if (auto st = read_gguf_tensor_raw(gguf, io, info, raw_buf); !st.ok()) {
        return st;
    }
    if (!force_bf16 &&
        (info.quant_type == core::GgufQuantType::BF16 || info.quant_type == core::GgufQuantType::F16)) {
        out_is_bf16 = (info.quant_type == core::GgufQuantType::BF16);
        out_bytes   = std::move(raw_buf);
        return core::Status::Ok();
    }
    if (info.n_dims < 2u || info.dims[0] == 0u || info.dims[1] == 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "DFlash2: invalid selector codebook dimensions on " + info.name);
    }
    const kernels::QuantId qid = kernels::quant_id_from_gguf(info.quant_type);
    if (!kernels::is_valid_quant_id(qid)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "DFlash2: unsupported selector codebook quant type on " + info.name);
    }
    const uint32_t cols      = static_cast<uint32_t>(info.dims[0]);
    const uint32_t rows      = static_cast<uint32_t>(info.dims[1]);
    const uint32_t bs        = kernels::gguf_quant_block_size(qid);
    const uint32_t bb        = kernels::gguf_quant_block_bytes(qid);
    if (bs == 0u || (cols % bs) != 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "DFlash2: selector codebook inner dim not divisible by quant block size on " + info.name);
    }
    const size_t row_raw_bytes = static_cast<size_t>(cols / bs) * bb;
    if (raw_buf.size() < static_cast<size_t>(rows) * row_raw_bytes) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "DFlash2: truncated selector codebook buffer on " + info.name);
    }
    out_is_bf16 = true;
    out_bytes.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(uint16_t));
    auto* dst_bf16 = reinterpret_cast<uint16_t*>(out_bytes.data());
    std::vector<float> row_f32(cols);
    for (uint32_t r = 0u; r < rows; ++r) {
        const auto src_row = std::span<const uint8_t>(
            raw_buf.data() + static_cast<size_t>(r) * row_raw_bytes, row_raw_bytes);
        if (auto st = kernels::dequantize_gguf_row_f32(qid, src_row, cols, row_f32); !st.ok()) {
            return st;
        }
        uint16_t* dst_row = dst_bf16 + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            dst_row[c] = kernels::f32_to_bf16(row_f32[c]);
        }
    }
    return core::Status::Ok();
}

core::Status load_norm_into_host_slab(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    std::string_view tensor_name,
    uint32_t expected_len,
    uint8_t* dst_slab_ptr,
    std::vector<uint8_t>& raw_buf) {
    const auto* info = gguf.find_tensor(tensor_name);
    if (info == nullptr) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "DFlash2: missing norm tensor " + std::string(tensor_name));
    }
    uint64_t total_elems = 1u;
    for (uint32_t d = 0u; d < info->n_dims; ++d) {
        total_elems *= info->dims[d];
    }
    if (total_elems != expected_len) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "DFlash2: element count mismatch on " + std::string(tensor_name));
    }
    if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw_buf); !st.ok()) {
        return st;
    }

    auto* dst_f32 = reinterpret_cast<float*>(dst_slab_ptr);
    if (info->quant_type == core::GgufQuantType::F32) {
        std::memcpy(dst_f32, raw_buf.data(), static_cast<size_t>(expected_len) * sizeof(float));
    } else if (info->quant_type == core::GgufQuantType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_buf.data());
        for (uint32_t i = 0u; i < expected_len; ++i) {
            dst_f32[i] = kernels::f16_to_f32(src[i]);
        }
    } else if (info->quant_type == core::GgufQuantType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_buf.data());
        for (uint32_t i = 0u; i < expected_len; ++i) {
            dst_f32[i] = kernels::bf16_to_f32(src[i]);
        }
    } else {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "DFlash2: unsupported norm dtype on " + std::string(tensor_name));
    }
    return core::Status::Ok();
}

core::Status repack_matrix_into_host_slab(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    std::string_view tensor_name,
    uint32_t rows,
    uint32_t cols,
    kernels::QuantId quant,
    uint8_t* dst_slab_ptr,
    std::vector<uint8_t>& raw_buf) {
    const auto* info = gguf.find_tensor(tensor_name);
    if (info == nullptr) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "DFlash2: missing matrix tensor " + std::string(tensor_name));
    }
    if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw_buf); !st.ok()) {
        return st;
    }
    const uint64_t out_bytes = kernels::repacked_matrix_bytes(quant, rows, cols);
    return kernels::repack_gguf_rows_to_tile32x256(
        quant,
        raw_buf,
        0u,
        rows,
        cols,
        std::span<uint8_t>(dst_slab_ptr, static_cast<size_t>(out_bytes)));
}

core::Status repack_row_slice_into_host_slab(
    std::span<const uint8_t> raw_bytes,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    kernels::QuantId quant,
    uint8_t* dst_slab_ptr) {
    const uint32_t slice_rows = row_end - row_start;
    if (slice_rows == 0u) {
        return core::Status::Ok();
    }
    const uint64_t out_bytes = kernels::repacked_matrix_bytes(quant, slice_rows, cols);
    return kernels::repack_gguf_rows_to_tile32x256(
        quant,
        raw_bytes,
        row_start,
        row_end,
        cols,
        std::span<uint8_t>(dst_slab_ptr, static_cast<size_t>(out_bytes)));
}

core::Status repack_col_slice_into_host_slab(
    std::span<const uint8_t> raw_bytes,
    uint32_t rows,
    uint32_t col_start,
    uint32_t col_end,
    uint32_t total_cols,
    kernels::QuantId src_quant,
    uint8_t* dst_slab_ptr,
    std::vector<uint8_t>& slice_raw_buf) {
    const uint32_t col_count = col_end - col_start;
    if (col_count == 0u) {
        return core::Status::Ok();
    }
    const uint64_t         src_row_bytes = kernels::raw_gguf_row_bytes(src_quant, total_cols);
    const kernels::QuantId eff_quant     = effective_dflash_col_slice_quant(src_quant, col_start, col_count);

    if (eff_quant == src_quant) {
        const uint32_t bs          = kernels::gguf_quant_block_size(src_quant);
        const uint32_t bb          = kernels::gguf_quant_block_bytes(src_quant);
        const uint64_t byte_off    = static_cast<uint64_t>(col_start / bs) * bb;
        const uint64_t slice_row_b = static_cast<uint64_t>(col_count / bs) * bb;
        slice_raw_buf.resize(static_cast<size_t>(static_cast<uint64_t>(rows) * slice_row_b));
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memcpy(
                slice_raw_buf.data() + static_cast<size_t>(r) * slice_row_b,
                raw_bytes.data() + static_cast<size_t>(r) * src_row_bytes + byte_off,
                static_cast<size_t>(slice_row_b));
        }
    } else {
        if (!kernels::is_quant_compiled(kernels::QuantId::F16)) {
            return core::Status::Error(
                core::ErrorCode::UnsupportedFormat,
                "DFlash2: F16 quant must be compiled for sub-block TP column slicing");
        }
        std::vector<float> row_f32(total_cols, 0.0f);
        const uint64_t slice_row_b = static_cast<uint64_t>(col_count) * sizeof(uint16_t);
        slice_raw_buf.resize(static_cast<size_t>(static_cast<uint64_t>(rows) * slice_row_b));
        for (uint32_t r = 0u; r < rows; ++r) {
            auto row_span = raw_bytes.subspan(
                static_cast<size_t>(r) * src_row_bytes,
                static_cast<size_t>(src_row_bytes));
            if (auto st = kernels::dequantize_gguf_row_f32(src_quant, row_span, total_cols, row_f32); !st.ok()) {
                return st;
            }
            auto* dst_u16 = reinterpret_cast<uint16_t*>(
                slice_raw_buf.data() + static_cast<size_t>(r) * slice_row_b);
            for (uint32_t c = 0u; c < col_count; ++c) {
                dst_u16[c] = kernels::f32_to_f16(row_f32[col_start + c]);
            }
        }
    }

    const uint64_t out_bytes = kernels::repacked_matrix_bytes(eff_quant, rows, col_count);
    return kernels::repack_gguf_rows_to_tile32x256(
        eff_quant,
        slice_raw_buf,
        0u,
        rows,
        col_count,
        std::span<uint8_t>(dst_slab_ptr, static_cast<size_t>(out_bytes)));
}

core::Status decode_norm_bytes_to_f32(
    const core::GgufTensorInfo& info,
    std::span<const uint8_t> raw_buf,
    uint32_t expected_len,
    float* dst_f32) {
    if (info.quant_type == core::GgufQuantType::F32) {
        std::memcpy(dst_f32, raw_buf.data(), static_cast<size_t>(expected_len) * sizeof(float));
    } else if (info.quant_type == core::GgufQuantType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_buf.data());
        for (uint32_t i = 0u; i < expected_len; ++i) {
            dst_f32[i] = kernels::f16_to_f32(src[i]);
        }
    } else if (info.quant_type == core::GgufQuantType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_buf.data());
        for (uint32_t i = 0u; i < expected_len; ++i) {
            dst_f32[i] = kernels::bf16_to_f32(src[i]);
        }
    } else {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "DFlash2: unsupported norm dtype on " + info.name);
    }
    return core::Status::Ok();
}

#endif // VALINOR_HAS_HIP

} // namespace

// ---------------------------------------------------------------------------
// Zone 1 Pure-C++20: DFlash2Spec Validation & GGUF Metadata Parsing
// ---------------------------------------------------------------------------
core::Status DFlash2Spec::validate() const {
    if (n_layers == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Spec: n_layers must be > 0");
    }
    if (hidden_size == 0u || ffn_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Spec: hidden_size and ffn_size must be > 0");
    }
    if (n_head_q == 0u || n_head_kv == 0u || (n_head_q % n_head_kv) != 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Spec: invalid attention head counts");
    }
    if (head_dim == 0u || (head_dim % kernels::kKvSubBlock) != 0u || head_dim > 256u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Spec: head_dim must be a multiple of 32 <= 256");
    }
    if (block_size < 2u || block_size > DraftTree::kMaxNodes) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Spec: block_size must be in [2, 16]");
    }
    if (target_layers.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Spec: target_layers must be non-empty");
    }
    if (conv_group_size == 0u || (hidden_size % conv_group_size) != 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Spec: hidden_size must be divisible by conv_group_size");
    }
    if (selector_top_k == 0u || selector_top_k > kMaxSelectorTopK) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Spec: selector_top_k must be in [1, 32]");
    }
    if (has_selector && selector_rank == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Spec: selector_rank must be > 0 when selector present");
    }
    return core::Status::Ok();
}

uint32_t DFlash2Spec::swa_ring_blocks() const noexcept {
    const uint32_t win = (sliding_window > 0u) ? sliding_window : 2048u;
    // +3 blocks guarantees zero collision while writing temporary B <= 16 draft block KV at n_ctx..n_ctx+B-1!
    return ((win + kernels::kKvBlockSize - 1u) / kernels::kKvBlockSize) + 3u;
}

std::vector<uint32_t> DFlash2Spec::resolved_tap_layers() const {
    if (target_layers.empty()) {
        return {};
    }
    // GGUF DFlash2 target_layers follow 1-based hidden_states indexing (e.g. [2, 14, 26, 38, 50]
    // where hidden_states[0] is token embeddings and hidden_states[k] is output of 0-based layer k-1).
    // Preserve explicit 0-based synthetic test specs (those containing layer 0).
    const bool all_one_based = std::all_of(
        target_layers.begin(), target_layers.end(), [](uint32_t l) { return l >= 1u; });
    if (!all_one_based) {
        return target_layers;
    }
    std::vector<uint32_t> out;
    out.reserve(target_layers.size());
    for (uint32_t l : target_layers) {
        out.push_back(l - 1u);
    }
    return out;
}

core::Result<DFlash2Spec> parse_dflash2_spec_from_gguf(const core::GgufShardedModel& gguf) {
    const auto summary = core::summarize_gguf_model(gguf);
    if (summary.architecture != "dflash") {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "DFlash2: expected general.architecture == 'dflash', got '" + summary.architecture + "'");
    }

    DFlash2Spec sp{};
    sp.model_name     = summary.model_name;
    sp.n_layers       = summary.block_count;
    sp.hidden_size    = summary.embedding_length;
    sp.ffn_size       = summary.feed_forward_length;
    sp.n_head_q       = summary.head_count;
    sp.n_head_kv      = summary.head_count_kv;
    sp.head_dim       = (summary.key_length > 0u) ? summary.key_length
                                                  : ((sp.n_head_q > 0u) ? (sp.hidden_size / sp.n_head_q) : 0u);
    sp.rope_dim       = (summary.rope_dimension_count > 0u) ? summary.rope_dimension_count : sp.head_dim;
    sp.vocab_size     = summary.vocab_size;
    sp.sliding_window = (summary.sliding_window > 0u) ? summary.sliding_window : 2048u;
    sp.rope_freq_base = (summary.rope_freq_base > 0.0) ? static_cast<float>(summary.rope_freq_base) : 500000.0f;
    sp.rms_eps        = (summary.rms_norm_eps > 0.0) ? static_cast<float>(summary.rms_norm_eps) : 1e-5f;
    sp.causal         = summary.dflash_causal;
    sp.target_layers  = summary.dflash_target_layers;

    auto read_u32_kv = [&](std::string_view key, uint32_t& dst) {
        if (const auto* v = gguf.find_kv(key)) {
            if (auto u = v->as_uint(); u.has_value()) {
                dst = static_cast<uint32_t>(*u);
            }
        }
    };
    read_u32_kv("dflash.block_size", sp.block_size);
    read_u32_kv("dflash.conv_kernel_size", sp.conv_kernel_size);
    read_u32_kv("dflash.conv_group_size", sp.conv_group_size);
    read_u32_kv("dflash.selector_rank", sp.selector_rank);
    read_u32_kv("dflash.selector_top_k", sp.selector_top_k);

    if (auto mask_id = find_int_by_suffix(gguf, ".mask_token_id"); mask_id.has_value()) {
        sp.mask_token_id = *mask_id;
    }

    const auto* sel_h = gguf.find_tensor("selector_hidden.weight");
    const auto* sel_p = gguf.find_tensor("selector_predecessor.weight");
    const auto* sel_s = gguf.find_tensor("selector_successor.weight");
    sp.has_selector   = (sel_h != nullptr && sel_p != nullptr && sel_s != nullptr);
    if (sp.has_selector) {
        if (sp.selector_rank == 0u && sel_h->n_dims >= 2u) {
            sp.selector_rank = static_cast<uint32_t>(sel_h->dims[1]);
        }
        if (sp.vocab_size == 0u && sel_p->n_dims >= 2u) {
            sp.vocab_size = static_cast<uint32_t>(sel_p->dims[1]);
        }
    }

    sp.has_standalone_head = (gguf.find_tensor("output.weight") != nullptr);
    sp.has_standalone_embd = (gguf.find_tensor("token_embd.weight") != nullptr);

    if (auto st = sp.validate(); !st.ok()) {
        return st;
    }
    return sp;
}

core::Result<DFlash2Spec> read_dflash2_spec(
    const std::filesystem::path& path,
    const core::IFileSystem* fs) {
    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.large_array_threshold  = 1024u;
    opts.validate_tensor_bounds = true;
    auto gguf_res = core::read_gguf_sharded(path, opts, fs);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    return parse_dflash2_spec_from_gguf(gguf_res.value());
}

core::Result<std::vector<int32_t>> load_draft_vocab_file(
    const std::filesystem::path& path,
    const core::IFileSystem* fs) {
    core::RealFileSystem real_fs;
    const core::IFileSystem& io = (fs != nullptr) ? *fs : real_fs;
    auto raw_res = io.read_all(path);
    if (!raw_res.ok()) {
        return raw_res.status();
    }
    const auto& bytes = raw_res.value();
    if (bytes.empty() || (bytes.size() % sizeof(int32_t)) != 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "load_draft_vocab_file: expected non-empty int32 array in " + path.string());
    }
    const size_t n = bytes.size() / sizeof(int32_t);
    std::vector<int32_t> out(n);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    for (size_t i = 0u; i < n; ++i) {
        if (out[i] < 0) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "load_draft_vocab_file: negative token ID at index " + std::to_string(i) +
                    " in " + path.string());
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Zone 1 Pure-C++20 FP64 CPU References & GPU Kernel Dispatch Wrappers
// ---------------------------------------------------------------------------
core::Result<std::vector<float>> dflash2_dyn_conv_cpu_ref(
    std::span<const float> stream0_f32,
    std::span<const float> stream1_f32,
    std::span<const float> conv_base_f32,
    std::span<const float> conv_delta_f32,
    uint32_t B,
    uint32_t H,
    uint32_t group_size,
    uint32_t stream_mode) {
    if (B == 0u || H == 0u || group_size == 0u || (H % group_size) != 0u || stream_mode > 2u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "dflash2_dyn_conv_cpu_ref: invalid geometry");
    }
    const uint32_t n_groups = H / group_size;
    const size_t   bh       = static_cast<size_t>(B) * H;
    if (conv_base_f32.size() < static_cast<size_t>(4u) * H ||
        conv_delta_f32.size() < static_cast<size_t>(B) * 4u * n_groups) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "dflash2_dyn_conv_cpu_ref: weight/delta buffer too small");
    }
    if ((stream_mode == 0u || stream_mode == 2u) && stream0_f32.size() < bh) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "dflash2_dyn_conv_cpu_ref: stream0 too small");
    }
    if ((stream_mode == 1u || stream_mode == 2u) && stream1_f32.size() < bh) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "dflash2_dyn_conv_cpu_ref: stream1 too small");
    }

    std::vector<float> out(bh, 0.0f);
    for (uint32_t t = 0u; t < B; ++t) {
        const float* delta_row = conv_delta_f32.data() + static_cast<size_t>(t) * 4u * n_groups;
        for (uint32_t c = 0u; c < H; ++c) {
            const uint32_t g = c / group_size;
            double acc = 0.0;
            if (stream_mode == 0u || stream_mode == 2u) {
                const double w0 = static_cast<double>(conv_base_f32[0u * H + c]) +
                                  static_cast<double>(delta_row[0u * n_groups + g]);
                const double w1 = static_cast<double>(conv_base_f32[1u * H + c]) +
                                  static_cast<double>(delta_row[1u * n_groups + g]);
                const double x0 = static_cast<double>(stream0_f32[static_cast<size_t>(t) * H + c]);
                const double x1 = (t > 0u) ? static_cast<double>(stream0_f32[static_cast<size_t>(t - 1u) * H + c]) : 0.0;
                acc += w0 * x0 + w1 * x1;
            }
            if (stream_mode == 1u || stream_mode == 2u) {
                const double w0 = static_cast<double>(conv_base_f32[2u * H + c]) +
                                  static_cast<double>(delta_row[2u * n_groups + g]);
                const double w1 = static_cast<double>(conv_base_f32[3u * H + c]) +
                                  static_cast<double>(delta_row[3u * n_groups + g]);
                const double x0 = static_cast<double>(stream1_f32[static_cast<size_t>(t) * H + c]);
                const double x1 = (t > 0u) ? static_cast<double>(stream1_f32[static_cast<size_t>(t - 1u) * H + c]) : 0.0;
                acc += w0 * x0 + w1 * x1;
            }
            out[static_cast<size_t>(t) * H + c] = static_cast<float>(acc);
        }
    }
    return out;
}

core::Status launch_dflash2_dyn_conv(
    const runtime::HipStream& stream,
    const DFlash2DynConvParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dflash2_dyn_conv: invalid HipStream");
    }
    if (params.B == 0u || params.H == 0u) {
        return core::Status::Ok();
    }
    if (params.group_size == 0u || (params.H % params.group_size) != 0u || params.stream_mode > 2u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dflash2_dyn_conv: invalid geometry");
    }
    const bool has_delta =
        (params.conv_delta_f32 != nullptr) ||
        (params.delta_lo_f16 != nullptr && params.delta_hi_f16 != nullptr);
    if (params.conv_base_f32 == nullptr || !has_delta ||
        (params.out_f32 == nullptr && params.out_f16 == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dflash2_dyn_conv: null required pointer");
    }
    if ((params.stream_mode == 0u || params.stream_mode == 2u) &&
        params.stream0_f32 == nullptr && params.stream0_f16 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dflash2_dyn_conv: null stream0");
    }
    const bool has_stream1 =
        (params.stream1_f32 != nullptr) ||
        (params.stream1_local_f16 != nullptr && params.stream1_peer_f16 != nullptr);
    if ((params.stream_mode == 1u || params.stream_mode == 2u) && !has_stream1) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dflash2_dyn_conv: null stream1");
    }
    return detail::hip_launch_dflash2_dyn_conv(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_dflash2_dyn_conv requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Result<std::vector<float>> dflash2_selector_score_cpu_ref(
    std::span<const kernels::VTopKRow> unary_vtopk,
    std::span<const float> selector_proj_f32,
    std::span<const uint16_t> pred_codebook,
    std::span<const uint16_t> succ_codebook,
    int32_t anchor_token,
    uint32_t top_k,
    uint32_t rank,
    uint32_t vocab_size,
    bool codebook_is_bf16) {
    const uint32_t n_slots = static_cast<uint32_t>(unary_vtopk.size());
    if (n_slots == 0u || top_k == 0u || top_k > kMaxSelectorTopK || rank == 0u || vocab_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "dflash2_selector_score_cpu_ref: invalid geometry");
    }
    if (selector_proj_f32.size() < static_cast<size_t>(n_slots) * rank ||
        pred_codebook.size() < static_cast<size_t>(vocab_size) * rank ||
        succ_codebook.size() < static_cast<size_t>(vocab_size) * rank) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "dflash2_selector_score_cpu_ref: buffer too small");
    }

    auto decode = [&](uint16_t bits) noexcept -> double {
        return static_cast<double>(codebook_is_bf16 ? kernels::bf16_to_f32(bits) : kernels::f16_to_f32(bits));
    };

    std::vector<float> out(
        static_cast<size_t>(n_slots) * top_k * top_k,
        -std::numeric_limits<float>::infinity());

    for (uint32_t d = 0u; d < n_slots; ++d) {
        const auto& succ_row = unary_vtopk[d];
        const float* p_vec   = selector_proj_f32.data() + static_cast<size_t>(d) * rank;

        for (uint32_t a = 0u; a < top_k; ++a) {
            if (d == 0u && a > 0u) {
                continue;
            }
            int32_t tok_a = -1;
            if (d == 0u) {
                tok_a = anchor_token;
            } else if (a < unary_vtopk[d - 1u].k) {
                tok_a = unary_vtopk[d - 1u].ids[a];
            }
            if (tok_a < 0 || static_cast<uint32_t>(tok_a) >= vocab_size) {
                continue;
            }
            const uint16_t* pred_vec = pred_codebook.data() + static_cast<size_t>(tok_a) * rank;

            for (uint32_t b = 0u; b < top_k; ++b) {
                if (b >= succ_row.k) {
                    continue;
                }
                const int32_t tok_b = succ_row.ids[b];
                if (tok_b < 0 || static_cast<uint32_t>(tok_b) >= vocab_size) {
                    continue;
                }
                const uint16_t* succ_vec = succ_codebook.data() + static_cast<size_t>(tok_b) * rank;
                double dot = 0.0;
                for (uint32_t r = 0u; r < rank; ++r) {
                    dot += decode(pred_vec[r]) * static_cast<double>(p_vec[r]) * decode(succ_vec[r]);
                }
                const size_t idx = (static_cast<size_t>(d) * top_k + a) * top_k + b;
                out[idx] = static_cast<float>(static_cast<double>(succ_row.logits[b]) + dot);
            }
        }
    }
    return out;
}

core::Status launch_dflash2_selector_score(
    const runtime::HipStream& stream,
    const DFlash2SelectorScoreParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dflash2_selector_score: invalid HipStream");
    }
    if (params.n_slots == 0u) {
        return core::Status::Ok();
    }
    if (params.top_k == 0u || params.top_k > kMaxSelectorTopK || params.rank == 0u || params.vocab_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dflash2_selector_score: invalid geometry");
    }
    if (params.unary_vtopk_dev == nullptr || params.selector_proj_f32 == nullptr ||
        params.pred_codebook_dev == nullptr || params.succ_codebook_dev == nullptr ||
        params.scores_out_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dflash2_selector_score: null pointer");
    }
    return detail::hip_launch_dflash2_selector_score(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_dflash2_selector_score requires VALINOR_ENABLE_HIP=ON");
#endif
}

// ---------------------------------------------------------------------------
// DFlash2Drafter Implementation
// ---------------------------------------------------------------------------
core::Result<uint64_t> DFlash2Drafter::estimate_required_dynamic_pool_bytes(
    const std::filesystem::path& draft_path,
    uint32_t world_size,
    bool tp_shard,
    bool host_fc_weight,
    uint32_t max_ingest_tokens) {
    core::RealFileSystem io;
    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.large_array_threshold  = 1024u;
    opts.validate_tensor_bounds = true;
    auto gguf_res = core::read_gguf_sharded(draft_path, opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf = gguf_res.value();
    auto spec_res = parse_dflash2_spec_from_gguf(gguf);
    if (!spec_res.ok()) {
        return spec_res.status();
    }
    const auto& sp = spec_res.value();

    const bool do_shard = tp_shard && (world_size >= 2u) && (sp.n_head_q >= world_size);
    const uint32_t H       = sp.hidden_size;
    const uint32_t FFN     = sp.ffn_size;
    const uint32_t B       = sp.block_size;
    const uint32_t n_taps  = static_cast<uint32_t>(sp.target_layers.size());
    const uint32_t n_grp   = sp.n_conv_groups();
    const uint32_t swa_ring = sp.swa_ring_blocks();

    uint32_t local_q_heads  = sp.n_head_q;
    uint32_t local_kv_heads = sp.n_head_kv;
    uint32_t local_ffn      = FFN;
    uint32_t local_fc_cols  = n_taps * H;
    uint32_t local_conv_rows = 4u * n_grp;
    uint32_t fc_col_start   = 0u;
    uint32_t ffn_col_start  = 0u;
    uint32_t q_col_start    = 0u;
    if (do_shard) {
        const std::vector<double> eq_w(world_size, 1.0 / static_cast<double>(world_size));
        auto kv_map = runtime::compute_kv_head_mapping(sp.n_head_q, sp.n_head_kv, world_size);
        if (kv_map.ok()) {
            local_q_heads  = 0u;
            local_kv_heads = 0u;
            for (const auto& rk : kv_map.value().ranks) {
                local_q_heads  = std::max(local_q_heads, rk.q_head_count);
                local_kv_heads = std::max(local_kv_heads, rk.kv_head_count);
            }
        }
        uint32_t fc_align = 1u;
        if (const auto* fc_ti = gguf.find_tensor("fc.weight")) {
            const uint32_t bs = kernels::gguf_quant_block_size(kernels::quant_id_from_gguf(fc_ti->quant_type));
            if (bs > 0u && (n_taps * H) >= world_size * bs) {
                fc_align = bs;
            }
        }
        if (auto fs = runtime::compute_calibrated_shards(n_taps * H, fc_align, eq_w); fs.ok()) {
            local_fc_cols = 0u;
            for (const auto& sr : fs.value()) {
                if (sr.count() > local_fc_cols) {
                    local_fc_cols = static_cast<uint32_t>(sr.count());
                    fc_col_start  = static_cast<uint32_t>(sr.start);
                }
            }
        }
        uint32_t ffn_align = 32u;
        if (const auto* dn_ti = gguf.find_tensor("blk.0.ffn_down.weight")) {
            const uint32_t bs = std::max<uint32_t>(32u, kernels::gguf_quant_block_size(kernels::quant_id_from_gguf(dn_ti->quant_type)));
            if (FFN >= world_size * bs) {
                ffn_align = bs;
            }
        }
        if (auto ffs = runtime::compute_calibrated_shards(FFN, ffn_align, eq_w); ffs.ok()) {
            local_ffn = 0u;
            for (const auto& sr : ffs.value()) {
                if (sr.count() > local_ffn) {
                    local_ffn     = static_cast<uint32_t>(sr.count());
                    ffn_col_start = static_cast<uint32_t>(sr.start);
                }
            }
        }
        if (4u * n_grp >= 32u * world_size) {
            if (auto cs = runtime::compute_calibrated_shards(4u * n_grp, 32u, eq_w); cs.ok()) {
                local_conv_rows = 0u;
                for (const auto& sr : cs.value()) {
                    local_conv_rows = std::max<uint32_t>(local_conv_rows, static_cast<uint32_t>(sr.count()));
                }
            }
        }
    }
    const uint32_t Q_DIM  = local_q_heads * sp.head_dim;
    const uint32_t KV_DIM = local_kv_heads * sp.head_dim;

    uint64_t w_bytes = 0u;
    auto add_mat_bytes = [&](std::string_view name, uint32_t rows, uint32_t cols, bool required,
                             bool col_sliced = false, uint32_t col_start = 0u) -> core::Status {
        const auto* ti = gguf.find_tensor(name);
        if (ti == nullptr) {
            if (required) {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "DFlash2 missing tensor: " + std::string(name));
            }
            return core::Status::Ok();
        }
        auto q = kernels::quant_id_from_gguf(ti->quant_type);
        if (!kernels::is_implemented_quant(q)) {
            return core::Status::Error(core::ErrorCode::UnsupportedFormat, "DFlash2 unsupported quant on " + std::string(name));
        }
        if (col_sliced) {
            q = effective_dflash_col_slice_quant(q, col_start, cols);
        }
        w_bytes += align_up_256_u64(kernels::repacked_matrix_bytes(q, rows, cols));
        return core::Status::Ok();
    };

    if (!(!do_shard && host_fc_weight)) {
        if (auto st = add_mat_bytes("fc.weight", H, local_fc_cols, true, do_shard, fc_col_start); !st.ok()) return st;
    }
    w_bytes += 2ull * align_up_256_u64(static_cast<uint64_t>(H) * sizeof(float)); // enc.output_norm + output_norm
    if (sp.has_selector) {
        if (auto st = add_mat_bytes("selector_hidden.weight", sp.selector_rank, H, true); !st.ok()) return st;
    }
    if (sp.has_standalone_embd) {
        const auto* ti = gguf.find_tensor("token_embd.weight");
        const uint32_t rows = static_cast<uint32_t>(ti->dims[1]);
        if (auto st = add_mat_bytes("token_embd.weight", rows, H, true); !st.ok()) return st;
    }
    if (sp.has_standalone_head) {
        const auto* ti = gguf.find_tensor("output.weight");
        const uint32_t total_rows = static_cast<uint32_t>(ti->dims[1]);
        const uint32_t rows = do_shard ? ((total_rows + world_size - 1u) / world_size) : total_rows;
        if (auto st = add_mat_bytes("output.weight", rows, H, true); !st.ok()) return st;
    }

    for (uint32_t l = 0u; l < sp.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        w_bytes += 2ull * align_up_256_u64(static_cast<uint64_t>(H) * sizeof(float));
        if (gguf.find_tensor(p + "attn_q_norm.weight")) w_bytes += align_up_256_u64(static_cast<uint64_t>(sp.head_dim) * sizeof(float));
        if (gguf.find_tensor(p + "attn_k_norm.weight")) w_bytes += align_up_256_u64(static_cast<uint64_t>(sp.head_dim) * sizeof(float));
        if (auto st = add_mat_bytes(p + "attn_q.weight", Q_DIM, H, true); !st.ok()) return st;
        if (auto st = add_mat_bytes(p + "attn_k.weight", KV_DIM, H, true); !st.ok()) return st;
        if (auto st = add_mat_bytes(p + "attn_v.weight", KV_DIM, H, true); !st.ok()) return st;
        if (auto st = add_mat_bytes(p + "attn_output.weight", H, Q_DIM, true, do_shard, q_col_start); !st.ok()) return st;
        if (auto st = add_mat_bytes(p + "ffn_gate.weight", local_ffn, H, true); !st.ok()) return st;
        if (auto st = add_mat_bytes(p + "ffn_up.weight", local_ffn, H, true); !st.ok()) return st;
        if (auto st = add_mat_bytes(p + "ffn_down.weight", H, local_ffn, true, do_shard, ffn_col_start); !st.ok()) return st;
        if (gguf.find_tensor(p + "attn_conv_base") && gguf.find_tensor(p + "attn_conv_proj.weight")) {
            w_bytes += align_up_256_u64(4ull * H * sizeof(float));
            if (auto st = add_mat_bytes(p + "attn_conv_proj.weight", local_conv_rows, H, true); !st.ok()) return st;
        }
        if (gguf.find_tensor(p + "ffn_conv_base") && gguf.find_tensor(p + "ffn_conv_proj.weight")) {
            w_bytes += align_up_256_u64(4ull * H * sizeof(float));
            if (auto st = add_mat_bytes(p + "ffn_conv_proj.weight", local_conv_rows, H, true); !st.ok()) return st;
        }
    }
    if (do_shard) {
        // 6.25% headroom covers asymmetric mixed-VRAM shard weights cleanly (e.g., 45/55 split).
        w_bytes += align_up_256_u64(w_bytes / 16ull);
    }

    // Workspace slab (paged KV pools + static BT + activation scratch)
    const uint64_t kv_per_layer =
        kernels::kv_block_bytes(kernels::KvDtype::F16, local_kv_heads, sp.head_dim) *
        static_cast<uint64_t>(swa_ring);
    const uint32_t eff_ingest_cap = do_shard
                                        ? kMaxIngestTokens
                                        : std::max<uint32_t>(128u, (max_ingest_tokens > 0u) ? max_ingest_tokens : kMaxIngestTokens);
    const uint32_t max_t  = std::max<uint32_t>(B, eff_ingest_cap);
    const uint32_t eff_v  = std::max<uint32_t>(
        do_shard ? ((sp.vocab_size + world_size - 1u) / world_size) : sp.vocab_size, 512u);

    const uint32_t dec_t = std::max<uint32_t>(B, 16u);
    size_t ingest_g_scr = kernels::gemm_required_scratch_bytes(H, local_fc_cols, dec_t);
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_required_scratch_bytes(H, local_fc_cols, max_t));
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_required_scratch_bytes(KV_DIM, H, dec_t));
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_required_scratch_bytes(KV_DIM, H, max_t));
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_qkvg_required_scratch_bytes(KV_DIM, KV_DIM, KV_DIM, KV_DIM, H, dec_t));
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_qkvg_required_scratch_bytes(KV_DIM, KV_DIM, KV_DIM, 0u, H, dec_t));
    {
        const uint32_t max_kv_mats = std::min<uint32_t>(sp.n_layers * 2u, kernels::kMaxMultiGemmMats);
        std::vector<uint32_t> kv_rows(max_kv_mats, KV_DIM);
        ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_multi_required_scratch_bytes(kv_rows, H, dec_t));
    }
    size_t draft_g_scr = kernels::gemm_qkvg_required_scratch_bytes(Q_DIM, KV_DIM, KV_DIM, 0u, H, B);
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(H, Q_DIM, B));
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_swiglu_required_scratch_bytes(local_ffn, H, B));
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(H, local_ffn, B));
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(local_conv_rows, H, B));
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(eff_v, H, B));
    if (sp.has_selector) {
        draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(sp.selector_rank, H, B));
    }
    const size_t g_scr   = std::max(ingest_g_scr, draft_g_scr);
    const size_t fa2_scr = kernels::paged_attention_required_scratch_bytes(
        B, local_q_heads, sp.head_dim, sp.sliding_window + B,
        dflash_wmma_fa2_splits_for_heads(sp, local_q_heads));
    const size_t vtk_scr = kernels::vtopk_local_required_scratch_bytes(B, eff_v);

    uint64_t ws_bytes = 0u;
    ws_bytes += static_cast<uint64_t>(sp.n_layers) * 2ull * align_up_256_u64(kv_per_layer);
    ws_bytes += align_up_256_u64(static_cast<uint64_t>(swa_ring) * sizeof(int32_t));
    ws_bytes += align_up_256_u64(static_cast<uint64_t>(B) * sizeof(int32_t));
    ws_bytes += align_up_256_u64(static_cast<uint64_t>(eff_ingest_cap) * sizeof(int32_t));
    if (do_shard) {
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(max_t) * local_fc_cols * sizeof(uint16_t));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(max_t) * H * sizeof(float));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(max_t) * H * sizeof(uint16_t));
        ws_bytes += 2ull * align_up_256_u64(static_cast<uint64_t>(B) * H * sizeof(float));
        ws_bytes += 2ull * align_up_256_u64(static_cast<uint64_t>(B) * H * sizeof(uint16_t));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(B) * Q_DIM * sizeof(uint16_t));
        ws_bytes += 2ull * align_up_256_u64(static_cast<uint64_t>(max_t) * KV_DIM * sizeof(uint16_t));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(B) * Q_DIM * sizeof(uint16_t));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(B) * H * sizeof(float));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(B) * local_ffn * sizeof(uint16_t));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(B) * std::max<uint32_t>(4u * n_grp, 1u) * sizeof(float));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(B) * std::max<uint32_t>(local_conv_rows, 1u) * sizeof(float));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(B) * eff_v * sizeof(float));
        ws_bytes += align_up_256_u64(static_cast<uint64_t>(B) * std::max<uint32_t>(sp.selector_rank, 1u) * sizeof(float));
        ws_bytes += align_up_256_u64(std::max<size_t>(g_scr, 256u));
        ws_bytes += align_up_256_u64(std::max<size_t>(fa2_scr, 256u));
        ws_bytes += align_up_256_u64(std::max<size_t>(vtk_scr, 256u));
    } else {
        // Single-GPU dead-liveness aliased workspace: ingest_taps() vs propose_tree() are strictly disjoint!
        uint64_t ingest_ws = 0u;
        ingest_ws += align_up_256_u64(static_cast<uint64_t>(max_t) * local_fc_cols * sizeof(uint16_t));
        ingest_ws += align_up_256_u64(static_cast<uint64_t>(max_t) * H * sizeof(float));
        ingest_ws += align_up_256_u64(static_cast<uint64_t>(max_t) * H * sizeof(uint16_t));
        ingest_ws += 2ull * align_up_256_u64(static_cast<uint64_t>(max_t) * KV_DIM * sizeof(uint16_t));
        ingest_ws += align_up_256_u64(std::max<size_t>(ingest_g_scr, 256u));

        uint64_t draft_ws = 0u;
        draft_ws += 2ull * align_up_256_u64(static_cast<uint64_t>(B) * H * sizeof(float));
        draft_ws += 2ull * align_up_256_u64(static_cast<uint64_t>(B) * H * sizeof(uint16_t));
        draft_ws += align_up_256_u64(static_cast<uint64_t>(B) * Q_DIM * sizeof(uint16_t));
        draft_ws += 2ull * align_up_256_u64(static_cast<uint64_t>(B) * KV_DIM * sizeof(uint16_t));
        draft_ws += align_up_256_u64(static_cast<uint64_t>(B) * Q_DIM * sizeof(uint16_t));
        draft_ws += align_up_256_u64(static_cast<uint64_t>(B) * H * sizeof(float));
        draft_ws += align_up_256_u64(static_cast<uint64_t>(B) * local_ffn * sizeof(uint16_t));
        draft_ws += align_up_256_u64(static_cast<uint64_t>(B) * std::max<uint32_t>(4u * n_grp, 1u) * sizeof(float));
        draft_ws += align_up_256_u64(static_cast<uint64_t>(B) * eff_v * sizeof(float));
        draft_ws += align_up_256_u64(static_cast<uint64_t>(B) * std::max<uint32_t>(sp.selector_rank, 1u) * sizeof(float));
        draft_ws += align_up_256_u64(std::max<size_t>(draft_g_scr, 256u));
        draft_ws += align_up_256_u64(std::max<size_t>(fa2_scr, 256u));
        draft_ws += align_up_256_u64(std::max<size_t>(vtk_scr, 256u));

        ws_bytes += std::max(ingest_ws, draft_ws);
    }

    return align_up_256_u64(w_bytes) + align_up_256_u64(ws_bytes) + 65536ull;
}

void DFlash2Drafter::bind_weight_pointers(uint8_t* base) noexcept {
    auto ptr_at = [&](uint64_t off) noexcept -> void* {
        return (base != nullptr) ? static_cast<void*>(base + off) : nullptr;
    };
    auto make_wt = [&](const TensorSpan& ts) noexcept -> kernels::WeightTensor {
        if (base == nullptr || !ts.present) {
            return kernels::WeightTensor{};
        }
        auto wt = kernels::WeightTensor::make_repacked(base + ts.offset, ts.rows, ts.cols, ts.quant);
        wt.fp8_w_scale = ts.fp8_w_scale;
        return wt;
    };

    W_fc_              = host_fc_active_ ? W_fc_host_mapped_ : make_wt(fc_span_);
    enc_output_norm_w_ = static_cast<const float*>(ptr_at(enc_output_norm_off_));
    output_norm_w_     = static_cast<const float*>(ptr_at(output_norm_off_));
    W_selector_hidden_ = make_wt(selector_hidden_span_);

    W_embd_active_ = standalone_embd_span_.present ? make_wt(standalone_embd_span_) : cfg_.shared_token_embd;
    W_lm_head_active_ = standalone_head_span_.present ? make_wt(standalone_head_span_) : cfg_.shared_lm_head;

    layers_.resize(spec_.n_layers);
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const auto& lo = layer_layouts_[l];
        auto&       rt = layers_[l];
        rt.attn_norm_w      = static_cast<const float*>(ptr_at(lo.attn_norm_off));
        rt.q_norm_w         = lo.has_q_norm ? static_cast<const float*>(ptr_at(lo.q_norm_off)) : nullptr;
        rt.k_norm_w         = lo.has_k_norm ? static_cast<const float*>(ptr_at(lo.k_norm_off)) : nullptr;
        rt.ffn_norm_w       = static_cast<const float*>(ptr_at(lo.ffn_norm_off));
        rt.attn_conv_base   = lo.has_attn_conv ? static_cast<const float*>(ptr_at(lo.attn_conv_base_off)) : nullptr;
        rt.ffn_conv_base    = lo.has_ffn_conv ? static_cast<const float*>(ptr_at(lo.ffn_conv_base_off)) : nullptr;
        rt.W_q              = make_wt(lo.W_q);
        rt.W_k              = make_wt(lo.W_k);
        rt.W_v              = make_wt(lo.W_v);
        rt.W_o              = make_wt(lo.W_o);
        rt.W_attn_conv_proj = make_wt(lo.W_attn_conv_proj);
        rt.W_ffn_gate       = make_wt(lo.W_ffn_gate);
        rt.W_ffn_up         = make_wt(lo.W_ffn_up);
        rt.W_ffn_down       = make_wt(lo.W_ffn_down);
        rt.W_ffn_conv_proj  = make_wt(lo.W_ffn_conv_proj);
    }
}

void DFlash2Drafter::bind_workspace_pointers(uint8_t* base) noexcept {
    uint64_t cur = 0u;
    auto take_from = [&](uint64_t& cursor, uint64_t bytes) noexcept -> void* {
        void* p = (base != nullptr) ? static_cast<void*>(base + cursor) : nullptr;
        cursor += align_up_256_u64(std::max<uint64_t>(bytes, 256ull));
        return p;
    };

    const uint32_t H      = spec_.hidden_size;
    const uint32_t FFN    = spec_.ffn_size;
    const uint32_t Q_DIM  = spec_.n_head_q * spec_.head_dim;
    const uint32_t KV_DIM = spec_.n_head_kv * spec_.head_dim;
    const uint32_t B      = spec_.block_size;
    const uint32_t max_t  = std::max<uint32_t>(B, max_ingest_tokens_);
    const uint32_t n_taps = static_cast<uint32_t>(spec_.target_layers.size());
    const uint32_t n_grp  = spec_.n_conv_groups();
    const uint32_t lm_rows = standalone_head_span_.present
                                 ? standalone_head_span_.rows
                                 : (cfg_.shared_lm_head.valid() ? cfg_.shared_lm_head.rows : std::max<uint32_t>(spec_.vocab_size, 1u));

    // Persistent workspace tables (KV rings + block table + token/slot staging)
    layers_.resize(spec_.n_layers);
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        layers_[l].k_pool_dev = take_from(cur, kv_pool_bytes_per_layer_);
        layers_[l].v_pool_dev = take_from(cur, kv_pool_bytes_per_layer_);
    }

    bt_dev_           = static_cast<int32_t*>(take_from(cur, static_cast<uint64_t>(swa_ring_blocks_) * sizeof(int32_t)));
    block_tokens_dev_ = static_cast<int32_t*>(take_from(cur, static_cast<uint64_t>(B) * sizeof(int32_t)));
    ingest_slots_dev_ = static_cast<int32_t*>(take_from(cur, static_cast<uint64_t>(max_ingest_tokens_) * sizeof(int32_t)));

    // Dead-liveness aliased ephemeral scratch: ingest_taps() and propose_tree() run sequentially on the
    // same stream with ZERO ephemeral state shared across phases (only KV pools persist!).
    const uint64_t scratch_base = cur;

    uint64_t ingest_cur  = scratch_base;
    concat_taps_f16_     = take_from(ingest_cur, static_cast<uint64_t>(max_t) * n_taps * H * sizeof(uint16_t));
    ctx_f32_             = static_cast<float*>(take_from(ingest_cur, static_cast<uint64_t>(max_t) * H * sizeof(float)));
    ctx_norm_f16_        = take_from(ingest_cur, static_cast<uint64_t>(max_t) * H * sizeof(uint16_t));
    ingest_k_f16_        = take_from(ingest_cur, static_cast<uint64_t>(max_t) * KV_DIM * sizeof(uint16_t));
    ingest_v_f16_        = take_from(ingest_cur, static_cast<uint64_t>(max_t) * KV_DIM * sizeof(uint16_t));
    ingest_gemm_scratch_ = take_from(ingest_cur, ingest_gemm_scratch_b_);

    uint64_t draft_cur = scratch_base;
    res_a_f32_         = static_cast<float*>(take_from(draft_cur, static_cast<uint64_t>(B) * H * sizeof(float)));
    res_b_f32_         = static_cast<float*>(take_from(draft_cur, static_cast<uint64_t>(B) * H * sizeof(float)));
    h_norm_f16_        = take_from(draft_cur, static_cast<uint64_t>(B) * H * sizeof(uint16_t));
    h_conv_f16_        = take_from(draft_cur, static_cast<uint64_t>(B) * H * sizeof(uint16_t));
    q_f16_             = take_from(draft_cur, static_cast<uint64_t>(B) * Q_DIM * sizeof(uint16_t));
    k_f16_             = take_from(draft_cur, static_cast<uint64_t>(B) * KV_DIM * sizeof(uint16_t));
    v_f16_             = take_from(draft_cur, static_cast<uint64_t>(B) * KV_DIM * sizeof(uint16_t));
    attn_out_f16_      = take_from(draft_cur, static_cast<uint64_t>(B) * Q_DIM * sizeof(uint16_t));
    branch_f32_        = static_cast<float*>(take_from(draft_cur, static_cast<uint64_t>(B) * H * sizeof(float)));
    ffn_hidden_f16_    = take_from(draft_cur, static_cast<uint64_t>(B) * FFN * sizeof(uint16_t));
    conv_delta_f32_    = static_cast<float*>(take_from(draft_cur, static_cast<uint64_t>(B) * std::max<uint32_t>(4u * n_grp, 1u) * sizeof(float)));
    draft_logits_f32_  = static_cast<float*>(take_from(draft_cur, static_cast<uint64_t>(B) * lm_rows * sizeof(float)));
    selector_proj_f32_ = static_cast<float*>(take_from(draft_cur, static_cast<uint64_t>(B) * std::max<uint32_t>(spec_.selector_rank, 1u) * sizeof(float)));
    gemm_scratch_      = take_from(draft_cur, gemm_scratch_b_);
    fa2_scratch_       = take_from(draft_cur, fa2_scratch_b_);
    vtopk_scratch_     = take_from(draft_cur, vtopk_scratch_b_);

    cur = std::max(ingest_cur, draft_cur);
    if (workspace_slab_bytes_ == 0u) {
        workspace_slab_bytes_ = cur;
    }
}

void DFlash2Drafter::bind_tp_rank_weight_pointers(TpShardRank& rk, uint8_t* base) noexcept {
    auto ptr_at = [&](uint64_t off) noexcept -> void* {
        return (base != nullptr) ? static_cast<void*>(base + off) : nullptr;
    };
    auto make_wt = [&](const TensorSpan& ts) noexcept -> kernels::WeightTensor {
        if (base == nullptr || !ts.present) {
            return kernels::WeightTensor{};
        }
        auto wt = kernels::WeightTensor::make_repacked(base + ts.offset, ts.rows, ts.cols, ts.quant);
        wt.fp8_w_scale = ts.fp8_w_scale;
        return wt;
    };

    rk.W_fc              = make_wt(rk.fc_span);
    rk.enc_output_norm_w = static_cast<const float*>(ptr_at(rk.enc_output_norm_off));
    rk.output_norm_w     = static_cast<const float*>(ptr_at(rk.output_norm_off));
    rk.W_selector_hidden = make_wt(rk.selector_hidden_span);

    rk.W_embd_active    = rk.standalone_embd_span.present ? make_wt(rk.standalone_embd_span) : rk.shared_token_embd;
    rk.W_lm_head_active = rk.standalone_head_span.present ? make_wt(rk.standalone_head_span) : rk.shared_lm_head;

    rk.layers.resize(spec_.n_layers);
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const auto& lo = rk.layer_layouts[l];
        auto&       rt = rk.layers[l];
        rt.attn_norm_w      = static_cast<const float*>(ptr_at(lo.attn_norm_off));
        rt.q_norm_w         = lo.has_q_norm ? static_cast<const float*>(ptr_at(lo.q_norm_off)) : nullptr;
        rt.k_norm_w         = lo.has_k_norm ? static_cast<const float*>(ptr_at(lo.k_norm_off)) : nullptr;
        rt.ffn_norm_w       = static_cast<const float*>(ptr_at(lo.ffn_norm_off));
        rt.attn_conv_base   = lo.has_attn_conv ? static_cast<const float*>(ptr_at(lo.attn_conv_base_off)) : nullptr;
        rt.ffn_conv_base    = lo.has_ffn_conv ? static_cast<const float*>(ptr_at(lo.ffn_conv_base_off)) : nullptr;
        rt.W_q              = make_wt(lo.W_q);
        rt.W_k              = make_wt(lo.W_k);
        rt.W_v              = make_wt(lo.W_v);
        rt.W_o              = make_wt(lo.W_o);
        rt.W_attn_conv_proj = make_wt(lo.W_attn_conv_proj);
        rt.W_ffn_gate       = make_wt(lo.W_ffn_gate);
        rt.W_ffn_up         = make_wt(lo.W_ffn_up);
        rt.W_ffn_down       = make_wt(lo.W_ffn_down);
        rt.W_ffn_conv_proj  = make_wt(lo.W_ffn_conv_proj);
    }
}

void DFlash2Drafter::bind_tp_rank_workspace_pointers(TpShardRank& rk, uint8_t* base) noexcept {
    uint64_t cur = 0u;
    auto take = [&](uint64_t bytes) noexcept -> void* {
        void* p = (base != nullptr) ? static_cast<void*>(base + cur) : nullptr;
        cur += align_up_256_u64(std::max<uint64_t>(bytes, 256ull));
        return p;
    };

    const uint32_t H            = spec_.hidden_size;
    const uint32_t FFN_local    = static_cast<uint32_t>(rk.ffn_shard.count());
    const uint32_t Q_DIM_local  = rk.kv_assign.q_head_count * spec_.head_dim;
    const uint32_t KV_DIM_local = rk.kv_assign.kv_head_count * spec_.head_dim;
    const uint32_t FC_cols      = static_cast<uint32_t>(rk.fc_col_shard.count());
    const uint32_t conv_local   = static_cast<uint32_t>(rk.conv_row_shard.count());
    const uint32_t B            = spec_.block_size;
    const uint32_t max_t        = std::max<uint32_t>(B, kMaxIngestTokens);
    const uint32_t n_grp        = spec_.n_conv_groups();
    const uint32_t lm_rows      = rk.standalone_head_span.present
                                      ? rk.standalone_head_span.rows
                                      : (rk.shared_lm_head.valid() ? rk.shared_lm_head.rows : std::max<uint32_t>(spec_.vocab_size, 1u));

    rk.layers.resize(spec_.n_layers);
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        rk.layers[l].k_pool_dev = take(rk.kv_pool_bytes_per_layer);
        rk.layers[l].v_pool_dev = take(rk.kv_pool_bytes_per_layer);
    }

    rk.bt_dev               = static_cast<int32_t*>(take(static_cast<uint64_t>(swa_ring_blocks_) * sizeof(int32_t)));
    rk.block_tokens_dev     = static_cast<int32_t*>(take(static_cast<uint64_t>(B) * sizeof(int32_t)));
    rk.ingest_slots_dev     = static_cast<int32_t*>(take(static_cast<uint64_t>(kMaxIngestTokens) * sizeof(int32_t)));
    rk.concat_taps_f16      = take(static_cast<uint64_t>(max_t) * FC_cols * sizeof(uint16_t));
    rk.ctx_f32              = static_cast<float*>(take(static_cast<uint64_t>(max_t) * H * sizeof(float)));
    rk.ctx_norm_f16         = take(static_cast<uint64_t>(max_t) * H * sizeof(uint16_t));
    rk.res_a_f32            = static_cast<float*>(take(static_cast<uint64_t>(B) * H * sizeof(float)));
    rk.res_b_f32            = static_cast<float*>(take(static_cast<uint64_t>(B) * H * sizeof(float)));
    rk.h_norm_f16           = take(static_cast<uint64_t>(B) * H * sizeof(uint16_t));
    rk.h_conv_f16           = take(static_cast<uint64_t>(B) * H * sizeof(uint16_t));
    rk.q_f16                = take(static_cast<uint64_t>(B) * Q_DIM_local * sizeof(uint16_t));
    rk.k_f16                = take(static_cast<uint64_t>(max_t) * KV_DIM_local * sizeof(uint16_t));
    rk.v_f16                = take(static_cast<uint64_t>(max_t) * KV_DIM_local * sizeof(uint16_t));
    rk.attn_out_f16         = take(static_cast<uint64_t>(B) * Q_DIM_local * sizeof(uint16_t));
    rk.branch_f32           = static_cast<float*>(take(static_cast<uint64_t>(B) * H * sizeof(float)));
    rk.ffn_hidden_f16       = take(static_cast<uint64_t>(B) * FFN_local * sizeof(uint16_t));
    rk.conv_delta_f32       = static_cast<float*>(take(static_cast<uint64_t>(B) * std::max<uint32_t>(4u * n_grp, 1u) * sizeof(float)));
    rk.conv_delta_local_f32 = static_cast<float*>(take(static_cast<uint64_t>(B) * std::max<uint32_t>(conv_local, 1u) * sizeof(float)));
    rk.draft_logits_f32     = static_cast<float*>(take(static_cast<uint64_t>(B) * lm_rows * sizeof(float)));
    rk.selector_proj_f32    = (rk.rank == 0u)
                                  ? static_cast<float*>(take(static_cast<uint64_t>(B) * std::max<uint32_t>(spec_.selector_rank, 1u) * sizeof(float)))
                                  : nullptr;
    rk.gemm_scratch         = take(rk.gemm_scratch_b);
    rk.fa2_scratch          = take(rk.fa2_scratch_b);
    rk.vtopk_scratch        = take(rk.vtopk_scratch_b);
    if (rk.workspace_slab_bytes == 0u) {
        rk.workspace_slab_bytes = cur;
    }
}

core::Status DFlash2Drafter::init_tp_rank_static_tables(TpShardRank& rk, const runtime::HipStream* stream_opt) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (rk.bt_dev == nullptr || swa_ring_blocks_ == 0u || !bt_staging_pinned_.valid()) {
        return core::Status::Ok();
    }
    const size_t bytes = static_cast<size_t>(swa_ring_blocks_) * sizeof(int32_t);
    auto guard = runtime::HipDeviceGuard::make(rk.device_id);
    if (!guard.ok()) {
        return guard.status();
    }
    hipError_t err = hipSuccess;
    if (stream_opt != nullptr && stream_opt->valid()) {
        err = hipMemcpyAsync(rk.bt_dev, bt_staging_pinned_.host_ptr(), bytes,
                             hipMemcpyHostToDevice, stream_opt->native_handle());
    } else {
        err = hipMemcpy(rk.bt_dev, bt_staging_pinned_.host_ptr(), bytes, hipMemcpyHostToDevice);
    }
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "DFlash2Drafter: hipMemcpy(rk.bt_dev)", rk.device_id);
    }
    return core::Status::Ok();
#else
    (void)rk; (void)stream_opt;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#endif
}

core::Status DFlash2Drafter::init_workspace_static_tables(const runtime::HipStream* stream_opt) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (bt_dev_ == nullptr || swa_ring_blocks_ == 0u || !bt_staging_pinned_.valid()) {
        return core::Status::Ok();
    }
    const size_t bytes = static_cast<size_t>(swa_ring_blocks_) * sizeof(int32_t);
    auto guard = runtime::HipDeviceGuard::make(cfg_.device_id);
    if (!guard.ok()) {
        return guard.status();
    }
    hipError_t err = hipSuccess;
    if (stream_opt != nullptr && stream_opt->valid()) {
        err = hipMemcpyAsync(bt_dev_, bt_staging_pinned_.host_ptr(), bytes,
                             hipMemcpyHostToDevice, stream_opt->native_handle());
    } else {
        err = hipMemcpy(bt_dev_, bt_staging_pinned_.host_ptr(), bytes, hipMemcpyHostToDevice);
    }
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "DFlash2Drafter: hipMemcpy(bt_dev_)", cfg_.device_id);
    }
    return core::Status::Ok();
#else
    (void)stream_opt;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#endif
}

core::Status DFlash2Drafter::load(const DFlash2LoadConfig& cfg) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)cfg;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "DFlash2Drafter::load requires VALINOR_ENABLE_HIP=ON");
#else
    core::RealFileSystem io;
    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = true;
    opts.large_array_threshold  = 1024u;
    opts.validate_tensor_bounds = true;

    auto gguf_res = core::read_gguf_sharded(cfg.draft_path, opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf = gguf_res.value();

    auto spec_res = parse_dflash2_spec_from_gguf(gguf);
    if (!spec_res.ok()) {
        return spec_res.status();
    }
    DFlash2Spec sp = std::move(spec_res.value());

    // Validate borrowed shared target embeddings & LM head (0 MiB duplicate VRAM!)
    if (!sp.has_standalone_embd) {
        if (!cfg.shared_token_embd.valid() || cfg.shared_token_embd.cols != sp.hidden_size) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "DFlash2Drafter::load: shared_token_embd invalid or hidden_size mismatch");
        }
        if (sp.vocab_size == 0u) {
            sp.vocab_size = cfg.shared_token_embd.rows;
        }
    }
    if (!sp.has_standalone_head) {
        if (!cfg.shared_lm_head.valid() || cfg.shared_lm_head.cols != sp.hidden_size) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "DFlash2Drafter::load: shared_lm_head invalid or hidden_size mismatch");
        }
        if (sp.vocab_size == 0u) {
            sp.vocab_size = cfg.shared_lm_head.rows;
        }
    }

    cfg_  = cfg;
    spec_ = sp;

    tp_shard_active_ = false;
    tp_world_size_   = 1u;
    tp_p2p_active_   = false;
    tp_conv_sharded_ = false;
    tp_world_        = nullptr;
    tp_ranks_.clear();

    if (cfg_.tp_shard_body && cfg_.tp_world != nullptr &&
        cfg_.tp_ranks.size() >= 2u && spec_.n_head_q >= cfg_.tp_ranks.size()) {
        return load_tp_sharded(gguf, io);
    }

    max_ingest_tokens_ = std::max<uint32_t>(
        128u, (cfg_.max_ingest_tokens > 0u) ? cfg_.max_ingest_tokens : kMaxIngestTokens);
    host_fc_active_    = cfg_.host_fc_weight;
    fc_staged_ready_   = false;
    fc_weight_bytes_   = 0u;
    W_fc_host_mapped_  = kernels::WeightTensor{};
    W_fc_staged_       = kernels::WeightTensor{};
    (void)fc_weight_pinned_.free();

    const uint32_t H      = spec_.hidden_size;
    const uint32_t FFN    = spec_.ffn_size;
    const uint32_t Q_DIM  = spec_.n_head_q * spec_.head_dim;
    const uint32_t KV_DIM = spec_.n_head_kv * spec_.head_dim;
    const uint32_t B      = spec_.block_size;
    const uint32_t max_t  = std::max<uint32_t>(B, max_ingest_tokens_);
    const uint32_t n_taps = static_cast<uint32_t>(spec_.target_layers.size());
    const uint32_t n_grp  = spec_.n_conv_groups();

    // 1. Lay out contiguous weights_slab offsets
    uint64_t w_cur = 0u;
    auto reserve_mat = [&](std::string_view name, uint32_t rows, uint32_t cols, bool required, TensorSpan& out_ts) -> core::Status {
        out_ts = TensorSpan{};
        const auto* ti = gguf.find_tensor(name);
        if (ti == nullptr) {
            if (required) {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "DFlash2 missing tensor: " + std::string(name));
            }
            return core::Status::Ok();
        }
        const auto q = kernels::quant_id_from_gguf(ti->quant_type);
        if (!kernels::is_implemented_quant(q) || !kernels::is_quant_compiled(q)) {
            return core::Status::Error(core::ErrorCode::UnsupportedFormat, "DFlash2 uncompiled quant on " + std::string(name));
        }
        out_ts.offset  = w_cur;
        out_ts.rows    = rows;
        out_ts.cols    = cols;
        out_ts.quant   = q;
        out_ts.present = true;
        w_cur += align_up_256_u64(kernels::repacked_matrix_bytes(q, rows, cols));
        return core::Status::Ok();
    };
    auto reserve_f32 = [&](uint32_t count) noexcept -> uint64_t {
        const uint64_t off = w_cur;
        w_cur += align_up_256_u64(static_cast<uint64_t>(count) * sizeof(float));
        return off;
    };

    kernels::QuantId host_fc_quant = kernels::QuantId::Unknown;
    if (host_fc_active_) {
        fc_span_ = TensorSpan{};
        const auto* fci = gguf.find_tensor("fc.weight");
        if (fci == nullptr) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "DFlash2 missing tensor: fc.weight");
        }
        host_fc_quant = kernels::quant_id_from_gguf(fci->quant_type);
        if (!kernels::is_implemented_quant(host_fc_quant) || !kernels::is_quant_compiled(host_fc_quant)) {
            return core::Status::Error(core::ErrorCode::UnsupportedFormat, "DFlash2 uncompiled quant on fc.weight");
        }
        fc_weight_bytes_ = align_up_256_u64(kernels::repacked_matrix_bytes(host_fc_quant, H, n_taps * H));
    } else {
        if (auto st = reserve_mat("fc.weight", H, n_taps * H, true, fc_span_); !st.ok()) return st;
    }
    enc_output_norm_off_ = reserve_f32(H);
    output_norm_off_     = reserve_f32(H);
    if (spec_.has_selector) {
        if (auto st = reserve_mat("selector_hidden.weight", spec_.selector_rank, H, true, selector_hidden_span_); !st.ok()) return st;
    } else {
        selector_hidden_span_ = TensorSpan{};
    }
    if (spec_.has_standalone_embd) {
        const auto* ti = gguf.find_tensor("token_embd.weight");
        if (auto st = reserve_mat("token_embd.weight", static_cast<uint32_t>(ti->dims[1]), H, true, standalone_embd_span_); !st.ok()) return st;
    } else {
        standalone_embd_span_ = TensorSpan{};
    }
    if (spec_.has_standalone_head) {
        const auto* ti = gguf.find_tensor("output.weight");
        if (auto st = reserve_mat("output.weight", static_cast<uint32_t>(ti->dims[1]), H, true, standalone_head_span_); !st.ok()) return st;
    } else {
        standalone_head_span_ = TensorSpan{};
    }

    layer_layouts_.assign(spec_.n_layers, LayerLayout{});
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& lo = layer_layouts_[l];
        lo.attn_norm_off = reserve_f32(H);
        lo.ffn_norm_off  = reserve_f32(H);
        if (gguf.find_tensor(p + "attn_q_norm.weight") != nullptr) {
            lo.has_q_norm = true;
            lo.q_norm_off = reserve_f32(spec_.head_dim);
        }
        if (gguf.find_tensor(p + "attn_k_norm.weight") != nullptr) {
            lo.has_k_norm = true;
            lo.k_norm_off = reserve_f32(spec_.head_dim);
        }
        if (auto st = reserve_mat(p + "attn_q.weight", Q_DIM, H, true, lo.W_q); !st.ok()) return st;
        if (auto st = reserve_mat(p + "attn_k.weight", KV_DIM, H, true, lo.W_k); !st.ok()) return st;
        if (auto st = reserve_mat(p + "attn_v.weight", KV_DIM, H, true, lo.W_v); !st.ok()) return st;
        if (auto st = reserve_mat(p + "attn_output.weight", H, Q_DIM, true, lo.W_o); !st.ok()) return st;
        if (auto st = reserve_mat(p + "ffn_gate.weight", FFN, H, true, lo.W_ffn_gate); !st.ok()) return st;
        if (auto st = reserve_mat(p + "ffn_up.weight", FFN, H, true, lo.W_ffn_up); !st.ok()) return st;
        if (auto st = reserve_mat(p + "ffn_down.weight", H, FFN, true, lo.W_ffn_down); !st.ok()) return st;

        if (gguf.find_tensor(p + "attn_conv_base") != nullptr &&
            gguf.find_tensor(p + "attn_conv_proj.weight") != nullptr) {
            lo.has_attn_conv      = true;
            lo.attn_conv_base_off = reserve_f32(4u * H);
            if (auto st = reserve_mat(p + "attn_conv_proj.weight", 4u * n_grp, H, true, lo.W_attn_conv_proj); !st.ok()) return st;
        }
        if (gguf.find_tensor(p + "ffn_conv_base") != nullptr &&
            gguf.find_tensor(p + "ffn_conv_proj.weight") != nullptr) {
            lo.has_ffn_conv      = true;
            lo.ffn_conv_base_off = reserve_f32(4u * H);
            if (auto st = reserve_mat(p + "ffn_conv_proj.weight", 4u * n_grp, H, true, lo.W_ffn_conv_proj); !st.ok()) return st;
        }
    }
    weights_slab_bytes_ = align_up_256_u64(std::max<uint64_t>(w_cur, 256ull));

    // 2. Compute workspace scratch & KV pool sizes
    swa_ring_blocks_         = spec_.swa_ring_blocks();
    kv_pool_bytes_per_layer_ = kernels::kv_block_bytes(kernels::KvDtype::F16, spec_.n_head_kv, spec_.head_dim) *
                               static_cast<uint64_t>(swa_ring_blocks_);
    const uint32_t lm_rows = standalone_head_span_.present
                                 ? standalone_head_span_.rows
                                 : cfg_.shared_lm_head.rows;
    const uint32_t dec_t = std::max<uint32_t>(B, 16u);
    size_t ingest_g_scr = kernels::gemm_required_scratch_bytes(H, n_taps * H, dec_t);
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_required_scratch_bytes(H, n_taps * H, max_t));
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_required_scratch_bytes(KV_DIM, H, dec_t));
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_required_scratch_bytes(KV_DIM, H, max_t));
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_qkvg_required_scratch_bytes(KV_DIM, KV_DIM, KV_DIM, KV_DIM, H, dec_t));
    ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_qkvg_required_scratch_bytes(KV_DIM, KV_DIM, KV_DIM, 0u, H, dec_t));
    {
        const uint32_t max_kv_mats = std::min<uint32_t>(spec_.n_layers * 2u, kernels::kMaxMultiGemmMats);
        std::vector<uint32_t> kv_rows(max_kv_mats, KV_DIM);
        ingest_g_scr = std::max(ingest_g_scr, kernels::gemm_multi_required_scratch_bytes(kv_rows, H, dec_t));
    }
    size_t draft_g_scr = kernels::gemm_qkvg_required_scratch_bytes(Q_DIM, KV_DIM, KV_DIM, 0u, H, B);
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(H, Q_DIM, B));
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_swiglu_required_scratch_bytes(FFN, H, B));
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(H, FFN, B));
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(4u * n_grp, H, B));
    draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(lm_rows, H, B));
    if (spec_.has_selector) {
        draft_g_scr = std::max(draft_g_scr, kernels::gemm_required_scratch_bytes(spec_.selector_rank, H, B));
    }
    ingest_gemm_scratch_b_ = std::max<size_t>(ingest_g_scr, 256u);
    gemm_scratch_b_        = std::max<size_t>(draft_g_scr, 256u);
    fa2_scratch_b_   = std::max<size_t>(
        kernels::paged_attention_required_scratch_bytes(
            B, spec_.n_head_q, spec_.head_dim, spec_.sliding_window + B, dflash_wmma_fa2_splits(spec_)),
        256u);
    vtopk_scratch_b_ = std::max<size_t>(
        kernels::vtopk_local_required_scratch_bytes(B, lm_rows),
        256u);

    // Dry-run bind_workspace_pointers(nullptr) to measure exact workspace_slab_bytes_!
    workspace_slab_bytes_ = 0u;
    bind_workspace_pointers(nullptr);

    // 3. Repack all weights into pinned host staging shadow (used for H2D + --spec-prefill-evict!)
    auto shadow_res = runtime::HipPinnedBuffer::allocate(static_cast<size_t>(weights_slab_bytes_));
    if (!shadow_res.ok()) {
        return shadow_res.status();
    }
    runtime::HipPinnedBuffer staging_shadow = std::move(shadow_res.value());
    auto* host_slab = staging_shadow.host_as<uint8_t>();
    std::memset(host_slab, 0, static_cast<size_t>(weights_slab_bytes_));

    std::vector<uint8_t> raw_buf;
    if (host_fc_active_) {
        auto fc_pin = runtime::HipPinnedBuffer::allocate(
            static_cast<size_t>(fc_weight_bytes_), runtime::kDefaultPinnedMallocFlags);
        if (!fc_pin.ok()) {
            return fc_pin.status();
        }
        fc_weight_pinned_ = std::move(fc_pin.value());
        if (auto st = repack_matrix_into_host_slab(
                gguf, io, "fc.weight", H, n_taps * H, host_fc_quant,
                fc_weight_pinned_.host_as<uint8_t>(), raw_buf); !st.ok()) {
            return st;
        }
        const float fc_fp8_scale = kernels::compute_tile32x256_fp8_w_scale(
            host_fc_quant,
            std::span<const uint8_t>(
                fc_weight_pinned_.host_as<uint8_t>(),
                static_cast<size_t>(kernels::repacked_matrix_bytes(host_fc_quant, H, n_taps * H))),
            H, n_taps * H);
        W_fc_host_mapped_ = kernels::WeightTensor::make_repacked(
            fc_weight_pinned_.device_ptr(), H, n_taps * H, host_fc_quant);
        W_fc_host_mapped_.fp8_w_scale = fc_fp8_scale;
        if (cfg_.fc_stage_vram_ptr != nullptr && cfg_.fc_stage_vram_bytes >= fc_weight_bytes_) {
            W_fc_staged_ = kernels::WeightTensor::make_repacked(
                cfg_.fc_stage_vram_ptr, H, n_taps * H, host_fc_quant);
            W_fc_staged_.fp8_w_scale = fc_fp8_scale;
        }
    } else {
        if (auto st = repack_matrix_into_host_slab(gguf, io, "fc.weight", fc_span_.rows, fc_span_.cols, fc_span_.quant, host_slab + fc_span_.offset, raw_buf); !st.ok()) return st;
    }
    if (auto st = load_norm_into_host_slab(gguf, io, "enc.output_norm.weight", H, host_slab + enc_output_norm_off_, raw_buf); !st.ok()) return st;
    if (auto st = load_norm_into_host_slab(gguf, io, "output_norm.weight", H, host_slab + output_norm_off_, raw_buf); !st.ok()) return st;
    if (selector_hidden_span_.present) {
        if (auto st = repack_matrix_into_host_slab(gguf, io, "selector_hidden.weight", selector_hidden_span_.rows, selector_hidden_span_.cols, selector_hidden_span_.quant, host_slab + selector_hidden_span_.offset, raw_buf); !st.ok()) return st;
    }
    if (standalone_embd_span_.present) {
        if (auto st = repack_matrix_into_host_slab(gguf, io, "token_embd.weight", standalone_embd_span_.rows, standalone_embd_span_.cols, standalone_embd_span_.quant, host_slab + standalone_embd_span_.offset, raw_buf); !st.ok()) return st;
    }
    if (standalone_head_span_.present) {
        if (auto st = repack_matrix_into_host_slab(gguf, io, "output.weight", standalone_head_span_.rows, standalone_head_span_.cols, standalone_head_span_.quant, host_slab + standalone_head_span_.offset, raw_buf); !st.ok()) return st;
    }

    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto& lo = layer_layouts_[l];
        if (auto st = load_norm_into_host_slab(gguf, io, p + "attn_norm.weight", H, host_slab + lo.attn_norm_off, raw_buf); !st.ok()) return st;
        if (auto st = load_norm_into_host_slab(gguf, io, p + "ffn_norm.weight", H, host_slab + lo.ffn_norm_off, raw_buf); !st.ok()) return st;
        if (lo.has_q_norm) {
            if (auto st = load_norm_into_host_slab(gguf, io, p + "attn_q_norm.weight", spec_.head_dim, host_slab + lo.q_norm_off, raw_buf); !st.ok()) return st;
        }
        if (lo.has_k_norm) {
            if (auto st = load_norm_into_host_slab(gguf, io, p + "attn_k_norm.weight", spec_.head_dim, host_slab + lo.k_norm_off, raw_buf); !st.ok()) return st;
        }
        if (auto st = repack_matrix_into_host_slab(gguf, io, p + "attn_q.weight", lo.W_q.rows, lo.W_q.cols, lo.W_q.quant, host_slab + lo.W_q.offset, raw_buf); !st.ok()) return st;
        if (auto st = repack_matrix_into_host_slab(gguf, io, p + "attn_k.weight", lo.W_k.rows, lo.W_k.cols, lo.W_k.quant, host_slab + lo.W_k.offset, raw_buf); !st.ok()) return st;
        if (auto st = repack_matrix_into_host_slab(gguf, io, p + "attn_v.weight", lo.W_v.rows, lo.W_v.cols, lo.W_v.quant, host_slab + lo.W_v.offset, raw_buf); !st.ok()) return st;
        if (auto st = repack_matrix_into_host_slab(gguf, io, p + "attn_output.weight", lo.W_o.rows, lo.W_o.cols, lo.W_o.quant, host_slab + lo.W_o.offset, raw_buf); !st.ok()) return st;
        if (auto st = repack_matrix_into_host_slab(gguf, io, p + "ffn_gate.weight", lo.W_ffn_gate.rows, lo.W_ffn_gate.cols, lo.W_ffn_gate.quant, host_slab + lo.W_ffn_gate.offset, raw_buf); !st.ok()) return st;
        if (auto st = repack_matrix_into_host_slab(gguf, io, p + "ffn_up.weight", lo.W_ffn_up.rows, lo.W_ffn_up.cols, lo.W_ffn_up.quant, host_slab + lo.W_ffn_up.offset, raw_buf); !st.ok()) return st;
        if (auto st = repack_matrix_into_host_slab(gguf, io, p + "ffn_down.weight", lo.W_ffn_down.rows, lo.W_ffn_down.cols, lo.W_ffn_down.quant, host_slab + lo.W_ffn_down.offset, raw_buf); !st.ok()) return st;
        if (lo.has_attn_conv) {
            if (auto st = load_norm_into_host_slab(gguf, io, p + "attn_conv_base", 4u * H, host_slab + lo.attn_conv_base_off, raw_buf); !st.ok()) return st;
            if (auto st = repack_matrix_into_host_slab(gguf, io, p + "attn_conv_proj.weight", lo.W_attn_conv_proj.rows, lo.W_attn_conv_proj.cols, lo.W_attn_conv_proj.quant, host_slab + lo.W_attn_conv_proj.offset, raw_buf); !st.ok()) return st;
        }
        if (lo.has_ffn_conv) {
            if (auto st = load_norm_into_host_slab(gguf, io, p + "ffn_conv_base", 4u * H, host_slab + lo.ffn_conv_base_off, raw_buf); !st.ok()) return st;
            if (auto st = repack_matrix_into_host_slab(gguf, io, p + "ffn_conv_proj.weight", lo.W_ffn_conv_proj.rows, lo.W_ffn_conv_proj.cols, lo.W_ffn_conv_proj.quant, host_slab + lo.W_ffn_conv_proj.offset, raw_buf); !st.ok()) return st;
        }
    }

    auto compute_span_scale = [&](TensorSpan& ts) noexcept {
        if (!ts.present) {
            return;
        }
        const uint64_t bytes = kernels::repacked_matrix_bytes(ts.quant, ts.rows, ts.cols);
        ts.fp8_w_scale = kernels::compute_tile32x256_fp8_w_scale(
            ts.quant,
            std::span<const uint8_t>(host_slab + ts.offset, static_cast<size_t>(bytes)),
            ts.rows, ts.cols);
    };
    if (!host_fc_active_) {
        compute_span_scale(fc_span_);
    }
    compute_span_scale(selector_hidden_span_);
    compute_span_scale(standalone_embd_span_);
    compute_span_scale(standalone_head_span_);
    for (auto& lo : layer_layouts_) {
        compute_span_scale(lo.W_q);
        compute_span_scale(lo.W_k);
        compute_span_scale(lo.W_v);
        compute_span_scale(lo.W_o);
        compute_span_scale(lo.W_ffn_gate);
        compute_span_scale(lo.W_ffn_up);
        compute_span_scale(lo.W_ffn_down);
        compute_span_scale(lo.W_attn_conv_proj);
        compute_span_scale(lo.W_ffn_conv_proj);
    }

    // 4. Load selector codebooks into HipPinnedBuffer (0 MiB VRAM by default; optional VRAM)
    if (spec_.has_selector) {
        const auto* pi = gguf.find_tensor("selector_predecessor.weight");
        const auto* si = gguf.find_tensor("selector_successor.weight");
        const bool force_bf16 =
            (pi->quant_type != si->quant_type) ||
            (pi->quant_type != core::GgufQuantType::BF16 && pi->quant_type != core::GgufQuantType::F16);
        bool pred_bf16 = true;
        bool succ_bf16 = true;
        std::vector<uint8_t> pred_bytes;
        std::vector<uint8_t> succ_bytes;
        if (auto st = load_selector_codebook_bytes(gguf, io, *pi, force_bf16, pred_bf16, pred_bytes, raw_buf); !st.ok()) {
            return st;
        }
        if (auto st = load_selector_codebook_bytes(gguf, io, *si, force_bf16, succ_bf16, succ_bytes, raw_buf); !st.ok()) {
            return st;
        }
        if (pred_bytes.size() != succ_bytes.size() || pred_bf16 != succ_bf16) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "DFlash2: selector predecessor/successor codebook size or dtype mismatch");
        }
        codebook_is_bf16_     = pred_bf16;
        const size_t cb_bytes = pred_bytes.size();

        if (cfg_.selector_codebooks_in_vram) {
            auto pb = runtime::HipDeviceBuffer::allocate(cb_bytes, cfg_.device_id);
            auto sb = runtime::HipDeviceBuffer::allocate(cb_bytes, cfg_.device_id);
            if (!pb.ok()) return pb.status();
            if (!sb.ok()) return sb.status();
            if (auto st = pb.value().copy_from_host(pred_bytes.data(), cb_bytes); !st.ok()) return st;
            if (auto st = sb.value().copy_from_host(succ_bytes.data(), cb_bytes); !st.ok()) return st;
            pred_codebook_vram_ = std::move(pb.value());
            succ_codebook_vram_ = std::move(sb.value());
        } else {
            auto pp   = runtime::HipPinnedBuffer::allocate(cb_bytes, runtime::kDefaultPinnedMallocFlags);
            auto sp_b = runtime::HipPinnedBuffer::allocate(cb_bytes, runtime::kDefaultPinnedMallocFlags);
            if (!pp.ok()) return pp.status();
            if (!sp_b.ok()) return sp_b.status();
            std::memcpy(pp.value().host_ptr(), pred_bytes.data(), cb_bytes);
            std::memcpy(sp_b.value().host_ptr(), succ_bytes.data(), cb_bytes);
            pred_codebook_pinned_ = std::move(pp.value());
            succ_codebook_pinned_ = std::move(sp_b.value());
        }
    }

    // 5. Lease weights + workspace from target's VramArena::DynamicPool (or private owned_arena_)
    if (cfg_.vram_arena != nullptr) {
        active_arena_ = cfg_.vram_arena;
    } else {
        const uint64_t dyn_need = weights_slab_bytes_ + workspace_slab_bytes_ + 65536ull;
        runtime::VramBudgetRequest breq{};
        breq.static_weights_bytes     = 256ull;
        breq.state_and_kv_bytes       = 256ull;
        breq.activation_scratch_bytes = 256ull;
        breq.min_dynamic_pool_bytes   = dyn_need;
        breq.vram_reserve_bytes       = 65536ull;
        breq.total_vram_bytes         = dyn_need + 131072ull;
        auto b_res = runtime::VramZonePlanner::plan(breq);
        if (!b_res.ok()) return b_res.status();
        auto a_res = runtime::VramArena::create(cfg_.device_id, b_res.value());
        if (!a_res.ok()) return a_res.status();
        owned_arena_  = std::move(a_res.value());
        active_arena_ = &owned_arena_;
    }

    runtime::LeaseRequest w_req{};
    w_req.owner_kind = runtime::LeaseOwnerKind::DrafterWeights;
    w_req.bytes      = weights_slab_bytes_;
    w_req.align      = 256ull;
    w_req.priority   = 10;
    w_req.evictable  = true;
    auto wl_res = active_arena_->try_lease_dynamic(w_req);
    if (!wl_res.ok()) {
        return wl_res.status();
    }
    weights_lease_ = std::move(wl_res.value());

    runtime::LeaseRequest ws_req{};
    ws_req.owner_kind = runtime::LeaseOwnerKind::DrafterWeights;
    ws_req.bytes      = workspace_slab_bytes_;
    ws_req.align      = 256ull;
    ws_req.priority   = 10;
    ws_req.evictable  = true;
    auto wsl_res = active_arena_->try_lease_dynamic(ws_req);
    if (!wsl_res.ok()) {
        weights_lease_.release();
        return wsl_res.status();
    }
    workspace_lease_ = std::move(wsl_res.value());

    // Upload weights slab once to GPU DynamicPool lease
    {
        auto guard = runtime::HipDeviceGuard::make(cfg_.device_id);
        if (!guard.ok()) return guard.status();
        hipError_t err = hipMemcpy(
            weights_lease_.data(),
            staging_shadow.host_ptr(),
            static_cast<size_t>(weights_slab_bytes_),
            hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "DFlash2Drafter: hipMemcpy(weights_slab)", cfg_.device_id);
        }
    }

    if (cfg_.evict_for_prefill_enabled) {
        weights_shadow_pinned_ = std::move(staging_shadow);
    }

    bind_weight_pointers(weights_lease_.as<uint8_t>());
    bind_workspace_pointers(workspace_lease_.as<uint8_t>());

    // 6. Allocate static StepParams, CoherentMailbox, and coherent pinned readbacks
    auto sp_buf = runtime::StepParamsBuffer::create(cfg_.device_id, true);
    if (!sp_buf.ok()) return sp_buf.status();
    step_params_ = std::move(sp_buf.value());

    auto isp_buf = runtime::StepParamsBuffer::create(cfg_.device_id, true);
    if (!isp_buf.ok()) return isp_buf.status();
    ingest_step_params_ = std::move(isp_buf.value());

    auto mb = runtime::CoherentMailboxBuffer::create();
    if (!mb.ok()) return mb.status();
    mailbox_ = std::move(mb.value());
    mailbox_.reset_seq(0u);

    const uint32_t n_draft = B - 1u;
    auto u_pin = runtime::HipPinnedBuffer::allocate(
        static_cast<size_t>(n_draft) * sizeof(kernels::VTopKRow),
        runtime::kCoherentPinnedMallocFlags);
    if (!u_pin.ok()) return u_pin.status();
    unary_vtopk_pinned_ = std::move(u_pin.value());

    const uint32_t K = spec_.selector_top_k;
    auto sc_pin = runtime::HipPinnedBuffer::allocate(
        std::max<size_t>(64u, static_cast<size_t>(n_draft) * K * K * sizeof(float)),
        runtime::kCoherentPinnedMallocFlags);
    if (!sc_pin.ok()) return sc_pin.status();
    selector_scores_pinned_ = std::move(sc_pin.value());

    // Layout of ingest_meta_pinned_ (spatially disjoint so back-to-back multi-chunk prefill taps
    // and single-chunk header/decode taps NEVER clobber each other while queued asynchronously!):
    //   Region A [0, 2048): 2-slot ping-pong (1024B/slot) for fast n_tokens <= 16 ingest:
    //     [+0..255]: accepted_slots, [+256..511]: tap_ptrs, [+512..1023]: StepParams staging
    //   Region B [2048, im_bytes): multi-chunk n_tokens > 16 ingest tap_table + slots staging
    static_assert(sizeof(runtime::StepParams) <= 512u, "StepParams exceeds fast ingest staging slot");
    constexpr size_t kMultiIngestMetaOffset = 2048u;
    const size_t im_bytes = std::max<size_t>(
        4096u,
        kMultiIngestMetaOffset +
        static_cast<size_t>(swa_ring_blocks_) * sizeof(int32_t) +
        static_cast<size_t>(n_taps) * sizeof(const uint16_t*) +
        static_cast<size_t>(max_ingest_tokens_) * sizeof(int32_t) + 256u);
    auto im_pin = runtime::HipPinnedBuffer::allocate(im_bytes, runtime::kCoherentPinnedMallocFlags);
    if (!im_pin.ok()) return im_pin.status();
    ingest_meta_pinned_ = std::move(im_pin.value());

    auto bt_pin = runtime::HipPinnedBuffer::allocate(
        std::max<size_t>(64u, static_cast<size_t>(swa_ring_blocks_) * sizeof(int32_t)));
    if (!bt_pin.ok()) return bt_pin.status();
    bt_staging_pinned_ = std::move(bt_pin.value());
    {
        auto* bt_h = bt_staging_pinned_.host_as<int32_t>();
        for (uint32_t i = 0u; i < swa_ring_blocks_; ++i) {
            bt_h[i] = static_cast<int32_t>(i);
        }
    }

    if (auto st = init_workspace_static_tables(nullptr); !st.ok()) {
        return st;
    }

    // 7. Optional multi-rank TP>=2 split-row LM head state (0 MiB duplicate weight VRAM!)
    tp_lm_active_ = false;
    tp_peer_lm_ranks_.clear();
    if (!standalone_head_span_.present && cfg_.tp_lm_head_ranks.size() >= 2u) {
        const uint32_t world = static_cast<uint32_t>(cfg_.tp_lm_head_ranks.size());
        tp_rank0_vocab_offset_ = cfg_.tp_lm_head_ranks[0].vocab_offset;

        auto ev0 = runtime::HipEvent::create(cfg_.device_id);
        if (!ev0.ok()) return ev0.status();
        tp_hidden_ready_event_ = std::move(ev0.value());

        auto part_pin = runtime::HipPinnedBuffer::allocate(
            static_cast<size_t>(world) * n_draft * sizeof(kernels::VTopKRow),
            runtime::kCoherentPinnedMallocFlags);
        if (!part_pin.ok()) return part_pin.status();
        tp_vtopk_partials_pinned_ = std::move(part_pin.value());

        auto ptr_pin = runtime::HipPinnedBuffer::allocate(
            static_cast<size_t>(world) * sizeof(const kernels::VTopKRow*),
            runtime::kCoherentPinnedMallocFlags);
        if (!ptr_pin.ok()) return ptr_pin.status();
        tp_vtopk_ptrs_pinned_ = std::move(ptr_pin.value());
        {
            auto* ptrs = tp_vtopk_ptrs_pinned_.host_as<const kernels::VTopKRow*>();
            auto* base_dev = tp_vtopk_partials_pinned_.device_as<const kernels::VTopKRow>();
            for (uint32_t r = 0u; r < world; ++r) {
                ptrs[r] = base_dev + static_cast<size_t>(r) * n_draft;
            }
        }

        tp_peer_lm_ranks_.reserve(world - 1u);
        for (uint32_t r = 1u; r < world; ++r) {
            const auto& rk = cfg_.tp_lm_head_ranks[r];
            if (!rk.W_lm_head.valid() || rk.W_lm_head.cols != H || rk.stream == nullptr) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "DFlash2Drafter::load: invalid tp_lm_head_ranks entry");
            }
            TpPeerLmState ps{};
            ps.device_id       = rk.device_id;
            ps.W_lm_head       = rk.W_lm_head;
            ps.vocab_offset    = rk.vocab_offset;
            ps.stream          = rk.stream;
            ps.gemm_scratch_b  = std::max<size_t>(
                256u, kernels::gemm_required_scratch_bytes(rk.W_lm_head.rows, H, n_draft));
            ps.vtopk_scratch_b = std::max<size_t>(
                256u, kernels::vtopk_local_required_scratch_bytes(n_draft, rk.W_lm_head.rows));

            const uint64_t h_bytes = align_up_256_u64(static_cast<uint64_t>(n_draft) * H * sizeof(uint16_t));
            const uint64_t l_bytes = align_up_256_u64(static_cast<uint64_t>(n_draft) * rk.W_lm_head.rows * sizeof(float));
            const uint64_t g_bytes = align_up_256_u64(ps.gemm_scratch_b);
            const uint64_t v_bytes = align_up_256_u64(ps.vtopk_scratch_b);
            auto slab = runtime::HipDeviceBuffer::allocate(
                static_cast<size_t>(h_bytes + l_bytes + g_bytes + v_bytes), rk.device_id);
            if (!slab.ok()) return slab.status();
            ps.scratch_slab = std::move(slab.value());
            auto* b = ps.scratch_slab.as<uint8_t>();
            ps.hidden_f16_dev = b;
            ps.logits_f32_dev = reinterpret_cast<float*>(b + h_bytes);
            ps.gemm_scratch   = b + h_bytes + l_bytes;
            ps.vtopk_scratch  = b + h_bytes + l_bytes + g_bytes;

            auto ev = runtime::HipEvent::create(rk.device_id);
            if (!ev.ok()) return ev.status();
            ps.done_event = std::move(ev.value());

            tp_peer_lm_ranks_.push_back(std::move(ps));
        }
        tp_lm_active_ = true;
    }

    graph_cache_         = runtime::GraphCache(cfg_.enable_graphs);
    resolved_tap_layers_ = spec_.resolved_tap_layers();
    ctx_len_             = 0u;
    draft_step_seq_ = 0u;
    evicted_        = false;
    loaded_         = true;

    // Eagerly preload drafter HIP code objects (.hsaco) during load() to eliminate first-step lazy load stalls.
    if (auto s_res = runtime::HipStream::create(cfg_.device_id, runtime::StreamKind::PrimaryCompute, true); s_res.ok()) {
        const auto& strm = s_res.value();
        std::vector<kernels::QuantId> used_quants;
        auto add_q = [&](kernels::QuantId q) {
            if (q == kernels::QuantId::Unknown) return;
            if (std::find(used_quants.begin(), used_quants.end(), q) == used_quants.end()) {
                used_quants.push_back(q);
            }
        };
        add_q(W_fc_.quant);
        add_q(W_selector_hidden_.quant);
        add_q(W_embd_active_.quant);
        add_q(W_lm_head_active_.quant);
        for (const auto& l : layers_) {
            add_q(l.W_q.quant);
            add_q(l.W_k.quant);
            add_q(l.W_v.quant);
            add_q(l.W_o.quant);
            add_q(l.W_ffn_gate.quant);
            add_q(l.W_ffn_up.quant);
            add_q(l.W_ffn_down.quant);
            add_q(l.W_attn_conv_proj.quant);
            add_q(l.W_ffn_conv_proj.quant);
        }
        (void)detail::hip_preload_dflash2_module(strm);
        (void)kernels::preload_fused_ops_module(strm);
        (void)kernels::preload_paged_attention_module(strm, kernels::KvDtype::F16);
        (void)kernels::preload_tp_sampler_module(strm);
        (void)kernels::preload_splitk_reduce_module(strm);
        for (kernels::QuantId q : used_quants) {
            (void)kernels::preload_quant_module(strm, q);
        }
        (void)strm.synchronize();
    }
    return core::Status::Ok();
#endif
}

core::Status DFlash2Drafter::load_tp_sharded(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)gguf; (void)io;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "DFlash2Drafter::load_tp_sharded requires VALINOR_ENABLE_HIP=ON");
#else
    const uint32_t world_size = static_cast<uint32_t>(cfg_.tp_ranks.size());
    if (cfg_.tp_world == nullptr || world_size < 2u || cfg_.tp_world->world_size() != world_size) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "DFlash2Drafter::load_tp_sharded: tp_world/tp_ranks mismatch");
    }

    const uint32_t H      = spec_.hidden_size;
    const uint32_t FFN    = spec_.ffn_size;
    const uint32_t B      = spec_.block_size;
    const uint32_t max_t  = std::max<uint32_t>(B, kMaxIngestTokens);
    const uint32_t n_taps = static_cast<uint32_t>(spec_.target_layers.size());
    const uint32_t n_grp  = spec_.n_conv_groups();
    const uint32_t n_draft = B - 1u;

    for (uint32_t r = 0u; r < world_size; ++r) {
        const auto& rc = cfg_.tp_ranks[r];
        if (rc.stream == nullptr || !rc.stream->valid()) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "DFlash2Drafter::load_tp_sharded: invalid stream on rank " + std::to_string(r));
        }
        if (!spec_.has_standalone_embd && (!rc.shared_token_embd.valid() || rc.shared_token_embd.cols != H)) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "DFlash2Drafter::load_tp_sharded: invalid shared_token_embd on rank " + std::to_string(r));
        }
        if (!spec_.has_standalone_head && (!rc.shared_lm_head.valid() || rc.shared_lm_head.cols != H)) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "DFlash2Drafter::load_tp_sharded: invalid shared_lm_head on rank " + std::to_string(r));
        }
    }

    std::vector<double> weights = cfg_.tp_world->config().shard_weights();
    if (weights.size() != world_size) {
        weights.assign(world_size, 1.0 / static_cast<double>(world_size));
    }

    auto kv_map_res = runtime::compute_kv_head_mapping(spec_.n_head_q, spec_.n_head_kv, world_size);
    if (!kv_map_res.ok()) {
        return kv_map_res.status();
    }
    const auto& kv_map = kv_map_res.value();

    // Determine column shard alignment for fc.weight and FFN based on GGUF quant block sizes.
    uint32_t fc_align = 1u;
    if (const auto* fc_ti = gguf.find_tensor("fc.weight")) {
        const uint32_t bs = kernels::gguf_quant_block_size(kernels::quant_id_from_gguf(fc_ti->quant_type));
        if (bs > 0u && (n_taps * H) >= world_size * bs) {
            fc_align = bs;
        }
    }
    auto fc_shards_res = runtime::compute_calibrated_shards(n_taps * H, fc_align, weights);
    if (!fc_shards_res.ok()) {
        return fc_shards_res.status();
    }
    const auto& fc_shards = fc_shards_res.value();

    uint32_t ffn_align = 32u;
    if (const auto* dn_ti = gguf.find_tensor("blk.0.ffn_down.weight")) {
        const uint32_t bs = std::max<uint32_t>(32u, kernels::gguf_quant_block_size(kernels::quant_id_from_gguf(dn_ti->quant_type)));
        if (FFN >= world_size * bs) {
            ffn_align = bs;
        }
    }
    auto ffn_shards_res = runtime::compute_calibrated_shards(FFN, ffn_align, weights);
    if (!ffn_shards_res.ok()) {
        return ffn_shards_res.status();
    }
    const auto& ffn_shards = ffn_shards_res.value();

    tp_conv_sharded_ = (4u * n_grp >= 32u * world_size);
    std::vector<runtime::ShardRange> conv_shards(world_size, runtime::ShardRange{0u, 4u * n_grp});
    if (tp_conv_sharded_) {
        auto cs_res = runtime::compute_calibrated_shards(4u * n_grp, 32u, weights);
        if (!cs_res.ok()) {
            tp_conv_sharded_ = false;
        } else {
            conv_shards = std::move(cs_res.value());
        }
    }

    std::vector<runtime::ShardRange> head_shards(world_size);
    if (spec_.has_standalone_head) {
        const auto* h_ti = gguf.find_tensor("output.weight");
        const uint32_t h_rows = static_cast<uint32_t>(h_ti->dims[1]);
        const uint32_t h_align = (h_rows >= 32u * world_size) ? 32u : 1u;
        auto hs_res = runtime::compute_calibrated_shards(h_rows, h_align, weights);
        if (!hs_res.ok()) {
            return hs_res.status();
        }
        head_shards = std::move(hs_res.value());
    }

    swa_ring_blocks_ = spec_.swa_ring_blocks();
    tp_world_        = cfg_.tp_world;
    tp_world_size_   = world_size;
    tp_p2p_active_   = (world_size == 2u) &&
                       tp_world_->p2p_available() &&
                       !tp_world_->config().same_gpu_virtual &&
                       !tp_world_->config().is_cross_gen();

    tp_ranks_.clear();
    tp_ranks_.resize(world_size);

    // 1. Lay out per-rank weight & workspace slabs
    for (uint32_t r = 0u; r < world_size; ++r) {
        const auto& rc = cfg_.tp_ranks[r];
        auto&       rk = tp_ranks_[r];
        rk.rank                = r;
        rk.device_id           = rc.device_id;
        rk.stream              = rc.stream;
        rk.shared_token_embd   = rc.shared_token_embd;
        rk.shared_lm_head      = rc.shared_lm_head;
        rk.vocab_offset        = spec_.has_standalone_head ? static_cast<uint32_t>(head_shards[r].start) : rc.vocab_offset;
        rk.tap_bufs_dev        = rc.tap_bufs_dev;
        rk.header_tap_bufs_dev = rc.header_tap_bufs_dev;
        rk.fc_col_shard        = fc_shards[r];
        rk.kv_assign           = kv_map.ranks[r];
        rk.ffn_shard           = ffn_shards[r];
        rk.conv_row_shard      = conv_shards[r];
        rk.standalone_head_shard = head_shards[r];

        const uint32_t Q_DIM_local  = rk.kv_assign.q_head_count * spec_.head_dim;
        const uint32_t KV_DIM_local = rk.kv_assign.kv_head_count * spec_.head_dim;
        const uint32_t FFN_local    = static_cast<uint32_t>(rk.ffn_shard.count());
        const uint32_t FC_cols      = static_cast<uint32_t>(rk.fc_col_shard.count());
        const uint32_t conv_rows    = static_cast<uint32_t>(rk.conv_row_shard.count());

        uint64_t w_cur = 0u;
        auto reserve_mat = [&](std::string_view name, uint32_t rows, uint32_t cols, bool required,
                               bool col_sliced, uint32_t col_start, TensorSpan& out_ts) -> core::Status {
            out_ts = TensorSpan{};
            const auto* ti = gguf.find_tensor(name);
            if (ti == nullptr) {
                if (required) {
                    return core::Status::Error(core::ErrorCode::CorruptFormat, "DFlash2 missing tensor: " + std::string(name));
                }
                return core::Status::Ok();
            }
            auto q = kernels::quant_id_from_gguf(ti->quant_type);
            if (!kernels::is_implemented_quant(q) || !kernels::is_quant_compiled(q)) {
                return core::Status::Error(core::ErrorCode::UnsupportedFormat, "DFlash2 uncompiled quant on " + std::string(name));
            }
            if (col_sliced) {
                q = effective_dflash_col_slice_quant(q, col_start, cols);
                if (!kernels::is_quant_compiled(q)) {
                    return core::Status::Error(core::ErrorCode::UnsupportedFormat, "DFlash2 F16 quant not compiled");
                }
            }
            out_ts.offset  = w_cur;
            out_ts.rows    = rows;
            out_ts.cols    = cols;
            out_ts.quant   = q;
            out_ts.present = true;
            w_cur += align_up_256_u64(kernels::repacked_matrix_bytes(q, rows, cols));
            return core::Status::Ok();
        };
        auto reserve_f32 = [&](uint32_t count) noexcept -> uint64_t {
            const uint64_t off = w_cur;
            w_cur += align_up_256_u64(static_cast<uint64_t>(count) * sizeof(float));
            return off;
        };

        if (auto st = reserve_mat("fc.weight", H, FC_cols, true, true,
                                  static_cast<uint32_t>(rk.fc_col_shard.start), rk.fc_span); !st.ok()) return st;
        rk.enc_output_norm_off = reserve_f32(H);
        rk.output_norm_off     = reserve_f32(H);
        if (spec_.has_selector && r == 0u) {
            if (auto st = reserve_mat("selector_hidden.weight", spec_.selector_rank, H, true,
                                      false, 0u, rk.selector_hidden_span); !st.ok()) return st;
        }
        if (spec_.has_standalone_embd) {
            const auto* ti = gguf.find_tensor("token_embd.weight");
            if (auto st = reserve_mat("token_embd.weight", static_cast<uint32_t>(ti->dims[1]), H, true,
                                      false, 0u, rk.standalone_embd_span); !st.ok()) return st;
        }
        if (spec_.has_standalone_head) {
            if (auto st = reserve_mat("output.weight", static_cast<uint32_t>(rk.standalone_head_shard.count()), H, true,
                                      false, 0u, rk.standalone_head_span); !st.ok()) return st;
        }

        rk.layer_layouts.assign(spec_.n_layers, LayerLayout{});
        const uint32_t q_col_start = rk.kv_assign.q_head_start * spec_.head_dim;
        for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& lo = rk.layer_layouts[l];
            lo.attn_norm_off = reserve_f32(H);
            lo.ffn_norm_off  = reserve_f32(H);
            if (gguf.find_tensor(p + "attn_q_norm.weight") != nullptr) {
                lo.has_q_norm = true;
                lo.q_norm_off = reserve_f32(spec_.head_dim);
            }
            if (gguf.find_tensor(p + "attn_k_norm.weight") != nullptr) {
                lo.has_k_norm = true;
                lo.k_norm_off = reserve_f32(spec_.head_dim);
            }
            if (auto st = reserve_mat(p + "attn_q.weight", Q_DIM_local, H, true, false, 0u, lo.W_q); !st.ok()) return st;
            if (auto st = reserve_mat(p + "attn_k.weight", KV_DIM_local, H, true, false, 0u, lo.W_k); !st.ok()) return st;
            if (auto st = reserve_mat(p + "attn_v.weight", KV_DIM_local, H, true, false, 0u, lo.W_v); !st.ok()) return st;
            if (auto st = reserve_mat(p + "attn_output.weight", H, Q_DIM_local, true, true, q_col_start, lo.W_o); !st.ok()) return st;
            if (auto st = reserve_mat(p + "ffn_gate.weight", FFN_local, H, true, false, 0u, lo.W_ffn_gate); !st.ok()) return st;
            if (auto st = reserve_mat(p + "ffn_up.weight", FFN_local, H, true, false, 0u, lo.W_ffn_up); !st.ok()) return st;
            if (auto st = reserve_mat(p + "ffn_down.weight", H, FFN_local, true, true,
                                      static_cast<uint32_t>(rk.ffn_shard.start), lo.W_ffn_down); !st.ok()) return st;

            if (gguf.find_tensor(p + "attn_conv_base") != nullptr &&
                gguf.find_tensor(p + "attn_conv_proj.weight") != nullptr) {
                lo.has_attn_conv      = true;
                lo.attn_conv_base_off = reserve_f32(4u * H);
                if (auto st = reserve_mat(p + "attn_conv_proj.weight", conv_rows, H, true,
                                          false, 0u, lo.W_attn_conv_proj); !st.ok()) return st;
            }
            if (gguf.find_tensor(p + "ffn_conv_base") != nullptr &&
                gguf.find_tensor(p + "ffn_conv_proj.weight") != nullptr) {
                lo.has_ffn_conv      = true;
                lo.ffn_conv_base_off = reserve_f32(4u * H);
                if (auto st = reserve_mat(p + "ffn_conv_proj.weight", conv_rows, H, true,
                                          false, 0u, lo.W_ffn_conv_proj); !st.ok()) return st;
            }
        }
        rk.weights_slab_bytes = align_up_256_u64(std::max<uint64_t>(w_cur, 256ull));

        rk.kv_pool_bytes_per_layer =
            kernels::kv_block_bytes(kernels::KvDtype::F16, rk.kv_assign.kv_head_count, spec_.head_dim) *
            static_cast<uint64_t>(swa_ring_blocks_);
        const uint32_t lm_rows = rk.standalone_head_span.present
                                     ? rk.standalone_head_span.rows
                                     : rk.shared_lm_head.rows;
        const uint32_t dec_t = std::max<uint32_t>(B, 16u);
        size_t g_scr = kernels::gemm_required_scratch_bytes(H, FC_cols, dec_t);
        g_scr = std::max(g_scr, kernels::gemm_required_scratch_bytes(H, FC_cols, max_t));
        g_scr = std::max(g_scr, kernels::gemm_required_scratch_bytes(KV_DIM_local, H, dec_t));
        g_scr = std::max(g_scr, kernels::gemm_required_scratch_bytes(KV_DIM_local, H, max_t));
        g_scr = std::max(g_scr, kernels::gemm_qkvg_required_scratch_bytes(KV_DIM_local, KV_DIM_local, KV_DIM_local, KV_DIM_local, H, dec_t));
        g_scr = std::max(g_scr, kernels::gemm_qkvg_required_scratch_bytes(KV_DIM_local, KV_DIM_local, KV_DIM_local, 0u, H, dec_t));
        {
            const uint32_t max_kv_mats = std::min<uint32_t>(spec_.n_layers * 2u, kernels::kMaxMultiGemmMats);
            std::vector<uint32_t> kv_rows(max_kv_mats, KV_DIM_local);
            g_scr = std::max(g_scr, kernels::gemm_multi_required_scratch_bytes(kv_rows, H, dec_t));
        }
        g_scr = std::max(g_scr, kernels::gemm_qkvg_required_scratch_bytes(Q_DIM_local, KV_DIM_local, KV_DIM_local, 0u, H, B));
        g_scr = std::max(g_scr, kernels::gemm_required_scratch_bytes(H, Q_DIM_local, B));
        g_scr = std::max(g_scr, kernels::gemm_swiglu_required_scratch_bytes(FFN_local, H, B));
        g_scr = std::max(g_scr, kernels::gemm_required_scratch_bytes(H, FFN_local, B));
        g_scr = std::max(g_scr, kernels::gemm_required_scratch_bytes(conv_rows, H, B));
        g_scr = std::max(g_scr, kernels::gemm_required_scratch_bytes(lm_rows, H, B));
        if (spec_.has_selector && r == 0u) {
            g_scr = std::max(g_scr, kernels::gemm_required_scratch_bytes(spec_.selector_rank, H, B));
        }
        rk.gemm_scratch_b  = std::max<size_t>(g_scr, 256u);
        rk.fa2_scratch_b   = std::max<size_t>(
            kernels::paged_attention_required_scratch_bytes(
                B, rk.kv_assign.q_head_count, spec_.head_dim, spec_.sliding_window + B,
                dflash_wmma_fa2_splits_for_heads(spec_, rk.kv_assign.q_head_count)),
            256u);
        rk.vtopk_scratch_b = std::max<size_t>(
            kernels::vtopk_local_required_scratch_bytes(B, lm_rows),
            256u);
        rk.workspace_slab_bytes = 0u;
        bind_tp_rank_workspace_pointers(rk, nullptr);
    }

    // 2. Allocate per-rank pinned staging slabs & stream GGUF tensors ONCE into all ranks' shards!
    std::vector<runtime::HipPinnedBuffer> staging_shadows(world_size);
    for (uint32_t r = 0u; r < world_size; ++r) {
        auto sh = runtime::HipPinnedBuffer::allocate(static_cast<size_t>(tp_ranks_[r].weights_slab_bytes));
        if (!sh.ok()) return sh.status();
        std::memset(sh.value().host_ptr(), 0, static_cast<size_t>(tp_ranks_[r].weights_slab_bytes));
        staging_shadows[r] = std::move(sh.value());
    }

    std::vector<uint8_t> raw_buf;
    std::vector<uint8_t> slice_buf;

    auto read_and_broadcast_norm = [&](std::string_view name, uint32_t expected_len,
                                       auto off_fn) -> core::Status {
        const auto* info = gguf.find_tensor(name);
        if (info == nullptr) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "DFlash2 missing norm: " + std::string(name));
        }
        if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw_buf); !st.ok()) return st;
        std::vector<float> f32(expected_len, 0.0f);
        if (auto st = decode_norm_bytes_to_f32(*info, raw_buf, expected_len, f32.data()); !st.ok()) return st;
        for (uint32_t r = 0u; r < world_size; ++r) {
            uint8_t* dst = staging_shadows[r].host_as<uint8_t>() + off_fn(tp_ranks_[r]);
            std::memcpy(dst, f32.data(), static_cast<size_t>(expected_len) * sizeof(float));
        }
        return core::Status::Ok();
    };

    // fc.weight (col-sharded across n_taps * H)
    {
        const auto* info = gguf.find_tensor("fc.weight");
        if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw_buf); !st.ok()) return st;
        const auto src_q = kernels::quant_id_from_gguf(info->quant_type);
        for (uint32_t r = 0u; r < world_size; ++r) {
            auto& rk = tp_ranks_[r];
            if (auto st = repack_col_slice_into_host_slab(
                    raw_buf, H, static_cast<uint32_t>(rk.fc_col_shard.start),
                    static_cast<uint32_t>(rk.fc_col_shard.end), n_taps * H, src_q,
                    staging_shadows[r].host_as<uint8_t>() + rk.fc_span.offset, slice_buf); !st.ok()) {
                return st;
            }
        }
    }
    if (auto st = read_and_broadcast_norm("enc.output_norm.weight", H,
                                          [](const TpShardRank& rk) { return rk.enc_output_norm_off; }); !st.ok()) return st;
    if (auto st = read_and_broadcast_norm("output_norm.weight", H,
                                          [](const TpShardRank& rk) { return rk.output_norm_off; }); !st.ok()) return st;

    if (tp_ranks_[0].selector_hidden_span.present) {
        auto& r0 = tp_ranks_[0];
        if (auto st = repack_matrix_into_host_slab(
                gguf, io, "selector_hidden.weight",
                r0.selector_hidden_span.rows, r0.selector_hidden_span.cols, r0.selector_hidden_span.quant,
                staging_shadows[0].host_as<uint8_t>() + r0.selector_hidden_span.offset, raw_buf); !st.ok()) {
            return st;
        }
    }
    if (spec_.has_standalone_embd) {
        const auto* info = gguf.find_tensor("token_embd.weight");
        if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw_buf); !st.ok()) return st;
        for (uint32_t r = 0u; r < world_size; ++r) {
            const auto& spn = tp_ranks_[r].standalone_embd_span;
            if (auto st = repack_row_slice_into_host_slab(
                    raw_buf, 0u, spn.rows, spn.cols, spn.quant,
                    staging_shadows[r].host_as<uint8_t>() + spn.offset); !st.ok()) {
                return st;
            }
        }
    }
    if (spec_.has_standalone_head) {
        const auto* info = gguf.find_tensor("output.weight");
        if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw_buf); !st.ok()) return st;
        for (uint32_t r = 0u; r < world_size; ++r) {
            const auto& rk  = tp_ranks_[r];
            const auto& spn = rk.standalone_head_span;
            if (auto st = repack_row_slice_into_host_slab(
                    raw_buf, static_cast<uint32_t>(rk.standalone_head_shard.start),
                    static_cast<uint32_t>(rk.standalone_head_shard.end), spn.cols, spn.quant,
                    staging_shadows[r].host_as<uint8_t>() + spn.offset); !st.ok()) {
                return st;
            }
        }
    }

    const uint32_t total_q_dim = spec_.n_head_q * spec_.head_dim;
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (auto st = read_and_broadcast_norm(p + "attn_norm.weight", H,
                                              [l](const TpShardRank& rk) { return rk.layer_layouts[l].attn_norm_off; }); !st.ok()) return st;
        if (auto st = read_and_broadcast_norm(p + "ffn_norm.weight", H,
                                              [l](const TpShardRank& rk) { return rk.layer_layouts[l].ffn_norm_off; }); !st.ok()) return st;
        if (tp_ranks_[0].layer_layouts[l].has_q_norm) {
            if (auto st = read_and_broadcast_norm(p + "attn_q_norm.weight", spec_.head_dim,
                                                  [l](const TpShardRank& rk) { return rk.layer_layouts[l].q_norm_off; }); !st.ok()) return st;
        }
        if (tp_ranks_[0].layer_layouts[l].has_k_norm) {
            if (auto st = read_and_broadcast_norm(p + "attn_k_norm.weight", spec_.head_dim,
                                                  [l](const TpShardRank& rk) { return rk.layer_layouts[l].k_norm_off; }); !st.ok()) return st;
        }

        // Row-sharded attn_q, attn_k, attn_v
        auto load_row_sharded_layer = [&](const std::string& tname, auto span_fn, auto range_fn) -> core::Status {
            const auto* info = gguf.find_tensor(tname);
            if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < world_size; ++r) {
                const auto& spn = span_fn(tp_ranks_[r]);
                const auto  rg  = range_fn(tp_ranks_[r]);
                if (auto st = repack_row_slice_into_host_slab(
                        raw_buf, rg.first, rg.second, spn.cols, spn.quant,
                        staging_shadows[r].host_as<uint8_t>() + spn.offset); !st.ok()) {
                    return st;
                }
            }
            return core::Status::Ok();
        };
        if (auto st = load_row_sharded_layer(
                p + "attn_q.weight",
                [l](const TpShardRank& rk) -> const TensorSpan& { return rk.layer_layouts[l].W_q; },
                [this](const TpShardRank& rk) {
                    return std::pair<uint32_t, uint32_t>{
                        rk.kv_assign.q_head_start * spec_.head_dim,
                        (rk.kv_assign.q_head_start + rk.kv_assign.q_head_count) * spec_.head_dim};
                }); !st.ok()) return st;
        if (auto st = load_row_sharded_layer(
                p + "attn_k.weight",
                [l](const TpShardRank& rk) -> const TensorSpan& { return rk.layer_layouts[l].W_k; },
                [this](const TpShardRank& rk) {
                    return std::pair<uint32_t, uint32_t>{
                        rk.kv_assign.kv_head_start * spec_.head_dim,
                        (rk.kv_assign.kv_head_start + rk.kv_assign.kv_head_count) * spec_.head_dim};
                }); !st.ok()) return st;
        if (auto st = load_row_sharded_layer(
                p + "attn_v.weight",
                [l](const TpShardRank& rk) -> const TensorSpan& { return rk.layer_layouts[l].W_v; },
                [this](const TpShardRank& rk) {
                    return std::pair<uint32_t, uint32_t>{
                        rk.kv_assign.kv_head_start * spec_.head_dim,
                        (rk.kv_assign.kv_head_start + rk.kv_assign.kv_head_count) * spec_.head_dim};
                }); !st.ok()) return st;

        // Col-sharded attn_output
        {
            const auto* info = gguf.find_tensor(p + "attn_output.weight");
            if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw_buf); !st.ok()) return st;
            const auto src_q = kernels::quant_id_from_gguf(info->quant_type);
            for (uint32_t r = 0u; r < world_size; ++r) {
                const auto& rk = tp_ranks_[r];
                const uint32_t c0 = rk.kv_assign.q_head_start * spec_.head_dim;
                const uint32_t c1 = (rk.kv_assign.q_head_start + rk.kv_assign.q_head_count) * spec_.head_dim;
                if (auto st = repack_col_slice_into_host_slab(
                        raw_buf, H, c0, c1, total_q_dim, src_q,
                        staging_shadows[r].host_as<uint8_t>() + rk.layer_layouts[l].W_o.offset, slice_buf); !st.ok()) {
                    return st;
                }
            }
        }

        // Row-sharded ffn_gate, ffn_up & col-sharded ffn_down
        if (auto st = load_row_sharded_layer(
                p + "ffn_gate.weight",
                [l](const TpShardRank& rk) -> const TensorSpan& { return rk.layer_layouts[l].W_ffn_gate; },
                [](const TpShardRank& rk) {
                    return std::pair<uint32_t, uint32_t>{
                        static_cast<uint32_t>(rk.ffn_shard.start),
                        static_cast<uint32_t>(rk.ffn_shard.end)};
                }); !st.ok()) return st;
        if (auto st = load_row_sharded_layer(
                p + "ffn_up.weight",
                [l](const TpShardRank& rk) -> const TensorSpan& { return rk.layer_layouts[l].W_ffn_up; },
                [](const TpShardRank& rk) {
                    return std::pair<uint32_t, uint32_t>{
                        static_cast<uint32_t>(rk.ffn_shard.start),
                        static_cast<uint32_t>(rk.ffn_shard.end)};
                }); !st.ok()) return st;
        {
            const auto* info = gguf.find_tensor(p + "ffn_down.weight");
            if (auto st = read_gguf_tensor_raw(gguf, io, *info, raw_buf); !st.ok()) return st;
            const auto src_q = kernels::quant_id_from_gguf(info->quant_type);
            for (uint32_t r = 0u; r < world_size; ++r) {
                const auto& rk = tp_ranks_[r];
                if (auto st = repack_col_slice_into_host_slab(
                        raw_buf, H, static_cast<uint32_t>(rk.ffn_shard.start),
                        static_cast<uint32_t>(rk.ffn_shard.end), FFN, src_q,
                        staging_shadows[r].host_as<uint8_t>() + rk.layer_layouts[l].W_ffn_down.offset, slice_buf); !st.ok()) {
                    return st;
                }
            }
        }

        // Optional Dynamic Causal Conv bases + row-sharded conv_proj
        if (tp_ranks_[0].layer_layouts[l].has_attn_conv) {
            if (auto st = read_and_broadcast_norm(p + "attn_conv_base", 4u * H,
                                                  [l](const TpShardRank& rk) { return rk.layer_layouts[l].attn_conv_base_off; }); !st.ok()) return st;
            if (auto st = load_row_sharded_layer(
                    p + "attn_conv_proj.weight",
                    [l](const TpShardRank& rk) -> const TensorSpan& { return rk.layer_layouts[l].W_attn_conv_proj; },
                    [](const TpShardRank& rk) {
                        return std::pair<uint32_t, uint32_t>{
                            static_cast<uint32_t>(rk.conv_row_shard.start),
                            static_cast<uint32_t>(rk.conv_row_shard.end)};
                    }); !st.ok()) return st;
        }
        if (tp_ranks_[0].layer_layouts[l].has_ffn_conv) {
            if (auto st = read_and_broadcast_norm(p + "ffn_conv_base", 4u * H,
                                                  [l](const TpShardRank& rk) { return rk.layer_layouts[l].ffn_conv_base_off; }); !st.ok()) return st;
            if (auto st = load_row_sharded_layer(
                    p + "ffn_conv_proj.weight",
                    [l](const TpShardRank& rk) -> const TensorSpan& { return rk.layer_layouts[l].W_ffn_conv_proj; },
                    [](const TpShardRank& rk) {
                        return std::pair<uint32_t, uint32_t>{
                            static_cast<uint32_t>(rk.conv_row_shard.start),
                            static_cast<uint32_t>(rk.conv_row_shard.end)};
                    }); !st.ok()) return st;
        }
    }

    for (uint32_t r = 0u; r < world_size; ++r) {
        auto&          rk    = tp_ranks_[r];
        const uint8_t* rslab = staging_shadows[r].host_as<uint8_t>();
        auto compute_span_scale = [&](TensorSpan& ts) noexcept {
            if (!ts.present) {
                return;
            }
            const uint64_t bytes = kernels::repacked_matrix_bytes(ts.quant, ts.rows, ts.cols);
            ts.fp8_w_scale = kernels::compute_tile32x256_fp8_w_scale(
                ts.quant,
                std::span<const uint8_t>(rslab + ts.offset, static_cast<size_t>(bytes)),
                ts.rows, ts.cols);
        };
        compute_span_scale(rk.fc_span);
        compute_span_scale(rk.selector_hidden_span);
        compute_span_scale(rk.standalone_embd_span);
        compute_span_scale(rk.standalone_head_span);
        for (auto& lo : rk.layer_layouts) {
            compute_span_scale(lo.W_q);
            compute_span_scale(lo.W_k);
            compute_span_scale(lo.W_v);
            compute_span_scale(lo.W_o);
            compute_span_scale(lo.W_ffn_gate);
            compute_span_scale(lo.W_ffn_up);
            compute_span_scale(lo.W_ffn_down);
            compute_span_scale(lo.W_attn_conv_proj);
            compute_span_scale(lo.W_ffn_conv_proj);
        }
    }

    // 3. Load selector codebooks on Rank 0 ONLY (0 MiB on peer ranks!)
    if (spec_.has_selector) {
        const auto* pi = gguf.find_tensor("selector_predecessor.weight");
        const auto* si = gguf.find_tensor("selector_successor.weight");
        const bool force_bf16 =
            (pi->quant_type != si->quant_type) ||
            (pi->quant_type != core::GgufQuantType::BF16 && pi->quant_type != core::GgufQuantType::F16);
        bool pred_bf16 = true;
        bool succ_bf16 = true;
        std::vector<uint8_t> pred_bytes;
        std::vector<uint8_t> succ_bytes;
        if (auto st = load_selector_codebook_bytes(gguf, io, *pi, force_bf16, pred_bf16, pred_bytes, raw_buf); !st.ok()) {
            return st;
        }
        if (auto st = load_selector_codebook_bytes(gguf, io, *si, force_bf16, succ_bf16, succ_bytes, raw_buf); !st.ok()) {
            return st;
        }
        if (pred_bytes.size() != succ_bytes.size() || pred_bf16 != succ_bf16) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "DFlash2: selector predecessor/successor codebook size or dtype mismatch");
        }
        codebook_is_bf16_     = pred_bf16;
        const size_t cb_bytes = pred_bytes.size();

        if (cfg_.selector_codebooks_in_vram) {
            auto pb = runtime::HipDeviceBuffer::allocate(cb_bytes, tp_ranks_[0].device_id);
            auto sb = runtime::HipDeviceBuffer::allocate(cb_bytes, tp_ranks_[0].device_id);
            if (!pb.ok()) return pb.status();
            if (!sb.ok()) return sb.status();
            if (auto st = pb.value().copy_from_host(pred_bytes.data(), cb_bytes); !st.ok()) return st;
            if (auto st = sb.value().copy_from_host(succ_bytes.data(), cb_bytes); !st.ok()) return st;
            pred_codebook_vram_ = std::move(pb.value());
            succ_codebook_vram_ = std::move(sb.value());
        } else {
            auto pp   = runtime::HipPinnedBuffer::allocate(cb_bytes, runtime::kDefaultPinnedMallocFlags);
            auto sp_b = runtime::HipPinnedBuffer::allocate(cb_bytes, runtime::kDefaultPinnedMallocFlags);
            if (!pp.ok()) return pp.status();
            if (!sp_b.ok()) return sp_b.status();
            std::memcpy(pp.value().host_ptr(), pred_bytes.data(), cb_bytes);
            std::memcpy(sp_b.value().host_ptr(), succ_bytes.data(), cb_bytes);
            pred_codebook_pinned_ = std::move(pp.value());
            succ_codebook_pinned_ = std::move(sp_b.value());
        }
    }

    // 4. Shared static block-table staging, mailbox, VTopK & selector readbacks
    auto bt_pin = runtime::HipPinnedBuffer::allocate(
        std::max<size_t>(64u, static_cast<size_t>(swa_ring_blocks_) * sizeof(int32_t)));
    if (!bt_pin.ok()) return bt_pin.status();
    bt_staging_pinned_ = std::move(bt_pin.value());
    {
        auto* bt_h = bt_staging_pinned_.host_as<int32_t>();
        for (uint32_t i = 0u; i < swa_ring_blocks_; ++i) {
            bt_h[i] = static_cast<int32_t>(i);
        }
    }

    auto mb = runtime::CoherentMailboxBuffer::create();
    if (!mb.ok()) return mb.status();
    mailbox_ = std::move(mb.value());
    mailbox_.reset_seq(0u);

    auto u_pin = runtime::HipPinnedBuffer::allocate(
        static_cast<size_t>(n_draft) * sizeof(kernels::VTopKRow),
        runtime::kCoherentPinnedMallocFlags);
    if (!u_pin.ok()) return u_pin.status();
    unary_vtopk_pinned_ = std::move(u_pin.value());

    const uint32_t K = spec_.selector_top_k;
    auto sc_pin = runtime::HipPinnedBuffer::allocate(
        std::max<size_t>(64u, static_cast<size_t>(n_draft) * K * K * sizeof(float)),
        runtime::kCoherentPinnedMallocFlags);
    if (!sc_pin.ok()) return sc_pin.status();
    selector_scores_pinned_ = std::move(sc_pin.value());

    auto part_pin = runtime::HipPinnedBuffer::allocate(
        static_cast<size_t>(world_size) * n_draft * sizeof(kernels::VTopKRow),
        runtime::kCoherentPinnedMallocFlags);
    if (!part_pin.ok()) return part_pin.status();
    tp_vtopk_partials_pinned_ = std::move(part_pin.value());

    auto ptr_pin = runtime::HipPinnedBuffer::allocate(
        static_cast<size_t>(world_size) * sizeof(const kernels::VTopKRow*),
        runtime::kCoherentPinnedMallocFlags);
    if (!ptr_pin.ok()) return ptr_pin.status();
    tp_vtopk_ptrs_pinned_ = std::move(ptr_pin.value());
    {
        auto* ptrs     = tp_vtopk_ptrs_pinned_.host_as<const kernels::VTopKRow*>();
        auto* base_dev = tp_vtopk_partials_pinned_.device_as<const kernels::VTopKRow>();
        for (uint32_t r = 0u; r < world_size; ++r) {
            ptrs[r] = base_dev + static_cast<size_t>(r) * n_draft;
        }
    }

    if (!tp_p2p_active_ && tp_conv_sharded_) {
        auto cg = runtime::HipPinnedBuffer::allocate(
            std::max<size_t>(256u, static_cast<size_t>(B) * 4u * n_grp * sizeof(float)),
            runtime::kCoherentPinnedMallocFlags);
        if (!cg.ok()) return cg.status();
        tp_conv_gather_pinned_ = std::move(cg.value());
    }

    // 5. Lease DynamicPool weights + workspace on EVERY rank, upload weights, allocate StepParams & P2P inboxes
    // Region A [0, 2048): 2-slot ping-pong (1024B/slot) for fast n_tokens <= 16 ingest (slots, tap_ptrs, StepParams)
    // Region B [2048, ...): 8-slot StepParams ring (4096B) + tap_table + slots for multi-chunk n_tokens > 16 ingest
    constexpr size_t kMultiIngestMetaOffset = 2048u;
    constexpr size_t kMultiIngestSpRingBytes = 8u * 512u;
    const size_t im_bytes = std::max<size_t>(
        8192u,
        kMultiIngestMetaOffset + kMultiIngestSpRingBytes +
        static_cast<size_t>(swa_ring_blocks_) * sizeof(int32_t) +
        static_cast<size_t>(n_taps) * sizeof(const uint16_t*) +
        static_cast<size_t>(kMaxIngestTokens) * sizeof(int32_t) + 256u);

    for (uint32_t r = 0u; r < world_size; ++r) {
        auto&       rk = tp_ranks_[r];
        const auto& rc = cfg_.tp_ranks[r];

        if (rc.vram_arena != nullptr) {
            rk.active_arena = rc.vram_arena;
        } else {
            const uint64_t dyn_need = rk.weights_slab_bytes + rk.workspace_slab_bytes + 65536ull;
            runtime::VramBudgetRequest breq{};
            breq.static_weights_bytes     = 256ull;
            breq.state_and_kv_bytes       = 256ull;
            breq.activation_scratch_bytes = 256ull;
            breq.min_dynamic_pool_bytes   = dyn_need;
            breq.vram_reserve_bytes       = 65536ull;
            breq.total_vram_bytes         = dyn_need + 131072ull;
            auto b_res = runtime::VramZonePlanner::plan(breq);
            if (!b_res.ok()) return b_res.status();
            auto a_res = runtime::VramArena::create(rk.device_id, b_res.value());
            if (!a_res.ok()) return a_res.status();
            rk.owned_arena  = std::move(a_res.value());
            rk.active_arena = &rk.owned_arena;
        }

        runtime::LeaseRequest w_req{};
        w_req.owner_kind = runtime::LeaseOwnerKind::DrafterWeights;
        w_req.bytes      = rk.weights_slab_bytes;
        w_req.align      = 256ull;
        w_req.priority   = 10;
        w_req.evictable  = true;
        auto wl_res = rk.active_arena->try_lease_dynamic(w_req);
        if (!wl_res.ok()) {
            return wl_res.status();
        }
        rk.weights_lease = std::move(wl_res.value());

        runtime::LeaseRequest ws_req{};
        ws_req.owner_kind = runtime::LeaseOwnerKind::DrafterWeights;
        ws_req.bytes      = rk.workspace_slab_bytes;
        ws_req.align      = 256ull;
        ws_req.priority   = 10;
        ws_req.evictable  = true;
        auto wsl_res = rk.active_arena->try_lease_dynamic(ws_req);
        if (!wsl_res.ok()) {
            rk.weights_lease.release();
            return wsl_res.status();
        }
        rk.workspace_lease = std::move(wsl_res.value());

        {
            auto guard = runtime::HipDeviceGuard::make(rk.device_id);
            if (!guard.ok()) return guard.status();
            hipError_t err = hipMemcpy(
                rk.weights_lease.data(),
                staging_shadows[r].host_ptr(),
                static_cast<size_t>(rk.weights_slab_bytes),
                hipMemcpyHostToDevice);
            if (err != hipSuccess) {
                return runtime::hip_error_status(err, "DFlash2Drafter: hipMemcpy(rk.weights_slab)", rk.device_id);
            }
        }
        if (cfg_.evict_for_prefill_enabled) {
            rk.weights_shadow_pinned = std::move(staging_shadows[r]);
        }

        bind_tp_rank_weight_pointers(rk, rk.weights_lease.as<uint8_t>());
        bind_tp_rank_workspace_pointers(rk, rk.workspace_lease.as<uint8_t>());
        if (auto st = init_tp_rank_static_tables(rk, nullptr); !st.ok()) {
            return st;
        }

        auto sp_buf = runtime::StepParamsBuffer::create(rk.device_id, true);
        if (!sp_buf.ok()) return sp_buf.status();
        rk.step_params = std::move(sp_buf.value());

        auto isp_buf = runtime::StepParamsBuffer::create(rk.device_id, true);
        if (!isp_buf.ok()) return isp_buf.status();
        rk.ingest_step_params = std::move(isp_buf.value());

        auto im_pin = runtime::HipPinnedBuffer::allocate(im_bytes, runtime::kCoherentPinnedMallocFlags);
        if (!im_pin.ok()) return im_pin.status();
        rk.ingest_meta_pinned = std::move(im_pin.value());

        rk.graph_cache = runtime::GraphCache(cfg_.enable_graphs);

        if (tp_p2p_active_) {
            const size_t draft_in_b = static_cast<size_t>(
                align_up_256_u64(static_cast<uint64_t>(std::max<uint32_t>(B, 16u)) *
                                 std::max<uint32_t>(H, 4u * n_grp) * sizeof(uint16_t)));
            const size_t ingest_in_b = static_cast<size_t>(
                align_up_256_u64(static_cast<uint64_t>(kMaxIngestTokens) * H * sizeof(uint16_t)));
            for (uint32_t si = 0u; si < 2u; ++si) {
                auto db = runtime::HipDeviceBuffer::allocate(draft_in_b, rk.device_id, /*uncached=*/true);
                auto ib = runtime::HipDeviceBuffer::allocate(ingest_in_b, rk.device_id, /*uncached=*/true);
                if (!db.ok()) return db.status();
                if (!ib.ok()) return ib.status();
                rk.draft_peer_inbox_buf[si]  = std::move(db.value());
                rk.ingest_peer_inbox_buf[si] = std::move(ib.value());
            }
            auto sig = runtime::HipDeviceBuffer::allocate(256u, rk.device_id, /*uncached=*/true);
            if (!sig.ok()) return sig.status();
            rk.peer_signal_buf    = std::move(sig.value());
            auto* sb              = rk.peer_signal_buf.as<uint8_t>();
            rk.draft_signal_dev   = reinterpret_cast<uint64_t*>(sb + 0u);
            rk.draft_counter_dev  = reinterpret_cast<uint32_t*>(sb + 64u);
            rk.ingest_signal_dev  = reinterpret_cast<uint64_t*>(sb + 128u);
            rk.ingest_counter_dev = reinterpret_cast<uint32_t*>(sb + 192u);
            auto dg = runtime::HipDeviceGuard::make(rk.device_id);
            if (!dg.ok()) return dg.status();
            hipError_t merr = hipMemset(sb, 0, 256u);
            if (merr != hipSuccess) {
                return runtime::hip_error_status(merr, "DFlash2Drafter: hipMemset(peer_signal)");
            }
        }
    }

    tp_shard_active_     = true;
    resolved_tap_layers_ = spec_.resolved_tap_layers();
    ctx_len_             = 0u;
    draft_step_seq_      = 0u;
    ingest_step_seq_     = 0u;
    ingest_meta_slot_    = 0u;
    evicted_             = false;
    loaded_              = true;

    // Eagerly preload drafter HIP code objects (.hsaco) on every TP rank during load_tp_sharded()!
    if (!tp_ranks_.empty()) {
        std::vector<kernels::QuantId> used_quants;
        auto add_q = [&](kernels::QuantId q) {
            if (q == kernels::QuantId::Unknown) return;
            if (std::find(used_quants.begin(), used_quants.end(), q) == used_quants.end()) {
                used_quants.push_back(q);
            }
        };
        const auto& r0 = tp_ranks_[0];
        add_q(r0.W_fc.quant);
        add_q(r0.W_selector_hidden.quant);
        add_q(r0.W_embd_active.quant);
        add_q(r0.W_lm_head_active.quant);
        for (const auto& l : r0.layers) {
            add_q(l.W_q.quant);
            add_q(l.W_k.quant);
            add_q(l.W_v.quant);
            add_q(l.W_o.quant);
            add_q(l.W_ffn_gate.quant);
            add_q(l.W_ffn_up.quant);
            add_q(l.W_ffn_down.quant);
            add_q(l.W_attn_conv_proj.quant);
            add_q(l.W_ffn_conv_proj.quant);
        }
        (void)tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
            const auto& strm = *tp_ranks_[r].stream;
            (void)detail::hip_preload_dflash2_module(strm);
            (void)kernels::preload_fused_ops_module(strm);
            (void)kernels::preload_paged_attention_module(strm, kernels::KvDtype::F16);
            (void)kernels::preload_tp_sampler_module(strm);
            (void)kernels::preload_splitk_reduce_module(strm);
            for (kernels::QuantId q : used_quants) {
                (void)kernels::preload_quant_module(strm, q);
            }
            return core::Status::Ok();
        });
        (void)tp_world_->synchronize_all();
    }
    return core::Status::Ok();
#endif
}

void DFlash2Drafter::reset_state() noexcept {
    ctx_len_ = 0u;
}

core::Status DFlash2Drafter::record_ingest_chunk(
    const runtime::HipStream& stream,
    const uint16_t* const* tap_table_dev,
    const int32_t* slots_dev,
    const runtime::StepParams* sp_dev,
    uint32_t chunk,
    uint32_t cursor,
    uint32_t pos_base) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)stream; (void)tap_table_dev; (void)slots_dev; (void)sp_dev;
    (void)chunk; (void)cursor; (void)pos_base;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    const uint32_t H      = spec_.hidden_size;
    const uint32_t n_taps = static_cast<uint32_t>(spec_.target_layers.size());
    const uint32_t KV_DIM = spec_.n_head_kv * spec_.head_dim;

    // 1. Concatenate tapped hidden states -> concat_taps_f16 [chunk, n_taps * H]
    if (auto st = detail::hip_launch_dflash2_concat_taps(
            stream, tap_table_dev, slots_dev,
            static_cast<uint16_t*>(concat_taps_f16_), n_taps, chunk, H, cursor, sp_dev); !st.ok()) {
        return st;
    }

    // 2. Context projection: ctx = RMSNorm(fc.weight @ concat, enc.output_norm)
    //    When host_fc_active_ && fc_staged_ready_, reads W_fc from idle target prefill_slab in VRAM (640 GB/s)!
    const kernels::WeightTensor& active_w_fc =
        (host_fc_active_ && fc_staged_ready_ && W_fc_staged_.valid()) ? W_fc_staged_ : W_fc_;
    if (auto st = kernels::gemm_f16_in_f32_out(
            stream, active_w_fc, concat_taps_f16_, ctx_f32_, chunk,
            ingest_gemm_scratch_, ingest_gemm_scratch_b_, false); !st.ok()) {
        return st;
    }
    if (auto st = kernels::launch_rmsnorm_f32_to_f16(
            stream, ctx_f32_, enc_output_norm_w_, ctx_norm_f16_, chunk, H, spec_.rms_eps); !st.ok()) {
        return st;
    }

    // 3. Project context K & V into every draft layer's sliding-window KV ring!
    // CAT5-R2-H1(a): Pack multiple layers' W_k & W_v into gemm_multi_f16_in_f16_out for BOTH
    // decode (chunk <= 16) AND warm/cold prefill tap ingestion (chunk > 16) — collapsing
    // 10 tiny N=256 launches into 1 launch (chunk <= 102) or 3 launches (chunk = 225)!
    const uint32_t max_layers_buf = (chunk > 0u) ? (max_ingest_tokens_ / chunk) : 0u;
    const uint32_t max_layers_mat = std::max<uint32_t>(1u, static_cast<uint32_t>(kernels::kMaxMultiGemmMats / 2u));
    uint32_t layers_per_batch = std::min<uint32_t>(spec_.n_layers, std::min<uint32_t>(max_layers_buf, max_layers_mat));
    std::array<uint32_t, kernels::kMaxMultiGemmMats> scratch_rows{};
    while (layers_per_batch > 0u) {
        const size_t n_mats = static_cast<size_t>(layers_per_batch) * 2u;
        for (size_t i = 0u; i < n_mats; ++i) {
            scratch_rows[i] = KV_DIM;
        }
        if (kernels::gemm_multi_required_scratch_bytes(
                std::span<const uint32_t>(scratch_rows.data(), n_mats), H, chunk) <= ingest_gemm_scratch_b_) {
            break;
        }
        --layers_per_batch;
    }
    if (layers_per_batch >= 1u) {
        const size_t slice_elems = static_cast<size_t>(chunk) * KV_DIM;
        auto* k_base = static_cast<uint16_t*>(ingest_k_f16_);
        auto* v_base = static_cast<uint16_t*>(ingest_v_f16_);
        std::array<const kernels::WeightTensor*, kernels::kMaxMultiGemmMats> weights{};
        std::array<void*, kernels::kMaxMultiGemmMats>                        outs{};

        uint32_t l0 = 0u;
        while (l0 < spec_.n_layers) {
            const uint32_t l_cnt = std::min<uint32_t>(layers_per_batch, spec_.n_layers - l0);
            const size_t   n_m   = static_cast<size_t>(l_cnt) * 2u;
            for (uint32_t bi = 0u; bi < l_cnt; ++bi) {
                const uint32_t l = l0 + bi;
                weights[static_cast<size_t>(bi) * 2u + 0u] = &layers_[l].W_k;
                outs[static_cast<size_t>(bi) * 2u + 0u]    = k_base + static_cast<size_t>(bi) * slice_elems;
                weights[static_cast<size_t>(bi) * 2u + 1u] = &layers_[l].W_v;
                outs[static_cast<size_t>(bi) * 2u + 1u]    = v_base + static_cast<size_t>(bi) * slice_elems;
            }
            if (auto st = kernels::gemm_multi_f16_in_f16_out(
                    stream,
                    std::span<const kernels::WeightTensor* const>(weights.data(), n_m),
                    ctx_norm_f16_,
                    std::span<void* const>(outs.data(), n_m),
                    chunk, ingest_gemm_scratch_, ingest_gemm_scratch_b_); !st.ok()) {
                return st;
            }
            for (uint32_t bi = 0u; bi < l_cnt; ++bi) {
                const auto& layer = layers_[l0 + bi];
                kernels::QkvPrepParams qp{};
                qp.q_in_f16        = nullptr;
                qp.q_out_f16       = nullptr;
                qp.k_in_f16        = k_base + static_cast<size_t>(bi) * slice_elems;
                qp.v_in_f16        = v_base + static_cast<size_t>(bi) * slice_elems;
                qp.k_pool          = layer.k_pool_dev;
                qp.v_pool          = layer.v_pool_dev;
                qp.k_norm_w_f32    = layer.k_norm_w;
                qp.step_params_dev = sp_dev;
                qp.block_table_dev = bt_dev_;
                qp.T               = chunk;
                qp.n_head_q        = 0u;
                qp.n_head_kv       = spec_.n_head_kv;
                qp.head_dim        = spec_.head_dim;
                qp.rope_dim        = spec_.rope_dim;
                qp.pos_base        = pos_base;
                qp.swa_ring_blocks = swa_ring_blocks_;
                qp.rms_eps         = spec_.rms_eps;
                qp.freq_base       = spec_.rope_freq_base;
                qp.rope_mode       = cfg_.rope_mode;
                qp.k_dtype         = kernels::KvDtype::F16;
                qp.v_dtype         = kernels::KvDtype::F16;
                if (auto st = kernels::launch_qkv_prep(stream, qp); !st.ok()) {
                    return st;
                }
            }
            l0 += l_cnt;
        }
        return core::Status::Ok();
    }

    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const auto& layer = layers_[l];
        if (auto st = kernels::gemm_f16_in_f16_out(
                stream, layer.W_k, ctx_norm_f16_, ingest_k_f16_, chunk,
                ingest_gemm_scratch_, ingest_gemm_scratch_b_, false); !st.ok()) {
            return st;
        }
        if (auto st = kernels::gemm_f16_in_f16_out(
                stream, layer.W_v, ctx_norm_f16_, ingest_v_f16_, chunk,
                ingest_gemm_scratch_, ingest_gemm_scratch_b_, false); !st.ok()) {
            return st;
        }

        kernels::QkvPrepParams qp{};
        qp.q_in_f16        = nullptr;
        qp.q_out_f16       = nullptr;
        qp.k_in_f16        = ingest_k_f16_;
        qp.v_in_f16        = ingest_v_f16_;
        qp.k_pool          = layer.k_pool_dev;
        qp.v_pool          = layer.v_pool_dev;
        qp.k_norm_w_f32    = layer.k_norm_w;
        qp.step_params_dev = sp_dev;
        qp.block_table_dev = bt_dev_;
        qp.T               = chunk;
        qp.n_head_q        = 0u; // KV-only context injection!
        qp.n_head_kv       = spec_.n_head_kv;
        qp.head_dim        = spec_.head_dim;
        qp.rope_dim        = spec_.rope_dim;
        qp.pos_base        = pos_base;
        qp.swa_ring_blocks = swa_ring_blocks_;
        qp.rms_eps         = spec_.rms_eps;
        qp.freq_base       = spec_.rope_freq_base;
        qp.rope_mode       = cfg_.rope_mode;
        qp.k_dtype         = kernels::KvDtype::F16;
        qp.v_dtype         = kernels::KvDtype::F16;
        if (auto st = kernels::launch_qkv_prep(stream, qp); !st.ok()) {
            return st;
        }
    }
    return core::Status::Ok();
#endif
}

core::Status DFlash2Drafter::ingest_taps(
    const runtime::HipStream& stream,
    const void* const* tap_ptrs_dev,
    uint32_t n_taps,
    uint32_t n_tokens,
    const int32_t* accepted_slots_opt) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)stream; (void)tap_ptrs_dev; (void)n_taps; (void)n_tokens; (void)accepted_slots_opt;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    if (!loaded_ || evicted_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Drafter::ingest_taps: drafter not resident");
    }
    if (n_tokens == 0u) {
        return core::Status::Ok();
    }
    if (tap_ptrs_dev == nullptr || n_taps != spec_.target_layers.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Drafter::ingest_taps: tap count mismatch");
    }

    if (tp_shard_active_) {
        return ingest_taps_tp_sharded(stream, tap_ptrs_dev, n_taps, n_tokens, accepted_slots_opt);
    }

    auto guard = runtime::HipDeviceGuard::make(cfg_.device_id);
    if (!guard.ok()) {
        return guard.status();
    }

    // Fast static HIP-Graphed path for single-chunk decode/verify updates (n_tokens <= 16):
    // Packs slots[0..chunk-1] (+0), tap_ptrs[0..n_taps-1] (+256), and StepParams (+512) into a
    // 2-slot ping-pong staging region [0, 2048) completely disjoint from multi-chunk [2048, ...)!
    const size_t ptrs_bytes = static_cast<size_t>(n_taps) * sizeof(const uint16_t*);
    const size_t max_dev_bytes = static_cast<size_t>(max_ingest_tokens_) * sizeof(int32_t);
    const bool fc_ptr_matches_graph =
        !host_fc_active_ || !fc_staged_ready_ || (W_fc_staged_.data == cfg_.fc_stage_vram_ptr);
    if (n_tokens <= 16u && (256u + ptrs_bytes) <= max_dev_bytes && fc_ptr_matches_graph) {
        constexpr size_t kFastSlotStride = 1024u;
        const size_t host_off = (ingest_meta_slot_ & 1u) * kFastSlotStride;
        ingest_meta_slot_ ^= 1u;
        uint8_t* meta_h = ingest_meta_pinned_.host_as<uint8_t>() + host_off;

        if (accepted_slots_opt != nullptr) {
            std::memcpy(meta_h, accepted_slots_opt, static_cast<size_t>(n_tokens) * sizeof(int32_t));
        }
        auto* ptrs_h = reinterpret_cast<const uint16_t**>(meta_h + 256u);
        for (uint32_t i = 0u; i < n_taps; ++i) {
            ptrs_h[i] = static_cast<const uint16_t*>(tap_ptrs_dev[i]);
        }
        hipError_t err = hipMemcpyAsync(
            ingest_slots_dev_, meta_h, 256u + ptrs_bytes,
            hipMemcpyHostToDevice, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "DFlash2Drafter::ingest_taps: hipMemcpyAsync(meta)", stream.device_id());
        }

        // Stage StepParams into VRAM (keeps all 7 ingest kernel reads local in GDDR6 on Windows WDDM!)
        auto* isp = reinterpret_cast<runtime::StepParams*>(meta_h + 512u);
        *isp = runtime::StepParams{};
        isp->pos                = ctx_len_;
        isp->n_kv               = ctx_len_ + n_tokens;
        isp->n_tokens           = n_tokens;
        isp->swa_window         = spec_.sliding_window;
        isp->kv_block_table_dev = bt_dev_;
        isp->kv_write_slots_dev = nullptr;
        isp->tree_mask_dev      = nullptr;
        hipError_t sp_err = hipMemcpyAsync(
            ingest_step_params_.device_ptr(), isp, sizeof(runtime::StepParams),
            hipMemcpyHostToDevice, stream.native_handle());
        if (sp_err != hipSuccess) {
            return runtime::hip_error_status(sp_err, "DFlash2Drafter::ingest_taps: hipMemcpyAsync(StepParams)", stream.device_id());
        }

        const auto* const* tap_table_dev = reinterpret_cast<const uint16_t* const*>(
            reinterpret_cast<const uint8_t*>(ingest_slots_dev_) + 256u);
        const int32_t* slots_dev = (accepted_slots_opt != nullptr) ? ingest_slots_dev_ : nullptr;

        auto& mutable_stream = const_cast<runtime::HipStream&>(stream);
        const uint32_t T_exec = (n_tokens == 1u) ? 1u : 16u;
        const bool use_staged_fc = host_fc_active_ && fc_staged_ready_ && W_fc_staged_.valid();
        const runtime::GraphKey key{
            kDFlashIngestGraphTag,
            T_exec,
            ((accepted_slots_opt != nullptr) ? 1u : 0u) | (use_staged_fc ? 2u : 0u)};
        if (auto st = graph_cache_.execute_or_capture(
                key, mutable_stream, [&](runtime::HipStream& s) {
                    return record_ingest_chunk(
                        s, tap_table_dev, slots_dev, ingest_step_params_.device_ptr(),
                        T_exec, 0u, ctx_len_);
                }); !st.ok()) {
            return st;
        }
        ctx_len_             += n_tokens;
        ctx_tokens_ingested_ += n_tokens;
        return core::Status::Ok();
    }

    // Multi-chunk prefill tap ingestion (n_tokens > 16): write tap pointer table into dedicated
    // disjoint Region B [2048, ...) so a subsequent fast-path ingest_taps() queued on the same
    // stream NEVER overwrites tap_table_dev while k_dflash2_concat_taps is still in flight!
    constexpr size_t kMultiIngestMetaOffset = 2048u;
    auto* multi_base_h   = ingest_meta_pinned_.host_as<uint8_t>() + kMultiIngestMetaOffset;
    auto* multi_base_dev = ingest_meta_pinned_.device_as<uint8_t>() + kMultiIngestMetaOffset;
    auto* tap_table_h    = reinterpret_cast<const uint16_t**>(multi_base_h);
    for (uint32_t i = 0u; i < n_taps; ++i) {
        tap_table_h[i] = static_cast<const uint16_t*>(tap_ptrs_dev[i]);
    }
    const auto* const* tap_table_dev = reinterpret_cast<const uint16_t* const*>(multi_base_dev);

    uint32_t cursor = 0u;
    while (cursor < n_tokens) {
        const uint32_t chunk = std::min<uint32_t>(max_ingest_tokens_, n_tokens - cursor);

        const int32_t* slots_dev = nullptr;
        if (accepted_slots_opt != nullptr) {
            auto* slots_h = reinterpret_cast<int32_t*>(
                multi_base_h + align_up_256_u64(static_cast<uint64_t>(n_taps) * sizeof(const uint16_t*)));
            std::memcpy(slots_h, accepted_slots_opt + cursor, static_cast<size_t>(chunk) * sizeof(int32_t));
            hipError_t err = hipMemcpyAsync(
                ingest_slots_dev_, slots_h, static_cast<size_t>(chunk) * sizeof(int32_t),
                hipMemcpyHostToDevice, stream.native_handle());
            if (err != hipSuccess) {
                return runtime::hip_error_status(err, "DFlash2Drafter::ingest_taps: hipMemcpyAsync(slots)", stream.device_id());
            }
            slots_dev = ingest_slots_dev_;
        }

        if (auto st = record_ingest_chunk(
                stream, tap_table_dev, slots_dev, nullptr, chunk, cursor, ctx_len_); !st.ok()) {
            return st;
        }

        ctx_len_             += chunk;
        ctx_tokens_ingested_ += chunk;
        cursor               += chunk;
    }

    return core::Status::Ok();
#endif
}

core::Status DFlash2Drafter::record_tp_ingest_rank_p2p(
    uint32_t r,
    runtime::HipStream& stream,
    const uint16_t* const* tap_table_dev,
    const int32_t* slots_dev,
    const runtime::StepParams* sp_dev,
    uint32_t chunk,
    uint32_t inbox_slot) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)r; (void)stream; (void)tap_table_dev; (void)slots_dev; (void)sp_dev; (void)chunk; (void)inbox_slot;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    auto& rk   = tp_ranks_[r];
    auto& peer = tp_ranks_[1u - r];
    const uint32_t H            = spec_.hidden_size;
    const uint32_t n_taps       = static_cast<uint32_t>(spec_.target_layers.size());
    const uint32_t KV_DIM_local = rk.kv_assign.kv_head_count * spec_.head_dim;

    // 1. Gather only this rank's column shard of [chunk, n_taps * H] -> [chunk, fc_cols_local]
    if (auto st = detail::hip_launch_dflash2_concat_taps(
            stream, tap_table_dev, slots_dev,
            static_cast<uint16_t*>(rk.concat_taps_f16), n_taps, chunk, H, 0u, sp_dev,
            static_cast<uint32_t>(rk.fc_col_shard.start),
            static_cast<uint32_t>(rk.fc_col_shard.count())); !st.ok()) {
        return st;
    }

    // 2. Col-sharded W_fc + fused GEMM-epilogue BAR1 FP16 push + signal!
    void*       peer_inbox = peer.ingest_peer_inbox_buf[inbox_slot & 1u].data();
    const void* my_inbox   = rk.ingest_peer_inbox_buf[inbox_slot & 1u].data();
    const bool  fuse_fc    = kernels::can_fuse_gemm_peer_push_f16(rk.W_fc.rows, rk.W_fc.cols, chunk, false, 1u);
    if (fuse_fc) {
        kernels::GemmPeerPushF16 pp{};
        pp.peer_dst_f16       = peer_inbox;
        pp.local_done_counter = rk.ingest_counter_dev;
        pp.peer_signal_dev    = peer.ingest_signal_dev;
        pp.step_params_dev    = sp_dev;
        pp.phase_id           = 1u;
        pp.local_also_f16     = true;
        if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                stream, rk.W_fc, rk.concat_taps_f16, rk.ctx_f32, chunk,
                rk.gemm_scratch, rk.gemm_scratch_b, pp, false, 1u); !st.ok()) {
            return st;
        }
    } else {
        if (auto st = kernels::gemm_f16_in_f32_out(
                stream, rk.W_fc, rk.concat_taps_f16, rk.ctx_f32, chunk,
                rk.gemm_scratch, rk.gemm_scratch_b, false); !st.ok()) {
            return st;
        }
        if (auto st = kernels::launch_push_peer_and_signal_f32_to_f16(
                stream, rk.ctx_f32, peer_inbox, static_cast<uint64_t>(chunk) * H,
                rk.ingest_counter_dev, peer.ingest_signal_dev, sp_dev, 1u); !st.ok()) {
            return st;
        }
    }

    // 3. Single-launch wait + symmetric r0+r1 AllReduce + enc.output_norm -> ctx_norm_f16!
    {
        kernels::MTurnParams mt{};
        mt.residual_f32       = nullptr;
        mt.delta_f32          = rk.ctx_f32;
        mt.delta_peer_f16     = my_inbox;
        mt.pre_norm_w_f32     = rk.enc_output_norm_w;
        mt.norm_out_f16       = rk.ctx_norm_f16;
        mt.step_params_dev    = sp_dev;
        mt.T                  = chunk;
        mt.H                  = H;
        mt.rms_eps            = spec_.rms_eps;
        mt.peer_first_order   = (r == 1u);
        mt.local_delta_is_f16 = fuse_fc;
        mt.replace_residual   = true;
        mt.wait_signal_dev    = rk.ingest_signal_dev;
        mt.wait_phase_id      = 1u;
        if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) {
            return st;
        }
    }

    // 4. Project local KV heads into every layer's local SWA KV ring (HALF as many KV heads per rank!)
    // CAT5-R2-H1(a): Pack multiple layers' W_k & W_v into gemm_multi_f16_in_f16_out for ALL chunk sizes.
    const uint32_t max_layers_buf = (chunk > 0u) ? (kMaxIngestTokens / chunk) : 0u;
    const uint32_t max_layers_mat = std::max<uint32_t>(1u, static_cast<uint32_t>(kernels::kMaxMultiGemmMats / 2u));
    uint32_t layers_per_batch = std::min<uint32_t>(spec_.n_layers, std::min<uint32_t>(max_layers_buf, max_layers_mat));
    std::array<uint32_t, kernels::kMaxMultiGemmMats> scratch_rows{};
    while (layers_per_batch > 0u) {
        const size_t n_mats = static_cast<size_t>(layers_per_batch) * 2u;
        for (size_t i = 0u; i < n_mats; ++i) {
            scratch_rows[i] = KV_DIM_local;
        }
        if (kernels::gemm_multi_required_scratch_bytes(
                std::span<const uint32_t>(scratch_rows.data(), n_mats), H, chunk) <= rk.gemm_scratch_b) {
            break;
        }
        --layers_per_batch;
    }
    if (layers_per_batch >= 1u) {
        const size_t slice_elems = static_cast<size_t>(chunk) * KV_DIM_local;
        auto* k_base = static_cast<uint16_t*>(rk.k_f16);
        auto* v_base = static_cast<uint16_t*>(rk.v_f16);
        std::array<const kernels::WeightTensor*, kernels::kMaxMultiGemmMats> weights{};
        std::array<void*, kernels::kMaxMultiGemmMats>                        outs{};

        uint32_t l0 = 0u;
        while (l0 < spec_.n_layers) {
            const uint32_t l_cnt = std::min<uint32_t>(layers_per_batch, spec_.n_layers - l0);
            const size_t   n_m   = static_cast<size_t>(l_cnt) * 2u;
            for (uint32_t bi = 0u; bi < l_cnt; ++bi) {
                const uint32_t l = l0 + bi;
                weights[static_cast<size_t>(bi) * 2u + 0u] = &rk.layers[l].W_k;
                outs[static_cast<size_t>(bi) * 2u + 0u]    = k_base + static_cast<size_t>(bi) * slice_elems;
                weights[static_cast<size_t>(bi) * 2u + 1u] = &rk.layers[l].W_v;
                outs[static_cast<size_t>(bi) * 2u + 1u]    = v_base + static_cast<size_t>(bi) * slice_elems;
            }
            if (auto st = kernels::gemm_multi_f16_in_f16_out(
                    stream,
                    std::span<const kernels::WeightTensor* const>(weights.data(), n_m),
                    rk.ctx_norm_f16,
                    std::span<void* const>(outs.data(), n_m),
                    chunk, rk.gemm_scratch, rk.gemm_scratch_b); !st.ok()) {
                return st;
            }
            for (uint32_t bi = 0u; bi < l_cnt; ++bi) {
                const auto& layer = rk.layers[l0 + bi];
                kernels::QkvPrepParams qp{};
                qp.k_in_f16        = k_base + static_cast<size_t>(bi) * slice_elems;
                qp.v_in_f16        = v_base + static_cast<size_t>(bi) * slice_elems;
                qp.k_pool          = layer.k_pool_dev;
                qp.v_pool          = layer.v_pool_dev;
                qp.k_norm_w_f32    = layer.k_norm_w;
                qp.step_params_dev = sp_dev;
                qp.block_table_dev = rk.bt_dev;
                qp.T               = chunk;
                qp.n_head_q        = 0u;
                qp.n_head_kv       = rk.kv_assign.kv_head_count;
                qp.head_dim        = spec_.head_dim;
                qp.rope_dim        = spec_.rope_dim;
                qp.pos_base        = ctx_len_;
                qp.swa_ring_blocks = swa_ring_blocks_;
                qp.rms_eps         = spec_.rms_eps;
                qp.freq_base       = spec_.rope_freq_base;
                qp.rope_mode       = cfg_.rope_mode;
                qp.k_dtype         = kernels::KvDtype::F16;
                qp.v_dtype         = kernels::KvDtype::F16;
                if (auto st = kernels::launch_qkv_prep(stream, qp); !st.ok()) {
                    return st;
                }
            }
            l0 += l_cnt;
        }
        return core::Status::Ok();
    }

    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const auto& layer = rk.layers[l];
        if (auto st = kernels::gemm_f16_in_f16_out(
                stream, layer.W_k, rk.ctx_norm_f16, rk.k_f16, chunk, rk.gemm_scratch, rk.gemm_scratch_b, false); !st.ok()) {
            return st;
        }
        if (auto st = kernels::gemm_f16_in_f16_out(
                stream, layer.W_v, rk.ctx_norm_f16, rk.v_f16, chunk, rk.gemm_scratch, rk.gemm_scratch_b, false); !st.ok()) {
            return st;
        }
        kernels::QkvPrepParams qp{};
        qp.k_in_f16        = rk.k_f16;
        qp.v_in_f16        = rk.v_f16;
        qp.k_pool          = layer.k_pool_dev;
        qp.v_pool          = layer.v_pool_dev;
        qp.k_norm_w_f32    = layer.k_norm_w;
        qp.step_params_dev = sp_dev;
        qp.block_table_dev = rk.bt_dev;
        qp.T               = chunk;
        qp.n_head_q        = 0u;
        qp.n_head_kv       = rk.kv_assign.kv_head_count;
        qp.head_dim        = spec_.head_dim;
        qp.rope_dim        = spec_.rope_dim;
        qp.pos_base        = ctx_len_;
        qp.swa_ring_blocks = swa_ring_blocks_;
        qp.rms_eps         = spec_.rms_eps;
        qp.freq_base       = spec_.rope_freq_base;
        qp.rope_mode       = cfg_.rope_mode;
        qp.k_dtype         = kernels::KvDtype::F16;
        qp.v_dtype         = kernels::KvDtype::F16;
        if (auto st = kernels::launch_qkv_prep(stream, qp); !st.ok()) {
            return st;
        }
    }
    return core::Status::Ok();
#endif
}

core::Status DFlash2Drafter::ingest_taps_tp_sharded(
    const runtime::HipStream& stream,
    const void* const* tap_ptrs_dev,
    uint32_t n_taps,
    uint32_t n_tokens,
    const int32_t* accepted_slots_opt) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)stream; (void)tap_ptrs_dev; (void)n_taps; (void)n_tokens; (void)accepted_slots_opt;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    (void)stream;
    const uint32_t H = spec_.hidden_size;
    const bool use_header_taps =
        !tp_ranks_[0].header_tap_bufs_dev.empty() &&
        (tap_ptrs_dev[0] == tp_ranks_[0].header_tap_bufs_dev[0]);

    auto resolve_rank_tap_ptrs = [&](uint32_t r) -> const void* const* {
        const auto& rk = tp_ranks_[r];
        if (use_header_taps && rk.header_tap_bufs_dev.size() == n_taps) {
            return rk.header_tap_bufs_dev.data();
        }
        if (rk.tap_bufs_dev.size() == n_taps) {
            return rk.tap_bufs_dev.data();
        }
        return tap_ptrs_dev;
    };

    const size_t ptrs_bytes    = static_cast<size_t>(n_taps) * sizeof(const uint16_t*);
    const size_t max_dev_bytes = static_cast<size_t>(kMaxIngestTokens) * sizeof(int32_t);

    // Fast static HIP-Graphed path on physical TP=2 BAR1 P2P for single-chunk decode/verify updates (n_tokens <= 16)
    if (tp_p2p_active_ && n_tokens <= 16u && (256u + ptrs_bytes) <= max_dev_bytes) {
        const uint64_t next_isq = ++ingest_step_seq_;
        const uint32_t slot     = ingest_meta_slot_ & 1u;
        ingest_meta_slot_ ^= 1u;
        const uint32_t T_exec = (n_tokens == 1u) ? 1u : 16u;
        const runtime::GraphKey key{
            kDFlashTpIngestGraphTag,
            T_exec,
            ((accepted_slots_opt != nullptr) ? 1u : 0u) | (slot << 1u)};

        constexpr size_t kFastSlotStride = 1024u;
        const bool both_cached =
            cfg_.enable_graphs &&
            tp_ranks_[0].graph_cache.contains(key) &&
            tp_ranks_[1].graph_cache.contains(key);

        // Single parallel pass: write coherent zero-copy ingest metadata + StepParams
        // (ZERO hipMemcpyAsync / __amd_rocclr_copyBuffer blits!) and immediately replay if cached!
        if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = const_cast<runtime::HipStream&>(*rk.stream);
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();

                uint8_t* meta_h = rk.ingest_meta_pinned.host_as<uint8_t>() + static_cast<size_t>(slot) * kFastSlotStride;
                if (accepted_slots_opt != nullptr) {
                    std::memcpy(meta_h, accepted_slots_opt, static_cast<size_t>(n_tokens) * sizeof(int32_t));
                }
                const void* const* r_taps = resolve_rank_tap_ptrs(r);
                auto* ptrs_h = reinterpret_cast<const uint16_t**>(meta_h + 256u);
                for (uint32_t i = 0u; i < n_taps; ++i) {
                    ptrs_h[i] = static_cast<const uint16_t*>(r_taps[i]);
                }

                auto* isp = reinterpret_cast<runtime::StepParams*>(meta_h + 512u);
                *isp = runtime::StepParams{};
                isp->step_seq           = next_isq;
                isp->pos                = ctx_len_;
                isp->n_kv               = ctx_len_ + n_tokens;
                isp->n_tokens           = n_tokens;
                isp->swa_window         = spec_.sliding_window;
                isp->kv_block_table_dev = rk.bt_dev;
                std::atomic_thread_fence(std::memory_order_release);

                if (both_cached) {
                    if (auto gst = rk.graph_cache.launch_cached(key, strm); !gst.ok()) {
                        return gst;
                    }
                    strm.flush();
                    return core::Status::Ok();
                }
                return core::Status::Ok();
            }); !st.ok()) {
            return st;
        }
        if (both_cached) {
            ctx_len_             += n_tokens;
            ctx_tokens_ingested_ += n_tokens;
            return core::Status::Ok();
        }

        if (cfg_.enable_graphs) {
            auto capture_ingest_rank = [&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = const_cast<runtime::HipStream&>(*rk.stream);
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();
                const uint8_t* meta_dev = rk.ingest_meta_pinned.device_as<uint8_t>() + static_cast<size_t>(slot) * kFastSlotStride;
                const auto* const* tap_table_dev = reinterpret_cast<const uint16_t* const*>(meta_dev + 256u);
                const int32_t* slots_dev = (accepted_slots_opt != nullptr)
                                               ? reinterpret_cast<const int32_t*>(meta_dev)
                                               : nullptr;
                const auto* sp_dev = reinterpret_cast<const runtime::StepParams*>(meta_dev + 512u);
                return rk.graph_cache.capture_if_missing(
                    key, strm, [&](runtime::HipStream& s) {
                        return record_tp_ingest_rank_p2p(
                            r, s, tap_table_dev, slots_dev, sp_dev, T_exec, slot);
                    });
            };
            bool both_captured = false;
            if (!tp_world_->config().same_gpu_virtual) {
                both_captured = tp_world_->parallel_for_ranks(capture_ingest_rank).ok();
            } else {
                both_captured = capture_ingest_rank(0u).ok() && capture_ingest_rank(1u).ok();
            }
            if (both_captured) {
                if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& rk   = tp_ranks_[r];
                        auto& strm = const_cast<runtime::HipStream&>(*rk.stream);
                        auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                        if (!dg.ok()) return dg.status();
                        if (auto gst = rk.graph_cache.launch_cached(key, strm); !gst.ok()) {
                            return gst;
                        }
                        strm.flush();
                        return core::Status::Ok();
                    }); !st.ok()) {
                    return st;
                }
                ctx_len_             += n_tokens;
                ctx_tokens_ingested_ += n_tokens;
                return core::Status::Ok();
            }
        }

        // --no-graphs (or capture fallback): run both ranks concurrently so BAR1 signals never deadlock!
        if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = const_cast<runtime::HipStream&>(*rk.stream);
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();
                const uint8_t* meta_dev = rk.ingest_meta_pinned.device_as<uint8_t>() + static_cast<size_t>(slot) * kFastSlotStride;
                const auto* const* tap_table_dev = reinterpret_cast<const uint16_t* const*>(meta_dev + 256u);
                const int32_t* slots_dev = (accepted_slots_opt != nullptr)
                                               ? reinterpret_cast<const int32_t*>(meta_dev)
                                               : nullptr;
                const auto* sp_dev = reinterpret_cast<const runtime::StepParams*>(meta_dev + 512u);
                return record_tp_ingest_rank_p2p(
                    r, strm, tap_table_dev, slots_dev, sp_dev, T_exec, slot);
            }); !st.ok()) {
            return st;
        }
        ctx_len_             += n_tokens;
        ctx_tokens_ingested_ += n_tokens;
        return core::Status::Ok();
    }

    // Multi-token prompt tap ingestion (n_tokens > 16):
    // Region B layout: [2048..6144) = 8-slot StepParams ring, [6144..) = tap_table + slots
    constexpr size_t kMultiIngestSpOffset   = 2048u;
    constexpr size_t kMultiIngestMetaOffset = 2048u + 8u * 512u;
    for (uint32_t r = 0u; r < tp_world_size_; ++r) {
        auto& rk = tp_ranks_[r];
        auto* tap_table_h = reinterpret_cast<const uint16_t**>(
            rk.ingest_meta_pinned.host_as<uint8_t>() + kMultiIngestMetaOffset);
        const void* const* r_taps = resolve_rank_tap_ptrs(r);
        for (uint32_t i = 0u; i < n_taps; ++i) {
            tap_table_h[i] = static_cast<const uint16_t*>(r_taps[i]);
        }
    }

    // Physical 2-GPU BAR1 P2P fast path for n_tokens > 16:
    // eliminates ALL host-sync allreduce_sum_fp32 bubbles & fuses multi-layer W_k/W_v projections!
    if (tp_p2p_active_) {
        uint32_t cursor    = 0u;
        uint32_t chunk_idx = 0u;
        while (cursor < n_tokens) {
            if (chunk_idx >= 8u && (chunk_idx & 7u) == 0u) {
                if (auto st = tp_world_->synchronize_all(); !st.ok()) {
                    return st;
                }
            }
            const uint32_t chunk     = std::min<uint32_t>(kMaxIngestTokens, n_tokens - cursor);
            const uint64_t next_isq  = ++ingest_step_seq_;
            const uint32_t inbox_sl  = ingest_meta_slot_ & 1u;
            ingest_meta_slot_       ^= 1u;
            const uint32_t sp_slot   = chunk_idx & 7u;

            if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rk   = tp_ranks_[r];
                    auto& peer = tp_ranks_[1u - r];
                    auto& strm = *rk.stream;
                    auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                    if (!dg.ok()) return dg.status();

                    const uint32_t KV_DIM_local = rk.kv_assign.kv_head_count * spec_.head_dim;
                    auto* multi_base_h   = rk.ingest_meta_pinned.host_as<uint8_t>() + kMultiIngestMetaOffset;
                    auto* multi_base_dev = rk.ingest_meta_pinned.device_as<uint8_t>() + kMultiIngestMetaOffset;
                    const auto* const* tap_table_dev = reinterpret_cast<const uint16_t* const*>(multi_base_dev);
                    const int32_t* slots_dev = nullptr;
                    if (accepted_slots_opt != nullptr) {
                        auto* slots_h = reinterpret_cast<int32_t*>(
                            multi_base_h + align_up_256_u64(static_cast<uint64_t>(n_taps) * sizeof(const uint16_t*)));
                        std::memcpy(slots_h, accepted_slots_opt + cursor, static_cast<size_t>(chunk) * sizeof(int32_t));
                        hipError_t err = hipMemcpyAsync(
                            rk.ingest_slots_dev, slots_h, static_cast<size_t>(chunk) * sizeof(int32_t),
                            hipMemcpyHostToDevice, strm.native_handle());
                        if (err != hipSuccess) {
                            return runtime::hip_error_status(err, "DFlash2Drafter::ingest_taps_tp_sharded: hipMemcpyAsync(slots)", strm.device_id());
                        }
                        slots_dev = rk.ingest_slots_dev;
                    }

                    auto* isp_h = reinterpret_cast<runtime::StepParams*>(
                        rk.ingest_meta_pinned.host_as<uint8_t>() + kMultiIngestSpOffset + static_cast<size_t>(sp_slot) * 512u);
                    const auto* isp_dev = reinterpret_cast<const runtime::StepParams*>(
                        rk.ingest_meta_pinned.device_as<uint8_t>() + kMultiIngestSpOffset + static_cast<size_t>(sp_slot) * 512u);
                    *isp_h = runtime::StepParams{};
                    isp_h->step_seq           = next_isq;
                    isp_h->pos                = ctx_len_;
                    isp_h->n_kv               = ctx_len_ + chunk;
                    isp_h->n_tokens           = chunk;
                    isp_h->swa_window         = spec_.sliding_window;
                    isp_h->kv_block_table_dev = rk.bt_dev;
                    std::atomic_thread_fence(std::memory_order_release);

                    // 1. Concat local FC column shard + col-sharded W_fc GEMM (with fused BAR1 FP16 push + signal when chunk <= 64!)
                    if (auto s = detail::hip_launch_dflash2_concat_taps(
                            strm, tap_table_dev, slots_dev,
                            static_cast<uint16_t*>(rk.concat_taps_f16), n_taps, chunk, H, cursor, nullptr,
                            static_cast<uint32_t>(rk.fc_col_shard.start),
                            static_cast<uint32_t>(rk.fc_col_shard.count())); !s.ok()) {
                        return s;
                    }
                    void*       peer_inbox = peer.ingest_peer_inbox_buf[inbox_sl].data();
                    const void* my_inbox   = rk.ingest_peer_inbox_buf[inbox_sl].data();
                    const bool  fuse_fc_f16 = kernels::can_fuse_gemm_prefill_peer_push_f16(
                        rk.W_fc.rows, rk.W_fc.cols, chunk, false);
                    if (fuse_fc_f16) {
                        kernels::GemmPeerPushF16 pp{};
                        pp.peer_dst_f16       = peer_inbox;
                        pp.local_done_counter = rk.ingest_counter_dev;
                        pp.peer_signal_dev    = peer.ingest_signal_dev;
                        pp.step_params_dev    = isp_dev;
                        pp.phase_id           = 1u;
                        pp.local_also_f16     = true;
                        if (auto s = kernels::gemm_f16_in_f32_out_peer_push_f16(
                                strm, rk.W_fc, rk.concat_taps_f16, rk.ctx_f32, chunk,
                                rk.gemm_scratch, rk.gemm_scratch_b, pp, false, 1u); !s.ok()) {
                            return s;
                        }
                    } else {
                        if (auto s = kernels::gemm_f16_in_f32_out(
                                strm, rk.W_fc, rk.concat_taps_f16, rk.ctx_f32, chunk,
                                rk.gemm_scratch, rk.gemm_scratch_b, false); !s.ok()) {
                            return s;
                        }
                        if (auto s = kernels::launch_push_peer_and_signal_f32_to_f16(
                                strm, rk.ctx_f32, peer_inbox, static_cast<uint64_t>(chunk) * H,
                                rk.ingest_counter_dev, peer.ingest_signal_dev, isp_dev, 1u); !s.ok()) {
                            return s;
                        }
                    }

                    // 2. Hardware BAR1 wait + fused AllReduce + enc.output_norm -> ctx_norm_f16
                    {
                        kernels::MTurnParams mt{};
                        mt.residual_f32       = nullptr;
                        mt.delta_f32          = rk.ctx_f32;
                        mt.delta_peer_f16     = my_inbox;
                        mt.pre_norm_w_f32     = rk.enc_output_norm_w;
                        mt.norm_out_f16       = rk.ctx_norm_f16;
                        mt.step_params_dev    = isp_dev;
                        mt.T                  = chunk;
                        mt.H                  = H;
                        mt.rms_eps            = spec_.rms_eps;
                        mt.peer_first_order   = (r == 1u);
                        mt.local_delta_is_f16 = fuse_fc_f16;
                        mt.replace_residual   = true;
                        mt.wait_signal_dev    = rk.ingest_signal_dev;
                        mt.wait_phase_id      = 1u;
                        if (auto s = kernels::launch_m_turn(strm, mt); !s.ok()) {
                            return s;
                        }
                    }

                    // 3. Fused multi-layer W_k/W_v projection + per-layer SWA KV scatter
                    const bool can_pack_all_kv =
                        (spec_.n_layers >= 2u) &&
                        (static_cast<uint64_t>(spec_.n_layers) * chunk <= kMaxIngestTokens);
                    if (can_pack_all_kv) {
                        const size_t slice_elems = static_cast<size_t>(chunk) * KV_DIM_local;
                        auto* k_base = static_cast<uint16_t*>(rk.k_f16);
                        auto* v_base = static_cast<uint16_t*>(rk.v_f16);
                        std::vector<const kernels::WeightTensor*> weights;
                        std::vector<void*>                        outs;
                        weights.reserve(static_cast<size_t>(spec_.n_layers) * 2u);
                        outs.reserve(static_cast<size_t>(spec_.n_layers) * 2u);
                        for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
                            weights.push_back(&rk.layers[l].W_k);
                            outs.push_back(k_base + static_cast<size_t>(l) * slice_elems);
                            weights.push_back(&rk.layers[l].W_v);
                            outs.push_back(v_base + static_cast<size_t>(l) * slice_elems);
                        }
                        size_t m = 0u;
                        while (m < weights.size()) {
                            const size_t batch = std::min<size_t>(weights.size() - m, kernels::kMaxMultiGemmMats);
                            if (batch >= 2u) {
                                if (auto s = kernels::gemm_multi_f16_in_f16_out(
                                        strm,
                                        std::span<const kernels::WeightTensor* const>(weights.data() + m, batch),
                                        rk.ctx_norm_f16,
                                        std::span<void* const>(outs.data() + m, batch),
                                        chunk, rk.gemm_scratch, rk.gemm_scratch_b); !s.ok()) {
                                    return s;
                                }
                                m += batch;
                            } else {
                                if (auto s = kernels::gemm_f16_in_f16_out(
                                        strm, *weights[m], rk.ctx_norm_f16, outs[m], chunk,
                                        rk.gemm_scratch, rk.gemm_scratch_b, false); !s.ok()) {
                                    return s;
                                }
                                m += 1u;
                            }
                        }
                        for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
                            const auto& layer = rk.layers[l];
                            kernels::QkvPrepParams qp{};
                            qp.k_in_f16        = k_base + static_cast<size_t>(l) * slice_elems;
                            qp.v_in_f16        = v_base + static_cast<size_t>(l) * slice_elems;
                            qp.k_pool          = layer.k_pool_dev;
                            qp.v_pool          = layer.v_pool_dev;
                            qp.k_norm_w_f32    = layer.k_norm_w;
                            qp.block_table_dev = rk.bt_dev;
                            qp.T               = chunk;
                            qp.n_head_q        = 0u;
                            qp.n_head_kv       = rk.kv_assign.kv_head_count;
                            qp.head_dim        = spec_.head_dim;
                            qp.rope_dim        = spec_.rope_dim;
                            qp.pos_base        = ctx_len_;
                            qp.swa_ring_blocks = swa_ring_blocks_;
                            qp.rms_eps         = spec_.rms_eps;
                            qp.freq_base       = spec_.rope_freq_base;
                            qp.rope_mode       = cfg_.rope_mode;
                            qp.k_dtype         = kernels::KvDtype::F16;
                            qp.v_dtype         = kernels::KvDtype::F16;
                            if (auto s = kernels::launch_qkv_prep(strm, qp); !s.ok()) {
                                return s;
                            }
                        }
                    } else {
                        for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
                            const auto& layer = rk.layers[l];
                            const kernels::WeightTensor* kv_w[2] = {&layer.W_k, &layer.W_v};
                            void* kv_o[2]                        = {rk.k_f16, rk.v_f16};
                            if (auto s = kernels::gemm_multi_f16_in_f16_out(
                                    strm, kv_w, rk.ctx_norm_f16, kv_o, chunk,
                                    rk.gemm_scratch, rk.gemm_scratch_b); !s.ok()) {
                                return s;
                            }
                            kernels::QkvPrepParams qp{};
                            qp.k_in_f16        = rk.k_f16;
                            qp.v_in_f16        = rk.v_f16;
                            qp.k_pool          = layer.k_pool_dev;
                            qp.v_pool          = layer.v_pool_dev;
                            qp.k_norm_w_f32    = layer.k_norm_w;
                            qp.block_table_dev = rk.bt_dev;
                            qp.T               = chunk;
                            qp.n_head_q        = 0u;
                            qp.n_head_kv       = rk.kv_assign.kv_head_count;
                            qp.head_dim        = spec_.head_dim;
                            qp.rope_dim        = spec_.rope_dim;
                            qp.pos_base        = ctx_len_;
                            qp.swa_ring_blocks = swa_ring_blocks_;
                            qp.rms_eps         = spec_.rms_eps;
                            qp.freq_base       = spec_.rope_freq_base;
                            qp.rope_mode       = cfg_.rope_mode;
                            qp.k_dtype         = kernels::KvDtype::F16;
                            qp.v_dtype         = kernels::KvDtype::F16;
                            if (auto s = kernels::launch_qkv_prep(strm, qp); !s.ok()) {
                                return s;
                            }
                        }
                    }
                    return core::Status::Ok();
                }); !st.ok()) {
                return st;
            }
            ctx_len_             += chunk;
            ctx_tokens_ingested_ += chunk;
            cursor               += chunk;
            ++chunk_idx;
        }
        return core::Status::Ok();
    }

    std::vector<float*> ctx_ptrs(tp_world_size_, nullptr);
    for (uint32_t r = 0u; r < tp_world_size_; ++r) {
        ctx_ptrs[r] = tp_ranks_[r].ctx_f32;
    }

    uint32_t cursor = 0u;
    while (cursor < n_tokens) {
        const uint32_t chunk = std::min<uint32_t>(kMaxIngestTokens, n_tokens - cursor);

        // Phase A: per-rank concat_taps + col-sharded W_fc -> rk.ctx_f32
        if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = *rk.stream;
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();

                auto* multi_base_h   = rk.ingest_meta_pinned.host_as<uint8_t>() + kMultiIngestMetaOffset;
                auto* multi_base_dev = rk.ingest_meta_pinned.device_as<uint8_t>() + kMultiIngestMetaOffset;
                const auto* const* tap_table_dev = reinterpret_cast<const uint16_t* const*>(multi_base_dev);
                const int32_t* slots_dev = nullptr;
                if (accepted_slots_opt != nullptr) {
                    auto* slots_h = reinterpret_cast<int32_t*>(
                        multi_base_h + align_up_256_u64(static_cast<uint64_t>(n_taps) * sizeof(const uint16_t*)));
                    std::memcpy(slots_h, accepted_slots_opt + cursor, static_cast<size_t>(chunk) * sizeof(int32_t));
                    hipError_t err = hipMemcpyAsync(
                        rk.ingest_slots_dev, slots_h, static_cast<size_t>(chunk) * sizeof(int32_t),
                        hipMemcpyHostToDevice, strm.native_handle());
                    if (err != hipSuccess) {
                        return runtime::hip_error_status(err, "DFlash2Drafter::ingest_taps_tp_sharded: hipMemcpyAsync(slots_multi)", strm.device_id());
                    }
                    slots_dev = rk.ingest_slots_dev;
                }

                if (auto s = detail::hip_launch_dflash2_concat_taps(
                        strm, tap_table_dev, slots_dev,
                        static_cast<uint16_t*>(rk.concat_taps_f16), n_taps, chunk, H, cursor, nullptr,
                        static_cast<uint32_t>(rk.fc_col_shard.start),
                        static_cast<uint32_t>(rk.fc_col_shard.count())); !s.ok()) {
                    return s;
                }
                return kernels::gemm_f16_in_f32_out(
                    strm, rk.W_fc, rk.concat_taps_f16, rk.ctx_f32, chunk,
                    rk.gemm_scratch, rk.gemm_scratch_b, false);
            }); !st.ok()) {
            return st;
        }

        // Phase B: deterministic AllReduce sum of W_fc partials across all ranks
        if (auto st = tp_world_->allreduce_sum_fp32(ctx_ptrs, static_cast<size_t>(chunk) * H, chunk); !st.ok()) {
            return st;
        }

        // Phase C: enc.output_norm + per-rank local KV projection & SWA ring scatter
        if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = *rk.stream;
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();

                if (auto s = kernels::launch_rmsnorm_f32_to_f16(
                        strm, rk.ctx_f32, rk.enc_output_norm_w, rk.ctx_norm_f16, chunk, H, spec_.rms_eps); !s.ok()) {
                    return s;
                }
                for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
                    const auto& layer = rk.layers[l];
                    if (auto s = kernels::gemm_f16_in_f16_out(
                            strm, layer.W_k, rk.ctx_norm_f16, rk.k_f16, chunk,
                            rk.gemm_scratch, rk.gemm_scratch_b, false); !s.ok()) {
                        return s;
                    }
                    if (auto s = kernels::gemm_f16_in_f16_out(
                            strm, layer.W_v, rk.ctx_norm_f16, rk.v_f16, chunk,
                            rk.gemm_scratch, rk.gemm_scratch_b, false); !s.ok()) {
                        return s;
                    }
                    kernels::QkvPrepParams qp{};
                    qp.k_in_f16        = rk.k_f16;
                    qp.v_in_f16        = rk.v_f16;
                    qp.k_pool          = layer.k_pool_dev;
                    qp.v_pool          = layer.v_pool_dev;
                    qp.k_norm_w_f32    = layer.k_norm_w;
                    qp.block_table_dev = rk.bt_dev;
                    qp.T               = chunk;
                    qp.n_head_q        = 0u;
                    qp.n_head_kv       = rk.kv_assign.kv_head_count;
                    qp.head_dim        = spec_.head_dim;
                    qp.rope_dim        = spec_.rope_dim;
                    qp.pos_base        = ctx_len_;
                    qp.swa_ring_blocks = swa_ring_blocks_;
                    qp.rms_eps         = spec_.rms_eps;
                    qp.freq_base       = spec_.rope_freq_base;
                    qp.rope_mode       = cfg_.rope_mode;
                    qp.k_dtype         = kernels::KvDtype::F16;
                    qp.v_dtype         = kernels::KvDtype::F16;
                    if (auto s = kernels::launch_qkv_prep(strm, qp); !s.ok()) {
                        return s;
                    }
                }
                return core::Status::Ok();
            }); !st.ok()) {
            return st;
        }

        ctx_len_             += chunk;
        ctx_tokens_ingested_ += chunk;
        cursor               += chunk;
    }
    return core::Status::Ok();
#endif
}

core::Status DFlash2Drafter::record_draft_graph(
    const runtime::HipStream& stream,
    uint32_t B,
    bool include_head_tail,
    bool short_kv) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)stream; (void)B; (void)include_head_tail; (void)short_kv;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    const runtime::StepParams* sp_dev = step_params_.device_ptr();
    const uint32_t H       = spec_.hidden_size;
    const uint32_t n_draft = B - 1u;

    // 1. Assemble [anchor, mask, ..., mask] directly on GPU & lookup embeddings from shared target W_embd
    if (auto st = detail::hip_launch_dflash2_assemble_block_tokens(
            stream, block_tokens_dev_, sp_dev, 0, spec_.mask_token_id, B); !st.ok()) {
        return st;
    }
    if (auto st = kernels::embed_lookup_repacked(
            stream, W_embd_active_, block_tokens_dev_, B, res_a_f32_, 1.0f); !st.ok()) {
        return st;
    }

    // Layer 0 pre-attention RMSNorm (with optional scaleless embed_norm fused in-place)
    {
        kernels::MTurnParams mt0{};
        mt0.residual_f32                = res_a_f32_;
        mt0.pre_norm_w_f32              = layers_[0].attn_norm_w;
        mt0.norm_out_f16                = h_norm_f16_;
        mt0.T                           = B;
        mt0.H                           = H;
        mt0.rms_eps                     = spec_.rms_eps;
        mt0.normalize_residual_in_place = cfg_.apply_embed_norm;
        if (auto st = kernels::launch_m_turn(stream, mt0); !st.ok()) {
            return st;
        }
    }

    // 2. Draft transformer layers (non-causal cross+self block attention + GroupedDynamicCausalConv)
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const auto& layer = layers_[l];
        const auto& lo    = layer_layouts_[l];

        // Attention prepare: pre-sublayer 2-tap grouped dynamic causal conv on h_norm_f16_
        const void* attn_in_f16 = h_norm_f16_;
        if (lo.has_attn_conv) {
            if (auto st = kernels::gemm_f16_in_f32_out(
                    stream, layer.W_attn_conv_proj, h_norm_f16_, conv_delta_f32_,
                    B, gemm_scratch_, gemm_scratch_b_, false); !st.ok()) {
                return st;
            }
            DFlash2DynConvParams cp{};
            cp.stream0_f16    = h_norm_f16_;
            cp.conv_base_f32  = layer.attn_conv_base;
            cp.conv_delta_f32 = conv_delta_f32_;
            cp.out_f16        = h_conv_f16_;
            cp.B              = B;
            cp.H              = H;
            cp.group_size     = spec_.conv_group_size;
            cp.stream_mode    = 0u;
            if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                return st;
            }
            attn_in_f16 = h_conv_f16_;
        }

        // Fused QKV projection
        if (auto st = kernels::gemm_qkvg_f16_in_f16_out(
                stream, layer.W_q, layer.W_k, layer.W_v, nullptr,
                attn_in_f16, q_f16_, k_f16_, v_f16_, nullptr,
                B, gemm_scratch_, gemm_scratch_b_); !st.ok()) {
            return st;
        }

        // Q/K norm + RoPE + ephemeral block KV scatter at slots [ctx_len .. ctx_len + B)
        kernels::QkvPrepParams qp{};
        qp.q_in_f16        = q_f16_;
        qp.k_in_f16        = k_f16_;
        qp.v_in_f16        = v_f16_;
        qp.q_out_f16       = q_f16_;
        qp.k_pool          = layer.k_pool_dev;
        qp.v_pool          = layer.v_pool_dev;
        qp.q_norm_w_f32    = layer.q_norm_w;
        qp.k_norm_w_f32    = layer.k_norm_w;
        qp.step_params_dev = sp_dev;
        qp.block_table_dev = bt_dev_;
        qp.T               = B;
        qp.n_head_q        = spec_.n_head_q;
        qp.n_head_kv       = spec_.n_head_kv;
        qp.head_dim        = spec_.head_dim;
        qp.rope_dim        = spec_.rope_dim;
        qp.swa_ring_blocks = swa_ring_blocks_;
        qp.rms_eps         = spec_.rms_eps;
        qp.freq_base       = spec_.rope_freq_base;
        qp.rope_mode       = cfg_.rope_mode;
        qp.k_dtype         = kernels::KvDtype::F16;
        qp.v_dtype         = kernels::KvDtype::F16;
        if (auto st = kernels::launch_qkv_prep(stream, qp); !st.ok()) {
            return st;
        }

        // Non-causal (causal = false) cross+self block attention over context KV || block KV!
        kernels::PagedAttentionParams ap{};
        ap.q_f16           = q_f16_;
        ap.k_pool          = layer.k_pool_dev;
        ap.v_pool          = layer.v_pool_dev;
        ap.out_f16         = attn_out_f16_;
        ap.step_params_dev = sp_dev;
        ap.block_table_dev = bt_dev_;
        ap.scratch         = fa2_scratch_;
        ap.scratch_bytes   = fa2_scratch_b_;
        ap.T               = B;
        ap.n_head_q        = spec_.n_head_q;
        ap.n_head_kv       = spec_.n_head_kv;
        ap.head_dim        = spec_.head_dim;
        ap.swa_window      = spec_.sliding_window;
        ap.swa_ring_blocks = swa_ring_blocks_;
        ap.max_n_kv_hint       = spec_.sliding_window + B;
        ap.num_splits_override = short_kv ? 1u : dflash_wmma_fa2_splits(spec_);
        ap.causal              = spec_.causal; // false for DFlash2!
        ap.k_dtype         = kernels::KvDtype::F16;
        ap.v_dtype         = kernels::KvDtype::F16;
        if (auto st = kernels::launch_paged_attention(stream, ap); !st.ok()) {
            return st;
        }

        // Attention output projection -> branch_f32
        if (auto st = kernels::gemm_f16_in_f32_out(
                stream, layer.W_o, attn_out_f16_, branch_f32_, B, gemm_scratch_, gemm_scratch_b_, false); !st.ok()) {
            return st;
        }

        // Attention finish (post-sublayer 2-tap dynamic causal conv) + residual add + FFN pre-norm
        const float* attn_delta = branch_f32_;
        if (lo.has_attn_conv) {
            DFlash2DynConvParams cp{};
            cp.stream1_f32    = branch_f32_;
            cp.conv_base_f32  = layer.attn_conv_base;
            cp.conv_delta_f32 = conv_delta_f32_;
            cp.out_f32        = res_b_f32_;
            cp.B              = B;
            cp.H              = H;
            cp.group_size     = spec_.conv_group_size;
            cp.stream_mode    = 1u;
            if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                return st;
            }
            attn_delta = res_b_f32_;
        }
        {
            kernels::MTurnParams mt{};
            mt.residual_f32   = res_a_f32_;
            mt.delta_f32      = attn_delta;
            mt.pre_norm_w_f32 = layer.ffn_norm_w;
            mt.norm_out_f16   = h_norm_f16_;
            mt.T              = B;
            mt.H              = H;
            mt.rms_eps        = spec_.rms_eps;
            if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) {
                return st;
            }
        }

        // FFN prepare: pre-sublayer 2-tap grouped dynamic causal conv on h_norm_f16_
        const void* ffn_in_f16 = h_norm_f16_;
        if (lo.has_ffn_conv) {
            if (auto st = kernels::gemm_f16_in_f32_out(
                    stream, layer.W_ffn_conv_proj, h_norm_f16_, conv_delta_f32_,
                    B, gemm_scratch_, gemm_scratch_b_, false); !st.ok()) {
                return st;
            }
            DFlash2DynConvParams cp{};
            cp.stream0_f16    = h_norm_f16_;
            cp.conv_base_f32  = layer.ffn_conv_base;
            cp.conv_delta_f32 = conv_delta_f32_;
            cp.out_f16        = h_conv_f16_;
            cp.B              = B;
            cp.H              = H;
            cp.group_size     = spec_.conv_group_size;
            cp.stream_mode    = 0u;
            if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                return st;
            }
            ffn_in_f16 = h_conv_f16_;
        }

        // Dense SwiGLU FFN
        if (auto st = kernels::gemm_swiglu_f16_in_f16_out(
                stream, layer.W_ffn_gate, layer.W_ffn_up, ffn_in_f16, ffn_hidden_f16_,
                B, gemm_scratch_, gemm_scratch_b_); !st.ok()) {
            return st;
        }
        if (auto st = kernels::gemm_f16_in_f32_out(
                stream, layer.W_ffn_down, ffn_hidden_f16_, branch_f32_,
                B, gemm_scratch_, gemm_scratch_b_, false); !st.ok()) {
            return st;
        }

        // FFN finish (post-sublayer 2-tap dynamic causal conv) + residual add + next pre-norm (or output_norm)
        const float* ffn_delta = branch_f32_;
        if (lo.has_ffn_conv) {
            DFlash2DynConvParams cp{};
            cp.stream1_f32    = branch_f32_;
            cp.conv_base_f32  = layer.ffn_conv_base;
            cp.conv_delta_f32 = conv_delta_f32_;
            cp.out_f32        = res_b_f32_;
            cp.B              = B;
            cp.H              = H;
            cp.group_size     = spec_.conv_group_size;
            cp.stream_mode    = 1u;
            if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                return st;
            }
            ffn_delta = res_b_f32_;
        }
        {
            const float* next_w = (l + 1u < spec_.n_layers) ? layers_[l + 1u].attn_norm_w : output_norm_w_;
            kernels::MTurnParams mt{};
            mt.residual_f32   = res_a_f32_;
            mt.delta_f32      = ffn_delta;
            mt.pre_norm_w_f32 = next_w;
            mt.norm_out_f16   = h_norm_f16_;
            mt.T              = B;
            mt.H              = H;
            mt.rms_eps        = spec_.rms_eps;
            if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) {
                return st;
            }
        }
    }

    if (!include_head_tail) {
        return core::Status::Ok();
    }

    // 3. Shared target LM head on masked draft slots 1..B-1 -> unary top-K candidates
    const void* draft_hidden_f16 = static_cast<const uint16_t*>(h_norm_f16_) + H;
    const uint32_t lm_vocab      = W_lm_head_active_.rows;
    if (auto st = kernels::gemm_f16_in_f32_out(
            stream, W_lm_head_active_, draft_hidden_f16, draft_logits_f32_,
            n_draft, gemm_scratch_, gemm_scratch_b_, false); !st.ok()) {
        return st;
    }
    kernels::VTopKLocalParams vp{};
    vp.logits_f32    = draft_logits_f32_;
    vp.out_rows_dev  = unary_vtopk_pinned_.device_as<kernels::VTopKRow>();
    vp.scratch       = vtopk_scratch_;
    vp.scratch_bytes = vtopk_scratch_b_;
    vp.T             = n_draft;
    vp.vocab_local   = lm_vocab;
    vp.vocab_offset  = 0u;
    vp.k             = std::min<uint32_t>(spec_.selector_top_k, lm_vocab);
    vp.skip_lse      = true;
    // Fuse logit scale + tanh softcap directly into k_vtopk_block_pass (eliminates 24 MB DRAM round-trip!)
    if (std::fabs(cfg_.lm_logit_scale - 1.0f) > 1e-7f || cfg_.lm_logit_softcap > 0.0f) {
        vp.logit_scale = cfg_.lm_logit_scale;
        vp.softcap     = cfg_.lm_logit_softcap;
    }
    if (auto st = kernels::launch_tp_vtopk_local(stream, vp); !st.ok()) {
        return st;
    }

    // 5. GPU Bilinear Candidate Selector reading host-mapped BF16/F16 codebooks (0 MiB VRAM!)
    if (spec_.has_selector) {
        if (auto st = kernels::gemm_f16_in_f32_out(
                stream, W_selector_hidden_, draft_hidden_f16, selector_proj_f32_,
                n_draft, gemm_scratch_, gemm_scratch_b_, false); !st.ok()) {
            return st;
        }
        DFlash2SelectorScoreParams ssp{};
        ssp.unary_vtopk_dev   = unary_vtopk_pinned_.device_as<const kernels::VTopKRow>();
        ssp.selector_proj_f32 = selector_proj_f32_;
        ssp.pred_codebook_dev = cfg_.selector_codebooks_in_vram
                                    ? pred_codebook_vram_.as<const uint16_t>()
                                    : pred_codebook_pinned_.device_as<const uint16_t>();
        ssp.succ_codebook_dev = cfg_.selector_codebooks_in_vram
                                    ? succ_codebook_vram_.as<const uint16_t>()
                                    : succ_codebook_pinned_.device_as<const uint16_t>();
        ssp.scores_out_f32    = selector_scores_pinned_.device_as<float>();
        ssp.step_params_dev   = sp_dev;
        ssp.anchor_token      = 0;
        ssp.n_slots           = n_draft;
        ssp.top_k             = spec_.selector_top_k;
        ssp.rank              = spec_.selector_rank;
        ssp.vocab_size        = spec_.vocab_size;
        ssp.codebook_is_bf16  = codebook_is_bf16_;
        if (auto st = launch_dflash2_selector_score(stream, ssp); !st.ok()) {
            return st;
        }
    }

    // 6. Lock-free coherent mailbox completion publish (zero hipStreamSynchronize!)
    return detail::hip_launch_dflash2_publish_ready(stream, mailbox_.device_ptr(), sp_dev, 0u);
#endif
}

core::Status DFlash2Drafter::launch_tp_lm_head_and_selector(
    const runtime::HipStream& stream,
    uint32_t B) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)stream; (void)B;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    const runtime::StepParams* sp_dev = step_params_.device_ptr();
    const uint32_t H       = spec_.hidden_size;
    const uint32_t n_draft = B - 1u;
    const uint32_t world   = 1u + static_cast<uint32_t>(tp_peer_lm_ranks_.size());
    const void* draft_hidden_f16 = static_cast<const uint16_t*>(h_norm_f16_) + H;
    const size_t hidden_bytes    = static_cast<size_t>(n_draft) * H * sizeof(uint16_t);
    auto* partials_dev = tp_vtopk_partials_pinned_.device_as<kernels::VTopKRow>();

    // Record rank-0 hidden ready event so peer ranks can immediately copy 200 KB & run split-row LM head
    if (auto st = tp_hidden_ready_event_.record(stream); !st.ok()) {
        return st;
    }

    // Launch peer ranks' P2P copy + split-row LM head + local VTopK concurrently with rank 0!
    for (uint32_t i = 0u; i < tp_peer_lm_ranks_.size(); ++i) {
        auto& peer = tp_peer_lm_ranks_[i];
        auto pguard = runtime::HipDeviceGuard::make(peer.device_id);
        if (!pguard.ok()) return pguard.status();

        if (auto st = peer.stream->wait(tp_hidden_ready_event_); !st.ok()) {
            return st;
        }
        hipError_t cp_err = (peer.device_id == cfg_.device_id)
                                ? hipMemcpyAsync(
                                      peer.hidden_f16_dev, draft_hidden_f16, hidden_bytes,
                                      hipMemcpyDeviceToDevice, peer.stream->native_handle())
                                : hipMemcpyPeerAsync(
                                      peer.hidden_f16_dev, peer.device_id,
                                      draft_hidden_f16, cfg_.device_id,
                                      hidden_bytes, peer.stream->native_handle());
        if (cp_err != hipSuccess) {
            return runtime::hip_error_status(cp_err, "DFlash2Drafter: hipMemcpyPeerAsync(draft_hidden)", peer.stream->device_id());
        }
        if (auto st = kernels::gemm_f16_in_f32_out(
                *peer.stream, peer.W_lm_head, peer.hidden_f16_dev, peer.logits_f32_dev,
                n_draft, peer.gemm_scratch, peer.gemm_scratch_b, false); !st.ok()) {
            return st;
        }
        if (std::fabs(cfg_.lm_logit_scale - 1.0f) > 1e-7f || cfg_.lm_logit_softcap > 0.0f) {
            if (auto st = kernels::launch_logit_scale_softcap(
                    *peer.stream, peer.logits_f32_dev, n_draft, peer.W_lm_head.rows,
                    cfg_.lm_logit_scale, cfg_.lm_logit_softcap); !st.ok()) {
                return st;
            }
        }
        kernels::VTopKLocalParams pvp{};
        pvp.logits_f32    = peer.logits_f32_dev;
        pvp.out_rows_dev  = partials_dev + static_cast<size_t>(i + 1u) * n_draft;
        pvp.scratch       = peer.vtopk_scratch;
        pvp.scratch_bytes = peer.vtopk_scratch_b;
        pvp.T             = n_draft;
        pvp.vocab_local   = peer.W_lm_head.rows;
        pvp.vocab_offset  = peer.vocab_offset;
        pvp.k             = std::min<uint32_t>(spec_.selector_top_k, peer.W_lm_head.rows);
        pvp.skip_lse      = true;
        if (auto st = kernels::launch_tp_vtopk_local(*peer.stream, pvp); !st.ok()) {
            return st;
        }
        if (auto st = peer.done_event.record(*peer.stream); !st.ok()) {
            return st;
        }
    }

    // Rank 0 local split-row LM head + local VTopK (runs in parallel with peers!)
    auto r0guard = runtime::HipDeviceGuard::make(cfg_.device_id);
    if (!r0guard.ok()) return r0guard.status();
    const uint32_t lm_vocab0 = W_lm_head_active_.rows;
    if (auto st = kernels::gemm_f16_in_f32_out(
            stream, W_lm_head_active_, draft_hidden_f16, draft_logits_f32_,
            n_draft, gemm_scratch_, gemm_scratch_b_, false); !st.ok()) {
        return st;
    }
    if (std::fabs(cfg_.lm_logit_scale - 1.0f) > 1e-7f || cfg_.lm_logit_softcap > 0.0f) {
        if (auto st = kernels::launch_logit_scale_softcap(
                stream, draft_logits_f32_, n_draft, lm_vocab0,
                cfg_.lm_logit_scale, cfg_.lm_logit_softcap); !st.ok()) {
            return st;
        }
    }
    kernels::VTopKLocalParams vp0{};
    vp0.logits_f32    = draft_logits_f32_;
    vp0.out_rows_dev  = partials_dev;
    vp0.scratch       = vtopk_scratch_;
    vp0.scratch_bytes = vtopk_scratch_b_;
    vp0.T             = n_draft;
    vp0.vocab_local   = lm_vocab0;
    vp0.vocab_offset  = tp_rank0_vocab_offset_;
    vp0.k             = std::min<uint32_t>(spec_.selector_top_k, lm_vocab0);
    vp0.skip_lse      = true;
    if (auto st = kernels::launch_tp_vtopk_local(stream, vp0); !st.ok()) {
        return st;
    }

    // Wait peer VTopK completion on GPU (zero CPU sync!) and merge full vocab top-K
    for (const auto& peer : tp_peer_lm_ranks_) {
        if (auto st = stream.wait(peer.done_event); !st.ok()) {
            return st;
        }
    }
    kernels::VTopKMergeRanksParams mp{};
    mp.rank_rows_dev = tp_vtopk_ptrs_pinned_.device_as<const kernels::VTopKRow* const>();
    mp.out_rows_dev  = unary_vtopk_pinned_.device_as<kernels::VTopKRow>();
    mp.world_size    = world;
    mp.T             = n_draft;
    mp.k             = spec_.selector_top_k;
    if (auto st = kernels::launch_tp_vtopk_merge_ranks(stream, mp); !st.ok()) {
        return st;
    }

    // GPU Bilinear Candidate Selector over full merged vocab top-K
    if (spec_.has_selector) {
        if (auto st = kernels::gemm_f16_in_f32_out(
                stream, W_selector_hidden_, draft_hidden_f16, selector_proj_f32_,
                n_draft, gemm_scratch_, gemm_scratch_b_, false); !st.ok()) {
            return st;
        }
        DFlash2SelectorScoreParams ssp{};
        ssp.unary_vtopk_dev   = unary_vtopk_pinned_.device_as<const kernels::VTopKRow>();
        ssp.selector_proj_f32 = selector_proj_f32_;
        ssp.pred_codebook_dev = cfg_.selector_codebooks_in_vram
                                    ? pred_codebook_vram_.as<const uint16_t>()
                                    : pred_codebook_pinned_.device_as<const uint16_t>();
        ssp.succ_codebook_dev = cfg_.selector_codebooks_in_vram
                                    ? succ_codebook_vram_.as<const uint16_t>()
                                    : succ_codebook_pinned_.device_as<const uint16_t>();
        ssp.scores_out_f32    = selector_scores_pinned_.device_as<float>();
        ssp.step_params_dev   = sp_dev;
        ssp.anchor_token      = 0;
        ssp.n_slots           = n_draft;
        ssp.top_k             = spec_.selector_top_k;
        ssp.rank              = spec_.selector_rank;
        ssp.vocab_size        = spec_.vocab_size;
        ssp.codebook_is_bf16  = codebook_is_bf16_;
        if (auto st = launch_dflash2_selector_score(stream, ssp); !st.ok()) {
            return st;
        }
    }

    return detail::hip_launch_dflash2_publish_ready(stream, mailbox_.device_ptr(), sp_dev, 0u);
#endif
}

core::Status DFlash2Drafter::propose_tree(
    const runtime::HipStream& stream,
    int32_t anchor_token,
    const void* tapped_hidden_dev,
    const TreeConfig& cfg,
    DraftTree& out_tree) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)stream; (void)anchor_token; (void)tapped_hidden_dev; (void)cfg; (void)out_tree;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Drafter not loaded");
    }
    if (evicted_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Drafter is currently evicted for prefill");
    }
    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }

    // Optional single-token tap ingestion when caller passes tap_ptrs directly via tapped_hidden_dev
    if (tapped_hidden_dev != nullptr) {
        const auto* const* tap_ptrs = static_cast<const void* const*>(tapped_hidden_dev);
        if (auto st = ingest_taps(stream, tap_ptrs, static_cast<uint32_t>(spec_.target_layers.size()), 1u, nullptr); !st.ok()) {
            return st;
        }
    }

    const uint32_t B       = spec_.block_size;
    const uint32_t n_draft = B - 1u;

    if (tp_shard_active_) {
        if (auto st = propose_tree_tp_sharded(stream, anchor_token, B); !st.ok()) {
            return st;
        }
    } else {
    const uint64_t next_sq = ++draft_step_seq_;

    // Update static StepParams asynchronously (anchor_token carried in seq_id for 100% static graph replay!)
    auto* sp = step_params_.host_ptr();
    sp->step_seq           = next_sq;
    sp->pos                = ctx_len_;
    sp->n_kv               = ctx_len_ + B;
    sp->n_tokens           = B;
    sp->seq_id             = static_cast<uint32_t>(anchor_token);
    sp->swa_window         = spec_.sliding_window;
    sp->kv_block_table_dev = bt_dev_;
    sp->kv_write_slots_dev = nullptr; // Uses pos + t cleanly!
    sp->tree_mask_dev      = nullptr;
    sp->mailbox_dev        = mailbox_.device_ptr();
    if (auto st = step_params_.upload_async(stream); !st.ok()) {
        return st;
    }

    // Replay or capture static DFlash2 HIP Graph (honoring --no-graphs toggle!)
    auto& mutable_stream = const_cast<runtime::HipStream&>(stream);
    const bool     short_kv = (B >= 8u && B <= 16u && (ctx_len_ + B) <= 1024u);
    const uint32_t g_aux    = (spec_.has_selector ? 1u : 0u) |
                              (tp_lm_active_ ? 2u : 0u) |
                              (short_kv ? 4u : 0u);
    const runtime::GraphKey key{kDFlashGraphTag, B, g_aux};
    if (auto st = graph_cache_.execute_or_capture(
            key, mutable_stream, [&](runtime::HipStream& s) {
                return record_draft_graph(s, B, !tp_lm_active_, short_kv);
            }); !st.ok()) {
        return st;
    }
    if (tp_lm_active_) {
        if (auto st = launch_tp_lm_head_and_selector(stream, B); !st.ok()) {
            return st;
        }
    }

    // Lock-free coherent mailbox poll (zero hipStreamSynchronize!)
    if (auto st = mailbox_.wait_for_seq(next_sq, std::chrono::milliseconds(15000), &stream); !st.ok()) {
        return st;
    }
    }

    // Assemble CandidateSlots from coherent pinned unary_vtopk + optional draft->target vocab remap
    const auto* unary_rows = unary_vtopk_pinned_.host_as<const kernels::VTopKRow>();
    const uint32_t K       = spec_.selector_top_k;
    if (candidate_slots_scratch_.size() < n_draft) {
        candidate_slots_scratch_.resize(n_draft);
    }
    auto& slots = candidate_slots_scratch_;
    for (uint32_t d = 0u; d < n_draft; ++d) {
        const auto& row = unary_rows[d];
        const uint32_t eff_k = std::min<uint32_t>(row.k, K);
        slots[d].k = eff_k;
        for (uint32_t i = 0u; i < eff_k; ++i) {
            int32_t tid = row.ids[i];
            if (!cfg_.draft_to_target_vocab.empty() && tid >= 0 &&
                static_cast<size_t>(tid) < cfg_.draft_to_target_vocab.size()) {
                tid = cfg_.draft_to_target_vocab[static_cast<size_t>(tid)];
            }
            slots[d].token_ids[i]    = tid;
            slots[d].unary_logits[i] = row.logits[i];
        }
    }

    std::span<const float> scores_span;
    if (spec_.has_selector) {
        scores_span = std::span<const float>(
            selector_scores_pinned_.host_as<const float>(),
            static_cast<size_t>(n_draft) * K * K);
    }

    auto tree_res = build_dfs_draft_tree(
        anchor_token, std::span<const CandidateSlot>(slots.data(), n_draft), scores_span, K, cfg);
    if (!tree_res.ok()) {
        return tree_res.status();
    }
    out_tree = std::move(tree_res.value());
    ++propose_calls_;
    return core::Status::Ok();
#endif
}

core::Status DFlash2Drafter::record_tp2_p2p_draft_rank(
    uint32_t r,
    runtime::HipStream& stream,
    uint32_t B,
    bool short_kv) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)r; (void)stream; (void)B; (void)short_kv;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    auto& rk   = tp_ranks_[r];
    auto& peer = tp_ranks_[1u - r];
    const runtime::StepParams* sp_dev = rk.step_params.device_ptr();
    const uint32_t H       = spec_.hidden_size;
    const uint32_t n_draft = B - 1u;
    const uint32_t conv_lo_cols = static_cast<uint32_t>(tp_ranks_[0].conv_row_shard.count());
    uint32_t phase = 1u;

    // 1. Assemble [anchor, mask, ..., mask] & embed lookup on both ranks
    if (auto st = detail::hip_launch_dflash2_assemble_block_tokens(
            stream, rk.block_tokens_dev, sp_dev, 0, spec_.mask_token_id, B); !st.ok()) {
        return st;
    }
    if (auto st = kernels::embed_lookup_repacked(
            stream, rk.W_embd_active, rk.block_tokens_dev, B, rk.res_a_f32, 1.0f); !st.ok()) {
        return st;
    }
    {
        kernels::MTurnParams mt0{};
        mt0.residual_f32                = rk.res_a_f32;
        mt0.pre_norm_w_f32              = rk.layers[0].attn_norm_w;
        mt0.norm_out_f16                = rk.h_norm_f16;
        mt0.T                           = B;
        mt0.H                           = H;
        mt0.rms_eps                     = spec_.rms_eps;
        mt0.normalize_residual_in_place = cfg_.apply_embed_norm;
        if (auto st = kernels::launch_m_turn(stream, mt0); !st.ok()) {
            return st;
        }
    }

    // 2. Sharded transformer layers with fused GEMM-epilogue BAR1 P2P + alternating inboxes (0 WAR hazard!)
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const auto& layer = rk.layers[l];
        const auto& lo    = rk.layer_layouts[l];

        // Attention pre-conv
        const void* attn_in_f16 = rk.h_norm_f16;
        if (lo.has_attn_conv) {
            if (tp_conv_sharded_) {
                const uint32_t ph       = phase++;
                void*          peer_in  = peer.draft_peer_inbox_buf[ph & 1u].data();
                const void*    my_in    = rk.draft_peer_inbox_buf[ph & 1u].data();
                kernels::GemmPeerPushF16 pp{};
                pp.peer_dst_f16       = peer_in;
                pp.local_done_counter = rk.draft_counter_dev;
                pp.peer_signal_dev    = peer.draft_signal_dev;
                pp.step_params_dev    = sp_dev;
                pp.phase_id           = ph;
                pp.local_also_f16     = true;
                if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                        stream, layer.W_attn_conv_proj, rk.h_norm_f16, rk.conv_delta_local_f32,
                        B, rk.gemm_scratch, rk.gemm_scratch_b, pp, false, 1u); !st.ok()) {
                    return st;
                }
                DFlash2DynConvParams cp{};
                cp.stream0_f16          = rk.h_norm_f16;
                cp.conv_base_f32        = layer.attn_conv_base;
                cp.delta_lo_f16         = (r == 0u) ? static_cast<const void*>(rk.conv_delta_local_f32) : my_in;
                cp.delta_hi_f16         = (r == 0u) ? my_in : static_cast<const void*>(rk.conv_delta_local_f32);
                cp.delta_merged_out_f32 = rk.conv_delta_f32;
                cp.delta_lo_cols        = conv_lo_cols;
                cp.out_f16              = rk.h_conv_f16;
                cp.wait_signal_dev      = rk.draft_signal_dev;
                cp.step_params_dev      = sp_dev;
                cp.wait_phase_id        = ph;
                cp.B                    = B;
                cp.H                    = H;
                cp.group_size           = spec_.conv_group_size;
                cp.stream_mode          = 0u;
                if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = kernels::gemm_f16_in_f32_out(
                        stream, layer.W_attn_conv_proj, rk.h_norm_f16, rk.conv_delta_f32,
                        B, rk.gemm_scratch, rk.gemm_scratch_b, false); !st.ok()) {
                    return st;
                }
                DFlash2DynConvParams cp{};
                cp.stream0_f16    = rk.h_norm_f16;
                cp.conv_base_f32  = layer.attn_conv_base;
                cp.conv_delta_f32 = rk.conv_delta_f32;
                cp.out_f16        = rk.h_conv_f16;
                cp.B              = B;
                cp.H              = H;
                cp.group_size     = spec_.conv_group_size;
                cp.stream_mode    = 0u;
                if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                    return st;
                }
            }
            attn_in_f16 = rk.h_conv_f16;
        }

        // Local QKV + QkvPrep + FA2 (half heads per GPU!)
        if (auto st = kernels::gemm_qkvg_f16_in_f16_out(
                stream, layer.W_q, layer.W_k, layer.W_v, nullptr,
                attn_in_f16, rk.q_f16, rk.k_f16, rk.v_f16, nullptr,
                B, rk.gemm_scratch, rk.gemm_scratch_b); !st.ok()) {
            return st;
        }
        kernels::QkvPrepParams qp{};
        qp.q_in_f16        = rk.q_f16;
        qp.k_in_f16        = rk.k_f16;
        qp.v_in_f16        = rk.v_f16;
        qp.q_out_f16       = rk.q_f16;
        qp.k_pool          = layer.k_pool_dev;
        qp.v_pool          = layer.v_pool_dev;
        qp.q_norm_w_f32    = layer.q_norm_w;
        qp.k_norm_w_f32    = layer.k_norm_w;
        qp.step_params_dev = sp_dev;
        qp.block_table_dev = rk.bt_dev;
        qp.T               = B;
        qp.n_head_q        = rk.kv_assign.q_head_count;
        qp.n_head_kv       = rk.kv_assign.kv_head_count;
        qp.head_dim        = spec_.head_dim;
        qp.rope_dim        = spec_.rope_dim;
        qp.swa_ring_blocks = swa_ring_blocks_;
        qp.rms_eps         = spec_.rms_eps;
        qp.freq_base       = spec_.rope_freq_base;
        qp.rope_mode       = cfg_.rope_mode;
        qp.k_dtype         = kernels::KvDtype::F16;
        qp.v_dtype         = kernels::KvDtype::F16;
        if (auto st = kernels::launch_qkv_prep(stream, qp); !st.ok()) {
            return st;
        }

        kernels::PagedAttentionParams ap{};
        ap.q_f16               = rk.q_f16;
        ap.k_pool              = layer.k_pool_dev;
        ap.v_pool              = layer.v_pool_dev;
        ap.out_f16             = rk.attn_out_f16;
        ap.step_params_dev     = sp_dev;
        ap.block_table_dev     = rk.bt_dev;
        ap.scratch             = rk.fa2_scratch;
        ap.scratch_bytes       = rk.fa2_scratch_b;
        ap.T                   = B;
        ap.n_head_q            = rk.kv_assign.q_head_count;
        ap.n_head_kv           = rk.kv_assign.kv_head_count;
        ap.head_dim            = spec_.head_dim;
        ap.swa_window          = spec_.sliding_window;
        ap.swa_ring_blocks     = swa_ring_blocks_;
        ap.max_n_kv_hint       = spec_.sliding_window + B;
        ap.num_splits_override = short_kv ? 1u : dflash_wmma_fa2_splits_for_heads(spec_, rk.kv_assign.q_head_count);
        ap.causal              = spec_.causal;
        ap.k_dtype             = kernels::KvDtype::F16;
        ap.v_dtype             = kernels::KvDtype::F16;
        if (auto st = kernels::launch_paged_attention(stream, ap); !st.ok()) {
            return st;
        }

        // Col-sharded W_o + fused epilogue BAR1 push+signal
        {
            const uint32_t ph      = phase++;
            void*          peer_in = peer.draft_peer_inbox_buf[ph & 1u].data();
            const void*    my_in   = rk.draft_peer_inbox_buf[ph & 1u].data();
            const bool     fuse_wo = kernels::can_fuse_gemm_peer_push_f16(layer.W_o.rows, layer.W_o.cols, B, false, 1u);
            if (fuse_wo) {
                kernels::GemmPeerPushF16 pp{};
                pp.peer_dst_f16       = peer_in;
                pp.local_done_counter = rk.draft_counter_dev;
                pp.peer_signal_dev    = peer.draft_signal_dev;
                pp.step_params_dev    = sp_dev;
                pp.phase_id           = ph;
                pp.local_also_f16     = true;
                if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                        stream, layer.W_o, rk.attn_out_f16, rk.branch_f32,
                        B, rk.gemm_scratch, rk.gemm_scratch_b, pp, false, 1u); !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = kernels::gemm_f16_in_f32_out(
                        stream, layer.W_o, rk.attn_out_f16, rk.branch_f32,
                        B, rk.gemm_scratch, rk.gemm_scratch_b, false); !st.ok()) {
                    return st;
                }
                if (auto st = kernels::launch_push_peer_and_signal_f32_to_f16(
                        stream, rk.branch_f32, peer_in, static_cast<uint64_t>(B) * H,
                        rk.draft_counter_dev, peer.draft_signal_dev, sp_dev, ph); !st.ok()) {
                    return st;
                }
            }

            if (lo.has_attn_conv) {
                DFlash2DynConvParams cp{};
                cp.stream1_f32       = rk.branch_f32;
                cp.stream1_local_f16 = fuse_wo ? static_cast<const void*>(rk.branch_f32) : nullptr;
                cp.stream1_peer_f16  = my_in;
                cp.conv_base_f32     = layer.attn_conv_base;
                cp.conv_delta_f32    = rk.conv_delta_f32;
                cp.out_f32           = rk.res_b_f32;
                cp.wait_signal_dev   = rk.draft_signal_dev;
                cp.step_params_dev   = sp_dev;
                cp.wait_phase_id     = ph;
                cp.B                 = B;
                cp.H                 = H;
                cp.group_size        = spec_.conv_group_size;
                cp.stream_mode       = 1u;
                cp.peer_first_order  = (r == 1u);
                if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                    return st;
                }
                kernels::MTurnParams mt{};
                mt.residual_f32   = rk.res_a_f32;
                mt.delta_f32      = rk.res_b_f32;
                mt.pre_norm_w_f32 = layer.ffn_norm_w;
                mt.norm_out_f16   = rk.h_norm_f16;
                mt.T              = B;
                mt.H              = H;
                mt.rms_eps        = spec_.rms_eps;
                if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) {
                    return st;
                }
            } else {
                kernels::MTurnParams mt{};
                mt.residual_f32       = rk.res_a_f32;
                mt.delta_f32          = rk.branch_f32;
                mt.delta_peer_f16     = my_in;
                mt.pre_norm_w_f32     = layer.ffn_norm_w;
                mt.norm_out_f16       = rk.h_norm_f16;
                mt.step_params_dev    = sp_dev;
                mt.T                  = B;
                mt.H                  = H;
                mt.rms_eps            = spec_.rms_eps;
                mt.peer_first_order   = (r == 1u);
                mt.local_delta_is_f16 = fuse_wo;
                mt.wait_signal_dev    = rk.draft_signal_dev;
                mt.wait_phase_id      = ph;
                if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) {
                    return st;
                }
            }
        }

        // FFN pre-conv
        const void* ffn_in_f16 = rk.h_norm_f16;
        if (lo.has_ffn_conv) {
            if (tp_conv_sharded_) {
                const uint32_t ph      = phase++;
                void*          peer_in = peer.draft_peer_inbox_buf[ph & 1u].data();
                const void*    my_in   = rk.draft_peer_inbox_buf[ph & 1u].data();
                kernels::GemmPeerPushF16 pp{};
                pp.peer_dst_f16       = peer_in;
                pp.local_done_counter = rk.draft_counter_dev;
                pp.peer_signal_dev    = peer.draft_signal_dev;
                pp.step_params_dev    = sp_dev;
                pp.phase_id           = ph;
                pp.local_also_f16     = true;
                if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                        stream, layer.W_ffn_conv_proj, rk.h_norm_f16, rk.conv_delta_local_f32,
                        B, rk.gemm_scratch, rk.gemm_scratch_b, pp, false, 1u); !st.ok()) {
                    return st;
                }
                DFlash2DynConvParams cp{};
                cp.stream0_f16          = rk.h_norm_f16;
                cp.conv_base_f32        = layer.ffn_conv_base;
                cp.delta_lo_f16         = (r == 0u) ? static_cast<const void*>(rk.conv_delta_local_f32) : my_in;
                cp.delta_hi_f16         = (r == 0u) ? my_in : static_cast<const void*>(rk.conv_delta_local_f32);
                cp.delta_merged_out_f32 = rk.conv_delta_f32;
                cp.delta_lo_cols        = conv_lo_cols;
                cp.out_f16              = rk.h_conv_f16;
                cp.wait_signal_dev      = rk.draft_signal_dev;
                cp.step_params_dev      = sp_dev;
                cp.wait_phase_id        = ph;
                cp.B                    = B;
                cp.H                    = H;
                cp.group_size           = spec_.conv_group_size;
                cp.stream_mode          = 0u;
                if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = kernels::gemm_f16_in_f32_out(
                        stream, layer.W_ffn_conv_proj, rk.h_norm_f16, rk.conv_delta_f32,
                        B, rk.gemm_scratch, rk.gemm_scratch_b, false); !st.ok()) {
                    return st;
                }
                DFlash2DynConvParams cp{};
                cp.stream0_f16    = rk.h_norm_f16;
                cp.conv_base_f32  = layer.ffn_conv_base;
                cp.conv_delta_f32 = rk.conv_delta_f32;
                cp.out_f16        = rk.h_conv_f16;
                cp.B              = B;
                cp.H              = H;
                cp.group_size     = spec_.conv_group_size;
                cp.stream_mode    = 0u;
                if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                    return st;
                }
            }
            ffn_in_f16 = rk.h_conv_f16;
        }

        // Row-sharded SwiGLU + col-sharded W_down + fused epilogue BAR1 push+signal
        if (auto st = kernels::gemm_swiglu_f16_in_f16_out(
                stream, layer.W_ffn_gate, layer.W_ffn_up, ffn_in_f16, rk.ffn_hidden_f16,
                B, rk.gemm_scratch, rk.gemm_scratch_b); !st.ok()) {
            return st;
        }
        {
            const uint32_t ph        = phase++;
            void*          peer_in   = peer.draft_peer_inbox_buf[ph & 1u].data();
            const void*    my_in     = rk.draft_peer_inbox_buf[ph & 1u].data();
            const bool     fuse_down = kernels::can_fuse_gemm_peer_push_f16(layer.W_ffn_down.rows, layer.W_ffn_down.cols, B, false, 1u);
            if (fuse_down) {
                kernels::GemmPeerPushF16 pp{};
                pp.peer_dst_f16       = peer_in;
                pp.local_done_counter = rk.draft_counter_dev;
                pp.peer_signal_dev    = peer.draft_signal_dev;
                pp.step_params_dev    = sp_dev;
                pp.phase_id           = ph;
                pp.local_also_f16     = true;
                if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                        stream, layer.W_ffn_down, rk.ffn_hidden_f16, rk.branch_f32,
                        B, rk.gemm_scratch, rk.gemm_scratch_b, pp, false, 1u); !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = kernels::gemm_f16_in_f32_out(
                        stream, layer.W_ffn_down, rk.ffn_hidden_f16, rk.branch_f32,
                        B, rk.gemm_scratch, rk.gemm_scratch_b, false); !st.ok()) {
                    return st;
                }
                if (auto st = kernels::launch_push_peer_and_signal_f32_to_f16(
                        stream, rk.branch_f32, peer_in, static_cast<uint64_t>(B) * H,
                        rk.draft_counter_dev, peer.draft_signal_dev, sp_dev, ph); !st.ok()) {
                    return st;
                }
            }

            const float* next_w = (l + 1u < spec_.n_layers) ? rk.layers[l + 1u].attn_norm_w : rk.output_norm_w;
            if (lo.has_ffn_conv) {
                DFlash2DynConvParams cp{};
                cp.stream1_f32       = rk.branch_f32;
                cp.stream1_local_f16 = fuse_down ? static_cast<const void*>(rk.branch_f32) : nullptr;
                cp.stream1_peer_f16  = my_in;
                cp.conv_base_f32     = layer.ffn_conv_base;
                cp.conv_delta_f32    = rk.conv_delta_f32;
                cp.out_f32           = rk.res_b_f32;
                cp.wait_signal_dev   = rk.draft_signal_dev;
                cp.step_params_dev   = sp_dev;
                cp.wait_phase_id     = ph;
                cp.B                 = B;
                cp.H                 = H;
                cp.group_size        = spec_.conv_group_size;
                cp.stream_mode       = 1u;
                cp.peer_first_order  = (r == 1u);
                if (auto st = launch_dflash2_dyn_conv(stream, cp); !st.ok()) {
                    return st;
                }
                kernels::MTurnParams mt{};
                mt.residual_f32   = rk.res_a_f32;
                mt.delta_f32      = rk.res_b_f32;
                mt.pre_norm_w_f32 = next_w;
                mt.norm_out_f16   = rk.h_norm_f16;
                mt.T              = B;
                mt.H              = H;
                mt.rms_eps        = spec_.rms_eps;
                if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) {
                    return st;
                }
            } else {
                kernels::MTurnParams mt{};
                mt.residual_f32       = rk.res_a_f32;
                mt.delta_f32          = rk.branch_f32;
                mt.delta_peer_f16     = my_in;
                mt.pre_norm_w_f32     = next_w;
                mt.norm_out_f16       = rk.h_norm_f16;
                mt.step_params_dev    = sp_dev;
                mt.T                  = B;
                mt.H                  = H;
                mt.rms_eps            = spec_.rms_eps;
                mt.peer_first_order   = (r == 1u);
                mt.local_delta_is_f16 = fuse_down;
                mt.wait_signal_dev    = rk.draft_signal_dev;
                mt.wait_phase_id      = ph;
                if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) {
                    return st;
                }
            }
        }
    }

    // 3. Split-row shared target LM head + local VTopK on BOTH ranks inside the SAME static graph (0 peer hidden copy!)
    const void*    draft_hidden_f16 = static_cast<const uint16_t*>(rk.h_norm_f16) + H;
    const uint32_t lm_vocab         = rk.W_lm_head_active.rows;
    if (auto st = kernels::gemm_f16_in_f32_out(
            stream, rk.W_lm_head_active, draft_hidden_f16, rk.draft_logits_f32,
            n_draft, rk.gemm_scratch, rk.gemm_scratch_b, false); !st.ok()) {
        return st;
    }
    if (std::fabs(cfg_.lm_logit_scale - 1.0f) > 1e-7f || cfg_.lm_logit_softcap > 0.0f) {
        if (auto st = kernels::launch_logit_scale_softcap(
                stream, rk.draft_logits_f32, n_draft, lm_vocab,
                cfg_.lm_logit_scale, cfg_.lm_logit_softcap); !st.ok()) {
            return st;
        }
    }
    auto* partials_dev = tp_vtopk_partials_pinned_.device_as<kernels::VTopKRow>();
    kernels::VTopKLocalParams vp{};
    vp.logits_f32    = rk.draft_logits_f32;
    vp.out_rows_dev  = partials_dev + static_cast<size_t>(r) * n_draft;
    vp.scratch       = rk.vtopk_scratch;
    vp.scratch_bytes = rk.vtopk_scratch_b;
    vp.T             = n_draft;
    vp.vocab_local   = lm_vocab;
    vp.vocab_offset  = rk.vocab_offset;
    vp.k             = std::min<uint32_t>(spec_.selector_top_k, lm_vocab);
    vp.skip_lse      = true;
    if (auto st = kernels::launch_tp_vtopk_local(stream, vp); !st.ok()) {
        return st;
    }

    // 4. Hardware BAR1 sync + Rank-0 merge + bilinear selector + coherent mailbox publish (ZERO CPU sync!)
    const uint32_t lm_done_phase = phase++;
    if (r == 1u) {
        return kernels::launch_signal_peer_u64(stream, peer.draft_signal_dev, sp_dev, lm_done_phase);
    }

    if (auto st = kernels::launch_wait_peer_signal_u64(stream, rk.draft_signal_dev, sp_dev, lm_done_phase); !st.ok()) {
        return st;
    }
    kernels::VTopKMergeRanksParams mp{};
    mp.rank_rows_dev = tp_vtopk_ptrs_pinned_.device_as<const kernels::VTopKRow* const>();
    mp.out_rows_dev  = unary_vtopk_pinned_.device_as<kernels::VTopKRow>();
    mp.world_size    = 2u;
    mp.T             = n_draft;
    mp.k             = spec_.selector_top_k;
    if (auto st = kernels::launch_tp_vtopk_merge_ranks(stream, mp); !st.ok()) {
        return st;
    }

    if (spec_.has_selector) {
        if (auto st = kernels::gemm_f16_in_f32_out(
                stream, rk.W_selector_hidden, draft_hidden_f16, rk.selector_proj_f32,
                n_draft, rk.gemm_scratch, rk.gemm_scratch_b, false); !st.ok()) {
            return st;
        }
        DFlash2SelectorScoreParams ssp{};
        ssp.unary_vtopk_dev   = unary_vtopk_pinned_.device_as<const kernels::VTopKRow>();
        ssp.selector_proj_f32 = rk.selector_proj_f32;
        ssp.pred_codebook_dev = cfg_.selector_codebooks_in_vram
                                    ? pred_codebook_vram_.as<const uint16_t>()
                                    : pred_codebook_pinned_.device_as<const uint16_t>();
        ssp.succ_codebook_dev = cfg_.selector_codebooks_in_vram
                                    ? succ_codebook_vram_.as<const uint16_t>()
                                    : succ_codebook_pinned_.device_as<const uint16_t>();
        ssp.scores_out_f32    = selector_scores_pinned_.device_as<float>();
        ssp.step_params_dev   = sp_dev;
        ssp.anchor_token      = 0;
        ssp.n_slots           = n_draft;
        ssp.top_k             = spec_.selector_top_k;
        ssp.rank              = spec_.selector_rank;
        ssp.vocab_size        = spec_.vocab_size;
        ssp.codebook_is_bf16  = codebook_is_bf16_;
        if (auto st = launch_dflash2_selector_score(stream, ssp); !st.ok()) {
            return st;
        }
    }

    return detail::hip_launch_dflash2_publish_ready(stream, mailbox_.device_ptr(), sp_dev, 0u);
#endif
}

core::Status DFlash2Drafter::run_tp_generic_draft(uint32_t B, bool short_kv) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)B; (void)short_kv;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    const uint32_t H       = spec_.hidden_size;
    const uint32_t n_draft = B - 1u;
    const uint32_t n_grp   = spec_.n_conv_groups();
    const uint32_t total_d = 4u * n_grp;

    std::vector<float*> branch_ptrs(tp_world_size_, nullptr);
    for (uint32_t r = 0u; r < tp_world_size_; ++r) {
        branch_ptrs[r] = tp_ranks_[r].branch_f32;
    }

    // 1. Assemble [anchor, mask, ...] + embed + Layer 0 pre-norm on all ranks
    if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rk   = tp_ranks_[r];
            auto& strm = *rk.stream;
            auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
            if (!dg.ok()) return dg.status();
            const auto* sp_dev = rk.step_params.device_ptr();
            if (auto s = detail::hip_launch_dflash2_assemble_block_tokens(
                    strm, rk.block_tokens_dev, sp_dev, 0, spec_.mask_token_id, B); !s.ok()) return s;
            if (auto s = kernels::embed_lookup_repacked(
                    strm, rk.W_embd_active, rk.block_tokens_dev, B, rk.res_a_f32, 1.0f); !s.ok()) return s;
            kernels::MTurnParams mt0{};
            mt0.residual_f32                = rk.res_a_f32;
            mt0.pre_norm_w_f32              = rk.layers[0].attn_norm_w;
            mt0.norm_out_f16                = rk.h_norm_f16;
            mt0.T                           = B;
            mt0.H                           = H;
            mt0.rms_eps                     = spec_.rms_eps;
            mt0.normalize_residual_in_place = cfg_.apply_embed_norm;
            return kernels::launch_m_turn(strm, mt0);
        }); !st.ok()) {
        return st;
    }

    auto gather_conv_proj = [&](uint32_t l, bool is_ffn) -> core::Status {
        if (!tp_conv_sharded_) {
            return tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = *rk.stream;
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();
                const auto& Wc = is_ffn ? rk.layers[l].W_ffn_conv_proj : rk.layers[l].W_attn_conv_proj;
                return kernels::gemm_f16_in_f32_out(
                    strm, Wc, rk.h_norm_f16, rk.conv_delta_f32, B, rk.gemm_scratch, rk.gemm_scratch_b, false);
            });
        }
        // Row-sharded conv_proj gather via coherent pinned buffer (0 hipMalloc!)
        if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = *rk.stream;
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();
                const auto& Wc = is_ffn ? rk.layers[l].W_ffn_conv_proj : rk.layers[l].W_attn_conv_proj;
                if (auto s = kernels::gemm_f16_in_f32_out(
                        strm, Wc, rk.h_norm_f16, rk.conv_delta_local_f32, B,
                        rk.gemm_scratch, rk.gemm_scratch_b, false); !s.ok()) return s;
                const size_t local_cols = static_cast<size_t>(rk.conv_row_shard.count());
                float* dst = tp_conv_gather_pinned_.host_as<float>() + rk.conv_row_shard.start;
                hipError_t err = hipMemcpy2DAsync(
                    dst, static_cast<size_t>(total_d) * sizeof(float),
                    rk.conv_delta_local_f32, local_cols * sizeof(float),
                    local_cols * sizeof(float), B,
                    hipMemcpyDeviceToHost, strm.native_handle());
                if (err != hipSuccess) {
                    return runtime::hip_error_status(err, "DFlash2Drafter: hipMemcpy2DAsync D2H", strm.device_id());
                }
                return strm.synchronize();
            }); !st.ok()) {
            return st;
        }
        return tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rk   = tp_ranks_[r];
            auto& strm = *rk.stream;
            auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
            if (!dg.ok()) return dg.status();
            hipError_t err = hipMemcpyAsync(
                rk.conv_delta_f32, tp_conv_gather_pinned_.host_ptr(),
                static_cast<size_t>(B) * total_d * sizeof(float),
                hipMemcpyHostToDevice, strm.native_handle());
            if (err != hipSuccess) {
                return runtime::hip_error_status(err, "DFlash2Drafter: hipMemcpyAsync H2D", strm.device_id());
            }
            return core::Status::Ok();
        });
    };

    // 2. Layers
    for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
        const bool has_attn_conv = tp_ranks_[0].layer_layouts[l].has_attn_conv;
        if (has_attn_conv) {
            if (auto st = gather_conv_proj(l, false); !st.ok()) return st;
        }

        // Attn pre-conv + QKV + QkvPrep + FA2 + W_o
        if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = *rk.stream;
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();
                const auto& layer  = rk.layers[l];
                const auto* sp_dev = rk.step_params.device_ptr();

                const void* attn_in_f16 = rk.h_norm_f16;
                if (has_attn_conv) {
                    DFlash2DynConvParams cp{};
                    cp.stream0_f16    = rk.h_norm_f16;
                    cp.conv_base_f32  = layer.attn_conv_base;
                    cp.conv_delta_f32 = rk.conv_delta_f32;
                    cp.out_f16        = rk.h_conv_f16;
                    cp.B              = B;
                    cp.H              = H;
                    cp.group_size     = spec_.conv_group_size;
                    cp.stream_mode    = 0u;
                    if (auto s = launch_dflash2_dyn_conv(strm, cp); !s.ok()) return s;
                    attn_in_f16 = rk.h_conv_f16;
                }
                if (auto s = kernels::gemm_qkvg_f16_in_f16_out(
                        strm, layer.W_q, layer.W_k, layer.W_v, nullptr,
                        attn_in_f16, rk.q_f16, rk.k_f16, rk.v_f16, nullptr,
                        B, rk.gemm_scratch, rk.gemm_scratch_b); !s.ok()) return s;
                kernels::QkvPrepParams qp{};
                qp.q_in_f16        = rk.q_f16;
                qp.k_in_f16        = rk.k_f16;
                qp.v_in_f16        = rk.v_f16;
                qp.q_out_f16       = rk.q_f16;
                qp.k_pool          = layer.k_pool_dev;
                qp.v_pool          = layer.v_pool_dev;
                qp.q_norm_w_f32    = layer.q_norm_w;
                qp.k_norm_w_f32    = layer.k_norm_w;
                qp.step_params_dev = sp_dev;
                qp.block_table_dev = rk.bt_dev;
                qp.T               = B;
                qp.n_head_q        = rk.kv_assign.q_head_count;
                qp.n_head_kv       = rk.kv_assign.kv_head_count;
                qp.head_dim        = spec_.head_dim;
                qp.rope_dim        = spec_.rope_dim;
                qp.swa_ring_blocks = swa_ring_blocks_;
                qp.rms_eps         = spec_.rms_eps;
                qp.freq_base       = spec_.rope_freq_base;
                qp.rope_mode       = cfg_.rope_mode;
                qp.k_dtype         = kernels::KvDtype::F16;
                qp.v_dtype         = kernels::KvDtype::F16;
                if (auto s = kernels::launch_qkv_prep(strm, qp); !s.ok()) return s;

                kernels::PagedAttentionParams ap{};
                ap.q_f16               = rk.q_f16;
                ap.k_pool              = layer.k_pool_dev;
                ap.v_pool              = layer.v_pool_dev;
                ap.out_f16             = rk.attn_out_f16;
                ap.step_params_dev     = sp_dev;
                ap.block_table_dev     = rk.bt_dev;
                ap.scratch             = rk.fa2_scratch;
                ap.scratch_bytes       = rk.fa2_scratch_b;
                ap.T                   = B;
                ap.n_head_q            = rk.kv_assign.q_head_count;
                ap.n_head_kv           = rk.kv_assign.kv_head_count;
                ap.head_dim            = spec_.head_dim;
                ap.swa_window          = spec_.sliding_window;
                ap.swa_ring_blocks     = swa_ring_blocks_;
                ap.max_n_kv_hint       = spec_.sliding_window + B;
                ap.num_splits_override = short_kv ? 1u : dflash_wmma_fa2_splits_for_heads(spec_, rk.kv_assign.q_head_count);
                ap.causal              = spec_.causal;
                ap.k_dtype             = kernels::KvDtype::F16;
                ap.v_dtype             = kernels::KvDtype::F16;
                if (auto s = kernels::launch_paged_attention(strm, ap); !s.ok()) return s;

                return kernels::gemm_f16_in_f32_out(
                    strm, layer.W_o, rk.attn_out_f16, rk.branch_f32, B, rk.gemm_scratch, rk.gemm_scratch_b, false);
            }); !st.ok()) {
            return st;
        }

        if (auto st = tp_world_->allreduce_sum_fp32(branch_ptrs, static_cast<size_t>(B) * H, B); !st.ok()) {
            return st;
        }

        // Attn post-conv + MTurn
        if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = *rk.stream;
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();
                const auto& layer = rk.layers[l];
                const float* attn_delta = rk.branch_f32;
                if (has_attn_conv) {
                    DFlash2DynConvParams cp{};
                    cp.stream1_f32    = rk.branch_f32;
                    cp.conv_base_f32  = layer.attn_conv_base;
                    cp.conv_delta_f32 = rk.conv_delta_f32;
                    cp.out_f32        = rk.res_b_f32;
                    cp.B              = B;
                    cp.H              = H;
                    cp.group_size     = spec_.conv_group_size;
                    cp.stream_mode    = 1u;
                    if (auto s = launch_dflash2_dyn_conv(strm, cp); !s.ok()) return s;
                    attn_delta = rk.res_b_f32;
                }
                kernels::MTurnParams mt{};
                mt.residual_f32   = rk.res_a_f32;
                mt.delta_f32      = attn_delta;
                mt.pre_norm_w_f32 = layer.ffn_norm_w;
                mt.norm_out_f16   = rk.h_norm_f16;
                mt.T              = B;
                mt.H              = H;
                mt.rms_eps        = spec_.rms_eps;
                return kernels::launch_m_turn(strm, mt);
            }); !st.ok()) {
            return st;
        }

        const bool has_ffn_conv = tp_ranks_[0].layer_layouts[l].has_ffn_conv;
        if (has_ffn_conv) {
            if (auto st = gather_conv_proj(l, true); !st.ok()) return st;
        }

        // FFN pre-conv + SwiGLU + W_down
        if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = *rk.stream;
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();
                const auto& layer = rk.layers[l];
                const void* ffn_in_f16 = rk.h_norm_f16;
                if (has_ffn_conv) {
                    DFlash2DynConvParams cp{};
                    cp.stream0_f16    = rk.h_norm_f16;
                    cp.conv_base_f32  = layer.ffn_conv_base;
                    cp.conv_delta_f32 = rk.conv_delta_f32;
                    cp.out_f16        = rk.h_conv_f16;
                    cp.B              = B;
                    cp.H              = H;
                    cp.group_size     = spec_.conv_group_size;
                    cp.stream_mode    = 0u;
                    if (auto s = launch_dflash2_dyn_conv(strm, cp); !s.ok()) return s;
                    ffn_in_f16 = rk.h_conv_f16;
                }
                if (auto s = kernels::gemm_swiglu_f16_in_f16_out(
                        strm, layer.W_ffn_gate, layer.W_ffn_up, ffn_in_f16, rk.ffn_hidden_f16,
                        B, rk.gemm_scratch, rk.gemm_scratch_b); !s.ok()) return s;
                return kernels::gemm_f16_in_f32_out(
                    strm, layer.W_ffn_down, rk.ffn_hidden_f16, rk.branch_f32,
                    B, rk.gemm_scratch, rk.gemm_scratch_b, false);
            }); !st.ok()) {
            return st;
        }

        if (auto st = tp_world_->allreduce_sum_fp32(branch_ptrs, static_cast<size_t>(B) * H, B); !st.ok()) {
            return st;
        }

        // FFN post-conv + MTurn
        if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = *rk.stream;
                auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();
                const auto& layer = rk.layers[l];
                const float* ffn_delta = rk.branch_f32;
                if (has_ffn_conv) {
                    DFlash2DynConvParams cp{};
                    cp.stream1_f32    = rk.branch_f32;
                    cp.conv_base_f32  = layer.ffn_conv_base;
                    cp.conv_delta_f32 = rk.conv_delta_f32;
                    cp.out_f32        = rk.res_b_f32;
                    cp.B              = B;
                    cp.H              = H;
                    cp.group_size     = spec_.conv_group_size;
                    cp.stream_mode    = 1u;
                    if (auto s = launch_dflash2_dyn_conv(strm, cp); !s.ok()) return s;
                    ffn_delta = rk.res_b_f32;
                }
                const float* next_w = (l + 1u < spec_.n_layers) ? rk.layers[l + 1u].attn_norm_w : rk.output_norm_w;
                kernels::MTurnParams mt{};
                mt.residual_f32   = rk.res_a_f32;
                mt.delta_f32      = ffn_delta;
                mt.pre_norm_w_f32 = next_w;
                mt.norm_out_f16   = rk.h_norm_f16;
                mt.T              = B;
                mt.H              = H;
                mt.rms_eps        = spec_.rms_eps;
                return kernels::launch_m_turn(strm, mt);
            }); !st.ok()) {
            return st;
        }
    }

    // 3. Parallel split-row LM head + VTopK local on all ranks
    auto* partials_dev = tp_vtopk_partials_pinned_.device_as<kernels::VTopKRow>();
    if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rk   = tp_ranks_[r];
            auto& strm = *rk.stream;
            auto dg    = runtime::HipDeviceGuard::make(rk.device_id);
            if (!dg.ok()) return dg.status();
            const void* draft_hidden_f16 = static_cast<const uint16_t*>(rk.h_norm_f16) + H;
            const uint32_t lm_vocab = rk.W_lm_head_active.rows;
            if (auto s = kernels::gemm_f16_in_f32_out(
                    strm, rk.W_lm_head_active, draft_hidden_f16, rk.draft_logits_f32,
                    n_draft, rk.gemm_scratch, rk.gemm_scratch_b, false); !s.ok()) return s;
            if (std::fabs(cfg_.lm_logit_scale - 1.0f) > 1e-7f || cfg_.lm_logit_softcap > 0.0f) {
                if (auto s = kernels::launch_logit_scale_softcap(
                        strm, rk.draft_logits_f32, n_draft, lm_vocab,
                        cfg_.lm_logit_scale, cfg_.lm_logit_softcap); !s.ok()) return s;
            }
            kernels::VTopKLocalParams vp{};
            vp.logits_f32    = rk.draft_logits_f32;
            vp.out_rows_dev  = partials_dev + static_cast<size_t>(r) * n_draft;
            vp.scratch       = rk.vtopk_scratch;
            vp.scratch_bytes = rk.vtopk_scratch_b;
            vp.T             = n_draft;
            vp.vocab_local   = lm_vocab;
            vp.vocab_offset  = rk.vocab_offset;
            vp.k             = std::min<uint32_t>(spec_.selector_top_k, lm_vocab);
            vp.skip_lse      = true;
            return kernels::launch_tp_vtopk_local(strm, vp);
        }); !st.ok()) {
        return st;
    }
    if (auto st = tp_world_->synchronize_all(); !st.ok()) {
        return st;
    }

    // 4. Rank 0 VTopK merge + bilinear selector + mailbox publish
    auto& r0   = tp_ranks_[0];
    auto& s0   = *r0.stream;
    auto  dg0  = runtime::HipDeviceGuard::make(r0.device_id);
    if (!dg0.ok()) return dg0.status();

    kernels::VTopKMergeRanksParams mp{};
    mp.rank_rows_dev = tp_vtopk_ptrs_pinned_.device_as<const kernels::VTopKRow* const>();
    mp.out_rows_dev  = unary_vtopk_pinned_.device_as<kernels::VTopKRow>();
    mp.world_size    = tp_world_size_;
    mp.T             = n_draft;
    mp.k             = spec_.selector_top_k;
    if (auto st = kernels::launch_tp_vtopk_merge_ranks(s0, mp); !st.ok()) {
        return st;
    }

    if (spec_.has_selector) {
        const void* draft_hidden_f16 = static_cast<const uint16_t*>(r0.h_norm_f16) + H;
        if (auto st = kernels::gemm_f16_in_f32_out(
                s0, r0.W_selector_hidden, draft_hidden_f16, r0.selector_proj_f32,
                n_draft, r0.gemm_scratch, r0.gemm_scratch_b, false); !st.ok()) {
            return st;
        }
        DFlash2SelectorScoreParams ssp{};
        ssp.unary_vtopk_dev   = unary_vtopk_pinned_.device_as<const kernels::VTopKRow>();
        ssp.selector_proj_f32 = r0.selector_proj_f32;
        ssp.pred_codebook_dev = cfg_.selector_codebooks_in_vram
                                    ? pred_codebook_vram_.as<const uint16_t>()
                                    : pred_codebook_pinned_.device_as<const uint16_t>();
        ssp.succ_codebook_dev = cfg_.selector_codebooks_in_vram
                                    ? succ_codebook_vram_.as<const uint16_t>()
                                    : succ_codebook_pinned_.device_as<const uint16_t>();
        ssp.scores_out_f32    = selector_scores_pinned_.device_as<float>();
        ssp.step_params_dev   = r0.step_params.device_ptr();
        ssp.anchor_token      = 0;
        ssp.n_slots           = n_draft;
        ssp.top_k             = spec_.selector_top_k;
        ssp.rank              = spec_.selector_rank;
        ssp.vocab_size        = spec_.vocab_size;
        ssp.codebook_is_bf16  = codebook_is_bf16_;
        if (auto st = launch_dflash2_selector_score(s0, ssp); !st.ok()) {
            return st;
        }
    }

    return detail::hip_launch_dflash2_publish_ready(s0, mailbox_.device_ptr(), r0.step_params.device_ptr(), 0u);
#endif
}

core::Status DFlash2Drafter::propose_tree_tp_sharded(
    const runtime::HipStream& stream,
    int32_t anchor_token,
    uint32_t B) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)stream; (void)anchor_token; (void)B;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    (void)stream;
    const uint64_t next_sq  = ++draft_step_seq_;
    const bool     short_kv = (B >= 8u && B <= 16u && (ctx_len_ + B) <= 1024u);

    const uint32_t g_aux = (spec_.has_selector ? 1u : 0u) | (short_kv ? 2u : 0u);
    const runtime::GraphKey key{kDFlashTpDraftGraphTag, B, g_aux};
    const bool fast_draft_hit =
        tp_p2p_active_ && cfg_.enable_graphs &&
        tp_ranks_[0].graph_cache.contains(key) &&
        tp_ranks_[1].graph_cache.contains(key);

    // Upload static StepParams asynchronously to every rank in parallel
    // (and immediately replay both GPUs' draft graphs in the SAME parallel pass when cached!)
    if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rk   = tp_ranks_[r];
            auto& strm = const_cast<runtime::HipStream&>(*rk.stream);
            auto  dg   = runtime::HipDeviceGuard::make(rk.device_id);
            if (!dg.ok()) return dg.status();
            auto* sp = rk.step_params.host_ptr();
            sp->step_seq           = next_sq;
            sp->pos                = ctx_len_;
            sp->n_kv               = ctx_len_ + B;
            sp->n_tokens           = B;
            sp->seq_id             = static_cast<uint32_t>(anchor_token);
            sp->swa_window         = spec_.sliding_window;
            sp->kv_block_table_dev = rk.bt_dev;
            sp->kv_write_slots_dev = nullptr;
            sp->tree_mask_dev      = nullptr;
            sp->mailbox_dev        = (r == 0u) ? mailbox_.device_ptr() : nullptr;
            if (auto ust = rk.step_params.upload_async(strm); !ust.ok()) {
                return ust;
            }
            if (fast_draft_hit) {
                if (auto gst = rk.graph_cache.launch_cached(key, strm); !gst.ok()) {
                    return gst;
                }
                strm.flush();
                return core::Status::Ok();
            }
            return core::Status::Ok();
        }); !st.ok()) {
        return st;
    }

    if (tp_p2p_active_) {
        bool launched_graph = fast_draft_hit;

        if (!launched_graph && cfg_.enable_graphs) {
            auto capture_draft_rank = [&](uint32_t r) -> core::Status {
                auto& rk   = tp_ranks_[r];
                auto& strm = const_cast<runtime::HipStream&>(*rk.stream);
                auto  dg   = runtime::HipDeviceGuard::make(rk.device_id);
                if (!dg.ok()) return dg.status();
                return rk.graph_cache.capture_if_missing(
                    key, strm, [&](runtime::HipStream& s) {
                        return record_tp2_p2p_draft_rank(r, s, B, short_kv);
                    });
            };
            bool both_captured = false;
            if (!tp_world_->config().same_gpu_virtual) {
                both_captured = tp_world_->parallel_for_ranks(capture_draft_rank).ok();
            } else {
                both_captured = capture_draft_rank(0u).ok() && capture_draft_rank(1u).ok();
            }
            if (both_captured) {
                if (auto lst = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& rk   = tp_ranks_[r];
                        auto& strm = const_cast<runtime::HipStream&>(*rk.stream);
                        auto  dg   = runtime::HipDeviceGuard::make(rk.device_id);
                        if (!dg.ok()) return dg.status();
                        if (auto gst = rk.graph_cache.launch_cached(key, strm); !gst.ok()) {
                            return gst;
                        }
                        strm.flush();
                        return core::Status::Ok();
                    }); !lst.ok()) {
                    return lst;
                }
                launched_graph = true;
            }
        }

        if (!launched_graph) {
            // --no-graphs: execute both ranks concurrently via TpWorld worker threads (0 deadlock, bit-exact to graph!)
            if (auto st = tp_world_->parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rk   = tp_ranks_[r];
                    auto& strm = const_cast<runtime::HipStream&>(*rk.stream);
                    auto  dg   = runtime::HipDeviceGuard::make(rk.device_id);
                    if (!dg.ok()) return dg.status();
                    return record_tp2_p2p_draft_rank(r, strm, B, short_kv);
                }); !st.ok()) {
                return st;
            }
        }
    } else {
        if (auto st = run_tp_generic_draft(B, short_kv); !st.ok()) {
            return st;
        }
    }

    return mailbox_.wait_for_seq(next_sq, std::chrono::milliseconds(15000), tp_ranks_[0].stream);
#endif
}

core::Status DFlash2Drafter::commit_accepted(
    std::span<const int32_t> /*accepted_tokens*/,
    std::span<const int32_t> /*accepted_slots*/) {
    // Context KV ring is updated via ingest_taps() directly from target tap buffers.
    return core::Status::Ok();
}

core::Status DFlash2Drafter::evict_for_prefill() {
    if (!loaded_ || evicted_) {
        return core::Status::Ok();
    }
    if (tp_shard_active_) {
        for (const auto& rk : tp_ranks_) {
            if (!rk.weights_shadow_pinned.valid()) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "DFlash2Drafter::evict_for_prefill: evict_for_prefill_enabled was false at load");
            }
        }
        for (auto& rk : tp_ranks_) {
            rk.graph_cache.clear();
            rk.workspace_lease.release();
            rk.weights_lease.release();
            bind_tp_rank_weight_pointers(rk, nullptr);
            bind_tp_rank_workspace_pointers(rk, nullptr);
        }
        ctx_len_ = 0u;
        evicted_ = true;
        ++evictions_;
        return core::Status::Ok();
    }
    if (!weights_shadow_pinned_.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "DFlash2Drafter::evict_for_prefill: evict_for_prefill_enabled was false at load");
    }
    graph_cache_.clear();
    workspace_lease_.release();
    weights_lease_.release();
    bind_weight_pointers(nullptr);
    bind_workspace_pointers(nullptr);
    ctx_len_ = 0u;
    evicted_ = true;
    ++evictions_;
    return core::Status::Ok();
}

core::Status DFlash2Drafter::restore_after_prefill(
    const runtime::HipStream& stream,
    runtime::VramArena& arena) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)stream; (void)arena;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Drafter not loaded");
    }
    if (!evicted_) {
        return core::Status::Ok();
    }
    if (tp_shard_active_) {
        for (const auto& rk : tp_ranks_) {
            if (!rk.weights_shadow_pinned.valid()) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Drafter: missing pinned weight shadow");
            }
        }
        tp_ranks_[0].active_arena = &arena;
        std::vector<runtime::DynamicLease> w_leases(tp_world_size_);
        std::vector<runtime::DynamicLease> ws_leases(tp_world_size_);
        for (uint32_t r = 0u; r < tp_world_size_; ++r) {
            auto& rk = tp_ranks_[r];
            if (rk.active_arena == nullptr) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Drafter: null rank arena on restore");
            }
            runtime::LeaseRequest w_req{};
            w_req.owner_kind = runtime::LeaseOwnerKind::DrafterWeights;
            w_req.bytes      = rk.weights_slab_bytes;
            w_req.align      = 256ull;
            w_req.priority   = 10;
            w_req.evictable  = true;
            auto wl_res = rk.active_arena->try_lease_dynamic(w_req);
            if (!wl_res.ok()) {
                return wl_res.status();
            }
            runtime::LeaseRequest ws_req{};
            ws_req.owner_kind = runtime::LeaseOwnerKind::DrafterWeights;
            ws_req.bytes      = rk.workspace_slab_bytes;
            ws_req.align      = 256ull;
            ws_req.priority   = 10;
            ws_req.evictable  = true;
            auto wsl_res = rk.active_arena->try_lease_dynamic(ws_req);
            if (!wsl_res.ok()) {
                wl_res.value().release();
                return wsl_res.status();
            }
            w_leases[r]  = std::move(wl_res.value());
            ws_leases[r] = std::move(wsl_res.value());
        }

        auto rollback_tp_ptrs = [&](uint32_t submitted_ranks) {
            for (uint32_t rr = 0u; rr < submitted_ranks; ++rr) {
                if (rr == 0u) {
                    (void)stream.synchronize();
                } else if (tp_ranks_[rr].stream != nullptr) {
                    (void)tp_ranks_[rr].stream->synchronize();
                }
            }
            for (auto& rk : tp_ranks_) {
                bind_tp_rank_weight_pointers(rk, nullptr);
                bind_tp_rank_workspace_pointers(rk, nullptr);
            }
        };

        for (uint32_t r = 0u; r < tp_world_size_; ++r) {
            auto& rk = tp_ranks_[r];
            const runtime::HipStream& r_strm = (r == 0u) ? stream : *rk.stream;
            auto dg = runtime::HipDeviceGuard::make(rk.device_id);
            if (!dg.ok()) {
                rollback_tp_ptrs(r);
                return dg.status();
            }
            hipError_t err = hipMemcpyAsync(
                w_leases[r].data(),
                rk.weights_shadow_pinned.host_ptr(),
                static_cast<size_t>(rk.weights_slab_bytes),
                hipMemcpyHostToDevice,
                r_strm.native_handle());
            if (err != hipSuccess) {
                rollback_tp_ptrs(r);
                return runtime::hip_error_status(err, "DFlash2Drafter::restore_after_prefill: hipMemcpyAsync(tp)", r_strm.device_id());
            }
            bind_tp_rank_weight_pointers(rk, w_leases[r].as<uint8_t>());
            bind_tp_rank_workspace_pointers(rk, ws_leases[r].as<uint8_t>());
            if (auto st = init_tp_rank_static_tables(rk, &r_strm); !st.ok()) {
                rollback_tp_ptrs(r + 1u);
                return st;
            }
            rk.graph_cache.clear();
        }
        // Commit leases to member fields ONLY after all rank transfers & table init succeed (CAT3-R5-L1).
        for (uint32_t r = 0u; r < tp_world_size_; ++r) {
            tp_ranks_[r].weights_lease   = std::move(w_leases[r]);
            tp_ranks_[r].workspace_lease = std::move(ws_leases[r]);
        }
        ctx_len_ = 0u;
        evicted_ = false;
        ++restorations_;
        return core::Status::Ok();
    }
    if (!weights_shadow_pinned_.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DFlash2Drafter: missing pinned weight shadow");
    }

    runtime::LeaseRequest w_req{};
    w_req.owner_kind = runtime::LeaseOwnerKind::DrafterWeights;
    w_req.bytes      = weights_slab_bytes_;
    w_req.align      = 256ull;
    w_req.priority   = 10;
    w_req.evictable  = true;
    auto wl_res = arena.try_lease_dynamic(w_req);
    if (!wl_res.ok()) {
        return wl_res.status();
    }
    runtime::DynamicLease w_lease = std::move(wl_res.value());

    runtime::LeaseRequest ws_req{};
    ws_req.owner_kind = runtime::LeaseOwnerKind::DrafterWeights;
    ws_req.bytes      = workspace_slab_bytes_;
    ws_req.align      = 256ull;
    ws_req.priority   = 10;
    ws_req.evictable  = true;
    auto wsl_res = arena.try_lease_dynamic(ws_req);
    if (!wsl_res.ok()) {
        return wsl_res.status();
    }
    runtime::DynamicLease ws_lease = std::move(wsl_res.value());

    // Bulk H2D async restore of repacked weights from pinned host shadow!
    {
        auto guard = runtime::HipDeviceGuard::make(cfg_.device_id);
        if (!guard.ok()) {
            return guard.status();
        }
        hipError_t err = hipMemcpyAsync(
            w_lease.data(),
            weights_shadow_pinned_.host_ptr(),
            static_cast<size_t>(weights_slab_bytes_),
            hipMemcpyHostToDevice,
            stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "DFlash2Drafter::restore_after_prefill: hipMemcpyAsync", stream.device_id());
        }
    }

    bind_weight_pointers(w_lease.as<uint8_t>());
    bind_workspace_pointers(ws_lease.as<uint8_t>());
    if (auto st = init_workspace_static_tables(&stream); !st.ok()) {
        (void)stream.synchronize();
        bind_weight_pointers(nullptr);
        bind_workspace_pointers(nullptr);
        return st;
    }
    // Commit leases and arena ONLY after all H2D transfers & table init succeed (CAT3-R5-L1).
    weights_lease_   = std::move(w_lease);
    workspace_lease_ = std::move(ws_lease);
    active_arena_    = &arena;
    graph_cache_.clear();
    ctx_len_ = 0u;
    evicted_ = false;
    ++restorations_;
    return core::Status::Ok();
#endif
}

uint64_t DFlash2Drafter::resident_vram_bytes() const noexcept {
    uint64_t total = 0u;
    if (tp_shard_active_) {
        for (const auto& rk : tp_ranks_) {
            if (rk.weights_lease.active()) {
                total += rk.weights_lease.size_bytes();
            }
            if (rk.workspace_lease.active()) {
                total += rk.workspace_lease.size_bytes();
            }
        }
    } else {
        if (weights_lease_.active()) {
            total += weights_lease_.size_bytes();
        }
        if (workspace_lease_.active()) {
            total += workspace_lease_.size_bytes();
        }
    }
    if (pred_codebook_vram_.valid()) {
        total += pred_codebook_vram_.size_bytes();
    }
    if (succ_codebook_vram_.valid()) {
        total += succ_codebook_vram_.size_bytes();
    }
    return total;
}

const void* DFlash2Drafter::host_fc_src_ptr() const noexcept {
    if (!host_fc_active_ || !fc_weight_pinned_.valid() || fc_weight_bytes_ == 0u) {
        return nullptr;
    }
    return fc_weight_pinned_.host_ptr();
}

void* DFlash2Drafter::host_fc_stage_dst_ptr() const noexcept {
    if (!host_fc_active_ || cfg_.fc_stage_vram_ptr == nullptr || cfg_.fc_stage_vram_bytes < fc_weight_bytes_) {
        return nullptr;
    }
    return cfg_.fc_stage_vram_ptr;
}

uint64_t DFlash2Drafter::host_fc_bytes() const noexcept {
    return host_fc_active_ ? fc_weight_bytes_ : 0u;
}

void DFlash2Drafter::set_fc_staged_ready(bool ready) noexcept {
    fc_staged_ready_ = host_fc_active_ && ready;
}

void DFlash2Drafter::set_fc_staged_ptr(void* dev_ptr) noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!host_fc_active_ || !W_fc_staged_.valid()) {
        return;
    }
    W_fc_staged_.data = (dev_ptr != nullptr) ? dev_ptr : cfg_.fc_stage_vram_ptr;
#else
    (void)dev_ptr;
#endif
}

void DFlash2Drafter::set_graphs_enabled(bool enabled) noexcept {
    cfg_.enable_graphs = enabled;
    graph_cache_.set_enabled(enabled);
    for (auto& rk : tp_ranks_) {
        rk.graph_cache.set_enabled(enabled);
    }
}

void DFlash2Drafter::reset_graphs() noexcept {
    graph_cache_.clear();
    for (auto& rk : tp_ranks_) {
        rk.graph_cache.clear();
    }
}

DFlash2Stats DFlash2Drafter::stats() const noexcept {
    DFlash2Stats s{};
    s.propose_calls           = propose_calls_;
    s.context_tokens_ingested = ctx_tokens_ingested_;
    s.evictions               = evictions_;
    s.restorations            = restorations_;
    if (tp_shard_active_ && !tp_ranks_.empty()) {
        const auto gs           = tp_ranks_[0].graph_cache.stats();
        s.graph_hits            = gs.hits;
        s.graph_captures        = gs.captures;
        s.graph_direct_launches = gs.direct_launches;
        for (const auto& rk : tp_ranks_) {
            if (rk.weights_lease.active()) {
                s.weights_vram_bytes += rk.weights_lease.size_bytes();
            }
            if (rk.workspace_lease.active()) {
                s.workspace_vram_bytes += rk.workspace_lease.size_bytes();
            }
        }
    } else {
        const auto gs           = graph_cache_.stats();
        s.graph_hits            = gs.hits;
        s.graph_captures        = gs.captures;
        s.graph_direct_launches = gs.direct_launches;
        s.weights_vram_bytes    = weights_lease_.active() ? weights_lease_.size_bytes() : 0u;
        s.workspace_vram_bytes  = workspace_lease_.active() ? workspace_lease_.size_bytes() : 0u;
    }
    s.host_codebook_bytes     =
        (pred_codebook_pinned_.valid() ? pred_codebook_pinned_.size_bytes() : 0u) +
        (succ_codebook_pinned_.valid() ? succ_codebook_pinned_.size_bytes() : 0u);
    s.host_fc_bytes           =
        (host_fc_active_ && fc_weight_pinned_.valid()) ? fc_weight_pinned_.size_bytes() : 0u;
    return s;
}

} // namespace valinor::engine::spec
