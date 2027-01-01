#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/models/standard_dense.hpp"

#include "valinor/core/calibration.hpp"
#include "valinor/core/diagnostics.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/log.hpp"
#include "valinor/core/sha256.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <thread>

namespace valinor::engine::models {

namespace {

// Smooth power-of-2 KV-length buckets for WMMA decode/verify (T in [8, 16]) so HIP Graphs
// and --no-graphs execute bit-identical split counts across short, medium, and long KV:
//   - bucket 0 (<= 1024 KV):       1-split dsplit on all layers (0 merge overhead)
//   - bucket 1 (1025..4096 KV):    WGP-aligned split GQA-8 on full & 2048-token SWA layers
//   - bucket 2 (>  4096 KV):       WGP-aligned split GQA-8 on full & 2048-token SWA layers
[[maybe_unused]] uint32_t wmma_fa2_kv_bucket(uint32_t T, uint32_t n_kv) noexcept {
    if (T < 8u || T > 16u || n_kv <= 1024u) {
        return 0u;
    }
    if (n_kv <= 4096u) {
        return 1u;
    }
    return 2u;
}

[[maybe_unused]] uint32_t wmma_fa2_bucket_bits(uint32_t bucket) noexcept {
    return ((bucket & 1u) << 3u) | (((bucket >> 1u) & 1u) << 6u);
}

[[maybe_unused]] uint32_t wmma_fa2_bucket_hint(
    uint32_t bucket,
    uint32_t max_ctx,
    bool is_swa,
    uint32_t swa_window) noexcept {
    const uint32_t raw_hint = (bucket == 0u) ? 1024u : ((bucket == 1u) ? 4096u : 32768u);
    const uint32_t capped   = std::min<uint32_t>(raw_hint, max_ctx);
    return is_swa ? std::min<uint32_t>(capped, swa_window) : capped;
}

[[maybe_unused]] uint32_t select_wmma_fa2_splits_for_bucket(
    uint32_t T,
    uint32_t n_head_q_local,
    uint32_t head_dim,
    uint32_t bucket,
    uint32_t max_ctx,
    bool is_swa,
    uint32_t swa_window,
    int device_id = -1) noexcept {
    if (T < 8u || T > 16u || (head_dim != 64u && head_dim != 128u)) {
        return 0u;
    }
    const uint32_t eff_hint  = wmma_fa2_bucket_hint(bucket, max_ctx, is_swa, swa_window);
    const uint32_t wgp_count = (device_id >= 0) ? kernels::query_paged_attention_device_wgp_count(device_id) : 0u;
    return kernels::select_paged_attention_splits(T, n_head_q_local, head_dim, eff_hint, 0u, wgp_count);
}

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP

constexpr uint32_t kGraphTagSingleDecode  = 1u;
constexpr uint32_t kGraphTagSingleVerify  = 2u;
constexpr uint32_t kGraphTagTpSegEmbed    = 100u;
constexpr uint32_t kGraphTagTpSegAttnBase   = 1000u;
constexpr uint32_t kGraphTagTpSegFfnBase    = 2000u;
constexpr uint32_t kGraphTagTpSegLmHead     = 3000u;
constexpr uint32_t kGraphTagTpP2pAttnBase     = 4000u;
constexpr uint32_t kGraphTagTpP2pFfnBase      = 5000u;
constexpr uint32_t kGraphTagTpP2pFinalM2Lm    = 6000u;
constexpr uint32_t kGraphTagTpP2pWholeDecode     = 7000u;
constexpr uint32_t kGraphTagTpP2pWholeVerify     = 7001u;
constexpr uint32_t kGraphTagDenseStreamPreBase   = 8000u;
constexpr uint32_t kGraphTagDenseStreamFfnBase   = 9000u;
constexpr uint32_t kGraphTagDenseStreamTail      = 10000u;
constexpr uint32_t kGraphTagDenseStreamWhole     = 10001u;
constexpr uint32_t kGraphTagBatchSingleDecode     = 11000u;
constexpr uint32_t kGraphTagTpP2pBatchWholeDecode = 12000u;

bool ends_with(std::string_view str, std::string_view suffix) noexcept {
    return str.size() >= suffix.size() &&
           str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::optional<int32_t> find_token_id_by_suffix(
    const core::GgufShardedModel& gguf,
    std::string_view suffix) noexcept {
    if (gguf.shards.empty()) {
        return std::nullopt;
    }
    for (const auto& [k, v] : gguf.shards[0].kv) {
        if (ends_with(k, suffix)) {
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

uint64_t align_up_256(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~255ull;
}

bool is_col_slice_block_aligned(
    kernels::QuantId quant,
    uint32_t col_start,
    uint32_t col_count) noexcept {
    const uint32_t bs = kernels::gguf_quant_block_size(quant);
    if (bs == 0u) {
        return false;
    }
    return (col_start % bs == 0u) && (col_count % bs == 0u);
}

kernels::QuantId effective_col_slice_quant(
    kernels::QuantId quant,
    uint32_t col_start,
    uint32_t col_count) noexcept {
    if (is_col_slice_block_aligned(quant, col_start, col_count)) {
        return quant;
    }
    // Exact sub-block fallback for tiny/asymmetric row-parallel slices (F16 preserves K-quant values losslessly)
    return kernels::QuantId::F16;
}

core::Status read_tensor_bytes(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    const core::GgufTensorInfo& info,
    std::vector<uint8_t>& out_buf) {
    if (info.shard_index >= gguf.shards.size()) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "tensor shard_index out of range: " + info.name);
    }
    const auto& shard_path = gguf.shards[info.shard_index].path;
    auto res = io.read_range(shard_path, info.file_offset, static_cast<size_t>(info.byte_size));
    if (!res.ok()) {
        return res.status();
    }
    out_buf = std::move(res.value());
    if (out_buf.size() < info.byte_size) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "short read for tensor: " + info.name);
    }
    return core::Status::Ok();
}

core::Status upload_bytes_to_device(
    int device_id,
    void* dst_dev,
    const void* src_host,
    size_t bytes) {
    if (bytes == 0u) {
        return core::Status::Ok();
    }
    auto guard = runtime::HipDeviceGuard::make(device_id);
    if (!guard.ok()) {
        return guard.status();
    }
    hipError_t err = hipMemcpy(dst_dev, src_host, bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "MuseGlimmerRunner: hipMemcpy H2D");
    }
    return core::Status::Ok();
}

core::Result<const float*> load_norm_f32(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    std::string_view tensor_name,
    uint32_t expected_len,
    bool required,
    runtime::VramArena& arena,
    int device_id,
    std::vector<uint8_t>& raw_buf) {
    const auto* info = gguf.find_tensor(tensor_name);
    if (info == nullptr) {
        if (required) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "missing required norm tensor: " + std::string(tensor_name));
        }
        return static_cast<const float*>(nullptr);
    }
    if (info->n_dims < 1u || info->dims[0] != expected_len) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "norm tensor shape mismatch for " + std::string(tensor_name));
    }
    if (auto st = read_tensor_bytes(gguf, io, *info, raw_buf); !st.ok()) {
        return st;
    }

    std::vector<float> f32(expected_len, 0.0f);
    if (info->quant_type == core::GgufQuantType::F32) {
        std::memcpy(f32.data(), raw_buf.data(), static_cast<size_t>(expected_len) * sizeof(float));
    } else if (info->quant_type == core::GgufQuantType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_buf.data());
        for (uint32_t i = 0u; i < expected_len; ++i) {
            f32[i] = kernels::f16_to_f32(src[i]);
        }
    } else if (info->quant_type == core::GgufQuantType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_buf.data());
        for (uint32_t i = 0u; i < expected_len; ++i) {
            f32[i] = kernels::bf16_to_f32(src[i]);
        }
    } else {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "unsupported norm tensor dtype for " + std::string(tensor_name));
    }

    const uint64_t bytes = static_cast<uint64_t>(expected_len) * sizeof(float);
    auto slice = arena.alloc_static_weight(bytes);
    if (!slice.ok()) {
        return slice.status();
    }
    if (auto st = upload_bytes_to_device(device_id, slice.value().ptr, f32.data(), static_cast<size_t>(bytes));
        !st.ok()) {
        return st;
    }
    return static_cast<const float*>(slice.value().ptr);
}

core::Result<const float*> load_f32_slice(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    std::string_view tensor_name,
    uint32_t expected_total_len,
    uint32_t slice_offset,
    uint32_t slice_len,
    runtime::VramArena& arena,
    int device_id,
    std::vector<uint8_t>& raw_buf) {
    const auto* info = gguf.find_tensor(tensor_name);
    if (info == nullptr || slice_len == 0u) {
        return static_cast<const float*>(nullptr);
    }
    if (info->n_dims < 1u || info->dims[0] != expected_total_len ||
        static_cast<uint64_t>(slice_offset) + slice_len > expected_total_len) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "bias/vector tensor shape mismatch for " + std::string(tensor_name));
    }
    if (auto st = read_tensor_bytes(gguf, io, *info, raw_buf); !st.ok()) {
        return st;
    }

    std::vector<float> f32(slice_len, 0.0f);
    if (info->quant_type == core::GgufQuantType::F32) {
        std::memcpy(
            f32.data(),
            raw_buf.data() + static_cast<size_t>(slice_offset) * sizeof(float),
            static_cast<size_t>(slice_len) * sizeof(float));
    } else if (info->quant_type == core::GgufQuantType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_buf.data()) + slice_offset;
        for (uint32_t i = 0u; i < slice_len; ++i) {
            f32[i] = kernels::f16_to_f32(src[i]);
        }
    } else if (info->quant_type == core::GgufQuantType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_buf.data()) + slice_offset;
        for (uint32_t i = 0u; i < slice_len; ++i) {
            f32[i] = kernels::bf16_to_f32(src[i]);
        }
    } else {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "unsupported bias/vector tensor dtype for " + std::string(tensor_name));
    }

    const uint64_t bytes = static_cast<uint64_t>(slice_len) * sizeof(float);
    auto slice = arena.alloc_static_weight(bytes);
    if (!slice.ok()) {
        return slice.status();
    }
    if (auto st = upload_bytes_to_device(device_id, slice.value().ptr, f32.data(), static_cast<size_t>(bytes));
        !st.ok()) {
        return st;
    }
    return static_cast<const float*>(slice.value().ptr);
}

core::Result<kernels::WeightTensor> load_row_sharded_matrix(
    const core::GgufTensorInfo& info,
    std::span<const uint8_t> raw_bytes,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    runtime::VramArena& arena,
    int device_id,
    std::vector<uint8_t>& repack_buf) {
    const kernels::QuantId quant = kernels::quant_id_from_gguf(info.quant_type);
    if (!kernels::is_implemented_quant(quant) || !kernels::is_quant_compiled(quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "tensor '" + info.name + "' uses uncompiled/unsupported quant");
    }
    const uint32_t slice_rows = row_end - row_start;
    if (slice_rows == 0u) {
        return kernels::WeightTensor{};
    }
    const uint64_t out_bytes = kernels::repacked_matrix_bytes(quant, slice_rows, cols);
    repack_buf.resize(static_cast<size_t>(out_bytes));
    if (auto st = kernels::repack_gguf_rows_to_tile32x256(
            quant, raw_bytes, row_start, row_end, cols, repack_buf); !st.ok()) {
        return st;
    }
    auto slice = arena.alloc_static_weight(out_bytes);
    if (!slice.ok()) {
        return slice.status();
    }
    if (auto st = upload_bytes_to_device(device_id, slice.value().ptr, repack_buf.data(), static_cast<size_t>(out_bytes));
        !st.ok()) {
        return st;
    }
    auto wt = kernels::WeightTensor::make_repacked(slice.value().ptr, slice_rows, cols, quant);
    wt.fp8_w_scale = kernels::compute_tile32x256_fp8_w_scale(quant, repack_buf, slice_rows, cols);
    return wt;
}

core::Result<kernels::WeightTensor> load_col_sharded_matrix(
    const core::GgufTensorInfo& info,
    std::span<const uint8_t> raw_bytes,
    uint32_t rows,
    uint32_t col_start,
    uint32_t col_end,
    uint32_t total_cols,
    runtime::VramArena& arena,
    int device_id,
    std::vector<uint8_t>& slice_raw_buf,
    std::vector<uint8_t>& repack_buf) {
    const kernels::QuantId src_quant = kernels::quant_id_from_gguf(info.quant_type);
    if (!kernels::is_implemented_quant(src_quant) || !kernels::is_quant_compiled(src_quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "tensor '" + info.name + "' uses uncompiled/unsupported quant");
    }
    const uint32_t col_count = col_end - col_start;
    if (col_count == 0u) {
        return kernels::WeightTensor{};
    }

    const uint64_t src_row_bytes = kernels::raw_gguf_row_bytes(src_quant, total_cols);
    const kernels::QuantId eff_quant = effective_col_slice_quant(src_quant, col_start, col_count);

    if (eff_quant == src_quant) {
        // Fast zero-loss raw block-aligned column slice
        const uint32_t bs          = kernels::gguf_quant_block_size(src_quant);
        const uint32_t bb          = kernels::gguf_quant_block_bytes(src_quant);
        const uint64_t byte_off    = static_cast<uint64_t>(col_start / bs) * bb;
        const uint64_t slice_row_b = static_cast<uint64_t>(col_count / bs) * bb;
        slice_raw_buf.resize(static_cast<size_t>(rows * slice_row_b));
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memcpy(
                slice_raw_buf.data() + static_cast<size_t>(r) * slice_row_b,
                raw_bytes.data() + static_cast<size_t>(r) * src_row_bytes + byte_off,
                static_cast<size_t>(slice_row_b));
        }
    } else {
        // Exact sub-block column slice via FP32 dequant -> F16 lossless repack
        if (!kernels::is_quant_compiled(kernels::QuantId::F16)) {
            return core::Status::Error(
                core::ErrorCode::UnsupportedFormat,
                "F16 quant must be compiled for sub-block TP column slicing of " + info.name);
        }
        std::vector<float> row_f32(total_cols, 0.0f);
        const uint64_t slice_row_b = static_cast<uint64_t>(col_count) * sizeof(uint16_t);
        slice_raw_buf.resize(static_cast<size_t>(rows * slice_row_b));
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
    repack_buf.resize(static_cast<size_t>(out_bytes));
    if (auto st = kernels::repack_gguf_rows_to_tile32x256(
            eff_quant, slice_raw_buf, 0u, rows, col_count, repack_buf); !st.ok()) {
        return st;
    }
    auto slice = arena.alloc_static_weight(out_bytes);
    if (!slice.ok()) {
        return slice.status();
    }
    if (auto st = upload_bytes_to_device(device_id, slice.value().ptr, repack_buf.data(), static_cast<size_t>(out_bytes));
        !st.ok()) {
        return st;
    }
    auto wt = kernels::WeightTensor::make_repacked(slice.value().ptr, rows, col_count, eff_quant);
    wt.fp8_w_scale = kernels::compute_tile32x256_fp8_w_scale(eff_quant, repack_buf, rows, col_count);
    return wt;
}

core::Result<kernels::WeightTensor> repack_row_sharded_to_host(
    const core::GgufTensorInfo& info,
    std::span<const uint8_t> raw_bytes,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    uint8_t* dst_host,
    void* dst_dev) {
    const kernels::QuantId quant = kernels::quant_id_from_gguf(info.quant_type);
    if (!kernels::is_implemented_quant(quant) || !kernels::is_quant_compiled(quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "tensor '" + info.name + "' uses uncompiled/unsupported quant");
    }
    const uint32_t slice_rows = row_end - row_start;
    if (slice_rows == 0u) {
        return kernels::WeightTensor{};
    }
    const uint64_t out_bytes = kernels::repacked_matrix_bytes(quant, slice_rows, cols);
    if (auto st = kernels::repack_gguf_rows_to_tile32x256(
            quant, raw_bytes, row_start, row_end, cols,
            std::span<uint8_t>(dst_host, static_cast<size_t>(out_bytes))); !st.ok()) {
        return st;
    }
    auto wt = kernels::WeightTensor::make_repacked(dst_dev, slice_rows, cols, quant);
    wt.fp8_w_scale = kernels::compute_tile32x256_fp8_w_scale(
        quant, std::span<const uint8_t>(dst_host, static_cast<size_t>(out_bytes)), slice_rows, cols);
    return wt;
}

core::Result<kernels::WeightTensor> repack_col_sharded_to_host(
    const core::GgufTensorInfo& info,
    std::span<const uint8_t> raw_bytes,
    uint32_t rows,
    uint32_t col_start,
    uint32_t col_end,
    uint32_t total_cols,
    uint8_t* dst_host,
    void* dst_dev,
    std::vector<uint8_t>& slice_raw_buf) {
    const kernels::QuantId src_quant = kernels::quant_id_from_gguf(info.quant_type);
    if (!kernels::is_implemented_quant(src_quant) || !kernels::is_quant_compiled(src_quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "tensor '" + info.name + "' uses uncompiled/unsupported quant");
    }
    const uint32_t col_count = col_end - col_start;
    if (col_count == 0u) {
        return kernels::WeightTensor{};
    }

    const uint64_t src_row_bytes     = kernels::raw_gguf_row_bytes(src_quant, total_cols);
    const kernels::QuantId eff_quant = effective_col_slice_quant(src_quant, col_start, col_count);

    std::span<const uint8_t> repack_src = raw_bytes;
    if (col_start != 0u || col_count != total_cols || eff_quant != src_quant) {
        if (eff_quant == src_quant) {
            const uint32_t bs          = kernels::gguf_quant_block_size(src_quant);
            const uint32_t bb          = kernels::gguf_quant_block_bytes(src_quant);
            const uint64_t byte_off    = static_cast<uint64_t>(col_start / bs) * bb;
            const uint64_t slice_row_b = static_cast<uint64_t>(col_count / bs) * bb;
            slice_raw_buf.resize(static_cast<size_t>(rows * slice_row_b));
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
                    "F16 quant must be compiled for sub-block TP column slicing of " + info.name);
            }
            std::vector<float> row_f32(total_cols, 0.0f);
            const uint64_t slice_row_b = static_cast<uint64_t>(col_count) * sizeof(uint16_t);
            slice_raw_buf.resize(static_cast<size_t>(rows * slice_row_b));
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
        repack_src = slice_raw_buf;
    }

    const uint64_t out_bytes = kernels::repacked_matrix_bytes(eff_quant, rows, col_count);
    if (auto st = kernels::repack_gguf_rows_to_tile32x256(
            eff_quant, repack_src, 0u, rows, col_count,
            std::span<uint8_t>(dst_host, static_cast<size_t>(out_bytes))); !st.ok()) {
        return st;
    }
    auto wt = kernels::WeightTensor::make_repacked(dst_dev, rows, col_count, eff_quant);
    wt.fp8_w_scale = kernels::compute_tile32x256_fp8_w_scale(
        eff_quant, std::span<const uint8_t>(dst_host, static_cast<size_t>(out_bytes)), rows, col_count);
    return wt;
}

#endif // VALINOR_HAS_HIP

} // namespace

MuseGlimmerRunner::~MuseGlimmerRunner() {
    kv_manager_.set_full_block_evict_callback(nullptr);
    if (loaded_) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        (void)tp_world_.synchronize_all();
        for (auto& rs : ranks_) {
            if (rs.dma_stream_.valid()) {
                (void)rs.dma_stream_.synchronize();
            }
            rs.graph_cache.clear();
            release_staging_lease(rs);
        }
#endif
    }
}

void MuseGlimmerRunner::rebuild_schedule() {
    schedule_.clear();
    if (!spec_.loop_config.is_active()) {
        schedule_.reserve(spec_.n_layers);
        for (uint32_t l = 0u; l < spec_.n_layers; ++l) {
            schedule_.push_back(LayerStep{l, 0u, l});
        }
        return;
    }
    for (uint32_t l = 0u; l < spec_.loop_config.loop_start; ++l) {
        schedule_.push_back(LayerStep{l, 0u, spec_.loop_config.kv_slot_for(l, 0u, spec_.n_layers)});
    }
    for (uint32_t iter = 0u; iter < spec_.loop_config.loop_count; ++iter) {
        for (uint32_t l = spec_.loop_config.loop_start; l < spec_.loop_config.loop_end; ++l) {
            schedule_.push_back(LayerStep{l, iter, spec_.loop_config.kv_slot_for(l, iter, spec_.n_layers)});
        }
    }
    for (uint32_t l = spec_.loop_config.loop_end; l < spec_.n_layers; ++l) {
        schedule_.push_back(LayerStep{l, 0u, spec_.loop_config.kv_slot_for(l, 0u, spec_.n_layers)});
    }
}

void MuseGlimmerRunner::recompute_active_weight_bytes() noexcept {
    total_active_weight_bytes_ = 0u;
    layer_weight_bytes_        = 0u;
    layer_param_count_         = 0u;
    all_fp8_w_scales_finite_   = true;
    auto check_wt = [&](const kernels::WeightTensor& w, bool count_layer) noexcept {
        if (!w.valid()) {
            return;
        }
        const bool ok_scale = std::isfinite(w.fp8_w_scale) && (w.fp8_w_scale > 0.0f);
        if (!ok_scale) {
            all_fp8_w_scales_finite_ = false;
        }
        if (count_layer) {
            layer_weight_bytes_ += w.total_bytes();
            layer_param_count_  += static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols);
        }
    };
    for (const auto& rs : ranks_) {
        check_wt(rs.W_embd, false);
        check_wt(rs.lm_head.weights().W_lm_head, false);
        total_active_weight_bytes_ += rs.lm_head.weights().W_lm_head.total_bytes();
        for (const auto& step : schedule_) {
            const auto& layer = rs.layers[step.layer_idx];
            const auto& aw    = layer.attn.weights();
            const auto& fw    = layer.ffn.weights();
            check_wt(aw.W_q, true);
            check_wt(aw.W_k, true);
            check_wt(aw.W_v, true);
            if (aw.has_gate) {
                check_wt(aw.W_gate, true);
            }
            check_wt(aw.W_o, true);
            check_wt(fw.W_gate, true);
            check_wt(fw.W_up, true);
            check_wt(fw.W_down, true);
            total_active_weight_bytes_ += aw.W_q.total_bytes() + aw.W_k.total_bytes() + aw.W_v.total_bytes() +
                                          (aw.has_gate ? aw.W_gate.total_bytes() : 0u) + aw.W_o.total_bytes();
            total_active_weight_bytes_ += fw.W_gate.total_bytes() + fw.W_up.total_bytes() + fw.W_down.total_bytes();
        }
    }
}

bool MuseGlimmerRunner::needs_loop_conditioning_before_step(size_t s) const noexcept {
    if (s >= schedule_.size()) {
        return false;
    }
    const auto& step = schedule_[s];
    const auto& lc   = spec_.loop_config;
    if (lc.loop_end <= lc.loop_start || step.layer_idx != lc.loop_start) {
        return false;
    }
    const bool has_iw = loop_adapter_.has_iter(step.iter);
    if (step.iter == 0u) {
        return has_iw || (lc.is_active() && needs_loop_entry_save_);
    }
    return has_iw || (lc.input_mix_alpha > 0.0f);
}

core::Status MuseGlimmerRunner::emit_loop_conditioning_before_step(
    RankState& rs,
    const runtime::HipStream& stream,
    size_t s,
    uint32_t T,
    const ActiveScratchView* sv_opt) {
    if (!needs_loop_conditioning_before_step(s)) {
        return core::Status::Ok();
    }
    const auto& step  = schedule_[s];
    const auto& layer = rs.layers[step.layer_idx];
    float* const res_ptr    = (sv_opt != nullptr) ? sv_opt->residual_f32 : rs.residual_f32;
    float* const lent_ptr   = (sv_opt != nullptr) ? sv_opt->loop_entry_f32 : rs.loop_entry_f32;
    float* const sub_ptr    = (sv_opt != nullptr) ? sv_opt->sublayer_f32 : rs.sublayer_f32;
    void*  const hnorm_ptr  = (sv_opt != nullptr) ? sv_opt->h_norm_f16 : rs.h_norm_f16;
    const bool has_iw = (step.iter < rs.loop_iters.size()) && rs.loop_iters[step.iter].present;
    const bool do_save = (step.iter == 0u) && needs_loop_entry_save_ &&
                         spec_.loop_config.is_active() && (lent_ptr != nullptr);
    const bool do_mix = (has_iw && rs.loop_iters[step.iter].has_input_mix) ||
                        (step.iter >= 1u && spec_.loop_config.input_mix_alpha > 0.0f);
    const bool do_cond = has_iw || do_mix;
    if (!do_save && !do_cond) {
        return core::Status::Ok();
    }

    kernels::LoopIterConditionParams p{};
    p.residual_f32   = res_ptr;
    p.save_entry_f32 = do_save ? lent_ptr : nullptr;
    p.T              = T;
    p.H              = spec_.hidden_size;
    p.rms_eps        = spec_.rms_eps;
    p.iter_rms_eps   = (loop_adapter_.valid() && loop_adapter_.spec().rms_eps > 0.0f)
                           ? loop_adapter_.spec().rms_eps
                           : spec_.rms_eps;

    if (do_mix) {
        p.entry_f32 = lent_ptr;
        if (has_iw && rs.loop_iters[step.iter].has_input_mix) {
            p.mix_vec_f32 = rs.loop_iters[step.iter].input_mix_vec;
            p.mix_scalar  = rs.loop_iters[step.iter].input_mix_scalar;
        } else {
            p.mix_scalar = spec_.loop_config.input_mix_alpha;
        }
    }
    if (has_iw) {
        const auto& iw = rs.loop_iters[step.iter];
        p.iter_norm_w_f32 = iw.norm_weight;
        if (iw.has_scale) {
            p.scale_vec_f32 = iw.scale_vec;
            p.scale_scalar  = iw.scale_scalar;
        }
        if (iw.low_rank > 0u && iw.down_weight != nullptr && iw.up_weight != nullptr) {
            p.down_w_f32    = iw.down_weight;
            p.up_w_f32      = iw.up_weight;
            p.rank          = iw.low_rank;
            p.scratch_x_f32 = sub_ptr; // Unused immediately before Attention!
        }
    }
    if (do_cond) {
        p.pre_norm_w_f32 = layer.pre_attn_norm.config().pre_norm_w_f32;
        p.norm_out_f16   = hnorm_ptr;
    }

    return kernels::launch_loop_iter_condition(stream, p);
}

core::Status MuseGlimmerRunner::load(const EngineLoadConfig& cfg) {
    if (auto st = cfg.elastic_kv.validate(); !st.ok()) {
        return st;
    }
    if (cfg.elastic_kv.enabled && cfg.elastic_kv.mode == kv::ElasticKvMode::InPlace) {
        (void)core::log_diag_error(
            "engine",
            "elastic-kv",
            "ElasticKvMode::InPlace is not supported by MuseGlimmerRunner",
            "mode=in_place near_k=" + std::string(kernels::kv_dtype_name(cfg.kv_k_dtype)) +
                " near_v=" + std::string(kernels::kv_dtype_name(cfg.kv_v_dtype)),
            "Use ElasticKvMode::DualTierPool (default for --elastic-kv).");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "MuseGlimmerRunner::load: ElasticKvMode::InPlace is not supported; use ElasticKvMode::DualTierPool");
    }
    if (cfg.elastic_kv.enabled &&
        (cfg.elastic_kv.near_k_dtype != cfg.kv_k_dtype || cfg.elastic_kv.near_v_dtype != cfg.kv_v_dtype)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "MuseGlimmerRunner::load: elastic_kv near K/V dtypes must match kv_k_dtype/kv_v_dtype");
    }
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)cfg;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "MuseGlimmerRunner::load requires VALINOR_ENABLE_HIP=ON");
#else
    if (auto st = cfg.world.validate(); !st.ok()) {
        return st;
    }

    // 1. Read GGUF metadata & tensor directory (skip huge tokenizer string arrays)
    core::RealFileSystem io;
    core::GgufReadOptions read_opts{};
    read_opts.skip_large_arrays      = true;
    read_opts.large_array_threshold  = 1024u;
    read_opts.validate_tensor_bounds = true;

    auto gguf_res = core::read_gguf_sharded(cfg.model_path, read_opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf    = gguf_res.value();
    const auto  summary = core::summarize_gguf_model(gguf);

    const bool arch_ok =
        (flavor_ == DenseArchFlavor::StandardDense)
            ? is_standard_dense_architecture(summary.architecture)
            : (summary.architecture == "muse-glimmer");
    if (!arch_ok) {
        const std::string expected_str =
            (flavor_ == DenseArchFlavor::StandardDense) ? "llama/qwen2/qwen3/mistral" : "muse-glimmer";
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "DenseRunner expects architecture '" + expected_str + "', got '" + summary.architecture + "'");
    }
    if (summary.block_count == 0u || summary.embedding_length == 0u ||
        summary.feed_forward_length == 0u || summary.head_count == 0u ||
        summary.head_count_kv == 0u || summary.vocab_size == 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "MuseGlimmerRunner: GGUF missing required model dimensions");
    }

    // 2. Populate ModelSpec
    ModelSpec sp{};
    sp.architecture        = summary.architecture;
    sp.model_name          = summary.model_name.empty() ? cfg.model_path.filename().string() : summary.model_name;
    sp.n_layers            = summary.block_count;
    sp.hidden_size         = summary.embedding_length;
    sp.ffn_size            = summary.feed_forward_length;
    sp.n_head_q            = summary.head_count;
    sp.n_head_kv           = summary.head_count_kv;
    sp.head_dim            = (summary.key_length > 0u) ? summary.key_length : (sp.hidden_size / sp.n_head_q);
    sp.rope_dim            = (summary.rope_dimension_count > 0u) ? summary.rope_dimension_count : sp.head_dim;
    sp.vocab_size          = summary.vocab_size;
    sp.max_ctx             = (cfg.max_ctx > 0u) ? cfg.max_ctx
                                                : std::min<uint32_t>(summary.context_length > 0u ? summary.context_length : 4096u, 32768u);
    sp.swa_window          = summary.sliding_window;
    sp.rms_eps             = (summary.rms_norm_eps > 0.0) ? static_cast<float>(summary.rms_norm_eps) : 1e-5f;
    sp.rope_freq_base      = (summary.rope_freq_base > 0.0) ? static_cast<float>(summary.rope_freq_base) : 500000.0f;
    sp.rope_freq_base_swa  = sp.rope_freq_base;
    if (const auto* fbswa = gguf.find_kv("muse-glimmer.rope.freq_base_swa")) {
        if (auto d = fbswa->as_double(); d.has_value() && *d > 0.0) {
            sp.rope_freq_base_swa = static_cast<float>(*d);
        }
    }
    sp.logit_scale         = (summary.logit_scale > 0.0) ? static_cast<float>(summary.logit_scale) : 1.0f;
    sp.final_logit_softcap = (summary.final_logit_softcap > 0.0) ? static_cast<float>(summary.final_logit_softcap) : 0.0f;

    sp.sliding_window_pattern.assign(sp.n_layers, sp.swa_window > 0u);
    if (const auto* swp = gguf.find_kv("muse-glimmer.attention.sliding_window_pattern")) {
        if (const auto* arr = swp->as_array(); arr != nullptr && arr->elements.size() == sp.n_layers) {
            for (uint32_t l = 0u; l < sp.n_layers; ++l) {
                if (auto b = arr->elements[l].as_bool(); b.has_value()) {
                    sp.sliding_window_pattern[l] = *b && (sp.swa_window > 0u);
                }
            }
        }
    }

    // Day-1 Native Looping Models & Looping Adapters (GGUF metadata + optional --loop-adapter + CLI overrides)
    LoopConfig model_loop_cfg{};
    if (summary.loop.present || summary.has_loop_metadata) {
        model_loop_cfg.loop_start      = summary.loop.start;
        model_loop_cfg.loop_end        = summary.loop.end;
        model_loop_cfg.loop_count      = (summary.loop.count > 0u) ? summary.loop.count : 1u;
        model_loop_cfg.max_loop_count  = summary.loop.max_count;
        model_loop_cfg.input_mix_alpha = summary.loop.has_input_mixing ? summary.loop.input_mixing : 0.0f;
        model_loop_cfg.halt_threshold  = summary.loop.halt_threshold;
        if (auto m = parse_loop_kv_mode(summary.loop.kv_mode); m.has_value()) {
            model_loop_cfg.kv_mode = *m;
        }
    }

    LoopAdapter loaded_adapter{};
    if (!cfg.loop_adapter_path.empty()) {
        auto ad_res = LoopAdapter::load_from_gguf(
            cfg.loop_adapter_path, sp.hidden_size, sp.n_layers, &io);
        if (!ad_res.ok()) {
            return ad_res.status();
        }
        loaded_adapter = std::move(ad_res.value());
    }

    if (cfg.use_loop_override) {
        // Legacy full LoopConfig override; still merge adapter conditioning & optional partial fields
        std::optional<uint32_t> s_ov = cfg.loop_start_override;
        std::optional<uint32_t> e_ov = cfg.loop_end_override;
        std::optional<uint32_t> c_ov = cfg.loop_count_override;
        std::optional<uint32_t> m_ov = cfg.loop_max_count_override;
        std::optional<LoopKvMode> kv_ov = cfg.loop_kv_mode_override;
        if (!s_ov.has_value() && cfg.loop_override.loop_end > cfg.loop_override.loop_start) {
            s_ov = cfg.loop_override.loop_start;
            e_ov = cfg.loop_override.loop_end;
        }
        if (!c_ov.has_value()) c_ov = cfg.loop_override.loop_count;
        if (!m_ov.has_value() && cfg.loop_override.max_loop_count > 0u) {
            m_ov = cfg.loop_override.max_loop_count;
        }
        if (!kv_ov.has_value()) kv_ov = cfg.loop_override.kv_mode;

        LoopConfig base_cfg = model_loop_cfg;
        if (cfg.loop_override.input_mix_alpha > 0.0f) {
            base_cfg.input_mix_alpha = cfg.loop_override.input_mix_alpha;
        }
        if (cfg.loop_override.halt_threshold > 0.0f) {
            base_cfg.halt_threshold = cfg.loop_override.halt_threshold;
        }
        auto resolved = loaded_adapter.resolve_loop_config(
            base_cfg, sp.n_layers, s_ov, e_ov, c_ov, m_ov, kv_ov);
        if (!resolved.ok()) {
            return resolved.status();
        }
        sp.loop_config = resolved.value();
    } else {
        auto resolved = loaded_adapter.resolve_loop_config(
            model_loop_cfg, sp.n_layers,
            cfg.loop_start_override, cfg.loop_end_override,
            cfg.loop_count_override, cfg.loop_max_count_override,
            cfg.loop_kv_mode_override);
        if (!resolved.ok()) {
            return resolved.status();
        }
        sp.loop_config = resolved.value();
    }
    if (auto st = sp.loop_config.validate(sp.n_layers); !st.ok()) {
        return st;
    }

    const bool needs_loop_entry_save =
        (sp.loop_config.input_mix_alpha > 0.0f) || loaded_adapter.uses_input_mix();

    if (auto bos = find_token_id_by_suffix(gguf, ".bos_token_id"); bos.has_value()) {
        sp.bos_token_id = *bos;
    }
    if (auto eos = find_token_id_by_suffix(gguf, ".eos_token_id"); eos.has_value()) {
        sp.eos_token_id = *eos;
    }

    // 3. Build linear layer execution schedule (zero overhead when loop_count == 1)
    schedule_.clear();
    if (!sp.loop_config.is_active()) {
        schedule_.reserve(sp.n_layers);
        for (uint32_t l = 0u; l < sp.n_layers; ++l) {
            schedule_.push_back(LayerStep{l, 0u, l});
        }
    } else {
        for (uint32_t l = 0u; l < sp.loop_config.loop_start; ++l) {
            schedule_.push_back(LayerStep{l, 0u, sp.loop_config.kv_slot_for(l, 0u, sp.n_layers)});
        }
        for (uint32_t iter = 0u; iter < sp.loop_config.loop_count; ++iter) {
            for (uint32_t l = sp.loop_config.loop_start; l < sp.loop_config.loop_end; ++l) {
                schedule_.push_back(LayerStep{l, iter, sp.loop_config.kv_slot_for(l, iter, sp.n_layers)});
            }
        }
        for (uint32_t l = sp.loop_config.loop_end; l < sp.n_layers; ++l) {
            schedule_.push_back(LayerStep{l, 0u, sp.loop_config.kv_slot_for(l, 0u, sp.n_layers)});
        }
    }

    // 4. Compute arbitrary-N TP head, FFN, and vocab sharding plans
    const uint32_t world_size = cfg.world.world_size;
    auto kv_map_res = runtime::compute_kv_head_mapping(sp.n_head_q, sp.n_head_kv, world_size);
    if (!kv_map_res.ok()) {
        return kv_map_res.status();
    }
    const auto& kv_map = kv_map_res.value();

    const auto shard_weights = cfg.world.shard_weights();
    const uint64_t ffn_align = (sp.ffn_size >= static_cast<uint64_t>(world_size) * 256ull) ? 256ull : 32ull;
    auto ffn_shards_res = runtime::compute_calibrated_shards(sp.ffn_size, ffn_align, shard_weights);
    if (!ffn_shards_res.ok()) {
        return ffn_shards_res.status();
    }
    const auto& ffn_shards = ffn_shards_res.value();

    const uint64_t vocab_align = (sp.vocab_size >= static_cast<uint64_t>(world_size) * 32ull) ? 32ull : 1ull;
    auto vocab_shards_res = runtime::compute_calibrated_shards(sp.vocab_size, vocab_align, shard_weights);
    if (!vocab_shards_res.ok()) {
        return vocab_shards_res.status();
    }
    const auto& vocab_shards = vocab_shards_res.value();

    // 5. Create TpWorld & select DENSE_HOST_STREAM overflow FFN layer mask
    const uint32_t eff_overflow_ffn = std::min<uint32_t>(cfg.overflow_ffn_layers, sp.n_layers);
    const auto overflow_mask        = runtime::select_overflow_ffn_layers(sp.n_layers, eff_overflow_ffn);

    max_batch_tokens_    = std::max<uint32_t>(16u, cfg.max_prefill_chunk);
    if (cfg.max_prefill_chunk == 512u && sp.n_layers >= 32u && !cfg.world.same_gpu_virtual) {
        bool bump_to_2048 = (world_size >= 2u);
        if (!bump_to_2048) {
            auto dg0 = runtime::HipDeviceGuard::make(cfg.world.ranks[0].device_id);
            if (dg0.ok()) {
                size_t free_b = 0u, total_b = 0u;
                const uint64_t min_free_b = (eff_overflow_ffn > 0u || cfg.host_embed)
                                                ? (14000ull << 20u)
                                                : (17500ull << 20u);
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
                    free_b >= min_free_b) {
                    bump_to_2048 = true;
                }
            }
        }
        if (bump_to_2048) {
            // 2048 = 16 * 128: exact divisor of 2k/8k/16k/32k prefills (0 tail chunks!), cuts
            // repeated weight passes by 33%, and pairs with 8-wide L2 block swizzling for 16x L2 weight reuse!
            max_batch_tokens_ = 2048u;
        }
    }
    max_parallel_slots_  = std::clamp<uint32_t>(cfg.max_parallel_slots, 1u, runtime::kMaxParallelSlots);
    max_lm_tokens_       = std::max<uint32_t>(16u, max_parallel_slots_);
    max_batch_tokens_    = std::max<uint32_t>(max_batch_tokens_, max_lm_tokens_);
    max_full_blocks_seq_ = (sp.max_ctx + kernels::kKvBlockSize - 1u) / kernels::kKvBlockSize + 4u;
    grammar_mask_words_  = (sp.vocab_size + 31u) / 32u;

    runtime::TpWorldOptions tp_opts{};
    tp_opts.max_allreduce_bytes = std::max<size_t>(
        4ULL * 1024 * 1024,
        static_cast<size_t>(max_batch_tokens_) * sp.hidden_size * sizeof(float));
    tp_opts.enable_p2p = true;
    auto tp_res = runtime::TpWorld::create(cfg.world, tp_opts);
    if (!tp_res.ok()) {
        return tp_res.status();
    }
    tp_world_ = std::move(tp_res.value());

    // 6. Build PagedKvConfig (shared logical manager across all ranks; pre-allocates PerIter max_loop_count slots!)
    const uint32_t total_kv_slots = sp.loop_config.max_kv_layer_slots(sp.n_layers);
    kv::PagedKvConfig kv_cfg{};
    kv_cfg.n_layers   = total_kv_slots;
    kv_cfg.n_head_kv  = sp.n_head_kv; // Per-rank pools override n_head_kv with local count below
    kv_cfg.head_dim   = sp.head_dim;
    kv_cfg.k_dtype    = cfg.kv_k_dtype;
    kv_cfg.v_dtype    = cfg.kv_v_dtype;
    kv_cfg.block_size = kernels::kKvBlockSize;
    kv_cfg.swa_window = sp.swa_window;
    kv_cfg.layer_is_swa.resize(total_kv_slots, false);
    kv_cfg.layer_backing.assign(total_kv_slots, cfg.kv_backing);

    for (uint32_t l = 0u; l < sp.n_layers; ++l) {
        kv_cfg.layer_is_swa[l] = sp.sliding_window_pattern[l];
    }
    if (sp.loop_config.kv_mode == LoopKvMode::PerIter &&
        sp.loop_config.loop_end > sp.loop_config.loop_start) {
        const uint32_t eff_max = sp.loop_config.effective_max_loop_count();
        for (uint32_t iter = 1u; iter < eff_max; ++iter) {
            for (uint32_t l = sp.loop_config.loop_start; l < sp.loop_config.loop_end; ++l) {
                const uint32_t slot = sp.loop_config.kv_slot_for(l, iter, sp.n_layers);
                if (slot < total_kv_slots) {
                    kv_cfg.layer_is_swa[slot] = sp.sliding_window_pattern[l];
                }
            }
        }
    }
    const bool compact_dense_vram    = (world_size == 1u) && (eff_overflow_ffn > 0u || cfg.host_embed);
    const bool compact_dense_scratch = compact_dense_vram && (max_batch_tokens_ > max_lm_tokens_);

    // Leave generous block slack for multi-turn RadixPrefixTree caching alongside active sequences
    // (tight single-slot KV sizing on large tight-VRAM DENSE_HOST_STREAM saves ~60 MiB VRAM!).
    if (max_parallel_slots_ == 1u) {
        const bool tight_single_kv   = compact_dense_vram && (sp.n_layers >= 32u);
        kv_cfg.total_full_blocks     = kv_cfg.has_full_layers()
                                           ? (max_full_blocks_seq_ + (tight_single_kv ? 8u : 32u))
                                           : 0u;
        // Provide full prefill-chunk ring headroom on SWA layers so long prefills (> swa_window) never shrink to 32-token chunks!
        kv_cfg.swa_extra_ring_blocks = (sp.swa_window >= 256u) ? (max_batch_tokens_ / kernels::kKvBlockSize) : 0u;
        const uint32_t swa_ring_1    = kv_cfg.swa_ring_blocks();
        if (tight_single_kv) {
            kv_cfg.total_swa_blocks = (swa_ring_1 > 0u) ? (swa_ring_1 + 8u) : 0u;
        } else {
            const uint32_t swa_mult_1 = (sp.n_layers >= 32u) ? 2u : 4u;
            kv_cfg.total_swa_blocks   = (swa_ring_1 > 0u) ? (swa_ring_1 * swa_mult_1) : 0u;
        }
    } else {
        kv_cfg.total_full_blocks = kv_cfg.has_full_layers()
                                       ? std::max<uint32_t>(max_full_blocks_seq_ + 32u, max_parallel_slots_ * 16u + 32u)
                                       : 0u;
        // CAT5-R2-B1: Only ONE slot actively runs a large prefill chunk at a time, and expired SWA
        // ring slots outside swa_base_ring are trimmed after each step/chunk. Allocate the full
        // max_batch_tokens_ prefill headroom ONCE instead of clamping swa_prefill_cap to 512!
        kv_cfg.swa_extra_ring_blocks = (sp.swa_window >= 256u) ? (max_batch_tokens_ / kernels::kKvBlockSize) : 0u;
        const uint32_t swa_base_ring = kv_cfg.swa_base_ring_blocks();
        kv_cfg.total_swa_blocks      = (swa_base_ring > 0u)
                                           ? (swa_base_ring * (max_parallel_slots_ + 2u) + kv_cfg.swa_extra_ring_blocks)
                                           : 0u;
    }
    const uint32_t swa_ring      = kv_cfg.swa_ring_blocks();
    const uint32_t swa_base_ring = kv_cfg.swa_base_ring_blocks();
    kv_cfg.min_unpinned_swa_blocks =
        (swa_ring > 0u)
            ? std::min<uint32_t>(
                  kv_cfg.total_swa_blocks,
                  (max_parallel_slots_ == 1u)
                      ? (swa_ring + 4u)
                      : (max_parallel_slots_ * swa_base_ring + kv_cfg.swa_extra_ring_blocks + 4u))
            : 0u;

    uint32_t n_full_kv_layers = 0u;
    for (uint32_t l = 0u; l < total_kv_slots; ++l) {
        if (!kv_cfg.is_layer_swa(l)) {
            ++n_full_kv_layers;
        }
    }
    if (cfg.elastic_kv.enabled && kv_cfg.has_full_layers()) {
        const auto eplan = kv::plan_elastic_kv_pool_blocks(
            cfg.elastic_kv, kv_cfg.total_full_blocks, sp.max_ctx, max_parallel_slots_);
        kv_cfg.total_full_blocks     = eplan.near_full_blocks;
        kv_cfg.total_far_full_blocks = eplan.far_full_blocks;
        kv_cfg.far_k_dtype           = cfg.elastic_kv.far_k_dtype;
        kv_cfg.far_v_dtype           = cfg.elastic_kv.far_v_dtype;
    }

    auto kv_mgr_res = kv::PagedKvManager::create(kv_cfg);
    if (!kv_mgr_res.ok()) {
        return kv_mgr_res.status();
    }
    kv_manager_ = std::move(kv_mgr_res.value());
    if (cfg.elastic_kv.enabled && kv_cfg.has_full_layers()) {
        auto ect_res = kv::ElasticKvController::create(
            cfg.elastic_kv,
            kv_cfg.total_full_blocks,
            n_full_kv_layers,
            sp.n_head_kv,
            sp.head_dim);
        if (!ect_res.ok()) {
            return ect_res.status();
        }
        elastic_kv_ctrl_ = std::move(ect_res.value());
    } else {
        elastic_kv_ctrl_ = kv::ElasticKvController{};
    }
    prefix_tree_.attach_kv_manager(&kv_manager_);
    if (elastic_kv_ctrl_.enabled()) {
        kv_manager_.set_full_block_evict_callback([this](int32_t bid) {
            prefix_tree_.on_block_evicted(bid);
            elastic_kv_ctrl_.on_near_block_reset(bid);
        });
    }

    // Record drafter tap layers
    tap_layer_to_slot_.clear();
    for (uint32_t idx = 0u; idx < static_cast<uint32_t>(cfg.tap_layers.size()); ++idx) {
        tap_layer_to_slot_[cfg.tap_layers[idx]] = idx;
    }

    // Verify required global tensors exist
    const auto* embd_info = gguf.find_tensor("token_embd.weight");
    if (embd_info == nullptr) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "missing token_embd.weight");
    }
    const auto* lm_info = gguf.find_tensor("output.weight");
    if (lm_info == nullptr) {
        lm_info = embd_info; // Tied embeddings fallback
    }

    // 7. Compute exact per-rank VramZoneBudget and construct each rank's VramArena
    for (auto& rs : ranks_) {
        release_staging_lease(rs);
    }
    ranks_.clear();
    ranks_.resize(world_size);

    for (uint32_t r = 0u; r < world_size; ++r) {
        auto& rs       = ranks_[r];
        rs.rank        = r;
        rs.device_id   = cfg.world.ranks[r].device_id;
        rs.kv_assign   = kv_map.ranks[r];
        rs.ffn_shard   = ffn_shards[r];
        rs.vocab_shard = vocab_shards[r];
        rs.graph_cache = runtime::GraphCache(cfg.enable_graphs);
        rs.layers.resize(sp.n_layers);
        rs.layer_is_overflow_ffn.assign(sp.n_layers, 0u);
        rs.layer_to_overflow_idx.assign(sp.n_layers, -1);
        rs.overflow_ffn_meta.clear();
        rs.max_overflow_ffn_layer_bytes = 0u;

        const uint32_t q_dim_local   = rs.kv_assign.q_head_count * sp.head_dim;
        const uint32_t kv_dim_local  = rs.kv_assign.kv_head_count * sp.head_dim;
        const uint32_t ffn_local     = static_cast<uint32_t>(rs.ffn_shard.count());
        const uint32_t vocab_local   = static_cast<uint32_t>(rs.vocab_shard.count());

        // StaticWeights exact sum (excludes --host-embed token_embd and overflow FFN layers!)
        uint64_t static_b         = 65536ull;
        uint64_t host_ffn_total_b = 0ull;
        const auto embd_q = kernels::quant_id_from_gguf(embd_info->quant_type);
        const auto lm_q   = kernels::quant_id_from_gguf(lm_info->quant_type);
        if (!cfg.host_embed) {
            static_b += align_up_256(kernels::repacked_matrix_bytes(embd_q, sp.vocab_size, sp.hidden_size));
        }
        static_b += align_up_256(static_cast<uint64_t>(sp.hidden_size) * sizeof(float)); // output_norm
        if (gguf.find_tensor("rope_freqs.weight") != nullptr) {
            static_b += align_up_256(static_cast<uint64_t>(sp.rope_dim / 2u) * sizeof(float));
        }
        if (loaded_adapter.valid()) {
            static_b += align_up_256(loaded_adapter.required_vram_bytes()) +
                        static_cast<uint64_t>(loaded_adapter.spec().iters.size()) * 2048ull;
        }
        if (vocab_local > 0u) {
            static_b += align_up_256(kernels::repacked_matrix_bytes(lm_q, vocab_local, sp.hidden_size));
        }

        size_t max_gemm_scratch = 0u;
        size_t max_fa2_scratch  = 0u;
        if (vocab_local > 0u) {
            // In compact_dense_scratch, LM head never runs with T > max_lm_tokens_ and large vocabs
            // (>= 8192) clamp split_k_override to 0 (avoids 49.3 MiB of dead split-K scratch!).
            const bool clamp_lm_sk = compact_dense_scratch && (vocab_local >= 8192u);
            for (uint32_t t_chk : {1u, 16u, max_lm_tokens_, compact_dense_scratch ? max_lm_tokens_ : max_batch_tokens_}) {
                for (uint32_t sk_chk : {0u, clamp_lm_sk ? 0u : 4u}) {
                    max_gemm_scratch = std::max(
                        max_gemm_scratch,
                        kernels::gemm_required_scratch_bytes(vocab_local, sp.hidden_size, t_chk, sk_chk));
                }
            }
        }

        for (uint32_t l = 0u; l < sp.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            // 4 FP32 hidden norms + 2 FP32 head norms + optional Q/K/V biases
            static_b += 4ull * align_up_256(static_cast<uint64_t>(sp.hidden_size) * sizeof(float));
            static_b += 2ull * align_up_256(static_cast<uint64_t>(sp.head_dim) * sizeof(float));
            if (gguf.find_tensor(p + "attn_q.bias") != nullptr && q_dim_local > 0u) {
                static_b += align_up_256(static_cast<uint64_t>(q_dim_local) * sizeof(float));
            }
            if (gguf.find_tensor(p + "attn_k.bias") != nullptr && kv_dim_local > 0u) {
                static_b += align_up_256(static_cast<uint64_t>(kv_dim_local) * sizeof(float));
            }
            if (gguf.find_tensor(p + "attn_v.bias") != nullptr && kv_dim_local > 0u) {
                static_b += align_up_256(static_cast<uint64_t>(kv_dim_local) * sizeof(float));
            }

            auto add_row_mat = [&](const std::string& name, uint32_t rows_l, uint32_t cols_l, uint64_t& dst_sum) -> core::Status {
                const auto* ti = gguf.find_tensor(name);
                if (ti == nullptr) {
                    return core::Status::Error(core::ErrorCode::CorruptFormat, "missing tensor: " + name);
                }
                const auto q = kernels::quant_id_from_gguf(ti->quant_type);
                if (!kernels::is_implemented_quant(q)) {
                    return core::Status::Error(core::ErrorCode::UnsupportedFormat, "unsupported quant on " + name);
                }
                if (rows_l > 0u) {
                    dst_sum += align_up_256(kernels::repacked_matrix_bytes(q, rows_l, cols_l));
                }
                return core::Status::Ok();
            };

            if (auto st = add_row_mat(p + "attn_q.weight", q_dim_local, sp.hidden_size, static_b); !st.ok()) return st;
            if (auto st = add_row_mat(p + "attn_k.weight", kv_dim_local, sp.hidden_size, static_b); !st.ok()) return st;
            if (auto st = add_row_mat(p + "attn_v.weight", kv_dim_local, sp.hidden_size, static_b); !st.ok()) return st;
            bool has_gate = false;
            if (const auto* gi = gguf.find_tensor(p + "attn_gate.weight")) {
                has_gate = true;
                const auto gq = kernels::quant_id_from_gguf(gi->quant_type);
                if (q_dim_local > 0u) {
                    static_b += align_up_256(kernels::repacked_matrix_bytes(gq, q_dim_local, sp.hidden_size));
                }
            }
            if (const auto* oi = gguf.find_tensor(p + "attn_output.weight")) {
                if (q_dim_local > 0u) {
                    const auto oq = effective_col_slice_quant(
                        kernels::quant_id_from_gguf(oi->quant_type),
                        rs.kv_assign.q_head_start * sp.head_dim,
                        q_dim_local);
                    static_b += align_up_256(kernels::repacked_matrix_bytes(oq, sp.hidden_size, q_dim_local));
                }
            } else {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "missing " + p + "attn_output.weight");
            }

            const bool is_ov_ffn = (l < overflow_mask.size()) && overflow_mask[l] && (ffn_local > 0u);
            if (is_ov_ffn) {
                uint64_t gate_b = 0ull;
                uint64_t up_b   = 0ull;
                uint64_t down_b = 0ull;
                if (auto st = add_row_mat(p + "ffn_gate.weight", ffn_local, sp.hidden_size, gate_b); !st.ok()) return st;
                if (auto st = add_row_mat(p + "ffn_up.weight", ffn_local, sp.hidden_size, up_b); !st.ok()) return st;
                if (const auto* di = gguf.find_tensor(p + "ffn_down.weight")) {
                    const auto dq = effective_col_slice_quant(
                        kernels::quant_id_from_gguf(di->quant_type),
                        static_cast<uint32_t>(rs.ffn_shard.start),
                        ffn_local);
                    down_b = align_up_256(kernels::repacked_matrix_bytes(dq, sp.hidden_size, ffn_local));
                } else {
                    return core::Status::Error(core::ErrorCode::CorruptFormat, "missing " + p + "ffn_down.weight");
                }
                OverflowFfnMeta meta{};
                meta.layer_idx    = l;
                meta.host_offset  = host_ffn_total_b;
                meta.gate_rel_off = 0ull;
                meta.up_rel_off   = gate_b;
                meta.down_rel_off = gate_b + up_b;
                meta.total_bytes  = align_up_256(gate_b + up_b + down_b);
                host_ffn_total_b += meta.total_bytes;
                rs.max_overflow_ffn_layer_bytes = std::max(rs.max_overflow_ffn_layer_bytes, meta.total_bytes);
                rs.layer_is_overflow_ffn[l]     = 1u;
                rs.layer_to_overflow_idx[l]     = static_cast<int32_t>(rs.overflow_ffn_meta.size());
                rs.overflow_ffn_meta.push_back(meta);
            } else {
                if (auto st = add_row_mat(p + "ffn_gate.weight", ffn_local, sp.hidden_size, static_b); !st.ok()) return st;
                if (auto st = add_row_mat(p + "ffn_up.weight", ffn_local, sp.hidden_size, static_b); !st.ok()) return st;
                if (const auto* di = gguf.find_tensor(p + "ffn_down.weight")) {
                    if (ffn_local > 0u) {
                        const auto dq = effective_col_slice_quant(
                            kernels::quant_id_from_gguf(di->quant_type),
                            static_cast<uint32_t>(rs.ffn_shard.start),
                            ffn_local);
                        static_b += align_up_256(kernels::repacked_matrix_bytes(dq, sp.hidden_size, ffn_local));
                    }
                } else {
                    return core::Status::Error(core::ErrorCode::CorruptFormat, "missing " + p + "ffn_down.weight");
                }
            }

            for (uint32_t t_chk : {1u, 16u, max_lm_tokens_, compact_dense_scratch ? max_lm_tokens_ : max_batch_tokens_}) {
                for (uint32_t sk_chk : {0u, 4u}) {
                    if (q_dim_local > 0u) {
                        max_gemm_scratch = std::max(
                            max_gemm_scratch,
                            kernels::gemm_qkvg_required_scratch_bytes(
                                q_dim_local, kv_dim_local, kv_dim_local,
                                has_gate ? q_dim_local : 0u, sp.hidden_size, t_chk, sk_chk));
                        if (kv_dim_local > 0u) {
                            max_gemm_scratch = std::max(
                                max_gemm_scratch,
                                kernels::gemm_required_scratch_bytes(kv_dim_local, sp.hidden_size, t_chk, sk_chk));
                        }
                        max_gemm_scratch = std::max(
                            max_gemm_scratch,
                            kernels::gemm_required_scratch_bytes(sp.hidden_size, q_dim_local, t_chk, sk_chk));
                    }
                    if (ffn_local > 0u) {
                        max_gemm_scratch = std::max(
                            max_gemm_scratch,
                            kernels::gemm_swiglu_required_scratch_bytes(ffn_local, sp.hidden_size, t_chk, sk_chk));
                        max_gemm_scratch = std::max(
                            max_gemm_scratch,
                            kernels::gemm_required_scratch_bytes(sp.hidden_size, ffn_local, t_chk, sk_chk));
                    }
                }
            }
            if (rs.kv_assign.q_head_count > 0u) {
                for (uint32_t t_chk = 1u; t_chk <= max_lm_tokens_; ++t_chk) {
                    const bool     is_swa = sp.sliding_window_pattern[l];
                    const uint32_t hint   = is_swa
                                                ? std::min(sp.max_ctx, sp.swa_window)
                                                : sp.max_ctx;
                    if (t_chk <= 16u) {
                        max_fa2_scratch = std::max(
                            max_fa2_scratch,
                            kernels::paged_attention_required_scratch_bytes(
                                t_chk, rs.kv_assign.q_head_count, sp.head_dim, hint, 0u));
                        if (t_chk >= 8u) {
                            const uint32_t bkt2_sp = select_wmma_fa2_splits_for_bucket(
                                t_chk, rs.kv_assign.q_head_count, sp.head_dim, 2u, sp.max_ctx, is_swa, sp.swa_window, rs.device_id);
                            max_fa2_scratch = std::max(
                                max_fa2_scratch,
                                kernels::paged_attention_required_scratch_bytes(
                                    t_chk, rs.kv_assign.q_head_count, sp.head_dim, hint, bkt2_sp));
                        }
                    }
                    max_fa2_scratch = std::max(
                        max_fa2_scratch,
                        kernels::paged_attention_batched_required_scratch_bytes(
                            t_chk, rs.kv_assign.q_head_count, sp.head_dim, hint, 0u));
                    if (elastic_kv_ctrl_.enabled() && !is_swa) {
                        if (t_chk <= 16u) {
                            max_fa2_scratch = std::max(
                                max_fa2_scratch,
                                kv::elastic_kv_attention_required_scratch_bytes(
                                    t_chk, rs.kv_assign.q_head_count, sp.head_dim, hint, 0u));
                        }
                        max_fa2_scratch = std::max(
                            max_fa2_scratch,
                            kv::elastic_kv_attention_batched_required_scratch_bytes(
                                t_chk, rs.kv_assign.q_head_count, sp.head_dim, hint, 0u));
                    }
                }
                const uint32_t wgp_cnt = kernels::query_paged_attention_device_wgp_count(rs.device_id);
                const bool     is_swa  = sp.sliding_window_pattern[l];
                const uint32_t hint    = is_swa ? std::min(sp.max_ctx, sp.swa_window) : sp.max_ctx;
                for (const uint32_t t_warm : {32u, 64u, 96u, 128u}) {
                    if (t_warm <= max_batch_tokens_) {
                        max_fa2_scratch = std::max(
                            max_fa2_scratch,
                            kernels::paged_attention_required_scratch_bytes(
                                t_warm, rs.kv_assign.q_head_count, sp.head_dim, hint, 0u, wgp_cnt));
                    }
                }
            }
        }

        // Per-rank KV pool config (uses local KV head count!)
        kv::PagedKvConfig rank_kv_cfg = kv_cfg;
        rank_kv_cfg.n_head_kv = std::max<uint32_t>(1u, rs.kv_assign.kv_head_count);
        const uint64_t batch_bt_b =
            (max_parallel_slots_ > 1u)
                ? (align_up_256(static_cast<uint64_t>(max_parallel_slots_) * max_full_blocks_seq_ * sizeof(int32_t)) +
                   align_up_256(static_cast<uint64_t>(max_parallel_slots_) * std::max<uint32_t>(1u, swa_ring) * sizeof(int32_t)))
                : 0ull;
        const uint64_t kv_tables_b =
            align_up_256(static_cast<uint64_t>(max_full_blocks_seq_) * sizeof(int32_t)) +
            align_up_256(static_cast<uint64_t>(std::max<uint32_t>(1u, swa_ring)) * sizeof(int32_t)) +
            align_up_256(static_cast<uint64_t>(max_batch_tokens_) * sizeof(int32_t)) +
            batch_bt_b;
        const uint64_t state_kv_b   = rank_kv_cfg.total_vram_pool_bytes() + kv_tables_b + 65536ull;
        const uint64_t host_kv_b    = rank_kv_cfg.total_host_mapped_pool_bytes() +
                                      ((cfg.kv_backing == KvBackingMode::HostMappedSparse) ? 65536ull : 0ull);

        const size_t vtopk_scratch = (vocab_local > 0u)
                                         ? kernels::vtopk_local_required_scratch_bytes(max_lm_tokens_, vocab_local)
                                         : 0u;
        rs.gemm_scratch_b  = std::max<size_t>(max_gemm_scratch, 256u);
        rs.fa2_scratch_b   = std::max<size_t>(max_fa2_scratch, 256u);
        rs.vtopk_scratch_b = std::max<size_t>(vtopk_scratch, 256u);

        rs.compact_dense_scratch = compact_dense_scratch;
        const uint32_t act_tokens     = compact_dense_scratch ? max_lm_tokens_ : max_batch_tokens_;
        const uint32_t tap_cap_tokens = compact_dense_scratch ? max_lm_tokens_ : max_batch_tokens_;

        uint64_t scratch_b = 1024ull * 1024ull;
        scratch_b += align_up_256(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(float)); // residual
        if (needs_loop_entry_save) {
            scratch_b += align_up_256(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(float)); // loop_entry_f32
        }
        scratch_b += align_up_256(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(uint16_t)); // h_norm
        scratch_b += 3ull * align_up_256(static_cast<uint64_t>(act_tokens) * std::max<uint32_t>(1u, q_dim_local) * sizeof(uint16_t)); // q, gate, attn_out
        scratch_b += 2ull * align_up_256(static_cast<uint64_t>(act_tokens) * std::max<uint32_t>(1u, kv_dim_local) * sizeof(uint16_t)); // k, v
        scratch_b += align_up_256(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(float)); // sublayer_f32
        const uint64_t tp_q8_max_slab_b =
            (world_size == 2u)
                ? align_up_256(runtime::compute_tp_q8_slab_layout(
                      static_cast<uint64_t>(max_batch_tokens_) * sp.hidden_size).total_bytes)
                : 0ull;
        if (world_size == 2u) {
            scratch_b += align_up_256(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(float)); // sublayer_ffn
            scratch_b += tp_q8_max_slab_b; // local_q8_slab_dev
        }
        scratch_b += align_up_256(static_cast<uint64_t>(act_tokens) * std::max<uint32_t>(1u, ffn_local) * sizeof(uint16_t)); // ffn_hidden
        scratch_b += align_up_256(static_cast<uint64_t>(max_lm_tokens_) * std::max<uint32_t>(1u, vocab_local) * sizeof(float)); // logits
        scratch_b += align_up_256(rs.gemm_scratch_b);
        scratch_b += align_up_256(rs.fa2_scratch_b);
        scratch_b += align_up_256(rs.vtopk_scratch_b);
        if (compact_dense_scratch) {
            rs.prefill_slab_layout_ = runtime::compute_dense_prefill_slab_layout(
                max_batch_tokens_,
                sp.hidden_size,
                std::max<uint32_t>(1u, q_dim_local),
                std::max<uint32_t>(1u, kv_dim_local),
                std::max<uint32_t>(1u, ffn_local),
                needs_loop_entry_save);
            const uint64_t min_stage_b = (rs.max_overflow_ffn_layer_bytes > 0u)
                                             ? align_up_256(rs.max_overflow_ffn_layer_bytes)
                                             : 0ull;
            rs.prefill_slab_bytes_ = std::max<uint64_t>(rs.prefill_slab_layout_.total_bytes, min_stage_b);
            scratch_b += align_up_256(rs.prefill_slab_bytes_);
        }
        scratch_b += static_cast<uint64_t>(cfg.tap_layers.size()) *
                     align_up_256(static_cast<uint64_t>(tap_cap_tokens) * sp.hidden_size * sizeof(uint16_t));
        scratch_b += static_cast<uint64_t>(cfg.tap_layers.size()) *
                     align_up_256(static_cast<uint64_t>(max_lm_tokens_) * sp.hidden_size * sizeof(uint16_t));
        // Per-step metadata arrays inside ActivationScratch
        scratch_b += align_up_256(static_cast<uint64_t>(max_batch_tokens_) * sizeof(int32_t)); // active_tokens
        scratch_b += align_up_256(static_cast<uint64_t>(max_batch_tokens_) * sizeof(int32_t)); // positions
        scratch_b += align_up_256(16ull * sizeof(int32_t));                                    // tree_parent
        scratch_b += align_up_256(16ull * sizeof(uint32_t));                                   // tree_mask
        scratch_b += align_up_256(16ull * sizeof(float));                                      // draft_probs
        scratch_b += align_up_256(static_cast<uint64_t>(max_lm_tokens_) * std::max<uint32_t>(1u, grammar_mask_words_) * sizeof(uint32_t));
        scratch_b += align_up_256(static_cast<uint64_t>(std::max<uint32_t>(1u, sp.max_ctx)) * sizeof(int32_t));
        scratch_b += align_up_256(16ull * sizeof(int32_t)); // compact_slots_dev
        scratch_b += align_up_256(
            static_cast<uint64_t>(std::max<uint32_t>(1u, total_kv_slots)) *
            sizeof(kernels::KvCompactLayerDesc)); // compact_layers_dev
        scratch_b += align_up_256(
            static_cast<uint64_t>(runtime::kMaxParallelSlots) *
            sizeof(runtime::BatchSlotSampleMeta)); // batch_sample_meta_dev
        const uint32_t elastic_pairs_cap = elastic_kv_ctrl_.enabled()
                                               ? std::max<uint32_t>(1u, kv_cfg.total_full_blocks)
                                               : 0u;
        const uint64_t elastic_pairs_b   = elastic_kv_ctrl_.enabled()
                                               ? align_up_256(static_cast<uint64_t>(elastic_pairs_cap) *
                                                              sizeof(kv::ElasticBlockPair))
                                               : 0ull;
        if (elastic_pairs_b > 0ull) {
            scratch_b += elastic_pairs_b; // elastic_pairs_dev (0 B when disabled!)
        }

        const uint64_t rank_dyn_req =
            cfg.dynamic_pool_bytes + ((r == 0u) ? cfg.rank0_dynamic_pool_extra_bytes : 0ull);
        const uint64_t dyn_pool_bytes = std::max<uint64_t>(2ull * 1024ull * 1024ull, rank_dyn_req);
        runtime::VramBudgetRequest breq{};
        breq.static_weights_bytes     = static_b;
        breq.state_and_kv_bytes       = state_kv_b;
        breq.activation_scratch_bytes = scratch_b;
        breq.min_dynamic_pool_bytes   = dyn_pool_bytes;
        breq.vram_reserve_bytes       = 256ull * 1024ull;
        breq.total_vram_bytes         = static_b + state_kv_b + scratch_b + dyn_pool_bytes + breq.vram_reserve_bytes + 65536ull;
        breq.kv_backing_mode          = cfg.kv_backing;
        breq.host_sparse_kv_bytes     = host_kv_b;

        auto budget_res = runtime::VramZonePlanner::plan(breq);
        if (!budget_res.ok()) {
            return budget_res.status();
        }

        // ADR-0005 / H1 Hard Local-VRAM Pre-Allocation Guard:
        // Never allow silent Windows WDDM Shared-VRAM spillover (or partial multi-rank OOM).
        // On Windows, query real dedicated local free VRAM via DXGI/D3DKMT (probe_os_hardware),
        // NEVER trusting WDDM-virtualized hipMemGetInfo!
        {
            const uint64_t tp_inbox_single_b = std::max<uint64_t>(
                static_cast<uint64_t>(max_batch_tokens_) * sp.hidden_size * sizeof(float),
                tp_q8_max_slab_b);
            const uint64_t tp_inbox_b =
                (world_size == 2u)
                    ? (2ull * tp_inbox_single_b + 256ull)
                    : 0ull;
            const uint64_t per_rank_need_b = breq.total_vram_bytes + tp_inbox_b;
            const uint64_t same_dev_mult =
                cfg.world.same_gpu_virtual ? static_cast<uint64_t>(world_size) : 1ull;
            // Only evaluate the full virtual-world sum once on rank 0 (or each distinct physical rank)
            const uint64_t check_need_b = (r == 0u || !cfg.world.same_gpu_virtual)
                                              ? (per_rank_need_b * same_dev_mult)
                                              : 0ull;
            if (check_need_b > 0ull) {
                uint64_t local_free_b   = 0ull;
                uint64_t local_budget_b = 0ull;
#if defined(_WIN32)
                core::RealEnvProvider env;
                auto hw_probe_res = core::probe_os_hardware(env);
                if (hw_probe_res.ok() && !hw_probe_res.value().gpus.empty()) {
                    std::string rank_bdf = cfg.world.ranks[r].pci_bus_id;
                    if (rank_bdf.empty()) {
                        char bdf_buf[64]{};
                        if (hipDeviceGetPCIBusId(bdf_buf, static_cast<int>(sizeof(bdf_buf)), rs.device_id) == hipSuccess) {
                            rank_bdf = bdf_buf;
                        }
                    }
                    auto ieq = [](std::string_view a, std::string_view b) noexcept {
                        if (a.size() != b.size()) return false;
                        for (size_t i = 0; i < a.size(); ++i) {
                            const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] + 32) : a[i];
                            const char cb = (b[i] >= 'A' && b[i] <= 'Z') ? static_cast<char>(b[i] + 32) : b[i];
                            if (ca != cb) return false;
                        }
                        return true;
                    };
                    const core::GpuDeviceInfo* matched = nullptr;
                    if (!rank_bdf.empty()) {
                        for (const auto& pg : hw_probe_res.value().gpus) {
                            if (!pg.pci_bus_id.empty() && ieq(pg.pci_bus_id, rank_bdf)) {
                                matched = &pg;
                                break;
                            }
                        }
                    }
                    if (matched == nullptr) {
                        for (const auto& pg : hw_probe_res.value().gpus) {
                            if (pg.is_discrete || pg.is_unified) {
                                matched = &pg;
                                break;
                            }
                        }
                    }
                    if (matched != nullptr && matched->vram_total_mib > 0u) {
                        const uint64_t safety_mib = (matched->vram_free_mib > 128u) ? 128u : 0u;
                        local_free_b   = (matched->vram_free_mib - safety_mib) * 1024ull * 1024ull;
                        local_budget_b = matched->vram_budget_mib * 1024ull * 1024ull;
                    }
                }
#else
                auto dg_chk = runtime::HipDeviceGuard::make(rs.device_id);
                if (dg_chk.ok()) {
                    size_t free_b = 0u, total_b = 0u;
                    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0u) {
                        const uint64_t safety_b = (free_b > (64ull << 20u)) ? (64ull << 20u) : 0ull;
                        local_free_b = static_cast<uint64_t>(free_b) - safety_b;
                    }
                }
#endif
                if (local_free_b > 0ull && check_need_b > local_free_b) {
                    const auto&    zb       = budget_res.value();
                    const uint64_t need_mib = (check_need_b + (1ull << 20u) - 1ull) >> 20u;
                    const uint64_t free_mib = local_free_b >> 20u;
                    const uint64_t w_mib    = (zb.static_weights_bytes + (1ull << 20u) - 1ull) >> 20u;
                    const uint64_t kv_mib   = (zb.state_and_kv_bytes + (1ull << 20u) - 1ull) >> 20u;
                    const uint64_t sc_mib   = (zb.activation_scratch_bytes + (1ull << 20u) - 1ull) >> 20u;
                    const uint64_t dyn_mib  = (zb.dynamic_pool_bytes + (1ull << 20u) - 1ull) >> 20u;
                    const std::string gpu_name =
                        (r < cfg.world.ranks.size() && !cfg.world.ranks[r].name.empty())
                            ? cfg.world.ranks[r].name
                            : std::string("AMD GPU");
                    const std::string ctx =
                        "GPU " + std::to_string(rs.device_id) + " (" + gpu_name + ") required=" +
                        std::to_string(need_mib) + " MiB budget=" + std::to_string(free_mib) +
                        " MiB (Weights=" + std::to_string(w_mib) + " + KV=" + std::to_string(kv_mib) +
                        " + Scratch=" + std::to_string(sc_mib) + " + Draft+Vision=" + std::to_string(dyn_mib) +
                        " MiB)";
                    const std::string fix =
                        "Enable --dense-host-stream, increase --overflow-ffn-layers, lower --ctx-size, "
                        "use -ctk q8 -ctv q4, disable -md, or pick a smaller quant.";
                    (void)core::log_diag_error(
                        "engine",
                        "vram",
                        "Local VRAM guard blocked WDDM Shared spill",
                        ctx,
                        fix);
                    return core::Status::Error(
                        core::ErrorCode::OutOfMemory,
                        "Local VRAM guard: " + ctx + " (refusing to spill into WDDM Shared system memory); Fix: " + fix);
                }
                if (local_budget_b > 0ull && check_need_b > local_budget_b) {
                    const uint64_t need_mib = (check_need_b + (1ull << 20u) - 1ull) >> 20u;
                    const uint64_t bud_mib  = local_budget_b >> 20u;
                    (void)core::log_diag_warn(
                        "engine",
                        "vram",
                        "Allocation exceeds conservative WDDM local budget but fits physical dedicated VRAM",
                        "GPU " + std::to_string(rs.device_id) + " required=" + std::to_string(need_mib) +
                            " MiB wddm_budget=" + std::to_string(bud_mib) +
                            " MiB dedicated_free=" + std::to_string(local_free_b >> 20u) + " MiB",
                        "If Windows compositor competes for VRAM, lower --ctx-size or enable --dense-host-stream.");
                }
            }
        }

        auto arena_res = runtime::VramArena::create(rs.device_id, budget_res.value());
        if (!arena_res.ok()) {
            return arena_res.status();
        }
        rs.arena = std::move(arena_res.value());

        // Allocate KV pools & fixed-address block tables in StateAndKv
        auto kv_bufs_res = kv::KvPoolBuffers::allocate(
            rank_kv_cfg, max_full_blocks_seq_, max_batch_tokens_, rs.arena, max_parallel_slots_);
        if (!kv_bufs_res.ok()) {
            return kv_bufs_res.status();
        }
        rs.kv_pools = std::move(kv_bufs_res.value());

        // Reserve fixed-address decode/prefill activation buffers and lock decode scratch
        auto alloc_s = [&](uint64_t bytes) -> core::Result<void*> {
            auto sl = rs.arena.reserve_decode_scratch(std::max<uint64_t>(bytes, 256ull));
            if (!sl.ok()) return sl.status();
            return sl.value().ptr;
        };

        auto p_res   = alloc_s(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(float));
        auto p_lent  = needs_loop_entry_save
                           ? alloc_s(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(float))
                           : core::Result<void*>(static_cast<void*>(nullptr));
        auto p_hn    = alloc_s(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(uint16_t));
        auto p_q     = alloc_s(static_cast<uint64_t>(act_tokens) * std::max<uint32_t>(1u, q_dim_local) * sizeof(uint16_t));
        auto p_k     = alloc_s(static_cast<uint64_t>(act_tokens) * std::max<uint32_t>(1u, kv_dim_local) * sizeof(uint16_t));
        auto p_v     = alloc_s(static_cast<uint64_t>(act_tokens) * std::max<uint32_t>(1u, kv_dim_local) * sizeof(uint16_t));
        auto p_g     = alloc_s(static_cast<uint64_t>(act_tokens) * std::max<uint32_t>(1u, q_dim_local) * sizeof(uint16_t));
        auto p_ao    = alloc_s(static_cast<uint64_t>(act_tokens) * std::max<uint32_t>(1u, q_dim_local) * sizeof(uint16_t));
        auto p_sub   = alloc_s(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(float));
        auto p_sub_f = (world_size == 2u)
                           ? alloc_s(static_cast<uint64_t>(act_tokens) * sp.hidden_size * sizeof(float))
                           : core::Result<void*>(static_cast<void*>(nullptr));
        auto p_lq8   = (world_size == 2u)
                           ? alloc_s(tp_q8_max_slab_b)
                           : core::Result<void*>(static_cast<void*>(nullptr));
        auto p_ffn   = alloc_s(static_cast<uint64_t>(act_tokens) * std::max<uint32_t>(1u, ffn_local) * sizeof(uint16_t));
        auto p_log   = alloc_s(static_cast<uint64_t>(max_lm_tokens_) * std::max<uint32_t>(1u, vocab_local) * sizeof(float));
        auto p_gs    = alloc_s(rs.gemm_scratch_b);
        auto p_fs    = alloc_s(rs.fa2_scratch_b);
        auto p_vs    = alloc_s(rs.vtopk_scratch_b);
        auto p_pslab = compact_dense_scratch
                           ? alloc_s(rs.prefill_slab_bytes_)
                           : core::Result<void*>(static_cast<void*>(nullptr));
        // Allocate verify metadata + active_tokens contiguously in ONE 256B-aligned slab so
        // speculative verify_tree uploads all 5 arrays in a SINGLE hipMemcpyAsync (instead of 5 blits!).
        auto p_vmeta = alloc_s(1024ull + static_cast<uint64_t>(max_batch_tokens_) * sizeof(int32_t));
        auto p_gm    = alloc_s(static_cast<uint64_t>(max_lm_tokens_) * std::max<uint32_t>(1u, grammar_mask_words_) * sizeof(uint32_t));
        auto p_hist  = alloc_s(static_cast<uint64_t>(std::max<uint32_t>(1u, sp.max_ctx)) * sizeof(int32_t));
        auto p_cs    = alloc_s(16ull * sizeof(int32_t));
        auto p_cl    = alloc_s(
            static_cast<uint64_t>(std::max<size_t>(1u, rs.kv_pools.num_layers())) *
            sizeof(kernels::KvCompactLayerDesc));
        auto p_bsm   = alloc_s(
            static_cast<uint64_t>(runtime::kMaxParallelSlots) * sizeof(runtime::BatchSlotSampleMeta));
        auto p_ep    = elastic_kv_ctrl_.enabled()
                           ? alloc_s(elastic_pairs_b)
                           : core::Result<void*>(static_cast<void*>(nullptr));

        if (!p_res.ok() || !p_lent.ok() || !p_hn.ok() || !p_q.ok() || !p_k.ok() || !p_v.ok() || !p_g.ok() ||
            !p_ao.ok() || !p_sub.ok() || !p_sub_f.ok() || !p_lq8.ok() || !p_ffn.ok() || !p_log.ok() || !p_gs.ok() || !p_fs.ok() ||
            !p_vs.ok() || !p_pslab.ok() || !p_vmeta.ok() ||
            !p_gm.ok() || !p_hist.ok() || !p_cs.ok() || !p_cl.ok() || !p_bsm.ok() || !p_ep.ok()) {
            return core::Status::Error(core::ErrorCode::OutOfMemory, "failed to reserve ActivationScratch buffers");
        }

        rs.residual_f32        = static_cast<float*>(p_res.value());
        rs.loop_entry_f32      = static_cast<float*>(p_lent.value());
        rs.h_norm_f16          = p_hn.value();
        rs.q_f16               = p_q.value();
        rs.k_f16               = p_k.value();
        rs.v_f16               = p_v.value();
        rs.gate_f16            = p_g.value();
        rs.attn_out_f16        = p_ao.value();
        rs.sublayer_f32        = static_cast<float*>(p_sub.value());
        rs.sublayer_ffn_f32    = (world_size == 2u) ? static_cast<float*>(p_sub_f.value()) : rs.sublayer_f32;
        rs.local_q8_slab_dev   = (world_size == 2u) ? p_lq8.value() : nullptr;
        if (world_size == 2u) {
            const size_t inbox_bytes = static_cast<size_t>(std::max<uint64_t>(
                static_cast<uint64_t>(max_batch_tokens_) * sp.hidden_size * sizeof(float),
                tp_q8_max_slab_b));
            auto in_a_buf = runtime::HipDeviceBuffer::allocate(inbox_bytes, rs.device_id, /*uncached=*/true);
            auto in_f_buf = runtime::HipDeviceBuffer::allocate(inbox_bytes, rs.device_id, /*uncached=*/true);
            auto sig_buf  = runtime::HipDeviceBuffer::allocate(256u, rs.device_id, /*uncached=*/true);
            if (!in_a_buf.ok()) return in_a_buf.status();
            if (!in_f_buf.ok()) return in_f_buf.status();
            if (!sig_buf.ok())  return sig_buf.status();
            rs.peer_inbox_attn_buf = std::move(in_a_buf.value());
            rs.peer_inbox_ffn_buf  = std::move(in_f_buf.value());
            rs.peer_signal_buf     = std::move(sig_buf.value());
            rs.peer_inbox_attn_f32   = rs.peer_inbox_attn_buf.as<float>();
            rs.peer_inbox_ffn_f32    = rs.peer_inbox_ffn_buf.as<float>();
            rs.peer_signal_dev       = rs.peer_signal_buf.as<uint64_t>();
            rs.push_done_counter_dev = reinterpret_cast<uint32_t*>(rs.peer_signal_buf.as<uint8_t>() + 64u);
            auto dg = runtime::HipDeviceGuard::make(rs.device_id);
            if (!dg.ok()) return dg.status();
            hipError_t merr = hipMemset(rs.peer_signal_dev, 0, 256u);
            if (merr != hipSuccess) {
                return runtime::hip_error_status(merr, "MuseGlimmerRunner: hipMemset(peer_signal_dev)", rs.device_id);
            }
        }
        rs.ffn_hidden_f16     = p_ffn.value();
        rs.logits_f32         = static_cast<float*>(p_log.value());
        rs.gemm_scratch       = p_gs.value();
        rs.prefill_slab_dev_  = p_pslab.value();
        {
            // Zero-extra-VRAM dead-liveness scratch aliasing for RDNA 4 native FP8 prefill:
            //   - p_q..p_ao are strictly contiguous and 100% dead during FFN (SwiGLU + W_down).
            //   - p_ffn is 100% dead during Attention (QKVG + W_o).
            const size_t ao_b =
                static_cast<size_t>(act_tokens) * std::max<uint32_t>(1u, q_dim_local) * sizeof(uint16_t);
            const auto* q_byte  = static_cast<const uint8_t*>(rs.q_f16);
            const auto* ao_byte = static_cast<const uint8_t*>(rs.attn_out_f16);
            rs.attn_dead_slab_b = (ao_byte >= q_byte) ? (static_cast<size_t>(ao_byte - q_byte) + ao_b) : 0u;
            rs.ffn_dead_slab_b  =
                static_cast<size_t>(act_tokens) * std::max<uint32_t>(1u, ffn_local) * sizeof(uint16_t);
        }
        rs.fa2_scratch        = p_fs.value();
        rs.vtopk_scratch      = p_vs.value();
        auto* vmeta_base      = static_cast<uint8_t*>(p_vmeta.value());
        rs.positions_dev      = reinterpret_cast<int32_t*>(vmeta_base + 0u);
        rs.tree_parent_dev    = reinterpret_cast<int32_t*>(vmeta_base + 256u);
        rs.tree_mask_dev      = reinterpret_cast<uint32_t*>(vmeta_base + 512u);
        rs.draft_probs_dev    = reinterpret_cast<float*>(vmeta_base + 768u);
        rs.active_tokens_dev  = reinterpret_cast<int32_t*>(vmeta_base + 1024u);
        rs.grammar_mask_dev   = static_cast<uint32_t*>(p_gm.value());
        rs.history_tokens_dev = static_cast<int32_t*>(p_hist.value());
        rs.compact_slots_dev     = static_cast<int32_t*>(p_cs.value());
        rs.compact_layers_dev    = static_cast<kernels::KvCompactLayerDesc*>(p_cl.value());
        rs.batch_sample_meta_dev = static_cast<runtime::BatchSlotSampleMeta*>(p_bsm.value());
        rs.elastic_pairs_dev      = static_cast<kv::ElasticBlockPair*>(p_ep.value());
        rs.elastic_pairs_capacity = elastic_pairs_cap;
        if (rs.kv_pools.num_layers() > 0u) {
            std::vector<kernels::KvCompactLayerDesc> layer_descs(rs.kv_pools.num_layers());
            const uint32_t swa_ring = kv_manager_.config().swa_ring_blocks();
            for (uint32_t l = 0u; l < rs.kv_pools.num_layers(); ++l) {
                const auto& kvp = rs.kv_pools.layer(l);
                layer_descs[l].k_pool          = kvp.k_pool_dev;
                layer_descs[l].v_pool          = kvp.v_pool_dev;
                layer_descs[l].block_table_dev = kvp.is_swa ? rs.kv_pools.swa_block_table_dev()
                                                            : rs.kv_pools.full_block_table_dev();
                layer_descs[l].swa_ring_blocks = kvp.is_swa ? swa_ring : 0u;
                layer_descs[l].reserved        = 0u;
            }
            auto dg = runtime::HipDeviceGuard::make(rs.device_id);
            if (!dg.ok()) return dg.status();
            hipError_t cerr = hipMemcpy(
                rs.compact_layers_dev,
                layer_descs.data(),
                layer_descs.size() * sizeof(kernels::KvCompactLayerDesc),
                hipMemcpyHostToDevice);
            if (cerr != hipSuccess) {
                return runtime::hip_error_status(cerr, "MuseGlimmerRunner: hipMemcpy(kv_compact_descs)", rs.device_id);
            }
        }

        rs.tap_bufs_f16.reserve(cfg.tap_layers.size());
        for (size_t ti = 0; ti < cfg.tap_layers.size(); ++ti) {
            auto pt = alloc_s(static_cast<uint64_t>(tap_cap_tokens) * sp.hidden_size * sizeof(uint16_t));
            if (!pt.ok()) return pt.status();
            rs.tap_bufs_f16.push_back(pt.value());
        }
        if (compact_dense_scratch && !cfg.tap_layers.empty()) {
            const uint64_t per_tap_b = align_up_256(
                static_cast<uint64_t>(max_batch_tokens_) * sp.hidden_size * sizeof(uint16_t));
            const uint64_t total_tap_pin_b = per_tap_b * static_cast<uint64_t>(cfg.tap_layers.size());
            auto tap_pin = runtime::HipPinnedBuffer::allocate(
                static_cast<size_t>(total_tap_pin_b), runtime::kDefaultPinnedMallocFlags);
            if (!tap_pin.ok()) {
                return tap_pin.status();
            }
            rs.prefill_tap_pinned_ = std::move(tap_pin.value());
            rs.prefill_tap_bufs_f16.reserve(cfg.tap_layers.size());
            for (size_t ti = 0; ti < cfg.tap_layers.size(); ++ti) {
                rs.prefill_tap_bufs_f16.push_back(
                    rs.prefill_tap_pinned_.device_as<uint8_t>() + ti * per_tap_b);
            }
        }
        rs.header_tap_bufs_f16.reserve(cfg.tap_layers.size());
        for (size_t ti = 0; ti < cfg.tap_layers.size(); ++ti) {
            auto pt = alloc_s(static_cast<uint64_t>(max_lm_tokens_) * sp.hidden_size * sizeof(uint16_t));
            if (!pt.ok()) return pt.status();
            rs.header_tap_bufs_f16.push_back(pt.value());
        }
        rs.arena.lock_decode_scratch();

        auto sp_buf = runtime::StepParamsBuffer::create(rs.device_id, true);
        if (!sp_buf.ok()) return sp_buf.status();
        rs.step_params = std::move(sp_buf.value());

        auto bsp_buf = runtime::BatchStepParamsBuffer::create(rs.device_id, true);
        if (!bsp_buf.ok()) return bsp_buf.status();
        rs.batch_step_params = std::move(bsp_buf.value());

        // Single pinned staging buffer for per-step metadata copies
        const size_t meta_bytes =
            static_cast<size_t>(max_batch_tokens_) * sizeof(int32_t) * 2u +
            16u * (sizeof(int32_t) + sizeof(uint32_t) + sizeof(float)) +
            static_cast<size_t>(max_lm_tokens_) * static_cast<size_t>(std::max<uint32_t>(1u, grammar_mask_words_)) * sizeof(uint32_t) +
            static_cast<size_t>(std::max<uint32_t>(1u, sp.max_ctx)) * sizeof(int32_t) +
            static_cast<size_t>(runtime::kMaxParallelSlots) * sizeof(runtime::BatchSlotSampleMeta) + 4096u;
        auto meta_pin = runtime::HipPinnedBuffer::allocate(meta_bytes);
        if (!meta_pin.ok()) return meta_pin.status();
        rs.meta_pinned = std::move(meta_pin.value());

        auto cs_pin = runtime::HipPinnedBuffer::allocate(64u);
        if (!cs_pin.ok()) return cs_pin.status();
        rs.compact_slots_pinned = std::move(cs_pin.value());

        {
            const uint64_t k_blk_b = kernels::kv_block_bytes(kv_cfg.k_dtype, rs.kv_assign.kv_head_count, sp.head_dim);
            const uint64_t v_blk_b = kernels::kv_block_bytes(kv_cfg.v_dtype, rs.kv_assign.kv_head_count, sp.head_dim);
            const size_t   xfer_b  = static_cast<size_t>(
                std::max<uint64_t>(2ull * 1024ull * 1024ull, (k_blk_b + v_blk_b) * 16ull));
            auto xfer_pin = runtime::HipPinnedBuffer::allocate(xfer_b);
            if (!xfer_pin.ok()) return xfer_pin.status();
            rs.kv_xfer_pinned_ = std::move(xfer_pin.value());
        }

        auto vt_pin = runtime::HipPinnedBuffer::allocate(
            static_cast<size_t>(max_lm_tokens_) * sizeof(kernels::VTopKRow),
            runtime::kCoherentPinnedMallocFlags);
        if (!vt_pin.ok()) return vt_pin.status();
        rs.vtopk_local_pinned = std::move(vt_pin.value());
        {
            auto* rows = rs.vtopk_local_pinned.host_as<kernels::VTopKRow>();
            for (uint32_t ti = 0u; ti < max_lm_tokens_; ++ti) {
                rows[ti] = kernels::VTopKRow{};
            }
        }

        auto ev = runtime::HipEvent::create(rs.device_id, false);
        if (!ev.ok()) return ev.status();
        rs.vtopk_ready_event = std::move(ev.value());

        auto ev_a = runtime::HipEvent::create(rs.device_id, false);
        if (!ev_a.ok()) return ev_a.status();
        rs.tp_attn_ready_event = std::move(ev_a.value());

        auto ev_f = runtime::HipEvent::create(rs.device_id, false);
        if (!ev_f.ok()) return ev_f.status();
        rs.tp_ffn_ready_event = std::move(ev_f.value());

        auto ev_m = runtime::HipEvent::create(rs.device_id, false);
        if (!ev_m.ok()) return ev_m.status();
        rs.meta_upload_done_event = std::move(ev_m.value());
        rs.meta_upload_pending    = false;

        if (elastic_kv_ctrl_.enabled()) {
            auto ep_pin = runtime::HipPinnedBuffer::allocate(
                static_cast<size_t>(elastic_pairs_cap) * sizeof(kv::ElasticBlockPair));
            if (!ep_pin.ok()) return ep_pin.status();
            rs.elastic_pairs_pinned = std::move(ep_pin.value());

            auto ev_e = runtime::HipEvent::create(rs.device_id, false);
            if (!ev_e.ok()) return ev_e.status();
            rs.elastic_upload_done_event = std::move(ev_e.value());
            rs.elastic_upload_pending    = false;
        }

        // Allocate DENSE_HOST_STREAM pinned FFN storage + dedicated SDMA transfer stream & events
        if (host_ffn_total_b > 0ull) {
            auto ffn_pin = runtime::HipPinnedBuffer::allocate(
                static_cast<size_t>(host_ffn_total_b), runtime::kDefaultPinnedMallocFlags);
            if (!ffn_pin.ok()) {
                return ffn_pin.status();
            }
            rs.host_ffn_pinned_ = std::move(ffn_pin.value());
            rs.staging_slot_stride_ = align_up_256(rs.max_overflow_ffn_layer_bytes);

            auto dma_s = runtime::HipStream::create(rs.device_id, runtime::StreamKind::Transfer, true);
            if (!dma_s.ok()) {
                return dma_s.status();
            }
            rs.dma_stream_ = std::move(dma_s.value());
            for (size_t si = 0; si < 2u; ++si) {
                auto ed = runtime::HipEvent::create(rs.device_id, false);
                auto ec = runtime::HipEvent::create(rs.device_id, false);
                if (!ed.ok()) return ed.status();
                if (!ec.ok()) return ec.status();
                rs.dma_done_events_[si]     = std::move(ed.value());
                rs.compute_done_events_[si] = std::move(ec.value());
                rs.staging_slot_busy_[si]   = false;
            }
            rs.dma_timing_slots_ = std::make_unique<RankState::DmaTimingSlot[]>(RankState::kMaxDmaTimingSlots);
            rs.dma_timing_cursor_   = 0u;
            {
                auto dsync = runtime::HipPinnedBuffer::allocate(
                    sizeof(RankState::DenseStreamSync), runtime::kCoherentPinnedMallocFlags);
                if (!dsync.ok()) {
                    return dsync.status();
                }
                std::memset(dsync.value().host_ptr(), 0, sizeof(RankState::DenseStreamSync));
                rs.dense_sync_pinned_ = std::move(dsync.value());

                auto dflags = runtime::HipDeviceBuffer::allocate(
                    static_cast<size_t>(RankState::kMaxDenseSyncSlots) * sizeof(uint64_t),
                    rs.device_id,
                    /*uncached=*/true);
                if (!dflags.ok()) {
                    return dflags.status();
                }
                auto& init_stream = tp_world_.stream(rs.rank);
                if (auto zst = dflags.value().memset_async(0, dflags.value().size_bytes(), init_stream); !zst.ok()) {
                    return zst;
                }
                if (auto sst = init_stream.synchronize(); !sst.ok()) {
                    return sst;
                }
                rs.dma_done_dev_     = dflags.value().as<uint64_t>();
                rs.dma_done_dev_buf_ = std::move(dflags.value());
                rs.dense_sync_seq_       = 0u;
                rs.prefetched_dense_seq_ = 0u;
                rs.fc_staged_dense_seq_  = 0u;
                rs.fc_staged_dense_slot_ = 0u;
            }
            rs.staging_slots_       = 0u;
            rs.staging_base_cached_ = nullptr;
            rs.prefetched_first_ov_ = false;
        }
    }

    // 8. Allocate Rank-0 coherent mailbox & VTopK merge staging
    auto mb = runtime::CoherentMailboxBuffer::create();
    if (!mb.ok()) return mb.status();
    mailbox_ = std::move(mb.value());

    auto bmb = runtime::BatchDecodeMailboxBuffer::create();
    if (!bmb.ok()) return bmb.status();
    batch_mailbox_ = std::move(bmb.value());

    auto vt_merged = runtime::HipPinnedBuffer::allocate(
        static_cast<size_t>(max_lm_tokens_) * sizeof(kernels::VTopKRow),
        runtime::kCoherentPinnedMallocFlags);
    if (!vt_merged.ok()) return vt_merged.status();
    vtopk_merged_pinned_ = std::move(vt_merged.value());

    auto vt_ptrs = runtime::HipPinnedBuffer::allocate(
        std::max<size_t>(64u, static_cast<size_t>(world_size) * sizeof(const kernels::VTopKRow*)),
        runtime::kCoherentPinnedMallocFlags);
    if (!vt_ptrs.ok()) return vt_ptrs.status();
    vtopk_ptr_table_pinned_ = std::move(vt_ptrs.value());
    {
        auto** host_ptrs = vtopk_ptr_table_pinned_.host_as<const kernels::VTopKRow*>();
        for (uint32_t r = 0u; r < world_size; ++r) {
            host_ptrs[r] = ranks_[r].vtopk_local_pinned.device_as<const kernels::VTopKRow>();
        }
    }

    // 9. Streamed load-time weight repacking (one tensor at a time -> ZERO peak VRAM bloat!)
    std::vector<uint8_t> raw_buf;
    std::vector<uint8_t> slice_buf;
    std::vector<uint8_t> repack_buf;

    // 9a. token_embd.weight (VRAM replicated OR shared GPU-mapped pinned host RAM for --host-embed)
    if (auto st = read_tensor_bytes(gguf, io, *embd_info, raw_buf); !st.ok()) return st;
    if (cfg.host_embed) {
        const auto embd_q = kernels::quant_id_from_gguf(embd_info->quant_type);
        const uint64_t embd_out_bytes = kernels::repacked_matrix_bytes(embd_q, sp.vocab_size, sp.hidden_size);
        auto emb_pin = runtime::HipPinnedBuffer::allocate(
            static_cast<size_t>(embd_out_bytes), runtime::kDefaultPinnedMallocFlags);
        if (!emb_pin.ok()) {
            return emb_pin.status();
        }
        host_embd_pinned_ = std::move(emb_pin.value());
        auto wt = repack_row_sharded_to_host(
            *embd_info, raw_buf, 0u, sp.vocab_size, sp.hidden_size,
            host_embd_pinned_.host_as<uint8_t>(), host_embd_pinned_.device_ptr());
        if (!wt.ok()) {
            return wt.status();
        }
        for (uint32_t r = 0u; r < world_size; ++r) {
            ranks_[r].W_embd = wt.value();
        }
    } else {
        (void)host_embd_pinned_.free();
        for (uint32_t r = 0u; r < world_size; ++r) {
            auto wt = load_row_sharded_matrix(
                *embd_info, raw_buf, 0u, sp.vocab_size, sp.hidden_size,
                ranks_[r].arena, ranks_[r].device_id, repack_buf);
            if (!wt.ok()) return wt.status();
            ranks_[r].W_embd = wt.value();
        }
    }

    // 9b. output_norm.weight + optional rope_freqs.weight + split-row output.weight (LM head)
    for (uint32_t r = 0u; r < world_size; ++r) {
        auto on = load_norm_f32(gguf, io, "output_norm.weight", sp.hidden_size, true,
                                ranks_[r].arena, ranks_[r].device_id, raw_buf);
        if (!on.ok()) return on.status();
        ranks_[r].output_norm_w = on.value();

        auto rf = load_norm_f32(gguf, io, "rope_freqs.weight", sp.rope_dim / 2u, false,
                                ranks_[r].arena, ranks_[r].device_id, raw_buf);
        if (!rf.ok()) return rf.status();
        ranks_[r].rope_freqs_f32 = rf.value();
    }
    if (auto st = read_tensor_bytes(gguf, io, *lm_info, raw_buf); !st.ok()) return st;
    for (uint32_t r = 0u; r < world_size; ++r) {
        auto& rs = ranks_[r];
        auto wt = load_row_sharded_matrix(
            *lm_info, raw_buf,
            static_cast<uint32_t>(rs.vocab_shard.start),
            static_cast<uint32_t>(rs.vocab_shard.end),
            sp.hidden_size, rs.arena, rs.device_id, repack_buf);
        if (!wt.ok()) return wt.status();

        blocks::LmHeadConfig lcfg{};
        lcfg.rank                = r;
        lcfg.hidden_size         = sp.hidden_size;
        lcfg.vocab_local         = static_cast<uint32_t>(rs.vocab_shard.count());
        lcfg.vocab_offset        = static_cast<uint32_t>(rs.vocab_shard.start);
        lcfg.vocab_total         = sp.vocab_size;
        lcfg.rms_eps             = sp.rms_eps;
        lcfg.logit_scale         = sp.logit_scale;
        lcfg.final_logit_softcap = sp.final_logit_softcap;
        lcfg.topk_k              = std::min<uint32_t>(kernels::kVTopKMaxK, std::max<uint32_t>(1u, lcfg.vocab_local));

        blocks::LmHeadWeights lw{};
        lw.output_norm_w_f32 = rs.output_norm_w;
        lw.W_lm_head         = wt.value();
        rs.lm_head           = blocks::LmHeadBlock(lcfg, lw);
    }

    // 9c. Per-layer weights streamed & TP-sliced directly into StaticWeights
    for (uint32_t l = 0u; l < sp.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool is_swa   = sp.sliding_window_pattern[l];

        // Load FP32 norms for all ranks
        std::vector<const float*> attn_norms(world_size, nullptr);
        std::vector<const float*> post_attn_norms(world_size, nullptr);
        std::vector<const float*> ffn_norms(world_size, nullptr);
        std::vector<const float*> post_ffw_norms(world_size, nullptr);
        std::vector<const float*> q_norms(world_size, nullptr);
        std::vector<const float*> k_norms(world_size, nullptr);
        std::vector<const float*> q_biases(world_size, nullptr);
        std::vector<const float*> k_biases(world_size, nullptr);
        std::vector<const float*> v_biases(world_size, nullptr);

        const uint32_t total_q_dim_l  = sp.n_head_q * sp.head_dim;
        const uint32_t total_kv_dim_l = sp.n_head_kv * sp.head_dim;

        for (uint32_t r = 0u; r < world_size; ++r) {
            auto an  = load_norm_f32(gguf, io, p + "attn_norm.weight", sp.hidden_size, true, ranks_[r].arena, ranks_[r].device_id, raw_buf);
            auto pan = load_norm_f32(gguf, io, p + "post_attention_norm.weight", sp.hidden_size, false, ranks_[r].arena, ranks_[r].device_id, raw_buf);
            auto fn  = load_norm_f32(gguf, io, p + "ffn_norm.weight", sp.hidden_size, true, ranks_[r].arena, ranks_[r].device_id, raw_buf);
            auto pfn = load_norm_f32(gguf, io, p + "post_ffw_norm.weight", sp.hidden_size, false, ranks_[r].arena, ranks_[r].device_id, raw_buf);
            auto qn  = load_norm_f32(gguf, io, p + "attn_q_norm.weight", sp.head_dim, false, ranks_[r].arena, ranks_[r].device_id, raw_buf);
            auto kn  = load_norm_f32(gguf, io, p + "attn_k_norm.weight", sp.head_dim, false, ranks_[r].arena, ranks_[r].device_id, raw_buf);
            auto qb  = load_f32_slice(
                gguf, io, p + "attn_q.bias", total_q_dim_l,
                ranks_[r].kv_assign.q_head_start * sp.head_dim,
                ranks_[r].kv_assign.q_head_count * sp.head_dim,
                ranks_[r].arena, ranks_[r].device_id, raw_buf);
            auto kb  = load_f32_slice(
                gguf, io, p + "attn_k.bias", total_kv_dim_l,
                ranks_[r].kv_assign.kv_head_start * sp.head_dim,
                ranks_[r].kv_assign.kv_head_count * sp.head_dim,
                ranks_[r].arena, ranks_[r].device_id, raw_buf);
            auto vb  = load_f32_slice(
                gguf, io, p + "attn_v.bias", total_kv_dim_l,
                ranks_[r].kv_assign.kv_head_start * sp.head_dim,
                ranks_[r].kv_assign.kv_head_count * sp.head_dim,
                ranks_[r].arena, ranks_[r].device_id, raw_buf);
            if (!an.ok()) return an.status();
            if (!pan.ok()) return pan.status();
            if (!fn.ok()) return fn.status();
            if (!pfn.ok()) return pfn.status();
            if (!qn.ok()) return qn.status();
            if (!kn.ok()) return kn.status();
            if (!qb.ok()) return qb.status();
            if (!kb.ok()) return kb.status();
            if (!vb.ok()) return vb.status();
            attn_norms[r]      = an.value();
            post_attn_norms[r] = pan.value();
            ffn_norms[r]       = fn.value();
            post_ffw_norms[r]  = pfn.value();
            q_norms[r]         = qn.value();
            k_norms[r]         = kn.value();
            q_biases[r]        = qb.value();
            k_biases[r]        = kb.value();
            v_biases[r]        = vb.value();
        }

        std::vector<blocks::AttentionBlockWeights> attn_w(world_size);
        std::vector<blocks::DenseFfnWeights>       ffn_w(world_size);

        // Stream Q
        {
            const auto* ti = gguf.find_tensor(p + "attn_q.weight");
            if (auto st = read_tensor_bytes(gguf, io, *ti, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < world_size; ++r) {
                const uint32_t r0 = ranks_[r].kv_assign.q_head_start * sp.head_dim;
                const uint32_t r1 = r0 + ranks_[r].kv_assign.q_head_count * sp.head_dim;
                auto wt = load_row_sharded_matrix(*ti, raw_buf, r0, r1, sp.hidden_size, ranks_[r].arena, ranks_[r].device_id, repack_buf);
                if (!wt.ok()) return wt.status();
                attn_w[r].W_q = wt.value();
            }
        }
        // Stream K (supports KV-head replication when n_head_kv < world_size!)
        {
            const auto* ti = gguf.find_tensor(p + "attn_k.weight");
            if (auto st = read_tensor_bytes(gguf, io, *ti, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < world_size; ++r) {
                const uint32_t r0 = ranks_[r].kv_assign.kv_head_start * sp.head_dim;
                const uint32_t r1 = r0 + ranks_[r].kv_assign.kv_head_count * sp.head_dim;
                auto wt = load_row_sharded_matrix(*ti, raw_buf, r0, r1, sp.hidden_size, ranks_[r].arena, ranks_[r].device_id, repack_buf);
                if (!wt.ok()) return wt.status();
                attn_w[r].W_k = wt.value();
            }
        }
        // Stream V
        {
            const auto* ti = gguf.find_tensor(p + "attn_v.weight");
            if (auto st = read_tensor_bytes(gguf, io, *ti, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < world_size; ++r) {
                const uint32_t r0 = ranks_[r].kv_assign.kv_head_start * sp.head_dim;
                const uint32_t r1 = r0 + ranks_[r].kv_assign.kv_head_count * sp.head_dim;
                auto wt = load_row_sharded_matrix(*ti, raw_buf, r0, r1, sp.hidden_size, ranks_[r].arena, ranks_[r].device_id, repack_buf);
                if (!wt.ok()) return wt.status();
                attn_w[r].W_v = wt.value();
            }
        }
        // Stream optional attn_gate.weight
        if (const auto* ti = gguf.find_tensor(p + "attn_gate.weight")) {
            if (auto st = read_tensor_bytes(gguf, io, *ti, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < world_size; ++r) {
                const uint32_t r0 = ranks_[r].kv_assign.q_head_start * sp.head_dim;
                const uint32_t r1 = r0 + ranks_[r].kv_assign.q_head_count * sp.head_dim;
                auto wt = load_row_sharded_matrix(*ti, raw_buf, r0, r1, sp.hidden_size, ranks_[r].arena, ranks_[r].device_id, repack_buf);
                if (!wt.ok()) return wt.status();
                attn_w[r].W_gate   = wt.value();
                attn_w[r].has_gate = (r1 > r0);
            }
        }
        // Stream attn_output.weight (row-parallel column shard)
        {
            const auto* ti = gguf.find_tensor(p + "attn_output.weight");
            if (auto st = read_tensor_bytes(gguf, io, *ti, raw_buf); !st.ok()) return st;
            const uint32_t total_q_dim = sp.n_head_q * sp.head_dim;
            for (uint32_t r = 0u; r < world_size; ++r) {
                const uint32_t c0 = ranks_[r].kv_assign.q_head_start * sp.head_dim;
                const uint32_t c1 = c0 + ranks_[r].kv_assign.q_head_count * sp.head_dim;
                auto wt = load_col_sharded_matrix(*ti, raw_buf, sp.hidden_size, c0, c1, total_q_dim,
                                                  ranks_[r].arena, ranks_[r].device_id, slice_buf, repack_buf);
                if (!wt.ok()) return wt.status();
                attn_w[r].W_o = wt.value();
            }
        }
        // Stream ffn_gate, ffn_up, ffn_down (VRAM StaticWeights OR contiguous pinned host slab for DENSE_HOST_STREAM)
        {
            const auto* ti = gguf.find_tensor(p + "ffn_gate.weight");
            if (auto st = read_tensor_bytes(gguf, io, *ti, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < world_size; ++r) {
                auto& rs = ranks_[r];
                if (rs.layer_is_overflow_ffn[l]) {
                    auto& meta = rs.overflow_ffn_meta[static_cast<size_t>(rs.layer_to_overflow_idx[l])];
                    const uint64_t off = meta.host_offset + meta.gate_rel_off;
                    auto wt = repack_row_sharded_to_host(
                        *ti, raw_buf,
                        static_cast<uint32_t>(rs.ffn_shard.start),
                        static_cast<uint32_t>(rs.ffn_shard.end),
                        sp.hidden_size,
                        rs.host_ffn_pinned_.host_as<uint8_t>() + off,
                        rs.host_ffn_pinned_.device_as<uint8_t>() + off);
                    if (!wt.ok()) return wt.status();
                    ffn_w[r].W_gate            = wt.value();
                    meta.mapped_weights.W_gate = wt.value();
                } else {
                    auto wt = load_row_sharded_matrix(
                        *ti, raw_buf,
                        static_cast<uint32_t>(rs.ffn_shard.start),
                        static_cast<uint32_t>(rs.ffn_shard.end),
                        sp.hidden_size, rs.arena, rs.device_id, repack_buf);
                    if (!wt.ok()) return wt.status();
                    ffn_w[r].W_gate = wt.value();
                }
            }
        }
        {
            const auto* ti = gguf.find_tensor(p + "ffn_up.weight");
            if (auto st = read_tensor_bytes(gguf, io, *ti, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < world_size; ++r) {
                auto& rs = ranks_[r];
                if (rs.layer_is_overflow_ffn[l]) {
                    auto& meta = rs.overflow_ffn_meta[static_cast<size_t>(rs.layer_to_overflow_idx[l])];
                    const uint64_t off = meta.host_offset + meta.up_rel_off;
                    auto wt = repack_row_sharded_to_host(
                        *ti, raw_buf,
                        static_cast<uint32_t>(rs.ffn_shard.start),
                        static_cast<uint32_t>(rs.ffn_shard.end),
                        sp.hidden_size,
                        rs.host_ffn_pinned_.host_as<uint8_t>() + off,
                        rs.host_ffn_pinned_.device_as<uint8_t>() + off);
                    if (!wt.ok()) return wt.status();
                    ffn_w[r].W_up            = wt.value();
                    meta.mapped_weights.W_up = wt.value();
                } else {
                    auto wt = load_row_sharded_matrix(
                        *ti, raw_buf,
                        static_cast<uint32_t>(rs.ffn_shard.start),
                        static_cast<uint32_t>(rs.ffn_shard.end),
                        sp.hidden_size, rs.arena, rs.device_id, repack_buf);
                    if (!wt.ok()) return wt.status();
                    ffn_w[r].W_up = wt.value();
                }
            }
        }
        {
            const auto* ti = gguf.find_tensor(p + "ffn_down.weight");
            if (auto st = read_tensor_bytes(gguf, io, *ti, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < world_size; ++r) {
                auto& rs = ranks_[r];
                if (rs.layer_is_overflow_ffn[l]) {
                    auto& meta = rs.overflow_ffn_meta[static_cast<size_t>(rs.layer_to_overflow_idx[l])];
                    const uint64_t off = meta.host_offset + meta.down_rel_off;
                    auto wt = repack_col_sharded_to_host(
                        *ti, raw_buf, sp.hidden_size,
                        static_cast<uint32_t>(rs.ffn_shard.start),
                        static_cast<uint32_t>(rs.ffn_shard.end),
                        sp.ffn_size,
                        rs.host_ffn_pinned_.host_as<uint8_t>() + off,
                        rs.host_ffn_pinned_.device_as<uint8_t>() + off,
                        slice_buf);
                    if (!wt.ok()) return wt.status();
                    ffn_w[r].W_down            = wt.value();
                    meta.mapped_weights.W_down = wt.value();
                } else {
                    auto wt = load_col_sharded_matrix(
                        *ti, raw_buf, sp.hidden_size,
                        static_cast<uint32_t>(rs.ffn_shard.start),
                        static_cast<uint32_t>(rs.ffn_shard.end),
                        sp.ffn_size, rs.arena, rs.device_id, slice_buf, repack_buf);
                    if (!wt.ok()) return wt.status();
                    ffn_w[r].W_down = wt.value();
                }
            }
        }

        // Bind composable blocks per rank
        for (uint32_t r = 0u; r < world_size; ++r) {
            auto& rs    = ranks_[r];
            auto& layer = rs.layers[l];

            attn_w[r].q_norm_w_f32   = q_norms[r];
            attn_w[r].k_norm_w_f32   = k_norms[r];
            attn_w[r].q_bias_f32     = q_biases[r];
            attn_w[r].k_bias_f32     = k_biases[r];
            attn_w[r].v_bias_f32     = v_biases[r];
            attn_w[r].rope_freqs_f32 = rs.rope_freqs_f32;

            layer.pre_attn_norm = blocks::NormBlock(blocks::NormBlockConfig{
                nullptr, attn_norms[r], sp.hidden_size, sp.rms_eps});

            blocks::AttentionBlockConfig acfg{};
            acfg.layer_idx        = l;
            acfg.rank             = r;
            acfg.hidden_size      = sp.hidden_size;
            acfg.n_head_q_local   = rs.kv_assign.q_head_count;
            acfg.n_head_kv_local  = rs.kv_assign.kv_head_count;
            acfg.q_head_start     = rs.kv_assign.q_head_start;
            acfg.kv_head_start    = rs.kv_assign.kv_head_start;
            acfg.gqa_ratio_global = kv_map.gqa_ratio;
            acfg.head_dim         = sp.head_dim;
            acfg.rope_dim         = sp.rope_dim;
            acfg.swa_window       = is_swa ? sp.swa_window : 0u;
            acfg.swa_ring_blocks  = is_swa ? swa_ring : 0u;
            acfg.rms_eps          = sp.rms_eps;
            acfg.freq_base        = is_swa ? sp.rope_freq_base_swa : sp.rope_freq_base;
            acfg.freq_scale       = 1.0f;
            acfg.attn_scale       = 0.0f; // 1 / sqrt(head_dim)
            acfg.rope_mode        = default_rope_mode_for_architecture(sp.architecture, is_swa);
            acfg.k_dtype          = cfg.kv_k_dtype;
            acfg.v_dtype          = cfg.kv_v_dtype;
            acfg.causal           = true;
            layer.attn            = blocks::AttentionBlock(acfg, attn_w[r]);

            layer.post_attn_to_ffn = blocks::NormBlock(blocks::NormBlockConfig{
                post_attn_norms[r], ffn_norms[r], sp.hidden_size, sp.rms_eps});

            blocks::DenseFfnConfig fcfg{};
            fcfg.layer_idx      = l;
            fcfg.rank           = r;
            fcfg.hidden_size    = sp.hidden_size;
            fcfg.ffn_local_size = static_cast<uint32_t>(rs.ffn_shard.count());
            fcfg.ffn_row_offset = static_cast<uint32_t>(rs.ffn_shard.start);
            layer.ffn           = blocks::DenseFfnBlock(fcfg, ffn_w[r]);

            layer.post_ffw_norm_w = post_ffw_norms[r];
        }
    }

    // Upload optional LoopAdapter per-iteration conditioning weights ONCE into StaticWeights (0 mid-loop hipMalloc!)
    if (loaded_adapter.valid()) {
        const auto& aspec = loaded_adapter.spec();
        for (uint32_t r = 0u; r < world_size; ++r) {
            auto& rs = ranks_[r];
            rs.loop_iters.resize(aspec.iters.size());
            auto upload_vec = [&](const std::vector<float>& host_v) -> core::Result<const float*> {
                if (host_v.empty()) {
                    return static_cast<const float*>(nullptr);
                }
                const uint64_t bytes = static_cast<uint64_t>(host_v.size()) * sizeof(float);
                auto sl = rs.arena.alloc_static_weight(bytes);
                if (!sl.ok()) return sl.status();
                if (auto st = upload_bytes_to_device(
                        rs.device_id, sl.value().ptr, host_v.data(), static_cast<size_t>(bytes)); !st.ok()) {
                    return st;
                }
                return static_cast<const float*>(sl.value().ptr);
            };
            for (size_t k = 0; k < aspec.iters.size(); ++k) {
                const auto& hi = aspec.iters[k];
                auto& di       = rs.loop_iters[k];
                di.present          = hi.present;
                di.has_input_mix    = hi.has_input_mix;
                di.input_mix_scalar = hi.input_mix_scalar;
                di.has_scale        = hi.has_scale;
                di.scale_scalar     = hi.scale_scalar;
                di.low_rank         = hi.low_rank;
                if (!hi.present) {
                    continue;
                }
                auto mv = upload_vec(hi.input_mix_vec);
                if (!mv.ok()) return mv.status();
                di.input_mix_vec = mv.value();

                auto sv = upload_vec(hi.scale_vec);
                if (!sv.ok()) return sv.status();
                di.scale_vec = sv.value();

                auto nv = upload_vec(hi.norm_weight);
                if (!nv.ok()) return nv.status();
                di.norm_weight = nv.value();

                if (hi.has_low_rank()) {
                    auto dv = upload_vec(hi.down_weight);
                    if (!dv.ok()) return dv.status();
                    di.down_weight = dv.value();

                    auto uv = upload_vec(hi.up_weight);
                    if (!uv.ok()) return uv.status();
                    di.up_weight = uv.value();
                }
            }
        }
    }

    // Compute deterministic SHA-256 model fingerprint from GGUF metadata, all shard hashes & tensor directory (M5 / CAT3-R5-M3)
    {
        core::Sha256 mh;
        mh.update_u64_le(summary.header_hash);
        mh.update(summary.architecture);
        mh.update(summary.model_name);
        mh.update_u64_le(summary.total_tensor_bytes);
        mh.update_u64_le(summary.primary_file_size);
        mh.update_u32_le(summary.block_count);
        mh.update_u32_le(summary.embedding_length);
        mh.update_u32_le(summary.feed_forward_length);
        mh.update_u32_le(summary.head_count);
        mh.update_u32_le(summary.head_count_kv);
        mh.update_u32_le(summary.vocab_size);
        mh.update_u32_le(static_cast<uint32_t>(gguf.shards.size()));
        for (const auto& shard : gguf.shards) {
            mh.update_u64_le(shard.header_hash);
            mh.update_u64_le(shard.file_size);
            mh.update_u64_le(static_cast<uint64_t>(shard.tensors.size()));
            const size_t n_sample = std::min<size_t>(shard.tensors.size(), 64u);
            for (size_t ti = 0u; ti < n_sample; ++ti) {
                const auto& t = shard.tensors[ti];
                mh.update(t.name);
                mh.update_u32_le(static_cast<uint32_t>(t.quant_type));
                mh.update_u64_le(t.file_offset);
                mh.update_u64_le(t.byte_size);
            }
        }
        model_fingerprint_sha256_ = mh.hex();
    }

    spec_                  = std::move(sp);
    loop_adapter_          = std::move(loaded_adapter);
    needs_loop_entry_save_ = needs_loop_entry_save;
    loop_adapter_hash_     = loop_adapter_.valid() ? loop_adapter_.spec().header_hash : 0u;
    load_cfg_              = cfg;
    load_cfg_.overflow_ffn_layers = eff_overflow_ffn;
    load_cfg_.max_parallel_slots  = max_parallel_slots_;
    tp_q8_prefill_threshold_      = cfg.tp_q8_prefill_threshold;
    kernels::set_gfx12_native_wmma_enabled(cfg.gfx12_native_wmma);
    kernels::set_gfx12_tiled_act_enabled(cfg.gfx12_tiled_act && cfg.gfx12_native_wmma);
    loaded_   = true;
    rebuild_kv_fingerprint();
    step_seq_ = 0u;
    batched_decode_steps_total_  = 0u;
    dense_stream_h2d_bytes_      = 0u;
    dense_stream_h2d_transfers_  = 0u;
    prefill_taps_skipped_chunks_ = 0u;
    ubatch_fit_invocations_      = 0u;
    last_prefill_nkv_bucket_     = 0u;
    last_prefill_fitted_ubatch_  = 0u;
    spec_prefill_evict_cycles_   = 0u;
    clear_pending_taps();
    if (!ranks_.empty()) {
        prefill_scratch_cfg_ = runtime::build_dense_prefill_scratch_config(
            spec_.hidden_size,
            ranks_[0].kv_assign.q_head_count * spec_.head_dim,
            ranks_[0].kv_assign.kv_head_count * spec_.head_dim,
            static_cast<uint32_t>(ranks_[0].ffn_shard.count()),
            ranks_[0].kv_assign.q_head_count,
            max_batch_tokens_);
    }
    mailbox_.reset_seq(0u);
    batch_mailbox_.reset_seq(0u);
    batch_tokens_host_.reserve(runtime::kMaxParallelSlots);
    batch_full_bt_host_.reserve(static_cast<size_t>(max_parallel_slots_) * max_full_blocks_seq_);
    batch_swa_bt_host_.reserve(static_cast<size_t>(max_parallel_slots_) * std::max<uint32_t>(1u, swa_ring));
    batch_history_host_.reserve(std::max<uint32_t>(1u, spec_.max_ctx));
    batch_grammar_host_.reserve(static_cast<size_t>(max_lm_tokens_) * std::max<uint32_t>(1u, grammar_mask_words_));
    batch_sample_meta_host_.reserve(runtime::kMaxParallelSlots);
    seq_tokens_.clear();
    last_logits_f32_.clear();
    grammar_mask_scratch_.assign(
        static_cast<size_t>(max_lm_tokens_) * std::max<size_t>(1u, grammar_mask_words_),
        0xFFFFFFFFu);
    rank0_tap_ptrs_cache_.clear();
    rank0_prefill_tap_ptrs_cache_.clear();
    rank0_header_tap_ptrs_cache_.clear();
    if (!ranks_.empty()) {
        rank0_tap_ptrs_cache_.reserve(ranks_[0].tap_bufs_f16.size());
        for (void* p : ranks_[0].tap_bufs_f16) {
            rank0_tap_ptrs_cache_.push_back(p);
        }
        rank0_prefill_tap_ptrs_cache_.reserve(ranks_[0].prefill_tap_bufs_f16.size());
        for (void* p : ranks_[0].prefill_tap_bufs_f16) {
            rank0_prefill_tap_ptrs_cache_.push_back(p);
        }
        rank0_header_tap_ptrs_cache_.reserve(ranks_[0].header_tap_bufs_f16.size());
        for (void* p : ranks_[0].header_tap_bufs_f16) {
            rank0_header_tap_ptrs_cache_.push_back(p);
        }
        if (compact_dense_vram) {
            const auto& t = ranks_[0].arena.telemetry();
            const double to_mib = 1.0 / (1024.0 * 1024.0);
            core::log_printf(
                core::LogLevel::Info,
                "muse_glimmer",
                "Compact VRAM Arena (rank 0): Static=%.1f MiB | StateAndKv=%.1f MiB | "
                "Scratch=%.1f MiB (prefill_slab=%.1f MiB, host_taps=%.1f MiB) | DynamicPool=%.1f MiB | Total=%.1f MiB",
                static_cast<double>(t.static_weights.capacity_bytes) * to_mib,
                static_cast<double>(t.state_and_kv.capacity_bytes) * to_mib,
                static_cast<double>(t.activation_scratch.capacity_bytes) * to_mib,
                static_cast<double>(ranks_[0].prefill_slab_bytes_) * to_mib,
                static_cast<double>(ranks_[0].prefill_tap_pinned_.size_bytes()) * to_mib,
                static_cast<double>(t.dynamic_pool.capacity_bytes) * to_mib,
                static_cast<double>(t.total_vram_capacity_bytes) * to_mib);
        }
    }

    // Compute exact active repacked weight bytes read per forward pass & aggregate peak GDDR BW
    recompute_active_weight_bytes();
    double total_peak_bw = 0.0;
    if (auto dev_info = runtime::query_hip_device_info(); dev_info.ok()) {
        for (const auto& rs : ranks_) {
            double rank_bw = 0.0;
            for (const auto& d : dev_info.value()) {
                if (d.device_id == rs.device_id) {
                    rank_bw = core::estimate_gpu_bandwidth_gbps(
                        d.gfx_target_version, d.vram_total_bytes / (1024ull * 1024ull), d.is_unified);
                    break;
                }
            }
            total_peak_bw += (rank_bw > 0.0) ? rank_bw : 640.0;
        }
    } else {
        total_peak_bw = 640.0 * static_cast<double>(std::max<size_t>(1u, ranks_.size()));
    }
    roofline_profiler_.set_peak_gddr_gbps(total_peak_bw);
    if (roofline_profiler_.is_enabled() && !ranks_.empty()) {
        const size_t needed_events = std::max<size_t>(
            bench::RooflineProfiler::kDefaultGpuEventPoolSize,
            schedule_.size() * 12u + 64u);
        (void)roofline_profiler_.reserve_gpu_events(needed_events, ranks_[0].device_id);
    }

    // Eagerly preload HIP code objects (.hsaco) on every active rank during load() so the very first
    // inference request never incurs ~40-70 ms of lazy ROCm module-load stalls or TP peer spin!
    if (!ranks_.empty()) {
        std::vector<kernels::QuantId> used_quants;
        auto add_q = [&](kernels::QuantId q) {
            if (q == kernels::QuantId::Unknown) return;
            if (std::find(used_quants.begin(), used_quants.end(), q) == used_quants.end()) {
                used_quants.push_back(q);
            }
        };
        const auto& r0 = ranks_[0];
        add_q(r0.W_embd.quant);
        add_q(r0.lm_head.weights().W_lm_head.quant);
        for (const auto& layer : r0.layers) {
            const auto& aw = layer.attn.weights();
            const auto& fw = layer.ffn.weights();
            add_q(aw.W_q.quant);
            add_q(aw.W_k.quant);
            add_q(aw.W_v.quant);
            if (aw.has_gate) add_q(aw.W_gate.quant);
            add_q(aw.W_o.quant);
            add_q(fw.W_gate.quant);
            add_q(fw.W_up.quant);
            add_q(fw.W_down.quant);
        }
        (void)tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& strm = tp_world_.stream(r);
            (void)kernels::preload_fused_ops_module(strm);
            (void)kernels::preload_paged_attention_module(strm, load_cfg_.kv_k_dtype);
            (void)kernels::preload_tp_sampler_module(strm);
            (void)kernels::preload_splitk_reduce_module(strm);
            for (kernels::QuantId q : used_quants) {
                (void)kernels::preload_quant_module(strm, q);
            }
            return core::Status::Ok();
        });
        (void)tp_world_.synchronize_all();
    }
    return core::Status::Ok();
#endif
}

MuseGlimmerRunner::ActiveScratchView MuseGlimmerRunner::active_scratch_view(
    const RankState& rs,
    uint32_t T,
    const runtime::DensePrefillSlabLayout* layout_override) const noexcept {
    ActiveScratchView sv{};
    if (rs.compact_dense_scratch && T > max_lm_tokens_ && rs.prefill_slab_dev_ != nullptr) {
        auto* const base = static_cast<uint8_t*>(rs.prefill_slab_dev_);
        const auto& lo   = (layout_override != nullptr) ? *layout_override : rs.prefill_slab_layout_;
        sv.residual_f32     = reinterpret_cast<float*>(base + lo.residual_off);
        sv.loop_entry_f32   = needs_loop_entry_save_
                                  ? reinterpret_cast<float*>(base + lo.loop_entry_off)
                                  : nullptr;
        sv.h_norm_f16       = base + lo.h_norm_off;
        sv.q_f16            = base + lo.q_off;
        sv.k_f16            = base + lo.k_off;
        sv.v_f16            = base + lo.v_off;
        sv.gate_f16         = base + lo.gate_off;
        sv.attn_out_f16     = base + lo.attn_out_off;
        sv.sublayer_f32     = reinterpret_cast<float*>(base + lo.sublayer_off);
        sv.ffn_hidden_f16   = base + lo.ffn_hidden_off;
        sv.attn_gs          = base + lo.attn_fp8_scratch_off;
        sv.attn_gs_b        = static_cast<size_t>(lo.attn_fp8_scratch_b);
        sv.ffn_swiglu_gs    = base + lo.swiglu_fp8_scratch_off;
        sv.ffn_swiglu_gs_b  = static_cast<size_t>(lo.swiglu_fp8_scratch_b);
        sv.ffn_down_gs      = base + lo.wdown_fp8_scratch_off;
        sv.ffn_down_gs_b    = static_cast<size_t>(lo.wdown_fp8_scratch_b);
        sv.use_prefill_taps = !rs.prefill_tap_bufs_f16.empty();
        return sv;
    }

    const bool alias_prefill_scratch = !rs.compact_dense_scratch && (T >= kernels::kGfx12NativeWmmaMinTokens);
    sv.residual_f32     = rs.residual_f32;
    sv.loop_entry_f32   = rs.loop_entry_f32;
    sv.h_norm_f16       = rs.h_norm_f16;
    sv.q_f16            = rs.q_f16;
    sv.k_f16            = rs.k_f16;
    sv.v_f16            = rs.v_f16;
    sv.gate_f16         = rs.gate_f16;
    sv.attn_out_f16     = rs.attn_out_f16;
    sv.sublayer_f32     = rs.sublayer_f32;
    sv.ffn_hidden_f16   = rs.ffn_hidden_f16;
    sv.attn_gs          = (alias_prefill_scratch && rs.ffn_dead_slab_b > rs.gemm_scratch_b)
                              ? rs.ffn_hidden_f16
                              : rs.gemm_scratch;
    sv.attn_gs_b        = (alias_prefill_scratch && rs.ffn_dead_slab_b > rs.gemm_scratch_b)
                              ? rs.ffn_dead_slab_b
                              : rs.gemm_scratch_b;
    sv.ffn_swiglu_gs    = (alias_prefill_scratch && rs.attn_dead_slab_b > rs.gemm_scratch_b)
                              ? rs.q_f16
                              : rs.gemm_scratch;
    sv.ffn_swiglu_gs_b  = (alias_prefill_scratch && rs.attn_dead_slab_b > rs.gemm_scratch_b)
                              ? rs.attn_dead_slab_b
                              : rs.gemm_scratch_b;
    sv.ffn_down_gs      = sv.ffn_swiglu_gs;
    sv.ffn_down_gs_b    = sv.ffn_swiglu_gs_b;
    sv.use_prefill_taps = false;
    return sv;
}

core::Status MuseGlimmerRunner::inject_image_embeddings_after_lookup(
    RankState& rs,
    const runtime::HipStream& stream,
    uint32_t T,
    float* residual_override) {
    if (active_image_embeddings_.empty() || T == 0u) {
        return core::Status::Ok();
    }
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)rs; (void)stream; (void)residual_override;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "vision embedding injection requires HIP");
#else
    float* const residual_dst = (residual_override != nullptr) ? residual_override : rs.residual_f32;
    const uint32_t H = spec_.hidden_size;
    const uint32_t chunk_start = active_chunk_prompt_offset_;
    const uint32_t chunk_end   = chunk_start + T;
    const size_t   row_bytes   = static_cast<size_t>(H) * sizeof(float);
    const uint32_t cap_rows    = static_cast<uint32_t>(rs.kv_xfer_pinned_.size_bytes() / row_bytes);
    if (cap_rows == 0u) {
        return core::Status::Error(core::ErrorCode::OutOfMemory, "vision staging buffer too small for hidden_size");
    }

    auto dg = runtime::HipDeviceGuard::make(rs.device_id);
    if (!dg.ok()) {
        return dg.status();
    }
    // Wait for embed_lookup_repacked on this stream before overwriting vision rows.
    if (auto st = stream.synchronize(); !st.ok()) {
        return st;
    }

    float* host_stage = rs.kv_xfer_pinned_.host_as<float>();
    for (const auto& img : active_image_embeddings_) {
        if (img.n_tokens == 0u) {
            continue;
        }
        const size_t expected_elems = static_cast<size_t>(img.n_tokens) * H;
        if (img.fp16_data.size() < expected_elems) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "ImageEmbeddingSpan::fp16_data smaller than n_tokens * hidden_size");
        }
        const uint32_t img_start = img.token_offset;
        const uint32_t img_end   = img_start + img.n_tokens;
        const uint32_t ov_start  = std::max(chunk_start, img_start);
        const uint32_t ov_end    = std::min(chunk_end, img_end);
        if (ov_start >= ov_end) {
            continue;
        }

        uint32_t cur = ov_start;
        while (cur < ov_end) {
            const uint32_t batch_rows = std::min<uint32_t>(ov_end - cur, cap_rows);
            const uint32_t img_row0   = cur - img_start;
            const uint32_t local_row0 = cur - chunk_start;
            const uint16_t* src_f16   = img.fp16_data.data() + static_cast<size_t>(img_row0) * H;
            const size_t n_elems      = static_cast<size_t>(batch_rows) * H;
            for (size_t i = 0u; i < n_elems; ++i) {
                host_stage[i] = kernels::f16_to_f32(src_f16[i]);
            }
            const hipError_t cerr = hipMemcpyAsync(
                residual_dst + static_cast<size_t>(local_row0) * H,
                host_stage,
                n_elems * sizeof(float),
                hipMemcpyHostToDevice,
                stream.native_handle());
            if (cerr != hipSuccess) {
                return runtime::hip_error_status(cerr, "MuseGlimmerRunner::inject_image_embeddings: hipMemcpyAsync", stream.device_id());
            }
            if (auto st = stream.synchronize(); !st.ok()) {
                return st;
            }
            cur += batch_rows;
        }
    }
    return core::Status::Ok();
#endif
}

core::Status MuseGlimmerRunner::record_single_gpu_forward(
    RankState& rs,
    uint32_t T,
    uint32_t T_lm,
    uint32_t pos_base,
    uint32_t n_kv,
    bool use_step_params,
    bool run_lm_head,
    bool is_tree_verify,
    uint32_t n_tree_nodes,
    bool capture_taps,
    const SamplingConfig& sampling,
    uint32_t history_len,
    bool has_grammar_mask,
    uint32_t grammar_stride_words,
    uint64_t step_seq,
    bool use_header_tap_bufs) {
    const auto& stream = tp_world_.stream(rs.rank);
    const runtime::StepParams* sp_dev = use_step_params ? rs.step_params.device_ptr() : nullptr;
    bench::RooflineProfiler* prof = roofline_profiler_.is_enabled() ? &roofline_profiler_ : nullptr;
    const uint64_t norm_bytes = static_cast<uint64_t>(T) * spec_.hidden_size * (sizeof(float) + sizeof(uint16_t));
    const ActiveScratchView sv = active_scratch_view(rs, T);

    const size_t h_norm_bytes_for_fp8 = static_cast<size_t>(T) * spec_.hidden_size * sizeof(uint16_t);
    const bool mturn_fp8_base_ok =
        (T >= kernels::kGfx12NativeWmmaMinTokens) &&
        (spec_.hidden_size >= kernels::kTileCols) &&
        (spec_.hidden_size <= 8192u) &&
        ((spec_.hidden_size & (kernels::kTileCols - 1u)) == 0u) &&
        (load_cfg_.lora_hook == nullptr) &&
        !spec_.loop_config.is_active() &&
        kernels::is_gfx12_native_wmma_enabled() &&
        kernels::is_gfx12_device(rs.device_id) &&
        (sv.h_norm_f16 != nullptr) &&
        (h_norm_bytes_for_fp8 >= kernels::gfx12_act_fp8_required_bytes(T, spec_.hidden_size));
    uint8_t* const fused_x_fp8  = mturn_fp8_base_ok ? static_cast<uint8_t*>(sv.h_norm_f16) : nullptr;
    float*   const fused_sx_tok = mturn_fp8_base_ok
                                      ? reinterpret_cast<float*>(
                                            static_cast<uint8_t*>(sv.h_norm_f16) +
                                            kernels::gfx12_act_fp8_sx_offset(T, spec_.hidden_size))
                                      : nullptr;
    auto can_fuse_qkvg_fp8 = [&](size_t step_idx) noexcept -> bool {
        if (!mturn_fp8_base_ok || step_idx >= schedule_.size()) {
            return false;
        }
        const auto& l = rs.layers[schedule_[step_idx].layer_idx];
        if (!l.attn.has_local_work()) {
            return false;
        }
        const auto& aw = l.attn.weights();
        auto ok_q = [](kernels::QuantId q) noexcept {
            return kernels::is_gfx12_native_prefill_quant(q) && kernels::is_quant_compiled(q);
        };
        return ok_q(aw.W_q.quant) &&
               ok_q(aw.W_k.quant) &&
               ok_q(aw.W_v.quant) &&
               (!aw.has_gate || ok_q(aw.W_gate.quant));
    };
    auto can_fuse_swiglu_fp8 = [&](size_t step_idx) noexcept -> bool {
        if (!mturn_fp8_base_ok || step_idx >= schedule_.size()) {
            return false;
        }
        const auto& l = rs.layers[schedule_[step_idx].layer_idx];
        if (!l.ffn.has_local_work()) {
            return false;
        }
        const auto& fw = l.ffn.weights();
        return kernels::is_gfx12_native_prefill_quant(fw.W_gate.quant) &&
               kernels::is_quant_compiled(fw.W_gate.quant) &&
               kernels::is_gfx12_native_prefill_quant(fw.W_up.quant) &&
               kernels::is_quant_compiled(fw.W_up.quant);
    };

    // 1. Token embedding lookup directly from RdnaTile32x256 -> FP32 residual
    {
        bench::RooflineProfiler::ScopedGpuPhase p_emb(
            prof, stream, bench::Phase::Other, static_cast<uint64_t>(T) * spec_.hidden_size * sizeof(float));
        if (auto st = kernels::embed_lookup_repacked(
                stream, rs.W_embd, rs.active_tokens_dev, T, sv.residual_f32, 1.0f); !st.ok()) {
            return st;
        }
        if (load_cfg_.lora_hook != nullptr) {
            if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                    stream, rs.active_tokens_dev, T, sv.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                return lst;
            }
        }
        if (auto st = inject_image_embeddings_after_lookup(rs, stream, T, sv.residual_f32); !st.ok()) {
            return st;
        }
    }

    // 2. Initial Muse scaleless embed_norm (Muse-only) + layer-0 pre-attention RMSNorm -> FP16 (or fused gfx12 FP8!)
    {
        const bool fuse_l0 = can_fuse_qkvg_fp8(0u);
        bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, stream, bench::Phase::Norm, norm_bytes);
        if (auto st = rs.layers[schedule_[0].layer_idx].pre_attn_norm.forward_m_turn(
                stream, sv.residual_f32, nullptr, fuse_l0 ? nullptr : sv.h_norm_f16, T,
                sp_dev, nullptr, nullptr, false, uses_muse_embed_norm(),
                nullptr, false, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                fuse_l0 ? fused_x_fp8 : nullptr, fuse_l0 ? fused_sx_tok : nullptr); !st.ok()) {
            return st;
        }
    }

    blocks::AttentionScratchBuffers asc{};
    asc.q_f16        = sv.q_f16;
    asc.k_f16        = sv.k_f16;
    asc.v_f16        = sv.v_f16;
    asc.gate_f16     = sv.gate_f16;
    asc.attn_out_f16 = sv.attn_out_f16;
    asc.gemm_scratch = sv.attn_gs;
    asc.gemm_bytes   = sv.attn_gs_b;
    asc.fa2_scratch  = rs.fa2_scratch;
    asc.fa2_bytes    = rs.fa2_scratch_b;

    // 3. Static layer loop (supports Day-1 LoopConfig with zero overhead when loop_count == 1)
    for (size_t s = 0; s < schedule_.size(); ++s) {
        const auto& step  = schedule_[s];
        const auto& layer = rs.layers[step.layer_idx];
        const auto& kvp   = rs.kv_pools.layer(step.kv_slot);
        const bool  fuse_qkvg   = can_fuse_qkvg_fp8(s);
        const bool  fuse_swiglu = can_fuse_swiglu_fp8(s);

        blocks::AttentionForwardInputs ain{};
        ain.x_norm_f16      = fuse_qkvg ? nullptr : sv.h_norm_f16;
        ain.out_partial_f32 = sv.sublayer_f32;
        ain.k_pool_dev      = kvp.k_pool_dev;
        ain.v_pool_dev      = kvp.v_pool_dev;
        ain.step_params_dev = sp_dev;
        ain.block_table_dev = kvp.is_swa ? rs.kv_pools.swa_block_table_dev()
                                         : rs.kv_pools.full_block_table_dev();
        ain.write_slots_dev = rs.kv_pools.write_slots_dev();
        ain.positions_dev   = is_tree_verify ? rs.positions_dev : nullptr;
        ain.tree_mask_dev   = is_tree_verify ? rs.tree_mask_dev : nullptr;
        ain.T               = T;
        ain.n_kv            = n_kv;
        ain.pos_base        = pos_base;
        // Identical max_n_kv_hint in graph & --no-graphs guarantees bit-identical split-KV reduction!
        // For short KV (<= 512), 1-split 1-head/WG k_paged_fa2_decode_wmma (32 WGs x 4 waves) eliminates
        // k_paged_fa2_merge + inter-kernel barrier across all 52 layers (keyed into graph_aux bit 3!).
        const uint32_t fa2_bkt  = wmma_fa2_kv_bucket(T, n_kv);
        ain.max_n_kv_hint       = (kvp.far_k_pool_dev != nullptr)
                                      ? ((T <= 16u) ? spec_.max_ctx : 0u)
                                      : ((T >= 8u && T <= 16u)
                                             ? wmma_fa2_bucket_hint(fa2_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window)
                                             : ((T <= 16u) ? spec_.max_ctx : 0u));
        ain.split_k_override    = gemm_split_k_override_;
        ain.fa2_splits_override = (kvp.far_k_pool_dev != nullptr)
                                      ? 0u
                                      : select_wmma_fa2_splits_for_bucket(
                                            T, rs.kv_assign.q_head_count, spec_.head_dim, fa2_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window, rs.device_id);
        ain.lora_hook           = load_cfg_.lora_hook;
        ain.profiler            = prof;
        ain.x_fp8_prequant      = fuse_qkvg ? fused_x_fp8 : nullptr;
        ain.sx_tok_prequant     = fuse_qkvg ? fused_sx_tok : nullptr;
        ain.far_k_pool_dev      = kvp.far_k_pool_dev;
        ain.far_v_pool_dev      = kvp.far_v_pool_dev;
        ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
        ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;

        if (auto st = emit_loop_conditioning_before_step(rs, stream, s, T, &sv); !st.ok()) {
            return st;
        }

        if (auto st = layer.attn.forward_local(stream, ain, asc); !st.ok()) {
            return st;
        }

        // M-Turn #1: post_attention_norm + residual + ffn_norm -> FP16 (or fused gfx12 FP8!)
        {
            bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, stream, bench::Phase::Norm, norm_bytes * 2u);
            if (auto st = layer.post_attn_to_ffn.forward_m_turn(
                    stream, sv.residual_f32, sv.sublayer_f32, fuse_swiglu ? nullptr : sv.h_norm_f16, T,
                    sp_dev, nullptr, nullptr, false, false,
                    nullptr, false, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                    fuse_swiglu ? fused_x_fp8 : nullptr, fuse_swiglu ? fused_sx_tok : nullptr); !st.ok()) {
                return st;
            }
        }

        // Dense FFN: fused SwiGLU -> W_down
        if (auto st = layer.ffn.forward_local(
                stream, fuse_swiglu ? nullptr : sv.h_norm_f16, sv.ffn_hidden_f16, sv.sublayer_f32, T,
                sv.ffn_swiglu_gs, sv.ffn_swiglu_gs_b, load_cfg_.lora_hook,
                gemm_split_k_override_, prof, nullptr, nullptr,
                sv.ffn_down_gs, sv.ffn_down_gs_b,
                fuse_swiglu ? fused_x_fp8 : nullptr, fuse_swiglu ? fused_sx_tok : nullptr); !st.ok()) {
            return st;
        }

        // M-Turn #2: post_ffw_norm + residual + optional drafter tap + next pre-norm (or output_norm!)
        const float* next_pre_w = (s + 1u < schedule_.size())
                                      ? rs.layers[schedule_[s + 1u].layer_idx].pre_attn_norm.config().pre_norm_w_f32
                                      : rs.output_norm_w;
        const bool fuse_next_qkvg = (s + 1u < schedule_.size()) && can_fuse_qkvg_fp8(s + 1u);
        void* tap_f16 = nullptr;
        if (T <= max_batch_tokens_) {
            auto tap_it = tap_layer_to_slot_.find(step.layer_idx);
            if (tap_it != tap_layer_to_slot_.end() &&
                step.iter + 1u >= (spec_.loop_config.is_active() ? spec_.loop_config.loop_count : 1u)) {
                const bool use_hdr = use_header_tap_bufs && (T <= max_lm_tokens_) &&
                                     (tap_it->second < rs.header_tap_bufs_f16.size());
                if (use_hdr) {
                    tap_f16 = rs.header_tap_bufs_f16[tap_it->second];
                } else if (sv.use_prefill_taps && tap_it->second < rs.prefill_tap_bufs_f16.size()) {
                    tap_f16 = rs.prefill_tap_bufs_f16[tap_it->second];
                } else {
                    tap_f16 = rs.tap_bufs_f16[tap_it->second];
                }
            }
        }
        blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
            layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
        {
            bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, stream, bench::Phase::Norm, norm_bytes * 2u);
            if (auto st = post_ffw_turn.forward_m_turn(
                    stream, sv.residual_f32, sv.sublayer_f32, fuse_next_qkvg ? nullptr : sv.h_norm_f16, T,
                    sp_dev, tap_f16, nullptr, capture_taps, false,
                    nullptr, false, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                    fuse_next_qkvg ? fused_x_fp8 : nullptr, fuse_next_qkvg ? fused_sx_tok : nullptr); !st.ok()) {
                return st;
            }
        }
    }

    if (!run_lm_head) {
        return core::Status::Ok();
    }

    // 4. LM Head on final token (prefill) or all T tokens (decode/verify)
    const size_t lm_tok_offset = (T > T_lm) ? static_cast<size_t>(T - T_lm) : 0u;
    void* lm_in_f16 = static_cast<uint16_t*>(sv.h_norm_f16) + lm_tok_offset * spec_.hidden_size;

    blocks::LmHeadLocalInputs lmin{};
    lmin.residual_f32        = sv.residual_f32 + lm_tok_offset * spec_.hidden_size;
    lmin.norm_f16_buf        = lm_in_f16;
    lmin.logits_local_f32    = rs.logits_f32;
    lmin.vtopk_local_dev     = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
    lmin.gemm_scratch        = rs.gemm_scratch;
    lmin.gemm_scratch_bytes  = rs.gemm_scratch_b;
    lmin.vtopk_scratch       = rs.vtopk_scratch;
    lmin.vtopk_scratch_bytes = rs.vtopk_scratch_b;
    lmin.step_params_dev      = sp_dev;
    lmin.grammar_bitmask_dev  = has_grammar_mask ? rs.grammar_mask_dev : nullptr;
    lmin.bitmask_stride_words = grammar_stride_words;
    const bool verify_sample = is_tree_verify || (n_tree_nodes > 1u);
    lmin.T                      = T_lm;
    lmin.skip_norm              = true; // Already fused into final layer's k_m_turn!
    lmin.preserve_scaled_logits = load_cfg_.capture_full_logits || !verify_sample;
    lmin.split_k_override       = (rs.compact_dense_scratch && rs.lm_head.config().vocab_local >= 8192u)
                                      ? 0u
                                      : gemm_split_k_override_;
    lmin.lora_hook           = load_cfg_.lora_hook;
    lmin.profiler            = prof;

    if (auto st = rs.lm_head.forward_local_logits_and_vtopk(stream, lmin); !st.ok()) {
        return st;
    }

    // 5. On-GPU DFS Rejection + Gumbel-Max Sampler -> CoherentMailbox (zero hipStreamSynchronize!)
    kernels::DfsSampleParams sp{};
    sp.vtopk_dev          = rs.vtopk_local_pinned.device_as<const kernels::VTopKRow>();
    sp.draft_tokens_dev   = verify_sample ? (rs.active_tokens_dev + lm_tok_offset) : nullptr;
    sp.tree_parent_dev    = verify_sample ? rs.tree_parent_dev : nullptr;
    sp.draft_probs_dev    = verify_sample ? rs.draft_probs_dev : nullptr;
    sp.history_tokens_dev = (history_len > 0u) ? rs.history_tokens_dev : nullptr;
    sp.step_params_dev    = sp_dev;
    sp.mailbox_dev        = mailbox_.device_ptr();
    sp.step_seq           = step_seq;
    sp.T                  = T_lm;
    sp.n_nodes            = verify_sample ? n_tree_nodes : 1u;
    sp.history_len        = history_len;
    sp.temperature        = sampling.temperature;
    sp.top_k              = sampling.top_k;
    sp.top_p              = sampling.top_p;
    sp.min_p              = sampling.min_p;
    sp.typical_p          = sampling.typical_p;
    sp.repeat_penalty     = sampling.repeat_penalty;
    sp.presence_penalty   = sampling.presence_penalty;
    sp.frequency_penalty  = sampling.frequency_penalty;
    sp.rng_seed           = sampling.rng_seed;
    sp.rng_counter        = sampling.rng_counter;

    bench::RooflineProfiler::ScopedGpuPhase p_samp(
        prof, stream, bench::Phase::Sample, static_cast<uint64_t>(T_lm) * sizeof(kernels::VTopKRow));
    return blocks::LmHeadBlock::merge_ranks_and_sample(stream, nullptr, 1u, nullptr, sp);
}

bool MuseGlimmerRunner::use_async_staging_for_decode() const noexcept {
    if (load_cfg_.dense_stream_decode_mode == DenseStreamDecodeMode::DirectMapped) {
        return false;
    }
    if (load_cfg_.dense_stream_decode_mode == DenseStreamDecodeMode::AsyncStaging) {
        return true;
    }
    // Auto default: AsyncStaging overlaps SDMA (51.5 GB/s PCIe 5.0) with GDDR6 VRAM layers,
    // hiding ~80-90% of overflow PCIe traffic (benchmarked live vs DirectMapped on RX 9070 XT).
    return true;
}

void MuseGlimmerRunner::ensure_staging_lease(RankState& rs, bool for_decode) noexcept {
    if (rs.overflow_ffn_meta.empty() || rs.staging_slot_stride_ == 0u) {
        rs.staging_slots_ = 0u;
        return;
    }

    // Never share prefill_slab_dev_ as staging during prefill (when prefill computes inside prefill_slab_dev_!)
    if (!for_decode && rs.staging_uses_prefill_slab_) {
        release_staging_lease(rs);
    }

    const uint64_t two_slot_bytes = rs.staging_slot_stride_ * 2ull;
    const uint64_t one_slot_bytes = rs.staging_slot_stride_;

    // Already holding 2-slot ping-pong staging lease -> nothing to do!
    if (rs.staging_lease_.active() && rs.staging_slots_ == 2u) {
        return;
    }

    // Already bound to fixed-address prefill_slab decode staging: keep during hot-loop decode,
    // or upgrade to 2-slot DynamicPool lease outside HotLoopGuard if space became free!
    if (rs.staging_uses_prefill_slab_ && for_decode) {
        if (!runtime::HotLoopGuard::is_active() &&
            rs.arena.telemetry().dynamic_pool.largest_free_block >= two_slot_bytes) {
            release_staging_lease(rs);
        } else {
            return;
        }
    }

    // Outside HotLoopGuard, upgrade a 1-slot lease to 2-slot if DynamicPool now has room (e.g. after drafter eviction)
    if (rs.staging_lease_.active() && rs.staging_slots_ == 1u) {
        if (!runtime::HotLoopGuard::is_active() &&
            rs.arena.telemetry().dynamic_pool.largest_free_block + rs.staging_lease_.size_bytes() >= two_slot_bytes) {
            release_staging_lease(rs);
        } else {
            return;
        }
    }

    runtime::LeaseRequest req{};
    req.owner_kind                = runtime::LeaseOwnerKind::PrefillStaging;
    req.bytes                     = two_slot_bytes;
    req.align                     = runtime::kDefaultVramAlignment;
    req.priority                  = 5;
    req.evictable                 = false;
    req.allow_same_priority_evict = false;

    auto l2 = rs.arena.try_lease_dynamic(req);
    if (l2.ok()) {
        rs.staging_lease_            = std::move(l2.value());
        rs.staging_slots_            = 2u;
        rs.staging_uses_prefill_slab_ = false;
    } else {
        req.bytes = one_slot_bytes;
        auto l1   = rs.arena.try_lease_dynamic(req);
        if (l1.ok()) {
            rs.staging_lease_            = std::move(l1.value());
            rs.staging_slots_            = 1u;
            rs.staging_uses_prefill_slab_ = false;
        } else if (for_decode && rs.prefill_slab_dev_ != nullptr &&
                   rs.prefill_slab_bytes_ >= one_slot_bytes) {
            // WP 1C.4 Zero-extra-VRAM decode staging: reuse the 100%-idle fixed-address prefill_slab!
            rs.staging_uses_prefill_slab_ = true;
            rs.staging_slots_            = 1u;
        } else {
            rs.staging_uses_prefill_slab_ = false;
            rs.staging_slots_            = 0u;
        }
    }

    const bool prev_busy0 = rs.staging_slot_busy_[0];
    void* const new_base = rs.staging_slot_ptr(0u);
    if (new_base != rs.staging_base_cached_) {
        rs.graph_cache.clear();
        rs.staging_base_cached_ = new_base;
    }
    rs.staging_slot_busy_[0] = rs.staging_uses_prefill_slab_ ? prev_busy0 : false;
    rs.staging_slot_busy_[1] = false;
    rs.prefetched_first_ov_  = false;
    rs.prefetched_dense_seq_ = 0u;
    rs.fc_staged_in_slot0_   = false;
    rs.fc_staged_ptr_        = nullptr;
    rs.fc_staged_dense_seq_  = 0u;
    rs.fc_staged_dense_slot_ = 0u;
}

void MuseGlimmerRunner::release_staging_lease(RankState& rs) noexcept {
    if (!rs.staging_lease_.active() && !rs.staging_uses_prefill_slab_ &&
        !rs.prefetched_first_ov_ && !rs.fc_staged_in_slot0_ &&
        !rs.staging_slot_busy_[0] && !rs.staging_slot_busy_[1]) {
        rs.staging_slots_ = 0u;
        return;
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (rs.staging_slot_busy_[0] || rs.staging_slot_busy_[1] ||
        rs.prefetched_first_ov_ || rs.fc_staged_in_slot0_) {
        if (rs.dma_stream_.valid()) {
            (void)rs.dma_stream_.synchronize();
        }
        if (rs.rank < tp_world_.world_size() && tp_world_.stream(rs.rank).valid()) {
            (void)tp_world_.stream(rs.rank).synchronize();
        }
    }
#endif
    rs.staging_lease_.release();
    rs.staging_uses_prefill_slab_ = false;
    rs.staging_slots_             = 0u;
    rs.staging_slot_busy_[0]      = false;
    rs.staging_slot_busy_[1]      = false;
    rs.prefetched_first_ov_       = false;
    rs.prefetched_dense_seq_      = 0u;
    rs.fc_staged_in_slot0_        = false;
    rs.fc_staged_ptr_             = nullptr;
    rs.fc_staged_dense_seq_       = 0u;
    rs.fc_staged_dense_slot_      = 0u;
}

void MuseGlimmerRunner::dma_timing_start_cb(void* user_data) noexcept {
    auto* slot = static_cast<RankState::DmaTimingSlot*>(user_data);
    slot->start_ns.store(
        std::chrono::steady_clock::now().time_since_epoch().count(),
        std::memory_order_release);
}

void MuseGlimmerRunner::dma_timing_end_cb(void* user_data) noexcept {
    auto* slot = static_cast<RankState::DmaTimingSlot*>(user_data);
    slot->end_ns.store(
        std::chrono::steady_clock::now().time_since_epoch().count(),
        std::memory_order_release);
}

core::Status MuseGlimmerRunner::enqueue_overflow_ffn_h2d(
    RankState& rs,
    const OverflowFfnMeta& meta,
    uint32_t slot,
    uint64_t dense_signal_seq,
    uint32_t dense_signal_idx,
    bool wait_compute_event,
    bool record_done_event) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)rs; (void)meta; (void)slot; (void)dense_signal_seq; (void)dense_signal_idx;
    (void)wait_compute_event; (void)record_done_event;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    uint8_t* const dst = static_cast<uint8_t*>(rs.staging_slot_ptr(slot));
    if (dst == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "enqueue_overflow_ffn_h2d: invalid staging slot");
    }
    auto dg = runtime::HipDeviceGuard::make(rs.device_id);
    if (!dg.ok()) {
        return dg.status();
    }
    if (wait_compute_event && rs.staging_slot_busy_[slot]) {
        if (auto ws = rs.dma_stream_.wait(rs.compute_done_events_[slot]); !ws.ok()) {
            return ws;
        }
    }
    if (slot == 0u) {
        rs.fc_staged_in_slot0_   = false;
        rs.fc_staged_ptr_        = nullptr;
        rs.fc_staged_dense_seq_  = 0u;
        rs.fc_staged_dense_slot_ = 0u;
    }
    const uint8_t* const src =
        rs.host_ffn_pinned_.host_as<const uint8_t>() + meta.host_offset;

    RankState::DmaTimingSlot* tslot = nullptr;
    if (dma_timing_enabled_ && rs.dma_timing_slots_ != nullptr) {
        auto& cand = rs.dma_timing_slots_[rs.dma_timing_cursor_ % RankState::kMaxDmaTimingSlots];
        if (cand.active) {
            flush_dma_timing(false);
        }
        if (!cand.active) {
            cand.start_ns.store(0, std::memory_order_relaxed);
            cand.end_ns.store(0, std::memory_order_relaxed);
            cand.bytes = meta.total_bytes;
            cand.is_fc = false;
            if (hipLaunchHostFunc(rs.dma_stream_.native_handle(), &dma_timing_start_cb, &cand) == hipSuccess) {
                tslot = &cand;
                ++rs.dma_timing_cursor_;
            }
        }
    }

    hipError_t err = hipMemcpyAsync(
        dst, src, static_cast<size_t>(meta.total_bytes),
        hipMemcpyHostToDevice, rs.dma_stream_.native_handle());
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "MuseGlimmerRunner: hipMemcpyAsync(overflow_ffn)", rs.device_id);
    }
    if (tslot != nullptr) {
        if (hipLaunchHostFunc(rs.dma_stream_.native_handle(), &dma_timing_end_cb, tslot) == hipSuccess) {
            tslot->active = true;
        }
    }
    if (dense_signal_seq > 0u && dense_signal_idx < RankState::kMaxDenseSyncSlots &&
        rs.dense_sync_pinned_.valid() && rs.dma_done_dev_ != nullptr) {
        auto* sync = rs.dense_sync_pinned_.host_as<RankState::DenseStreamSync>();
        sync->seq_copy_src[dense_signal_idx] = dense_signal_seq;
        std::atomic_thread_fence(std::memory_order_release);
        hipError_t serr = hipMemcpyAsync(
            rs.dma_done_dev_ + dense_signal_idx,
            &sync->seq_copy_src[dense_signal_idx],
            sizeof(uint64_t),
            hipMemcpyHostToDevice,
            rs.dma_stream_.native_handle());
        if (serr != hipSuccess) {
            return runtime::hip_error_status(serr, "MuseGlimmerRunner: hipMemcpyAsync(dense_sync_seq)", rs.device_id);
        }
    }
    if (record_done_event) {
        if (auto rec = rs.dma_done_events_[slot].record(rs.dma_stream_); !rec.ok()) {
            return rec;
        }
    }
    // Kick WDDM user-mode submission batching immediately so SDMA runs concurrently with GFX!
    rs.dma_stream_.flush();
    rs.staging_slot_busy_[slot] = true;
    dense_stream_h2d_bytes_ += meta.total_bytes;
    ++dense_stream_h2d_transfers_;
    return core::Status::Ok();
#endif
}

core::Status MuseGlimmerRunner::pre_prefetch_overflow_ffn_for_decode(RankState& rs) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)rs;
    return core::Status::Ok();
#else
    if (rs.overflow_ffn_meta.empty() || !use_async_staging_for_decode()) {
        return core::Status::Ok();
    }
    ensure_staging_lease(rs, /*for_decode=*/true);
    if (rs.staging_slots_ == 0u || rs.prefetched_first_ov_) {
        return core::Status::Ok();
    }

    const uint64_t dseq =
        (rs.staging_slots_ == 1u && rs.dense_sync_pinned_.valid() && rs.dma_done_dev_ != nullptr)
            ? (++rs.dense_sync_seq_)
            : 0u;

    // Collect first up to staging_slots_ overflow steps in schedule_ order
    uint32_t prefetched = 0u;
    for (size_t s = 0; s < schedule_.size() && prefetched < rs.staging_slots_; ++s) {
        const int32_t ov_idx = rs.layer_to_overflow_idx[schedule_[s].layer_idx];
        if (ov_idx >= 0) {
            if (auto st = enqueue_overflow_ffn_h2d(
                    rs, rs.overflow_ffn_meta[static_cast<size_t>(ov_idx)], prefetched,
                    (prefetched == 0u) ? dseq : 0u, 0u, /*wait_compute_event=*/true, /*record_done_event=*/true);
                !st.ok()) {
                return st;
            }
            ++prefetched;
        }
    }
    rs.prefetched_first_ov_  = (prefetched > 0u);
    rs.prefetched_dense_seq_ = (prefetched > 0u) ? dseq : 0u;
    return core::Status::Ok();
#endif
}

core::Status MuseGlimmerRunner::execute_single_gpu_staged_forward(
    RankState& rs,
    uint32_t T,
    uint32_t T_lm,
    uint32_t pos_base,
    uint32_t n_kv,
    bool allow_static_graph,
    bool run_lm_head,
    bool is_tree_verify,
    uint32_t n_tree_nodes,
    bool capture_taps,
    const SamplingConfig& sampling,
    uint32_t history_len,
    bool has_grammar_mask,
    uint32_t grammar_stride_words,
    uint32_t graph_aux,
    uint64_t step_seq,
    bool use_header_tap_bufs) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)rs; (void)T; (void)T_lm; (void)pos_base; (void)n_kv; (void)allow_static_graph;
    (void)run_lm_head; (void)is_tree_verify; (void)n_tree_nodes; (void)capture_taps;
    (void)sampling; (void)history_len; (void)has_grammar_mask; (void)grammar_stride_words;
    (void)graph_aux; (void)step_seq; (void)use_header_tap_bufs;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    auto dg = runtime::HipDeviceGuard::make(rs.device_id);
    if (!dg.ok()) {
        return dg.status();
    }
    auto& stream = tp_world_.stream(rs.rank);
    const runtime::StepParams* sp_dev = rs.step_params.device_ptr();
    bench::RooflineProfiler* prof = roofline_profiler_.is_enabled() ? &roofline_profiler_ : nullptr;
    const uint64_t norm_bytes = static_cast<uint64_t>(T) * spec_.hidden_size * (sizeof(float) + sizeof(uint16_t));

    // Build ordered schedule indices of overflow FFN steps
    struct OvScheduleEntry {
        size_t   sched_idx = 0u;
        uint32_t ov_idx    = 0u;
    };
    std::vector<OvScheduleEntry> ov_steps;
    ov_steps.reserve(rs.overflow_ffn_meta.size() * std::max<uint32_t>(1u, spec_.loop_config.loop_count));
    for (size_t s = 0; s < schedule_.size(); ++s) {
        const int32_t oi = rs.layer_to_overflow_idx[schedule_[s].layer_idx];
        if (oi >= 0) {
            ov_steps.push_back(OvScheduleEntry{s, static_cast<uint32_t>(oi)});
        }
    }
    if (ov_steps.empty() || rs.staging_slots_ == 0u || rs.staging_slot_ptr(0u) == nullptr) {
        return record_single_gpu_forward(
            rs, T, T_lm, pos_base, n_kv, true, run_lm_head, is_tree_verify,
            n_tree_nodes, capture_taps, sampling, history_len, has_grammar_mask,
            grammar_stride_words, step_seq, use_header_tap_bufs);
    }

    const uint32_t n_slots = rs.staging_slots_; // 1 or 2
    const uint32_t K       = static_cast<uint32_t>(ov_steps.size());
    const ActiveScratchView sv = active_scratch_view(rs, T);

    const size_t h_norm_bytes_for_fp8 = static_cast<size_t>(T) * spec_.hidden_size * sizeof(uint16_t);
    const bool mturn_fp8_base_ok =
        (T >= kernels::kGfx12NativeWmmaMinTokens) &&
        (spec_.hidden_size >= kernels::kTileCols) &&
        (spec_.hidden_size <= 8192u) &&
        ((spec_.hidden_size & (kernels::kTileCols - 1u)) == 0u) &&
        (load_cfg_.lora_hook == nullptr) &&
        !spec_.loop_config.is_active() &&
        kernels::is_gfx12_native_wmma_enabled() &&
        kernels::is_gfx12_device(rs.device_id) &&
        (sv.h_norm_f16 != nullptr) &&
        (h_norm_bytes_for_fp8 >= kernels::gfx12_act_fp8_required_bytes(T, spec_.hidden_size));
    uint8_t* const fused_x_fp8  = mturn_fp8_base_ok ? static_cast<uint8_t*>(sv.h_norm_f16) : nullptr;
    float*   const fused_sx_tok = mturn_fp8_base_ok
                                      ? reinterpret_cast<float*>(
                                            static_cast<uint8_t*>(sv.h_norm_f16) +
                                            kernels::gfx12_act_fp8_sx_offset(T, spec_.hidden_size))
                                      : nullptr;
    auto can_fuse_qkvg_fp8 = [&](size_t step_idx) noexcept -> bool {
        if (!mturn_fp8_base_ok || step_idx >= schedule_.size()) {
            return false;
        }
        const auto& l = rs.layers[schedule_[step_idx].layer_idx];
        if (!l.attn.has_local_work()) {
            return false;
        }
        const auto& aw = l.attn.weights();
        auto ok_q = [](kernels::QuantId q) noexcept {
            return kernels::is_gfx12_native_prefill_quant(q) && kernels::is_quant_compiled(q);
        };
        return ok_q(aw.W_q.quant) &&
               ok_q(aw.W_k.quant) &&
               ok_q(aw.W_v.quant) &&
               (!aw.has_gate || ok_q(aw.W_gate.quant));
    };
    auto can_fuse_swiglu_fp8 = [&](size_t step_idx) noexcept -> bool {
        if (!mturn_fp8_base_ok || step_idx >= schedule_.size()) {
            return false;
        }
        const auto& l = rs.layers[schedule_[step_idx].layer_idx];
        if (!l.ffn.has_local_work()) {
            return false;
        }
        const auto& fw = l.ffn.weights();
        return kernels::is_gfx12_native_prefill_quant(fw.W_gate.quant) &&
               kernels::is_quant_compiled(fw.W_gate.quant) &&
               kernels::is_gfx12_native_prefill_quant(fw.W_up.quant) &&
               kernels::is_quant_compiled(fw.W_up.quant);
    };

    // Prologue: check if single-graph coherent-SDMA fast path is eligible (1 WDDM GFX submit vs 13!)
    const bool use_single_graph_sdma =
        allow_static_graph && (prof == nullptr) && (n_slots == 1u) && (K >= 1u) &&
        (K < RankState::kMaxDenseSyncSlots) && rs.dense_sync_pinned_.valid() && (rs.dma_done_dev_ != nullptr);

    uint64_t single_graph_dseq = 0u;
    const uint32_t initial_prefetch = std::min<uint32_t>(n_slots, K);
    if (use_single_graph_sdma) {
        if (rs.prefetched_first_ov_ && rs.prefetched_dense_seq_ > 0u) {
            single_graph_dseq        = rs.prefetched_dense_seq_;
            rs.prefetched_first_ov_  = false;
            rs.prefetched_dense_seq_ = 0u;
        } else {
            rs.prefetched_first_ov_  = false;
            rs.prefetched_dense_seq_ = 0u;
            single_graph_dseq        = ++rs.dense_sync_seq_;
            if (auto st = enqueue_overflow_ffn_h2d(
                    rs, rs.overflow_ffn_meta[ov_steps[0].ov_idx], 0u,
                    single_graph_dseq, 0u, /*wait_compute_event=*/true, /*record_done_event=*/true);
                !st.ok()) {
                return st;
            }
        }
    } else if (rs.prefetched_first_ov_) {
        rs.prefetched_first_ov_  = false;
        rs.prefetched_dense_seq_ = 0u;
    } else {
        for (uint32_t p = 0u; p < initial_prefetch; ++p) {
            if (auto st = enqueue_overflow_ffn_h2d(
                    rs, rs.overflow_ffn_meta[ov_steps[p].ov_idx], p); !st.ok()) {
                return st;
            }
        }
    }

    auto make_staged_ffn_weights = [&](const OverflowFfnMeta& meta, uint32_t slot) noexcept {
        uint8_t* const slot_dev = static_cast<uint8_t*>(rs.staging_slot_ptr(slot));
        blocks::DenseFfnWeights w = meta.mapped_weights;
        w.W_gate.data = slot_dev + meta.gate_rel_off;
        w.W_up.data   = slot_dev + meta.up_rel_off;
        w.W_down.data = slot_dev + meta.down_rel_off;
        return w;
    };

    blocks::AttentionScratchBuffers asc{};
    asc.q_f16        = sv.q_f16;
    asc.k_f16        = sv.k_f16;
    asc.v_f16        = sv.v_f16;
    asc.gate_f16     = sv.gate_f16;
    asc.attn_out_f16 = sv.attn_out_f16;
    asc.gemm_scratch = sv.attn_gs;
    asc.gemm_bytes   = sv.attn_gs_b;
    asc.fa2_scratch  = rs.fa2_scratch;
    asc.fa2_bytes    = rs.fa2_scratch_b;

    auto emit_post_ffw_turn = [&](runtime::HipStream& st, size_t s) -> core::Status {
        const auto& step  = schedule_[s];
        const auto& layer = rs.layers[step.layer_idx];
        const float* next_pre_w = (s + 1u < schedule_.size())
                                      ? rs.layers[schedule_[s + 1u].layer_idx].pre_attn_norm.config().pre_norm_w_f32
                                      : rs.output_norm_w;
        const bool fuse_next_qkvg = (s + 1u < schedule_.size()) && can_fuse_qkvg_fp8(s + 1u);
        void* tap_f16 = nullptr;
        if (T <= max_batch_tokens_) {
            auto tap_it = tap_layer_to_slot_.find(step.layer_idx);
            if (tap_it != tap_layer_to_slot_.end() &&
                step.iter + 1u >= (spec_.loop_config.is_active() ? spec_.loop_config.loop_count : 1u)) {
                const bool use_hdr = use_header_tap_bufs && (T <= max_lm_tokens_) &&
                                     (tap_it->second < rs.header_tap_bufs_f16.size());
                if (use_hdr) {
                    tap_f16 = rs.header_tap_bufs_f16[tap_it->second];
                } else if (sv.use_prefill_taps && tap_it->second < rs.prefill_tap_bufs_f16.size()) {
                    tap_f16 = rs.prefill_tap_bufs_f16[tap_it->second];
                } else {
                    tap_f16 = rs.tap_bufs_f16[tap_it->second];
                }
            }
        }
        blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
            layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
        bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, st, bench::Phase::Norm, norm_bytes * 2u);
        return post_ffw_turn.forward_m_turn(
            st, sv.residual_f32, sv.sublayer_f32, fuse_next_qkvg ? nullptr : sv.h_norm_f16, T,
            sp_dev, tap_f16, nullptr, capture_taps, false,
            nullptr, false, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, false,
            fuse_next_qkvg ? fused_x_fp8 : nullptr, fuse_next_qkvg ? fused_sx_tok : nullptr);
    };

    auto emit_attn_and_post_attn = [&](runtime::HipStream& st, size_t s) -> core::Status {
        const auto& step        = schedule_[s];
        const auto& layer       = rs.layers[step.layer_idx];
        const auto& kvp         = rs.kv_pools.layer(step.kv_slot);
        const bool  fuse_qkvg   = can_fuse_qkvg_fp8(s);
        const bool  fuse_swiglu = can_fuse_swiglu_fp8(s);

        blocks::AttentionForwardInputs ain{};
        ain.x_norm_f16          = fuse_qkvg ? nullptr : sv.h_norm_f16;
        ain.out_partial_f32     = sv.sublayer_f32;
        ain.k_pool_dev          = kvp.k_pool_dev;
        ain.v_pool_dev          = kvp.v_pool_dev;
        ain.step_params_dev     = sp_dev;
        ain.block_table_dev     = kvp.is_swa ? rs.kv_pools.swa_block_table_dev()
                                             : rs.kv_pools.full_block_table_dev();
        ain.write_slots_dev     = rs.kv_pools.write_slots_dev();
        ain.positions_dev       = is_tree_verify ? rs.positions_dev : nullptr;
        ain.tree_mask_dev       = is_tree_verify ? rs.tree_mask_dev : nullptr;
        ain.T                   = T;
        ain.n_kv                = n_kv;
        ain.pos_base            = pos_base;
        const uint32_t fa2_bkt  = wmma_fa2_kv_bucket(T, n_kv);
        ain.max_n_kv_hint       = (kvp.far_k_pool_dev != nullptr)
                                      ? ((T <= 16u) ? spec_.max_ctx : 0u)
                                      : ((T >= 8u && T <= 16u)
                                             ? wmma_fa2_bucket_hint(fa2_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window)
                                             : ((T <= 16u) ? spec_.max_ctx : 0u));
        ain.split_k_override    = gemm_split_k_override_;
        ain.fa2_splits_override = (kvp.far_k_pool_dev != nullptr)
                                      ? 0u
                                      : select_wmma_fa2_splits_for_bucket(
                                            T, rs.kv_assign.q_head_count, spec_.head_dim, fa2_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window, rs.device_id);
        ain.lora_hook           = load_cfg_.lora_hook;
        ain.profiler            = prof;
        ain.x_fp8_prequant      = fuse_qkvg ? fused_x_fp8 : nullptr;
        ain.sx_tok_prequant     = fuse_qkvg ? fused_sx_tok : nullptr;
        ain.far_k_pool_dev      = kvp.far_k_pool_dev;
        ain.far_v_pool_dev      = kvp.far_v_pool_dev;
        ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
        ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;

        if (auto lcst = emit_loop_conditioning_before_step(rs, st, s, T, &sv); !lcst.ok()) {
            return lcst;
        }

        if (auto ast = layer.attn.forward_local(st, ain, asc); !ast.ok()) {
            return ast;
        }
        bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, st, bench::Phase::Norm, norm_bytes * 2u);
        return layer.post_attn_to_ffn.forward_m_turn(
            st, sv.residual_f32, sv.sublayer_f32, fuse_swiglu ? nullptr : sv.h_norm_f16, T,
            sp_dev, nullptr, nullptr, false, false,
            nullptr, false, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, false,
            fuse_swiglu ? fused_x_fp8 : nullptr, fuse_swiglu ? fused_sx_tok : nullptr);
    };

    const uint32_t fa2_bkt_seg    = wmma_fa2_kv_bucket(T, n_kv);
    const uint32_t seg_verify_aux = (is_tree_verify ? 1u : 0u) |
                                    ((n_slots & 3u) << 1u) |
                                    wmma_fa2_bucket_bits(fa2_bkt_seg) |
                                    (use_header_tap_bufs ? 16u : 0u);

    auto run_pre_seg_k = [&](runtime::HipStream& st, uint32_t k) -> core::Status {
        const size_t ov_s = ov_steps[k].sched_idx;
        if (k == 0u) {
            {
                bench::RooflineProfiler::ScopedGpuPhase p_emb(
                    prof, st, bench::Phase::Other, static_cast<uint64_t>(T) * spec_.hidden_size * sizeof(float));
                if (auto e = kernels::embed_lookup_repacked(
                        st, rs.W_embd, rs.active_tokens_dev, T, sv.residual_f32, 1.0f); !e.ok()) {
                    return e;
                }
                if (load_cfg_.lora_hook != nullptr) {
                    if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                            st, rs.active_tokens_dev, T, sv.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                        return lst;
                    }
                }
                if (auto vi = inject_image_embeddings_after_lookup(rs, st, T, sv.residual_f32); !vi.ok()) {
                    return vi;
                }
            }
            {
                const bool fuse_l0 = can_fuse_qkvg_fp8(0u);
                bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, st, bench::Phase::Norm, norm_bytes);
                if (auto n = rs.layers[schedule_[0].layer_idx].pre_attn_norm.forward_m_turn(
                        st, sv.residual_f32, nullptr, fuse_l0 ? nullptr : sv.h_norm_f16, T,
                        sp_dev, nullptr, nullptr, false, uses_muse_embed_norm(),
                        nullptr, false, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                        fuse_l0 ? fused_x_fp8 : nullptr, fuse_l0 ? fused_sx_tok : nullptr); !n.ok()) {
                    return n;
                }
            }
        } else {
            // Finish previous overflow layer's post_ffw_turn before starting intervening VRAM layers
            if (auto pf = emit_post_ffw_turn(st, ov_steps[k - 1u].sched_idx); !pf.ok()) {
                return pf;
            }
        }

        const size_t start_s = (k == 0u) ? 0u : (ov_steps[k - 1u].sched_idx + 1u);
        for (size_t s = start_s; s < ov_s; ++s) {
            if (auto ast = emit_attn_and_post_attn(st, s); !ast.ok()) {
                return ast;
            }
            const auto& layer       = rs.layers[schedule_[s].layer_idx];
            const bool  fuse_swiglu = can_fuse_swiglu_fp8(s);
            if (auto fst = layer.ffn.forward_local(
                    st, fuse_swiglu ? nullptr : sv.h_norm_f16, sv.ffn_hidden_f16, sv.sublayer_f32, T,
                    sv.ffn_swiglu_gs, sv.ffn_swiglu_gs_b, load_cfg_.lora_hook,
                    gemm_split_k_override_, prof, nullptr, nullptr,
                    sv.ffn_down_gs, sv.ffn_down_gs_b,
                    fuse_swiglu ? fused_x_fp8 : nullptr, fuse_swiglu ? fused_sx_tok : nullptr); !fst.ok()) {
                return fst;
            }
            if (auto pf = emit_post_ffw_turn(st, s); !pf.ok()) {
                return pf;
            }
        }

        // Execute overflow layer ov_s Attention + post_attn_to_ffn while its FFN finishes DMA!
        return emit_attn_and_post_attn(st, ov_s);
    };

    auto run_ffn_seg_k = [&](runtime::HipStream& st, uint32_t k, uint32_t slot) -> core::Status {
        const size_t ov_s       = ov_steps[k].sched_idx;
        const auto&  meta       = rs.overflow_ffn_meta[ov_steps[k].ov_idx];
        const auto&  layer      = rs.layers[schedule_[ov_s].layer_idx];
        const bool   fuse_swiglu = can_fuse_swiglu_fp8(ov_s);
        const blocks::DenseFfnWeights staged_w = make_staged_ffn_weights(meta, slot);
        return layer.ffn.forward_local_with_weights(
            st, staged_w, fuse_swiglu ? nullptr : sv.h_norm_f16, sv.ffn_hidden_f16, sv.sublayer_f32, T,
            sv.ffn_swiglu_gs, sv.ffn_swiglu_gs_b, load_cfg_.lora_hook,
            gemm_split_k_override_, prof, nullptr, nullptr,
            sv.ffn_down_gs, sv.ffn_down_gs_b,
            fuse_swiglu ? fused_x_fp8 : nullptr, fuse_swiglu ? fused_sx_tok : nullptr);
    };

    auto run_tail_seg = [&](runtime::HipStream& st) -> core::Status {
        const size_t last_ov_s = ov_steps.back().sched_idx;
        if (auto pf = emit_post_ffw_turn(st, last_ov_s); !pf.ok()) {
            return pf;
        }
        for (size_t s = last_ov_s + 1u; s < schedule_.size(); ++s) {
            if (auto ast = emit_attn_and_post_attn(st, s); !ast.ok()) {
                return ast;
            }
            const auto& layer       = rs.layers[schedule_[s].layer_idx];
            const bool  fuse_swiglu = can_fuse_swiglu_fp8(s);
            if (auto fst = layer.ffn.forward_local(
                    st, fuse_swiglu ? nullptr : sv.h_norm_f16, sv.ffn_hidden_f16, sv.sublayer_f32, T,
                    sv.ffn_swiglu_gs, sv.ffn_swiglu_gs_b, load_cfg_.lora_hook,
                    gemm_split_k_override_, prof, nullptr, nullptr,
                    sv.ffn_down_gs, sv.ffn_down_gs_b,
                    fuse_swiglu ? fused_x_fp8 : nullptr, fuse_swiglu ? fused_sx_tok : nullptr); !fst.ok()) {
                return fst;
            }
            if (auto pf = emit_post_ffw_turn(st, s); !pf.ok()) {
                return pf;
            }
        }

        if (!run_lm_head) {
            return core::Status::Ok();
        }

        const size_t lm_tok_offset = (T > T_lm) ? static_cast<size_t>(T - T_lm) : 0u;
        void* lm_in_f16 = static_cast<uint16_t*>(sv.h_norm_f16) + lm_tok_offset * spec_.hidden_size;

        blocks::LmHeadLocalInputs lmin{};
        lmin.residual_f32         = sv.residual_f32 + lm_tok_offset * spec_.hidden_size;
        lmin.norm_f16_buf         = lm_in_f16;
        lmin.logits_local_f32     = rs.logits_f32;
        lmin.vtopk_local_dev      = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
        lmin.gemm_scratch         = rs.gemm_scratch;
        lmin.gemm_scratch_bytes   = rs.gemm_scratch_b;
        lmin.vtopk_scratch        = rs.vtopk_scratch;
        lmin.vtopk_scratch_bytes  = rs.vtopk_scratch_b;
        lmin.step_params_dev      = sp_dev;
        lmin.grammar_bitmask_dev  = has_grammar_mask ? rs.grammar_mask_dev : nullptr;
        lmin.bitmask_stride_words = grammar_stride_words;
        const bool verify_sample = is_tree_verify || (n_tree_nodes > 1u);
        lmin.T                      = T_lm;
        lmin.skip_norm              = true;
        lmin.preserve_scaled_logits = load_cfg_.capture_full_logits || !verify_sample;
        lmin.split_k_override       = (rs.compact_dense_scratch && rs.lm_head.config().vocab_local >= 8192u)
                                          ? 0u
                                          : gemm_split_k_override_;
        lmin.lora_hook            = load_cfg_.lora_hook;
        lmin.profiler             = prof;

        if (auto st_lm = rs.lm_head.forward_local_logits_and_vtopk(st, lmin); !st_lm.ok()) {
            return st_lm;
        }

        kernels::DfsSampleParams sp{};
        sp.vtopk_dev          = rs.vtopk_local_pinned.device_as<const kernels::VTopKRow>();
        sp.draft_tokens_dev   = verify_sample ? (rs.active_tokens_dev + lm_tok_offset) : nullptr;
        sp.tree_parent_dev    = verify_sample ? rs.tree_parent_dev : nullptr;
        sp.draft_probs_dev    = verify_sample ? rs.draft_probs_dev : nullptr;
        sp.history_tokens_dev = (history_len > 0u) ? rs.history_tokens_dev : nullptr;
        sp.step_params_dev    = sp_dev;
        sp.mailbox_dev        = mailbox_.device_ptr();
        sp.step_seq           = step_seq;
        sp.T                  = T_lm;
        sp.n_nodes            = verify_sample ? n_tree_nodes : 1u;
        sp.history_len        = history_len;
        sp.temperature        = sampling.temperature;
        sp.top_k              = sampling.top_k;
        sp.top_p              = sampling.top_p;
        sp.min_p              = sampling.min_p;
        sp.typical_p          = sampling.typical_p;
        sp.repeat_penalty     = sampling.repeat_penalty;
        sp.presence_penalty   = sampling.presence_penalty;
        sp.frequency_penalty  = sampling.frequency_penalty;
        sp.rng_seed           = sampling.rng_seed;
        sp.rng_counter        = sampling.rng_counter;

        bench::RooflineProfiler::ScopedGpuPhase p_samp(
            prof, st, bench::Phase::Sample, static_cast<uint64_t>(T_lm) * sizeof(kernels::VTopKRow));
        return blocks::LmHeadBlock::merge_ranks_and_sample(st, nullptr, 1u, nullptr, sp);
    };

    const bool want_fc_overlap_slot0 =
        capture_taps && run_lm_head && !use_header_tap_bufs &&
        (T <= max_lm_tokens_) && (drafter_ != nullptr) &&
        (drafter_->host_fc_src_ptr() != nullptr) &&
        (drafter_->host_fc_bytes() > 0u) &&
        (drafter_->host_fc_stage_dst_ptr() != nullptr) &&
        (drafter_->host_fc_stage_dst_ptr() == rs.staging_slot_ptr(0u));
    const uint64_t slot0_cap = rs.staging_uses_prefill_slab_
                                   ? rs.prefill_slab_bytes_
                                   : rs.staging_slot_stride_;
    const bool can_stage_fc_slot0 = want_fc_overlap_slot0 && (slot0_cap >= drafter_->host_fc_bytes());

    auto enqueue_fc_h2d_slot0 = [&](bool wait_compute_event, uint64_t fc_dseq, uint32_t fc_didx) -> core::Status {
        if (wait_compute_event) {
            if (auto ws = rs.dma_stream_.wait(rs.compute_done_events_[0]); !ws.ok()) {
                return ws;
            }
        }
        RankState::DmaTimingSlot* fc_tslot = nullptr;
        if (dma_timing_enabled_ && rs.dma_timing_slots_ != nullptr) {
            auto& cand = rs.dma_timing_slots_[rs.dma_timing_cursor_ % RankState::kMaxDmaTimingSlots];
            if (cand.active) {
                flush_dma_timing(false);
            }
            if (!cand.active) {
                cand.start_ns.store(0, std::memory_order_relaxed);
                cand.end_ns.store(0, std::memory_order_relaxed);
                cand.bytes = drafter_->host_fc_bytes();
                cand.is_fc = true;
                if (hipLaunchHostFunc(rs.dma_stream_.native_handle(), &dma_timing_start_cb, &cand) == hipSuccess) {
                    fc_tslot = &cand;
                    ++rs.dma_timing_cursor_;
                }
            }
        }
        hipError_t cerr = hipMemcpyAsync(
            drafter_->host_fc_stage_dst_ptr(),
            drafter_->host_fc_src_ptr(),
            static_cast<size_t>(drafter_->host_fc_bytes()),
            hipMemcpyHostToDevice,
            rs.dma_stream_.native_handle());
        if (cerr != hipSuccess) {
            return runtime::hip_error_status(cerr, "MuseGlimmerRunner: hipMemcpyAsync(fc_weight_stage)", rs.device_id);
        }
        if (fc_tslot != nullptr) {
            if (hipLaunchHostFunc(rs.dma_stream_.native_handle(), &dma_timing_end_cb, fc_tslot) == hipSuccess) {
                fc_tslot->active = true;
            }
        }
        if (fc_dseq > 0u && fc_didx < RankState::kMaxDenseSyncSlots &&
            rs.dense_sync_pinned_.valid() && rs.dma_done_dev_ != nullptr) {
            auto* sync = rs.dense_sync_pinned_.host_as<RankState::DenseStreamSync>();
            sync->seq_copy_src[fc_didx] = fc_dseq;
            std::atomic_thread_fence(std::memory_order_release);
            hipError_t s1 = hipMemcpyAsync(
                rs.dma_done_dev_ + fc_didx,
                &sync->seq_copy_src[fc_didx],
                sizeof(uint64_t),
                hipMemcpyHostToDevice,
                rs.dma_stream_.native_handle());
            if (s1 != hipSuccess) {
                return runtime::hip_error_status(s1, "MuseGlimmerRunner: hipMemcpyAsync(fc_sync_h2d)", rs.device_id);
            }
            hipError_t s2 = hipMemcpyAsync(
                &sync->dma_done_host[fc_didx],
                rs.dma_done_dev_ + fc_didx,
                sizeof(uint64_t),
                hipMemcpyDeviceToHost,
                rs.dma_stream_.native_handle());
            if (s2 != hipSuccess) {
                return runtime::hip_error_status(s2, "MuseGlimmerRunner: hipMemcpyAsync(fc_sync_d2h)", rs.device_id);
            }
        }
        dense_stream_h2d_bytes_ += drafter_->host_fc_bytes();
        ++dense_stream_h2d_transfers_;
        if (auto rec_fc = rs.dma_done_events_[0].record(rs.dma_stream_); !rec_fc.ok()) {
            return rec_fc;
        }
        rs.dma_stream_.flush();
        rs.staging_slot_busy_[0] = true;
        rs.fc_staged_in_slot0_   = true;
        rs.fc_staged_ptr_        = drafter_->host_fc_stage_dst_ptr();
        rs.fc_staged_dense_seq_  = fc_dseq;
        rs.fc_staged_dense_slot_ = fc_didx;
        return core::Status::Ok();
    };

    // Fast Single-Graph Coherent-SDMA Path:
    //   Collapses ALL (2*K + 1) target HIP Graphs + K cross-stream event waits into ONE single
    //   52-layer+LM-Head HIP Graph, synchronized with async SDMA H2D via coherent system-scope flags!
    //   Eliminates ~1.0 ms of WDDM command-buffer submission & event bubbles on Windows RX 9070 XT.
    if (use_single_graph_sdma) {
        auto* sync_host = rs.dense_sync_pinned_.host_as<RankState::DenseStreamSync>();
        auto* sync_dev  = rs.dense_sync_pinned_.device_as<RankState::DenseStreamSync>();
        const bool verify_sample = is_tree_verify || (n_tree_nodes > 1u);
        const uint32_t whole_aux =
            graph_aux |
            (verify_sample ? 4u : 0u) |
            (run_lm_head ? 32u : 0u) |
            (is_tree_verify ? 64u : 0u);
        const runtime::GraphKey whole_key{kGraphTagDenseStreamWhole, T, whole_aux};

        auto record_whole_staged = [&](runtime::HipStream& st) -> core::Status {
            for (uint32_t k = 0u; k < K; ++k) {
                if (auto ps = run_pre_seg_k(st, k); !ps.ok()) {
                    return ps;
                }
                if (auto ws = kernels::launch_dense_stream_wait_dma(
                        st, rs.dma_done_dev_ + k, &sync_dev->target_seq); !ws.ok()) {
                    return ws;
                }
                if (auto fs = run_ffn_seg_k(st, k, 0u); !fs.ok()) {
                    return fs;
                }
                if (auto ss = kernels::launch_dense_stream_signal_compute(
                        st, &sync_dev->comp_done[k], &sync_dev->target_seq); !ss.ok()) {
                    return ss;
                }
            }
            return run_tail_seg(st);
        };

        if (auto cap_st = rs.graph_cache.capture_if_missing(whole_key, stream, record_whole_staged); cap_st.ok()) {
            sync_host->target_seq = single_graph_dseq;
            std::atomic_thread_fence(std::memory_order_release);

            if (auto l_st = rs.graph_cache.launch_cached(whole_key, stream); !l_st.ok()) {
                return l_st;
            }
            stream.flush();

            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            for (uint32_t k = 0u; k < K; ++k) {
                const auto* comp_ptr = reinterpret_cast<const volatile uint64_t*>(&sync_host->comp_done[k]);
                uint32_t spins = 0u;
                while (*comp_ptr < single_graph_dseq) {
                    if ((++spins & 4095u) == 0u) {
                        if (std::chrono::steady_clock::now() >= deadline) {
                            return core::Status::Error(
                                core::ErrorCode::InternalError,
                                "execute_single_gpu_staged_forward: timed out waiting for coherent comp_done");
                        }
                        std::this_thread::yield();
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);

                if (k + 1u < K) {
                    if (auto h2d = enqueue_overflow_ffn_h2d(
                            rs, rs.overflow_ffn_meta[ov_steps[k + 1u].ov_idx], 0u,
                            single_graph_dseq, k + 1u,
                            /*wait_compute_event=*/false,
                            /*record_done_event=*/false); !h2d.ok()) {
                        return h2d;
                    }
                } else if (can_stage_fc_slot0) {
                    if (auto fc_st = enqueue_fc_h2d_slot0(
                            /*wait_compute_event=*/false, single_graph_dseq, K); !fc_st.ok()) {
                        return fc_st;
                    }
                } else {
                    rs.staging_slot_busy_[0] = false;
                }
            }
            return core::Status::Ok();
        }
    }

    // Segmented Fallback Path (--no-graphs, --profile-roofline, 2-slot staging, or K >= 16):
    // Execute K overlapped segments: [Pre-segment k] -> wait(dma_done[slot]) -> [FFN k] -> record(compute_done[slot]) -> H2D(k + n_slots)
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t slot = (n_slots == 2u) ? (k & 1u) : 0u;

        if (allow_static_graph) {
            const runtime::GraphKey pre_key{kGraphTagDenseStreamPreBase + k, T, seg_verify_aux};
            if (auto g = rs.graph_cache.execute_or_capture(
                    pre_key, stream, [&](runtime::HipStream& st) { return run_pre_seg_k(st, k); }); !g.ok()) {
                return g;
            }
        } else {
            if (auto g = run_pre_seg_k(stream, k); !g.ok()) {
                return g;
            }
        }

        // Wait purely on GPU stream for SDMA H2D of this overflow layer into `slot` (ZERO hipStreamSynchronize!)
        if (auto ws = stream.wait(rs.dma_done_events_[slot]); !ws.ok()) {
            return ws;
        }

        if (allow_static_graph) {
            const runtime::GraphKey ffn_key{kGraphTagDenseStreamFfnBase + k, T, slot};
            if (auto g = rs.graph_cache.execute_or_capture(
                    ffn_key, stream, [&](runtime::HipStream& st) { return run_ffn_seg_k(st, k, slot); }); !g.ok()) {
                return g;
            }
        } else {
            if (auto g = run_ffn_seg_k(stream, k, slot); !g.ok()) {
                return g;
            }
        }

        // Release `slot` immediately after FFN compute so SDMA can start copying `ov[k + n_slots]`!
        if (auto rec = rs.compute_done_events_[slot].record(stream); !rec.ok()) {
            return rec;
        }
        stream.flush();

        if (k + n_slots < K) {
            const uint32_t next_k = k + n_slots;
            if (auto h2d = enqueue_overflow_ffn_h2d(
                    rs, rs.overflow_ffn_meta[ov_steps[next_k].ov_idx], slot); !h2d.ok()) {
                return h2d;
            }
        } else if (k + 1u == K && slot == 0u && can_stage_fc_slot0) {
            // WP 1C.4: Overlap host-pinned DFlash2 fc.weight (~121 MiB = 2.4 ms H2D) with tail
            // VRAM layers + LM Head (~3.4 ms) so ingest_taps reads fc.weight at full GDDR6 speed!
            if (auto fc_st = enqueue_fc_h2d_slot0(/*wait_compute_event=*/true, 0u, 0u); !fc_st.ok()) {
                return fc_st;
            }
        }
    }

    if (allow_static_graph) {
        const runtime::GraphKey tail_key{
            kGraphTagDenseStreamTail,
            T,
            graph_aux | (is_tree_verify ? 4u : 0u)};
        return rs.graph_cache.execute_or_capture(tail_key, stream, run_tail_seg);
    }
    return run_tail_seg(stream);
#endif
}

core::Status MuseGlimmerRunner::execute_single_gpu_tail_staged_prefill(
    RankState& rs,
    const runtime::PrefillSlabTailStagePlan& plan,
    uint32_t T,
    uint32_t T_lm,
    uint32_t pos_base,
    uint32_t n_kv,
    bool run_lm_head,
    bool is_tree_verify,
    uint32_t n_tree_nodes,
    bool capture_taps,
    const SamplingConfig& sampling,
    uint32_t history_len,
    bool has_grammar_mask,
    uint32_t grammar_stride_words,
    uint64_t step_seq,
    bool use_header_tap_bufs) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)rs; (void)plan; (void)T; (void)T_lm; (void)pos_base; (void)n_kv;
    (void)run_lm_head; (void)is_tree_verify; (void)n_tree_nodes; (void)capture_taps;
    (void)sampling; (void)history_len; (void)has_grammar_mask; (void)grammar_stride_words;
    (void)step_seq; (void)use_header_tap_bufs;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    if (plan.mode == runtime::PrefillTailStageMode::None ||
        rs.prefill_slab_dev_ == nullptr ||
        plan.active_layout.total_bytes > plan.stage_offset ||
        plan.stage_offset > rs.prefill_slab_bytes_ ||
        (rs.prefill_slab_bytes_ - plan.stage_offset) < plan.stage_capacity) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "execute_single_gpu_tail_staged_prefill: invalid non-overlapping tail stage plan");
    }

    auto dg = runtime::HipDeviceGuard::make(rs.device_id);
    if (!dg.ok()) {
        return dg.status();
    }
    auto& stream = tp_world_.stream(rs.rank);
    const runtime::StepParams* sp_dev = rs.step_params.device_ptr();
    bench::RooflineProfiler* prof = roofline_profiler_.is_enabled() ? &roofline_profiler_ : nullptr;
    const uint64_t norm_bytes = static_cast<uint64_t>(T) * spec_.hidden_size * (sizeof(float) + sizeof(uint16_t));

    struct OvScheduleEntry {
        size_t   sched_idx = 0u;
        uint32_t ov_idx    = 0u;
    };
    std::vector<OvScheduleEntry> ov_steps;
    ov_steps.reserve(rs.overflow_ffn_meta.size() * std::max<uint32_t>(1u, spec_.loop_config.loop_count));
    for (size_t s = 0; s < schedule_.size(); ++s) {
        const int32_t oi = rs.layer_to_overflow_idx[schedule_[s].layer_idx];
        if (oi >= 0) {
            ov_steps.push_back(OvScheduleEntry{s, static_cast<uint32_t>(oi)});
        }
    }
    if (ov_steps.empty()) {
        return record_single_gpu_forward(
            rs, T, T_lm, pos_base, n_kv, true, run_lm_head, is_tree_verify,
            n_tree_nodes, capture_taps, sampling, history_len, has_grammar_mask,
            grammar_stride_words, step_seq, use_header_tap_bufs);
    }

    const ActiveScratchView sv = active_scratch_view(rs, T, &plan.active_layout);
    uint8_t* const stage_dst   = static_cast<uint8_t*>(rs.prefill_slab_dev_) + plan.stage_offset;
    const uint8_t* const host_base = rs.host_ffn_pinned_.host_as<const uint8_t>();

    const size_t h_norm_bytes_for_fp8 = static_cast<size_t>(T) * spec_.hidden_size * sizeof(uint16_t);
    const bool mturn_fp8_base_ok =
        (T >= kernels::kGfx12NativeWmmaMinTokens) &&
        (spec_.hidden_size >= kernels::kTileCols) &&
        (spec_.hidden_size <= 8192u) &&
        ((spec_.hidden_size & (kernels::kTileCols - 1u)) == 0u) &&
        (load_cfg_.lora_hook == nullptr) &&
        !spec_.loop_config.is_active() &&
        kernels::is_gfx12_native_wmma_enabled() &&
        kernels::is_gfx12_device(rs.device_id) &&
        (sv.h_norm_f16 != nullptr) &&
        (h_norm_bytes_for_fp8 >= kernels::gfx12_act_fp8_required_bytes(T, spec_.hidden_size));
    uint8_t* const fused_x_fp8  = mturn_fp8_base_ok ? static_cast<uint8_t*>(sv.h_norm_f16) : nullptr;
    float*   const fused_sx_tok = mturn_fp8_base_ok
                                      ? reinterpret_cast<float*>(
                                            static_cast<uint8_t*>(sv.h_norm_f16) +
                                            kernels::gfx12_act_fp8_sx_offset(T, spec_.hidden_size))
                                      : nullptr;
    auto can_fuse_qkvg_fp8 = [&](size_t step_idx) noexcept -> bool {
        if (!mturn_fp8_base_ok || step_idx >= schedule_.size()) {
            return false;
        }
        const auto& l = rs.layers[schedule_[step_idx].layer_idx];
        if (!l.attn.has_local_work()) {
            return false;
        }
        const auto& aw = l.attn.weights();
        auto ok_q = [](kernels::QuantId q) noexcept {
            return kernels::is_gfx12_native_prefill_quant(q) && kernels::is_quant_compiled(q);
        };
        return ok_q(aw.W_q.quant) &&
               ok_q(aw.W_k.quant) &&
               ok_q(aw.W_v.quant) &&
               (!aw.has_gate || ok_q(aw.W_gate.quant));
    };
    auto can_fuse_swiglu_fp8 = [&](size_t step_idx) noexcept -> bool {
        if (!mturn_fp8_base_ok || step_idx >= schedule_.size()) {
            return false;
        }
        const auto& l = rs.layers[schedule_[step_idx].layer_idx];
        if (!l.ffn.has_local_work()) {
            return false;
        }
        const auto& fw = l.ffn.weights();
        return kernels::is_gfx12_native_prefill_quant(fw.W_gate.quant) &&
               kernels::is_quant_compiled(fw.W_gate.quant) &&
               kernels::is_gfx12_native_prefill_quant(fw.W_up.quant) &&
               kernels::is_quant_compiled(fw.W_up.quant);
    };

    auto enqueue_tail_h2d = [&](uint64_t host_off, uint64_t bytes, uint32_t ev_idx) -> core::Status {
        if (bytes == 0u || bytes > plan.stage_capacity ||
            plan.stage_offset + bytes > rs.prefill_slab_bytes_) {
            return core::Status::Error(
                core::ErrorCode::InternalError,
                "execute_single_gpu_tail_staged_prefill: H2D transfer exceeds upper tail bounds");
        }
        if (rs.staging_slot_busy_[0]) {
            if (auto ws = rs.dma_stream_.wait(rs.compute_done_events_[0]); !ws.ok()) {
                return ws;
            }
        }
        rs.fc_staged_in_slot0_ = false;
        rs.fc_staged_ptr_      = nullptr;
        const hipError_t err = hipMemcpyAsync(
            stage_dst,
            host_base + host_off,
            static_cast<size_t>(bytes),
            hipMemcpyHostToDevice,
            rs.dma_stream_.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "MuseGlimmerRunner: hipMemcpyAsync(prefill_overflow_ffn)", rs.device_id);
        }
        if (auto rec = rs.dma_done_events_[ev_idx].record(rs.dma_stream_); !rec.ok()) {
            return rec;
        }
        rs.dma_stream_.flush();
        rs.staging_slot_busy_[0] = true;
        dense_stream_h2d_bytes_ += bytes;
        ++dense_stream_h2d_transfers_;
        return core::Status::Ok();
    };

    auto enqueue_ov_initial = [&](const OverflowFfnMeta& meta) -> core::Status {
        if (plan.mode == runtime::PrefillTailStageMode::FullLayer) {
            return enqueue_tail_h2d(meta.host_offset, meta.total_bytes, 0u);
        }
        if (plan.mode == runtime::PrefillTailStageMode::GateUpThenDown) {
            return enqueue_tail_h2d(meta.host_offset, meta.down_rel_off, 0u);
        }
        return enqueue_tail_h2d(
            meta.host_offset + meta.down_rel_off,
            meta.total_bytes - meta.down_rel_off,
            0u);
    };

    // Prologue: kick off initial overflow layer prefetch BEFORE Layer 0 compute begins!
    if (auto st = enqueue_ov_initial(rs.overflow_ffn_meta[ov_steps[0].ov_idx]); !st.ok()) {
        return st;
    }

    blocks::AttentionScratchBuffers asc{};
    asc.q_f16        = sv.q_f16;
    asc.k_f16        = sv.k_f16;
    asc.v_f16        = sv.v_f16;
    asc.gate_f16     = sv.gate_f16;
    asc.attn_out_f16 = sv.attn_out_f16;
    asc.gemm_scratch = sv.attn_gs;
    asc.gemm_bytes   = sv.attn_gs_b;
    asc.fa2_scratch  = rs.fa2_scratch;
    asc.fa2_bytes    = rs.fa2_scratch_b;

    auto emit_post_ffw_turn = [&](size_t s) -> core::Status {
        const auto& step  = schedule_[s];
        const auto& layer = rs.layers[step.layer_idx];
        const float* next_pre_w = (s + 1u < schedule_.size())
                                      ? rs.layers[schedule_[s + 1u].layer_idx].pre_attn_norm.config().pre_norm_w_f32
                                      : rs.output_norm_w;
        const bool fuse_next_qkvg = (s + 1u < schedule_.size()) && can_fuse_qkvg_fp8(s + 1u);
        void* tap_f16 = nullptr;
        if (T <= max_batch_tokens_) {
            auto tap_it = tap_layer_to_slot_.find(step.layer_idx);
            if (tap_it != tap_layer_to_slot_.end() &&
                step.iter + 1u >= (spec_.loop_config.is_active() ? spec_.loop_config.loop_count : 1u)) {
                const bool use_hdr = use_header_tap_bufs && (T <= max_lm_tokens_) &&
                                     (tap_it->second < rs.header_tap_bufs_f16.size());
                if (use_hdr) {
                    tap_f16 = rs.header_tap_bufs_f16[tap_it->second];
                } else if (sv.use_prefill_taps && tap_it->second < rs.prefill_tap_bufs_f16.size()) {
                    tap_f16 = rs.prefill_tap_bufs_f16[tap_it->second];
                } else {
                    tap_f16 = rs.tap_bufs_f16[tap_it->second];
                }
            }
        }
        blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
            layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
        bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, stream, bench::Phase::Norm, norm_bytes * 2u);
        return post_ffw_turn.forward_m_turn(
            stream, sv.residual_f32, sv.sublayer_f32, fuse_next_qkvg ? nullptr : sv.h_norm_f16, T,
            sp_dev, tap_f16, nullptr, capture_taps, false,
            nullptr, false, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, false,
            fuse_next_qkvg ? fused_x_fp8 : nullptr, fuse_next_qkvg ? fused_sx_tok : nullptr);
    };

    auto emit_attn_and_post_attn = [&](size_t s) -> core::Status {
        const auto& step        = schedule_[s];
        const auto& layer       = rs.layers[step.layer_idx];
        const auto& kvp         = rs.kv_pools.layer(step.kv_slot);
        const bool  fuse_qkvg   = can_fuse_qkvg_fp8(s);
        const bool  fuse_swiglu = can_fuse_swiglu_fp8(s);

        blocks::AttentionForwardInputs ain{};
        ain.x_norm_f16          = fuse_qkvg ? nullptr : sv.h_norm_f16;
        ain.out_partial_f32     = sv.sublayer_f32;
        ain.k_pool_dev          = kvp.k_pool_dev;
        ain.v_pool_dev          = kvp.v_pool_dev;
        ain.step_params_dev     = sp_dev;
        ain.block_table_dev     = kvp.is_swa ? rs.kv_pools.swa_block_table_dev()
                                             : rs.kv_pools.full_block_table_dev();
        ain.write_slots_dev     = rs.kv_pools.write_slots_dev();
        ain.positions_dev       = is_tree_verify ? rs.positions_dev : nullptr;
        ain.tree_mask_dev       = is_tree_verify ? rs.tree_mask_dev : nullptr;
        ain.T                   = T;
        ain.n_kv                = n_kv;
        ain.pos_base            = pos_base;
        const uint32_t fa2_bkt  = wmma_fa2_kv_bucket(T, n_kv);
        ain.max_n_kv_hint       = (kvp.far_k_pool_dev != nullptr)
                                      ? ((T <= 16u) ? spec_.max_ctx : 0u)
                                      : ((T >= 8u && T <= 16u)
                                             ? wmma_fa2_bucket_hint(fa2_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window)
                                             : ((T <= 16u) ? spec_.max_ctx : 0u));
        ain.split_k_override    = gemm_split_k_override_;
        ain.fa2_splits_override = (kvp.far_k_pool_dev != nullptr)
                                      ? 0u
                                      : select_wmma_fa2_splits_for_bucket(
                                            T, rs.kv_assign.q_head_count, spec_.head_dim, fa2_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window, rs.device_id);
        ain.lora_hook           = load_cfg_.lora_hook;
        ain.profiler            = prof;
        ain.x_fp8_prequant      = fuse_qkvg ? fused_x_fp8 : nullptr;
        ain.sx_tok_prequant     = fuse_qkvg ? fused_sx_tok : nullptr;
        ain.far_k_pool_dev      = kvp.far_k_pool_dev;
        ain.far_v_pool_dev      = kvp.far_v_pool_dev;
        ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
        ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;

        if (auto lcst = emit_loop_conditioning_before_step(rs, stream, s, T, &sv); !lcst.ok()) {
            return lcst;
        }
        if (auto ast = layer.attn.forward_local(stream, ain, asc); !ast.ok()) {
            return ast;
        }
        bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, stream, bench::Phase::Norm, norm_bytes * 2u);
        return layer.post_attn_to_ffn.forward_m_turn(
            stream, sv.residual_f32, sv.sublayer_f32, fuse_swiglu ? nullptr : sv.h_norm_f16, T,
            sp_dev, nullptr, nullptr, false, false,
            nullptr, false, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, false,
            fuse_swiglu ? fused_x_fp8 : nullptr, fuse_swiglu ? fused_sx_tok : nullptr);
    };

    const uint32_t K = static_cast<uint32_t>(ov_steps.size());
    for (uint32_t k = 0u; k < K; ++k) {
        const size_t ov_s = ov_steps[k].sched_idx;
        const auto& meta  = rs.overflow_ffn_meta[ov_steps[k].ov_idx];

        // 1. Pre-segment: intervening VRAM layers + overflow layer Attention
        if (k == 0u) {
            {
                bench::RooflineProfiler::ScopedGpuPhase p_emb(
                    prof, stream, bench::Phase::Other, static_cast<uint64_t>(T) * spec_.hidden_size * sizeof(float));
                if (auto e = kernels::embed_lookup_repacked(
                        stream, rs.W_embd, rs.active_tokens_dev, T, sv.residual_f32, 1.0f); !e.ok()) {
                    return e;
                }
                if (load_cfg_.lora_hook != nullptr) {
                    if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                            stream, rs.active_tokens_dev, T, sv.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                        return lst;
                    }
                }
                if (auto vi = inject_image_embeddings_after_lookup(rs, stream, T, sv.residual_f32); !vi.ok()) {
                    return vi;
                }
            }
            {
                const bool fuse_l0 = can_fuse_qkvg_fp8(0u);
                bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, stream, bench::Phase::Norm, norm_bytes);
                if (auto n = rs.layers[schedule_[0].layer_idx].pre_attn_norm.forward_m_turn(
                        stream, sv.residual_f32, nullptr, fuse_l0 ? nullptr : sv.h_norm_f16, T,
                        sp_dev, nullptr, nullptr, false, uses_muse_embed_norm(),
                        nullptr, false, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                        fuse_l0 ? fused_x_fp8 : nullptr, fuse_l0 ? fused_sx_tok : nullptr); !n.ok()) {
                    return n;
                }
            }
        } else {
            if (auto pf = emit_post_ffw_turn(ov_steps[k - 1u].sched_idx); !pf.ok()) {
                return pf;
            }
        }

        const size_t start_s = (k == 0u) ? 0u : (ov_steps[k - 1u].sched_idx + 1u);
        for (size_t s = start_s; s < ov_s; ++s) {
            if (auto ast = emit_attn_and_post_attn(s); !ast.ok()) {
                return ast;
            }
            const auto& layer       = rs.layers[schedule_[s].layer_idx];
            const bool  fuse_swiglu = can_fuse_swiglu_fp8(s);
            if (auto fst = layer.ffn.forward_local(
                    stream, fuse_swiglu ? nullptr : sv.h_norm_f16, sv.ffn_hidden_f16, sv.sublayer_f32, T,
                    sv.ffn_swiglu_gs, sv.ffn_swiglu_gs_b, load_cfg_.lora_hook,
                    gemm_split_k_override_, prof, nullptr, nullptr,
                    sv.ffn_down_gs, sv.ffn_down_gs_b,
                    fuse_swiglu ? fused_x_fp8 : nullptr, fuse_swiglu ? fused_sx_tok : nullptr); !fst.ok()) {
                return fst;
            }
            if (auto pf = emit_post_ffw_turn(s); !pf.ok()) {
                return pf;
            }
        }
        if (auto ast = emit_attn_and_post_attn(ov_s); !ast.ok()) {
            return ast;
        }

        // 2. Overflow FFN staged inside upper tail [plan.stage_offset, prefill_slab_bytes_)
        const auto& ov_layer       = rs.layers[schedule_[ov_s].layer_idx];
        const bool  ov_fuse_swiglu = can_fuse_swiglu_fp8(ov_s);
        if (plan.mode == runtime::PrefillTailStageMode::FullLayer) {
            if (auto ws = stream.wait(rs.dma_done_events_[0]); !ws.ok()) {
                return ws;
            }
            blocks::DenseFfnWeights staged_w = meta.mapped_weights;
            staged_w.W_gate.data = stage_dst + meta.gate_rel_off;
            staged_w.W_up.data   = stage_dst + meta.up_rel_off;
            staged_w.W_down.data = stage_dst + meta.down_rel_off;
            if (auto fst = ov_layer.ffn.forward_local_with_weights(
                    stream, staged_w, ov_fuse_swiglu ? nullptr : sv.h_norm_f16, sv.ffn_hidden_f16, sv.sublayer_f32, T,
                    sv.ffn_swiglu_gs, sv.ffn_swiglu_gs_b, load_cfg_.lora_hook,
                    gemm_split_k_override_, prof, nullptr, nullptr,
                    sv.ffn_down_gs, sv.ffn_down_gs_b,
                    ov_fuse_swiglu ? fused_x_fp8 : nullptr, ov_fuse_swiglu ? fused_sx_tok : nullptr); !fst.ok()) {
                return fst;
            }
        } else if (plan.mode == runtime::PrefillTailStageMode::GateUpThenDown) {
            // Phase A: SwiGLU using pre-overlapped VRAM-staged [W_gate | W_up]
            if (auto ws = stream.wait(rs.dma_done_events_[0]); !ws.ok()) {
                return ws;
            }
            kernels::WeightTensor w_gate = meta.mapped_weights.W_gate;
            kernels::WeightTensor w_up   = meta.mapped_weights.W_up;
            w_gate.data = stage_dst + meta.gate_rel_off;
            w_up.data   = stage_dst + meta.up_rel_off;
            if (auto sst = ov_layer.ffn.forward_swiglu_with_weights(
                    stream, w_gate, w_up, ov_fuse_swiglu ? nullptr : sv.h_norm_f16, sv.ffn_hidden_f16, T,
                    sv.ffn_swiglu_gs, sv.ffn_swiglu_gs_b, gemm_split_k_override_, prof,
                    ov_fuse_swiglu ? fused_x_fp8 : nullptr, ov_fuse_swiglu ? fused_sx_tok : nullptr,
                    load_cfg_.lora_hook); !sst.ok()) {
                return sst;
            }
            // Phase B: release tail buffer after SwiGLU, stage W_down, then run VRAM-speed W_down
            if (auto rec = rs.compute_done_events_[0].record(stream); !rec.ok()) {
                return rec;
            }
            stream.flush();
            if (auto h2d = enqueue_tail_h2d(
                    meta.host_offset + meta.down_rel_off,
                    meta.total_bytes - meta.down_rel_off,
                    1u); !h2d.ok()) {
                return h2d;
            }
            if (auto ws = stream.wait(rs.dma_done_events_[1]); !ws.ok()) {
                return ws;
            }
            kernels::WeightTensor w_down = meta.mapped_weights.W_down;
            w_down.data = stage_dst;
            if (auto dst = ov_layer.ffn.forward_down_with_weights(
                    stream, w_down, sv.ffn_hidden_f16, sv.sublayer_f32, T,
                    sv.ffn_down_gs, sv.ffn_down_gs_b, load_cfg_.lora_hook,
                    gemm_split_k_override_, prof); !dst.ok()) {
                return dst;
            }
        } else {
            // DownOnly: run un-staged SwiGLU while W_down finishes SDMA H2D in parallel
            if (auto sst = ov_layer.ffn.forward_swiglu_with_weights(
                    stream, meta.mapped_weights.W_gate, meta.mapped_weights.W_up,
                    ov_fuse_swiglu ? nullptr : sv.h_norm_f16, sv.ffn_hidden_f16, T,
                    sv.ffn_swiglu_gs, sv.ffn_swiglu_gs_b, gemm_split_k_override_, prof,
                    ov_fuse_swiglu ? fused_x_fp8 : nullptr, ov_fuse_swiglu ? fused_sx_tok : nullptr,
                    load_cfg_.lora_hook); !sst.ok()) {
                return sst;
            }
            if (auto ws = stream.wait(rs.dma_done_events_[0]); !ws.ok()) {
                return ws;
            }
            kernels::WeightTensor w_down = meta.mapped_weights.W_down;
            w_down.data = stage_dst;
            if (auto dst = ov_layer.ffn.forward_down_with_weights(
                    stream, w_down, sv.ffn_hidden_f16, sv.sublayer_f32, T,
                    sv.ffn_down_gs, sv.ffn_down_gs_b, load_cfg_.lora_hook,
                    gemm_split_k_override_, prof); !dst.ok()) {
                return dst;
            }
        }

        if (auto rec = rs.compute_done_events_[0].record(stream); !rec.ok()) {
            return rec;
        }
        stream.flush();

        if (k + 1u < K) {
            if (auto h2d = enqueue_ov_initial(rs.overflow_ffn_meta[ov_steps[k + 1u].ov_idx]); !h2d.ok()) {
                return h2d;
            }
        } else if (capture_taps && run_lm_head && drafter_ != nullptr && !drafter_->is_evicted() &&
                   drafter_->host_fc_src_ptr() != nullptr && drafter_->host_fc_bytes() > 0u &&
                   plan.stage_capacity >= drafter_->host_fc_bytes() &&
                   (plan.stage_offset + drafter_->host_fc_bytes() <= rs.prefill_slab_bytes_)) {
            // CAT5-R2-H1(a): Overlap host-pinned DFlash2 fc.weight H2D on dma_stream_ with all
            // remaining VRAM tail layers + LM Head + sampling so flush_deferred_drafter_work()
            // incurs ZERO synchronous PCIe H2D stall before emitting token #0!
            if (auto ws = rs.dma_stream_.wait(rs.compute_done_events_[0]); !ws.ok()) {
                return ws;
            }
            const hipError_t cerr = hipMemcpyAsync(
                stage_dst,
                drafter_->host_fc_src_ptr(),
                static_cast<size_t>(drafter_->host_fc_bytes()),
                hipMemcpyHostToDevice,
                rs.dma_stream_.native_handle());
            if (cerr != hipSuccess) {
                return runtime::hip_error_status(cerr, "MuseGlimmerRunner: hipMemcpyAsync(prefill_fc_weight_stage)", rs.device_id);
            }
            if (auto rec_fc = rs.dma_done_events_[0].record(rs.dma_stream_); !rec_fc.ok()) {
                return rec_fc;
            }
            rs.dma_stream_.flush();
            dense_stream_h2d_bytes_ += drafter_->host_fc_bytes();
            ++dense_stream_h2d_transfers_;
            rs.staging_slot_busy_[0] = true;
            rs.fc_staged_in_slot0_   = true;
            rs.fc_staged_ptr_        = stage_dst;
            rs.fc_staged_dense_seq_  = 0u;
            rs.fc_staged_dense_slot_ = 0u;
        }
    }

    // 3. Final Tail Segment: last overflow post_ffw + remaining VRAM layers + optional LM Head & Sampler
    const size_t last_ov_s = ov_steps.back().sched_idx;
    if (auto pf = emit_post_ffw_turn(last_ov_s); !pf.ok()) {
        return pf;
    }
    for (size_t s = last_ov_s + 1u; s < schedule_.size(); ++s) {
        if (auto ast = emit_attn_and_post_attn(s); !ast.ok()) {
            return ast;
        }
        const auto& layer       = rs.layers[schedule_[s].layer_idx];
        const bool  fuse_swiglu = can_fuse_swiglu_fp8(s);
        if (auto fst = layer.ffn.forward_local(
                stream, fuse_swiglu ? nullptr : sv.h_norm_f16, sv.ffn_hidden_f16, sv.sublayer_f32, T,
                sv.ffn_swiglu_gs, sv.ffn_swiglu_gs_b, load_cfg_.lora_hook,
                gemm_split_k_override_, prof, nullptr, nullptr,
                sv.ffn_down_gs, sv.ffn_down_gs_b,
                fuse_swiglu ? fused_x_fp8 : nullptr, fuse_swiglu ? fused_sx_tok : nullptr); !fst.ok()) {
            return fst;
        }
        if (auto pf = emit_post_ffw_turn(s); !pf.ok()) {
            return pf;
        }
    }

    if (run_lm_head) {
        const size_t lm_tok_offset = (T > T_lm) ? static_cast<size_t>(T - T_lm) : 0u;
        void* lm_in_f16 = static_cast<uint16_t*>(sv.h_norm_f16) + lm_tok_offset * spec_.hidden_size;

        // Fallback overlap for huge chunks where stage_capacity < host_fc_bytes: evacuate the tiny
        // [T_lm, H] LM-head input out of prefill_slab_dev_ into decode rs.h_norm_f16, then overlap
        // fc.weight H2D into prefill_slab_dev_ concurrently with LM Head + sampling!
        if (!rs.fc_staged_in_slot0_ && capture_taps && drafter_ != nullptr && !drafter_->is_evicted() &&
            drafter_->host_fc_src_ptr() != nullptr && drafter_->host_fc_bytes() > 0u &&
            drafter_->host_fc_stage_dst_ptr() == rs.prefill_slab_dev_ &&
            rs.prefill_slab_bytes_ >= drafter_->host_fc_bytes() &&
            rs.h_norm_f16 != nullptr && T_lm <= max_lm_tokens_) {
            const size_t lm_bytes = static_cast<size_t>(T_lm) * spec_.hidden_size * sizeof(uint16_t);
            const hipError_t cpy_lm = hipMemcpyAsync(
                rs.h_norm_f16, lm_in_f16, lm_bytes, hipMemcpyDeviceToDevice, stream.native_handle());
            if (cpy_lm != hipSuccess) {
                return runtime::hip_error_status(cpy_lm, "MuseGlimmerRunner: hipMemcpyAsync(lm_in_evac)", rs.device_id);
            }
            lm_in_f16 = rs.h_norm_f16;
            if (auto rec_lm = rs.compute_done_events_[0].record(stream); !rec_lm.ok()) {
                return rec_lm;
            }
            stream.flush();
            if (auto ws = rs.dma_stream_.wait(rs.compute_done_events_[0]); !ws.ok()) {
                return ws;
            }
            const hipError_t cerr = hipMemcpyAsync(
                rs.prefill_slab_dev_,
                drafter_->host_fc_src_ptr(),
                static_cast<size_t>(drafter_->host_fc_bytes()),
                hipMemcpyHostToDevice,
                rs.dma_stream_.native_handle());
            if (cerr != hipSuccess) {
                return runtime::hip_error_status(cerr, "MuseGlimmerRunner: hipMemcpyAsync(prefill_fc_lm_overlap)", rs.device_id);
            }
            if (auto rec_fc = rs.dma_done_events_[0].record(rs.dma_stream_); !rec_fc.ok()) {
                return rec_fc;
            }
            rs.dma_stream_.flush();
            dense_stream_h2d_bytes_ += drafter_->host_fc_bytes();
            ++dense_stream_h2d_transfers_;
            rs.staging_slot_busy_[0] = true;
            rs.fc_staged_in_slot0_   = true;
            rs.fc_staged_ptr_        = rs.prefill_slab_dev_;
            rs.fc_staged_dense_seq_  = 0u;
            rs.fc_staged_dense_slot_ = 0u;
        }

        blocks::LmHeadLocalInputs lmin{};
        lmin.residual_f32         = nullptr;
        lmin.norm_f16_buf         = lm_in_f16;
        lmin.logits_local_f32     = rs.logits_f32;
        lmin.vtopk_local_dev      = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
        lmin.gemm_scratch         = rs.gemm_scratch;
        lmin.gemm_scratch_bytes   = rs.gemm_scratch_b;
        lmin.vtopk_scratch        = rs.vtopk_scratch;
        lmin.vtopk_scratch_bytes  = rs.vtopk_scratch_b;
        lmin.step_params_dev      = sp_dev;
        lmin.grammar_bitmask_dev  = has_grammar_mask ? rs.grammar_mask_dev : nullptr;
        lmin.bitmask_stride_words = grammar_stride_words;
        const bool verify_sample  = is_tree_verify || (n_tree_nodes > 1u);
        lmin.T                      = T_lm;
        lmin.skip_norm              = true;
        lmin.preserve_scaled_logits = load_cfg_.capture_full_logits || !verify_sample;
        lmin.split_k_override       = (rs.compact_dense_scratch && rs.lm_head.config().vocab_local >= 8192u)
                                          ? 0u
                                          : gemm_split_k_override_;
        lmin.lora_hook            = load_cfg_.lora_hook;
        lmin.profiler             = prof;

        if (auto st_lm = rs.lm_head.forward_local_logits_and_vtopk(stream, lmin); !st_lm.ok()) {
            return st_lm;
        }

        kernels::DfsSampleParams sp{};
        sp.vtopk_dev          = rs.vtopk_local_pinned.device_as<const kernels::VTopKRow>();
        sp.draft_tokens_dev   = verify_sample ? (rs.active_tokens_dev + lm_tok_offset) : nullptr;
        sp.tree_parent_dev    = verify_sample ? rs.tree_parent_dev : nullptr;
        sp.draft_probs_dev    = verify_sample ? rs.draft_probs_dev : nullptr;
        sp.history_tokens_dev = (history_len > 0u) ? rs.history_tokens_dev : nullptr;
        sp.step_params_dev    = sp_dev;
        sp.mailbox_dev        = mailbox_.device_ptr();
        sp.step_seq           = step_seq;
        sp.T                  = T_lm;
        sp.n_nodes            = verify_sample ? n_tree_nodes : 1u;
        sp.history_len        = history_len;
        sp.temperature        = sampling.temperature;
        sp.top_k              = sampling.top_k;
        sp.top_p              = sampling.top_p;
        sp.min_p              = sampling.min_p;
        sp.typical_p          = sampling.typical_p;
        sp.repeat_penalty     = sampling.repeat_penalty;
        sp.presence_penalty   = sampling.presence_penalty;
        sp.frequency_penalty  = sampling.frequency_penalty;
        sp.rng_seed           = sampling.rng_seed;
        sp.rng_counter        = sampling.rng_counter;

        bench::RooflineProfiler::ScopedGpuPhase p_samp(
            prof, stream, bench::Phase::Sample, static_cast<uint64_t>(T_lm) * sizeof(kernels::VTopKRow));
        if (auto st_sm = blocks::LmHeadBlock::merge_ranks_and_sample(stream, nullptr, 1u, nullptr, sp); !st_sm.ok()) {
            return st_sm;
        }
    }

    // Record completion of ALL reads/writes across the entire prefill_slab_dev_ so any subsequent
    // dma_stream_ H2D into prefill_slab_dev_ (e.g. decode slot 0 or next chunk) waits cleanly on GPU!
    if (auto rec = rs.compute_done_events_[0].record(stream); !rec.ok()) {
        return rec;
    }
    rs.staging_slot_busy_[0] = true;
    return core::Status::Ok();
#endif
}

core::Status MuseGlimmerRunner::gather_full_logits_from_ranks(uint32_t T_lm) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (T_lm == 0u) {
        return core::Status::Ok();
    }
    last_logits_f32_.assign(spec_.vocab_size, 0.0f);
    // Gather row 0 (for T_lm==1 or verify root) of final step logits
    const size_t row_idx = 0u;
    for (uint32_t r = 0u; r < tp_world_.world_size(); ++r) {
        const auto& rs = ranks_[r];
        const uint32_t v_local = static_cast<uint32_t>(rs.vocab_shard.count());
        if (v_local == 0u) {
            continue;
        }
        auto guard = runtime::HipDeviceGuard::make(rs.device_id);
        if (!guard.ok()) {
            return guard.status();
        }
        if (auto st = tp_world_.stream(r).synchronize(); !st.ok()) {
            return st;
        }
        hipError_t err = hipMemcpy(
            last_logits_f32_.data() + rs.vocab_shard.start,
            rs.logits_f32 + row_idx * v_local,
            static_cast<size_t>(v_local) * sizeof(float),
            hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "MuseGlimmerRunner::gather_full_logits: hipMemcpy D2H", rs.device_id);
        }
    }
    return core::Status::Ok();
#else
    (void)T_lm;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#endif
}

core::Status MuseGlimmerRunner::execute_forward_batch(
    uint32_t seq_id,
    std::span<const int32_t> tokens,
    std::span<const int32_t> write_slots,
    std::span<const int32_t> full_bt,
    std::span<const int32_t> swa_bt,
    uint32_t start_pos,
    uint32_t n_kv_total,
    const SamplingConfig& sampling,
    bool use_static_graph,
    bool run_lm_head,
    bool is_tree_verify,
    const DraftTree* tree_opt,
    bool capture_taps,
    std::span<const uint32_t> grammar_bitmask,
    std::span<const int32_t> history_tokens,
    StepOutput& out_step,
    bool use_header_tap_bufs) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)seq_id; (void)tokens; (void)write_slots; (void)full_bt; (void)swa_bt;
    (void)start_pos; (void)n_kv_total; (void)sampling; (void)use_static_graph;
    (void)run_lm_head; (void)is_tree_verify; (void)tree_opt; (void)capture_taps;
    (void)grammar_bitmask; (void)history_tokens; (void)out_step; (void)use_header_tap_bufs;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    const uint32_t T              = static_cast<uint32_t>(tokens.size());
    const bool     has_tail_chain = (!is_tree_verify && run_lm_head && tree_opt != nullptr &&
                                     tree_opt->n_nodes > 1u && tree_opt->n_nodes <= T);
    const bool     verify_sample  = is_tree_verify || has_tail_chain;
    const uint32_t T_lm           = run_lm_head ? (is_tree_verify ? T : (has_tail_chain ? tree_opt->n_nodes : 1u)) : 0u;
    const uint32_t n_tree_nodes   = (verify_sample && tree_opt != nullptr) ? tree_opt->n_nodes : 1u;
    // Strictly monotonic per forward batch (including every chunk of multi-chunk prefill)
    // so hardware BAR1 atomic peer signals (step_seq << 12 | phase_id) never collide!
    const uint64_t next_seq       = ++step_seq_;
    const bool     has_grammar    = !grammar_bitmask.empty();
    std::span<const int32_t> eff_history = history_tokens;
    if (sampling.repeat_last_n == 0) {
        eff_history = {};
    } else if (sampling.repeat_last_n > 0 && static_cast<size_t>(sampling.repeat_last_n) < eff_history.size()) {
        eff_history = eff_history.subspan(eff_history.size() - static_cast<size_t>(sampling.repeat_last_n));
    }
    const uint32_t hist_len       = static_cast<uint32_t>(std::min<size_t>(eff_history.size(), spec_.max_ctx));
    const bool     has_penalties  =
        (sampling.repeat_last_n != 0) &&
        ((sampling.repeat_penalty != 1.0f) ||
         (sampling.presence_penalty != 0.0f) ||
         (sampling.frequency_penalty != 0.0f));

    const uint32_t world_size = tp_world_.world_size();
    const uint32_t grammar_stride_words =
        (has_grammar && is_tree_verify &&
         grammar_bitmask.size() >= static_cast<size_t>(T_lm) * grammar_mask_words_)
            ? grammar_mask_words_
            : 0u;
    const uint32_t fa2_kv_bkt = wmma_fa2_kv_bucket(T, n_kv_total);
    const uint32_t graph_aux =
        (has_grammar ? 1u : 0u) |
        ((grammar_stride_words > 0u) ? 2u : 0u) |
        wmma_fa2_bucket_bits(fa2_kv_bkt) |
        (use_header_tap_bufs ? 16u : 0u);
    const bool profiling          = roofline_profiler_.is_enabled();
    const bool allow_static_graph =
        use_static_graph && run_lm_head && !profiling && active_image_embeddings_.empty();
    bench::RooflineProfiler* prof_ptr = profiling ? &roofline_profiler_ : nullptr;

    const bool use_fused_tp2_p2p =
        !disable_fusion_ &&
        (world_size == 2u) &&
        (tp_world_.select_strategy(T) == runtime::AllReduceStrategy::Bar1P2pDirect) &&
        core::FaultInjector::instance().check(runtime::kFaultP2pUnavailable).ok();
    const bool use_tp_q8 =
        (world_size >= 2u) &&
        runtime::should_use_tp_q8_allreduce(world_size, T, tp_q8_prefill_threshold_);
    const bool use_tp_fp16 = (T > 1u) && []() noexcept -> bool {
        const char* env = std::getenv("VALINOR_TP_FP16");
        return (env == nullptr) || (env[0] != '0');
    }();
    const uint32_t whole_tp2_aux =
        graph_aux |
        (use_tp_fp16 ? 4u : 0u) |
        (has_tail_chain ? 32u : 0u) |
        ((T_lm & 0xFFu) << 8u);
    const runtime::GraphKey whole_tp2_key{
        is_tree_verify ? kGraphTagTpP2pWholeVerify : kGraphTagTpP2pWholeDecode,
        T,
        whole_tp2_aux};
    const bool fast_whole_tp2_hit =
        use_fused_tp2_p2p && allow_static_graph && (schedule_.size() < 2047u) &&
        ranks_[0].graph_cache.contains(whole_tp2_key) &&
        ranks_[1].graph_cache.contains(whole_tp2_key);

    // 1. Upload per-step KV tables, token IDs, tree metadata, and StepParams across all ranks
    //    (When fast_whole_tp2_hit, immediately replay both GPUs' whole-model graphs in the SAME parallel pass!)
    if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rs     = ranks_[r];
            auto& stream = tp_world_.stream(r);
            auto guard   = runtime::HipDeviceGuard::make(rs.device_id);
            if (!guard.ok()) {
                return guard.status();
            }

            // Prevent multi-chunk prefill from overwriting single-buffered pinned staging
            // (kv_pools, meta_pinned, step_params) before the previous chunk's H2D DMA finishes!
            // Zero-bubble pipelined: waits only on the prior chunk's DMA event, never its compute!
            if (rs.meta_upload_pending) {
                if (auto sync_st = rs.meta_upload_done_event.synchronize(); !sync_st.ok()) {
                    return sync_st;
                }
                rs.meta_upload_pending = false;
            }

            if (auto u = rs.kv_pools.upload_step_tables_async(stream, full_bt, swa_bt, write_slots); !u.ok()) {
                return u;
            }

            // Pack metadata into pinned staging and upload asynchronously
            auto* cur_h = rs.meta_pinned.host_as<uint8_t>();

            auto copy_h2d = [&](void* dst_dev, const void* src, size_t bytes) -> core::Status {
                if (bytes == 0u) {
                    return core::Status::Ok();
                }
                std::memcpy(cur_h, src, bytes);
                hipError_t err = hipMemcpyAsync(
                    dst_dev, cur_h, bytes, hipMemcpyHostToDevice, stream.native_handle());
                cur_h += align_up_256(bytes);
                if (err != hipSuccess) {
                    return runtime::hip_error_status(err, "MuseGlimmerRunner::execute_forward_batch: hipMemcpyAsync(meta)", stream.device_id());
                }
                return core::Status::Ok();
            };

            if (is_tree_verify && tree_opt != nullptr) {
                // Single contiguous 1024 + T*4 byte H2D upload (collapses 5 copyBuffer blits -> 1!)
                std::array<int32_t, DraftTree::kMaxNodes> pos_arr{};
                for (uint32_t i = 0u; i < T; ++i) {
                    pos_arr[i] = static_cast<int32_t>(start_pos + ((i < tree_opt->n_nodes) ? tree_opt->depths[i] : 0u));
                }
                const size_t tok_bytes = T * sizeof(int32_t);
                std::memcpy(cur_h + 0u,    pos_arr.data(),               tok_bytes);
                std::memcpy(cur_h + 256u,  tree_opt->parents.data(),     tok_bytes);
                std::memcpy(cur_h + 512u,  tree_opt->tree_masks.data(),  T * sizeof(uint32_t));
                std::memcpy(cur_h + 768u,  tree_opt->draft_probs.data(), T * sizeof(float));
                std::memcpy(cur_h + 1024u, tokens.data(),                tok_bytes);
                const size_t packed_bytes = 1024u + tok_bytes;
                hipError_t err = hipMemcpyAsync(
                    rs.positions_dev, cur_h, packed_bytes, hipMemcpyHostToDevice, stream.native_handle());
                cur_h += align_up_256(packed_bytes);
                if (err != hipSuccess) {
                    return runtime::hip_error_status(err, "MuseGlimmerRunner::execute_forward_batch: hipMemcpyAsync(verify_pack)", stream.device_id());
                }
            } else {
                if (auto c = copy_h2d(rs.active_tokens_dev, tokens.data(), T * sizeof(int32_t)); !c.ok()) return c;
                if (has_tail_chain) {
                    if (auto c = copy_h2d(rs.tree_parent_dev, tree_opt->parents.data(), n_tree_nodes * sizeof(int32_t)); !c.ok()) return c;
                    if (auto c = copy_h2d(rs.draft_probs_dev, tree_opt->draft_probs.data(), n_tree_nodes * sizeof(float)); !c.ok()) return c;
                }
            }
            if (has_grammar) {
                const size_t max_gw = static_cast<size_t>(max_lm_tokens_) * grammar_mask_words_;
                const size_t gw     = std::min<size_t>(grammar_bitmask.size(), max_gw);
                if (auto c = copy_h2d(rs.grammar_mask_dev, grammar_bitmask.data(), gw * sizeof(uint32_t)); !c.ok()) return c;
            }
            if (hist_len > 0u && has_penalties) {
                if (auto c = copy_h2d(rs.history_tokens_dev, eff_history.data(), hist_len * sizeof(int32_t)); !c.ok()) return c;
            }

            // Populate StepParams (static address read inside HIP Graphs!)
            auto* sp = rs.step_params.host_ptr();
            sp->step_seq           = next_seq;
            sp->pos                = start_pos;
            sp->n_kv               = n_kv_total;
            sp->n_tokens           = T;
            sp->n_slots            = 1u;
            sp->seq_id             = seq_id;
            sp->max_blocks_per_seq = max_full_blocks_seq_;
            sp->swa_window         = spec_.swa_window;
            sp->capture_taps       = capture_taps ? 1u : 0u;
            sp->loop_count         = spec_.loop_config.loop_count;
            sp->loop_iter          = 0u;
            sp->temperature        = sampling.temperature;
            sp->top_p              = sampling.top_p;
            sp->min_p              = sampling.min_p;
            sp->top_k              = sampling.top_k;
            sp->rng_seed           = sampling.rng_seed;
            sp->rng_counter        = sampling.rng_counter;
            sp->use_grammar_mask   = has_grammar ? 1u : 0u;
            sp->draft_n_nodes      = verify_sample ? n_tree_nodes : 1u;
            sp->typical_p          = sampling.typical_p;
            sp->repeat_penalty     = has_penalties ? sampling.repeat_penalty : 1.0f;
            sp->presence_penalty   = has_penalties ? sampling.presence_penalty : 0.0f;
            sp->frequency_penalty  = has_penalties ? sampling.frequency_penalty : 0.0f;
            sp->history_len        = (has_penalties && hist_len > 0u) ? hist_len : 0u;
            sp->kv_block_table_dev = rs.kv_pools.full_block_table_dev();
            sp->kv_write_slots_dev = rs.kv_pools.write_slots_dev();
            sp->kv_seq_lens_dev    = nullptr;
            sp->active_tokens_dev  = rs.active_tokens_dev;
            sp->tree_parent_dev    = verify_sample ? rs.tree_parent_dev : nullptr;
            sp->tree_mask_dev      = is_tree_verify ? rs.tree_mask_dev : nullptr;
            sp->grammar_mask_dev   = has_grammar ? rs.grammar_mask_dev : nullptr;
            sp->history_tokens_dev = (has_penalties && hist_len > 0u) ? rs.history_tokens_dev : nullptr;
            sp->mailbox_dev        = mailbox_.device_ptr();

            if (auto sp_st = rs.step_params.upload_async(stream); !sp_st.ok()) {
                return sp_st;
            }
            if (fast_whole_tp2_hit) {
                if (auto g = rs.graph_cache.launch_cached(whole_tp2_key, stream); !g.ok()) {
                    return g;
                }
                stream.flush();
            }
            if (!run_lm_head) {
                if (auto rec_st = rs.meta_upload_done_event.record(stream); !rec_st.ok()) {
                    return rec_st;
                }
                rs.meta_upload_pending = true;
            }
            return core::Status::Ok();
        }); !st.ok()) {
        return st;
    }

    // 2. Execute forward pass (N == 1 whole-model static HIP Graph / DENSE_HOST_STREAM ping-pong vs N >= 2 TP)
    if (world_size == 1u) {
        auto& rs = ranks_[0];
        const bool has_overflow_ffn  = !rs.overflow_ffn_meta.empty();
        const bool is_prefill_batch  = !use_static_graph || (T > max_lm_tokens_);
        const bool uses_prefill_slab = rs.compact_dense_scratch && (T > max_lm_tokens_);
        const bool want_staged       = has_overflow_ffn && (is_prefill_batch || use_async_staging_for_decode());
        if (uses_prefill_slab && (rs.staging_uses_prefill_slab_ || rs.fc_staged_in_slot0_)) {
            release_staging_lease(rs);
        }
        if (want_staged) {
            ensure_staging_lease(rs, /*for_decode=*/!uses_prefill_slab);
        }
        if (want_staged && rs.staging_slots_ > 0u) {
            if (auto st = execute_single_gpu_staged_forward(
                    rs, T, T_lm, start_pos, n_kv_total,
                    allow_static_graph, run_lm_head, is_tree_verify, n_tree_nodes,
                    capture_taps, sampling, hist_len, has_grammar,
                    grammar_stride_words, graph_aux, next_seq, use_header_tap_bufs); !st.ok()) {
                return st;
            }
        } else if (want_staged && uses_prefill_slab && rs.prefill_slab_dev_ != nullptr) {
            uint64_t max_gu_b   = 0u;
            uint64_t max_dn_b   = 0u;
            uint64_t max_full_b = 0u;
            for (const auto& m : rs.overflow_ffn_meta) {
                max_gu_b   = std::max(max_gu_b, m.down_rel_off);
                max_dn_b   = std::max(max_dn_b, m.total_bytes - m.down_rel_off);
                max_full_b = std::max(max_full_b, m.total_bytes);
            }
            const auto tail_plan = runtime::plan_prefill_slab_tail_staging(
                rs.prefill_slab_bytes_,
                T,
                spec_.hidden_size,
                std::max<uint32_t>(1u, rs.kv_assign.q_head_count * spec_.head_dim),
                std::max<uint32_t>(1u, rs.kv_assign.kv_head_count * spec_.head_dim),
                std::max<uint32_t>(1u, static_cast<uint32_t>(rs.ffn_shard.count())),
                needs_loop_entry_save_,
                max_gu_b,
                max_dn_b,
                max_full_b);
            if (tail_plan.mode != runtime::PrefillTailStageMode::None) {
                if (auto st = execute_single_gpu_tail_staged_prefill(
                        rs, tail_plan, T, T_lm, start_pos, n_kv_total,
                        run_lm_head, is_tree_verify, n_tree_nodes,
                        capture_taps, sampling, hist_len, has_grammar,
                        grammar_stride_words, next_seq, use_header_tap_bufs); !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = record_single_gpu_forward(
                        rs, T, T_lm, start_pos, n_kv_total,
                        true, run_lm_head, is_tree_verify, n_tree_nodes,
                        capture_taps, sampling, hist_len, has_grammar,
                        grammar_stride_words, next_seq, use_header_tap_bufs); !st.ok()) {
                    return st;
                }
            }
        } else if (allow_static_graph) {
            const runtime::GraphKey key{
                is_tree_verify ? kGraphTagSingleVerify : kGraphTagSingleDecode,
                T,
                graph_aux};
            if (auto st = rs.graph_cache.execute_or_capture(
                    key, tp_world_.stream(0), [&](runtime::HipStream&) {
                        return record_single_gpu_forward(
                            rs, T, T_lm, start_pos, n_kv_total,
                            true, true, is_tree_verify, n_tree_nodes,
                            capture_taps, sampling, hist_len, has_grammar,
                            grammar_stride_words, next_seq, use_header_tap_bufs);
                    }); !st.ok()) {
                return st;
            }
        } else {
            if (auto st = record_single_gpu_forward(
                    rs, T, T_lm, start_pos, n_kv_total,
                    true, run_lm_head, is_tree_verify, n_tree_nodes,
                    capture_taps, sampling, hist_len, has_grammar,
                    grammar_stride_words, next_seq, use_header_tap_bufs); !st.ok()) {
                return st;
            }
        }
    } else {
        // Multi-rank arbitrary-N TP execution (physical BAR1 P2P, cross-gen CoherentHost, or --tp-same-gpu)
        const uint64_t tp_norm_bytes = static_cast<uint64_t>(T) * spec_.hidden_size * (sizeof(float) + sizeof(uint16_t));
        const uint64_t tp_p2p_bytes  = 2ull * static_cast<uint64_t>(T) * spec_.hidden_size * sizeof(float) * (world_size - 1u);

        if (use_fused_tp2_p2p) {
            // Ultra-low-latency GPU-pipelined TP=2 Fused BAR1 P2P path:
            //   - When graph_ok (T <= 16 decode/verify): captures ONE WHOLE-MODEL static HIP Graph per GPU
            //     including VTopK BAR1 peer signal + merge + GPU DFS sampling (0 cross-GPU HipEvents!).
            //   - When !graph_ok & physical 2-GPU (prefill / --no-graphs / profiling): single parallel_for_ranks
            //     with hardware BAR1 atomic signals (FP16 for T=17..63, Q8 for T>=64, 0 cross-GPU HipEvents!).
            const bool graph_ok = allow_static_graph;
            const uint32_t seg_aux =
                (is_tree_verify ? 1u : 0u) |
                wmma_fa2_bucket_bits(fa2_kv_bkt) |
                (use_header_tap_bufs ? 16u : 0u);
            const size_t   lm_tok_offset = (T > T_lm) ? static_cast<size_t>(T - T_lm) : 0u;
            const uint32_t vtopk_phase   = static_cast<uint32_t>(2u * schedule_.size() + 1u);

            auto make_dfs_sample_params = [&]() -> kernels::DfsSampleParams {
                kernels::DfsSampleParams sp{};
                sp.vtopk_dev          = vtopk_merged_pinned_.device_as<const kernels::VTopKRow>();
                sp.draft_tokens_dev   = verify_sample ? (ranks_[0].active_tokens_dev + lm_tok_offset) : nullptr;
                sp.tree_parent_dev    = verify_sample ? ranks_[0].tree_parent_dev : nullptr;
                sp.draft_probs_dev    = verify_sample ? ranks_[0].draft_probs_dev : nullptr;
                sp.history_tokens_dev = (hist_len > 0u) ? ranks_[0].history_tokens_dev : nullptr;
                sp.step_params_dev    = ranks_[0].step_params.device_ptr();
                sp.mailbox_dev        = mailbox_.device_ptr();
                sp.step_seq           = next_seq;
                sp.T                  = T_lm;
                sp.n_nodes            = verify_sample ? n_tree_nodes : 1u;
                sp.history_len        = hist_len;
                sp.temperature        = sampling.temperature;
                sp.top_k              = sampling.top_k;
                sp.top_p              = sampling.top_p;
                sp.min_p              = sampling.min_p;
                sp.typical_p          = sampling.typical_p;
                sp.repeat_penalty     = sampling.repeat_penalty;
                sp.presence_penalty   = sampling.presence_penalty;
                sp.frequency_penalty  = sampling.frequency_penalty;
                sp.rng_seed           = sampling.rng_seed;
                sp.rng_counter        = sampling.rng_counter;
                return sp;
            };

            bool launched_whole_tp2     = fast_whole_tp2_hit;
            bool fused_whole_tp2_sample = fast_whole_tp2_hit;
            if (!launched_whole_tp2 && graph_ok && schedule_.size() < 2047u) {
                auto capture_rank_whole = [&](uint32_t r) -> core::Status {
                    auto& rs   = ranks_[r];
                    auto& strm = tp_world_.stream(r);
                    auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                    if (!guard.ok()) return guard.status();

                    auto record_whole_rank = [&](runtime::HipStream& st) -> core::Status {
                        const auto* sp_dev = rs.step_params.device_ptr();
                        // 1. Embed + Pre-Norm for layer 0
                        if (auto e = kernels::embed_lookup_repacked(
                                st, rs.W_embd, rs.active_tokens_dev, T, rs.residual_f32, 1.0f); !e.ok()) {
                            return e;
                        }
                        if (load_cfg_.lora_hook != nullptr) {
                            if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                                    st, rs.active_tokens_dev, T, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                                return lst;
                            }
                        }
                        if (auto n = rs.layers[schedule_[0].layer_idx].pre_attn_norm.forward_m_turn(
                                st, rs.residual_f32, nullptr, rs.h_norm_f16, T, sp_dev, nullptr, nullptr, false, uses_muse_embed_norm()); !n.ok()) {
                            return n;
                        }

                        blocks::AttentionScratchBuffers asc{};
                        asc.q_f16        = rs.q_f16;
                        asc.k_f16        = rs.k_f16;
                        asc.v_f16        = rs.v_f16;
                        asc.gate_f16     = rs.gate_f16;
                        asc.attn_out_f16 = rs.attn_out_f16;
                        asc.gemm_scratch = rs.gemm_scratch;
                        asc.gemm_bytes   = rs.gemm_scratch_b;
                        asc.fa2_scratch  = rs.fa2_scratch;
                        asc.fa2_bytes    = rs.fa2_scratch_b;

                        // 2. All layers inside ONE static HIP Graph with BAR1 atomic peer barriers!
                        for (size_t s = 0; s < schedule_.size(); ++s) {
                            const auto& step  = schedule_[s];
                            const auto& layer = rs.layers[step.layer_idx];
                            const auto& kvp   = rs.kv_pools.layer(step.kv_slot);

                            blocks::AttentionForwardInputs ain{};
                            ain.x_norm_f16          = rs.h_norm_f16;
                            ain.out_partial_f32     = rs.sublayer_f32;
                            ain.k_pool_dev          = kvp.k_pool_dev;
                            ain.v_pool_dev          = kvp.v_pool_dev;
                            ain.step_params_dev     = sp_dev;
                            ain.block_table_dev     = kvp.is_swa ? rs.kv_pools.swa_block_table_dev()
                                                                 : rs.kv_pools.full_block_table_dev();
                            ain.write_slots_dev     = rs.kv_pools.write_slots_dev();
                            ain.positions_dev       = is_tree_verify ? rs.positions_dev : nullptr;
                            ain.tree_mask_dev       = is_tree_verify ? rs.tree_mask_dev : nullptr;
                            ain.T                   = T;
                            ain.n_kv                = n_kv_total;
                            ain.pos_base            = start_pos;
                            ain.max_n_kv_hint       = (kvp.far_k_pool_dev != nullptr)
                                                          ? spec_.max_ctx
                                                          : ((T >= 8u && T <= 16u)
                                                                 ? wmma_fa2_bucket_hint(fa2_kv_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window)
                                                                 : spec_.max_ctx);
                            ain.split_k_override    = gemm_split_k_override_;
                            ain.fa2_splits_override = (kvp.far_k_pool_dev != nullptr)
                                                          ? 0u
                                                          : select_wmma_fa2_splits_for_bucket(
                                                                T, rs.kv_assign.q_head_count, spec_.head_dim, fa2_kv_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window, rs.device_id);
                            ain.lora_hook           = load_cfg_.lora_hook;
                            ain.profiler            = nullptr;
                            ain.far_k_pool_dev      = kvp.far_k_pool_dev;
                            ain.far_v_pool_dev      = kvp.far_v_pool_dev;
                            ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
                            ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
                            const uint32_t attn_phase = static_cast<uint32_t>(2u * s + 1u);
                            const bool fuse_attn_epilogue =
                                use_tp_fp16 && (load_cfg_.lora_hook == nullptr) && layer.attn.has_local_work() &&
                                kernels::can_fuse_gemm_peer_push_f16(
                                    spec_.hidden_size,
                                    layer.attn.config().n_head_q_local * spec_.head_dim,
                                    T, false, gemm_split_k_override_);
                            kernels::GemmPeerPushF16 attn_pp{};
                            if (fuse_attn_epilogue) {
                                attn_pp.peer_dst_f16       = ranks_[1u - r].peer_inbox_attn_f32;
                                attn_pp.local_done_counter = rs.push_done_counter_dev;
                                attn_pp.peer_signal_dev    = ranks_[1u - r].peer_signal_dev;
                                attn_pp.step_params_dev    = sp_dev;
                                attn_pp.phase_id           = attn_phase;
                                attn_pp.local_also_f16     = true;
                                ain.peer_push_f16          = &attn_pp;
                            }
                            if (auto lcst = emit_loop_conditioning_before_step(rs, st, s, T); !lcst.ok()) {
                                return lcst;
                            }
                            if (auto ast = layer.attn.forward_local(st, ain, asc); !ast.ok()) {
                                return ast;
                            }

                            if (!fuse_attn_epilogue) {
                                if (use_tp_fp16) {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32_to_f16(
                                            st, rs.sublayer_f32, ranks_[1u - r].peer_inbox_attn_f32,
                                            static_cast<uint64_t>(T) * spec_.hidden_size,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, attn_phase); !p.ok()) {
                                        return p;
                                    }
                                } else {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32(
                                            st, rs.sublayer_f32, ranks_[1u - r].peer_inbox_attn_f32,
                                            static_cast<uint64_t>(T) * spec_.hidden_size,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, attn_phase); !p.ok()) {
                                        return p;
                                    }
                                }
                            }

                            if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                    st, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, T,
                                    sp_dev, nullptr, nullptr, false, false,
                                    use_tp_fp16 ? nullptr : rs.peer_inbox_attn_f32, (r == 1u),
                                    rs.peer_signal_dev, attn_phase,
                                    use_tp_fp16 ? static_cast<const void*>(rs.peer_inbox_attn_f32) : nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    fuse_attn_epilogue); !mt.ok()) {
                                return mt;
                            }

                            const uint32_t ffn_phase = static_cast<uint32_t>(2u * s + 2u);
                            const bool fuse_ffn_epilogue =
                                use_tp_fp16 && (load_cfg_.lora_hook == nullptr) && layer.ffn.has_local_work() &&
                                kernels::can_fuse_gemm_peer_push_f16(
                                    spec_.hidden_size,
                                    layer.ffn.config().ffn_local_size,
                                    T, false, gemm_split_k_override_);
                            kernels::GemmPeerPushF16 ffn_pp{};
                            if (fuse_ffn_epilogue) {
                                ffn_pp.peer_dst_f16       = ranks_[1u - r].peer_inbox_ffn_f32;
                                ffn_pp.local_done_counter = rs.push_done_counter_dev;
                                ffn_pp.peer_signal_dev    = ranks_[1u - r].peer_signal_dev;
                                ffn_pp.step_params_dev    = sp_dev;
                                ffn_pp.phase_id           = ffn_phase;
                                ffn_pp.local_also_f16     = true;
                            }
                            if (auto fst = layer.ffn.forward_local(
                                    st, rs.h_norm_f16, rs.ffn_hidden_f16, rs.sublayer_ffn_f32, T,
                                    rs.gemm_scratch, rs.gemm_scratch_b, load_cfg_.lora_hook,
                                    gemm_split_k_override_, nullptr,
                                    fuse_ffn_epilogue ? &ffn_pp : nullptr); !fst.ok()) {
                                return fst;
                            }

                            if (!fuse_ffn_epilogue) {
                                if (use_tp_fp16) {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32_to_f16(
                                            st, rs.sublayer_ffn_f32, ranks_[1u - r].peer_inbox_ffn_f32,
                                            static_cast<uint64_t>(T) * spec_.hidden_size,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, ffn_phase); !p.ok()) {
                                        return p;
                                    }
                                } else {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32(
                                            st, rs.sublayer_ffn_f32, ranks_[1u - r].peer_inbox_ffn_f32,
                                            static_cast<uint64_t>(T) * spec_.hidden_size,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, ffn_phase); !p.ok()) {
                                        return p;
                                    }
                                }
                            }

                            const float* next_pre_w = (s + 1u < schedule_.size())
                                                          ? rs.layers[schedule_[s + 1u].layer_idx].pre_attn_norm.config().pre_norm_w_f32
                                                          : rs.output_norm_w;
                            void* tap_f16 = nullptr;
                            if (T <= max_batch_tokens_) {
                                auto tap_it = tap_layer_to_slot_.find(step.layer_idx);
                                if (tap_it != tap_layer_to_slot_.end() &&
                                    step.iter + 1u >= (spec_.loop_config.is_active() ? spec_.loop_config.loop_count : 1u)) {
                                    const bool use_hdr = use_header_tap_bufs && (T <= max_lm_tokens_) &&
                                                         (tap_it->second < rs.header_tap_bufs_f16.size());
                                    tap_f16 = use_hdr ? rs.header_tap_bufs_f16[tap_it->second]
                                                      : rs.tap_bufs_f16[tap_it->second];
                                }
                            }
                            blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
                                layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
                            if (auto mt = post_ffw_turn.forward_m_turn(
                                    st, rs.residual_f32, rs.sublayer_ffn_f32, rs.h_norm_f16, T,
                                    sp_dev, tap_f16, nullptr, capture_taps, false,
                                    use_tp_fp16 ? nullptr : rs.peer_inbox_ffn_f32, (r == 1u),
                                    rs.peer_signal_dev, ffn_phase,
                                    use_tp_fp16 ? static_cast<const void*>(rs.peer_inbox_ffn_f32) : nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    fuse_ffn_epilogue); !mt.ok()) {
                                return mt;
                            }
                        }

                        // 3. LM Head + Local VTopK (already normalized by final layer's post_ffw_turn!)
                        void* lm_in_f16 = static_cast<uint16_t*>(rs.h_norm_f16) + lm_tok_offset * spec_.hidden_size;
                        blocks::LmHeadLocalInputs lmin{};
                        lmin.residual_f32         = rs.residual_f32 + lm_tok_offset * spec_.hidden_size;
                        lmin.norm_f16_buf         = lm_in_f16;
                        lmin.logits_local_f32     = rs.logits_f32;
                        lmin.vtopk_local_dev      = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
                        lmin.gemm_scratch         = rs.gemm_scratch;
                        lmin.gemm_scratch_bytes   = rs.gemm_scratch_b;
                        lmin.vtopk_scratch        = rs.vtopk_scratch;
                        lmin.vtopk_scratch_bytes  = rs.vtopk_scratch_b;
                        lmin.step_params_dev      = sp_dev;
                        lmin.grammar_bitmask_dev  = has_grammar ? rs.grammar_mask_dev : nullptr;
                        lmin.bitmask_stride_words = grammar_stride_words;
                        lmin.T                      = T_lm;
                        lmin.skip_norm              = true;
                        lmin.preserve_scaled_logits = load_cfg_.capture_full_logits || !verify_sample;
                        lmin.split_k_override       = gemm_split_k_override_;
                        lmin.lora_hook            = load_cfg_.lora_hook;
                        lmin.profiler             = nullptr;
                        if (auto lmst = rs.lm_head.forward_local_logits_and_vtopk(st, lmin); !lmst.ok()) {
                            return lmst;
                        }

                        // 4. Fuse VTopK BAR1 peer handshake + rank-0 merge & GPU DFS sampler INSIDE the static graph!
                        if (r == 1u) {
                            return kernels::launch_signal_peer_u64(
                                st, ranks_[0].peer_signal_dev, sp_dev, vtopk_phase);
                        }
                        if (auto ws = kernels::launch_wait_peer_signal_u64(
                                st, ranks_[0].peer_signal_dev, sp_dev, vtopk_phase); !ws.ok()) {
                            return ws;
                        }
                        const auto sp = make_dfs_sample_params();
                        return blocks::LmHeadBlock::merge_ranks_and_sample(
                            st,
                            vtopk_ptr_table_pinned_.device_as<const kernels::VTopKRow* const>(),
                            world_size,
                            vtopk_merged_pinned_.device_as<kernels::VTopKRow>(),
                            sp);
                    };

                    return rs.graph_cache.capture_if_missing(whole_tp2_key, strm, record_whole_rank);
                };

                // Phase 1: Capture & instantiate BOTH GPUs' whole-model graphs BEFORE launching either GPU!
                // On physical 2-GPU TP, capture both ranks concurrently; on same_gpu_virtual, capture serially.
                bool both_captured = false;
                if (!tp_world_.config().same_gpu_virtual) {
                    both_captured = tp_world_.parallel_for_ranks(capture_rank_whole).ok();
                } else {
                    both_captured = capture_rank_whole(0u).ok() && capture_rank_whole(1u).ok();
                }

                // Phase 2: Launch BOTH whole-model graphs concurrently via TpWorkerPool (~1 us skew!)
                if (both_captured) {
                    if (auto lst = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                            auto& rs   = ranks_[r];
                            auto& strm = tp_world_.stream(r);
                            auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                            if (!guard.ok()) return guard.status();
                            if (auto g = rs.graph_cache.launch_cached(whole_tp2_key, strm); !g.ok()) {
                                return g;
                            }
                            strm.flush();
                            return core::Status::Ok();
                        }); !lst.ok()) {
                        return lst;
                    }
                    launched_whole_tp2     = true;
                    fused_whole_tp2_sample = true;
                }
            }
            if (!launched_whole_tp2) {
            const uint64_t tp_elems = static_cast<uint64_t>(T) * spec_.hidden_size;
            const auto q8_layout    = runtime::compute_tp_q8_slab_layout(tp_elems);
            auto q8_q_ptr = [&](void* base) noexcept -> int8_t* {
                return reinterpret_cast<int8_t*>(static_cast<uint8_t*>(base) + q8_layout.quants_offset);
            };
            auto q8_s_ptr = [&](void* base) noexcept -> uint16_t* {
                return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(base) + q8_layout.scales_offset);
            };
            const uint32_t q8_seg_aux = seg_aux | (use_tp_q8 ? 32u : 0u);

            const bool use_bar1_prefill_signals =
                !graph_ok && !tp_world_.config().same_gpu_virtual && (schedule_.size() < 2047u);

            if (use_bar1_prefill_signals) {
                // Zero-HipEvent physical 2-GPU BAR1-signaled prefill/direct path:
                // launches ALL layers + final M-Turn + LM head on BOTH GPUs concurrently in ONE parallel pass!
                // Uses fused Q8 BAR1 P2P for T >= threshold and FP16 BAR1 P2P (2x less traffic!) for T = 17..63.
                if (auto pst = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& rs   = ranks_[r];
                        auto& st   = tp_world_.stream(r);
                        auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                        if (!guard.ok()) return guard.status();
                        bench::RooflineProfiler* rprof = (r == 0u) ? prof_ptr : nullptr;
                        const auto* sp_dev = rs.step_params.device_ptr();

                        // 1. Embed + optional vision injection + Layer-0 Pre-Norm
                        {
                            bench::RooflineProfiler::ScopedGpuPhase p_emb(
                                rprof, st, bench::Phase::Other,
                                static_cast<uint64_t>(T) * spec_.hidden_size * sizeof(float));
                            if (auto e = kernels::embed_lookup_repacked(
                                    st, rs.W_embd, rs.active_tokens_dev, T, rs.residual_f32, 1.0f); !e.ok()) {
                                return e;
                            }
                            if (load_cfg_.lora_hook != nullptr) {
                                if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                                        st, rs.active_tokens_dev, T, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                                    return lst;
                                }
                            }
                            if (auto vi = inject_image_embeddings_after_lookup(rs, st, T); !vi.ok()) {
                                return vi;
                            }
                        }
                        {
                            bench::RooflineProfiler::ScopedGpuPhase p_norm(
                                rprof, st, bench::Phase::Norm, tp_norm_bytes);
                            if (auto n = rs.layers[schedule_[0].layer_idx].pre_attn_norm.forward_m_turn(
                                    st, rs.residual_f32, nullptr, rs.h_norm_f16, T, sp_dev,
                                    nullptr, nullptr, false, uses_muse_embed_norm()); !n.ok()) {
                                return n;
                            }
                        }

                        blocks::AttentionScratchBuffers asc{};
                        asc.q_f16        = rs.q_f16;
                        asc.k_f16        = rs.k_f16;
                        asc.v_f16        = rs.v_f16;
                        asc.gate_f16     = rs.gate_f16;
                        asc.attn_out_f16 = rs.attn_out_f16;
                        asc.gemm_scratch = rs.gemm_scratch;
                        asc.gemm_bytes   = rs.gemm_scratch_b;
                        asc.fa2_scratch  = rs.fa2_scratch;
                        asc.fa2_bytes    = rs.fa2_scratch_b;

                        for (size_t s = 0; s < schedule_.size(); ++s) {
                            const auto& step  = schedule_[s];
                            const auto& layer = rs.layers[step.layer_idx];
                            const auto& kvp   = rs.kv_pools.layer(step.kv_slot);

                            blocks::AttentionForwardInputs ain{};
                            ain.x_norm_f16          = rs.h_norm_f16;
                            ain.out_partial_f32     = rs.sublayer_f32;
                            ain.k_pool_dev          = kvp.k_pool_dev;
                            ain.v_pool_dev          = kvp.v_pool_dev;
                            ain.step_params_dev     = sp_dev;
                            ain.block_table_dev     = kvp.is_swa ? rs.kv_pools.swa_block_table_dev()
                                                                 : rs.kv_pools.full_block_table_dev();
                            ain.write_slots_dev     = rs.kv_pools.write_slots_dev();
                            ain.positions_dev       = is_tree_verify ? rs.positions_dev : nullptr;
                            ain.tree_mask_dev       = is_tree_verify ? rs.tree_mask_dev : nullptr;
                            ain.T                   = T;
                            ain.n_kv                = n_kv_total;
                            ain.pos_base            = start_pos;
                            ain.max_n_kv_hint       = (kvp.far_k_pool_dev != nullptr)
                                                          ? ((T <= 16u) ? spec_.max_ctx : 0u)
                                                          : ((T >= 8u && T <= 16u)
                                                                 ? wmma_fa2_bucket_hint(fa2_kv_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window)
                                                                 : ((T <= 16u) ? spec_.max_ctx : 0u));
                            ain.split_k_override    = gemm_split_k_override_;
                            ain.fa2_splits_override = (kvp.far_k_pool_dev != nullptr)
                                                          ? 0u
                                                          : select_wmma_fa2_splits_for_bucket(
                                                                T, rs.kv_assign.q_head_count, spec_.head_dim, fa2_kv_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window, rs.device_id);
                            ain.lora_hook           = load_cfg_.lora_hook;
                            ain.profiler            = rprof;
                            ain.far_k_pool_dev      = kvp.far_k_pool_dev;
                            ain.far_v_pool_dev      = kvp.far_v_pool_dev;
                            ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
                            ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;

                            const uint32_t attn_phase = static_cast<uint32_t>(2u * s + 1u);
                            const bool fuse_attn_q8 =
                                use_tp_q8 && (load_cfg_.lora_hook == nullptr) && layer.attn.has_local_work();
                            const bool fuse_attn_f16 =
                                !use_tp_q8 && use_tp_fp16 && (load_cfg_.lora_hook == nullptr) &&
                                layer.attn.has_local_work() &&
                                (kernels::can_fuse_gemm_peer_push_f16(
                                     spec_.hidden_size,
                                     layer.attn.config().n_head_q_local * spec_.head_dim,
                                     T, false, gemm_split_k_override_) ||
                                 kernels::can_fuse_gemm_prefill_peer_push_f16(
                                     spec_.hidden_size,
                                     layer.attn.config().n_head_q_local * spec_.head_dim,
                                     T, false));
                            kernels::GemmPeerPushQ8 attn_qp8{};
                            kernels::GemmPeerPushF16 attn_pp{};
                            if (fuse_attn_q8) {
                                attn_qp8.local_dst_q        = q8_q_ptr(rs.local_q8_slab_dev);
                                attn_qp8.local_dst_scales   = q8_s_ptr(rs.local_q8_slab_dev);
                                attn_qp8.peer_dst_q         = q8_q_ptr(ranks_[1u - r].peer_inbox_attn_f32);
                                attn_qp8.peer_dst_scales    = q8_s_ptr(ranks_[1u - r].peer_inbox_attn_f32);
                                attn_qp8.local_done_counter = rs.push_done_counter_dev;
                                attn_qp8.peer_signal_dev    = ranks_[1u - r].peer_signal_dev;
                                attn_qp8.step_params_dev    = sp_dev;
                                attn_qp8.phase_id           = attn_phase;
                                ain.peer_push_q8            = &attn_qp8;
                            } else if (fuse_attn_f16) {
                                attn_pp.peer_dst_f16       = ranks_[1u - r].peer_inbox_attn_f32;
                                attn_pp.local_done_counter = rs.push_done_counter_dev;
                                attn_pp.peer_signal_dev    = ranks_[1u - r].peer_signal_dev;
                                attn_pp.step_params_dev    = sp_dev;
                                attn_pp.phase_id           = attn_phase;
                                attn_pp.local_also_f16     = true;
                                ain.peer_push_f16          = &attn_pp;
                            }
                            if (auto lcst = emit_loop_conditioning_before_step(rs, st, s, T); !lcst.ok()) {
                                return lcst;
                            }
                            if (auto ast = layer.attn.forward_local(st, ain, asc); !ast.ok()) {
                                return ast;
                            }

                            if (use_tp_q8) {
                                if (!fuse_attn_q8) {
                                    kernels::PushPeerQ8Params qp{};
                                    qp.src_f32          = rs.sublayer_f32;
                                    qp.local_dst_q      = q8_q_ptr(rs.local_q8_slab_dev);
                                    qp.local_dst_scales = q8_s_ptr(rs.local_q8_slab_dev);
                                    qp.peer_dst_q       = q8_q_ptr(ranks_[1u - r].peer_inbox_attn_f32);
                                    qp.peer_dst_scales  = q8_s_ptr(ranks_[1u - r].peer_inbox_attn_f32);
                                    qp.count            = tp_elems;
                                    if (auto p = kernels::launch_push_peer_q8(st, qp); !p.ok()) {
                                        return p;
                                    }
                                    if (auto sg = kernels::launch_signal_peer_u64(
                                            st, ranks_[1u - r].peer_signal_dev, sp_dev, attn_phase); !sg.ok()) {
                                        return sg;
                                    }
                                }
                                {
                                    bench::RooflineProfiler::ScopedGpuPhase p_norm(
                                        rprof, st, bench::Phase::Norm, tp_norm_bytes * 2u);
                                    if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                            st, rs.residual_f32, nullptr, rs.h_norm_f16, T,
                                            sp_dev, nullptr, nullptr, false, false,
                                            nullptr, (r == 1u), rs.peer_signal_dev, attn_phase, nullptr,
                                            q8_q_ptr(rs.local_q8_slab_dev), q8_s_ptr(rs.local_q8_slab_dev),
                                            q8_q_ptr(rs.peer_inbox_attn_f32), q8_s_ptr(rs.peer_inbox_attn_f32)); !mt.ok()) {
                                        return mt;
                                    }
                                }
                            } else if (use_tp_fp16) {
                                if (!fuse_attn_f16) {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32_to_f16(
                                            st, rs.sublayer_f32, ranks_[1u - r].peer_inbox_attn_f32, tp_elems,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, attn_phase); !p.ok()) {
                                        return p;
                                    }
                                }
                                {
                                    bench::RooflineProfiler::ScopedGpuPhase p_norm(
                                        rprof, st, bench::Phase::Norm, tp_norm_bytes * 2u);
                                    if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                            st, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, T,
                                            sp_dev, nullptr, nullptr, false, false,
                                            nullptr, (r == 1u), rs.peer_signal_dev, attn_phase,
                                            static_cast<const void*>(rs.peer_inbox_attn_f32),
                                            nullptr, nullptr, nullptr, nullptr,
                                            fuse_attn_f16); !mt.ok()) {
                                        return mt;
                                    }
                                }
                            } else {
                                if (auto p = kernels::launch_push_peer_and_signal_f32(
                                        st, rs.sublayer_f32, ranks_[1u - r].peer_inbox_attn_f32, tp_elems,
                                        rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                        sp_dev, attn_phase); !p.ok()) {
                                    return p;
                                }
                                {
                                    bench::RooflineProfiler::ScopedGpuPhase p_norm(
                                        rprof, st, bench::Phase::Norm, tp_norm_bytes * 2u);
                                    if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                            st, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, T,
                                            sp_dev, nullptr, nullptr, false, false,
                                            rs.peer_inbox_attn_f32, (r == 1u), rs.peer_signal_dev, attn_phase); !mt.ok()) {
                                        return mt;
                                    }
                                }
                            }

                            const uint32_t ffn_phase = static_cast<uint32_t>(2u * s + 2u);
                            const bool fuse_ffn_q8 =
                                use_tp_q8 && (load_cfg_.lora_hook == nullptr) && layer.ffn.has_local_work();
                            const bool fuse_ffn_f16 =
                                !use_tp_q8 && use_tp_fp16 && (load_cfg_.lora_hook == nullptr) &&
                                layer.ffn.has_local_work() &&
                                (kernels::can_fuse_gemm_peer_push_f16(
                                     spec_.hidden_size,
                                     layer.ffn.config().ffn_local_size,
                                     T, false, gemm_split_k_override_) ||
                                 kernels::can_fuse_gemm_prefill_peer_push_f16(
                                     spec_.hidden_size,
                                     layer.ffn.config().ffn_local_size,
                                     T, false));
                            kernels::GemmPeerPushQ8 ffn_qp8{};
                            kernels::GemmPeerPushF16 ffn_pp{};
                            if (fuse_ffn_q8) {
                                ffn_qp8.local_dst_q        = q8_q_ptr(rs.local_q8_slab_dev);
                                ffn_qp8.local_dst_scales   = q8_s_ptr(rs.local_q8_slab_dev);
                                ffn_qp8.peer_dst_q         = q8_q_ptr(ranks_[1u - r].peer_inbox_ffn_f32);
                                ffn_qp8.peer_dst_scales    = q8_s_ptr(ranks_[1u - r].peer_inbox_ffn_f32);
                                ffn_qp8.local_done_counter = rs.push_done_counter_dev;
                                ffn_qp8.peer_signal_dev    = ranks_[1u - r].peer_signal_dev;
                                ffn_qp8.step_params_dev    = sp_dev;
                                ffn_qp8.phase_id           = ffn_phase;
                            } else if (fuse_ffn_f16) {
                                ffn_pp.peer_dst_f16       = ranks_[1u - r].peer_inbox_ffn_f32;
                                ffn_pp.local_done_counter = rs.push_done_counter_dev;
                                ffn_pp.peer_signal_dev    = ranks_[1u - r].peer_signal_dev;
                                ffn_pp.step_params_dev    = sp_dev;
                                ffn_pp.phase_id           = ffn_phase;
                                ffn_pp.local_also_f16     = true;
                            }
                            if (auto fst = layer.ffn.forward_local(
                                    st, rs.h_norm_f16, rs.ffn_hidden_f16, rs.sublayer_ffn_f32, T,
                                    rs.gemm_scratch, rs.gemm_scratch_b, load_cfg_.lora_hook,
                                    gemm_split_k_override_, rprof,
                                    fuse_ffn_f16 ? &ffn_pp : nullptr,
                                    fuse_ffn_q8 ? &ffn_qp8 : nullptr); !fst.ok()) {
                                return fst;
                            }

                            const float* next_pre_w = (s + 1u < schedule_.size())
                                                          ? rs.layers[schedule_[s + 1u].layer_idx].pre_attn_norm.config().pre_norm_w_f32
                                                          : rs.output_norm_w;
                            void* tap_f16 = nullptr;
                            if (T <= max_batch_tokens_) {
                                auto tap_it = tap_layer_to_slot_.find(step.layer_idx);
                                if (tap_it != tap_layer_to_slot_.end() &&
                                    step.iter + 1u >= (spec_.loop_config.is_active() ? spec_.loop_config.loop_count : 1u)) {
                                    const bool use_hdr = use_header_tap_bufs && (T <= max_lm_tokens_) &&
                                                         (tap_it->second < rs.header_tap_bufs_f16.size());
                                    tap_f16 = use_hdr ? rs.header_tap_bufs_f16[tap_it->second]
                                                      : rs.tap_bufs_f16[tap_it->second];
                                }
                            }
                            blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
                                layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
                            if (use_tp_q8) {
                                if (!fuse_ffn_q8) {
                                    kernels::PushPeerQ8Params qp{};
                                    qp.src_f32          = rs.sublayer_ffn_f32;
                                    qp.local_dst_q      = q8_q_ptr(rs.local_q8_slab_dev);
                                    qp.local_dst_scales = q8_s_ptr(rs.local_q8_slab_dev);
                                    qp.peer_dst_q       = q8_q_ptr(ranks_[1u - r].peer_inbox_ffn_f32);
                                    qp.peer_dst_scales  = q8_s_ptr(ranks_[1u - r].peer_inbox_ffn_f32);
                                    qp.count            = tp_elems;
                                    if (auto p = kernels::launch_push_peer_q8(st, qp); !p.ok()) {
                                        return p;
                                    }
                                    if (auto sg = kernels::launch_signal_peer_u64(
                                            st, ranks_[1u - r].peer_signal_dev, sp_dev, ffn_phase); !sg.ok()) {
                                        return sg;
                                    }
                                }
                                {
                                    bench::RooflineProfiler::ScopedGpuPhase p_norm(
                                        rprof, st, bench::Phase::Norm, tp_norm_bytes * 2u);
                                    if (auto mt = post_ffw_turn.forward_m_turn(
                                            st, rs.residual_f32, nullptr, rs.h_norm_f16, T,
                                            sp_dev, tap_f16, nullptr, capture_taps, false,
                                            nullptr, (r == 1u), rs.peer_signal_dev, ffn_phase, nullptr,
                                            q8_q_ptr(rs.local_q8_slab_dev), q8_s_ptr(rs.local_q8_slab_dev),
                                            q8_q_ptr(rs.peer_inbox_ffn_f32), q8_s_ptr(rs.peer_inbox_ffn_f32)); !mt.ok()) {
                                        return mt;
                                    }
                                }
                            } else if (use_tp_fp16) {
                                if (!fuse_ffn_f16) {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32_to_f16(
                                            st, rs.sublayer_ffn_f32, ranks_[1u - r].peer_inbox_ffn_f32, tp_elems,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, ffn_phase); !p.ok()) {
                                        return p;
                                    }
                                }
                                {
                                    bench::RooflineProfiler::ScopedGpuPhase p_norm(
                                        rprof, st, bench::Phase::Norm, tp_norm_bytes * 2u);
                                    if (auto mt = post_ffw_turn.forward_m_turn(
                                            st, rs.residual_f32, rs.sublayer_ffn_f32, rs.h_norm_f16, T,
                                            sp_dev, tap_f16, nullptr, capture_taps, false,
                                            nullptr, (r == 1u), rs.peer_signal_dev, ffn_phase,
                                            static_cast<const void*>(rs.peer_inbox_ffn_f32),
                                            nullptr, nullptr, nullptr, nullptr,
                                            fuse_ffn_f16); !mt.ok()) {
                                        return mt;
                                    }
                                }
                            } else {
                                if (auto p = kernels::launch_push_peer_and_signal_f32(
                                        st, rs.sublayer_ffn_f32, ranks_[1u - r].peer_inbox_ffn_f32, tp_elems,
                                        rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                        sp_dev, ffn_phase); !p.ok()) {
                                    return p;
                                }
                                {
                                    bench::RooflineProfiler::ScopedGpuPhase p_norm(
                                        rprof, st, bench::Phase::Norm, tp_norm_bytes * 2u);
                                    if (auto mt = post_ffw_turn.forward_m_turn(
                                            st, rs.residual_f32, rs.sublayer_ffn_f32, rs.h_norm_f16, T,
                                            sp_dev, tap_f16, nullptr, capture_taps, false,
                                            rs.peer_inbox_ffn_f32, (r == 1u), rs.peer_signal_dev, ffn_phase); !mt.ok()) {
                                        return mt;
                                    }
                                }
                            }
                        }

                        if (!run_lm_head) {
                            return core::Status::Ok();
                        }

                        void* lm_in_f16 = static_cast<uint16_t*>(rs.h_norm_f16) + lm_tok_offset * spec_.hidden_size;
                        blocks::LmHeadLocalInputs lmin{};
                        lmin.residual_f32         = rs.residual_f32 + lm_tok_offset * spec_.hidden_size;
                        lmin.norm_f16_buf         = lm_in_f16;
                        lmin.logits_local_f32     = rs.logits_f32;
                        lmin.vtopk_local_dev      = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
                        lmin.gemm_scratch         = rs.gemm_scratch;
                        lmin.gemm_scratch_bytes   = rs.gemm_scratch_b;
                        lmin.vtopk_scratch        = rs.vtopk_scratch;
                        lmin.vtopk_scratch_bytes  = rs.vtopk_scratch_b;
                        lmin.step_params_dev      = sp_dev;
                        lmin.grammar_bitmask_dev  = has_grammar ? rs.grammar_mask_dev : nullptr;
                        lmin.bitmask_stride_words = grammar_stride_words;
                        lmin.T                      = T_lm;
                        lmin.skip_norm              = true;
                        lmin.preserve_scaled_logits = load_cfg_.capture_full_logits || !verify_sample;
                        lmin.split_k_override       = gemm_split_k_override_;
                        lmin.lora_hook            = load_cfg_.lora_hook;
                        lmin.profiler             = rprof;
                        if (auto lmst = rs.lm_head.forward_local_logits_and_vtopk(st, lmin); !lmst.ok()) {
                            return lmst;
                        }
                        if (r == 1u) {
                            if (auto ss = kernels::launch_signal_peer_u64(
                                    st, ranks_[0].peer_signal_dev, sp_dev, vtopk_phase); !ss.ok()) {
                                return ss;
                            }
                            st.flush();
                            return core::Status::Ok();
                        }
                        if (auto ws = kernels::launch_wait_peer_signal_u64(
                                st, ranks_[0].peer_signal_dev, sp_dev, vtopk_phase); !ws.ok()) {
                            return ws;
                        }
                        const auto sp = make_dfs_sample_params();
                        core::Status mst = core::Status::Ok();
                        {
                            bench::RooflineProfiler::ScopedGpuPhase p_samp(
                                rprof, st, bench::Phase::Sample,
                                static_cast<uint64_t>(T_lm) * world_size * sizeof(kernels::VTopKRow));
                            mst = blocks::LmHeadBlock::merge_ranks_and_sample(
                                st,
                                vtopk_ptr_table_pinned_.device_as<const kernels::VTopKRow* const>(),
                                world_size,
                                vtopk_merged_pinned_.device_as<kernels::VTopKRow>(),
                                sp);
                        }
                        st.flush();
                        return mst;
                    }); !pst.ok()) {
                    return pst;
                }
                fused_whole_tp2_sample = run_lm_head;
            } else {

            auto launch_attn_for_rank = [&](uint32_t r, size_t s) -> core::Status {
                auto& rs   = ranks_[r];
                auto& strm = tp_world_.stream(r);
                auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                if (!guard.ok()) return guard.status();
                bench::RooflineProfiler* rprof = (r == 0u) ? prof_ptr : nullptr;
                const auto& step = schedule_[s];

                auto body = [&](runtime::HipStream& st) -> core::Status {
                    const auto* sp_dev = rs.step_params.device_ptr();
                    if (s == 0u) {
                        {
                            bench::RooflineProfiler::ScopedGpuPhase p_emb(
                                rprof, st, bench::Phase::Other,
                                static_cast<uint64_t>(T) * spec_.hidden_size * sizeof(float));
                            if (auto e = kernels::embed_lookup_repacked(
                                    st, rs.W_embd, rs.active_tokens_dev, T, rs.residual_f32, 1.0f); !e.ok()) {
                                return e;
                            }
                            if (load_cfg_.lora_hook != nullptr) {
                                if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                                        st, rs.active_tokens_dev, T, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                                    return lst;
                                }
                            }
                            if (auto vi = inject_image_embeddings_after_lookup(rs, st, T); !vi.ok()) {
                                return vi;
                            }
                        }
                        {
                            bench::RooflineProfiler::ScopedGpuPhase p_norm(
                                rprof, st, bench::Phase::Norm, tp_norm_bytes);
                            if (auto n = rs.layers[step.layer_idx].pre_attn_norm.forward_m_turn(
                                    st, rs.residual_f32, nullptr, rs.h_norm_f16, T, sp_dev, nullptr, nullptr, false, uses_muse_embed_norm()); !n.ok()) {
                                return n;
                            }
                        }
                    } else {
                        const auto& prev_step  = schedule_[s - 1u];
                        const auto& prev_layer = rs.layers[prev_step.layer_idx];
                        const float* next_pre_w = rs.layers[step.layer_idx].pre_attn_norm.config().pre_norm_w_f32;
                        void* tap_f16 = nullptr;
                        if (T <= max_batch_tokens_) {
                            auto tap_it = tap_layer_to_slot_.find(prev_step.layer_idx);
                            if (tap_it != tap_layer_to_slot_.end() &&
                                prev_step.iter + 1u >= (spec_.loop_config.is_active() ? spec_.loop_config.loop_count : 1u)) {
                                const bool use_hdr = use_header_tap_bufs && (T <= max_lm_tokens_) &&
                                                     (tap_it->second < rs.header_tap_bufs_f16.size());
                                tap_f16 = use_hdr ? rs.header_tap_bufs_f16[tap_it->second]
                                                  : rs.tap_bufs_f16[tap_it->second];
                            }
                        }
                        blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
                            prev_layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
                        // Peer's FFN partial was already pushed via posted BAR1 write into LOCAL peer_inbox_ffn!
                        {
                            bench::RooflineProfiler::ScopedGpuPhase p_norm(
                                rprof, st, bench::Phase::Norm, tp_norm_bytes * 2u);
                            if (use_tp_q8) {
                                if (auto mt = post_ffw_turn.forward_m_turn(
                                        st, rs.residual_f32, nullptr, rs.h_norm_f16, T,
                                        sp_dev, tap_f16, nullptr, capture_taps, false,
                                        nullptr, (r == 1u), nullptr, 0u, nullptr,
                                        q8_q_ptr(rs.local_q8_slab_dev), q8_s_ptr(rs.local_q8_slab_dev),
                                        q8_q_ptr(rs.peer_inbox_ffn_f32), q8_s_ptr(rs.peer_inbox_ffn_f32)); !mt.ok()) {
                                    return mt;
                                }
                            } else {
                                if (auto mt = post_ffw_turn.forward_m_turn(
                                        st, rs.residual_f32, rs.sublayer_ffn_f32, rs.h_norm_f16, T,
                                        sp_dev, tap_f16, nullptr, capture_taps, false,
                                        rs.peer_inbox_ffn_f32, (r == 1u)); !mt.ok()) {
                                    return mt;
                                }
                            }
                        }
                    }

                    const auto& layer = rs.layers[step.layer_idx];
                    const auto& kvp   = rs.kv_pools.layer(step.kv_slot);
                    blocks::AttentionScratchBuffers asc{};
                    asc.q_f16        = rs.q_f16;
                    asc.k_f16        = rs.k_f16;
                    asc.v_f16        = rs.v_f16;
                    asc.gate_f16     = rs.gate_f16;
                    asc.attn_out_f16 = rs.attn_out_f16;
                    asc.gemm_scratch = rs.gemm_scratch;
                    asc.gemm_bytes   = rs.gemm_scratch_b;
                    asc.fa2_scratch  = rs.fa2_scratch;
                    asc.fa2_bytes    = rs.fa2_scratch_b;

                    blocks::AttentionForwardInputs ain{};
                    ain.x_norm_f16       = rs.h_norm_f16;
                    ain.out_partial_f32  = rs.sublayer_f32;
                    ain.k_pool_dev       = kvp.k_pool_dev;
                    ain.v_pool_dev       = kvp.v_pool_dev;
                    ain.step_params_dev  = sp_dev;
                    ain.block_table_dev  = kvp.is_swa ? rs.kv_pools.swa_block_table_dev()
                                                      : rs.kv_pools.full_block_table_dev();
                    ain.write_slots_dev  = rs.kv_pools.write_slots_dev();
                    ain.positions_dev    = is_tree_verify ? rs.positions_dev : nullptr;
                    ain.tree_mask_dev    = is_tree_verify ? rs.tree_mask_dev : nullptr;
                    ain.T                = T;
                    ain.n_kv             = n_kv_total;
                    ain.pos_base         = start_pos;
                    ain.max_n_kv_hint       = (kvp.far_k_pool_dev != nullptr)
                                                  ? ((T <= 16u) ? spec_.max_ctx : 0u)
                                                  : ((T >= 8u && T <= 16u)
                                                         ? wmma_fa2_bucket_hint(fa2_kv_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window)
                                                         : ((T <= 16u) ? spec_.max_ctx : 0u));
                    ain.split_k_override    = gemm_split_k_override_;
                    ain.fa2_splits_override = (kvp.far_k_pool_dev != nullptr)
                                                  ? 0u
                                                  : select_wmma_fa2_splits_for_bucket(
                                                        T, rs.kv_assign.q_head_count, spec_.head_dim, fa2_kv_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window, rs.device_id);
                    ain.lora_hook           = load_cfg_.lora_hook;
                    ain.profiler            = rprof;
                    ain.far_k_pool_dev      = kvp.far_k_pool_dev;
                    ain.far_v_pool_dev      = kvp.far_v_pool_dev;
                    ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
                    ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
                    const bool fuse_attn_q8 =
                        use_tp_q8 && (load_cfg_.lora_hook == nullptr) && layer.attn.has_local_work();
                    kernels::GemmPeerPushQ8 attn_qp8{};
                    if (fuse_attn_q8) {
                        attn_qp8.local_dst_q      = q8_q_ptr(rs.local_q8_slab_dev);
                        attn_qp8.local_dst_scales = q8_s_ptr(rs.local_q8_slab_dev);
                        attn_qp8.peer_dst_q       = q8_q_ptr(ranks_[1u - r].peer_inbox_attn_f32);
                        attn_qp8.peer_dst_scales  = q8_s_ptr(ranks_[1u - r].peer_inbox_attn_f32);
                        ain.peer_push_q8          = &attn_qp8;
                    }
                    if (auto lcst = emit_loop_conditioning_before_step(rs, st, s, T); !lcst.ok()) {
                        return lcst;
                    }
                    if (auto ast = layer.attn.forward_local(st, ain, asc); !ast.ok()) {
                        return ast;
                    }
                    if (fuse_attn_q8) {
                        return core::Status::Ok();
                    }
                    if (use_tp_q8) {
                        // Fallback when lora_hook != nullptr or !has_local_work(): standalone Q8 quant + push
                        kernels::PushPeerQ8Params qp{};
                        qp.src_f32          = rs.sublayer_f32;
                        qp.local_dst_q      = q8_q_ptr(rs.local_q8_slab_dev);
                        qp.local_dst_scales = q8_s_ptr(rs.local_q8_slab_dev);
                        qp.peer_dst_q       = q8_q_ptr(ranks_[1u - r].peer_inbox_attn_f32);
                        qp.peer_dst_scales  = q8_s_ptr(ranks_[1u - r].peer_inbox_attn_f32);
                        qp.count            = tp_elems;
                        return kernels::launch_push_peer_q8(st, qp);
                    }
                    // Posted 128-bit BAR1 P2P write directly into peer GPU's local inbox (~5.8us @ T=16)!
                    return kernels::launch_push_peer_f32(
                        st, rs.sublayer_f32, ranks_[1u - r].peer_inbox_attn_f32, tp_elems);
                };

                if (graph_ok) {
                    const runtime::GraphKey key{
                        kGraphTagTpP2pAttnBase + static_cast<uint32_t>(s), T, q8_seg_aux};
                    if (auto g = rs.graph_cache.execute_or_capture(key, strm, body); !g.ok()) {
                        return g;
                    }
                } else {
                    if (auto g = body(strm); !g.ok()) {
                        return g;
                    }
                }
                return rs.tp_attn_ready_event.record(strm);
            };

            auto launch_ffn_for_rank = [&](uint32_t r, size_t s) -> core::Status {
                auto& rs   = ranks_[r];
                auto& strm = tp_world_.stream(r);
                auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                if (!guard.ok()) return guard.status();
                bench::RooflineProfiler* rprof = (r == 0u) ? prof_ptr : nullptr;
                const auto& step = schedule_[s];

                auto body = [&](runtime::HipStream& st) -> core::Status {
                    const auto& layer  = rs.layers[step.layer_idx];
                    const auto* sp_dev = rs.step_params.device_ptr();
                    // Peer's Attn partial was already pushed via posted BAR1 write into LOCAL peer_inbox_attn!
                    {
                        bench::RooflineProfiler::ScopedGpuPhase p_norm(
                            rprof, st, bench::Phase::Norm, tp_norm_bytes * 2u);
                        if (use_tp_q8) {
                            if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                    st, rs.residual_f32, nullptr, rs.h_norm_f16, T,
                                    sp_dev, nullptr, nullptr, false, false,
                                    nullptr, (r == 1u), nullptr, 0u, nullptr,
                                    q8_q_ptr(rs.local_q8_slab_dev), q8_s_ptr(rs.local_q8_slab_dev),
                                    q8_q_ptr(rs.peer_inbox_attn_f32), q8_s_ptr(rs.peer_inbox_attn_f32)); !mt.ok()) {
                                return mt;
                            }
                        } else {
                            if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                    st, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, T,
                                    sp_dev, nullptr, nullptr, false, false,
                                    rs.peer_inbox_attn_f32, (r == 1u)); !mt.ok()) {
                                return mt;
                            }
                        }
                    }
                    const bool fuse_ffn_q8 =
                        use_tp_q8 && (load_cfg_.lora_hook == nullptr) && layer.ffn.has_local_work();
                    kernels::GemmPeerPushQ8 ffn_qp8{};
                    if (fuse_ffn_q8) {
                        ffn_qp8.local_dst_q      = q8_q_ptr(rs.local_q8_slab_dev);
                        ffn_qp8.local_dst_scales = q8_s_ptr(rs.local_q8_slab_dev);
                        ffn_qp8.peer_dst_q       = q8_q_ptr(ranks_[1u - r].peer_inbox_ffn_f32);
                        ffn_qp8.peer_dst_scales  = q8_s_ptr(ranks_[1u - r].peer_inbox_ffn_f32);
                    }
                    if (auto fst = layer.ffn.forward_local(
                            st, rs.h_norm_f16, rs.ffn_hidden_f16, rs.sublayer_ffn_f32, T,
                            rs.gemm_scratch, rs.gemm_scratch_b, load_cfg_.lora_hook,
                            gemm_split_k_override_, rprof,
                            nullptr, fuse_ffn_q8 ? &ffn_qp8 : nullptr); !fst.ok()) {
                        return fst;
                    }
                    if (fuse_ffn_q8) {
                        return core::Status::Ok();
                    }
                    if (use_tp_q8) {
                        kernels::PushPeerQ8Params qp{};
                        qp.src_f32          = rs.sublayer_ffn_f32;
                        qp.local_dst_q      = q8_q_ptr(rs.local_q8_slab_dev);
                        qp.local_dst_scales = q8_s_ptr(rs.local_q8_slab_dev);
                        qp.peer_dst_q       = q8_q_ptr(ranks_[1u - r].peer_inbox_ffn_f32);
                        qp.peer_dst_scales  = q8_s_ptr(ranks_[1u - r].peer_inbox_ffn_f32);
                        qp.count            = tp_elems;
                        return kernels::launch_push_peer_q8(st, qp);
                    }
                    // Posted 128-bit BAR1 P2P write directly into peer GPU's local inbox (~5.8us @ T=16)!
                    return kernels::launch_push_peer_f32(
                        st, rs.sublayer_ffn_f32, ranks_[1u - r].peer_inbox_ffn_f32, tp_elems);
                };

                if (graph_ok) {
                    const runtime::GraphKey key{
                        kGraphTagTpP2pFfnBase + static_cast<uint32_t>(s), T, q8_seg_aux};
                    if (auto g = rs.graph_cache.execute_or_capture(key, strm, body); !g.ok()) {
                        return g;
                    }
                } else {
                    if (auto g = body(strm); !g.ok()) {
                        return g;
                    }
                }
                return rs.tp_ffn_ready_event.record(strm);
            };

            for (size_t s = 0; s < schedule_.size(); ++s) {
                if (s > 0u) {
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        if (auto ws = tp_world_.stream(r).wait(ranks_[1u - r].tp_ffn_ready_event); !ws.ok()) {
                            return ws;
                        }
                    }
                }
                for (uint32_t r = 0u; r < 2u; ++r) {
                    if (auto st = launch_attn_for_rank(r, s); !st.ok()) {
                        return st;
                    }
                }
                for (uint32_t r = 0u; r < 2u; ++r) {
                    if (auto ws = tp_world_.stream(r).wait(ranks_[1u - r].tp_attn_ready_event); !ws.ok()) {
                        return ws;
                    }
                }
                for (uint32_t r = 0u; r < 2u; ++r) {
                    if (auto st = launch_ffn_for_rank(r, s); !st.ok()) {
                        return st;
                    }
                }
            }

            // Final layer M-Turn #2 (+ optional LM head + local VTopK) after waiting peer FFN ready!
            for (uint32_t r = 0u; r < 2u; ++r) {
                if (auto ws = tp_world_.stream(r).wait(ranks_[1u - r].tp_ffn_ready_event); !ws.ok()) {
                    return ws;
                }
            }

            const auto& last_step = schedule_.back();
            for (uint32_t r = 0u; r < 2u; ++r) {
                auto& rs   = ranks_[r];
                auto& strm = tp_world_.stream(r);
                auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                if (!guard.ok()) return guard.status();
                bench::RooflineProfiler* rprof = (r == 0u) ? prof_ptr : nullptr;

                auto run_final = [&](runtime::HipStream& st) -> core::Status {
                    const auto& last_layer = rs.layers[last_step.layer_idx];
                    void* tap_f16 = nullptr;
                    if (T <= max_batch_tokens_) {
                        auto tap_it = tap_layer_to_slot_.find(last_step.layer_idx);
                        if (tap_it != tap_layer_to_slot_.end() &&
                            last_step.iter + 1u >= (spec_.loop_config.is_active() ? spec_.loop_config.loop_count : 1u)) {
                            const bool use_hdr = use_header_tap_bufs && (T <= max_lm_tokens_) &&
                                                 (tap_it->second < rs.header_tap_bufs_f16.size());
                            tap_f16 = use_hdr ? rs.header_tap_bufs_f16[tap_it->second]
                                              : rs.tap_bufs_f16[tap_it->second];
                        }
                    }
                    blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
                        last_layer.post_ffw_norm_w, rs.output_norm_w, spec_.hidden_size, spec_.rms_eps});
                    {
                        bench::RooflineProfiler::ScopedGpuPhase p_norm(
                            rprof, st, bench::Phase::Norm, tp_norm_bytes * 2u);
                        if (use_tp_q8) {
                            if (auto mt = post_ffw_turn.forward_m_turn(
                                    st, rs.residual_f32, nullptr, rs.h_norm_f16, T,
                                    rs.step_params.device_ptr(), tap_f16, nullptr, capture_taps, false,
                                    nullptr, (r == 1u), nullptr, 0u, nullptr,
                                    q8_q_ptr(rs.local_q8_slab_dev), q8_s_ptr(rs.local_q8_slab_dev),
                                    q8_q_ptr(rs.peer_inbox_ffn_f32), q8_s_ptr(rs.peer_inbox_ffn_f32)); !mt.ok()) {
                                return mt;
                            }
                        } else {
                            if (auto mt = post_ffw_turn.forward_m_turn(
                                    st, rs.residual_f32, rs.sublayer_ffn_f32, rs.h_norm_f16, T,
                                    rs.step_params.device_ptr(), tap_f16, nullptr, capture_taps, false,
                                    rs.peer_inbox_ffn_f32, (r == 1u)); !mt.ok()) {
                                return mt;
                            }
                        }
                    }
                    if (!run_lm_head) {
                        return core::Status::Ok();
                    }
                    void* lm_in_f16 = static_cast<uint16_t*>(rs.h_norm_f16) + lm_tok_offset * spec_.hidden_size;
                    blocks::LmHeadLocalInputs lmin{};
                    lmin.residual_f32         = rs.residual_f32 + lm_tok_offset * spec_.hidden_size;
                    lmin.norm_f16_buf         = lm_in_f16;
                    lmin.logits_local_f32     = rs.logits_f32;
                    lmin.vtopk_local_dev      = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
                    lmin.gemm_scratch         = rs.gemm_scratch;
                    lmin.gemm_scratch_bytes   = rs.gemm_scratch_b;
                    lmin.vtopk_scratch        = rs.vtopk_scratch;
                    lmin.vtopk_scratch_bytes  = rs.vtopk_scratch_b;
                    lmin.step_params_dev      = rs.step_params.device_ptr();
                    lmin.grammar_bitmask_dev  = has_grammar ? rs.grammar_mask_dev : nullptr;
                    lmin.bitmask_stride_words = grammar_stride_words;
                    lmin.T                      = T_lm;
                    lmin.skip_norm              = true;
                    lmin.preserve_scaled_logits = load_cfg_.capture_full_logits || !verify_sample;
                    lmin.split_k_override       = gemm_split_k_override_;
                    lmin.lora_hook            = load_cfg_.lora_hook;
                    lmin.profiler             = rprof;
                    return rs.lm_head.forward_local_logits_and_vtopk(st, lmin);
                };

                if (graph_ok) {
                    const runtime::GraphKey key{kGraphTagTpP2pFinalM2Lm, T_lm, graph_aux | (use_tp_q8 ? 32u : 0u)};
                    if (auto g = rs.graph_cache.execute_or_capture(key, strm, run_final); !g.ok()) {
                        return g;
                    }
                } else {
                    if (auto g = run_final(strm); !g.ok()) {
                        return g;
                    }
                }
                if (run_lm_head) {
                    if (auto re = rs.vtopk_ready_event.record(strm); !re.ok()) {
                        return re;
                    }
                }
            }
            } // end else (!use_bar1_prefill_signals)
            } // end else (!whole-model graph)

            tp_world_.record_fused_p2p_allreduce(
                static_cast<uint64_t>(schedule_.size()) * 2ull,
                static_cast<uint64_t>(schedule_.size()) * 2ull * static_cast<uint64_t>(T) * spec_.hidden_size,
                !launched_whole_tp2 && use_tp_q8);

            if (run_lm_head && !fused_whole_tp2_sample) {
                auto& s0 = tp_world_.stream(0);
                if (auto ws = s0.wait(ranks_[1].vtopk_ready_event); !ws.ok()) {
                    return ws;
                }
                const auto sp = make_dfs_sample_params();
                bench::RooflineProfiler::ScopedGpuPhase p_samp(
                    prof_ptr, s0, bench::Phase::Sample,
                    static_cast<uint64_t>(T_lm) * world_size * sizeof(kernels::VTopKRow));
                if (auto st = blocks::LmHeadBlock::merge_ranks_and_sample(
                        s0,
                        vtopk_ptr_table_pinned_.device_as<const kernels::VTopKRow* const>(),
                        world_size,
                        vtopk_merged_pinned_.device_as<kernels::VTopKRow>(),
                        sp); !st.ok()) {
                    return st;
                }
            }
        } else {
        std::vector<float*> rank_sublayer_ptrs(world_size, nullptr);
        for (uint32_t r = 0u; r < world_size; ++r) {
            rank_sublayer_ptrs[r] = ranks_[r].sublayer_f32;
        }

        // Segment 0: embed lookup + layer-0 pre-norm
        if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rs = ranks_[r];
                bench::RooflineProfiler* rprof = (r == 0u) ? prof_ptr : nullptr;
                auto run_embed = [&](runtime::HipStream& s) -> core::Status {
                    const auto* sp_dev = rs.step_params.device_ptr();
                    {
                        bench::RooflineProfiler::ScopedGpuPhase p_emb(
                            rprof, s, bench::Phase::Other, static_cast<uint64_t>(T) * spec_.hidden_size * sizeof(float));
                        if (auto e = kernels::embed_lookup_repacked(
                                s, rs.W_embd, rs.active_tokens_dev, T, rs.residual_f32, 1.0f); !e.ok()) {
                            return e;
                        }
                        if (load_cfg_.lora_hook != nullptr) {
                            if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                                    s, rs.active_tokens_dev, T, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                                return lst;
                            }
                        }
                        if (auto vi = inject_image_embeddings_after_lookup(rs, s, T); !vi.ok()) {
                            return vi;
                        }
                    }
                    bench::RooflineProfiler::ScopedGpuPhase p_norm(rprof, s, bench::Phase::Norm, tp_norm_bytes);
                    return rs.layers[schedule_[0].layer_idx].pre_attn_norm.forward_m_turn(
                        s, rs.residual_f32, nullptr, rs.h_norm_f16, T, sp_dev, nullptr, nullptr, false, uses_muse_embed_norm());
                };
                if (use_static_graph && run_lm_head && !profiling) {
                    const runtime::GraphKey key{kGraphTagTpSegEmbed, T, is_tree_verify ? 1u : 0u};
                    return rs.graph_cache.execute_or_capture(key, tp_world_.stream(r), run_embed);
                }
                return run_embed(tp_world_.stream(r));
            }); !st.ok()) {
            return st;
        }

        // Per-layer Attention -> AllReduce -> M-Turn#1 + FFN -> AllReduce -> M-Turn#2
        for (size_t s = 0; s < schedule_.size(); ++s) {
            const auto& step = schedule_[s];

            // Attention local forward per rank
            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs = ranks_[r];
                    bench::RooflineProfiler* rprof = (r == 0u) ? prof_ptr : nullptr;
                    auto run_attn = [&](runtime::HipStream& strm) -> core::Status {
                        const auto& layer = rs.layers[step.layer_idx];
                        const auto& kvp   = rs.kv_pools.layer(step.kv_slot);
                        blocks::AttentionScratchBuffers asc{};
                        asc.q_f16        = rs.q_f16;
                        asc.k_f16        = rs.k_f16;
                        asc.v_f16        = rs.v_f16;
                        asc.gate_f16     = rs.gate_f16;
                        asc.attn_out_f16 = rs.attn_out_f16;
                        asc.gemm_scratch = rs.gemm_scratch;
                        asc.gemm_bytes   = rs.gemm_scratch_b;
                        asc.fa2_scratch  = rs.fa2_scratch;
                        asc.fa2_bytes    = rs.fa2_scratch_b;

                        blocks::AttentionForwardInputs ain{};
                        ain.x_norm_f16       = rs.h_norm_f16;
                        ain.out_partial_f32  = rs.sublayer_f32;
                        ain.k_pool_dev       = kvp.k_pool_dev;
                        ain.v_pool_dev       = kvp.v_pool_dev;
                        ain.step_params_dev  = rs.step_params.device_ptr();
                        ain.block_table_dev  = kvp.is_swa ? rs.kv_pools.swa_block_table_dev()
                                                          : rs.kv_pools.full_block_table_dev();
                        ain.write_slots_dev  = rs.kv_pools.write_slots_dev();
                        ain.positions_dev    = is_tree_verify ? rs.positions_dev : nullptr;
                        ain.tree_mask_dev    = is_tree_verify ? rs.tree_mask_dev : nullptr;
                        ain.T                = T;
                        ain.n_kv             = n_kv_total;
                        ain.pos_base         = start_pos;
                        ain.max_n_kv_hint       = (kvp.far_k_pool_dev != nullptr)
                                                      ? ((T <= 16u) ? spec_.max_ctx : 0u)
                                                      : ((T >= 8u && T <= 16u)
                                                             ? wmma_fa2_bucket_hint(fa2_kv_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window)
                                                             : ((T <= 16u) ? spec_.max_ctx : 0u));
                        ain.split_k_override    = gemm_split_k_override_;
                        ain.fa2_splits_override = (kvp.far_k_pool_dev != nullptr)
                                                      ? 0u
                                                      : select_wmma_fa2_splits_for_bucket(
                                                            T, rs.kv_assign.q_head_count, spec_.head_dim, fa2_kv_bkt, spec_.max_ctx, kvp.is_swa, spec_.swa_window, rs.device_id);
                        ain.lora_hook           = load_cfg_.lora_hook;
                        ain.profiler            = rprof;
                        ain.far_k_pool_dev      = kvp.far_k_pool_dev;
                        ain.far_v_pool_dev      = kvp.far_v_pool_dev;
                        ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
                        ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
                        if (auto lcst = emit_loop_conditioning_before_step(rs, strm, s, T); !lcst.ok()) {
                            return lcst;
                        }
                        return layer.attn.forward_local(strm, ain, asc);
                    };
                    if (use_static_graph && run_lm_head && !profiling) {
                        const runtime::GraphKey key{
                            kGraphTagTpSegAttnBase + static_cast<uint32_t>(s),
                            T,
                            (is_tree_verify ? 1u : 0u) | wmma_fa2_bucket_bits(fa2_kv_bkt)};
                        return rs.graph_cache.execute_or_capture(key, tp_world_.stream(r), run_attn);
                    }
                    return run_attn(tp_world_.stream(r));
                }); !st.ok()) {
                return st;
            }

            // Deterministic Attention W_o AllReduce across all N ranks
            {
                bench::RooflineProfiler::ScopedHostPhase p_tp(prof_ptr, bench::Phase::TpP2p, tp_p2p_bytes);
                if (auto st = blocks::AttentionBlock::allreduce_output(
                        tp_world_, rank_sublayer_ptrs, T, spec_.hidden_size, tp_q8_prefill_threshold_); !st.ok()) {
                    return st;
                }
            }

            // M-Turn #1 + Dense FFN local forward per rank
            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs = ranks_[r];
                    bench::RooflineProfiler* rprof = (r == 0u) ? prof_ptr : nullptr;
                    auto run_ffn = [&](runtime::HipStream& strm) -> core::Status {
                        const auto& layer  = rs.layers[step.layer_idx];
                        const auto* sp_dev = rs.step_params.device_ptr();
                        {
                            bench::RooflineProfiler::ScopedGpuPhase p_norm(rprof, strm, bench::Phase::Norm, tp_norm_bytes * 2u);
                            if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                    strm, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, T, sp_dev); !mt.ok()) {
                                return mt;
                            }
                        }
                        return layer.ffn.forward_local(
                            strm, rs.h_norm_f16, rs.ffn_hidden_f16, rs.sublayer_f32, T,
                            rs.gemm_scratch, rs.gemm_scratch_b, load_cfg_.lora_hook,
                            gemm_split_k_override_, rprof);
                    };
                    if (use_static_graph && run_lm_head && !profiling) {
                        const runtime::GraphKey key{
                            kGraphTagTpSegFfnBase + static_cast<uint32_t>(s),
                            T,
                            is_tree_verify ? 1u : 0u};
                        return rs.graph_cache.execute_or_capture(key, tp_world_.stream(r), run_ffn);
                    }
                    return run_ffn(tp_world_.stream(r));
                }); !st.ok()) {
                return st;
            }

            // Deterministic FFN W_down AllReduce across all N ranks
            {
                bench::RooflineProfiler::ScopedHostPhase p_tp(prof_ptr, bench::Phase::TpP2p, tp_p2p_bytes);
                if (auto st = blocks::DenseFfnBlock::allreduce_output(
                        tp_world_, rank_sublayer_ptrs, T, spec_.hidden_size, tp_q8_prefill_threshold_); !st.ok()) {
                    return st;
                }
            }

            // M-Turn #2: post_ffw_norm + residual + optional tap + next pre-norm (or output_norm)
            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs    = ranks_[r];
                    auto& layer = rs.layers[step.layer_idx];
                    bench::RooflineProfiler* rprof = (r == 0u) ? prof_ptr : nullptr;
                    const float* next_pre_w = (s + 1u < schedule_.size())
                                                  ? rs.layers[schedule_[s + 1u].layer_idx].pre_attn_norm.config().pre_norm_w_f32
                                                  : rs.output_norm_w;
                    void* tap_f16 = nullptr;
                    if (T <= max_batch_tokens_) {
                        auto tap_it = tap_layer_to_slot_.find(step.layer_idx);
                        if (tap_it != tap_layer_to_slot_.end() &&
                            step.iter + 1u >= (spec_.loop_config.is_active() ? spec_.loop_config.loop_count : 1u)) {
                            const bool use_hdr = use_header_tap_bufs && (T <= max_lm_tokens_) &&
                                                 (tap_it->second < rs.header_tap_bufs_f16.size());
                            tap_f16 = use_hdr ? rs.header_tap_bufs_f16[tap_it->second]
                                              : rs.tap_bufs_f16[tap_it->second];
                        }
                    }
                    blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
                        layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
                    bench::RooflineProfiler::ScopedGpuPhase p_norm(
                        rprof, tp_world_.stream(r), bench::Phase::Norm, tp_norm_bytes * 2u);
                    return post_ffw_turn.forward_m_turn(
                        tp_world_.stream(r), rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, T,
                        rs.step_params.device_ptr(), tap_f16, nullptr, capture_taps);
                }); !st.ok()) {
                return st;
            }
        }

        // Split-row LM Head + local VTopK on every rank -> rank-0 merge + GPU DFS sample
        if (run_lm_head) {
            const size_t lm_tok_offset = (T > T_lm) ? static_cast<size_t>(T - T_lm) : 0u;
            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs = ranks_[r];
                    bench::RooflineProfiler* rprof = (r == 0u) ? prof_ptr : nullptr;
                    auto run_lm = [&](runtime::HipStream& strm) -> core::Status {
                        void* lm_in_f16 = static_cast<uint16_t*>(rs.h_norm_f16) + lm_tok_offset * spec_.hidden_size;
                        blocks::LmHeadLocalInputs lmin{};
                        lmin.residual_f32        = rs.residual_f32 + lm_tok_offset * spec_.hidden_size;
                        lmin.norm_f16_buf        = lm_in_f16;
                        lmin.logits_local_f32    = rs.logits_f32;
                        lmin.vtopk_local_dev     = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
                        lmin.gemm_scratch        = rs.gemm_scratch;
                        lmin.gemm_scratch_bytes  = rs.gemm_scratch_b;
                        lmin.vtopk_scratch       = rs.vtopk_scratch;
                        lmin.vtopk_scratch_bytes = rs.vtopk_scratch_b;
                        lmin.step_params_dev      = rs.step_params.device_ptr();
                        lmin.grammar_bitmask_dev  = has_grammar ? rs.grammar_mask_dev : nullptr;
                        lmin.bitmask_stride_words = grammar_stride_words;
                        lmin.T                      = T_lm;
                        lmin.skip_norm              = true;
                        lmin.preserve_scaled_logits = load_cfg_.capture_full_logits || !verify_sample;
                        lmin.split_k_override       = gemm_split_k_override_;
                        lmin.lora_hook              = load_cfg_.lora_hook;
                        lmin.profiler               = rprof;
                        return rs.lm_head.forward_local_logits_and_vtopk(strm, lmin);
                    };
                    if (use_static_graph && !profiling) {
                        const runtime::GraphKey key{kGraphTagTpSegLmHead, T_lm, graph_aux};
                        if (auto g = rs.graph_cache.execute_or_capture(key, tp_world_.stream(r), run_lm); !g.ok()) {
                            return g;
                        }
                    } else {
                        if (auto g = run_lm(tp_world_.stream(r)); !g.ok()) {
                            return g;
                        }
                    }
                    return rs.vtopk_ready_event.record(tp_world_.stream(r));
                }); !st.ok()) {
                return st;
            }

            // Rank 0 waits on all ranks' coherent VTopK rows, merges, and runs GPU DFS sampler
            auto& s0 = tp_world_.stream(0);
            for (uint32_t r = 1u; r < world_size; ++r) {
                if (auto ws = s0.wait(ranks_[r].vtopk_ready_event); !ws.ok()) {
                    return ws;
                }
            }
            kernels::DfsSampleParams sp{};
            sp.vtopk_dev          = vtopk_merged_pinned_.device_as<const kernels::VTopKRow>();
            sp.draft_tokens_dev   = verify_sample ? (ranks_[0].active_tokens_dev + lm_tok_offset) : nullptr;
            sp.tree_parent_dev    = verify_sample ? ranks_[0].tree_parent_dev : nullptr;
            sp.draft_probs_dev    = verify_sample ? ranks_[0].draft_probs_dev : nullptr;
            sp.history_tokens_dev = (hist_len > 0u) ? ranks_[0].history_tokens_dev : nullptr;
            sp.step_params_dev    = ranks_[0].step_params.device_ptr();
            sp.mailbox_dev        = mailbox_.device_ptr();
            sp.step_seq           = next_seq;
            sp.T                  = T_lm;
            sp.n_nodes            = verify_sample ? n_tree_nodes : 1u;
            sp.history_len        = hist_len;
            sp.temperature        = sampling.temperature;
            sp.top_k              = sampling.top_k;
            sp.top_p              = sampling.top_p;
            sp.min_p              = sampling.min_p;
            sp.typical_p          = sampling.typical_p;
            sp.repeat_penalty     = sampling.repeat_penalty;
            sp.presence_penalty   = sampling.presence_penalty;
            sp.frequency_penalty  = sampling.frequency_penalty;
            sp.rng_seed           = sampling.rng_seed;
            sp.rng_counter        = sampling.rng_counter;

            bench::RooflineProfiler::ScopedGpuPhase p_samp(
                prof_ptr, s0, bench::Phase::Sample,
                static_cast<uint64_t>(T_lm) * world_size * sizeof(kernels::VTopKRow));
            if (auto st = blocks::LmHeadBlock::merge_ranks_and_sample(
                    s0,
                    vtopk_ptr_table_pinned_.device_as<const kernels::VTopKRow* const>(),
                    world_size,
                    vtopk_merged_pinned_.device_as<kernels::VTopKRow>(),
                    sp); !st.ok()) {
                return st;
            }
        }
        } // end else (!use_fused_tp2_p2p)
    }

    // 3. Synchronize / lock-free coherent mailbox readback
    if (!run_lm_head) {
        auto st = tp_world_.synchronize_all();
        if (st.ok() && profiling) {
            roofline_profiler_.flush_gpu_events();
        }
        return st;
    }

    if (auto ws = mailbox_.wait_for_seq(next_seq, std::chrono::milliseconds(15000), &tp_world_.stream(0)); !ws.ok()) {
        return ws;
    }
    if (profiling) {
        roofline_profiler_.flush_gpu_events();
    }

    const auto* mb = mailbox_.host_ptr();
    out_step.accepted_count = std::min<uint32_t>(mb->accepted_count, runtime::CoherentMailbox::kMaxAcceptedTokens);
    for (uint32_t i = 0u; i < out_step.accepted_count; ++i) {
        out_step.accepted_tokens[i] = mb->accepted_tokens[i];
        out_step.accepted_slots[i]  = mb->accepted_slots[i];
    }
    out_step.next_token = (out_step.accepted_count > 0u)
                              ? out_step.accepted_tokens[out_step.accepted_count - 1u]
                              : mb->next_anchor_id;
    out_step.step_seq   = next_seq;

    // Optional raw full-vocab logit gather ONLY when explicitly enabled (--parity-check)
    if (load_cfg_.capture_full_logits) {
        if (auto st = gather_full_logits_from_ranks(T_lm); !st.ok()) {
            return st;
        }
    }

    return core::Status::Ok();
#endif
}

core::Status MuseGlimmerRunner::apply_kv_cow_copies(std::span<const kv::BlockCopyOp> copies) {
    if (copies.empty()) {
        return core::Status::Ok();
    }
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "apply_kv_cow_copies requires HIP");
#else
    return tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
        auto& rs     = ranks_[r];
        auto& stream = tp_world_.stream(r);
        const uint32_t n_head_kv = rs.kv_assign.kv_head_count;
        if (n_head_kv == 0u) {
            return core::Status::Ok();
        }
        for (const auto& op : copies) {
            if (op.src_block < 0 || op.dst_block < 0 || op.valid_tokens == 0u) {
                continue;
            }
            for (uint32_t l = 0u; l < rs.kv_pools.num_layers(); ++l) {
                const auto& kvp = rs.kv_pools.layer(l);
                if (kvp.is_swa != op.is_swa) {
                    continue;
                }
                kernels::KvCopyBlockPartialParams cp{};
                cp.k_pool       = kvp.k_pool_dev;
                cp.v_pool       = kvp.v_pool_dev;
                cp.src_block    = static_cast<uint32_t>(op.src_block);
                cp.dst_block    = static_cast<uint32_t>(op.dst_block);
                cp.valid_tokens = op.valid_tokens;
                cp.n_head_kv    = n_head_kv;
                cp.head_dim     = spec_.head_dim;
                cp.k_dtype      = load_cfg_.kv_k_dtype;
                cp.v_dtype      = load_cfg_.kv_v_dtype;
                if (auto st = kernels::launch_kv_copy_block_partial(stream, cp); !st.ok()) {
                    return st;
                }
            }
        }
        return core::Status::Ok();
    });
#endif
}

core::Status MuseGlimmerRunner::record_single_gpu_batch_decode(
    RankState& rs,
    uint32_t B,
    uint32_t max_n_kv_hint) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)rs; (void)B; (void)max_n_kv_hint;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "record_single_gpu_batch_decode requires HIP");
#else
    const auto& stream = tp_world_.stream(rs.rank);
    const runtime::StepParams*      sp_dev  = rs.step_params.device_ptr();
    const runtime::BatchStepParams* bsp_dev = rs.batch_step_params.device_ptr();
    bench::RooflineProfiler*        prof    = roofline_profiler_.is_enabled() ? &roofline_profiler_ : nullptr;
    const uint64_t norm_bytes = static_cast<uint64_t>(B) * spec_.hidden_size * (sizeof(float) + sizeof(uint16_t));

    // 1. Batched token embedding lookup [B] -> FP32 residual [B, H]
    {
        bench::RooflineProfiler::ScopedGpuPhase p_emb(
            prof, stream, bench::Phase::Other, static_cast<uint64_t>(B) * spec_.hidden_size * sizeof(float));
        if (auto st = kernels::embed_lookup_repacked(
                stream, rs.W_embd, rs.active_tokens_dev, B, rs.residual_f32, 1.0f); !st.ok()) {
            return st;
        }
        if (load_cfg_.lora_hook != nullptr) {
            if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                    stream, rs.active_tokens_dev, B, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                return lst;
            }
        }
    }

    // 2. Initial Muse scaleless embed_norm (Muse-only) + layer-0 pre-attention RMSNorm -> FP16 [B, H]
    {
        bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, stream, bench::Phase::Norm, norm_bytes);
        if (auto st = rs.layers[schedule_[0].layer_idx].pre_attn_norm.forward_m_turn(
                stream, rs.residual_f32, nullptr, rs.h_norm_f16, B, sp_dev, nullptr, nullptr, false, uses_muse_embed_norm()); !st.ok()) {
            return st;
        }
    }

    blocks::AttentionScratchBuffers asc{};
    asc.q_f16        = rs.q_f16;
    asc.k_f16        = rs.k_f16;
    asc.v_f16        = rs.v_f16;
    asc.gate_f16     = rs.gate_f16;
    asc.attn_out_f16 = rs.attn_out_f16;
    asc.gemm_scratch = rs.gemm_scratch;
    asc.gemm_bytes   = rs.gemm_scratch_b;
    asc.fa2_scratch  = rs.fa2_scratch;
    asc.fa2_bytes    = rs.fa2_scratch_b;

    // 3. Static layer loop (weights read ONCE across all B slots!)
    for (size_t s = 0; s < schedule_.size(); ++s) {
        const auto& step  = schedule_[s];
        const auto& layer = rs.layers[step.layer_idx];
        const auto& kvp   = rs.kv_pools.layer(step.kv_slot);

        blocks::AttentionBatchedForwardInputs ain{};
        ain.x_norm_f16          = rs.h_norm_f16;
        ain.out_partial_f32     = rs.sublayer_f32;
        ain.k_pool_dev          = kvp.k_pool_dev;
        ain.v_pool_dev          = kvp.v_pool_dev;
        ain.batch_params_dev    = bsp_dev;
        ain.B                   = B;
        ain.max_n_kv_hint       = max_n_kv_hint;
        ain.split_k_override    = gemm_split_k_override_;
        ain.fa2_splits_override = 0u;
        ain.lora_hook           = load_cfg_.lora_hook;
        ain.profiler            = prof;
        ain.far_k_pool_dev      = kvp.far_k_pool_dev;
        ain.far_v_pool_dev      = kvp.far_v_pool_dev;
        ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
        ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;

        if (auto st = emit_loop_conditioning_before_step(rs, stream, s, B); !st.ok()) {
            return st;
        }

        if (auto st = layer.attn.forward_local_batched(stream, ain, asc); !st.ok()) {
            return st;
        }

        {
            bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, stream, bench::Phase::Norm, norm_bytes * 2u);
            if (auto st = layer.post_attn_to_ffn.forward_m_turn(
                    stream, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, B, sp_dev); !st.ok()) {
                return st;
            }
        }

        if (auto st = layer.ffn.forward_local(
                stream, rs.h_norm_f16, rs.ffn_hidden_f16, rs.sublayer_f32, B,
                rs.gemm_scratch, rs.gemm_scratch_b, load_cfg_.lora_hook,
                gemm_split_k_override_, prof); !st.ok()) {
            return st;
        }

        const float* next_pre_w = (s + 1u < schedule_.size())
                                      ? rs.layers[schedule_[s + 1u].layer_idx].pre_attn_norm.config().pre_norm_w_f32
                                      : rs.output_norm_w;
        blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
            layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
        {
            bench::RooflineProfiler::ScopedGpuPhase p_norm(prof, stream, bench::Phase::Norm, norm_bytes * 2u);
            if (auto st = post_ffw_turn.forward_m_turn(
                    stream, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, B, sp_dev); !st.ok()) {
                return st;
            }
        }
    }

    // 4. Batched LM Head + per-slot grammar bitmask + local VTopK across all B slots
    blocks::LmHeadLocalInputs lmin{};
    lmin.residual_f32        = rs.residual_f32;
    lmin.norm_f16_buf        = rs.h_norm_f16;
    lmin.logits_local_f32    = rs.logits_f32;
    lmin.vtopk_local_dev     = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
    lmin.gemm_scratch        = rs.gemm_scratch;
    lmin.gemm_scratch_bytes  = rs.gemm_scratch_b;
    lmin.vtopk_scratch       = rs.vtopk_scratch;
    lmin.vtopk_scratch_bytes = rs.vtopk_scratch_b;
    lmin.batch_params_dev    = bsp_dev;
    lmin.T                   = B;
    lmin.skip_norm           = true;
    lmin.split_k_override    = (rs.compact_dense_scratch && rs.lm_head.config().vocab_local >= 8192u)
                                   ? 0u
                                   : gemm_split_k_override_;
    lmin.lora_hook           = load_cfg_.lora_hook;
    lmin.profiler            = prof;

    if (auto st = rs.lm_head.forward_local_logits_and_vtopk(stream, lmin); !st.ok()) {
        return st;
    }

    // 5. On-GPU batched multi-slot sampler -> BatchDecodeMailbox (zero hipStreamSynchronize!)
    kernels::BatchSampleParams bsp{};
    bsp.vtopk_dev        = rs.vtopk_local_pinned.device_as<const kernels::VTopKRow>();
    bsp.batch_params_dev = bsp_dev;
    bsp.mailbox_dev      = batch_mailbox_.device_ptr();
    bsp.B                = B;

    bench::RooflineProfiler::ScopedGpuPhase p_samp(
        prof, stream, bench::Phase::Sample, static_cast<uint64_t>(B) * sizeof(kernels::VTopKRow));
    return blocks::LmHeadBlock::merge_ranks_and_sample_batch(stream, nullptr, 1u, nullptr, bsp);
#endif
}

core::Status MuseGlimmerRunner::maybe_run_elastic_kv_downquant() {
    if (!elastic_kv_ctrl_.enabled()) {
        return core::Status::Ok();
    }
    auto ops_res = elastic_kv_ctrl_.plan_downquant_batch(kv_manager_);
    if (!ops_res.ok()) {
        return ops_res.status();
    }
    const auto& ops = ops_res.value();
    if (ops.empty()) {
        return core::Status::Ok();
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const uint32_t num_pairs  = static_cast<uint32_t>(ops.size());
    const size_t   pair_bytes = static_cast<size_t>(num_pairs) * sizeof(kv::ElasticBlockPair);
    const bool     in_place   = (load_cfg_.elastic_kv.mode == kv::ElasticKvMode::InPlace);

    auto launch_st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
        auto& rs     = ranks_[r];
        auto& stream = tp_world_.stream(r);
        if (rs.kv_assign.kv_head_count == 0u) {
            return core::Status::Ok();
        }
        if (rs.elastic_pairs_dev == nullptr || !rs.elastic_pairs_pinned.valid() ||
            rs.elastic_pairs_capacity < num_pairs) {
            return core::Status::Error(
                core::ErrorCode::InternalError,
                "MuseGlimmerRunner: Elastic KV staging buffer not initialized or too small");
        }
        auto guard = runtime::HipDeviceGuard::make(rs.device_id);
        if (!guard.ok()) {
            return guard.status();
        }
        if (rs.elastic_upload_pending) {
            if (auto w = rs.elastic_upload_done_event.synchronize(); !w.ok()) {
                return w;
            }
            rs.elastic_upload_pending = false;
        }
        auto* h_pairs = rs.elastic_pairs_pinned.host_as<kv::ElasticBlockPair>();
        for (uint32_t i = 0u; i < num_pairs; ++i) {
            h_pairs[i].src_block = ops[i].src_block;
            h_pairs[i].dst_block = ops[i].dst_block;
        }
        const hipError_t err = hipMemcpyAsync(
            rs.elastic_pairs_dev,
            h_pairs,
            pair_bytes,
            hipMemcpyHostToDevice,
            stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(
                err, "MuseGlimmerRunner: hipMemcpyAsync(elastic_pairs)", rs.device_id);
        }
        if (auto re = rs.elastic_upload_done_event.record(stream); !re.ok()) {
            return re;
        }
        rs.elastic_upload_pending = true;

        for (uint32_t l = 0u; l < rs.kv_pools.num_layers(); ++l) {
            const auto& kvp = rs.kv_pools.layer(l);
            if (kvp.is_swa) {
                continue;
            }
            kv::ElasticKvDownquantParams dp{};
            dp.near_k_pool  = kvp.k_pool_dev;
            dp.near_v_pool  = kvp.v_pool_dev;
            dp.far_k_pool   = in_place ? kvp.k_pool_dev : kvp.far_k_pool_dev;
            dp.far_v_pool   = in_place ? kvp.v_pool_dev : kvp.far_v_pool_dev;
            dp.pairs_dev    = rs.elastic_pairs_dev;
            dp.num_pairs    = num_pairs;
            dp.n_head_kv    = rs.kv_assign.kv_head_count;
            dp.head_dim     = spec_.head_dim;
            dp.near_k_dtype = load_cfg_.kv_k_dtype;
            dp.near_v_dtype = load_cfg_.kv_v_dtype;
            dp.far_k_dtype  = load_cfg_.elastic_kv.far_k_dtype;
            dp.far_v_dtype  = load_cfg_.elastic_kv.far_v_dtype;
            dp.in_place     = in_place;
            if (auto st = kv::launch_elastic_kv_downquant(stream, dp); !st.ok()) {
                return st;
            }
        }
        return core::Status::Ok();
    });
    if (!launch_st.ok()) {
        elastic_kv_ctrl_.abort_downquant_batch(kv_manager_, ops);
        return launch_st;
    }
    return elastic_kv_ctrl_.commit_downquant_batch(kv_manager_, ops);
#else
    elastic_kv_ctrl_.abort_downquant_batch(kv_manager_, ops);
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware, "Elastic KV downquant requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Result<kv::SlotAllocationResult> MuseGlimmerRunner::allocate_slots_with_pin_reclaim(
    uint32_t seq_id,
    uint32_t n_tokens) {
    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }
    auto alloc = kv_manager_.allocate_slots(seq_id, n_tokens);
    if (alloc.ok() || alloc.error_code() != core::ErrorCode::OutOfMemory) {
        return alloc;
    }
    bool logged = false;
    while (prefix_tree_.unpin_oldest_unreferenced_prefix()) {
        if (!logged) {
            core::log_printf(
                core::LogLevel::Warn,
                "muse_glimmer",
                "KV pool OOM allocating %u tokens for seq %u; reclaiming unreferenced pinned VRAM prefix(es) "
                "(remaining pinned_full=%u pinned_swa=%u)",
                n_tokens,
                seq_id,
                kv_manager_.pinned_full_blocks(),
                kv_manager_.pinned_swa_blocks());
            logged = true;
        }
        alloc = kv_manager_.allocate_slots(seq_id, n_tokens);
        if (alloc.ok() || alloc.error_code() != core::ErrorCode::OutOfMemory) {
            return alloc;
        }
    }
    return alloc;
}

core::Result<StepOutput> MuseGlimmerRunner::prefill(const ForwardRequest& req) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    if (req.tokens.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "prefill: empty token sequence");
    }
    if (req.tokens.size() > spec_.max_ctx) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "prefill: prompt exceeds max_ctx");
    }

    if (kv_manager_.has_seq(req.seq_id)) {
        (void)kv_manager_.free_seq(req.seq_id);
        seq_tokens_.erase(req.seq_id);
    }

    const uint32_t total_len = static_cast<uint32_t>(req.tokens.size());
    uint32_t prefix_matched  = 0u;
    const bool allow_prefix_cache = req.use_prefix_cache && req.image_embeddings.empty();

    // 1. O(1) RadixPrefixTree matching (always leave at least 1 trailing token for LM head!)
    if (allow_prefix_cache && total_len > kernels::kKvBlockSize) {
        auto match = prefix_tree_.match_prefix(req.tokens.subspan(0, total_len - 1u));
        const bool can_reuse =
            (match.matched_tokens > 0u) &&
            (!kv_manager_.config().has_swa_layers() || match.swa_tail_valid);
        if (can_reuse) {
            if (auto st = kv_manager_.attach_prefix(
                    req.seq_id,
                    match.matched_tokens,
                    match.full_block_ids,
                    match.swa_block_ids,
                    match.swa_start_logical_blk); st.ok()) {
                prefix_matched        = match.matched_tokens;
                prefix_reused_total_ += prefix_matched;
            }
        }
    }

    // 2. Chunked prefill of uncached suffix [prefix_matched, total_len) respecting SWA ring safety,
    //    optional --spec-skip-prefill-taps, and optional --spec-prefill-evict DynamicPool leasing!
    StepOutput out{};
    out.prefix_matched_tokens = prefix_matched;

    pending_prefill_tap_tokens_    = 0u;
    pending_prefill_tap_seq_id_    = 0u;
    pending_prefill_tap_uses_host_ = false;
    pending_header_tap_count_      = 0u;
    pending_header_tap_seq_id_     = 0u;

    const bool has_drafter      = (drafter_ != nullptr);
    const bool use_drafter      = req.capture_taps && has_drafter;
    const bool has_overflow_ffn = !ranks_.empty() && !ranks_[0].overflow_ffn_meta.empty();
    const bool drafter_wants_taps =
        use_drafter && !drafter_->target_tap_layers().empty() && !rank0_tap_ptrs_cache_.empty();
    const bool want_tail_taps =
        !rank0_tap_ptrs_cache_.empty() && req.capture_taps;
    const uint32_t uncached = total_len - prefix_matched;
    const auto t_prefill_start =
        req.on_prefill_progress ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (req.on_prefill_progress) {
        req.on_prefill_progress(prefix_matched, 0u, uncached, 0.0);
    }
    const bool do_evict =
        (use_drafter || (has_drafter && has_overflow_ffn)) &&
        (load_cfg_.spec_prefill_evict_tokens > 0u) &&
        (uncached >= load_cfg_.spec_prefill_evict_tokens) &&
        !drafter_->is_evicted();

    if (use_drafter) {
        drafter_->reset_state();
        if (auto st = drafter_->observe_prompt(req.tokens); !st.ok()) {
            return st;
        }
    }

    const uint32_t drafter_win =
        use_drafter ? std::max<uint32_t>(1u, drafter_->tap_tail_window()) : 2048u;
    const uint32_t hdr_len = static_cast<uint32_t>(req.speculative_header_tokens.size());
    const bool can_fuse_hdr =
        (hdr_len > 0u) &&
        (hdr_len < DraftTree::kMaxNodes) &&
        (hdr_len + 1u <= max_lm_tokens_) &&
        req.grammar_bitmask.empty() &&
        !load_cfg_.capture_full_logits &&
        (total_len + hdr_len <= spec_.max_ctx) &&
        (max_batch_tokens_ > hdr_len);
    uint32_t tail_len = 0u;
    if (do_evict && uncached > 1u) {
        if (!want_tail_taps) {
            // Bench/non-tap prefill: keep drafter evicted across the entire prefill for full 2-slot staging!
            tail_len = 0u;
        } else if (uncached > drafter_win) {
            // Real long prompts (> drafter_win, e.g. 8K/16K/32K) capture only the final drafter_win (2048) tail.
            tail_len = drafter_win;
        } else if (has_overflow_ffn && uncached <= max_batch_tokens_ && uncached >= 512u) {
            // Real 2K DENSE_HOST_STREAM prefill: execute as ONE single chunk with evicted drafter + 2-slot staging!
            tail_len = uncached;
        } else {
            // Compact toy prompts (<= drafter_win) keep a clean prefix/tail split so eviction & tap-skipping exercise.
            tail_len = std::min<uint32_t>(max_lm_tokens_, std::max<uint32_t>(1u, uncached / 2u));
        }
    } else if (want_tail_taps) {
        tail_len = std::min<uint32_t>(uncached, drafter_win);
    }
    if (can_fuse_hdr && tail_len > 0u && uncached > max_batch_tokens_) {
        // Reserve hdr_len slots inside the final tail chunk so causal header verification
        // piggybacks on the final prefill pass with ZERO extra chunks or forward passes!
        tail_len = std::min<uint32_t>(tail_len, max_batch_tokens_ - hdr_len);
    }
    const uint32_t tail_start = total_len - tail_len;

    if (do_evict && (prefix_matched < tail_start || has_overflow_ffn)) {
        for (auto& rs : ranks_) {
            if (!rs.overflow_ffn_meta.empty()) {
                // Release staging lease cleanly before drafter eviction so DynamicPool coalesces into 1 contiguous slab!
                release_staging_lease(rs);
            }
        }
        if (auto st = drafter_->evict_for_prefill(); !st.ok()) {
            return st;
        }
        ++spec_prefill_evict_cycles_;
    }

    uint32_t cursor = prefix_matched;
    uint32_t verified_hdr_count = 0u;
    while (cursor < total_len) {
        const bool in_tail     = (tail_len > 0u) && (cursor >= tail_start);
        const uint32_t rem_seg = (!in_tail && tail_len > 0u) ? (tail_start - cursor) : (total_len - cursor);
        uint32_t max_lim       = max_batch_tokens_;
        if (load_cfg_.ubatch_fit_nkv) {
            const uint32_t live_n_kv = std::max<uint32_t>(cursor, 1u);
            auto fitted = runtime::fit_prefill_ubatch_for_nkv(prefill_scratch_cfg_, live_n_kv);
            if (fitted.ok()) {
                max_lim                     = std::min<uint32_t>(max_lim, fitted.value().fitted_ubatch);
                last_prefill_nkv_bucket_    = fitted.value().bucket_n_kv;
                last_prefill_fitted_ubatch_ = fitted.value().fitted_ubatch;
                ++ubatch_fit_invocations_;
            }
        }
        uint32_t req_chunk           = std::min<uint32_t>(max_lim, rem_seg);
        if (elastic_kv_ctrl_.enabled() && kv_manager_.config().has_far_full_pool()) {
            if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
                return dq;
            }
            const uint32_t avail_near = kv_manager_.reclaimable_full_blocks();
            req_chunk = kv::compute_elastic_kv_prefill_chunk(req_chunk, avail_near);
        }
        const uint32_t chunk         = kv_manager_.config().max_safe_prefill_chunk(cursor, req_chunk);
        const bool is_last_chunk     = (cursor + chunk == total_len);
        const bool use_fused_hdr     =
            is_last_chunk && can_fuse_hdr &&
            (chunk + hdr_len <= max_lim) &&
            (!elastic_kv_ctrl_.enabled() || (chunk + hdr_len <= req_chunk)) &&
            (kv_manager_.config().max_safe_prefill_chunk(cursor, chunk + hdr_len) == chunk + hdr_len);
        const uint32_t exec_chunk    = use_fused_hdr ? (chunk + hdr_len) : chunk;
        const bool skip_non_tail_tap = !in_tail && (load_cfg_.spec_skip_prefill_taps || do_evict);
        const bool capture_this_chunk =
            want_tail_taps && !skip_non_tail_tap && (exec_chunk <= max_batch_tokens_);
        if (want_tail_taps && skip_non_tail_tap) {
            ++prefill_taps_skipped_chunks_;
        }

        auto alloc = allocate_slots_with_pin_reclaim(req.seq_id, exec_chunk);
        if (!alloc.ok()) {
            return alloc.status();
        }
        if (auto cow = apply_kv_cow_copies(alloc.value().cow_copies); !cow.ok()) {
            return cow;
        }

        struct ImageSpanGuard {
            std::span<const ImageEmbeddingSpan>& dst;
            uint32_t&                            off;
            ~ImageSpanGuard() noexcept {
                dst = {};
                off = 0u;
            }
        } img_guard{active_image_embeddings_, active_chunk_prompt_offset_};
        active_image_embeddings_    = req.image_embeddings;
        active_chunk_prompt_offset_ = cursor;

        std::vector<int32_t> fused_tokens;
        DraftTree            hdr_chain{};
        std::span<const int32_t> exec_tokens = req.tokens.subspan(cursor, chunk);
        const DraftTree*         tail_tree   = nullptr;
        if (use_fused_hdr) {
            fused_tokens.reserve(exec_chunk);
            fused_tokens.insert(fused_tokens.end(), exec_tokens.begin(), exec_tokens.end());
            fused_tokens.insert(
                fused_tokens.end(),
                req.speculative_header_tokens.begin(),
                req.speculative_header_tokens.end());
            exec_tokens = fused_tokens;

            hdr_chain.n_nodes        = hdr_len + 1u;
            hdr_chain.pad_to         = hdr_len + 1u;
            hdr_chain.tokens[0]      = req.tokens[total_len - 1u];
            hdr_chain.parents[0]     = -1;
            hdr_chain.depths[0]      = 0u;
            hdr_chain.draft_probs[0] = 1.0f;
            for (uint32_t hi = 0u; hi < hdr_len; ++hi) {
                hdr_chain.tokens[hi + 1u]      = req.speculative_header_tokens[hi];
                hdr_chain.parents[hi + 1u]     = static_cast<int32_t>(hi);
                hdr_chain.depths[hi + 1u]      = hi + 1u;
                hdr_chain.draft_probs[hi + 1u] = 1.0f;
            }
            tail_tree = &hdr_chain;
        }

        if (auto st = execute_forward_batch(
                req.seq_id,
                exec_tokens,
                alloc.value().write_slots,
                alloc.value().full_block_table,
                alloc.value().swa_block_table,
                alloc.value().start_pos,
                alloc.value().new_len,
                req.sampling,
                false, // Direct async launches for prefill (ADR-0004)
                is_last_chunk,
                false,
                tail_tree,
                capture_this_chunk,
                is_last_chunk ? req.grammar_bitmask : std::span<const uint32_t>{},
                is_last_chunk ? req.history_tokens : std::span<const int32_t>{},
                out); !st.ok()) {
            return st;
        }

        uint32_t chunk_tap_tokens = chunk;
        if (use_fused_hdr) {
            verified_hdr_count = (out.accepted_count > 1u)
                                     ? std::min<uint32_t>(out.accepted_count - 1u, hdr_len)
                                     : 0u;
            const uint32_t final_kv_len = total_len + verified_hdr_count;
            if (final_kv_len < total_len + hdr_len) {
                if (auto tr = kv_manager_.truncate_seq(req.seq_id, final_kv_len); !tr.ok()) {
                    return tr;
                }
            }
            chunk_tap_tokens = chunk + verified_hdr_count;
        }
        if (max_parallel_slots_ > 1u && !is_last_chunk) {
            (void)kv_manager_.trim_expired_swa_blocks(req.seq_id);
        }
        if (elastic_kv_ctrl_.enabled()) {
            if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
                return dq;
            }
        }

        if (capture_this_chunk && drafter_wants_taps) {
            const bool chunk_used_host_taps =
                !ranks_.empty() && ranks_[0].compact_dense_scratch &&
                (exec_chunk > max_lm_tokens_) && !rank0_prefill_tap_ptrs_cache_.empty();
            const auto& tap_ptrs = chunk_used_host_taps ? rank0_prefill_tap_ptrs_cache_ : rank0_tap_ptrs_cache_;
            if (!is_last_chunk) {
                // Multi-chunk tail: ingest earlier tail chunks before the next chunk overwrites tap buffers!
                if (drafter_->is_evicted()) {
                    for (auto& rs : ranks_) {
                        if (!rs.overflow_ffn_meta.empty()) {
                            release_staging_lease(rs);
                        }
                    }
                    if (auto st = drafter_->restore_after_prefill(tp_world_.stream(0), ranks_[0].arena); !st.ok()) {
                        return st;
                    }
                }
                if (auto st = drafter_->ingest_taps(
                        tp_world_.stream(0),
                        tap_ptrs.data(),
                        static_cast<uint32_t>(tap_ptrs.size()),
                        chunk,
                        nullptr); !st.ok()) {
                    return st;
                }
            } else {
                // Defer final chunk's restore_after_prefill() + ingest_taps() out of prefill() TTFT:
                // tap buffers remain intact until the very first speculative_step() consumes them AFTER token #0!
                pending_prefill_tap_tokens_    = chunk_tap_tokens;
                pending_prefill_tap_seq_id_    = req.seq_id;
                pending_prefill_tap_uses_host_ = chunk_used_host_taps;
                pending_drafter_restore_       = drafter_->is_evicted();
            }
        }
        cursor                += chunk;
        out.prefilled_tokens  += chunk;
        prefill_tokens_total_ += chunk;
        if (req.on_prefill_progress) {
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_prefill_start).count();
            req.on_prefill_progress(prefix_matched, out.prefilled_tokens, uncached, elapsed_ms);
        }
    }
    if ((use_drafter || has_overflow_ffn) && has_drafter && drafter_->is_evicted()) {
        pending_drafter_restore_ = true;
    }

    out.seq_len_after = kv_manager_.seq_len(req.seq_id);

    // 3. Track sequence token history and register complete 16-token blocks in RadixPrefixTree
    auto& hist = seq_tokens_[req.seq_id];
    hist.allow_prefix_cache = allow_prefix_cache;
    hist.tokens.assign(req.tokens.begin(), req.tokens.end());
    for (uint32_t hi = 0u; hi < verified_hdr_count; ++hi) {
        hist.tokens.push_back(req.speculative_header_tokens[hi]);
    }
    if (allow_prefix_cache && hist.tokens.size() >= kernels::kKvBlockSize) {
        (void)prefix_tree_.insert_prefix(
            hist.tokens,
            kv_manager_.full_block_table(req.seq_id),
            kv_manager_.swa_block_table(req.seq_id));
    }
    if (max_parallel_slots_ > 1u) {
        (void)kv_manager_.trim_expired_swa_blocks(req.seq_id);
    }

    return out;
}

core::Result<PrefillSliceOutput> MuseGlimmerRunner::prefill_slice(const PrefillSliceRequest& req) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    if (req.full_prompt_tokens.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "prefill_slice: empty token sequence");
    }
    const uint32_t total_len = static_cast<uint32_t>(req.full_prompt_tokens.size());
    if (total_len > spec_.max_ctx) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "prefill_slice: prompt exceeds max_ctx");
    }
    if (req.cursor >= total_len) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "prefill_slice: cursor out of range");
    }

    PrefillSliceOutput out{};
    uint32_t cursor = req.cursor;
    const bool allow_prefix_cache = req.use_prefix_cache && req.image_embeddings.empty();

    const bool has_drafter = (drafter_ != nullptr);
    const bool drafter_wants_taps =
        req.capture_taps && has_drafter &&
        !drafter_->target_tap_layers().empty() && !rank0_tap_ptrs_cache_.empty();

    if (cursor == 0u) {
        pending_prefill_tap_tokens_    = 0u;
        pending_prefill_tap_seq_id_    = 0u;
        pending_prefill_tap_uses_host_ = false;
        pending_header_tap_count_      = 0u;
        pending_header_tap_seq_id_     = 0u;
        if (kv_manager_.has_seq(req.seq_id)) {
            (void)kv_manager_.free_seq(req.seq_id);
            seq_tokens_.erase(req.seq_id);
        }
        if (allow_prefix_cache && total_len > kernels::kKvBlockSize) {
            auto match = prefix_tree_.match_prefix(req.full_prompt_tokens.subspan(0, total_len - 1u));
            const bool can_reuse =
                (match.matched_tokens > 0u) &&
                (!kv_manager_.config().has_swa_layers() || match.swa_tail_valid);
            if (can_reuse) {
                if (auto st = kv_manager_.attach_prefix(
                        req.seq_id,
                        match.matched_tokens,
                        match.full_block_ids,
                        match.swa_block_ids,
                        match.swa_start_logical_blk); st.ok()) {
                    cursor                     = match.matched_tokens;
                    out.prefix_matched_tokens  = match.matched_tokens;
                    prefix_reused_total_      += match.matched_tokens;
                }
            }
        }
        if (req.capture_taps && has_drafter) {
            drafter_->reset_state();
            if (auto st = drafter_->observe_prompt(req.full_prompt_tokens); !st.ok()) {
                return st;
            }
        }
        // WP 1C.4: Honor --spec-prefill-evict on HTTP prefill_slice() as well so valinor-server
        // 2k/8k/16k/32k prefills evict DFlash2 and get full 2-slot DynamicPool staging!
        const uint32_t uncached_total = total_len - cursor;
        if (has_drafter &&
            (load_cfg_.spec_prefill_evict_tokens > 0u) &&
            (uncached_total >= load_cfg_.spec_prefill_evict_tokens) &&
            !drafter_->is_evicted()) {
            for (auto& rs : ranks_) {
                if (!rs.overflow_ffn_meta.empty()) {
                    release_staging_lease(rs);
                }
            }
            if (auto st = drafter_->evict_for_prefill(); !st.ok()) {
                return st;
            }
            ++spec_prefill_evict_cycles_;
        }
    }

    const uint32_t drafter_win =
        (req.capture_taps && has_drafter) ? std::max<uint32_t>(1u, drafter_->tap_tail_window()) : 2048u;
    const bool drafter_currently_evicted = has_drafter && drafter_->is_evicted();
    uint32_t tail_start = 0u;
    if (total_len > drafter_win) {
        tail_start = total_len - drafter_win;
    } else if (drafter_currently_evicted && total_len > max_batch_tokens_) {
        const uint32_t compact_tail = std::min<uint32_t>(max_lm_tokens_, std::max<uint32_t>(1u, total_len / 2u));
        tail_start = total_len - compact_tail;
    }
    const uint32_t remaining  = total_len - cursor;
    const uint32_t slice_cap  = (req.max_slice_tokens > 0u)
                                    ? std::min<uint32_t>(remaining, req.max_slice_tokens)
                                    : remaining;
    const uint32_t hdr_len = static_cast<uint32_t>(req.speculative_header_tokens.size());
    const bool can_fuse_hdr =
        (hdr_len > 0u) &&
        (hdr_len < DraftTree::kMaxNodes) &&
        (hdr_len + 1u <= max_lm_tokens_) &&
        req.grammar_bitmask.empty() &&
        !load_cfg_.capture_full_logits &&
        (total_len + hdr_len <= spec_.max_ctx) &&
        (max_batch_tokens_ > hdr_len);
    uint32_t consumed           = 0u;
    uint32_t verified_hdr_count = 0u;
    StepOutput step_out{};

    while (consumed < slice_cap) {
        const uint32_t rem_slice    = slice_cap - consumed;
        const bool drafter_evicted  = has_drafter && drafter_->is_evicted();
        const bool in_tail          = (cursor >= tail_start);
        const bool skip_prefix_taps = load_cfg_.spec_skip_prefill_taps || drafter_evicted;
        const uint32_t rem_seg =
            (!in_tail && skip_prefix_taps && tail_start > cursor)
                ? std::min<uint32_t>(rem_slice, tail_start - cursor)
                : rem_slice;
        uint32_t max_lim         = max_batch_tokens_;
        if (load_cfg_.ubatch_fit_nkv) {
            const uint32_t live_n_kv = std::max<uint32_t>(cursor, 1u);
            auto fitted = runtime::fit_prefill_ubatch_for_nkv(prefill_scratch_cfg_, live_n_kv);
            if (fitted.ok()) {
                max_lim                     = std::min<uint32_t>(max_lim, fitted.value().fitted_ubatch);
                last_prefill_nkv_bucket_    = fitted.value().bucket_n_kv;
                last_prefill_fitted_ubatch_ = fitted.value().fitted_ubatch;
                ++ubatch_fit_invocations_;
            }
        }
        uint32_t req_chunk   = std::min<uint32_t>(max_lim, rem_seg);
        if (elastic_kv_ctrl_.enabled() && kv_manager_.config().has_far_full_pool()) {
            if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
                return dq;
            }
            const uint32_t avail_near = kv_manager_.reclaimable_full_blocks();
            req_chunk = kv::compute_elastic_kv_prefill_chunk(req_chunk, avail_near);
        }
        const uint32_t chunk = kv_manager_.config().max_safe_prefill_chunk(cursor, req_chunk);
        const bool is_last_overall = (cursor + chunk == total_len);
        const bool use_fused_hdr   =
            is_last_overall && can_fuse_hdr &&
            (chunk + hdr_len <= max_lim) &&
            (!elastic_kv_ctrl_.enabled() || (chunk + hdr_len <= req_chunk)) &&
            (kv_manager_.config().max_safe_prefill_chunk(cursor, chunk + hdr_len) == chunk + hdr_len);
        const uint32_t exec_chunk    = use_fused_hdr ? (chunk + hdr_len) : chunk;
        const bool skip_non_tail_tap = !in_tail && skip_prefix_taps;
        const bool capture_chunk =
            req.capture_taps && !rank0_tap_ptrs_cache_.empty() &&
            !skip_non_tail_tap && (exec_chunk <= max_batch_tokens_);
        if (req.capture_taps && !rank0_tap_ptrs_cache_.empty() && skip_non_tail_tap) {
            ++prefill_taps_skipped_chunks_;
        }

        auto alloc = allocate_slots_with_pin_reclaim(req.seq_id, exec_chunk);
        if (!alloc.ok()) {
            return alloc.status();
        }
        if (auto cow = apply_kv_cow_copies(alloc.value().cow_copies); !cow.ok()) {
            return cow;
        }

        struct ImageSpanGuard {
            std::span<const ImageEmbeddingSpan>& dst;
            uint32_t&                            off;
            ~ImageSpanGuard() noexcept {
                dst = {};
                off = 0u;
            }
        } img_guard{active_image_embeddings_, active_chunk_prompt_offset_};
        active_image_embeddings_    = req.image_embeddings;
        active_chunk_prompt_offset_ = cursor;

        std::vector<int32_t> fused_tokens;
        DraftTree            hdr_chain{};
        std::span<const int32_t> exec_tokens = req.full_prompt_tokens.subspan(cursor, chunk);
        const DraftTree*         tail_tree   = nullptr;
        if (use_fused_hdr) {
            fused_tokens.reserve(exec_chunk);
            fused_tokens.insert(fused_tokens.end(), exec_tokens.begin(), exec_tokens.end());
            fused_tokens.insert(
                fused_tokens.end(),
                req.speculative_header_tokens.begin(),
                req.speculative_header_tokens.end());
            exec_tokens = fused_tokens;

            hdr_chain.n_nodes        = hdr_len + 1u;
            hdr_chain.pad_to         = hdr_len + 1u;
            hdr_chain.tokens[0]      = req.full_prompt_tokens[total_len - 1u];
            hdr_chain.parents[0]     = -1;
            hdr_chain.depths[0]      = 0u;
            hdr_chain.draft_probs[0] = 1.0f;
            for (uint32_t hi = 0u; hi < hdr_len; ++hi) {
                hdr_chain.tokens[hi + 1u]      = req.speculative_header_tokens[hi];
                hdr_chain.parents[hi + 1u]     = static_cast<int32_t>(hi);
                hdr_chain.depths[hi + 1u]      = hi + 1u;
                hdr_chain.draft_probs[hi + 1u] = 1.0f;
            }
            tail_tree = &hdr_chain;
        }

        if (auto st = execute_forward_batch(
                req.seq_id,
                exec_tokens,
                alloc.value().write_slots,
                alloc.value().full_block_table,
                alloc.value().swa_block_table,
                alloc.value().start_pos,
                alloc.value().new_len,
                req.sampling,
                false,
                is_last_overall,
                false,
                tail_tree,
                capture_chunk,
                is_last_overall ? req.grammar_bitmask : std::span<const uint32_t>{},
                is_last_overall ? req.history_tokens : std::span<const int32_t>{},
                step_out); !st.ok()) {
            return st;
        }

        uint32_t chunk_tap_tokens = chunk;
        if (use_fused_hdr) {
            verified_hdr_count = (step_out.accepted_count > 1u)
                                     ? std::min<uint32_t>(step_out.accepted_count - 1u, hdr_len)
                                     : 0u;
            const uint32_t final_kv_len = total_len + verified_hdr_count;
            if (final_kv_len < total_len + hdr_len) {
                if (auto tr = kv_manager_.truncate_seq(req.seq_id, final_kv_len); !tr.ok()) {
                    return tr;
                }
            }
            chunk_tap_tokens = chunk + verified_hdr_count;
        }
        if (max_parallel_slots_ > 1u && !is_last_overall) {
            (void)kv_manager_.trim_expired_swa_blocks(req.seq_id);
        }
        if (elastic_kv_ctrl_.enabled()) {
            if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
                return dq;
            }
        }

        if (capture_chunk && drafter_wants_taps) {
            const bool chunk_used_host_taps =
                !ranks_.empty() && ranks_[0].compact_dense_scratch &&
                (exec_chunk > max_lm_tokens_) && !rank0_prefill_tap_ptrs_cache_.empty();
            const auto& tap_ptrs = chunk_used_host_taps ? rank0_prefill_tap_ptrs_cache_ : rank0_tap_ptrs_cache_;
            if (!is_last_overall) {
                if (drafter_->is_evicted()) {
                    for (auto& rs : ranks_) {
                        if (!rs.overflow_ffn_meta.empty()) {
                            release_staging_lease(rs);
                        }
                    }
                    if (auto st = drafter_->restore_after_prefill(tp_world_.stream(0), ranks_[0].arena); !st.ok()) {
                        return st;
                    }
                }
                if (auto st = drafter_->ingest_taps(
                        tp_world_.stream(0),
                        tap_ptrs.data(),
                        static_cast<uint32_t>(tap_ptrs.size()),
                        chunk,
                        nullptr); !st.ok()) {
                    return st;
                }
            } else {
                pending_prefill_tap_tokens_    = chunk_tap_tokens;
                pending_prefill_tap_seq_id_    = req.seq_id;
                pending_prefill_tap_uses_host_ = chunk_used_host_taps;
                pending_drafter_restore_       = drafter_->is_evicted();
            }
        }

        cursor                += chunk;
        consumed              += chunk;
        out.prefilled_tokens  += chunk;
        prefill_tokens_total_ += chunk;
    }

    out.new_cursor    = cursor;
    out.seq_len_after = kv_manager_.seq_len(req.seq_id);
    out.completed     = (cursor == total_len);

    if (out.completed) {
        if (has_drafter && drafter_->is_evicted()) {
            pending_drafter_restore_ = true;
        }
        out.next_token      = step_out.next_token;
        out.accepted_count  = step_out.accepted_count;
        out.accepted_tokens = step_out.accepted_tokens;
        out.step_seq        = step_out.step_seq;

        auto& hist = seq_tokens_[req.seq_id];
        hist.allow_prefix_cache = allow_prefix_cache;
        hist.tokens.assign(req.full_prompt_tokens.begin(), req.full_prompt_tokens.end());
        for (uint32_t hi = 0u; hi < verified_hdr_count; ++hi) {
            hist.tokens.push_back(req.speculative_header_tokens[hi]);
        }
        if (allow_prefix_cache && hist.tokens.size() >= kernels::kKvBlockSize) {
            (void)prefix_tree_.insert_prefix(
                hist.tokens,
                kv_manager_.full_block_table(req.seq_id),
                kv_manager_.swa_block_table(req.seq_id));
        }
        if (max_parallel_slots_ > 1u) {
            (void)kv_manager_.trim_expired_swa_blocks(req.seq_id);
        }
    }
    return out;
}

core::Result<StepOutput> MuseGlimmerRunner::decode_step(const ForwardRequest& req) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    if (req.tokens.size() != 1u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "decode_step requires exactly 1 token");
    }

    // ADR-0005 hard invariant: ZERO hipMalloc / hipFree inside decode hot loop!
    runtime::HotLoopGuard hot_guard;

    const uint32_t cur_len = kv_manager_.seq_len(req.seq_id);
    if (cur_len + 1u > spec_.max_ctx) {
        return core::Status::Error(core::ErrorCode::OutOfMemory, "decode_step: sequence exceeded max_ctx");
    }

    auto alloc = allocate_slots_with_pin_reclaim(req.seq_id, 1u);
    if (!alloc.ok()) {
        return alloc.status();
    }
    if (auto cow = apply_kv_cow_copies(alloc.value().cow_copies); !cow.ok()) {
        return cow;
    }

    // Unconditionally invalidate any deferred prefill or pre-TTFT header taps before advancing
    // target KV on a single-token decode step (e.g. HealthGuard throttle draft_n_max==0 or CPU fallback).
    // If a neural drafter (tap-bearing, e.g. DFlash2) is attached and taps were pending or not
    // captured here, reset drafter KV state so resuming speculation later never desynchronizes!
    const bool had_pending_taps = (pending_prefill_tap_tokens_ > 0u) || (pending_header_tap_count_ > 0u);
    clear_pending_taps();
    if (drafter_ != nullptr && !drafter_->target_tap_layers().empty() &&
        (had_pending_taps || !req.capture_taps)) {
        drafter_->reset_state();
    }

    StepOutput out{};
    if (auto st = execute_forward_batch(
            req.seq_id,
            req.tokens,
            alloc.value().write_slots,
            alloc.value().full_block_table,
            alloc.value().swa_block_table,
            alloc.value().start_pos,
            alloc.value().new_len,
            req.sampling,
            true, // Static StepParams HIP Graph!
            true,
            false,
            nullptr,
            req.capture_taps,
            req.grammar_bitmask,
            req.history_tokens,
            out); !st.ok()) {
        return st;
    }
    out.prefilled_tokens = 1u;
    out.seq_len_after    = alloc.value().new_len;
    ++decode_steps_total_;

    auto& hist = seq_tokens_[req.seq_id];
    hist.tokens.push_back(req.tokens[0]);
    if (req.use_prefix_cache && (hist.tokens.size() % kernels::kKvBlockSize) == 0u) {
        (void)prefix_tree_.insert_prefix(
            hist.tokens,
            kv_manager_.full_block_table(req.seq_id),
            kv_manager_.swa_block_table(req.seq_id));
    }
    if (max_parallel_slots_ > 1u) {
        (void)kv_manager_.trim_expired_swa_blocks(req.seq_id);
    }
    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }

    return out;
}

core::Result<BatchDecodeOutput> MuseGlimmerRunner::decode_batch(const BatchDecodeRequest& req) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    const uint32_t B = static_cast<uint32_t>(req.items.size());
    if (B == 0u) {
        return BatchDecodeOutput{};
    }
    if (B > max_parallel_slots_) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "decode_batch: batch size exceeds EngineLoadConfig::max_parallel_slots");
    }
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "decode_batch requires VALINOR_ENABLE_HIP=ON");
#else
    // ADR-0005 hard invariant: ZERO hipMalloc / hipFree inside decode hot loop!
    runtime::HotLoopGuard hot_guard;

    // Validate all sequences have capacity before mutating KV state
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t cur_len = kv_manager_.seq_len(req.items[b].seq_id);
        if (cur_len + 1u > spec_.max_ctx) {
            return core::Status::Error(core::ErrorCode::OutOfMemory, "decode_batch: sequence exceeded max_ctx");
        }
    }

    // Batched non-speculative decode advances sequence KV without updating drafter taps:
    // unconditionally clear deferred prefill/header taps and reset drafter KV state to prevent desync!
    clear_pending_taps();
    if (drafter_ != nullptr) {
        drafter_->reset_state();
    }

    const uint32_t swa_ring   = kv_manager_.config().swa_ring_blocks();
    const uint32_t swa_stride = std::max<uint32_t>(1u, swa_ring);
    const uint32_t full_stride = max_full_blocks_seq_;

    batch_tokens_host_.resize(B);
    batch_full_bt_host_.clear();
    batch_swa_bt_host_.clear();
    batch_history_host_.clear();
    batch_grammar_host_.clear();
    batch_sample_meta_host_.resize(B);

    runtime::BatchStepParams host_bsp{};
    const uint64_t next_seq     = ++step_seq_;
    host_bsp.step_seq           = next_seq;
    host_bsp.batch_size         = B;
    host_bsp.max_blocks_per_seq = max_full_blocks_seq_;
    host_bsp.swa_ring_blocks    = swa_ring;
    host_bsp.swa_window         = spec_.swa_window;
    host_bsp.full_bt_stride     = full_stride;
    host_bsp.swa_bt_stride      = swa_stride;

    std::vector<std::pair<uint32_t, uint32_t>> allocated_prev_lens;
    allocated_prev_lens.reserve(B);
    auto rollback_kv = [&]() {
        for (const auto& [sid, prev_len] : allocated_prev_lens) {
            (void)kv_manager_.truncate_seq(sid, prev_len);
        }
    };

    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }

    uint32_t max_seq_len = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const auto&    item     = req.items[b];
        const uint32_t prev_len = kv_manager_.seq_len(item.seq_id);
        auto alloc = allocate_slots_with_pin_reclaim(item.seq_id, 1u);
        if (!alloc.ok()) {
            rollback_kv();
            return alloc.status();
        }
        allocated_prev_lens.emplace_back(item.seq_id, prev_len);
        if (auto cow = apply_kv_cow_copies(alloc.value().cow_copies); !cow.ok()) {
            rollback_kv();
            return cow;
        }

        const uint32_t pos = alloc.value().start_pos;
        const uint32_t len = alloc.value().new_len;
        max_seq_len = std::max(max_seq_len, len);

        batch_tokens_host_[b]        = item.token_id;
        host_bsp.positions[b]        = pos;
        host_bsp.seq_lens[b]         = len;
        host_bsp.kv_write_offsets[b] = pos % kernels::kKvBlockSize;

        const uint32_t logical_blk = pos / kernels::kKvBlockSize;
        if (!alloc.value().full_block_table.empty() && logical_blk < alloc.value().full_block_table.size()) {
            host_bsp.full_write_pages[b] = alloc.value().full_block_table[logical_blk];
        } else {
            host_bsp.full_write_pages[b] = -1;
        }
        if (swa_ring > 0u && !alloc.value().swa_block_table.empty()) {
            host_bsp.swa_write_pages[b] = alloc.value().swa_block_table[logical_blk % swa_ring];
        } else {
            host_bsp.swa_write_pages[b] = -1;
        }

        host_bsp.full_bt_offsets[b] = static_cast<uint32_t>(batch_full_bt_host_.size());
        batch_full_bt_host_.insert(
            batch_full_bt_host_.end(),
            alloc.value().full_block_table.begin(),
            alloc.value().full_block_table.end());

        host_bsp.swa_bt_offsets[b] = static_cast<uint32_t>(batch_swa_bt_host_.size());
        if (swa_ring > 0u) {
            batch_swa_bt_host_.insert(
                batch_swa_bt_host_.end(),
                alloc.value().swa_block_table.begin(),
                alloc.value().swa_block_table.end());
        }

        runtime::BatchSlotSampleMeta meta{};
        meta.temperature       = item.sampling.temperature;
        meta.top_p             = item.sampling.top_p;
        meta.min_p             = item.sampling.min_p;
        meta.typical_p         = item.sampling.typical_p;
        meta.top_k             = item.sampling.top_k;
        meta.repeat_penalty    = item.sampling.repeat_penalty;
        meta.frequency_penalty = item.sampling.frequency_penalty;
        meta.presence_penalty  = item.sampling.presence_penalty;
        meta.rng_seed          = item.sampling.rng_seed;
        meta.rng_counter       = item.sampling.rng_counter;

        const bool slot_has_penalties =
            (item.sampling.repeat_last_n != 0) &&
            ((item.sampling.repeat_penalty != 1.0f) ||
             (item.sampling.presence_penalty != 0.0f) ||
             (item.sampling.frequency_penalty != 0.0f));
        if (slot_has_penalties && !item.history_tokens.empty()) {
            std::span<const int32_t> slot_hist = item.history_tokens;
            if (item.sampling.repeat_last_n > 0 && static_cast<size_t>(item.sampling.repeat_last_n) < slot_hist.size()) {
                slot_hist = slot_hist.subspan(slot_hist.size() - static_cast<size_t>(item.sampling.repeat_last_n));
            }
            const uint32_t rem_hist =
                (spec_.max_ctx > batch_history_host_.size())
                    ? (spec_.max_ctx - static_cast<uint32_t>(batch_history_host_.size()))
                    : 0u;
            const uint32_t take = std::min<uint32_t>(
                static_cast<uint32_t>(slot_hist.size()), rem_hist);
            const size_t src_off = slot_hist.size() - take;
            meta.history_offset  = static_cast<uint32_t>(batch_history_host_.size());
            meta.history_len     = take;
            batch_history_host_.insert(
                batch_history_host_.end(),
                slot_hist.begin() + static_cast<ptrdiff_t>(src_off),
                slot_hist.end());
        }

        if (!item.grammar_bitmask.empty() && grammar_mask_words_ > 0u) {
            meta.use_grammar_mask   = 1u;
            meta.grammar_offset_u32 = static_cast<uint32_t>(batch_grammar_host_.size());
            const size_t copy_w = std::min<size_t>(item.grammar_bitmask.size(), grammar_mask_words_);
            batch_grammar_host_.insert(
                batch_grammar_host_.end(),
                item.grammar_bitmask.begin(),
                item.grammar_bitmask.begin() + static_cast<ptrdiff_t>(copy_w));
            for (size_t pad = copy_w; pad < grammar_mask_words_; ++pad) {
                batch_grammar_host_.push_back(0u);
            }
        }

        batch_sample_meta_host_[b] = meta;
    }
    if (elastic_kv_ctrl_.enabled()) {
        // Refresh full block tables across all B slots in case a later slot triggered Elastic KV migration.
        batch_full_bt_host_.clear();
        for (uint32_t b = 0u; b < B; ++b) {
            const auto     fbt         = kv_manager_.full_block_table(req.items[b].seq_id);
            const uint32_t logical_blk = host_bsp.positions[b] / kernels::kKvBlockSize;
            host_bsp.full_write_pages[b] =
                (!fbt.empty() && logical_blk < fbt.size()) ? fbt[logical_blk] : -1;
            host_bsp.full_bt_offsets[b] = static_cast<uint32_t>(batch_full_bt_host_.size());
            batch_full_bt_host_.insert(batch_full_bt_host_.end(), fbt.begin(), fbt.end());
        }
    }

    host_bsp.max_seq_len = max_seq_len;

    // 1. Async per-rank metadata upload (tokens, block tables, BatchStepParams, StepParams for BAR1 step_seq)
    if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rs     = ranks_[r];
            auto& stream = tp_world_.stream(r);
            auto guard   = runtime::HipDeviceGuard::make(rs.device_id);
            if (!guard.ok()) {
                return guard.status();
            }
            if (rs.meta_upload_pending) {
                if (auto ev_st = rs.meta_upload_done_event.synchronize(); !ev_st.ok()) {
                    return ev_st;
                }
                rs.meta_upload_pending = false;
            }
            if (auto kv_st = rs.kv_pools.upload_batch_tables_async(
                    stream, batch_full_bt_host_, batch_swa_bt_host_); !kv_st.ok()) {
                return kv_st;
            }

            auto*  pin_base = rs.meta_pinned.host_as<uint8_t>();
            size_t pin_off  = 0u;
            auto copy_meta = [&](void* dst_dev, const void* src_host, size_t bytes) -> core::Status {
                if (bytes == 0u) {
                    return core::Status::Ok();
                }
                pin_off = (pin_off + 63u) & ~size_t(63u);
                if (pin_off + bytes > rs.meta_pinned.size_bytes()) {
                    return core::Status::Error(core::ErrorCode::InternalError, "decode_batch: meta_pinned overflow");
                }
                std::memcpy(pin_base + pin_off, src_host, bytes);
                hipError_t err = hipMemcpyAsync(
                    dst_dev, pin_base + pin_off, bytes, hipMemcpyHostToDevice, stream.native_handle());
                pin_off += bytes;
                if (err != hipSuccess) {
                    return runtime::hip_error_status(err, "MuseGlimmerRunner::decode_batch: hipMemcpyAsync(meta)", stream.device_id());
                }
                return core::Status::Ok();
            };

            if (auto c = copy_meta(rs.active_tokens_dev, batch_tokens_host_.data(), B * sizeof(int32_t)); !c.ok()) {
                return c;
            }
            if (auto c = copy_meta(
                    rs.batch_sample_meta_dev,
                    batch_sample_meta_host_.data(),
                    B * sizeof(runtime::BatchSlotSampleMeta)); !c.ok()) {
                return c;
            }
            if (!batch_grammar_host_.empty()) {
                if (auto c = copy_meta(
                        rs.grammar_mask_dev,
                        batch_grammar_host_.data(),
                        batch_grammar_host_.size() * sizeof(uint32_t)); !c.ok()) {
                    return c;
                }
            }
            if (!batch_history_host_.empty()) {
                if (auto c = copy_meta(
                        rs.history_tokens_dev,
                        batch_history_host_.data(),
                        batch_history_host_.size() * sizeof(int32_t)); !c.ok()) {
                    return c;
                }
            }

            // Upload StepParams (for k_m_turn capture_taps==0 and BAR1 P2P atomic phase step_seq)
            auto* sp               = rs.step_params.host_ptr();
            sp->step_seq           = next_seq;
            sp->pos                = host_bsp.positions[0];
            sp->n_kv               = max_seq_len;
            sp->n_tokens           = B;
            sp->n_slots            = B;
            sp->capture_taps       = 0u;
            sp->use_grammar_mask   = 0u;
            sp->active_tokens_dev  = rs.active_tokens_dev;
            if (auto sp_st = rs.step_params.upload_async(stream); !sp_st.ok()) {
                return sp_st;
            }

            // Upload BatchStepParams
            auto* bsp                  = rs.batch_step_params.host_ptr();
            *bsp                       = host_bsp;
            bsp->full_block_tables_dev = rs.kv_pools.batch_full_block_tables_dev();
            bsp->swa_block_tables_dev  = rs.kv_pools.batch_swa_block_tables_dev();
            bsp->active_tokens_dev     = rs.active_tokens_dev;
            bsp->sample_meta_dev       = rs.batch_sample_meta_dev;
            bsp->history_tokens_dev    = batch_history_host_.empty() ? nullptr : rs.history_tokens_dev;
            bsp->grammar_masks_dev     = batch_grammar_host_.empty() ? nullptr : rs.grammar_mask_dev;
            bsp->mailbox_dev           = batch_mailbox_.device_ptr();
            return rs.batch_step_params.upload_async(stream);
        }); !st.ok()) {
        rollback_kv();
        return st;
    }

    const uint32_t world_size         = tp_world_.world_size();
    const bool     profiling          = roofline_profiler_.is_enabled();
    const bool     allow_static_graph = !profiling;
    const uint32_t fixed_n_kv_hint    = spec_.max_ctx;
    bench::RooflineProfiler* prof_ptr = profiling ? &roofline_profiler_ : nullptr;

    // 2. Batched forward pass across all 52 layers (1× GPU, 2× BAR1 P2P whole-model graph, or general N× TP)
    if (world_size == 1u) {
        auto& rs = ranks_[0];
        if (allow_static_graph) {
            const runtime::GraphKey key{kGraphTagBatchSingleDecode, B, 0u};
            if (auto st = rs.graph_cache.execute_or_capture(
                    key, tp_world_.stream(0), [&](runtime::HipStream&) {
                        return record_single_gpu_batch_decode(rs, B, fixed_n_kv_hint);
                    }); !st.ok()) {
                rollback_kv();
                return st;
            }
        } else {
            if (auto st = record_single_gpu_batch_decode(rs, B, fixed_n_kv_hint); !st.ok()) {
                rollback_kv();
                return st;
            }
        }
    } else {
        const bool use_fused_tp2_p2p =
            (world_size == 2u) &&
            (tp_world_.select_strategy(B) == runtime::AllReduceStrategy::Bar1P2pDirect) &&
            core::FaultInjector::instance().check(runtime::kFaultP2pUnavailable).ok();

        if (use_fused_tp2_p2p) {
            const bool use_tp_fp16 = (B > 1u) && []() noexcept -> bool {
                const char* env = std::getenv("VALINOR_TP_FP16");
                return (env == nullptr) || (env[0] != '0');
            }();
            bool launched_whole_tp2 = false;
            if (allow_static_graph && ranks_[0].graph_cache.enabled() && schedule_.size() < 2048u) {
                const runtime::GraphKey whole_key{
                    kGraphTagTpP2pBatchWholeDecode, B, use_tp_fp16 ? 4u : 0u};
                bool both_captured = true;
                for (uint32_t r = 0u; r < 2u; ++r) {
                    auto& rs   = ranks_[r];
                    auto& strm = tp_world_.stream(r);
                    auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                    if (!guard.ok()) {
                        rollback_kv();
                        return guard.status();
                    }

                    auto record_whole_rank = [&](runtime::HipStream& st) -> core::Status {
                        const auto* sp_dev  = rs.step_params.device_ptr();
                        const auto* bsp_dev = rs.batch_step_params.device_ptr();
                        if (auto e = kernels::embed_lookup_repacked(
                                st, rs.W_embd, rs.active_tokens_dev, B, rs.residual_f32, 1.0f); !e.ok()) {
                            return e;
                        }
                        if (load_cfg_.lora_hook != nullptr) {
                            if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                                    st, rs.active_tokens_dev, B, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                                return lst;
                            }
                        }
                        if (auto n = rs.layers[schedule_[0].layer_idx].pre_attn_norm.forward_m_turn(
                                st, rs.residual_f32, nullptr, rs.h_norm_f16, B, sp_dev, nullptr, nullptr, false, uses_muse_embed_norm()); !n.ok()) {
                            return n;
                        }

                        blocks::AttentionScratchBuffers asc{};
                        asc.q_f16        = rs.q_f16;
                        asc.k_f16        = rs.k_f16;
                        asc.v_f16        = rs.v_f16;
                        asc.gate_f16     = rs.gate_f16;
                        asc.attn_out_f16 = rs.attn_out_f16;
                        asc.gemm_scratch = rs.gemm_scratch;
                        asc.gemm_bytes   = rs.gemm_scratch_b;
                        asc.fa2_scratch  = rs.fa2_scratch;
                        asc.fa2_bytes    = rs.fa2_scratch_b;

                        for (size_t s = 0; s < schedule_.size(); ++s) {
                            const auto& step  = schedule_[s];
                            const auto& layer = rs.layers[step.layer_idx];
                            const auto& kvp   = rs.kv_pools.layer(step.kv_slot);

                            blocks::AttentionBatchedForwardInputs ain{};
                            ain.x_norm_f16          = rs.h_norm_f16;
                            ain.out_partial_f32     = rs.sublayer_f32;
                            ain.k_pool_dev          = kvp.k_pool_dev;
                            ain.v_pool_dev          = kvp.v_pool_dev;
                            ain.batch_params_dev    = bsp_dev;
                            ain.B                   = B;
                            ain.max_n_kv_hint       = fixed_n_kv_hint;
                            ain.split_k_override    = gemm_split_k_override_;
                            ain.fa2_splits_override = 0u;
                            ain.lora_hook           = load_cfg_.lora_hook;
                            ain.profiler            = nullptr;
                            ain.far_k_pool_dev      = kvp.far_k_pool_dev;
                            ain.far_v_pool_dev      = kvp.far_v_pool_dev;
                            ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
                            ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
                            const uint32_t attn_phase = static_cast<uint32_t>(2u * s + 1u);
                            const bool fuse_attn_epilogue =
                                use_tp_fp16 && (load_cfg_.lora_hook == nullptr) && layer.attn.has_local_work() &&
                                kernels::can_fuse_gemm_peer_push_f16(
                                    spec_.hidden_size,
                                    layer.attn.config().n_head_q_local * spec_.head_dim,
                                    B, false, gemm_split_k_override_);
                            kernels::GemmPeerPushF16 attn_pp{};
                            if (fuse_attn_epilogue) {
                                attn_pp.peer_dst_f16       = ranks_[1u - r].peer_inbox_attn_f32;
                                attn_pp.local_done_counter = rs.push_done_counter_dev;
                                attn_pp.peer_signal_dev    = ranks_[1u - r].peer_signal_dev;
                                attn_pp.step_params_dev    = sp_dev;
                                attn_pp.phase_id           = attn_phase;
                                attn_pp.local_also_f16     = true;
                                ain.peer_push_f16          = &attn_pp;
                            }
                            if (auto lcst = emit_loop_conditioning_before_step(rs, st, s, B); !lcst.ok()) {
                                return lcst;
                            }
                            if (auto ast = layer.attn.forward_local_batched(st, ain, asc); !ast.ok()) {
                                return ast;
                            }

                            if (!fuse_attn_epilogue) {
                                if (use_tp_fp16) {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32_to_f16(
                                            st, rs.sublayer_f32, ranks_[1u - r].peer_inbox_attn_f32,
                                            static_cast<uint64_t>(B) * spec_.hidden_size,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, attn_phase); !p.ok()) {
                                        return p;
                                    }
                                } else {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32(
                                            st, rs.sublayer_f32, ranks_[1u - r].peer_inbox_attn_f32,
                                            static_cast<uint64_t>(B) * spec_.hidden_size,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, attn_phase); !p.ok()) {
                                        return p;
                                    }
                                }
                            }

                            if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                    st, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, B,
                                    sp_dev, nullptr, nullptr, false, false,
                                    use_tp_fp16 ? nullptr : rs.peer_inbox_attn_f32, (r == 1u),
                                    rs.peer_signal_dev, attn_phase,
                                    use_tp_fp16 ? static_cast<const void*>(rs.peer_inbox_attn_f32) : nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    fuse_attn_epilogue); !mt.ok()) {
                                return mt;
                            }

                            const uint32_t ffn_phase = static_cast<uint32_t>(2u * s + 2u);
                            const bool fuse_ffn_epilogue =
                                use_tp_fp16 && (load_cfg_.lora_hook == nullptr) && layer.ffn.has_local_work() &&
                                kernels::can_fuse_gemm_peer_push_f16(
                                    spec_.hidden_size,
                                    layer.ffn.config().ffn_local_size,
                                    B, false, gemm_split_k_override_);
                            kernels::GemmPeerPushF16 ffn_pp{};
                            if (fuse_ffn_epilogue) {
                                ffn_pp.peer_dst_f16       = ranks_[1u - r].peer_inbox_ffn_f32;
                                ffn_pp.local_done_counter = rs.push_done_counter_dev;
                                ffn_pp.peer_signal_dev    = ranks_[1u - r].peer_signal_dev;
                                ffn_pp.step_params_dev    = sp_dev;
                                ffn_pp.phase_id           = ffn_phase;
                                ffn_pp.local_also_f16     = true;
                            }
                            if (auto fst = layer.ffn.forward_local(
                                    st, rs.h_norm_f16, rs.ffn_hidden_f16, rs.sublayer_ffn_f32, B,
                                    rs.gemm_scratch, rs.gemm_scratch_b, load_cfg_.lora_hook,
                                    gemm_split_k_override_, nullptr,
                                    fuse_ffn_epilogue ? &ffn_pp : nullptr); !fst.ok()) {
                                return fst;
                            }

                            if (!fuse_ffn_epilogue) {
                                if (use_tp_fp16) {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32_to_f16(
                                            st, rs.sublayer_ffn_f32, ranks_[1u - r].peer_inbox_ffn_f32,
                                            static_cast<uint64_t>(B) * spec_.hidden_size,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, ffn_phase); !p.ok()) {
                                        return p;
                                    }
                                } else {
                                    if (auto p = kernels::launch_push_peer_and_signal_f32(
                                            st, rs.sublayer_ffn_f32, ranks_[1u - r].peer_inbox_ffn_f32,
                                            static_cast<uint64_t>(B) * spec_.hidden_size,
                                            rs.push_done_counter_dev, ranks_[1u - r].peer_signal_dev,
                                            sp_dev, ffn_phase); !p.ok()) {
                                        return p;
                                    }
                                }
                            }

                            const float* next_pre_w = (s + 1u < schedule_.size())
                                                          ? rs.layers[schedule_[s + 1u].layer_idx].pre_attn_norm.config().pre_norm_w_f32
                                                          : rs.output_norm_w;
                            blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
                                layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
                            if (auto mt = post_ffw_turn.forward_m_turn(
                                    st, rs.residual_f32, rs.sublayer_ffn_f32, rs.h_norm_f16, B,
                                    sp_dev, nullptr, nullptr, false, false,
                                    use_tp_fp16 ? nullptr : rs.peer_inbox_ffn_f32, (r == 1u),
                                    rs.peer_signal_dev, ffn_phase,
                                    use_tp_fp16 ? static_cast<const void*>(rs.peer_inbox_ffn_f32) : nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    fuse_ffn_epilogue); !mt.ok()) {
                                return mt;
                            }
                        }

                        blocks::LmHeadLocalInputs lmin{};
                        lmin.residual_f32        = rs.residual_f32;
                        lmin.norm_f16_buf        = rs.h_norm_f16;
                        lmin.logits_local_f32    = rs.logits_f32;
                        lmin.vtopk_local_dev     = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
                        lmin.gemm_scratch        = rs.gemm_scratch;
                        lmin.gemm_scratch_bytes  = rs.gemm_scratch_b;
                        lmin.vtopk_scratch       = rs.vtopk_scratch;
                        lmin.vtopk_scratch_bytes = rs.vtopk_scratch_b;
                        lmin.batch_params_dev    = bsp_dev;
                        lmin.T                   = B;
                        lmin.skip_norm           = true;
                        lmin.split_k_override    = gemm_split_k_override_;
                        lmin.lora_hook           = load_cfg_.lora_hook;
                        lmin.profiler            = nullptr;
                        return rs.lm_head.forward_local_logits_and_vtopk(st, lmin);
                    };

                    if (auto g = rs.graph_cache.capture_if_missing(whole_key, strm, record_whole_rank); !g.ok()) {
                        both_captured = false;
                        break;
                    }
                }
                if (both_captured) {
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        auto& rs   = ranks_[r];
                        auto& strm = tp_world_.stream(r);
                        auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                        if (!guard.ok()) {
                            rollback_kv();
                            return guard.status();
                        }
                        if (auto g = rs.graph_cache.launch_cached(whole_key, strm); !g.ok()) {
                            rollback_kv();
                            return g;
                        }
                        if (auto re = rs.vtopk_ready_event.record(strm); !re.ok()) {
                            rollback_kv();
                            return re;
                        }
                    }
                    launched_whole_tp2 = true;
                }
            }

            if (!launched_whole_tp2) {
                for (size_t s = 0; s < schedule_.size(); ++s) {
                    if (s > 0u) {
                        for (uint32_t r = 0u; r < 2u; ++r) {
                            if (auto ws = tp_world_.stream(r).wait(ranks_[1u - r].tp_ffn_ready_event); !ws.ok()) {
                                rollback_kv();
                                return ws;
                            }
                        }
                    }
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        auto& rs   = ranks_[r];
                        auto& st   = tp_world_.stream(r);
                        auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                        if (!guard.ok()) { rollback_kv(); return guard.status(); }
                        const auto* sp_dev  = rs.step_params.device_ptr();
                        const auto* bsp_dev = rs.batch_step_params.device_ptr();
                        const auto& step    = schedule_[s];
                        if (s == 0u) {
                            if (auto e = kernels::embed_lookup_repacked(
                                    st, rs.W_embd, rs.active_tokens_dev, B, rs.residual_f32, 1.0f); !e.ok()) {
                                rollback_kv(); return e;
                            }
                            if (load_cfg_.lora_hook != nullptr) {
                                if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                                        st, rs.active_tokens_dev, B, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                                    rollback_kv(); return lst;
                                }
                            }
                            if (auto n = rs.layers[step.layer_idx].pre_attn_norm.forward_m_turn(
                                    st, rs.residual_f32, nullptr, rs.h_norm_f16, B, sp_dev, nullptr, nullptr, false, uses_muse_embed_norm()); !n.ok()) {
                                rollback_kv(); return n;
                            }
                        } else {
                            const auto& prev_step  = schedule_[s - 1u];
                            const auto& prev_layer = rs.layers[prev_step.layer_idx];
                            const float* next_pre_w = rs.layers[step.layer_idx].pre_attn_norm.config().pre_norm_w_f32;
                            blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
                                prev_layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
                            if (auto mt = post_ffw_turn.forward_m_turn(
                                    st, rs.residual_f32, rs.sublayer_ffn_f32, rs.h_norm_f16, B,
                                    sp_dev, nullptr, nullptr, false, false,
                                    rs.peer_inbox_ffn_f32, (r == 1u)); !mt.ok()) {
                                rollback_kv(); return mt;
                            }
                        }
                        const auto& layer = rs.layers[step.layer_idx];
                        const auto& kvp   = rs.kv_pools.layer(step.kv_slot);
                        blocks::AttentionScratchBuffers asc{
                            rs.q_f16, rs.k_f16, rs.v_f16, rs.gate_f16, rs.attn_out_f16,
                            rs.gemm_scratch, rs.gemm_scratch_b, rs.fa2_scratch, rs.fa2_scratch_b};
                        blocks::AttentionBatchedForwardInputs ain{};
                        ain.x_norm_f16          = rs.h_norm_f16;
                        ain.out_partial_f32     = rs.sublayer_f32;
                        ain.k_pool_dev          = kvp.k_pool_dev;
                        ain.v_pool_dev          = kvp.v_pool_dev;
                        ain.batch_params_dev    = bsp_dev;
                        ain.B                   = B;
                        ain.max_n_kv_hint       = fixed_n_kv_hint;
                        ain.split_k_override    = gemm_split_k_override_;
                        ain.lora_hook           = load_cfg_.lora_hook;
                        ain.profiler            = (r == 0u) ? prof_ptr : nullptr;
                        ain.far_k_pool_dev      = kvp.far_k_pool_dev;
                        ain.far_v_pool_dev      = kvp.far_v_pool_dev;
                        ain.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
                        ain.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
                        if (auto lcst = emit_loop_conditioning_before_step(rs, st, s, B); !lcst.ok()) {
                            rollback_kv(); return lcst;
                        }
                        if (auto ast = layer.attn.forward_local_batched(st, ain, asc); !ast.ok()) {
                            rollback_kv(); return ast;
                        }
                        if (auto ps = kernels::launch_push_peer_f32(
                                st, rs.sublayer_f32, ranks_[1u - r].peer_inbox_attn_f32,
                                static_cast<uint64_t>(B) * spec_.hidden_size); !ps.ok()) {
                            rollback_kv(); return ps;
                        }
                        if (auto re = rs.tp_attn_ready_event.record(st); !re.ok()) {
                            rollback_kv(); return re;
                        }
                    }
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        if (auto ws = tp_world_.stream(r).wait(ranks_[1u - r].tp_attn_ready_event); !ws.ok()) {
                            rollback_kv(); return ws;
                        }
                    }
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        auto& rs   = ranks_[r];
                        auto& st   = tp_world_.stream(r);
                        auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                        if (!guard.ok()) { rollback_kv(); return guard.status(); }
                        const auto& layer  = rs.layers[schedule_[s].layer_idx];
                        const auto* sp_dev = rs.step_params.device_ptr();
                        if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                st, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, B,
                                sp_dev, nullptr, nullptr, false, false,
                                rs.peer_inbox_attn_f32, (r == 1u)); !mt.ok()) {
                            rollback_kv(); return mt;
                        }
                        if (auto fst = layer.ffn.forward_local(
                                st, rs.h_norm_f16, rs.ffn_hidden_f16, rs.sublayer_ffn_f32, B,
                                rs.gemm_scratch, rs.gemm_scratch_b, load_cfg_.lora_hook,
                                gemm_split_k_override_, (r == 0u) ? prof_ptr : nullptr); !fst.ok()) {
                            rollback_kv(); return fst;
                        }
                        if (auto ps = kernels::launch_push_peer_f32(
                                st, rs.sublayer_ffn_f32, ranks_[1u - r].peer_inbox_ffn_f32,
                                static_cast<uint64_t>(B) * spec_.hidden_size); !ps.ok()) {
                            rollback_kv(); return ps;
                        }
                        if (auto re = rs.tp_ffn_ready_event.record(st); !re.ok()) {
                            rollback_kv(); return re;
                        }
                    }
                }
                for (uint32_t r = 0u; r < 2u; ++r) {
                    if (auto ws = tp_world_.stream(r).wait(ranks_[1u - r].tp_ffn_ready_event); !ws.ok()) {
                        rollback_kv(); return ws;
                    }
                }
                const auto& last_step = schedule_.back();
                for (uint32_t r = 0u; r < 2u; ++r) {
                    auto& rs   = ranks_[r];
                    auto& st   = tp_world_.stream(r);
                    auto guard = runtime::HipDeviceGuard::make(rs.device_id);
                    if (!guard.ok()) { rollback_kv(); return guard.status(); }
                    const auto& last_layer = rs.layers[last_step.layer_idx];
                    blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
                        last_layer.post_ffw_norm_w, rs.output_norm_w, spec_.hidden_size, spec_.rms_eps});
                    if (auto mt = post_ffw_turn.forward_m_turn(
                            st, rs.residual_f32, rs.sublayer_ffn_f32, rs.h_norm_f16, B,
                            rs.step_params.device_ptr(), nullptr, nullptr, false, false,
                            rs.peer_inbox_ffn_f32, (r == 1u)); !mt.ok()) {
                        rollback_kv(); return mt;
                    }
                    blocks::LmHeadLocalInputs lmin{};
                    lmin.residual_f32        = rs.residual_f32;
                    lmin.norm_f16_buf        = rs.h_norm_f16;
                    lmin.logits_local_f32    = rs.logits_f32;
                    lmin.vtopk_local_dev     = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
                    lmin.gemm_scratch        = rs.gemm_scratch;
                    lmin.gemm_scratch_bytes  = rs.gemm_scratch_b;
                    lmin.vtopk_scratch       = rs.vtopk_scratch;
                    lmin.vtopk_scratch_bytes = rs.vtopk_scratch_b;
                    lmin.batch_params_dev    = rs.batch_step_params.device_ptr();
                    lmin.T                   = B;
                    lmin.skip_norm           = true;
                    lmin.split_k_override    = gemm_split_k_override_;
                    lmin.lora_hook           = load_cfg_.lora_hook;
                    lmin.profiler            = (r == 0u) ? prof_ptr : nullptr;
                    if (auto lm = rs.lm_head.forward_local_logits_and_vtopk(st, lmin); !lm.ok()) {
                        rollback_kv(); return lm;
                    }
                    if (auto re = rs.vtopk_ready_event.record(st); !re.ok()) {
                        rollback_kv(); return re;
                    }
                }
            }

            tp_world_.record_fused_p2p_allreduce(
                static_cast<uint64_t>(schedule_.size()) * 2ull,
                static_cast<uint64_t>(schedule_.size()) * 2ull * static_cast<uint64_t>(B) * spec_.hidden_size);

            auto& s0 = tp_world_.stream(0);
            if (auto ws = s0.wait(ranks_[1].vtopk_ready_event); !ws.ok()) {
                rollback_kv(); return ws;
            }
            kernels::BatchSampleParams bsp{};
            bsp.vtopk_dev        = vtopk_merged_pinned_.device_as<const kernels::VTopKRow>();
            bsp.batch_params_dev = ranks_[0].batch_step_params.device_ptr();
            bsp.mailbox_dev      = batch_mailbox_.device_ptr();
            bsp.B                = B;
            if (auto st = blocks::LmHeadBlock::merge_ranks_and_sample_batch(
                    s0,
                    vtopk_ptr_table_pinned_.device_as<const kernels::VTopKRow* const>(),
                    world_size,
                    vtopk_merged_pinned_.device_as<kernels::VTopKRow>(),
                    bsp); !st.ok()) {
                rollback_kv(); return st;
            }
        } else {
            // General N-rank TP batched decode (supports --tp-same-gpu and cross-gen CoherentHost)
            std::vector<float*> rank_sublayer_ptrs(world_size, nullptr);
            for (uint32_t r = 0u; r < world_size; ++r) {
                rank_sublayer_ptrs[r] = ranks_[r].sublayer_f32;
            }

            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs   = ranks_[r];
                    auto& strm = tp_world_.stream(r);
                    if (auto e = kernels::embed_lookup_repacked(
                            strm, rs.W_embd, rs.active_tokens_dev, B, rs.residual_f32, 1.0f); !e.ok()) {
                        return e;
                    }
                    if (load_cfg_.lora_hook != nullptr) {
                        if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                                strm, rs.active_tokens_dev, B, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                            return lst;
                        }
                    }
                    return rs.layers[schedule_[0].layer_idx].pre_attn_norm.forward_m_turn(
                        strm, rs.residual_f32, nullptr, rs.h_norm_f16, B,
                        rs.step_params.device_ptr(), nullptr, nullptr, false, uses_muse_embed_norm());
                }); !st.ok()) {
                rollback_kv(); return st;
            }

            for (size_t s = 0; s < schedule_.size(); ++s) {
                const auto& step = schedule_[s];
                if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& rs    = ranks_[r];
                        auto& strm  = tp_world_.stream(r);
                        const auto& layer = rs.layers[step.layer_idx];
                        const auto& kvp   = rs.kv_pools.layer(step.kv_slot);
                        blocks::AttentionScratchBuffers asc{
                            rs.q_f16, rs.k_f16, rs.v_f16, rs.gate_f16, rs.attn_out_f16,
                            rs.gemm_scratch, rs.gemm_scratch_b, rs.fa2_scratch, rs.fa2_scratch_b};
                        blocks::AttentionBatchedForwardInputs ain{};
                        ain.x_norm_f16       = rs.h_norm_f16;
                        ain.out_partial_f32  = rs.sublayer_f32;
                        ain.k_pool_dev       = kvp.k_pool_dev;
                        ain.v_pool_dev       = kvp.v_pool_dev;
                        ain.batch_params_dev = rs.batch_step_params.device_ptr();
                        ain.B                = B;
                        ain.max_n_kv_hint    = fixed_n_kv_hint;
                        ain.split_k_override = gemm_split_k_override_;
                        ain.lora_hook        = load_cfg_.lora_hook;
                        ain.profiler         = (r == 0u) ? prof_ptr : nullptr;
                        ain.far_k_pool_dev   = kvp.far_k_pool_dev;
                        ain.far_v_pool_dev   = kvp.far_v_pool_dev;
                        ain.far_k_dtype      = load_cfg_.elastic_kv.far_k_dtype;
                        ain.far_v_dtype      = load_cfg_.elastic_kv.far_v_dtype;
                        if (auto lcst = emit_loop_conditioning_before_step(rs, strm, s, B); !lcst.ok()) {
                            return lcst;
                        }
                        return layer.attn.forward_local_batched(strm, ain, asc);
                    }); !st.ok()) {
                    rollback_kv(); return st;
                }
                if (auto st = blocks::AttentionBlock::allreduce_output(
                        tp_world_, rank_sublayer_ptrs, B, spec_.hidden_size); !st.ok()) {
                    rollback_kv(); return st;
                }
                if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& rs    = ranks_[r];
                        auto& strm  = tp_world_.stream(r);
                        const auto& layer = rs.layers[step.layer_idx];
                        if (auto mt = layer.post_attn_to_ffn.forward_m_turn(
                                strm, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, B,
                                rs.step_params.device_ptr()); !mt.ok()) {
                            return mt;
                        }
                        return layer.ffn.forward_local(
                            strm, rs.h_norm_f16, rs.ffn_hidden_f16, rs.sublayer_f32, B,
                            rs.gemm_scratch, rs.gemm_scratch_b, load_cfg_.lora_hook,
                            gemm_split_k_override_, (r == 0u) ? prof_ptr : nullptr);
                    }); !st.ok()) {
                    rollback_kv(); return st;
                }
                if (auto st = blocks::DenseFfnBlock::allreduce_output(
                        tp_world_, rank_sublayer_ptrs, B, spec_.hidden_size); !st.ok()) {
                    rollback_kv(); return st;
                }
                if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& rs    = ranks_[r];
                        auto& strm  = tp_world_.stream(r);
                        const auto& layer = rs.layers[step.layer_idx];
                        const float* next_pre_w = (s + 1u < schedule_.size())
                                                      ? rs.layers[schedule_[s + 1u].layer_idx].pre_attn_norm.config().pre_norm_w_f32
                                                      : rs.output_norm_w;
                        blocks::NormBlock post_ffw_turn(blocks::NormBlockConfig{
                            layer.post_ffw_norm_w, next_pre_w, spec_.hidden_size, spec_.rms_eps});
                        return post_ffw_turn.forward_m_turn(
                            strm, rs.residual_f32, rs.sublayer_f32, rs.h_norm_f16, B,
                            rs.step_params.device_ptr());
                    }); !st.ok()) {
                    rollback_kv(); return st;
                }
            }

            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs   = ranks_[r];
                    auto& strm = tp_world_.stream(r);
                    blocks::LmHeadLocalInputs lmin{};
                    lmin.residual_f32        = rs.residual_f32;
                    lmin.norm_f16_buf        = rs.h_norm_f16;
                    lmin.logits_local_f32    = rs.logits_f32;
                    lmin.vtopk_local_dev     = rs.vtopk_local_pinned.device_as<kernels::VTopKRow>();
                    lmin.gemm_scratch        = rs.gemm_scratch;
                    lmin.gemm_scratch_bytes  = rs.gemm_scratch_b;
                    lmin.vtopk_scratch       = rs.vtopk_scratch;
                    lmin.vtopk_scratch_bytes = rs.vtopk_scratch_b;
                    lmin.batch_params_dev    = rs.batch_step_params.device_ptr();
                    lmin.T                   = B;
                    lmin.skip_norm           = true;
                    lmin.split_k_override    = gemm_split_k_override_;
                    lmin.lora_hook           = load_cfg_.lora_hook;
                    lmin.profiler            = (r == 0u) ? prof_ptr : nullptr;
                    if (auto lm = rs.lm_head.forward_local_logits_and_vtopk(strm, lmin); !lm.ok()) {
                        return lm;
                    }
                    return rs.vtopk_ready_event.record(strm);
                }); !st.ok()) {
                rollback_kv(); return st;
            }

            auto& s0 = tp_world_.stream(0);
            for (uint32_t r = 1u; r < world_size; ++r) {
                if (auto ws = s0.wait(ranks_[r].vtopk_ready_event); !ws.ok()) {
                    rollback_kv(); return ws;
                }
            }
            kernels::BatchSampleParams bsp{};
            bsp.vtopk_dev        = vtopk_merged_pinned_.device_as<const kernels::VTopKRow>();
            bsp.batch_params_dev = ranks_[0].batch_step_params.device_ptr();
            bsp.mailbox_dev      = batch_mailbox_.device_ptr();
            bsp.B                = B;
            if (auto st = blocks::LmHeadBlock::merge_ranks_and_sample_batch(
                    s0,
                    vtopk_ptr_table_pinned_.device_as<const kernels::VTopKRow* const>(),
                    world_size,
                    vtopk_merged_pinned_.device_as<kernels::VTopKRow>(),
                    bsp); !st.ok()) {
                rollback_kv(); return st;
            }
        }
    }

    // 3. Lock-free coherent BatchDecodeMailbox readback
    if (auto ws = batch_mailbox_.wait_for_seq(next_seq, std::chrono::milliseconds(15000), &tp_world_.stream(0)); !ws.ok()) {
        return ws;
    }
    if (profiling) {
        roofline_profiler_.flush_gpu_events();
    }

    const auto* mb = batch_mailbox_.host_ptr();
    BatchDecodeOutput out{};
    out.next_tokens.resize(B);
    out.seq_lens_after.resize(B);
    out.step_seq = next_seq;
    for (uint32_t b = 0u; b < B; ++b) {
        out.next_tokens[b]    = mb->sampled_tokens[b];
        out.seq_lens_after[b] = host_bsp.seq_lens[b];

        auto& hist = seq_tokens_[req.items[b].seq_id];
        hist.tokens.push_back(req.items[b].token_id);
        if (req.items[b].use_prefix_cache && (hist.tokens.size() % kernels::kKvBlockSize) == 0u) {
            (void)prefix_tree_.insert_prefix(
                hist.tokens,
                kv_manager_.full_block_table(req.items[b].seq_id),
                kv_manager_.swa_block_table(req.items[b].seq_id));
        }
        if (max_parallel_slots_ > 1u) {
            (void)kv_manager_.trim_expired_swa_blocks(req.items[b].seq_id);
        }
    }

    decode_steps_total_         += B;
    batched_decode_steps_total_ += 1u;
    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }

    if (load_cfg_.capture_full_logits) {
        if (auto st = gather_full_logits_from_ranks(B); !st.ok()) {
            return st;
        }
    }

    return out;
#endif
}

core::Result<StepOutput> MuseGlimmerRunner::verify_tree(
    uint32_t seq_id,
    const DraftTree& tree,
    const SamplingConfig& sampling,
    bool capture_taps) {
    return verify_tree_with_constraints(seq_id, tree, sampling, capture_taps, {}, {});
}

core::Result<StepOutput> MuseGlimmerRunner::verify_tree_with_constraints(
    uint32_t seq_id,
    const DraftTree& tree,
    const SamplingConfig& sampling,
    bool capture_taps,
    std::span<const uint32_t> grammar_bitmask,
    std::span<const int32_t> history_tokens) {
    return verify_tree_with_constraints_impl(
        seq_id, tree, sampling, capture_taps, grammar_bitmask, history_tokens, /*defer_prefix_insert=*/false);
}

core::Result<StepOutput> MuseGlimmerRunner::verify_tree_with_constraints_impl(
    uint32_t seq_id,
    const DraftTree& tree,
    const SamplingConfig& sampling,
    bool capture_taps,
    std::span<const uint32_t> grammar_bitmask,
    std::span<const int32_t> history_tokens,
    bool defer_prefix_insert) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }

    DraftTree validated = tree;
    if (auto st = validated.finalize_and_validate(); !st.ok()) {
        return st;
    }

    runtime::HotLoopGuard hot_guard;

    const uint32_t T       = validated.pad_to;
    const uint32_t cur_len = kv_manager_.seq_len(seq_id);
    if (cur_len + T > spec_.max_ctx) {
        return core::Status::Error(core::ErrorCode::OutOfMemory, "verify_tree: sequence exceeded max_ctx");
    }

    auto alloc = allocate_slots_with_pin_reclaim(seq_id, T);
    if (!alloc.ok()) {
        return alloc.status();
    }
    if (auto cow = apply_kv_cow_copies(alloc.value().cow_copies); !cow.ok()) {
        return cow;
    }

    const uint32_t base_pos = alloc.value().start_pos;
    std::vector<int32_t> write_slots = alloc.value().write_slots;
    for (uint32_t i = validated.n_nodes; i < T; ++i) {
        write_slots[i] = -1; // Negative slot skips KV write for padded dummy nodes
    }

    clear_pending_taps();
    StepOutput out{};
    if (auto st = execute_forward_batch(
            seq_id,
            std::span<const int32_t>(validated.tokens.data(), T),
            write_slots,
            alloc.value().full_block_table,
            alloc.value().swa_block_table,
            base_pos,
            base_pos + T,
            sampling,
            true, // Static T=16 verify HIP Graph!
            true,
            true,
            &validated,
            capture_taps,
            grammar_bitmask,
            history_tokens,
            out); !st.ok()) {
        return st;
    }

    // Compact KV tail ONLY when a side branch was accepted (primary DFS spine == 0 launches, 0 copies!)
    const std::span<const int32_t> acc_slots(out.accepted_slots.data(), out.accepted_count);
    const bool is_spine = kernels::kv_compact_tail_is_noop(acc_slots);
    const uint32_t proposed_draft = (validated.n_nodes > 1u) ? (validated.n_nodes - 1u) : 0u;
    const uint32_t accepted_draft =
        (out.accepted_count > 1u) ? std::min<uint32_t>(out.accepted_count - 1u, proposed_draft) : 0u;
    ++spec_steps_;
    spec_accepted_tokens_       += out.accepted_count;
    spec_drafted_tokens_        += proposed_draft;
    spec_accepted_draft_tokens_ += accepted_draft;

    if (out.accepted_count > 0u && is_spine) {
        ++spec_spine_accepts_;
    } else if (out.accepted_count > 0u) {
        ++spec_side_branch_accepts_;
        ++kv_compact_launches_;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rs     = ranks_[r];
                auto& stream = tp_world_.stream(r);
                auto guard   = runtime::HipDeviceGuard::make(rs.device_id);
                if (!guard.ok()) return guard.status();

                auto* h_slots = rs.compact_slots_pinned.host_as<int32_t>();
                std::memcpy(h_slots, acc_slots.data(), acc_slots.size() * sizeof(int32_t));
                hipError_t err = hipMemcpyAsync(
                    rs.compact_slots_dev, h_slots, acc_slots.size() * sizeof(int32_t),
                    hipMemcpyHostToDevice, stream.native_handle());
                if (err != hipSuccess) {
                    return runtime::hip_error_status(err, "MuseGlimmerRunner: hipMemcpyAsync(compact_slots)", stream.device_id());
                }

                kernels::KvCompactTailBatchedParams bcp{};
                bcp.layers_dev         = rs.compact_layers_dev;
                bcp.accepted_slots_dev = rs.compact_slots_dev;
                bcp.n_layers           = static_cast<uint32_t>(rs.kv_pools.num_layers());
                bcp.base_slot          = base_pos;
                bcp.accepted_count     = out.accepted_count;
                bcp.n_head_kv          = std::max<uint32_t>(1u, rs.kv_assign.kv_head_count);
                bcp.head_dim           = spec_.head_dim;
                bcp.k_dtype            = load_cfg_.kv_k_dtype;
                bcp.v_dtype            = load_cfg_.kv_v_dtype;
                if (auto cs = kernels::launch_kv_compact_tail_batched(stream, bcp); !cs.ok()) {
                    return cs;
                }
                return core::Status::Ok(); // Pure async FIFO stream ordering (ZERO hipStreamSynchronize!)
            }); !st.ok()) {
            return st;
        }
#endif
    }

    const uint32_t final_len = base_pos + out.accepted_count;
    if (auto st = kv_manager_.truncate_seq(seq_id, final_len); !st.ok()) {
        return st;
    }

    // Keep sequence token history synchronized with committed KV cache tokens and register
    // newly completed 16-token blocks in RadixPrefixTree so subsequent turns hit VRAM directly!
    auto& hist = seq_tokens_[seq_id];
    const size_t prev_blocks = hist.tokens.size() / kernels::kKvBlockSize;
    for (uint32_t i = 0u; i < out.accepted_count; ++i) {
        const int32_t slot = out.accepted_slots[i];
        if (slot >= 0 && static_cast<uint32_t>(slot) < validated.n_nodes) {
            hist.tokens.push_back(validated.tokens[static_cast<size_t>(slot)]);
        }
    }
    if (!defer_prefix_insert) {
        if (hist.allow_prefix_cache && (hist.tokens.size() / kernels::kKvBlockSize) > prev_blocks) {
            (void)prefix_tree_.insert_prefix(
                hist.tokens,
                kv_manager_.full_block_table(seq_id),
                kv_manager_.swa_block_table(seq_id));
        }
        if (max_parallel_slots_ > 1u) {
            (void)kv_manager_.trim_expired_swa_blocks(seq_id);
        }
    }

    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }

    out.seq_len_after = final_len;
    ++decode_steps_total_;
    return out;
}

core::Result<StepOutput> MuseGlimmerRunner::speculative_header_step(
    uint32_t seq_id,
    const DraftTree& header_tree,
    const SamplingConfig& sampling,
    std::span<const int32_t> history_tokens) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }

    DraftTree validated = header_tree;
    if (auto st = validated.finalize_and_validate(); !st.ok()) {
        return st;
    }

    // Defense-in-depth (M1): pre-TTFT header candidate trees are deterministic candidate sets
    // (not stochastic samples from q). Enforce point-mass 1.0f on all nodes so
    // k_gpu_dfs_reject_sample / cpu_reference_dfs_reject_sample execute exact lossless sequential
    // conditional verification (alpha_j = p_j / rem_mass) under temperature > 0.
    validated.draft_probs.fill(1.0f);

    runtime::HotLoopGuard hot_guard;

    const uint32_t T       = validated.pad_to;
    const uint32_t cur_len = kv_manager_.seq_len(seq_id);
    if (cur_len + T > spec_.max_ctx) {
        return core::Status::Error(
            core::ErrorCode::OutOfMemory, "speculative_header_step: sequence exceeded max_ctx");
    }

    auto alloc = allocate_slots_with_pin_reclaim(seq_id, T);
    if (!alloc.ok()) {
        return alloc.status();
    }
    if (auto cow = apply_kv_cow_copies(alloc.value().cow_copies); !cow.ok()) {
        return cow;
    }

    const uint32_t base_pos = alloc.value().start_pos;
    std::vector<int32_t> write_slots = alloc.value().write_slots;
    for (uint32_t i = validated.n_nodes; i < T; ++i) {
        write_slots[i] = -1;
    }

    // Keep deferred prefill taps (`tap_bufs_f16`) and `pending_drafter_restore_` 100% untouched!
    // Capture this header pass's taps into dedicated secondary `header_tap_bufs_f16` so the next
    // speculative_step() ingests [prefill_taps, header_taps] in exact sequential order.
    const bool capture_hdr_taps = !rank0_header_tap_ptrs_cache_.empty();
    StepOutput out{};
    if (auto st = execute_forward_batch(
            seq_id,
            std::span<const int32_t>(validated.tokens.data(), T),
            write_slots,
            alloc.value().full_block_table,
            alloc.value().swa_block_table,
            base_pos,
            base_pos + T,
            sampling,
            true,
            true,
            true,
            &validated,
            capture_hdr_taps,
            {},
            history_tokens,
            out,
            /*use_header_tap_bufs=*/true); !st.ok()) {
        (void)kv_manager_.truncate_seq(seq_id, cur_len);
        return st;
    }

    const std::span<const int32_t> acc_slots(out.accepted_slots.data(), out.accepted_count);
    const bool is_spine = kernels::kv_compact_tail_is_noop(acc_slots);
    const uint32_t proposed_draft = (validated.n_nodes > 1u) ? (validated.n_nodes - 1u) : 0u;
    const uint32_t accepted_draft =
        (out.accepted_count > 1u) ? std::min<uint32_t>(out.accepted_count - 1u, proposed_draft) : 0u;
    ++spec_steps_;
    spec_accepted_tokens_       += out.accepted_count;
    spec_drafted_tokens_        += proposed_draft;
    spec_accepted_draft_tokens_ += accepted_draft;

    if (out.accepted_count > 0u && is_spine) {
        ++spec_spine_accepts_;
    } else if (out.accepted_count > 0u) {
        ++spec_side_branch_accepts_;
        ++kv_compact_launches_;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rs     = ranks_[r];
                auto& stream = tp_world_.stream(r);
                auto guard   = runtime::HipDeviceGuard::make(rs.device_id);
                if (!guard.ok()) return guard.status();

                auto* h_slots = rs.compact_slots_pinned.host_as<int32_t>();
                std::memcpy(h_slots, acc_slots.data(), acc_slots.size() * sizeof(int32_t));
                hipError_t err = hipMemcpyAsync(
                    rs.compact_slots_dev, h_slots, acc_slots.size() * sizeof(int32_t),
                    hipMemcpyHostToDevice, stream.native_handle());
                if (err != hipSuccess) {
                    return runtime::hip_error_status(err, "MuseGlimmerRunner: hipMemcpyAsync(compact_slots)", stream.device_id());
                }

                kernels::KvCompactTailBatchedParams bcp{};
                bcp.layers_dev         = rs.compact_layers_dev;
                bcp.accepted_slots_dev = rs.compact_slots_dev;
                bcp.n_layers           = static_cast<uint32_t>(rs.kv_pools.num_layers());
                bcp.base_slot          = base_pos;
                bcp.accepted_count     = out.accepted_count;
                bcp.n_head_kv          = std::max<uint32_t>(1u, rs.kv_assign.kv_head_count);
                bcp.head_dim           = spec_.head_dim;
                bcp.k_dtype            = load_cfg_.kv_k_dtype;
                bcp.v_dtype            = load_cfg_.kv_v_dtype;
                return kernels::launch_kv_compact_tail_batched(stream, bcp);
            }); !st.ok()) {
            return st;
        }
#endif
    }

    const uint32_t final_len = base_pos + out.accepted_count;
    if (auto st = kv_manager_.truncate_seq(seq_id, final_len); !st.ok()) {
        return st;
    }

    auto& hist = seq_tokens_[seq_id];
    const size_t prev_blocks = hist.tokens.size() / kernels::kKvBlockSize;
    for (uint32_t i = 0u; i < out.accepted_count; ++i) {
        const int32_t slot = out.accepted_slots[i];
        if (slot >= 0 && static_cast<uint32_t>(slot) < validated.n_nodes) {
            hist.tokens.push_back(validated.tokens[static_cast<size_t>(slot)]);
        }
    }
    if (hist.allow_prefix_cache && (hist.tokens.size() / kernels::kKvBlockSize) > prev_blocks) {
        (void)prefix_tree_.insert_prefix(
            hist.tokens,
            kv_manager_.full_block_table(seq_id),
            kv_manager_.swa_block_table(seq_id));
    }
    if (max_parallel_slots_ > 1u) {
        (void)kv_manager_.trim_expired_swa_blocks(seq_id);
    }

    if (out.accepted_count > 0u) {
        pending_header_tap_count_       = out.accepted_count;
        pending_header_tap_seq_id_      = seq_id;
        pending_header_tap_slots_       = out.accepted_slots;
        pending_header_accepted_tokens_ = out.accepted_tokens;
    }

    out.seq_len_after = final_len;
    ++decode_steps_total_;
    return out;
}

namespace {
struct ScopedFcStageReset {
    IDrafter* d      = nullptr;
    bool      active = false;
    ~ScopedFcStageReset() noexcept {
        if (active && d != nullptr) {
            d->set_fc_staged_ready(false);
            d->set_fc_staged_ptr(nullptr);
        }
    }
};
} // namespace

core::Status MuseGlimmerRunner::flush_deferred_drafter_work(uint32_t seq_id, bool force_sync) {
    // CAT5-R3-B2 / CAT5-R4-H3: On ALL_VRAM setups where fc.weight is permanently VRAM-resident and
    // the drafter is not evicted, HTTP server requests enqueue ingest_taps asynchronously on stream(0)
    // and flush the command queue so ingest_taps overlaps with SSE delivery of token #0 without a
    // blocking host sync. Pass `force_sync = true` in Tier-1 micro-benchmarks (no HTTP/SSE overlap)
    // so t_pre1..t_u0 cleanly separates ingest_taps from update[0], and always sync when drafter
    // restore / host-FC staging is active so Windows DENSE_HOST_STREAM gap[0] stays bounded.
    const bool needs_host_sync =
        force_sync ||
        pending_drafter_restore_ ||
        (drafter_ != nullptr &&
         (drafter_->is_evicted() ||
          (drafter_->host_fc_src_ptr() != nullptr && drafter_->host_fc_bytes() > 0u)));
    return flush_deferred_drafter_work_impl(seq_id, /*sync_stream=*/needs_host_sync);
}

core::Status MuseGlimmerRunner::flush_deferred_drafter_work_impl(uint32_t seq_id, bool sync_stream) {
    if (!loaded_ || drafter_ == nullptr) {
        return core::Status::Ok();
    }
    bool did_work = false;

    // 0a. Deferred drafter restoration & final-chunk prompt tap ingestion (moved out of prefill() TTFT!):
    //     Runs lazily on the very first speculative_step() (or explicitly when benchmarking full prefill+restore).
    if (pending_drafter_restore_ || drafter_->is_evicted()) {
        for (auto& rs : ranks_) {
            if (!rs.overflow_ffn_meta.empty()) {
                // Release staging lease cleanly across all ranks so DFlash2 restores contiguously with 0 leaked VRAM!
                release_staging_lease(rs);
            }
        }
        if (auto st = drafter_->restore_after_prefill(tp_world_.stream(0), ranks_[0].arena); !st.ok()) {
            return st;
        }
        pending_drafter_restore_ = false;
        did_work = true;
    }
    bool staged_fc_for_pending = false;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const bool has_pending_taps = (pending_prefill_tap_tokens_ > 0u) || (pending_header_tap_count_ > 0u);
    if (has_pending_taps && ranks_.size() == 1u &&
        drafter_->host_fc_src_ptr() != nullptr &&
        drafter_->host_fc_bytes() > 0u) {
        auto& rs0 = ranks_[0];
        if (rs0.fc_staged_in_slot0_ && rs0.fc_staged_ptr_ != nullptr) {
            // CAT5-R2-H1(a): fc.weight H2D was already overlapped on dma_stream_ during tail prefill!
            if (auto ws = tp_world_.stream(0).wait(rs0.dma_done_events_[0]); !ws.ok()) {
                return ws;
            }
            drafter_->set_fc_staged_ptr(rs0.fc_staged_ptr_);
            drafter_->set_fc_staged_ready(true);
            staged_fc_for_pending     = true;
            rs0.fc_staged_in_slot0_   = false;
            rs0.fc_staged_ptr_        = nullptr;
            rs0.fc_staged_dense_seq_  = 0u;
            rs0.fc_staged_dense_slot_ = 0u;
            did_work                  = true;
        } else if (drafter_->host_fc_stage_dst_ptr() != nullptr &&
                   drafter_->host_fc_stage_dst_ptr() == rs0.prefill_slab_dev_ &&
                   rs0.prefill_slab_bytes_ >= drafter_->host_fc_bytes()) {
            // Fallback synchronous stage into idle prefill_slab_dev_ when not overlapped during prefill.
            auto dg = runtime::HipDeviceGuard::make(rs0.device_id);
            if (!dg.ok()) {
                return dg.status();
            }
            hipError_t cerr = hipMemcpyAsync(
                drafter_->host_fc_stage_dst_ptr(),
                drafter_->host_fc_src_ptr(),
                static_cast<size_t>(drafter_->host_fc_bytes()),
                hipMemcpyHostToDevice,
                tp_world_.stream(0).native_handle());
            if (cerr != hipSuccess) {
                return runtime::hip_error_status(cerr, "MuseGlimmerRunner::flush_deferred_drafter_work: hipMemcpyAsync(fc_weight)", rs0.device_id);
            }
            drafter_->set_fc_staged_ptr(nullptr);
            drafter_->set_fc_staged_ready(true);
            staged_fc_for_pending = true;
            did_work              = true;
        }
    }
#endif
    ScopedFcStageReset pending_fc_guard{drafter_, staged_fc_for_pending};

    if (pending_prefill_tap_tokens_ > 0u) {
        const uint32_t tap_toks = pending_prefill_tap_tokens_;
        const uint32_t tap_seq  = pending_prefill_tap_seq_id_;
        const bool     use_host = pending_prefill_tap_uses_host_;
        pending_prefill_tap_tokens_    = 0u;
        pending_prefill_tap_seq_id_    = 0u;
        pending_prefill_tap_uses_host_ = false;
        const auto& tap_ptrs =
            (use_host && !rank0_prefill_tap_ptrs_cache_.empty())
                ? rank0_prefill_tap_ptrs_cache_
                : rank0_tap_ptrs_cache_;
        if (tap_seq == seq_id && !drafter_->target_tap_layers().empty() && !tap_ptrs.empty()) {
            if (auto st = drafter_->ingest_taps(
                    tp_world_.stream(0),
                    tap_ptrs.data(),
                    static_cast<uint32_t>(tap_ptrs.size()),
                    tap_toks,
                    nullptr); !st.ok()) {
                return st;
            }
            did_work = true;
        }
    }
    // 0b. Immediately follow prefill taps with any deferred pre-TTFT header-step taps in exact order!
    if (pending_header_tap_count_ > 0u) {
        const uint32_t hdr_cnt = pending_header_tap_count_;
        const uint32_t hdr_seq = pending_header_tap_seq_id_;
        const auto     hdr_sl  = pending_header_tap_slots_;
        const auto     hdr_tok = pending_header_accepted_tokens_;
        pending_header_tap_count_  = 0u;
        pending_header_tap_seq_id_ = 0u;
        if (hdr_seq == seq_id) {
            if (!drafter_->target_tap_layers().empty() && !rank0_header_tap_ptrs_cache_.empty()) {
                if (auto st = drafter_->ingest_taps(
                        tp_world_.stream(0),
                        rank0_header_tap_ptrs_cache_.data(),
                        static_cast<uint32_t>(rank0_header_tap_ptrs_cache_.size()),
                        hdr_cnt,
                        hdr_sl.data()); !st.ok()) {
                    return st;
                }
                did_work = true;
            }
            if (auto st = drafter_->commit_accepted(
                    std::span<const int32_t>(hdr_tok.data(), hdr_cnt),
                    std::span<const int32_t>(hdr_sl.data(), hdr_cnt)); !st.ok()) {
                return st;
            }
        }
    }
    if (staged_fc_for_pending) {
        drafter_->set_fc_staged_ready(false);
        drafter_->set_fc_staged_ptr(nullptr);
        pending_fc_guard.active = false;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        auto& rs0 = ranks_[0];
        if (rs0.compute_done_events_[0].valid() && rs0.dma_stream_.valid()) {
            if (auto rec = rs0.compute_done_events_[0].record(tp_world_.stream(0)); !rec.ok()) {
                return rec;
            }
            if (auto ws = rs0.dma_stream_.wait(rs0.compute_done_events_[0]); !ws.ok()) {
                return ws;
            }
        }
#endif
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (did_work && tp_world_.stream(0).valid()) {
        if (sync_stream) {
            if (auto st = tp_world_.stream(0).synchronize(); !st.ok()) {
                return st;
            }
        } else {
            tp_world_.stream(0).flush();
        }
    }
#else
    (void)did_work;
    (void)sync_stream;
#endif
    return core::Status::Ok();
}

core::Result<StepOutput> MuseGlimmerRunner::speculative_step(
    uint32_t seq_id,
    int32_t anchor_token,
    const SamplingConfig& sampling,
    std::span<const int32_t> history_tokens) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    if (drafter_ == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "speculative_step requires attached IDrafter");
    }
    if (tree_cfg_.max_nodes == 0u) {
        ForwardRequest dec{};
        dec.seq_id           = seq_id;
        dec.tokens           = std::span<const int32_t>(&anchor_token, 1u);
        dec.sampling         = sampling;
        dec.use_prefix_cache = true;
        dec.history_tokens   = history_tokens;
        return decode_step(dec);
    }

    runtime::HotLoopGuard hot_guard;

    if (auto st = flush_deferred_drafter_work_impl(seq_id, /*sync_stream=*/false); !st.ok()) {
        return st;
    }

    // 0. DENSE_HOST_STREAM AsyncStaging optimization: overlap initial overflow FFN H2D DMA on the
    //    SDMA engine concurrently with DFlash2 drafter propose_tree (~5.5 ms hides 1+ full overflow layer!).
    if (ranks_.size() == 1u && !ranks_[0].overflow_ffn_meta.empty() && use_async_staging_for_decode()) {
        if (auto pf = pre_prefetch_overflow_ffn_for_decode(ranks_[0]); !pf.ok()) {
            return pf;
        }
    }

    // 1. Propose DFS-ordered 15-node padded draft tree
    DraftTree tree{};
    {
        bench::RooflineProfiler::ScopedHostPhase p_draft(
            &roofline_profiler_, bench::Phase::Draft, drafter_->resident_vram_bytes());
        if (auto st = drafter_->propose_tree(
                tp_world_.stream(0), anchor_token, nullptr, tree_cfg_, tree); !st.ok()) {
            return st;
        }
        if (tree_cfg_.exclude_draft_token_count > 0u) {
            const uint32_t exc_n = std::min<uint32_t>(
                tree_cfg_.exclude_draft_token_count, TreeConfig::kMaxExcludedDraftTokens);
            tree.prune_excluded_tokens(
                std::span<const int32_t>(tree_cfg_.exclude_draft_tokens.data(), exc_n));
        }
    }

    // 2. Fast T=1 decode fallback when drafter produced 0 continuations (e.g. always-on
    //    SuffixDrafter miss without a neural drafter) so zero-VRAM suffix drafting adds
    //    0.0 ms overhead instead of launching a padded T=16 verify graph!
    const bool capture_taps = !drafter_->target_tap_layers().empty() && !rank0_tap_ptrs_cache_.empty();
    StepOutput out{};

    if (tree.n_nodes <= 1u && !capture_taps) {
        std::span<const uint32_t> mask_1tok;
        if (grammar_matcher_ != nullptr && grammar_matcher_->valid() && !grammar_matcher_->is_terminated()) {
            const size_t words = grammar_matcher_->bitmask_words();
            if (grammar_mask_scratch_.size() >= words) {
                auto fm = grammar_matcher_->fill_next_token_bitmask(
                    std::span<uint32_t>(grammar_mask_scratch_.data(), words));
                if (!fm.ok()) {
                    return fm.status();
                }
                mask_1tok = std::span<const uint32_t>(grammar_mask_scratch_.data(), words);
            }
        }

        ForwardRequest dec_req{};
        dec_req.seq_id           = seq_id;
        dec_req.tokens           = std::span<const int32_t>(&anchor_token, 1u);
        dec_req.sampling         = sampling;
        dec_req.use_prefix_cache = true;
        dec_req.grammar_bitmask  = mask_1tok;
        dec_req.history_tokens   = history_tokens;

        auto dec_res = decode_step(dec_req);
        if (!dec_res.ok()) {
            return dec_res.status();
        }
        out = std::move(dec_res.value());
        out.accepted_count     = 1u;
        out.accepted_tokens[0] = out.next_token;
        out.accepted_slots[0]  = 0;
    } else {
        // 2b. Optional XGrammar per-node tree bitmask (filled in <100 us/node into pre-reserved buffer!)
        std::span<const uint32_t> mask_span;
        if (grammar_matcher_ != nullptr && grammar_matcher_->valid() && !grammar_matcher_->is_terminated()) {
            const size_t words = grammar_matcher_->bitmask_words();
            if (grammar_mask_scratch_.size() >= static_cast<size_t>(tree.pad_to) * words) {
                if (auto st = grammar_matcher_->fill_draft_tree_bitmasks(tree, grammar_mask_scratch_); !st.ok()) {
                    return st;
                }
                mask_span = std::span<const uint32_t>(
                    grammar_mask_scratch_.data(),
                    static_cast<size_t>(tree.pad_to) * words);
            }
        }

        // 3. Verify tree via T=16 static HIP Graph + GPU DFS rejection + CoherentMailbox
        const bool defer_prefix_for_grammar = (grammar_matcher_ != nullptr && grammar_matcher_->valid());
        const size_t pre_verify_blocks =
            (seq_tokens_.find(seq_id) != seq_tokens_.end())
                ? (seq_tokens_[seq_id].tokens.size() / kernels::kKvBlockSize)
                : 0u;
        auto ver_res = verify_tree_with_constraints_impl(
            seq_id, tree, sampling, capture_taps, mask_span, history_tokens, defer_prefix_for_grammar);
        if (!ver_res.ok()) {
            return ver_res.status();
        }
        out = std::move(ver_res.value());

        // 4. Advance grammar matcher along accepted tokens (truncating kv_manager_ & seq_tokens_ cleanly!)
        if (defer_prefix_for_grammar) {
            uint32_t valid_acc = 0u;
            for (uint32_t i = 0u; i < out.accepted_count; ++i) {
                if (grammar_matcher_->is_terminated()) {
                    break;
                }
                auto acc_r = grammar_matcher_->accept_token(out.accepted_tokens[i]);
                if (!acc_r.ok()) {
                    return acc_r.status();
                }
                if (!acc_r.value()) {
                    break;
                }
                ++valid_acc;
                if (grammar_matcher_->is_terminated()) {
                    break;
                }
            }
            if (valid_acc > 0u && valid_acc < out.accepted_count) {
                const uint32_t dropped = out.accepted_count - valid_acc;
                const uint32_t truncated_len =
                    (out.seq_len_after >= dropped) ? (out.seq_len_after - dropped) : 0u;
                if (auto tr = kv_manager_.truncate_seq(seq_id, truncated_len); !tr.ok()) {
                    return tr;
                }
                auto hit = seq_tokens_.find(seq_id);
                if (hit != seq_tokens_.end() && hit->second.tokens.size() >= dropped) {
                    hit->second.tokens.resize(hit->second.tokens.size() - dropped);
                }
                out.accepted_count = valid_acc;
                out.next_token     = out.accepted_tokens[valid_acc - 1u];
                out.seq_len_after  = truncated_len;
            }
            auto hit = seq_tokens_.find(seq_id);
            if (hit != seq_tokens_.end() && hit->second.allow_prefix_cache &&
                (hit->second.tokens.size() / kernels::kKvBlockSize) > pre_verify_blocks) {
                (void)prefix_tree_.insert_prefix(
                    hit->second.tokens,
                    kv_manager_.full_block_table(seq_id),
                    kv_manager_.swa_block_table(seq_id));
            }
            if (max_parallel_slots_ > 1u) {
                (void)kv_manager_.trim_expired_swa_blocks(seq_id);
            }
        }
    }

    // 4b. Advance grammar matcher for single-token decode fallback (when tree.n_nodes <= 1)
    if (tree.n_nodes <= 1u && grammar_matcher_ != nullptr && grammar_matcher_->valid() &&
        !grammar_matcher_->is_terminated() && out.accepted_count > 0u) {
        auto acc_r = grammar_matcher_->accept_token(out.accepted_tokens[0]);
        if (!acc_r.ok()) {
            return acc_r.status();
        }
    }

    // 5. Ingest accepted target hidden taps & commit accepted tokens into drafter
    if (capture_taps && out.accepted_count > 0u) {
        bool used_staged_fc = false;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        if (ranks_.size() == 1u && ranks_[0].fc_staged_in_slot0_) {
            auto& rs0 = ranks_[0];
            bool fc_already_complete_on_host = false;
            if (rs0.fc_staged_dense_seq_ > 0u &&
                rs0.fc_staged_dense_slot_ < RankState::kMaxDenseSyncSlots &&
                rs0.dense_sync_pinned_.valid()) {
                const auto* sync = rs0.dense_sync_pinned_.host_as<const RankState::DenseStreamSync>();
                const auto* done_p =
                    reinterpret_cast<const volatile uint64_t*>(&sync->dma_done_host[rs0.fc_staged_dense_slot_]);
                if (*done_p >= rs0.fc_staged_dense_seq_) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    fc_already_complete_on_host = true;
                }
            }
            if (!fc_already_complete_on_host) {
                if (auto ws = tp_world_.stream(0).wait(rs0.dma_done_events_[0]); !ws.ok()) {
                    return ws;
                }
            }
            drafter_->set_fc_staged_ptr(rs0.fc_staged_ptr_);
            drafter_->set_fc_staged_ready(true);
            used_staged_fc            = true;
            rs0.fc_staged_in_slot0_   = false;
            rs0.fc_staged_ptr_        = nullptr;
            rs0.fc_staged_dense_seq_  = 0u;
            rs0.fc_staged_dense_slot_ = 0u;
        }
#endif
        ScopedFcStageReset step_fc_guard{drafter_, used_staged_fc};
        if (auto st = drafter_->ingest_taps(
                tp_world_.stream(0),
                rank0_tap_ptrs_cache_.data(),
                static_cast<uint32_t>(rank0_tap_ptrs_cache_.size()),
                out.accepted_count,
                out.accepted_slots.data()); !st.ok()) {
            return st;
        }
        if (used_staged_fc) {
            drafter_->set_fc_staged_ready(false);
            drafter_->set_fc_staged_ptr(nullptr);
            step_fc_guard.active = false;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
            auto& rs0 = ranks_[0];
            if (auto rec = rs0.compute_done_events_[0].record(tp_world_.stream(0)); !rec.ok()) {
                return rec;
            }
            // Kick WDDM command-buffer submission immediately so ingest_taps completes concurrently
            // with host/HTTP token emission before the next step's ov[0] SDMA H2D begins!
            tp_world_.stream(0).flush();
            rs0.staging_slot_busy_[0] = true;
#endif
        }
    }
    if (auto st = drafter_->commit_accepted(
            std::span<const int32_t>(out.accepted_tokens.data(), out.accepted_count),
            std::span<const int32_t>(out.accepted_slots.data(), out.accepted_count)); !st.ok()) {
        return st;
    }
    if (dma_timing_enabled_) {
        flush_dma_timing(false);
    }

    return out;
}

core::Result<MuseGlimmerRunner::GenerateResult> MuseGlimmerRunner::generate(const GenerateOptions& opts) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    if (opts.prompt_tokens.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "generate: empty prompt");
    }

    GenerateResult res{};
    const bool use_cpu_fallback = opts.sampling.requires_cpu_fallback();
    const bool has_grammar      = (grammar_matcher_ != nullptr && grammar_matcher_->valid());
    res.used_cpu_fallback       = use_cpu_fallback;

    // 1. Optional initial 1-token grammar bitmask for prefill's first emitted token
    std::span<const uint32_t> prefill_mask;
    if (has_grammar && !grammar_matcher_->is_terminated()) {
        const size_t words = grammar_matcher_->bitmask_words();
        if (grammar_mask_scratch_.size() < words) {
            grammar_mask_scratch_.resize(words, 0xFFFFFFFFu);
        }
        auto fm = grammar_matcher_->fill_next_token_bitmask(
            std::span<uint32_t>(grammar_mask_scratch_.data(), words));
        if (!fm.ok()) {
            return fm.status();
        }
        prefill_mask = std::span<const uint32_t>(grammar_mask_scratch_.data(), words);
    }

    // 2. Prefill prompt (with optional --spec-prefill-evict & deferred prompt-tail tap ingestion)
    const bool use_speculative = (drafter_ != nullptr) && !use_cpu_fallback && (opts.max_tokens > 1u);
    ForwardRequest pre_req{};
    pre_req.seq_id           = opts.seq_id;
    pre_req.tokens           = opts.prompt_tokens;
    pre_req.sampling         = opts.sampling.base;
    pre_req.capture_taps     = use_speculative;
    pre_req.use_prefix_cache = opts.use_prefix_cache;
    pre_req.grammar_bitmask  = prefill_mask;
    pre_req.history_tokens   = opts.prompt_tokens;

    auto pre_res = prefill(pre_req);
    if (!pre_res.ok()) {
        return pre_res.status();
    }
    res.prefix_matched_tokens = pre_res.value().prefix_matched_tokens;
    res.prefilled_tokens      = pre_res.value().prefilled_tokens;

    if (opts.max_tokens == 0u) {
        return res;
    }

    std::vector<int32_t> full_history(opts.prompt_tokens.begin(), opts.prompt_tokens.end());

    // Helper: pick token via GPU mailbox OR CPU fallback (DRY/XTC/logit_bias/logprobs)
    auto sample_first_or_step = [&](int32_t gpu_tok, uint64_t rng_ctr, std::span<const uint32_t> gmask) -> core::Result<int32_t> {
        if (!use_cpu_fallback) {
            return gpu_tok;
        }
        if (auto st = gather_full_logits_from_ranks(1u); !st.ok()) {
            return st;
        }
        auto ext = opts.sampling;
        ext.base.rng_counter = rng_ctr;
        auto sr = spec::CpuFallbackSampler::sample(last_logits_f32_, ext, full_history, gmask);
        if (!sr.ok()) {
            return sr.status();
        }
        const int32_t chosen = sr.value().token_id;
        res.cpu_sample_details.push_back(std::move(sr.value()));
        return chosen;
    };

    auto check_is_eos = [&](int32_t tok) -> bool {
        if (!opts.stop_on_eos) {
            return false;
        }
        if (opts.is_stop_token) {
            return opts.is_stop_token(tok);
        }
        return tok == spec_.eos_token_id;
    };

    auto first_r = sample_first_or_step(pre_res.value().next_token, opts.sampling.base.rng_counter, prefill_mask);
    if (!first_r.ok()) {
        return first_r.status();
    }
    int32_t cur_tok = first_r.value();
    if (use_speculative && !check_is_eos(cur_tok) && opts.max_tokens > 1u) {
        if (auto fst = flush_deferred_drafter_work(opts.seq_id); !fst.ok()) {
            return fst;
        }
    }
    res.tokens.push_back(cur_tok);
    full_history.push_back(cur_tok);

    if (opts.on_token) {
        const spec::CpuSampleResult* detail =
            use_cpu_fallback && !res.cpu_sample_details.empty() ? &res.cpu_sample_details.back() : nullptr;
        if (!opts.on_token(cur_tok, detail)) {
            res.stopped_by_callback = true;
            return res;
        }
    }

    if (has_grammar && !grammar_matcher_->is_terminated()) {
        auto acc = grammar_matcher_->accept_token(cur_tok);
        if (!acc.ok()) {
            return acc.status();
        }
        if (grammar_matcher_->is_terminated()) {
            res.stopped_on_grammar = true;
            return res;
        }
    }
    if (check_is_eos(cur_tok)) {
        res.stopped_on_eos = true;
        return res;
    }
    if (use_speculative) {
        const int32_t s0 = 0;
        if (auto st = drafter_->commit_accepted(
                std::span<const int32_t>(&cur_tok, 1u),
                std::span<const int32_t>(&s0, 1u)); !st.ok()) {
            return st;
        }
    }

    // 3. Steady decode loop (speculative when drafter attached & not CPU-fallback; else T=1 GPU/CPU)
    uint64_t step_idx = 1u;

    while (res.tokens.size() < opts.max_tokens) {
        SamplingConfig step_samp = opts.sampling.base;
        step_samp.rng_counter    = opts.sampling.base.rng_counter + step_idx;
        ++step_idx;

        if (use_speculative) {
            const uint32_t rem_ctx = spec_.max_ctx - kv_manager_.seq_len(opts.seq_id);
            if (rem_ctx < tree_cfg_.pad_to) {
                break;
            }
            auto sp_res = speculative_step(opts.seq_id, cur_tok, step_samp, full_history);
            if (!sp_res.ok()) {
                return sp_res.status();
            }
            const auto& out = sp_res.value();
            bool stopped = false;
            for (uint32_t i = 0u; i < out.accepted_count && res.tokens.size() < opts.max_tokens; ++i) {
                const int32_t tok = out.accepted_tokens[i];
                res.tokens.push_back(tok);
                full_history.push_back(tok);
                cur_tok = tok;
                if (opts.on_token && !opts.on_token(tok, nullptr)) {
                    res.stopped_by_callback = true;
                    stopped = true;
                    break;
                }
                if (check_is_eos(tok)) {
                    res.stopped_on_eos = true;
                    stopped = true;
                    break;
                }
            }
            if (has_grammar && grammar_matcher_->is_terminated()) {
                res.stopped_on_grammar = true;
                break;
            }
            if (stopped) {
                break;
            }
        } else {
            std::span<const uint32_t> step_mask;
            if (has_grammar && !grammar_matcher_->is_terminated()) {
                const size_t words = grammar_matcher_->bitmask_words();
                auto fm = grammar_matcher_->fill_next_token_bitmask(
                    std::span<uint32_t>(grammar_mask_scratch_.data(), words));
                if (!fm.ok()) {
                    return fm.status();
                }
                step_mask = std::span<const uint32_t>(grammar_mask_scratch_.data(), words);
            }

            ForwardRequest dec_req{};
            dec_req.seq_id           = opts.seq_id;
            dec_req.tokens           = std::span<const int32_t>(&cur_tok, 1u);
            dec_req.sampling         = step_samp;
            dec_req.use_prefix_cache = opts.use_prefix_cache;
            dec_req.grammar_bitmask  = step_mask;
            dec_req.history_tokens   = full_history;

            auto dec_res = decode_step(dec_req);
            if (!dec_res.ok()) {
                return dec_res.status();
            }
            auto tok_r = sample_first_or_step(dec_res.value().next_token, step_samp.rng_counter, step_mask);
            if (!tok_r.ok()) {
                return tok_r.status();
            }
            cur_tok = tok_r.value();
            res.tokens.push_back(cur_tok);
            full_history.push_back(cur_tok);

            if (opts.on_token) {
                const spec::CpuSampleResult* detail =
                    use_cpu_fallback && !res.cpu_sample_details.empty() ? &res.cpu_sample_details.back() : nullptr;
                if (!opts.on_token(cur_tok, detail)) {
                    res.stopped_by_callback = true;
                    break;
                }
            }

            if (has_grammar && !grammar_matcher_->is_terminated()) {
                auto acc = grammar_matcher_->accept_token(cur_tok);
                if (!acc.ok()) {
                    return acc.status();
                }
                if (grammar_matcher_->is_terminated()) {
                    res.stopped_on_grammar = true;
                    break;
                }
            }
            if (check_is_eos(cur_tok)) {
                res.stopped_on_eos = true;
                break;
            }
        }
    }

    return res;
}

core::Result<std::vector<float>> MuseGlimmerRunner::get_last_logits_f32() const {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    if (!load_cfg_.capture_full_logits) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "full logit capture disabled (set EngineLoadConfig::capture_full_logits = true)");
    }
    return last_logits_f32_;
}

void MuseGlimmerRunner::reset_graphs() noexcept {
    for (auto& rs : ranks_) {
        rs.graph_cache.clear();
    }
}

void MuseGlimmerRunner::clear_kv() noexcept {
    prefix_tree_.clear();
    kv_manager_.reset_all();
    elastic_kv_ctrl_.reset_all();
    seq_tokens_.clear();
    clear_pending_taps();
}

void MuseGlimmerRunner::clear_prefix_cache() noexcept {
    prefix_tree_.clear();
}

void MuseGlimmerRunner::free_seq(uint32_t seq_id) noexcept {
    (void)kv_manager_.free_seq(seq_id);
    seq_tokens_.erase(seq_id);
    if (pending_prefill_tap_seq_id_ == seq_id) {
        pending_prefill_tap_tokens_    = 0u;
        pending_prefill_tap_seq_id_    = 0u;
        pending_prefill_tap_uses_host_ = false;
        pending_drafter_restore_       = false;
    }
    if (pending_header_tap_seq_id_ == seq_id) {
        pending_header_tap_count_  = 0u;
        pending_header_tap_seq_id_ = 0u;
    }
}

void MuseGlimmerRunner::set_graphs_enabled(bool enabled) noexcept {
    load_cfg_.enable_graphs = enabled;
    for (auto& rs : ranks_) {
        rs.graph_cache.set_enabled(enabled);
    }
}

void MuseGlimmerRunner::set_kernel_toggles(
    bool disable_fusion,
    bool dense_f16,
    bool wres_fuse,
    bool moe_shadow_patch) noexcept {
    disable_fusion_   = disable_fusion;
    dense_f16_        = dense_f16;
    wres_fuse_        = wres_fuse;
    moe_shadow_patch_ = moe_shadow_patch;

    const bool eff_native_wmma = load_cfg_.gfx12_native_wmma && !dense_f16_ && !disable_fusion_;
    kernels::set_gfx12_native_wmma_enabled(eff_native_wmma);
    kernels::set_gfx12_tiled_act_enabled(load_cfg_.gfx12_tiled_act && eff_native_wmma && wres_fuse_ && !disable_fusion_);
    tp_q8_prefill_threshold_ = disable_fusion_ ? 0u : load_cfg_.tp_q8_prefill_threshold;

    reset_graphs();
    if (drafter_ != nullptr) {
        drafter_->reset_graphs();
    }
}

void MuseGlimmerRunner::set_profile_roofline(bool enabled) {
    if (enabled && loaded_ && !ranks_.empty()) {
        const size_t needed_events = std::max<size_t>(
            bench::RooflineProfiler::kDefaultGpuEventPoolSize,
            schedule_.size() * 12u + 64u);
        (void)roofline_profiler_.reserve_gpu_events(needed_events, ranks_[0].device_id);
    }
    roofline_profiler_.set_enabled(enabled);
    if (enabled) {
        dma_timing_enabled_ = true;
    }
}

void MuseGlimmerRunner::reset_dma_timing() noexcept {
    flush_dma_timing(true);
    dma_timed_ffn_transfers_ = 0u;
    dma_timed_ffn_bytes_     = 0u;
    dma_timed_ffn_ms_        = 0.0;
    dma_timed_fc_transfers_  = 0u;
    dma_timed_fc_bytes_      = 0u;
    dma_timed_fc_ms_         = 0.0;
}

void MuseGlimmerRunner::flush_dma_timing(bool wait_all) noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    for (auto& rs : ranks_) {
        if (rs.dma_timing_slots_ == nullptr) {
            continue;
        }
        if (wait_all && rs.dma_stream_.valid()) {
            (void)rs.dma_stream_.synchronize();
        }
        for (size_t i = 0u; i < RankState::kMaxDmaTimingSlots; ++i) {
            auto& slot = rs.dma_timing_slots_[i];
            if (!slot.active) {
                continue;
            }
            const int64_t end_ns = slot.end_ns.load(std::memory_order_acquire);
            if (end_ns == 0) {
                if (wait_all) {
                    slot.active = false;
                }
                continue;
            }
            const int64_t start_ns = slot.start_ns.load(std::memory_order_acquire);
            if (start_ns > 0 && end_ns > start_ns) {
                const double ms = static_cast<double>(end_ns - start_ns) * 1.0e-6;
                if (std::isfinite(ms) && ms > 0.0) {
                    if (slot.is_fc) {
                        ++dma_timed_fc_transfers_;
                        dma_timed_fc_bytes_ += slot.bytes;
                        dma_timed_fc_ms_    += ms;
                    } else {
                        ++dma_timed_ffn_transfers_;
                        dma_timed_ffn_bytes_ += slot.bytes;
                        dma_timed_ffn_ms_    += ms;
                    }
                }
            }
            slot.active = false;
        }
    }
#else
    (void)wait_all;
#endif
}

void MuseGlimmerRunner::set_gemm_split_k_override(uint32_t split_k) noexcept {
    const uint32_t clamped = std::min<uint32_t>(split_k, 4u);
    if (gemm_split_k_override_ != clamped) {
        gemm_split_k_override_ = clamped;
        reset_graphs();
    }
}

core::Status MuseGlimmerRunner::set_loop_count(uint32_t loop_count) {
    if (loop_count == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "loop_count must be >= 1");
    }
    if (!loaded_) {
        spec_.loop_config.loop_count = loop_count;
        return core::Status::Ok();
    }
    const uint32_t max_allowed = spec_.loop_config.effective_max_loop_count();
    if (loop_count > max_allowed) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "loop_count (" + std::to_string(loop_count) +
                ") exceeds max_loop_count (" + std::to_string(max_allowed) + ")");
    }
    if (loop_count == spec_.loop_config.loop_count) {
        return core::Status::Ok();
    }

    LoopConfig next_cfg = spec_.loop_config;
    next_cfg.loop_count = loop_count;
    if (loop_count > 1u && next_cfg.loop_end <= next_cfg.loop_start) {
        next_cfg.loop_start = 0u;
        next_cfg.loop_end   = spec_.n_layers;
        next_cfg.kv_mode    = LoopKvMode::Shared;
    }
    if (auto st = next_cfg.validate(spec_.n_layers); !st.ok()) {
        return st;
    }
    const uint32_t needed_kv_slots = next_cfg.total_kv_layer_slots(spec_.n_layers);
    if (!ranks_.empty() && needed_kv_slots > ranks_[0].kv_pools.num_layers()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "live loop_count increase exceeds allocated PerIter KV layer slots");
    }

    spec_.loop_config = next_cfg;
    rebuild_schedule();
    recompute_active_weight_bytes();
    clear_prefix_cache();
    for (auto& rs : ranks_) {
        if (rs.prefetched_first_ov_) {
            release_staging_lease(rs);
        }
    }
    reset_graphs();
    rebuild_kv_fingerprint();
    return core::Status::Ok();
}

void MuseGlimmerRunner::rebuild_kv_fingerprint() {
    kv::KvCacheFingerprint fp{};
    fp.model_fingerprint    = model_fingerprint_sha256_;
    fp.architecture         = spec_.architecture;
    fp.n_layers             = kv_manager_.config().n_layers;
    fp.n_head_kv            = spec_.n_head_kv;
    fp.head_dim             = spec_.head_dim;
    fp.block_size           = kv_manager_.config().block_size;
    fp.swa_window           = kv_manager_.config().has_swa_layers() ? kv_manager_.config().swa_window : 0u;
    fp.kv_k_dtype           = kv_manager_.config().k_dtype;
    fp.kv_v_dtype           = kv_manager_.config().v_dtype;
    fp.world_size           = std::max<uint32_t>(1u, static_cast<uint32_t>(ranks_.size()));
    fp.cache_format_version = kv::kValkvFormatVersion;
    fp.lora_fingerprint     = active_lora_fingerprint_;

    core::Sha256 th;
    th.update_u32_le(fp.world_size);
    th.update_u32_le(spec_.loop_config.loop_start);
    th.update_u32_le(spec_.loop_config.loop_end);
    th.update_u32_le(spec_.loop_config.loop_count);
    th.update_u8(static_cast<uint8_t>(spec_.loop_config.kv_mode));
    th.update_u64_le(loop_adapter_hash_);
    {
        uint32_t mix_bits = 0u;
        std::memcpy(&mix_bits, &spec_.loop_config.input_mix_alpha, sizeof(uint32_t));
        th.update_u32_le(mix_bits);
    }
    for (uint32_t l = 0u; l < kv_manager_.config().n_layers; ++l) {
        th.update_u8(kv_manager_.config().is_layer_swa(l) ? 1u : 0u);
    }
    for (const auto& rs : ranks_) {
        th.update_u32_le(rs.kv_assign.kv_head_start);
        th.update_u32_le(rs.kv_assign.kv_head_count);
        th.update_u32_le(rs.kv_assign.q_head_start);
        th.update_u32_le(rs.kv_assign.q_head_count);
    }
    uint32_t fbits = 0u;
    std::memcpy(&fbits, &spec_.rope_freq_base, sizeof(uint32_t));
    th.update_u32_le(fbits);
    std::memcpy(&fbits, &spec_.rope_freq_base_swa, sizeof(uint32_t));
    th.update_u32_le(fbits);
    std::memcpy(&fbits, &spec_.rms_eps, sizeof(uint32_t));
    th.update_u32_le(fbits);
    fp.tp_shard_hash = th.hex();
    kv_fingerprint_  = std::move(fp);
}

uint32_t MuseGlimmerRunner::match_vram_prefix_tokens(std::span<const int32_t> tokens) const {
    if (!loaded_ || tokens.size() <= kernels::kKvBlockSize) {
        return 0u;
    }
    return prefix_tree_.peek_prefix_match_tokens(tokens.subspan(0u, tokens.size() - 1u));
}

core::Status MuseGlimmerRunner::pin_vram_prefix(std::span<const int32_t> tokens) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    return prefix_tree_.pin_prefix(tokens);
}

core::Status MuseGlimmerRunner::unpin_vram_prefix(std::span<const int32_t> tokens) {
    if (!loaded_) {
        return core::Status::Ok();
    }
    return prefix_tree_.unpin_prefix(tokens);
}

core::Result<kv::KvPrefixSnapshot> MuseGlimmerRunner::export_prefix_kv(
    uint32_t seq_id,
    std::span<const int32_t> tokens) {
    return export_prefix_kv_with_swa_floor(seq_id, tokens, 0u);
}

core::Result<kv::KvPrefixSnapshot> MuseGlimmerRunner::export_prefix_kv_with_swa_floor(
    uint32_t seq_id,
    std::span<const int32_t> tokens,
    uint32_t min_swa_prefix_tokens) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)seq_id;
    (void)tokens;
    (void)min_swa_prefix_tokens;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "MuseGlimmerRunner::export_prefix_kv requires VALINOR_ENABLE_HIP=ON");
#else
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    const uint32_t aligned_tokens =
        static_cast<uint32_t>((tokens.size() / kernels::kKvBlockSize) * kernels::kKvBlockSize);
    if (aligned_tokens == 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "export_prefix_kv: token span shorter than one KV block (16)");
    }

    const uint32_t n_full_blocks = aligned_tokens / kernels::kKvBlockSize;
    const auto&    kv_cfg        = kv_manager_.config();
    const bool     has_full      = kv_cfg.has_full_layers();
    const bool     has_swa       = kv_cfg.has_swa_layers();
    const uint32_t ring          = kv_cfg.swa_ring_blocks();

    std::vector<int32_t> full_ids;
    std::vector<int32_t> swa_ids;
    uint32_t             swa_start_blk = 0u;
    bool                 resolved      = false;

    // Source 1: active sequence `seq_id` (if its token history starts with tokens[0..aligned_tokens))
    auto hist_it = seq_tokens_.find(seq_id);
    if (kv_manager_.has_seq(seq_id) && hist_it != seq_tokens_.end() &&
        hist_it->second.tokens.size() >= aligned_tokens &&
        std::memcmp(hist_it->second.tokens.data(), tokens.data(), aligned_tokens * sizeof(int32_t)) == 0) {
        const uint32_t seq_len          = kv_manager_.seq_len(seq_id);
        const uint32_t total_seq_blocks = (seq_len + kernels::kKvBlockSize - 1u) / kernels::kKvBlockSize;
        const auto     fbt              = kv_manager_.full_block_table(seq_id);
        const auto     sbt              = kv_manager_.swa_block_table(seq_id);

        if (seq_len >= aligned_tokens && (!has_full || fbt.size() >= n_full_blocks)) {
            bool any_far_block = false;
            if (has_full) {
                for (uint32_t b = 0u; b < n_full_blocks; ++b) {
                    if (kv::is_encoded_far_block(fbt[b])) {
                        any_far_block = true;
                        break;
                    }
                }
            }
            if (any_far_block) {
                // Prefix blocks migrated into compact far-tier pool cannot be exported as near-dtype snapshots.
            } else if (!has_swa) {
                if (has_full) {
                    full_ids.assign(fbt.begin(), fbt.begin() + static_cast<std::ptrdiff_t>(n_full_blocks));
                }
                resolved = true;
            } else if (ring > 0u && sbt.size() == ring) {
                const uint32_t swa_win   = kv_cfg.swa_window;
                const uint32_t first_tok = (aligned_tokens > swa_win) ? (aligned_tokens - swa_win) : 0u;
                const uint32_t first_blk = first_tok / kernels::kKvBlockSize;
                uint32_t desired_start   = first_blk;
                if (min_swa_prefix_tokens > 0u && min_swa_prefix_tokens < aligned_tokens) {
                    const uint32_t min_aligned =
                        (min_swa_prefix_tokens / kernels::kKvBlockSize) * kernels::kKvBlockSize;
                    const uint32_t prompt_first_tok = (min_aligned > swa_win) ? (min_aligned - swa_win) : 0u;
                    const uint32_t prompt_first_blk = prompt_first_tok / kernels::kKvBlockSize;
                    if (prompt_first_blk < desired_start &&
                        prompt_first_blk + ring >= total_seq_blocks &&
                        (n_full_blocks - prompt_first_blk) <= ring) {
                        bool span_live = true;
                        for (uint32_t b = prompt_first_blk; b < desired_start; ++b) {
                            if (sbt[b % ring] < 0) {
                                span_live = false;
                                break;
                            }
                        }
                        if (span_live) {
                            desired_start = prompt_first_blk;
                        }
                    }
                }
                // Include 1 extra preceding SWA block when still intact so exact-length replays
                // (which leave 1 trailing token for LM head) also enjoy 100% valid SWA tail!
                const uint32_t cand_start =
                    (desired_start > 0u &&
                     (desired_start - 1u) + ring >= total_seq_blocks &&
                     (n_full_blocks - (desired_start - 1u)) <= ring &&
                     sbt[(desired_start - 1u) % ring] >= 0)
                        ? (desired_start - 1u)
                        : desired_start;
                if (cand_start + ring >= total_seq_blocks && (n_full_blocks - cand_start) <= ring) {
                    bool all_valid = true;
                    swa_ids.clear();
                    swa_ids.reserve(n_full_blocks - cand_start);
                    for (uint32_t b = cand_start; b < n_full_blocks; ++b) {
                        const int32_t pb = sbt[b % ring];
                        if (pb < 0) {
                            all_valid = false;
                            break;
                        }
                        swa_ids.push_back(pb);
                    }
                    if (all_valid) {
                        swa_start_blk = cand_start;
                        if (has_full) {
                            full_ids.assign(fbt.begin(), fbt.begin() + static_cast<std::ptrdiff_t>(n_full_blocks));
                        }
                        resolved = true;
                    }
                }
            }
        }
    }

    // Source 2: RadixPrefixTree fallback (works even after free_seq or SWA ring advance on seq_id)
    if (!resolved) {
        auto match = prefix_tree_.match_prefix(tokens.subspan(0u, aligned_tokens), min_swa_prefix_tokens);
        if (match.matched_tokens == aligned_tokens && (!has_swa || match.swa_tail_valid)) {
            if (has_full) {
                full_ids = std::move(match.full_block_ids);
            }
            if (has_swa) {
                swa_start_blk = match.swa_start_logical_blk;
                swa_ids       = std::move(match.swa_block_ids);
            }
            resolved = true;
        }
    }

    if (!resolved) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "export_prefix_kv: requested prefix blocks are not resident in active sequence or radix tree");
    }

    kv::KvPrefixSnapshot snap{};
    snap.fingerprint           = kv_fingerprint_;
    snap.tokens.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(aligned_tokens));
    snap.swa_start_logical_blk = has_swa ? swa_start_blk : 0u;
    snap.num_full_blocks       = n_full_blocks;
    snap.num_swa_blocks        = has_swa ? static_cast<uint32_t>(swa_ids.size()) : 0u;
    snap.rank_payloads.resize(ranks_.size());

    struct StagedCopy {
        size_t pinned_off = 0u;
        size_t blob_off   = 0u;
        size_t bytes      = 0u;
    };

    for (size_t r = 0u; r < ranks_.size(); ++r) {
        auto& rs = ranks_[r];
        auto  dg = runtime::HipDeviceGuard::make(rs.device_id);
        if (!dg.ok()) {
            return dg.status();
        }
        const uint64_t k_blk_b = kernels::kv_block_bytes(kv_cfg.k_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);
        const uint64_t v_blk_b = kernels::kv_block_bytes(kv_cfg.v_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);

        uint64_t rank_total_b = 0u;
        for (uint32_t l = 0u; l < rs.kv_pools.num_layers(); ++l) {
            const uint32_t nb = rs.kv_pools.layer(l).is_swa ? snap.num_swa_blocks : snap.num_full_blocks;
            rank_total_b += static_cast<uint64_t>(nb) * (k_blk_b + v_blk_b);
        }
        auto& blob = snap.rank_payloads[r];
        blob.resize(static_cast<size_t>(rank_total_b));

        const size_t pin_cap  = rs.kv_xfer_pinned_.size_bytes();
        auto*        pin_base = rs.kv_xfer_pinned_.host_as<uint8_t>();
        hipStream_t  stream   = tp_world_.stream(static_cast<uint32_t>(r)).native_handle();

        std::vector<StagedCopy> staged;
        staged.reserve(64u);
        size_t pin_used = 0u;

        auto flush_d2h = [&]() -> core::Status {
            if (staged.empty()) {
                return core::Status::Ok();
            }
            hipError_t serr = hipStreamSynchronize(stream);
            if (serr != hipSuccess) {
                return runtime::hip_error_status(serr, "MuseGlimmerRunner::kv_transfer: hipStreamSynchronize", rs.device_id);
            }
            for (const auto& sc : staged) {
                std::memcpy(blob.data() + sc.blob_off, pin_base + sc.pinned_off, sc.bytes);
            }
            staged.clear();
            pin_used = 0u;
            return core::Status::Ok();
        };

        auto enqueue_pool_d2h = [&](const void* pool_dev, uint64_t blk_bytes,
                                    std::span<const int32_t> blk_ids, size_t& blob_cursor) -> core::Status {
            const auto* dev_u8 = static_cast<const uint8_t*>(pool_dev);
            size_t      idx    = 0u;
            while (idx < blk_ids.size()) {
                // Coalesce contiguous physical blocks into one DMA burst bounded by pin_cap
                size_t run_end = idx + 1u;
                while (run_end < blk_ids.size() &&
                       blk_ids[run_end] == blk_ids[run_end - 1u] + 1 &&
                       static_cast<uint64_t>(run_end - idx + 1u) * blk_bytes <= pin_cap) {
                    ++run_end;
                }
                const size_t run_bytes = static_cast<size_t>(static_cast<uint64_t>(run_end - idx) * blk_bytes);
                if (pin_used + run_bytes > pin_cap) {
                    if (auto st = flush_d2h(); !st.ok()) {
                        return st;
                    }
                }
                const uint64_t dev_off = static_cast<uint64_t>(blk_ids[idx]) * blk_bytes;
                hipError_t     cerr    = hipMemcpyAsync(
                    pin_base + pin_used, dev_u8 + dev_off, run_bytes, hipMemcpyDeviceToHost, stream);
                if (cerr != hipSuccess) {
                    return runtime::hip_error_status(cerr, "MuseGlimmerRunner::export_prefix_kv: hipMemcpyAsync D2H", rs.device_id);
                }
                staged.push_back(StagedCopy{pin_used, blob_cursor, run_bytes});
                pin_used    += run_bytes;
                blob_cursor += run_bytes;
                idx          = run_end;
            }
            return core::Status::Ok();
        };

        size_t blob_cursor = 0u;
        for (uint32_t l = 0u; l < rs.kv_pools.num_layers(); ++l) {
            const auto& lp  = rs.kv_pools.layer(l);
            const auto  ids = lp.is_swa ? std::span<const int32_t>(swa_ids)
                                        : std::span<const int32_t>(full_ids);
            if (auto st = enqueue_pool_d2h(lp.k_pool_dev, k_blk_b, ids, blob_cursor); !st.ok()) {
                return st;
            }
            if (auto st = enqueue_pool_d2h(lp.v_pool_dev, v_blk_b, ids, blob_cursor); !st.ok()) {
                return st;
            }
        }
        if (auto st = flush_d2h(); !st.ok()) {
            return st;
        }
    }

    return snap;
#endif
}

core::Status MuseGlimmerRunner::import_prefix_kv(
    const kv::KvPrefixSnapshot& snap,
    bool pin_in_radix) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)snap;
    (void)pin_in_radix;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "MuseGlimmerRunner::import_prefix_kv requires VALINOR_ENABLE_HIP=ON");
#else
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "MuseGlimmerRunner not loaded");
    }
    if (auto st = snap.validate(); !st.ok()) {
        return st;
    }
    if (snap.fingerprint != kv_fingerprint_) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "import_prefix_kv: snapshot fingerprint does not match loaded runner");
    }

    const auto&    kv_cfg   = kv_manager_.config();
    const bool     has_full = kv_cfg.has_full_layers();
    const bool     has_swa  = kv_cfg.has_swa_layers();
    const uint32_t ring     = kv_cfg.swa_ring_blocks();

    if (has_swa && snap.num_swa_blocks > ring) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "import_prefix_kv: snapshot num_swa_blocks exceeds SWA ring capacity");
    }
    if (snap.rank_payloads.size() != ranks_.size()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "import_prefix_kv: rank_payloads count mismatch");
    }
    for (size_t r = 0u; r < ranks_.size(); ++r) {
        const auto&    rs      = ranks_[r];
        const uint64_t k_blk_b = kernels::kv_block_bytes(kv_cfg.k_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);
        const uint64_t v_blk_b = kernels::kv_block_bytes(kv_cfg.v_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);
        uint64_t       exp_b   = 0u;
        for (uint32_t l = 0u; l < rs.kv_pools.num_layers(); ++l) {
            const uint32_t nb = rs.kv_pools.layer(l).is_swa ? snap.num_swa_blocks : snap.num_full_blocks;
            exp_b += static_cast<uint64_t>(nb) * (k_blk_b + v_blk_b);
        }
        if (snap.rank_payloads[r].size() != exp_b) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "import_prefix_kv: rank payload byte length mismatch");
        }
    }

    // Fast path: already 100% resident in VRAM RadixPrefixTree with valid SWA tail!
    if (prefix_tree_.peek_prefix_match_tokens(snap.tokens) == snap.tokens.size()) {
        if (pin_in_radix) {
            (void)prefix_tree_.pin_prefix(snap.tokens);
        }
        return core::Status::Ok();
    }

    // Transactional physical block acquisition (zero leaks on OOM!)
    std::vector<int32_t> full_ids;
    std::vector<int32_t> swa_ids;
    auto release_temp_refs = [&]() {
        for (int32_t b : full_ids) {
            (void)kv_manager_.release_block(b);
        }
        for (int32_t b : swa_ids) {
            (void)kv_manager_.release_swa_block(b);
        }
    };

    bool reclaim_logged = false;
    auto acquire_with_reclaim = [&](bool is_swa) -> core::Result<int32_t> {
        auto blk = is_swa ? kv_manager_.acquire_swa_block() : kv_manager_.acquire_block();
        if (blk.ok() || blk.error_code() != core::ErrorCode::OutOfMemory) {
            return blk;
        }
        while (prefix_tree_.unpin_oldest_unreferenced_prefix()) {
            if (!reclaim_logged) {
                core::log_printf(
                    core::LogLevel::Warn,
                    "muse_glimmer",
                    "KV pool OOM in import_prefix_kv (%s, full=%u swa=%u); reclaiming unreferenced pinned VRAM prefix(es) "
                    "(remaining pinned_full=%u pinned_swa=%u)",
                    is_swa ? "SWA" : "Full",
                    snap.num_full_blocks,
                    snap.num_swa_blocks,
                    kv_manager_.pinned_full_blocks(),
                    kv_manager_.pinned_swa_blocks());
                reclaim_logged = true;
            }
            blk = is_swa ? kv_manager_.acquire_swa_block() : kv_manager_.acquire_block();
            if (blk.ok() || blk.error_code() != core::ErrorCode::OutOfMemory) {
                return blk;
            }
        }
        return blk;
    };

    if (has_full) {
        full_ids.reserve(snap.num_full_blocks);
        for (uint32_t i = 0u; i < snap.num_full_blocks; ++i) {
            auto blk = acquire_with_reclaim(/*is_swa=*/false);
            if (!blk.ok()) {
                release_temp_refs();
                return blk.status();
            }
            full_ids.push_back(blk.value());
        }
    }
    if (has_swa) {
        swa_ids.reserve(snap.num_swa_blocks);
        for (uint32_t i = 0u; i < snap.num_swa_blocks; ++i) {
            auto blk = acquire_with_reclaim(/*is_swa=*/true);
            if (!blk.ok()) {
                release_temp_refs();
                return blk.status();
            }
            swa_ids.push_back(blk.value());
        }
    }

    // Upload per-rank K+V pages via hipMemcpyAsync H2D using pre-allocated pinned staging (0 mid-loop hipMalloc!)
    for (size_t r = 0u; r < ranks_.size(); ++r) {
        auto& rs = ranks_[r];
        auto  dg = runtime::HipDeviceGuard::make(rs.device_id);
        if (!dg.ok()) {
            release_temp_refs();
            return dg.status();
        }
        const uint64_t k_blk_b  = kernels::kv_block_bytes(kv_cfg.k_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);
        const uint64_t v_blk_b  = kernels::kv_block_bytes(kv_cfg.v_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);
        const auto&    blob     = snap.rank_payloads[r];
        const size_t   pin_cap  = rs.kv_xfer_pinned_.size_bytes();
        auto*          pin_base = rs.kv_xfer_pinned_.host_as<uint8_t>();
        hipStream_t    stream   = tp_world_.stream(static_cast<uint32_t>(r)).native_handle();
        size_t         pin_used = 0u;

        auto flush_h2d = [&]() -> core::Status {
            if (pin_used == 0u) {
                return core::Status::Ok();
            }
            hipError_t serr = hipStreamSynchronize(stream);
            if (serr != hipSuccess) {
                return runtime::hip_error_status(serr, "MuseGlimmerRunner::kv_transfer: hipStreamSynchronize", rs.device_id);
            }
            pin_used = 0u;
            return core::Status::Ok();
        };

        auto enqueue_pool_h2d = [&](void* pool_dev, uint64_t blk_bytes,
                                    std::span<const int32_t> blk_ids, size_t& blob_cursor) -> core::Status {
            auto*  dev_u8 = static_cast<uint8_t*>(pool_dev);
            size_t idx    = 0u;
            while (idx < blk_ids.size()) {
                size_t run_end = idx + 1u;
                while (run_end < blk_ids.size() &&
                       blk_ids[run_end] == blk_ids[run_end - 1u] + 1 &&
                       static_cast<uint64_t>(run_end - idx + 1u) * blk_bytes <= pin_cap) {
                    ++run_end;
                }
                const size_t run_bytes = static_cast<size_t>(static_cast<uint64_t>(run_end - idx) * blk_bytes);
                if (pin_used + run_bytes > pin_cap) {
                    if (auto st = flush_h2d(); !st.ok()) {
                        return st;
                    }
                }
                std::memcpy(pin_base + pin_used, blob.data() + blob_cursor, run_bytes);
                const uint64_t dev_off = static_cast<uint64_t>(blk_ids[idx]) * blk_bytes;
                hipError_t     cerr    = hipMemcpyAsync(
                    dev_u8 + dev_off, pin_base + pin_used, run_bytes, hipMemcpyHostToDevice, stream);
                if (cerr != hipSuccess) {
                    return runtime::hip_error_status(cerr, "MuseGlimmerRunner::import_prefix_kv: hipMemcpyAsync H2D", rs.device_id);
                }
                pin_used    += run_bytes;
                blob_cursor += run_bytes;
                idx          = run_end;
            }
            return core::Status::Ok();
        };

        size_t blob_cursor = 0u;
        for (uint32_t l = 0u; l < rs.kv_pools.num_layers(); ++l) {
            const auto& lp  = rs.kv_pools.layer(l);
            const auto  ids = lp.is_swa ? std::span<const int32_t>(swa_ids)
                                        : std::span<const int32_t>(full_ids);
            if (auto st = enqueue_pool_h2d(lp.k_pool_dev, k_blk_b, ids, blob_cursor); !st.ok()) {
                release_temp_refs();
                return st;
            }
            if (auto st = enqueue_pool_h2d(lp.v_pool_dev, v_blk_b, ids, blob_cursor); !st.ok()) {
                release_temp_refs();
                return st;
            }
        }
        if (auto st = flush_h2d(); !st.ok()) {
            release_temp_refs();
            return st;
        }
    }

    // Build ring-indexed SWA table and register directly into RadixPrefixTree
    std::vector<int32_t> swa_bt;
    if (has_swa && ring > 0u) {
        swa_bt.assign(ring, -1);
        for (uint32_t i = 0u; i < snap.num_swa_blocks; ++i) {
            swa_bt[(snap.swa_start_logical_blk + i) % ring] = swa_ids[i];
        }
    }
    const std::vector<int32_t> full_arg = has_full ? full_ids : std::vector<int32_t>(snap.num_full_blocks, -1);
    core::Status ins_st = prefix_tree_.insert_prefix(snap.tokens, full_arg, swa_bt);

    // Release temporary active_refs: blocks attached to RadixPrefixTree stay cached;
    // any duplicate ancestor blocks return immediately to free lists!
    release_temp_refs();

    if (!ins_st.ok()) {
        return ins_st;
    }
    if (pin_in_radix) {
        (void)prefix_tree_.pin_prefix(snap.tokens);
    }
    return core::Status::Ok();
#endif
}

RunnerTelemetry MuseGlimmerRunner::telemetry() const noexcept {
    RunnerTelemetry t{};
    const auto kvs = kv_manager_.stats();
    const auto pts = prefix_tree_.stats();
    t.prefill_tokens_total       = prefill_tokens_total_;
    t.decode_steps_total         = decode_steps_total_;
    t.batched_decode_steps_total = batched_decode_steps_total_;
    t.prefix_reused_tokens_total = prefix_reused_total_;
    t.swa_blocks_recycled_total  = kvs.swa_recycled_blocks;
    t.hot_loop_violations        = runtime::HotLoopGuard::violation_count();
    t.spec_steps                 = spec_steps_;
    t.spec_accepted_tokens       = spec_accepted_tokens_;
    t.spec_drafted_tokens        = spec_drafted_tokens_;
    t.spec_accepted_draft_tokens = spec_accepted_draft_tokens_;
    t.spec_spine_accepts         = spec_spine_accepts_;
    t.spec_side_branch_accepts   = spec_side_branch_accepts_;
    t.kv_compact_launches        = kv_compact_launches_;
    t.kv_blocks_total            = kvs.total_full_blocks + kvs.total_swa_blocks;
    const uint64_t kv_free       = static_cast<uint64_t>(kvs.free_full_blocks) + kvs.free_swa_blocks;
    t.kv_blocks_used             = (t.kv_blocks_total >= kv_free) ? (t.kv_blocks_total - kv_free) : 0u;
    t.kv_blocks_reclaimable      = kv_manager_.reclaimable_full_blocks() + kv_manager_.reclaimable_swa_blocks();
    t.prompt_cache_entries       = static_cast<uint64_t>(pts.cached_nodes);
    t.prompt_cache_hits           = pts.matched_tokens_total;
    t.prompt_cache_evictions      = pts.evictions;
    t.host_embed_active           = host_embd_pinned_.valid();
    t.overflow_ffn_layer_count    = ranks_.empty() ? 0u : static_cast<uint32_t>(ranks_[0].overflow_ffn_meta.size());
    t.dense_staging_slots         = ranks_.empty() ? 0u : ranks_[0].staging_slots_;
    t.dense_stream_h2d_bytes      = dense_stream_h2d_bytes_;
    t.dense_stream_h2d_transfers  = dense_stream_h2d_transfers_;
    t.in_engine_h2d_ffn_transfers = dma_timed_ffn_transfers_;
    t.in_engine_h2d_ffn_bytes     = dma_timed_ffn_bytes_;
    t.in_engine_h2d_ffn_ms        = dma_timed_ffn_ms_;
    t.in_engine_h2d_ffn_gbps      = (dma_timed_ffn_ms_ > 0.0)
                                        ? (static_cast<double>(dma_timed_ffn_bytes_) / (dma_timed_ffn_ms_ * 1.0e6))
                                        : 0.0;
    t.in_engine_h2d_fc_transfers  = dma_timed_fc_transfers_;
    t.in_engine_h2d_fc_bytes      = dma_timed_fc_bytes_;
    t.in_engine_h2d_fc_ms         = dma_timed_fc_ms_;
    t.in_engine_h2d_fc_gbps       = (dma_timed_fc_ms_ > 0.0)
                                        ? (static_cast<double>(dma_timed_fc_bytes_) / (dma_timed_fc_ms_ * 1.0e6))
                                        : 0.0;
    t.in_engine_h2d_timed_transfers = dma_timed_ffn_transfers_ + dma_timed_fc_transfers_;
    t.in_engine_h2d_timed_bytes     = dma_timed_ffn_bytes_ + dma_timed_fc_bytes_;
    t.in_engine_h2d_timed_ms        = dma_timed_ffn_ms_ + dma_timed_fc_ms_;
    t.in_engine_h2d_transfer_gbps   = (t.in_engine_h2d_timed_ms > 0.0)
                                          ? (static_cast<double>(t.in_engine_h2d_timed_bytes) /
                                             (t.in_engine_h2d_timed_ms * 1.0e6))
                                          : 0.0;
    t.prefill_taps_skipped_chunks = prefill_taps_skipped_chunks_;
    t.ubatch_fit_invocations      = ubatch_fit_invocations_;
    t.last_prefill_nkv_bucket     = last_prefill_nkv_bucket_;
    t.last_prefill_fitted_ubatch  = last_prefill_fitted_ubatch_;
    t.spec_prefill_evict_cycles   = spec_prefill_evict_cycles_;
    if (elastic_kv_ctrl_.enabled()) {
        const auto es = elastic_kv_ctrl_.stats();
        t.elastic_kv_blocks_downquantized = es.blocks_downquantized;
        t.elastic_kv_bytes_saved          = es.bytes_saved_estimate;
        t.elastic_kv_pressure_events      = es.pressure_events;
        t.elastic_kv_active_far_blocks    = es.active_far_blocks;
    }
    t.tp_allreduce                = tp_world_.allreduce_stats();
    t.rank_vram.reserve(ranks_.size());
    for (const auto& rs : ranks_) {
        const auto gs = rs.graph_cache.stats();
        t.graph_hits            += gs.hits;
        t.graph_misses          += gs.misses;
        t.graph_captures        += gs.captures;
        t.graph_direct_launches += gs.direct_launches;
        t.rank_vram.push_back(rs.arena.telemetry());
    }
    return t;
}

const void* MuseGlimmerRunner::tap_buffer_dev(uint32_t rank, uint32_t tap_index) const noexcept {
    if (rank >= ranks_.size() || tap_index >= ranks_[rank].tap_bufs_f16.size()) {
        return nullptr;
    }
    return ranks_[rank].tap_bufs_f16[tap_index];
}

std::vector<const void*> MuseGlimmerRunner::tap_buffers_dev(uint32_t rank) const {
    std::vector<const void*> out;
    if (rank < ranks_.size()) {
        out.reserve(ranks_[rank].tap_bufs_f16.size());
        for (void* p : ranks_[rank].tap_bufs_f16) {
            out.push_back(p);
        }
    }
    return out;
}

std::vector<const void*> MuseGlimmerRunner::header_tap_buffers_dev(uint32_t rank) const {
    std::vector<const void*> out;
    if (rank < ranks_.size()) {
        out.reserve(ranks_[rank].header_tap_bufs_f16.size());
        for (void* p : ranks_[rank].header_tap_bufs_f16) {
            out.push_back(p);
        }
    }
    return out;
}

const kernels::WeightTensor& MuseGlimmerRunner::shared_lm_head(uint32_t rank) const noexcept {
    return ranks_.at(rank).lm_head.weights().W_lm_head;
}

const kernels::WeightTensor& MuseGlimmerRunner::shared_token_embd(uint32_t rank) const noexcept {
    return ranks_.at(rank).W_embd;
}

LoraTpShardPlan build_dense_lora_tp_shard_plan(
    std::span<const DenseRankShardGeometry> ranks,
    uint32_t head_dim) {
    LoraTpShardPlan plan{};
    plan.ranks.reserve(ranks.size());
    for (size_t r = 0u; r < ranks.size(); ++r) {
        const auto& g = ranks[r];
        LoraRankShardPlan rp{};
        rp.rank      = static_cast<uint32_t>(r);
        rp.device_id = g.device_id;

        const uint32_t q_start  = g.kv_assign.q_head_start * head_dim;
        const uint32_t q_local  = g.kv_assign.q_head_count * head_dim;
        const uint32_t kv_start = g.kv_assign.kv_head_start * head_dim;
        const uint32_t kv_local = g.kv_assign.kv_head_count * head_dim;
        const uint32_t f_start  = static_cast<uint32_t>(g.ffn_shard.start);
        const uint32_t f_local  = static_cast<uint32_t>(g.ffn_shard.count());
        const uint32_t v_start  = static_cast<uint32_t>(g.vocab_shard.start);
        const uint32_t v_local  = static_cast<uint32_t>(g.vocab_shard.count());

        rp.set_default(ProjectionKind::AttnQ,    LoraProjectionShard::make_col_parallel_contiguous(q_start, q_local));
        rp.set_default(ProjectionKind::AttnK,    LoraProjectionShard::make_col_parallel_contiguous(kv_start, kv_local));
        rp.set_default(ProjectionKind::AttnV,    LoraProjectionShard::make_col_parallel_contiguous(kv_start, kv_local));
        rp.set_default(ProjectionKind::AttnGate, LoraProjectionShard::make_col_parallel_contiguous(q_start, q_local));
        rp.set_default(ProjectionKind::AttnO,    LoraProjectionShard::make_row_parallel(q_start, q_local));
        rp.set_default(ProjectionKind::FfnGate,  LoraProjectionShard::make_col_parallel_contiguous(f_start, f_local));
        rp.set_default(ProjectionKind::FfnUp,    LoraProjectionShard::make_col_parallel_contiguous(f_start, f_local));
        rp.set_default(ProjectionKind::FfnDown,  LoraProjectionShard::make_row_parallel(f_start, f_local));
        rp.set_default(ProjectionKind::LmHead,   LoraProjectionShard::make_col_parallel_contiguous(v_start, v_local));
        plan.ranks.push_back(std::move(rp));
    }
    return plan;
}

LoraTpShardPlan MuseGlimmerRunner::build_lora_tp_shard_plan() const {
    if (!loaded_ || ranks_.empty()) {
        return LoraTpShardPlan{};
    }
    std::vector<DenseRankShardGeometry> geom;
    geom.reserve(ranks_.size());
    for (const auto& rs : ranks_) {
        geom.push_back(DenseRankShardGeometry{rs.device_id, rs.kv_assign, rs.ffn_shard, rs.vocab_shard});
    }
    return build_dense_lora_tp_shard_plan(geom, spec_.head_dim);
}

} // namespace valinor::engine::models

namespace valinor::engine {

std::unique_ptr<IModelRunner> make_muse_glimmer_runner() {
    return std::make_unique<models::MuseGlimmerRunner>();
}

} // namespace valinor::engine
