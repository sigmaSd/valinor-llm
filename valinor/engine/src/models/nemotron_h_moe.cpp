#include "valinor/engine/models/nemotron_h_moe.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/sha256.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/mamba2.hpp"
#include "valinor/engine/kernels/moe_kernels.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/runtime/tp_world.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
#include <hip/hip_runtime.h>
#endif

namespace valinor::engine::models {

namespace {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
constexpr uint64_t kAlign256 = 256ull;

inline uint64_t align_up_256(uint64_t v) noexcept {
    return (v + (kAlign256 - 1ull)) & ~(kAlign256 - 1ull);
}

inline size_t align_up_256_sz(size_t v) noexcept {
    return (v + 255u) & ~size_t{255u};
}

constexpr uint32_t kGraphTagDecode1    = 1u;
constexpr uint32_t kGraphTagVerify     = 2u;
constexpr uint32_t kGraphTagBatchDec   = 3u;
constexpr uint32_t kGraphTagTp2Decode1 = 4u;
constexpr uint32_t kGraphTagTp2Verify  = 5u;
constexpr uint32_t kGraphTagTp2BatchDec = 6u;

inline uint32_t n_kv_bucket_for_graph(uint32_t n_kv) noexcept {
    if (n_kv <= 256u) return 0u;
    if (n_kv <= 1024u) return 1u;
    if (n_kv <= 4096u) return 2u;
    if (n_kv <= 16384u) return 3u;
    if (n_kv <= 65536u) return 4u;
    return 5u;
}

inline uint32_t bucket_max_n_kv(uint32_t bucket, uint32_t max_ctx) noexcept {
    uint32_t v = max_ctx;
    switch (bucket) {
        case 0u: v = 256u; break;
        case 1u: v = 1024u; break;
        case 2u: v = 4096u; break;
        case 3u: v = 16384u; break;
        case 4u: v = 65536u; break;
        default: v = max_ctx; break;
    }
    return std::min(v, std::max<uint32_t>(16u, max_ctx));
}

inline uint32_t fa2_splits_for_bucket(
    uint32_t T,
    uint32_t n_kv_hint,
    uint32_t n_head_q_local,
    uint32_t head_dim,
    uint32_t wgp_count) noexcept {
    return kernels::select_paged_attention_splits(T, n_head_q_local, head_dim, n_kv_hint, 0u, wgp_count);
}

inline uint64_t tensor_total_elems(const core::GgufTensorInfo& t) noexcept {
    uint64_t total = 1ull;
    for (uint32_t d = 0u; d < t.n_dims; ++d) {
        total *= t.dims[d];
    }
    return total;
}

inline uint32_t tensor_dim_or(const core::GgufTensorInfo& t, uint32_t idx, uint32_t fallback = 1u) noexcept {
    return (idx < t.n_dims) ? static_cast<uint32_t>(t.dims[idx]) : fallback;
}

std::string make_layer_name(uint32_t layer_idx, std::string_view suffix) {
    return "blk." + std::to_string(layer_idx) + "." + std::string(suffix);
}

core::Status read_gguf_tensor_raw(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    const core::GgufTensorInfo& info,
    std::vector<uint8_t>& out) {
    if (info.shard_index >= gguf.shards.size()) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "NemotronHMoeRunner: shard_index out of range for " + info.name);
    }
    auto res = io.read_range(
        gguf.shards[info.shard_index].path,
        info.file_offset,
        static_cast<size_t>(info.byte_size));
    if (!res.ok()) {
        return res.status();
    }
    out = std::move(res.value());
    if (out.size() < info.byte_size) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "NemotronHMoeRunner: short read on tensor " + info.name);
    }
    return core::Status::Ok();
}

core::Status read_gguf_tensor_f32(
    const core::GgufShardedModel& gguf,
    const core::IFileSystem& io,
    const core::GgufTensorInfo& info,
    std::vector<float>& out,
    std::vector<uint8_t>& scratch_raw) {
    if (auto st = read_gguf_tensor_raw(gguf, io, info, scratch_raw); !st.ok()) {
        return st;
    }
    const uint64_t n = tensor_total_elems(info);
    out.resize(static_cast<size_t>(n));
    if (info.quant_type == core::GgufQuantType::F32) {
        std::memcpy(out.data(), scratch_raw.data(), static_cast<size_t>(n) * sizeof(float));
        return core::Status::Ok();
    }
    if (info.quant_type == core::GgufQuantType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(scratch_raw.data());
        for (uint64_t i = 0u; i < n; ++i) {
            out[static_cast<size_t>(i)] = kernels::f16_to_f32(src[i]);
        }
        return core::Status::Ok();
    }
    if (info.quant_type == core::GgufQuantType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(scratch_raw.data());
        for (uint64_t i = 0u; i < n; ++i) {
            out[static_cast<size_t>(i)] = kernels::bf16_to_f32(src[i]);
        }
        return core::Status::Ok();
    }
    const kernels::QuantId qid = kernels::quant_id_from_gguf(info.quant_type);
    if (!kernels::is_valid_quant_id(qid)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "NemotronHMoeRunner: unsupported float tensor quant on " + info.name);
    }
    const uint32_t cols = tensor_dim_or(info, 0u, 1u);
    const uint64_t rows = (cols > 0u) ? (n / cols) : 0u;
    const uint32_t bs   = kernels::gguf_quant_block_size(qid);
    const uint32_t bb   = kernels::gguf_quant_block_bytes(qid);
    if (bs == 0u || (cols % bs) != 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "NemotronHMoeRunner: invalid quant dims on " + info.name);
    }
    const size_t row_bytes = static_cast<size_t>(cols / bs) * bb;
    for (uint64_t r = 0u; r < rows; ++r) {
        auto st = kernels::dequantize_gguf_row_f32(
            qid,
            std::span<const uint8_t>(scratch_raw.data() + static_cast<size_t>(r) * row_bytes, row_bytes),
            cols,
            std::span<float>(out.data() + static_cast<size_t>(r) * cols, cols));
        if (!st.ok()) {
            return st;
        }
    }
    return core::Status::Ok();
}

// Resolves effective quantized type when column-slicing [col_start, col_start + col_count) of a matrix.
// If col_start and col_count are aligned to quant block_size, lossless direct raw block slicing is used;
// otherwise falls back cleanly to BF16 dequantized slice.
kernels::QuantId effective_col_slice_quant(
    kernels::QuantId src_quant,
    uint32_t col_start,
    uint32_t col_count) noexcept {
    const uint32_t bs = kernels::gguf_quant_block_size(src_quant);
    if (bs > 0u && (col_start % bs) == 0u && (col_count % bs) == 0u) {
        return src_quant;
    }
    return kernels::quant_id_from_gguf(core::GgufQuantType::BF16);
}

core::Status extract_col_slice_raw(
    std::span<const uint8_t> src_raw,
    uint32_t rows,
    uint32_t total_cols,
    uint32_t col_start,
    uint32_t col_count,
    kernels::QuantId src_quant,
    kernels::QuantId& out_quant,
    std::vector<uint8_t>& out_raw) {
    out_quant = effective_col_slice_quant(src_quant, col_start, col_count);
    const uint32_t bs = kernels::gguf_quant_block_size(src_quant);
    const uint32_t bb = kernels::gguf_quant_block_bytes(src_quant);
    if (bs == 0u || (total_cols % bs) != 0u) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "extract_col_slice_raw: invalid total_cols");
    }
    const size_t src_row_b = static_cast<size_t>(total_cols / bs) * bb;
    if (src_raw.size() < static_cast<size_t>(rows) * src_row_b) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "extract_col_slice_raw: truncated source buffer");
    }
    if (out_quant == src_quant) {
        const size_t off_b     = static_cast<size_t>(col_start / bs) * bb;
        const size_t dst_row_b = static_cast<size_t>(col_count / bs) * bb;
        out_raw.resize(static_cast<size_t>(rows) * dst_row_b);
        for (uint32_t r = 0u; r < rows; ++r) {
            std::memcpy(
                out_raw.data() + static_cast<size_t>(r) * dst_row_b,
                src_raw.data() + static_cast<size_t>(r) * src_row_b + off_b,
                dst_row_b);
        }
        return core::Status::Ok();
    }
    // Unaligned column slice fallback -> dequantize to BF16
    out_raw.resize(static_cast<size_t>(rows) * static_cast<size_t>(col_count) * sizeof(uint16_t));
    auto* dst_bf16 = reinterpret_cast<uint16_t*>(out_raw.data());
    std::vector<float> row_f32(total_cols);
    for (uint32_t r = 0u; r < rows; ++r) {
        auto st = kernels::dequantize_gguf_row_f32(
            src_quant,
            src_raw.subspan(static_cast<size_t>(r) * src_row_b, src_row_b),
            total_cols,
            row_f32);
        if (!st.ok()) {
            return st;
        }
        uint16_t* dst_row = dst_bf16 + static_cast<size_t>(r) * col_count;
        for (uint32_t c = 0u; c < col_count; ++c) {
            dst_row[c] = kernels::f32_to_bf16(row_f32[col_start + c]);
        }
    }
    return core::Status::Ok();
}

// Parses optional sibling moe-cache-ranking*.bin ("STRP" v2 header + (layer u16, expert u16, hits u32) entries)
// and returns (moe_layer_idx, expert_idx) sorted from hottest to coldest.
// Gracefully ignores non-matching ranking files (e.g. different layer/expert count) and falls back
// to layer-balanced round-robin prioritization so every MoE layer receives an equal share of VRAM.
std::vector<std::pair<uint32_t, uint32_t>> build_moe_expert_priority_order(
    const std::filesystem::path& model_path,
    const std::filesystem::path& explicit_ranking_path,
    uint32_t n_moe_layers,
    uint32_t n_experts) {
    std::vector<std::pair<uint32_t, uint32_t>> order;
    if (n_moe_layers == 0u || n_experts == 0u) {
        return order;
    }

    std::vector<std::filesystem::path> candidates;
    if (!explicit_ranking_path.empty()) {
        candidates.push_back(explicit_ranking_path);
    } else if (!model_path.empty() && model_path.has_parent_path()) {
        const auto dir = model_path.parent_path();
        candidates.push_back(dir / "moe-cache-ranking-cascade3.bin");
        candidates.push_back(dir / "moe-cache-ranking.bin");
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (ec) break;
            if (!entry.is_regular_file()) continue;
            const std::string fn = entry.path().filename().string();
            if (fn.rfind("moe-cache-ranking", 0u) == 0u && fn.size() >= 4u &&
                fn.compare(fn.size() - 4u, 4u, ".bin") == 0) {
                if (std::find(candidates.begin(), candidates.end(), entry.path()) == candidates.end()) {
                    candidates.push_back(entry.path());
                }
            }
        }
    }

    core::RealFileSystem fs;
    for (const auto& cand : candidates) {
        if (!fs.is_regular_file(cand)) {
            continue;
        }
        auto raw_res = fs.read_all(cand);
        if (!raw_res.ok() || raw_res.value().size() < 24u) {
            continue;
        }
        const auto& bytes = raw_res.value();
        if (std::memcmp(bytes.data(), "STRP", 4u) != 0) {
            continue;
        }
        auto rd32 = [&](size_t off) -> uint32_t {
            uint32_t v = 0u;
            std::memcpy(&v, bytes.data() + off, sizeof(uint32_t));
            return v;
        };
        const uint32_t ver       = rd32(4u);
        const uint32_t f_layers  = rd32(8u);
        const uint32_t f_experts = rd32(12u);
        const uint32_t n_entries = rd32(16u);
        if (ver != 2u || f_layers != n_moe_layers || f_experts != n_experts) {
            continue;
        }
        if (24ull + static_cast<uint64_t>(n_entries) * 8ull > bytes.size()) {
            continue;
        }
        struct Entry {
            uint32_t layer;
            uint32_t expert;
            uint32_t hits;
        };
        std::vector<Entry> ranked;
        ranked.reserve(n_entries);
        std::vector<uint8_t> seen(static_cast<size_t>(n_moe_layers) * n_experts, 0u);
        for (uint32_t i = 0u; i < n_entries; ++i) {
            const size_t off = 24u + static_cast<size_t>(i) * 8u;
            uint16_t l_u16 = 0u;
            uint16_t e_u16 = 0u;
            uint32_t hits  = 0u;
            std::memcpy(&l_u16, bytes.data() + off + 0u, 2u);
            std::memcpy(&e_u16, bytes.data() + off + 2u, 2u);
            std::memcpy(&hits,  bytes.data() + off + 4u, 4u);
            if (l_u16 < n_moe_layers && e_u16 < n_experts) {
                const size_t flat = static_cast<size_t>(l_u16) * n_experts + e_u16;
                if (!seen[flat]) {
                    seen[flat] = 1u;
                    ranked.push_back({l_u16, e_u16, hits});
                }
            }
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const Entry& a, const Entry& b) {
            return a.hits > b.hits;
        });
        order.reserve(static_cast<size_t>(n_moe_layers) * n_experts);
        for (const auto& e : ranked) {
            order.emplace_back(e.layer, e.expert);
        }
        for (uint32_t e = 0u; e < n_experts; ++e) {
            for (uint32_t m = 0u; m < n_moe_layers; ++m) {
                if (!seen[static_cast<size_t>(m) * n_experts + e]) {
                    order.emplace_back(m, e);
                }
            }
        }
        return order;
    }

    // Default: layer-balanced round-robin so every MoE layer receives an equal share of VRAM.
    order.reserve(static_cast<size_t>(n_moe_layers) * n_experts);
    for (uint32_t e = 0u; e < n_experts; ++e) {
        for (uint32_t m = 0u; m < n_moe_layers; ++m) {
            order.emplace_back(m, e);
        }
    }
    return order;
}

core::Status upload_bytes_to_device(
    int device_id,
    void* dst_dev,
    const void* src_host,
    size_t bytes) {
    if (bytes == 0u) {
        return core::Status::Ok();
    }
    auto dg = runtime::HipDeviceGuard::make(device_id);
    if (!dg.ok()) {
        return dg.status();
    }
    const hipError_t err = hipMemcpy(dst_dev, src_host, bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "NemotronHMoeRunner: hipMemcpy H2D", device_id);
    }
    return core::Status::Ok();
}
#endif

} // namespace

NemotronHMoeRunner::~NemotronHMoeRunner() {
    kv_mgr_.set_full_block_evict_callback(nullptr);
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (loaded_ && !ranks_.empty() && ranks_[0].dynamic_moe_cache_active) {
        const auto st = ranks_[0].dynamic_moe_cache.stats();
        if (st.total_lookups > 0u) {
            const std::string ctx =
                "hit_rate_pct=" + std::to_string(st.hit_rate_pct) +
                " vram_hits=" + std::to_string(st.vram_hits) +
                " host_misses=" + std::to_string(st.host_misses) +
                " promotions=" + std::to_string(st.promotions_total) +
                " steps=" + std::to_string(st.steps_recorded) +
                " vram_slots=" + std::to_string(st.total_vram_slots) +
                " host_experts=" + std::to_string(st.total_host_experts);
            (void)core::log_diag_info(
                "engine", "nemotron_h_moe", "DynamicExpertCache session summary", ctx,
                "No action required; telemetry for adaptive VRAM expert cache hit rate.");
        }
    }
#endif
    if (loaded_) {
        (void)tp_world_.synchronize_all();
    }
    recurrent_prefix_cache_.clear();
    recurrent_blob_freelist_.clear();
    ranks_.clear();
}

void NemotronHMoeRunner::clear_pending_taps() noexcept {
    pending_prefill_tap_tokens_     = 0u;
    pending_prefill_tap_seq_id_     = 0u;
    pending_header_tap_count_       = 0u;
    pending_header_tap_seq_id_      = 0u;
    pending_drafter_restore_        = (drafter_ != nullptr && drafter_->is_evicted());
    pending_prefill_taps_in_pinned_ = false;
}

void NemotronHMoeRunner::update_dynamic_expert_caches_async(uint32_t n_tokens) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (n_tokens == 0u || n_moe_layers_ == 0u) {
        return;
    }
    const size_t n_ids = static_cast<size_t>(n_tokens) * expert_used_count_;
    std::vector<std::span<const int32_t>> layer_spans(n_moe_layers_);
    std::vector<core::ExpertSwapOp>       swaps;
    std::vector<uint8_t>                  dirty_layer(n_moe_layers_, 0u);

    for (uint32_t r = 0u; r < ranks_.size(); ++r) {
        auto& rs = ranks_[r];
        if (!rs.dynamic_moe_cache_active || n_tokens > rs.router_mirror_max_t ||
            !rs.router_ids_mirror_pinned_.valid()) {
            continue;
        }
        auto dg = runtime::HipDeviceGuard::make(rs.device_id);
        if (!dg.ok()) {
            continue;
        }
        auto& strm = tp_world_.stream(r);
        const auto* mirror_host   = rs.router_ids_mirror_pinned_.host_as<int32_t>();
        const size_t layer_stride = static_cast<size_t>(rs.router_mirror_max_t) * expert_used_count_;
        for (uint32_t m = 0u; m < n_moe_layers_; ++m) {
            layer_spans[m] = std::span<const int32_t>(
                mirror_host + static_cast<size_t>(m) * layer_stride, n_ids);
        }
        rs.dynamic_moe_cache.record_step_and_plan(layer_spans, swaps);
        if (swaps.empty()) {
            continue;
        }
        std::fill(dirty_layer.begin(), dirty_layer.end(), 0u);
        for (const auto& sw : swaps) {
            const uint32_t m = sw.layer_idx;
            if (m >= n_moe_layers_ || sw.vram_slot >= rs.moe_vram_slot_up_dev[m].size() ||
                sw.promote_expert >= n_experts_ || sw.evict_expert >= n_experts_) {
                continue;
            }
            void* vram_up       = rs.moe_vram_slot_up_dev[m][sw.vram_slot];
            void* vram_dn       = rs.moe_vram_slot_dn_dev[m][sw.vram_slot];
            const void* src_up  = rs.moe_host_up_host[m][sw.promote_expert];
            const void* src_dn  = rs.moe_host_dn_host[m][sw.promote_expert];
            const void* ev_up_d = rs.moe_host_up_dev[m][sw.evict_expert];
            const void* ev_dn_d = rs.moe_host_dn_dev[m][sw.evict_expert];
            if (!vram_up || !vram_dn || !src_up || !src_dn || !ev_up_d || !ev_dn_d) {
                continue;
            }
            const uint32_t l_idx = moe_layer_indices_[m];
            auto& tbl            = rs.layers[l_idx].moe_table;
            const size_t up_b    = static_cast<size_t>(rs.moe_up_expert_bytes[m]);
            const size_t dn_b    = static_cast<size_t>(rs.moe_dn_expert_bytes[m]);
            (void)hipMemcpyAsync(vram_up, src_up, up_b, hipMemcpyHostToDevice, strm.native_handle());
            (void)hipMemcpyAsync(vram_dn, src_dn, dn_b, hipMemcpyHostToDevice, strm.native_handle());
            (void)tbl.set_expert_ptrs_host(sw.evict_expert, ev_up_d, ev_dn_d, /*in_host=*/true);
            (void)tbl.set_expert_ptrs_host(sw.promote_expert, vram_up, vram_dn, /*in_host=*/false);
            dirty_layer[m] = 1u;
        }
        const size_t ptr_stage_layer_b = static_cast<size_t>(2u) * n_experts_ * sizeof(const void*);
        uint8_t* ptr_stage_base = rs.moe_ptr_stage_pinned_.valid()
            ? rs.moe_ptr_stage_pinned_.host_as<uint8_t>()
            : nullptr;
        for (uint32_t m = 0u; m < n_moe_layers_; ++m) {
            if (dirty_layer[m] != 0u) {
                const uint32_t l_idx = moe_layer_indices_[m];
                void* stage_ptr      = (ptr_stage_base != nullptr)
                    ? static_cast<void*>(ptr_stage_base + static_cast<size_t>(m) * ptr_stage_layer_b)
                    : nullptr;
                (void)rs.layers[l_idx].moe_table.sync_pointer_table_async(strm, stage_ptr);
            }
        }
    }
#else
    (void)n_tokens;
#endif
}

core::Status NemotronHMoeRunner::load(const EngineLoadConfig& cfg) {
    if (auto st = cfg.elastic_kv.validate(); !st.ok()) {
        return st;
    }
    if (cfg.elastic_kv.enabled && cfg.elastic_kv.mode == kv::ElasticKvMode::InPlace) {
        (void)core::log_diag_error(
            "engine",
            "elastic-kv",
            "ElasticKvMode::InPlace is not supported by NemotronHMoeRunner",
            "mode=in_place near_k=" + std::string(kernels::kv_dtype_name(cfg.kv_k_dtype)) +
                " near_v=" + std::string(kernels::kv_dtype_name(cfg.kv_v_dtype)),
            "Use ElasticKvMode::DualTierPool (default for --elastic-kv).");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "NemotronHMoeRunner::load: ElasticKvMode::InPlace is not supported; use ElasticKvMode::DualTierPool");
    }
    if (cfg.elastic_kv.enabled &&
        (cfg.elastic_kv.near_k_dtype != cfg.kv_k_dtype || cfg.elastic_kv.near_v_dtype != cfg.kv_v_dtype)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "NemotronHMoeRunner::load: elastic_kv near K/V dtypes must match kv_k_dtype/kv_v_dtype");
    }
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)cfg;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "NemotronHMoeRunner::load requires VALINOR_ENABLE_HIP=ON");
#else
    if (cfg.model_path.empty()) {
        (void)core::log_diag_error(
            "engine", "nemotron_h_moe", "Empty model_path in NemotronHMoeRunner::load",
            "model_path=<empty>", "Pass a valid nemotron_h_moe GGUF path via -m.");
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner: empty model_path");
    }

    core::RealFileSystem io;
    core::GgufReadOptions ropts{};
    ropts.skip_large_arrays      = true;
    ropts.large_array_threshold  = 1024u;
    ropts.validate_tensor_bounds = true;

    auto gguf_res = core::read_gguf_sharded(cfg.model_path, ropts, &io);
    if (!gguf_res.ok()) {
        (void)core::log_diag_error(
            "engine", "nemotron_h_moe", "Failed reading GGUF sharded model",
            "path=" + cfg.model_path.string() + " error=" + gguf_res.status().to_string(),
            "Verify the model GGUF path and integrity.");
        return gguf_res.status();
    }
    const auto& gguf = gguf_res.value();
    const auto  sum  = core::summarize_gguf_model(gguf);

    if (sum.architecture != "nemotron_h_moe") {
        (void)core::log_diag_error(
            "engine", "nemotron_h_moe", "Architecture mismatch in NemotronHMoeRunner::load",
            "expected=nemotron_h_moe actual=" + sum.architecture,
            "Dispatch through ModelRegistry::create_for_gguf.");
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "NemotronHMoeRunner: expected general.architecture == 'nemotron_h_moe', got '" + sum.architecture + "'");
    }
    if (sum.has_dropped_legacy_quants()) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "NemotronHMoeRunner: model contains dropped legacy quants unsupported by Valinor Native");
    }

    const uint32_t n_layers = sum.block_count;
    const uint32_t H        = sum.embedding_length;
    const uint32_t V        = sum.vocab_size;
    if (n_layers == 0u || H == 0u || V == 0u) {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "NemotronHMoeRunner: GGUF missing required block_count/embedding_length/vocab_size");
    }

    // 1. Classify every layer from GGUF tensors (Mamba2 / Moe / Attention).
    layer_metas_.clear();
    layer_metas_.resize(n_layers);
    moe_layer_indices_.clear();
    n_mamba_layers_ = 0u;
    n_moe_layers_   = 0u;
    n_attn_layers_  = 0u;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        if (gguf.find_tensor(make_layer_name(l, "ssm_in.weight")) != nullptr) {
            layer_metas_[l] = {LayerKind::Mamba2, n_mamba_layers_++};
        } else if (gguf.find_tensor(make_layer_name(l, "ffn_gate_inp.weight")) != nullptr ||
                   gguf.find_tensor(make_layer_name(l, "ffn_up_exps.weight")) != nullptr) {
            layer_metas_[l] = {LayerKind::Moe, n_moe_layers_++};
            moe_layer_indices_.push_back(l);
        } else if (gguf.find_tensor(make_layer_name(l, "attn_q.weight")) != nullptr) {
            layer_metas_[l] = {LayerKind::Attention, n_attn_layers_++};
        } else {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "NemotronHMoeRunner: unable to classify blk." + std::to_string(l) + " sublayer");
        }
    }

    // 2. Populate ModelSpec, Mamba-2 global config, and MoE config.
    load_cfg_                = cfg;
    max_parallel_slots_      = std::clamp<uint32_t>(cfg.max_parallel_slots, 1u, runtime::kMaxParallelSlots);
    max_lm_t_                = std::max<uint32_t>(DraftTree::kMaxNodes, max_parallel_slots_);
    max_batch_               = std::max<uint32_t>(max_lm_t_, cfg.max_prefill_chunk);
    // Mamba-2 SSD streams in 4-chunk (256-tok) slabs with zero extra weight reads (-130 MiB scratch),
    // while MoE keeps full 2048-tok single-slab batching so every expert (incl. host-overflow!)
    // is read ONCE per 2048-tok prefill chunk with maximum WMMA M_e saturation!
    mamba_slab_chunks_       = (max_batch_ <= 2048u) ? 4u : kernels::kMamba2DefaultSlabChunks;
    moe_slab_tokens_         = std::min<uint32_t>(max_batch_, 2048u);
    graphs_enabled_          = cfg.enable_graphs;
    tp_q8_prefill_threshold_ = cfg.tp_q8_prefill_threshold;

    spec_                    = ModelSpec{};
    spec_.architecture       = sum.architecture;
    spec_.model_name         = sum.model_name.empty() ? cfg.model_path.stem().string() : sum.model_name;
    spec_.n_layers           = n_layers;
    spec_.hidden_size        = H;
    spec_.ffn_size           = sum.expert_feed_forward_length ? sum.expert_feed_forward_length : sum.feed_forward_length;
    spec_.n_head_q           = sum.head_count ? sum.head_count : 32u;
    spec_.n_head_kv          = sum.head_count_kv ? sum.head_count_kv : 2u;
    spec_.head_dim           = sum.key_length ? sum.key_length : 128u;
    spec_.rope_dim           = 0u; // Cascade-3 / Nemotron-H attention layers are NoPE!
    spec_.vocab_size         = V;
    spec_.max_ctx            = std::max<uint32_t>(64u, cfg.max_ctx);
    spec_.swa_window         = 0u;
    spec_.sliding_window_pattern.assign(n_attn_layers_, false);
    spec_.rms_eps            = (sum.rms_norm_eps > 0.0) ? static_cast<float>(sum.rms_norm_eps) : 1e-5f;
    spec_.rope_freq_base     = (sum.rope_freq_base > 0.0) ? static_cast<float>(sum.rope_freq_base) : 10000.0f;
    spec_.rope_freq_base_swa = spec_.rope_freq_base;
    spec_.logit_scale        = (sum.logit_scale > 0.0) ? static_cast<float>(sum.logit_scale) : 1.0f;
    spec_.final_logit_softcap = static_cast<float>(sum.final_logit_softcap);

    auto find_token_id_by_suffix = [&](std::string_view suffix) -> std::optional<int32_t> {
        if (gguf.shards.empty()) return std::nullopt;
        for (const auto& [k, v] : gguf.shards[0].kv) {
            if (k.size() >= suffix.size() &&
                k.compare(k.size() - suffix.size(), suffix.size(), suffix) == 0) {
                if (auto iv = v.as_int(); iv.has_value()) {
                    return static_cast<int32_t>(*iv);
                }
            }
        }
        return std::nullopt;
    };
    if (auto bos = find_token_id_by_suffix(".bos_token_id"); bos.has_value()) {
        spec_.bos_token_id = *bos;
    }
    if (auto eos = find_token_id_by_suffix(".eos_token_id"); eos.has_value()) {
        spec_.eos_token_id = *eos;
    }

    // Mamba-2 global config
    global_mamba_cfg_                  = kernels::Mamba2Config{};
    global_mamba_cfg_.d_model          = H;
    global_mamba_cfg_.n_heads          = sum.ssm_time_step_rank ? sum.ssm_time_step_rank : 64u;
    const uint32_t d_inner_g           = sum.ssm_inner_size ? sum.ssm_inner_size : 4096u;
    global_mamba_cfg_.head_dim         = (global_mamba_cfg_.n_heads > 0u) ? (d_inner_g / global_mamba_cfg_.n_heads) : 64u;
    global_mamba_cfg_.d_state          = sum.ssm_state_size ? sum.ssm_state_size : 128u;
    global_mamba_cfg_.n_groups         = sum.ssm_group_count ? sum.ssm_group_count : 8u;
    global_mamba_cfg_.d_conv           = (sum.ssm_conv_kernel >= 2u) ? sum.ssm_conv_kernel : 4u;
    global_mamba_cfg_.rms_eps          = spec_.rms_eps;
    global_mamba_cfg_.norm_before_gate = false;
    if (n_mamba_layers_ > 0u) {
        if (auto st = global_mamba_cfg_.validate(); !st.ok()) {
            return st;
        }
    }

    // MoE global config
    n_experts_            = sum.expert_count ? sum.expert_count : 128u;
    expert_used_count_    = sum.expert_used_count ? sum.expert_used_count : 6u;
    expert_ffn_           = sum.expert_feed_forward_length ? sum.expert_feed_forward_length : sum.feed_forward_length;
    shared_ffn_           = sum.expert_shared_feed_forward_length;
    expert_weights_norm_  = sum.expert_weights_norm;
    expert_weights_scale_ = (sum.expert_weights_scale > 0.0) ? static_cast<float>(sum.expert_weights_scale) : 1.0f;

    // Infer expert_ffn / shared_ffn from first MoE layer tensors if metadata omitted them
    if (n_moe_layers_ > 0u) {
        for (uint32_t l = 0u; l < n_layers; ++l) {
            if (layer_metas_[l].kind != LayerKind::Moe) continue;
            if (const auto* t_up = gguf.find_tensor(make_layer_name(l, "ffn_up_exps.weight"))) {
                if (expert_ffn_ == 0u) expert_ffn_ = tensor_dim_or(*t_up, 1u, 0u);
                if (n_experts_ == 0u)  n_experts_  = tensor_dim_or(*t_up, 2u, 0u);
            }
            if (const auto* t_sh = gguf.find_tensor(make_layer_name(l, "ffn_up_shexp.weight"))) {
                if (shared_ffn_ == 0u) shared_ffn_ = tensor_dim_or(*t_sh, 1u, 0u);
            }
            break;
        }
    }

    // 3. Initialize TpWorld & Sharding Geometries
    auto tw_res = runtime::TpWorld::create(cfg.world);
    if (!tw_res.ok()) {
        return tw_res.status();
    }
    tp_world_ = std::move(tw_res.value());
    const uint32_t ws = tp_world_.world_size();
    tp_p2p_active_ = (ws == 2u) && tp_world_.p2p_available();

    auto kv_map_res = runtime::compute_kv_head_mapping(spec_.n_head_q, spec_.n_head_kv, ws);
    if (!kv_map_res.ok()) {
        return kv_map_res.status();
    }
    const auto& kv_map = kv_map_res.value();

    std::vector<blocks::Mamba2TpShard> mamba_shards(ws);
    if (n_mamba_layers_ > 0u) {
        auto ms_res = blocks::compute_mamba2_tp_shards(global_mamba_cfg_, ws);
        if (!ms_res.ok()) {
            return ms_res.status();
        }
        mamba_shards = std::move(ms_res.value());
    }

    // Vocab sharding across TP ranks
    std::vector<double> shard_weights = cfg.world.shard_weights();
    if (shard_weights.size() != ws) {
        shard_weights.assign(ws, 1.0 / static_cast<double>(ws));
    }
    auto vocab_shards_res = runtime::compute_calibrated_shards(V, 32u, shard_weights);
    if (!vocab_shards_res.ok()) {
        return vocab_shards_res.status();
    }
    const auto& vocab_shards = vocab_shards_res.value();

    // Per-MoE-layer TP sharding (may vary if a layer has different quant block size)
    std::vector<std::vector<blocks::MoeTpShard>> moe_layer_shards(n_moe_layers_);
    std::vector<kernels::QuantId> moe_up_quants(n_moe_layers_, kernels::QuantId::Unknown);
    std::vector<kernels::QuantId> moe_dn_quants(n_moe_layers_, kernels::QuantId::Unknown);
    std::vector<kernels::QuantId> moe_sh_up_quants(n_moe_layers_, kernels::QuantId::Unknown);
    std::vector<kernels::QuantId> moe_sh_dn_quants(n_moe_layers_, kernels::QuantId::Unknown);
    std::vector<bool>             moe_has_shexp(n_moe_layers_, false);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        if (layer_metas_[l].kind != LayerKind::Moe) continue;
        const uint32_t m = layer_metas_[l].sub_index;
        const auto* t_up = gguf.find_tensor(make_layer_name(l, "ffn_up_exps.weight"));
        const auto* t_dn = gguf.find_tensor(make_layer_name(l, "ffn_down_exps.weight"));
        if (t_up == nullptr || t_dn == nullptr) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "NemotronHMoeRunner: missing ffn_{up,down}_exps.weight on layer " + std::to_string(l));
        }
        moe_up_quants[m] = kernels::quant_id_from_gguf(t_up->quant_type);
        moe_dn_quants[m] = kernels::quant_id_from_gguf(t_dn->quant_type);
        const auto* t_sh_up = gguf.find_tensor(make_layer_name(l, "ffn_up_shexp.weight"));
        const auto* t_sh_dn = gguf.find_tensor(make_layer_name(l, "ffn_down_shexp.weight"));
        if (t_sh_up != nullptr && t_sh_dn != nullptr && shared_ffn_ > 0u) {
            moe_has_shexp[m]    = true;
            moe_sh_up_quants[m] = kernels::quant_id_from_gguf(t_sh_up->quant_type);
            moe_sh_dn_quants[m] = kernels::quant_id_from_gguf(t_sh_dn->quant_type);
        }
        const uint32_t col_align = blocks::compute_moe_min_col_align(
            moe_up_quants[m], moe_dn_quants[m], moe_sh_up_quants[m], moe_sh_dn_quants[m]);
        auto ms_res = blocks::compute_moe_tp_shards(
            expert_ffn_, moe_has_shexp[m] ? shared_ffn_ : 0u, ws, col_align);
        if (!ms_res.ok()) {
            return ms_res.status();
        }
        moe_layer_shards[m] = std::move(ms_res.value());
    }

    // 4. Tap layer map & shared mailboxes
    kernels::set_gfx12_native_wmma_enabled(cfg.gfx12_native_wmma);
    kernels::set_gfx12_tiled_act_enabled(cfg.gfx12_tiled_act && cfg.gfx12_native_wmma);

    tap_layer_to_slot_.clear();
    for (uint32_t i = 0u; i < static_cast<uint32_t>(cfg.tap_layers.size()); ++i) {
        if (cfg.tap_layers[i] < n_layers) {
            tap_layer_to_slot_[cfg.tap_layers[i]] = i;
        }
    }
    const uint32_t n_taps = static_cast<uint32_t>(tap_layer_to_slot_.size());
    max_tap_tokens_ = cfg.spec_skip_prefill_taps
                          ? std::max<uint32_t>(max_lm_t_, std::min<uint32_t>(max_batch_, 512u))
                          : std::max<uint32_t>(max_lm_t_, max_batch_);

    auto mb_res = runtime::CoherentMailboxBuffer::create();
    if (!mb_res.ok()) return mb_res.status();
    mailbox_ = std::move(mb_res.value());

    auto bmb_res = runtime::BatchDecodeMailboxBuffer::create();
    if (!bmb_res.ok()) return bmb_res.status();
    batch_mailbox_ = std::move(bmb_res.value());

    // 5. Token embedding tensor & output tensor lookup
    const auto* t_embd = gguf.find_tensor("token_embd.weight");
    const auto* t_out  = gguf.find_tensor("output.weight");
    if (t_embd == nullptr) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "NemotronHMoeRunner: missing token_embd.weight");
    }
    if (t_out == nullptr) {
        t_out = t_embd; // Tied embeddings fallback
    }
    const kernels::QuantId embd_q = kernels::quant_id_from_gguf(t_embd->quant_type);
    const kernels::QuantId out_q  = kernels::quant_id_from_gguf(t_out->quant_type);
    const uint64_t embd_repacked_bytes = kernels::repacked_matrix_bytes(embd_q, V, H);

    // Optional shared GPU-mapped pinned host embedding buffer
    if (cfg.host_embed) {
        auto pin_res = runtime::HipPinnedBuffer::allocate(
            static_cast<size_t>(align_up_256(embd_repacked_bytes)),
            runtime::kDefaultPinnedMallocFlags);
        if (!pin_res.ok()) {
            return pin_res.status();
        }
        host_embd_pinned_ = std::move(pin_res.value());
        std::vector<uint8_t> raw_emb;
        if (auto st = read_gguf_tensor_raw(gguf, io, *t_embd, raw_emb); !st.ok()) {
            return st;
        }
        if (auto st = kernels::repack_gguf_rows_to_tile32x256(
                embd_q, raw_emb, 0u, V, H,
                std::span<uint8_t>(host_embd_pinned_.host_as<uint8_t>(), static_cast<size_t>(embd_repacked_bytes)));
            !st.ok()) {
            return st;
        }
    }

    // 6. Plan MoE expert VRAM vs pinned-host residency per rank (honoring moe_vram_expert_budget_bytes + ranking)
    const auto expert_priority = build_moe_expert_priority_order(
        cfg.model_path, cfg.moe_ranking_path, n_moe_layers_, n_experts_);

    // Build global PagedKvManager for attention layers ONLY
    const uint32_t max_full_blks_per_seq =
        (spec_.max_ctx + kernels::kKvBlockSize - 1u) / kernels::kKvBlockSize + 4u;
    const uint32_t total_full_blocks =
        (max_parallel_slots_ == 1u)
            ? (max_full_blks_per_seq + 32u)
            : std::max<uint32_t>(max_full_blks_per_seq + 32u, max_parallel_slots_ * 16u + 32u);

    kv::PagedKvConfig kv_global_cfg{};
    kv_global_cfg.n_layers          = std::max<uint32_t>(1u, n_attn_layers_);
    kv_global_cfg.n_head_kv         = spec_.n_head_kv;
    kv_global_cfg.head_dim          = spec_.head_dim;
    kv_global_cfg.k_dtype           = cfg.kv_k_dtype;
    kv_global_cfg.v_dtype           = cfg.kv_v_dtype;
    kv_global_cfg.block_size        = kernels::kKvBlockSize;
    kv_global_cfg.total_full_blocks = total_full_blocks;
    kv_global_cfg.total_swa_blocks  = 0u;
    kv_global_cfg.swa_window        = 0u;
    kv_global_cfg.layer_is_swa.assign(kv_global_cfg.n_layers, false);
    kv_global_cfg.layer_backing.assign(kv_global_cfg.n_layers, cfg.kv_backing);
    if (cfg.elastic_kv.enabled && n_attn_layers_ > 0u) {
        const auto eplan = kv::plan_elastic_kv_pool_blocks(
            cfg.elastic_kv, kv_global_cfg.total_full_blocks, spec_.max_ctx, max_parallel_slots_);
        kv_global_cfg.total_full_blocks     = eplan.near_full_blocks;
        kv_global_cfg.total_far_full_blocks = eplan.far_full_blocks;
        kv_global_cfg.far_k_dtype           = cfg.elastic_kv.far_k_dtype;
        kv_global_cfg.far_v_dtype           = cfg.elastic_kv.far_v_dtype;
    }

    auto kvm_res = kv::PagedKvManager::create(kv_global_cfg);
    if (!kvm_res.ok()) {
        return kvm_res.status();
    }
    kv_mgr_ = std::move(kvm_res.value());
    if (cfg.elastic_kv.enabled && n_attn_layers_ > 0u) {
        auto ect_res = kv::ElasticKvController::create(
            cfg.elastic_kv,
            kv_global_cfg.total_full_blocks,
            n_attn_layers_,
            spec_.n_head_kv,
            spec_.head_dim);
        if (!ect_res.ok()) {
            return ect_res.status();
        }
        elastic_kv_ctrl_ = std::move(ect_res.value());
    } else {
        elastic_kv_ctrl_ = kv::ElasticKvController{};
    }
    prefix_tree_.attach_kv_manager(&kv_mgr_);
    if (elastic_kv_ctrl_.enabled()) {
        kv_mgr_.set_full_block_evict_callback([this](int32_t bid) {
            prefix_tree_.on_block_evicted(bid);
            elastic_kv_ctrl_.on_near_block_reset(bid);
        });
    }

    // 7. Per-rank exact zone sizing, VramArena creation, weight repacking, and scratch binding
    ranks_.clear();
    ranks_.resize(ws);
    std::set<kernels::QuantId> used_quants;
    used_quants.insert(embd_q);
    used_quants.insert(out_q);

    // Per-rank expert placement plan: [rank][moe_layer][expert] = 0 (VRAM) or 1 (host pinned)
    std::vector<std::vector<std::vector<uint8_t>>> rank_exp_in_host(
        ws, std::vector<std::vector<uint8_t>>(n_moe_layers_, std::vector<uint8_t>(n_experts_, 0u)));
    std::vector<std::vector<uint8_t>> rank_layer_is_dynamic(
        ws, std::vector<uint8_t>(n_moe_layers_, 0u));
    std::vector<uint64_t> rank_host_moe_bytes(ws, 0ull);
    std::vector<uint64_t> rank_vram_moe_bytes(ws, 0ull);

    for (uint32_t r = 0u; r < ws; ++r) {
        auto& rs      = ranks_[r];
        rs.rank       = r;
        rs.device_id  = tp_world_.config().ranks[r].device_id;
        rs.kv_assign  = kv_map.ranks[r];
        rs.mamba_shard = mamba_shards[r];
        rs.vocab_shard = vocab_shards[r];
        rs.layers.resize(n_layers);

        // Compute per-expert compact-tail repacked bytes on rank r and assign VRAM vs pinned host
        std::vector<uint64_t> exp_pair_bytes(n_moe_layers_, 0ull);
        rs.moe_up_expert_bytes.assign(n_moe_layers_, 0ull);
        rs.moe_dn_expert_bytes.assign(n_moe_layers_, 0ull);
        for (uint32_t m = 0u; m < n_moe_layers_; ++m) {
            const auto& ms = moe_layer_shards[m][r];
            const kernels::QuantId dn_eff_q = effective_col_slice_quant(
                moe_dn_quants[m], ms.expert_ffn_offset, ms.expert_ffn_local);
            const uint64_t up_b = align_up_256(
                kernels::repacked_compact_matrix_bytes(moe_up_quants[m], ms.expert_ffn_local, H));
            const uint64_t dn_b = align_up_256(
                kernels::repacked_compact_matrix_bytes(dn_eff_q, H, ms.expert_ffn_local));
            rs.moe_up_expert_bytes[m] = up_b;
            rs.moe_dn_expert_bytes[m] = dn_b;
            exp_pair_bytes[m] = up_b + dn_b;
            used_quants.insert(moe_up_quants[m]);
            used_quants.insert(dn_eff_q);
            if (moe_has_shexp[m]) {
                used_quants.insert(moe_sh_up_quants[m]);
                used_quants.insert(effective_col_slice_quant(
                    moe_sh_dn_quants[m], ms.shared_ffn_offset, ms.shared_ffn_local));
            }
        }

        // UINT64_MAX => unlimited ALL-VRAM; 0 => 0 VRAM experts (100% pinned host RAM); >0 => per-rank cap (CAT3-R5-H2)
        const uint64_t budget_r = cfg.moe_vram_expert_budget_bytes;
        std::vector<uint32_t>              layer_vram_slots;
        std::vector<std::vector<uint32_t>> initial_vram_experts;
        if (auto pst = core::DynamicExpertCache::plan_initial_placement(
                n_moe_layers_, n_experts_, exp_pair_bytes, budget_r, expert_priority,
                layer_vram_slots, initial_vram_experts); !pst.ok()) {
            return pst;
        }
        uint64_t vram_acc = 0ull;
        uint64_t host_acc = 0ull;
        rs.moe_vram_experts = 0u;
        rs.moe_host_experts = 0u;
        for (uint32_t m = 0u; m < n_moe_layers_; ++m) {
            std::fill(rank_exp_in_host[r][m].begin(), rank_exp_in_host[r][m].end(), 1u);
            for (uint32_t e : initial_vram_experts[m]) {
                if (e < n_experts_) {
                    rank_exp_in_host[r][m][e] = 0u;
                }
            }
            const uint32_t vc = layer_vram_slots[m];
            const uint32_t hc = n_experts_ - vc;
            rs.moe_vram_experts += vc;
            rs.moe_host_experts += hc;
            vram_acc += static_cast<uint64_t>(vc) * exp_pair_bytes[m];
            host_acc += static_cast<uint64_t>(hc) * exp_pair_bytes[m];
        }
        rank_vram_moe_bytes[r] = vram_acc;
        rank_host_moe_bytes[r] = host_acc;

        // Compute dynamic-cache full-shadow pinned backing bytes for partially-resident layers
        uint64_t dyn_shadow_bytes = 0ull;
        bool any_partial_layer    = false;
        for (uint32_t m = 0u; m < n_moe_layers_; ++m) {
            const uint32_t vc = layer_vram_slots[m];
            if (vc > 0u && vc < n_experts_) {
                any_partial_layer = true;
                rank_layer_is_dynamic[r][m] = 1u;
                dyn_shadow_bytes += exp_pair_bytes[m] * static_cast<uint64_t>(n_experts_);
            } else if (vc == 0u) {
                dyn_shadow_bytes += exp_pair_bytes[m] * static_cast<uint64_t>(n_experts_);
            }
        }

        // Calculate exact StaticWeights bytes for rank r
        uint64_t static_b = 0ull;
        if (!cfg.host_embed) {
            static_b += align_up_256(embd_repacked_bytes);
        }
        static_b += align_up_256(static_cast<uint64_t>(H) * sizeof(float)); // output_norm
        static_b += align_up_256(kernels::repacked_matrix_bytes(
            out_q, static_cast<uint32_t>(rs.vocab_shard.count()), H));      // lm_head

        for (uint32_t l = 0u; l < n_layers; ++l) {
            static_b += align_up_256(static_cast<uint64_t>(H) * sizeof(float)); // pre_norm
            const auto kind = layer_metas_[l].kind;
            if (kind == LayerKind::Mamba2) {
                const auto* t_in  = gguf.find_tensor(make_layer_name(l, "ssm_in.weight"));
                const auto* t_out_m = gguf.find_tensor(make_layer_name(l, "ssm_out.weight"));
                if (t_in == nullptr || t_out_m == nullptr) {
                    return core::Status::Error(
                        core::ErrorCode::CorruptFormat,
                        "NemotronHMoeRunner: missing ssm_in/ssm_out on layer " + std::to_string(l));
                }
                const kernels::QuantId in_q  = kernels::quant_id_from_gguf(t_in->quant_type);
                const kernels::QuantId out_mq = effective_col_slice_quant(
                    kernels::quant_id_from_gguf(t_out_m->quant_type),
                    rs.mamba_shard.d_inner_start, rs.mamba_shard.d_inner_local);
                used_quants.insert(in_q);
                used_quants.insert(out_mq);
                static_b += align_up_256(kernels::repacked_matrix_bytes(in_q, rs.mamba_shard.proj_dim_local, H));
                static_b += align_up_256(kernels::repacked_matrix_bytes(out_mq, H, rs.mamba_shard.d_inner_local));
                static_b += align_up_256(static_cast<uint64_t>(rs.mamba_shard.conv_dim_local) * global_mamba_cfg_.d_conv * sizeof(float));
                static_b += align_up_256(static_cast<uint64_t>(rs.mamba_shard.conv_dim_local) * sizeof(float));
                static_b += align_up_256(static_cast<uint64_t>(rs.mamba_shard.n_heads_local) * sizeof(float)) * 3ull; // A, D, dt_bias
                static_b += align_up_256(static_cast<uint64_t>(rs.mamba_shard.d_inner_local) * sizeof(float));
            } else if (kind == LayerKind::Moe) {
                const uint32_t m = layer_metas_[l].sub_index;
                const auto& ms   = moe_layer_shards[m][r];
                static_b += align_up_256(static_cast<uint64_t>(n_experts_) * H * sizeof(float)); // router_w
                static_b += align_up_256(static_cast<uint64_t>(n_experts_) * sizeof(float));     // router_bias
                static_b += align_up_256(blocks::MoeExpertPointerTable::required_arena_bytes(n_experts_));
                if (moe_has_shexp[m]) {
                    const kernels::QuantId sh_dn_q = effective_col_slice_quant(
                        moe_sh_dn_quants[m], ms.shared_ffn_offset, ms.shared_ffn_local);
                    static_b += align_up_256(kernels::repacked_matrix_bytes(moe_sh_up_quants[m], ms.shared_ffn_local, H));
                    static_b += align_up_256(kernels::repacked_matrix_bytes(sh_dn_q, H, ms.shared_ffn_local));
                }
            } else {
                const auto* t_q = gguf.find_tensor(make_layer_name(l, "attn_q.weight"));
                const auto* t_k = gguf.find_tensor(make_layer_name(l, "attn_k.weight"));
                const auto* t_v = gguf.find_tensor(make_layer_name(l, "attn_v.weight"));
                const auto* t_o = gguf.find_tensor(make_layer_name(l, "attn_output.weight"));
                if (t_q == nullptr || t_k == nullptr || t_v == nullptr || t_o == nullptr) {
                    return core::Status::Error(
                        core::ErrorCode::CorruptFormat,
                        "NemotronHMoeRunner: missing attn_{q,k,v,output}.weight on layer " + std::to_string(l));
                }
                const uint32_t q_dim  = rs.kv_assign.q_head_count * spec_.head_dim;
                const uint32_t kv_dim = rs.kv_assign.kv_head_count * spec_.head_dim;
                const kernels::QuantId qq = kernels::quant_id_from_gguf(t_q->quant_type);
                const kernels::QuantId kq = kernels::quant_id_from_gguf(t_k->quant_type);
                const kernels::QuantId vq = kernels::quant_id_from_gguf(t_v->quant_type);
                const kernels::QuantId oq = effective_col_slice_quant(
                    kernels::quant_id_from_gguf(t_o->quant_type),
                    rs.kv_assign.q_head_start * spec_.head_dim, q_dim);
                used_quants.insert(qq);
                used_quants.insert(kq);
                used_quants.insert(vq);
                used_quants.insert(oq);
                static_b += align_up_256(kernels::repacked_matrix_bytes(qq, q_dim, H));
                static_b += align_up_256(kernels::repacked_matrix_bytes(kq, kv_dim, H));
                static_b += align_up_256(kernels::repacked_matrix_bytes(vq, kv_dim, H));
                static_b += align_up_256(kernels::repacked_matrix_bytes(oq, H, q_dim));
                if (gguf.find_tensor(make_layer_name(l, "attn_q_norm.weight")) != nullptr) {
                    static_b += align_up_256(static_cast<uint64_t>(spec_.head_dim) * sizeof(float));
                }
                if (gguf.find_tensor(make_layer_name(l, "attn_k_norm.weight")) != nullptr) {
                    static_b += align_up_256(static_cast<uint64_t>(spec_.head_dim) * sizeof(float));
                }
            }
        }
        static_b += vram_acc + 65536ull;

        // Calculate exact StateAndKv bytes (ONLY n_attn_layers KV + RecurrentStatePool!)
        kv::PagedKvConfig kv_rank_cfg = kv_global_cfg;
        kv_rank_cfg.n_head_kv         = std::max<uint32_t>(1u, rs.kv_assign.kv_head_count);
        const uint64_t kv_table_b =
            align_up_256(static_cast<uint64_t>(max_full_blks_per_seq) * sizeof(int32_t)) +
            align_up_256(static_cast<uint64_t>(max_batch_) * sizeof(int32_t)) +
            ((max_parallel_slots_ > 1u)
                 ? align_up_256(static_cast<uint64_t>(max_parallel_slots_) * max_full_blks_per_seq * sizeof(int32_t))
                 : 0ull) +
            65536ull;
        const uint64_t kv_vram_b =
            (n_attn_layers_ > 0u ? kv_rank_cfg.total_vram_pool_bytes() : 0ull) + kv_table_b;

        blocks::RecurrentStatePoolConfig rec_cfg{};
        uint64_t rec_vram_b = 0ull;
        if (n_mamba_layers_ > 0u) {
            rec_cfg.mamba                   = rs.mamba_shard.local_config(global_mamba_cfg_);
            rec_cfg.n_layers                = n_mamba_layers_;
            rec_cfg.max_seqs                = max_parallel_slots_;
            rec_cfg.max_checkpoints_per_seq = 2u;
            rec_cfg.max_spec_nodes          = kernels::kMamba2MaxSpecNodes;
            rec_cfg.enable_spec_tail        = true;
            auto rlay = blocks::compute_recurrent_state_pool_layout(rec_cfg);
            if (!rlay.ok()) {
                return rlay.status();
            }
            rec_vram_b = align_up_256(rlay.value().total_vram_bytes);
        }
        const uint64_t state_kv_b = kv_vram_b + rec_vram_b + 65536ull;

        // Calculate exact ActivationScratch bytes (aliased sublayer work slab = max(attn, mamba, moe))
        const uint32_t T_max    = max_batch_;
        const uint32_t q_dim    = rs.kv_assign.q_head_count * spec_.head_dim;
        const uint32_t kv_dim   = rs.kv_assign.kv_head_count * spec_.head_dim;
        const uint32_t v_local  = static_cast<uint32_t>(rs.vocab_shard.count());
        const uint32_t bm_words = (V + 31u) / 32u;
        rs.bitmask_words        = bm_words;

        rs.device_wgp_count = kernels::query_paged_attention_device_wgp_count(rs.device_id);

        // 1) Attention work slab requirement (matches AttentionBlock::required_gemm_scratch_bytes incl. gfx12 FP8 act!)
        size_t attn_work_b = 0u;
        if (n_attn_layers_ > 0u) {
            const size_t q_b   = align_up_256_sz(static_cast<size_t>(T_max) * q_dim * sizeof(uint16_t));
            const size_t k_b   = align_up_256_sz(static_cast<size_t>(T_max) * kv_dim * sizeof(uint16_t));
            const size_t v_b   = align_up_256_sz(static_cast<size_t>(T_max) * kv_dim * sizeof(uint16_t));
            const size_t ao_b  = align_up_256_sz(static_cast<size_t>(T_max) * q_dim * sizeof(uint16_t));
            const uint32_t qkv_rows[3] = {q_dim, kv_dim, kv_dim};
            const size_t gm_b  = align_up_256_sz(std::max({
                kernels::gemm_required_scratch_bytes(q_dim, H, T_max, 4u),
                kernels::gemm_required_scratch_bytes(H, q_dim, T_max, 4u),
                kernels::gemm_multi_required_scratch_bytes(std::span<const uint32_t>(qkv_rows, 3u), H, T_max, 4u),
                kernels::gfx12_act_fp8_required_bytes(T_max, H),
                kernels::gfx12_act_fp8_required_bytes(T_max, q_dim),
            }));
            size_t fa2_s_raw = std::max({
                kernels::paged_attention_required_scratch_bytes(
                    1u, rs.kv_assign.q_head_count, spec_.head_dim, spec_.max_ctx, 0u, rs.device_wgp_count),
                kernels::paged_attention_required_scratch_bytes(
                    8u, rs.kv_assign.q_head_count, spec_.head_dim, spec_.max_ctx, 0u, rs.device_wgp_count),
                kernels::paged_attention_required_scratch_bytes(
                    max_lm_t_, rs.kv_assign.q_head_count, spec_.head_dim, spec_.max_ctx, 0u, rs.device_wgp_count),
                kernels::paged_attention_batched_required_scratch_bytes(
                    max_parallel_slots_, rs.kv_assign.q_head_count, spec_.head_dim, spec_.max_ctx),
            });
            if (elastic_kv_ctrl_.enabled()) {
                for (uint32_t t_chk = 1u; t_chk <= max_lm_t_; ++t_chk) {
                    if (t_chk <= 16u) {
                        fa2_s_raw = std::max(
                            fa2_s_raw,
                            kv::elastic_kv_attention_required_scratch_bytes(
                                t_chk, rs.kv_assign.q_head_count, spec_.head_dim, spec_.max_ctx, 0u));
                    }
                    fa2_s_raw = std::max(
                        fa2_s_raw,
                        kv::elastic_kv_attention_batched_required_scratch_bytes(
                            t_chk, rs.kv_assign.q_head_count, spec_.head_dim, spec_.max_ctx, 0u));
                }
            }
            const size_t fa2_s = align_up_256_sz(fa2_s_raw);
            attn_work_b = q_b + k_b + v_b + ao_b + gm_b + fa2_s + 4096u;
        }

        // 2) Mamba-2 work slab requirement (matches RecurrentBlock::required_scratch_bytes incl. gfx12 FP8 act!)
        size_t mamba_work_b = 0u;
        if (n_mamba_layers_ > 0u) {
            const auto lcfg_m = rs.mamba_shard.local_config(global_mamba_cfg_);
            const size_t proj_b  = align_up_256_sz(static_cast<size_t>(T_max) * lcfg_m.proj_dim() * sizeof(uint16_t));
            const size_t yn_b    = align_up_256_sz(static_cast<size_t>(T_max) * lcfg_m.d_inner() * sizeof(uint16_t));
            const uint32_t in_rows[1] = {lcfg_m.proj_dim()};
            const size_t m_gm_b  = align_up_256_sz(std::max({
                kernels::gemm_required_scratch_bytes(lcfg_m.proj_dim(), H, T_max, 4u),
                kernels::gemm_multi_required_scratch_bytes(std::span<const uint32_t>(in_rows, 1u), H, T_max, 4u),
                kernels::gemm_required_scratch_bytes(H, lcfg_m.d_inner(), T_max, 4u),
                kernels::gfx12_act_fp8_required_bytes(T_max, H),
                kernels::gfx12_act_fp8_required_bytes(T_max, lcfg_m.d_inner()),
            }));
            const size_t m_op_b  = align_up_256_sz(std::max(
                kernels::mamba2_required_scratch_bytes(lcfg_m, T_max, mamba_slab_chunks_),
                kernels::mamba2_batched_required_scratch_bytes(lcfg_m, max_parallel_slots_)));
            mamba_work_b = proj_b + yn_b + m_gm_b + m_op_b + 4096u;
        }

        // 3) MoE work slab requirement
        size_t moe_work_b = 0u;
        for (uint32_t m = 0u; m < n_moe_layers_; ++m) {
            const auto& ms = moe_layer_shards[m][r];
            blocks::MoeBlockConfig mc{};
            mc.layer_idx         = m;
            mc.rank              = r;
            mc.hidden_size       = H;
            mc.expert_ffn_local  = ms.expert_ffn_local;
            mc.shared_ffn_local  = moe_has_shexp[m] ? ms.shared_ffn_local : 0u;
            mc.n_experts         = n_experts_;
            mc.top_k             = expert_used_count_;
            mc.expert_up_quant   = moe_up_quants[m];
            mc.expert_down_quant = effective_col_slice_quant(
                moe_dn_quants[m], ms.expert_ffn_offset, ms.expert_ffn_local);
            mc.max_slab_tokens   = moe_slab_tokens_;
            blocks::MoeBlock dummy(mc, {});
            moe_work_b = std::max(moe_work_b, align_up_256_sz(dummy.required_scratch_bytes(T_max, 4u)));
        }
        rs.sublayer_work_bytes = std::max({attn_work_b, mamba_work_b, moe_work_b, size_t{65536u}});

        const size_t lm_gm_b = align_up_256_sz(
            std::max<size_t>(256u, kernels::gemm_required_scratch_bytes(v_local, H, max_lm_t_, 4u)));
        const size_t vtopk_sb = align_up_256_sz(
            std::max<size_t>(4096u, kernels::vtopk_local_required_scratch_bytes(max_lm_t_, v_local)));
        rs.lm_gemm_scratch_b = lm_gm_b;
        rs.vtopk_scratch_b   = vtopk_sb;

        uint64_t scratch_b = 0ull;
        scratch_b += align_up_256(static_cast<uint64_t>(T_max) * H * sizeof(float));    // residual_f32
        scratch_b += align_up_256(static_cast<uint64_t>(T_max) * H * sizeof(uint16_t)); // h_norm_f16
        scratch_b += align_up_256(static_cast<uint64_t>(T_max) * H * sizeof(float));    // sublayer_f32
        if (ws >= 2u) {
            const uint64_t q8_elems = static_cast<uint64_t>(T_max) * H;
            scratch_b += align_up_256(q8_elems + ((q8_elems + 31ull) / 32ull) * sizeof(uint16_t) + 256ull);
        }
        scratch_b += align_up_256(rs.sublayer_work_bytes);
        scratch_b += align_up_256(static_cast<uint64_t>(max_lm_t_) * v_local * sizeof(float)); // logits_f32
        scratch_b += align_up_256(lm_gm_b);
        scratch_b += align_up_256(vtopk_sb);
        if (cfg.gfx12_native_wmma) {
            const uint64_t T_fp8 = (T_max >= 128u) ? ((static_cast<uint64_t>(T_max) + 127ull) & ~127ull) : T_max;
            scratch_b += align_up_256(T_fp8 * H);
            scratch_b += align_up_256(static_cast<uint64_t>(T_max) * sizeof(float));
        }
        if (n_taps > 0u) {
            scratch_b += static_cast<uint64_t>(n_taps) *
                         align_up_256(static_cast<uint64_t>(max_tap_tokens_) * H * sizeof(uint16_t));
            scratch_b += static_cast<uint64_t>(n_taps) *
                         align_up_256(static_cast<uint64_t>(max_lm_t_) * H * sizeof(uint16_t));
        }
        // Per-step dynamic metadata & VTopK buffers
        scratch_b += align_up_256(static_cast<uint64_t>(T_max) * sizeof(int32_t)) * 2ull; // active_tokens + positions
        scratch_b += align_up_256(static_cast<uint64_t>(DraftTree::kMaxNodes) * sizeof(int32_t)) * 2ull; // parents + acc_slots
        scratch_b += align_up_256(static_cast<uint64_t>(DraftTree::kMaxNodes) * sizeof(float));          // draft_probs
        scratch_b += align_up_256(static_cast<uint64_t>(DraftTree::kMaxNodes) * sizeof(uint32_t));       // tree_mask
        scratch_b += align_up_256(static_cast<uint64_t>(max_lm_t_) * bm_words * sizeof(uint32_t));       // grammar_mask
        scratch_b += align_up_256(static_cast<uint64_t>(rs.max_history_tokens) * max_parallel_slots_ * sizeof(int32_t));
        scratch_b += align_up_256(static_cast<uint64_t>(std::max<uint32_t>(1u, n_attn_layers_)) * sizeof(kernels::KvCompactLayerDesc));
        scratch_b += align_up_256(static_cast<uint64_t>(max_parallel_slots_) * sizeof(runtime::BatchSlotSampleMeta));
        const uint32_t elastic_pairs_cap = elastic_kv_ctrl_.enabled()
                                               ? std::max<uint32_t>(1u, kv_global_cfg.total_full_blocks)
                                               : 0u;
        const uint64_t elastic_pairs_b   = elastic_kv_ctrl_.enabled()
                                               ? align_up_256(static_cast<uint64_t>(elastic_pairs_cap) *
                                                              sizeof(kv::ElasticBlockPair))
                                               : 0ull;
        if (elastic_pairs_b > 0ull) {
            scratch_b += elastic_pairs_b;
        }
        scratch_b += align_up_256(static_cast<uint64_t>(max_lm_t_) * sizeof(kernels::VTopKRow));
        if (r == 0u) {
            scratch_b += align_up_256(static_cast<uint64_t>(max_lm_t_) * sizeof(kernels::VTopKRow));
            scratch_b += align_up_256(static_cast<uint64_t>(ws) * sizeof(const kernels::VTopKRow*));
        }
        scratch_b += 65536ull;

        const uint64_t dyn_b = align_up_256(
            std::max<uint64_t>(2ull << 20u, cfg.dynamic_pool_bytes) +
            ((r == 0u) ? cfg.rank0_dynamic_pool_extra_bytes : 0ull));

        runtime::VramBudgetRequest breq{};
        breq.static_weights_bytes     = static_b;
        breq.state_and_kv_bytes       = state_kv_b;
        breq.activation_scratch_bytes = scratch_b;
        breq.min_dynamic_pool_bytes   = dyn_b;
        breq.vram_reserve_bytes       = 65536ull;
        breq.total_vram_bytes         = static_b + state_kv_b + scratch_b + dyn_b + 131072ull;
        auto plan_res = runtime::VramZonePlanner::plan(breq);
        if (!plan_res.ok()) {
            return plan_res.status();
        }
        auto arena_res = runtime::VramArena::create(rs.device_id, plan_res.value());
        if (!arena_res.ok()) {
            (void)core::log_diag_error(
                "engine", "nemotron_h_moe", "Failed creating VramArena for rank",
                "rank=" + std::to_string(r) + " device=" + std::to_string(rs.device_id) +
                    " total_mib=" + std::to_string(breq.total_vram_bytes >> 20u) +
                    " error=" + arena_res.status().to_string(),
                "Reduce --ctx-size or enable Autopilot expert overflow budget.");
            return arena_res.status();
        }
        rs.arena = std::move(arena_res.value());

        // Allocate pinned host MoE overflow buffer (+ optional full-shadow backing for DynamicExpertCache)
        if (host_acc > 0ull) {
            bool dyn_ok = false;
            if (any_partial_layer && dyn_shadow_bytes > host_acc) {
                auto hm_dyn = runtime::HipPinnedBuffer::allocate(
                    static_cast<size_t>(align_up_256(dyn_shadow_bytes)),
                    runtime::kDefaultPinnedMallocFlags);
                if (hm_dyn.ok()) {
                    const uint32_t mirror_t = std::max<uint32_t>(DraftTree::kMaxNodes, max_parallel_slots_);
                    const size_t mirror_b =
                        static_cast<size_t>(n_moe_layers_) * mirror_t * expert_used_count_ * sizeof(int32_t);
                    auto mir_res = runtime::HipPinnedBuffer::allocate(
                        align_up_256_sz(mirror_b), runtime::kCoherentPinnedMallocFlags);
                    if (mir_res.ok()) {
                        rs.host_moe_pinned_          = std::move(hm_dyn.value());
                        rs.router_ids_mirror_pinned_ = std::move(mir_res.value());
                        rs.router_mirror_max_t       = mirror_t;
                        const size_t ptr_stage_b =
                            static_cast<size_t>(n_moe_layers_) * 2u * n_experts_ * sizeof(const void*);
                        auto pstg_res = runtime::HipPinnedBuffer::allocate(
                            align_up_256_sz(ptr_stage_b), runtime::kDefaultPinnedMallocFlags);
                        if (pstg_res.ok()) {
                            rs.moe_ptr_stage_pinned_ = std::move(pstg_res.value());
                        }
                        rs.dynamic_moe_cache_active  = true;
                        rs.moe_vram_slot_up_dev.assign(n_moe_layers_, {});
                        rs.moe_vram_slot_dn_dev.assign(n_moe_layers_, {});
                        for (uint32_t m = 0u; m < n_moe_layers_; ++m) {
                            if (rank_layer_is_dynamic[r][m] != 0u) {
                                rs.moe_vram_slot_up_dev[m].assign(layer_vram_slots[m], nullptr);
                                rs.moe_vram_slot_dn_dev[m].assign(layer_vram_slots[m], nullptr);
                            }
                        }
                        rs.moe_host_up_host.assign(n_moe_layers_, std::vector<const void*>(n_experts_, nullptr));
                        rs.moe_host_dn_host.assign(n_moe_layers_, std::vector<const void*>(n_experts_, nullptr));
                        rs.moe_host_up_dev.assign(n_moe_layers_, std::vector<const void*>(n_experts_, nullptr));
                        rs.moe_host_dn_dev.assign(n_moe_layers_, std::vector<const void*>(n_experts_, nullptr));
                        core::DynamicExpertCacheConfig dcc{};
                        dcc.n_layers                = n_moe_layers_;
                        dcc.n_experts               = n_experts_;
                        dcc.layer_vram_slots        = layer_vram_slots;
                        dcc.max_promotions_per_step = 4u;
                        dcc.decay_interval_steps    = 256u;
                        dcc.min_admit_freq          = 2u;
                        if (auto dst = rs.dynamic_moe_cache.initialize(dcc, initial_vram_experts); dst.ok()) {
                            dyn_ok = true;
                        } else {
                            rs.dynamic_moe_cache_active = false;
                        }
                    }
                }
            }
            if (!dyn_ok) {
                std::fill(rank_layer_is_dynamic[r].begin(), rank_layer_is_dynamic[r].end(), 0u);
                rs.dynamic_moe_cache_active = false;
                auto hm_res = runtime::HipPinnedBuffer::allocate(
                    static_cast<size_t>(align_up_256(host_acc)),
                    runtime::kDefaultPinnedMallocFlags);
                if (!hm_res.ok()) {
                    return hm_res.status();
                }
                rs.host_moe_pinned_ = std::move(hm_res.value());
            }
        }

        // Allocate KvPoolBuffers & RecurrentStatePool in StateAndKv
        if (n_attn_layers_ > 0u) {
            auto kp_res = kv::KvPoolBuffers::allocate(
                kv_rank_cfg, max_full_blks_per_seq, max_batch_, rs.arena, max_parallel_slots_);
            if (!kp_res.ok()) {
                return kp_res.status();
            }
            rs.kv_pools = std::move(kp_res.value());
        }
        if (n_mamba_layers_ > 0u) {
            auto rp_res = blocks::RecurrentStatePool::create_in_arena(
                rec_cfg, rs.arena, &tp_world_.stream(r));
            if (!rp_res.ok()) {
                return rp_res.status();
            }
            rs.rec_pool = std::move(rp_res.value());
            // Best-effort pinned host staging (~48 MiB 1x / ~24 MiB TP=2) for < 5 ms warm recurrent
            // prefix save/restore DMA (falls back cleanly to pageable copy if host RAM is tight).
            const size_t rec_stage_b = static_cast<size_t>(align_up_256(rs.rec_pool.layout().seq_state_bytes));
            if (rec_stage_b > 0u) {
                auto rpin = runtime::HipPinnedBuffer::allocate(rec_stage_b, runtime::kDefaultPinnedMallocFlags);
                if (rpin.ok()) {
                    rs.rec_state_pinned_ = std::move(rpin.value());
                }
            }
        }

        // Allocate StepParams & BatchStepParams
        auto sp_res = runtime::StepParamsBuffer::create(rs.device_id, true);
        if (!sp_res.ok()) return sp_res.status();
        rs.step_params = std::move(sp_res.value());

        auto bsp_res = runtime::BatchStepParamsBuffer::create(rs.device_id, true);
        if (!bsp_res.ok()) return bsp_res.status();
        rs.batch_step_params = std::move(bsp_res.value());
        rs.graph_cache.set_enabled(graphs_enabled_);

        // Bind ActivationScratch pointers
        auto alloc_sc = [&](uint64_t bytes) -> core::Result<void*> {
            auto r = rs.arena.reserve_decode_scratch(std::max<uint64_t>(kAlign256, bytes), kAlign256);
            if (!r.ok()) return r.status();
            return r.value().ptr;
        };
        auto p_res  = alloc_sc(static_cast<uint64_t>(T_max) * H * sizeof(float));
        auto p_hn   = alloc_sc(static_cast<uint64_t>(T_max) * H * sizeof(uint16_t));
        auto p_sub  = alloc_sc(static_cast<uint64_t>(T_max) * H * sizeof(float));
        auto p_work = alloc_sc(rs.sublayer_work_bytes);
        auto p_log  = alloc_sc(static_cast<uint64_t>(max_lm_t_) * v_local * sizeof(float));
        auto p_lgm  = alloc_sc(lm_gm_b);
        auto p_vtk  = alloc_sc(vtopk_sb);
        if (!p_res.ok() || !p_hn.ok() || !p_sub.ok() || !p_work.ok() || !p_log.ok() || !p_lgm.ok() || !p_vtk.ok()) {
            return core::Status::Error(core::ErrorCode::OutOfMemory, "NemotronHMoeRunner: ActivationScratch alloc failed");
        }
        rs.residual_f32       = static_cast<float*>(p_res.value());
        rs.h_norm_f16         = p_hn.value();
        rs.sublayer_f32       = static_cast<float*>(p_sub.value());
        rs.sublayer_work_slab = p_work.value();
        rs.logits_f32         = static_cast<float*>(p_log.value());
        rs.lm_gemm_scratch    = p_lgm.value();
        rs.vtopk_scratch      = p_vtk.value();

        if (ws >= 2u) {
            const uint64_t q8_elems = static_cast<uint64_t>(T_max) * H;
            auto p_q8 = alloc_sc(q8_elems + ((q8_elems + 31ull) / 32ull) * sizeof(uint16_t) + 256ull);
            if (!p_q8.ok()) return p_q8.status();
            rs.local_q8_slab_dev = p_q8.value();
        }
        if (cfg.gfx12_native_wmma) {
            const uint64_t T_fp8 = (T_max >= 128u) ? ((static_cast<uint64_t>(T_max) + 127ull) & ~127ull) : T_max;
            auto p_xfp8 = alloc_sc(T_fp8 * H);
            auto p_sx   = alloc_sc(static_cast<uint64_t>(T_max) * sizeof(float));
            if (!p_xfp8.ok() || !p_sx.ok()) return core::Status::Error(core::ErrorCode::OutOfMemory, "NemotronHMoeRunner: fp8 scratch alloc failed");
            rs.prefill_x_fp8  = static_cast<uint8_t*>(p_xfp8.value());
            rs.prefill_sx_tok = static_cast<float*>(p_sx.value());
        }

        if (n_taps > 0u) {
            rs.tap_bufs_f16.resize(n_taps, nullptr);
            rs.header_tap_bufs_f16.resize(n_taps, nullptr);
            for (uint32_t ti = 0u; ti < n_taps; ++ti) {
                auto tb = alloc_sc(static_cast<uint64_t>(max_tap_tokens_) * H * sizeof(uint16_t));
                auto hb = alloc_sc(static_cast<uint64_t>(max_lm_t_) * H * sizeof(uint16_t));
                if (!tb.ok() || !hb.ok()) return core::Status::Error(core::ErrorCode::OutOfMemory, "NemotronHMoeRunner: tap buffer alloc failed");
                rs.tap_bufs_f16[ti]        = tb.value();
                rs.header_tap_bufs_f16[ti] = hb.value();
            }
            if (cfg.spec_prefill_evict_tokens > 0u) {
                const uint64_t tap_pin_each = align_up_256(static_cast<uint64_t>(2048u) * H * sizeof(uint16_t));
                auto ptp = runtime::HipPinnedBuffer::allocate(
                    static_cast<size_t>(tap_pin_each * n_taps),
                    runtime::kDefaultPinnedMallocFlags);
                if (ptp.ok()) {
                    rs.prefill_tap_pinned_ = std::move(ptp.value());
                    rs.prefill_tap_bufs_f16.resize(n_taps, nullptr);
                    auto* base_dev = rs.prefill_tap_pinned_.device_as<uint8_t>();
                    for (uint32_t ti = 0u; ti < n_taps; ++ti) {
                        rs.prefill_tap_bufs_f16[ti] = base_dev + static_cast<size_t>(ti) * tap_pin_each;
                    }
                }
            }
        }

        // Metadata device buffers (contiguous verify block for 1-call H2D packing!)
        const size_t sz_tok_b = align_up_256_sz(static_cast<size_t>(T_max) * sizeof(int32_t));
        const size_t sz_pos_b = align_up_256_sz(static_cast<size_t>(T_max) * sizeof(int32_t));
        const size_t sz_par_b = align_up_256_sz(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(int32_t));
        const size_t sz_dpr_b = align_up_256_sz(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(float));
        const size_t sz_tmk_b = align_up_256_sz(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t));
        const size_t meta_blk_b = sz_tok_b + sz_pos_b + sz_par_b + sz_dpr_b + sz_tmk_b;
        auto p_mblk = alloc_sc(meta_blk_b);
        auto p_gmk  = alloc_sc(static_cast<uint64_t>(max_lm_t_) * bm_words * sizeof(uint32_t));
        auto p_his  = alloc_sc(static_cast<uint64_t>(rs.max_history_tokens) * max_parallel_slots_ * sizeof(int32_t));
        auto p_acc  = alloc_sc(static_cast<uint64_t>(DraftTree::kMaxNodes) * sizeof(int32_t));
        auto p_kcd  = alloc_sc(static_cast<uint64_t>(std::max<uint32_t>(1u, n_attn_layers_)) * sizeof(kernels::KvCompactLayerDesc));
        auto p_bmt  = alloc_sc(static_cast<uint64_t>(max_parallel_slots_) * sizeof(runtime::BatchSlotSampleMeta));
        auto p_vtl  = alloc_sc(static_cast<uint64_t>(max_lm_t_) * sizeof(kernels::VTopKRow));
        auto p_ep   = elastic_kv_ctrl_.enabled()
                          ? alloc_sc(elastic_pairs_b)
                          : core::Result<void*>(static_cast<void*>(nullptr));
        if (!p_mblk.ok() || !p_gmk.ok() || !p_his.ok() || !p_acc.ok() || !p_kcd.ok() || !p_bmt.ok() || !p_vtl.ok() || !p_ep.ok()) {
            return core::Status::Error(core::ErrorCode::OutOfMemory, "NemotronHMoeRunner: metadata alloc failed");
        }
        rs.step_meta_block_dev  = static_cast<uint8_t*>(p_mblk.value());
        rs.off_positions_b      = sz_tok_b;
        rs.off_tree_parent_b    = sz_tok_b + sz_pos_b;
        rs.off_draft_probs_b    = sz_tok_b + sz_pos_b + sz_par_b;
        rs.off_tree_mask_b      = sz_tok_b + sz_pos_b + sz_par_b + sz_dpr_b;
        rs.verify_pack_bytes    = meta_blk_b;
        rs.active_tokens_dev    = reinterpret_cast<int32_t*>(rs.step_meta_block_dev);
        rs.positions_dev        = reinterpret_cast<int32_t*>(rs.step_meta_block_dev + rs.off_positions_b);
        rs.tree_parent_dev      = reinterpret_cast<int32_t*>(rs.step_meta_block_dev + rs.off_tree_parent_b);
        rs.draft_probs_dev      = reinterpret_cast<float*>(rs.step_meta_block_dev + rs.off_draft_probs_b);
        rs.tree_mask_dev        = reinterpret_cast<uint32_t*>(rs.step_meta_block_dev + rs.off_tree_mask_b);
        rs.grammar_mask_dev     = static_cast<uint32_t*>(p_gmk.value());
        rs.history_tokens_dev   = static_cast<int32_t*>(p_his.value());
        rs.accepted_slots_dev   = static_cast<int32_t*>(p_acc.value());
        rs.kv_compact_descs_dev = static_cast<kernels::KvCompactLayerDesc*>(p_kcd.value());
        rs.batch_meta_dev         = static_cast<runtime::BatchSlotSampleMeta*>(p_bmt.value());
        rs.vtopk_local_dev        = static_cast<kernels::VTopKRow*>(p_vtl.value());
        rs.elastic_pairs_dev      = static_cast<kv::ElasticBlockPair*>(p_ep.value());
        rs.elastic_pairs_capacity = elastic_pairs_cap;

        if (r == 0u) {
            auto p_mv = alloc_sc(static_cast<uint64_t>(max_lm_t_) * sizeof(kernels::VTopKRow));
            auto p_rp = alloc_sc(static_cast<uint64_t>(ws) * sizeof(const kernels::VTopKRow*));
            if (!p_mv.ok() || !p_rp.ok()) return core::Status::Error(core::ErrorCode::OutOfMemory, "NemotronHMoeRunner: vtopk merge alloc failed");
            merged_vtopk_dev_    = static_cast<kernels::VTopKRow*>(p_mv.value());
            rank_vtopk_ptrs_dev_ = static_cast<const kernels::VTopKRow**>(p_rp.value());
        }

        // Pinned staging buffers for zero-sync metadata upload
        const size_t step_stage_bytes =
            meta_blk_b +
            align_up_256_sz(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(int32_t)) +
            align_up_256_sz(static_cast<size_t>(max_lm_t_) * bm_words * sizeof(uint32_t)) +
            align_up_256_sz(static_cast<size_t>(rs.max_history_tokens) * max_parallel_slots_ * sizeof(int32_t));
        auto ss_res = runtime::HipPinnedBuffer::allocate(step_stage_bytes, runtime::kDefaultPinnedMallocFlags);
        if (!ss_res.ok()) return ss_res.status();
        rs.step_staging_pinned_ = std::move(ss_res.value());

        auto cs_res = runtime::HipPinnedBuffer::allocate(
            align_up_256_sz(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(int32_t)),
            runtime::kDefaultPinnedMallocFlags);
        if (!cs_res.ok()) return cs_res.status();
        rs.compact_slots_pinned_ = std::move(cs_res.value());

        auto ev_meta = runtime::HipEvent::create(rs.device_id);
        if (!ev_meta.ok()) return ev_meta.status();
        rs.meta_upload_done_event = std::move(ev_meta.value());
        rs.meta_upload_pending    = false;

        if (elastic_kv_ctrl_.enabled()) {
            auto ep_res = runtime::HipPinnedBuffer::allocate(
                static_cast<size_t>(elastic_pairs_cap) * sizeof(kv::ElasticBlockPair),
                runtime::kDefaultPinnedMallocFlags);
            if (!ep_res.ok()) return ep_res.status();
            rs.elastic_pairs_pinned_ = std::move(ep_res.value());

            auto ev_el = runtime::HipEvent::create(rs.device_id);
            if (!ev_el.ok()) return ev_el.status();
            rs.elastic_upload_done_event = std::move(ev_el.value());
            rs.elastic_upload_pending    = false;
        }

        const size_t batch_stage_bytes =
            align_up_256_sz(static_cast<size_t>(max_parallel_slots_) * sizeof(runtime::BatchSlotSampleMeta)) +
            align_up_256_sz(static_cast<size_t>(max_parallel_slots_) * sizeof(int32_t));
        auto bs_res = runtime::HipPinnedBuffer::allocate(batch_stage_bytes, runtime::kDefaultPinnedMallocFlags);
        if (!bs_res.ok()) return bs_res.status();
        rs.batch_staging_pinned_ = std::move(bs_res.value());

        if (ws >= 2u) {
            // Coherent GPU-mapped pinned VTopK buffer guarantees zero BAR1 L2 coherency hazards
            // and eliminates D2H copy on both physical P2P and coherent-host TP!
            auto vl_res = runtime::HipPinnedBuffer::allocate(
                static_cast<size_t>(max_lm_t_) * sizeof(kernels::VTopKRow),
                runtime::kCoherentPinnedMallocFlags);
            if (!vl_res.ok()) return vl_res.status();
            rs.vtopk_local_pinned_ = std::move(vl_res.value());
            rs.vtopk_local_dev     = rs.vtopk_local_pinned_.device_as<kernels::VTopKRow>();

            auto ev_res = runtime::HipEvent::create(rs.device_id);
            if (!ev_res.ok()) return ev_res.status();
            rs.vtopk_ready_event = std::move(ev_res.value());
        }

        // Upload static KvCompactLayerDesc table for attention layers
        if (n_attn_layers_ > 0u) {
            std::vector<kernels::KvCompactLayerDesc> descs(n_attn_layers_);
            for (uint32_t al = 0u; al < n_attn_layers_; ++al) {
                const auto& lp = rs.kv_pools.layer(al);
                descs[al].k_pool          = lp.k_pool_dev;
                descs[al].v_pool          = lp.v_pool_dev;
                descs[al].block_table_dev = rs.kv_pools.full_block_table_dev();
                descs[al].swa_ring_blocks = 0u;
                descs[al].reserved        = 0u;
            }
            if (auto st = upload_bytes_to_device(
                    rs.device_id, rs.kv_compact_descs_dev, descs.data(),
                    descs.size() * sizeof(kernels::KvCompactLayerDesc)); !st.ok()) {
                return st;
            }
        }

        // Allocate TP=2 BAR1 P2P double-buffered peer inbox + uncached signal buffers.
        // CRITICAL: Must pass /*uncached=*/true (hipDeviceMallocUncached) so RDNA3/RDNA4 L2/MALL
        // never caches cross-GPU BAR1 writes/signals (prevents CoherentMailbox spin-wait deadlock!).
        if (tp_p2p_active_) {
            const size_t q8_inbox_b = static_cast<size_t>(
                runtime::compute_tp_q8_slab_layout(static_cast<uint64_t>(T_max) * H).total_bytes);
            const size_t inbox_bytes = std::max<size_t>(
                static_cast<size_t>(T_max) * H * sizeof(float), q8_inbox_b);
            for (uint32_t b = 0u; b < 2u; ++b) {
                auto pib = runtime::HipDeviceBuffer::allocate(inbox_bytes, rs.device_id, /*uncached=*/true);
                if (!pib.ok()) {
                    return core::Status::Error(core::ErrorCode::OutOfMemory, "NemotronHMoeRunner: P2P inbox alloc failed");
                }
                rs.peer_inbox_buf[b] = std::move(pib.value());
                rs.peer_inbox_f32[b] = rs.peer_inbox_buf[b].as<float>();
            }
            auto psb = runtime::HipDeviceBuffer::allocate(256u, rs.device_id, /*uncached=*/true);
            auto lcb = runtime::HipDeviceBuffer::allocate(256u, rs.device_id, /*uncached=*/true);
            if (!psb.ok() || !lcb.ok()) {
                return core::Status::Error(core::ErrorCode::OutOfMemory, "NemotronHMoeRunner: P2P signal buffer alloc failed");
            }
            rs.peer_signal_buf    = std::move(psb.value());
            rs.local_done_ctr_buf = std::move(lcb.value());
            rs.peer_signal_dev    = rs.peer_signal_buf.as<uint64_t>();
            rs.local_done_ctr_dev = rs.local_done_ctr_buf.as<uint32_t>();
            auto dg = runtime::HipDeviceGuard::make(rs.device_id);
            if (!dg.ok()) return dg.status();
            (void)hipMemset(rs.peer_signal_dev, 0, 256u);
            (void)hipMemset(rs.local_done_ctr_dev, 0, 256u);
        }
    }

    // Bind rank_vtopk_ptrs_dev_ on Rank 0
    {
        auto p_pin = runtime::HipPinnedBuffer::allocate(
            static_cast<size_t>(ws) * sizeof(const kernels::VTopKRow*),
            runtime::kCoherentPinnedMallocFlags);
        if (!p_pin.ok()) return p_pin.status();
        rank_vtopk_ptrs_pinned_ = std::move(p_pin.value());
        auto* ptrs = rank_vtopk_ptrs_pinned_.host_as<const kernels::VTopKRow*>();
        for (uint32_t r = 0u; r < ws; ++r) {
            ptrs[r] = ranks_[r].vtopk_local_dev;
        }
        if (auto st = upload_bytes_to_device(
                ranks_[0].device_id, rank_vtopk_ptrs_dev_, ptrs,
                static_cast<size_t>(ws) * sizeof(const kernels::VTopKRow*)); !st.ok()) {
            return st;
        }
    }

    // 8. Streamed weight load & repacking into StaticWeights (+ pinned host MoE overflow)
    std::vector<uint8_t> raw_buf;
    std::vector<uint8_t> slice_buf;
    std::vector<uint8_t> repack_buf;
    std::vector<float>   f32_buf;
    all_fp8_w_scales_finite_ = true;

    auto upload_f32_vec = [&](RankState& rs, std::span<const float> data, const float*& out_ptr) -> core::Status {
        const size_t bytes = data.size() * sizeof(float);
        auto dev_res = rs.arena.alloc_static_weight(align_up_256(bytes), kAlign256);
        if (!dev_res.ok()) return dev_res.status();
        if (auto st = upload_bytes_to_device(rs.device_id, dev_res.value().ptr, data.data(), bytes); !st.ok()) {
            return st;
        }
        out_ptr = static_cast<const float*>(dev_res.value().ptr);
        return core::Status::Ok();
    };

    auto repack_and_upload_vram = [&](
        RankState& rs,
        std::span<const uint8_t> src_raw,
        uint32_t row_start,
        uint32_t row_end,
        uint32_t cols,
        kernels::QuantId quant,
        kernels::WeightTensor& out_wt) -> core::Status {
        const uint32_t rows = row_end - row_start;
        const uint64_t rb   = kernels::repacked_matrix_bytes(quant, rows, cols);
        repack_buf.resize(static_cast<size_t>(rb));
        if (auto st = kernels::repack_gguf_rows_to_tile32x256(
                quant, src_raw, row_start, row_end, cols, repack_buf); !st.ok()) {
            return st;
        }
        const float w_scale = kernels::compute_tile32x256_fp8_w_scale(quant, repack_buf, rows, cols);
        if (!std::isfinite(w_scale) || w_scale <= 0.0f) {
            all_fp8_w_scales_finite_ = false;
        }
        auto dev_res = rs.arena.alloc_static_weight(align_up_256(rb), kAlign256);
        if (!dev_res.ok()) return dev_res.status();
        if (auto st = upload_bytes_to_device(rs.device_id, dev_res.value().ptr, repack_buf.data(), static_cast<size_t>(rb)); !st.ok()) {
            return st;
        }
        out_wt = kernels::WeightTensor::make_repacked(dev_res.value().ptr, rows, cols, quant);
        out_wt.fp8_w_scale = (std::isfinite(w_scale) && w_scale > 0.0f) ? w_scale : 1.0f;
        return core::Status::Ok();
    };

    // 8a. Load token_embd, output_norm, output.weight
    {
        if (!cfg.host_embed) {
            if (auto st = read_gguf_tensor_raw(gguf, io, *t_embd, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < ws; ++r) {
                if (auto st = repack_and_upload_vram(ranks_[r], raw_buf, 0u, V, H, embd_q, ranks_[r].W_embd); !st.ok()) {
                    return st;
                }
            }
        } else {
            for (uint32_t r = 0u; r < ws; ++r) {
                ranks_[r].W_embd = kernels::WeightTensor::make_repacked(
                    host_embd_pinned_.device_ptr(), V, H, embd_q);
            }
        }

        const auto* t_onorm = gguf.find_tensor("output_norm.weight");
        if (t_onorm == nullptr) {
            return core::Status::Error(core::ErrorCode::CorruptFormat, "NemotronHMoeRunner: missing output_norm.weight");
        }
        if (auto st = read_gguf_tensor_f32(gguf, io, *t_onorm, f32_buf, raw_buf); !st.ok()) return st;
        for (uint32_t r = 0u; r < ws; ++r) {
            if (auto st = upload_f32_vec(ranks_[r], f32_buf, ranks_[r].output_norm_w); !st.ok()) return st;
        }

        if (auto st = read_gguf_tensor_raw(gguf, io, *t_out, raw_buf); !st.ok()) return st;
        for (uint32_t r = 0u; r < ws; ++r) {
            kernels::WeightTensor w_lm{};
            if (auto st = repack_and_upload_vram(
                    ranks_[r], raw_buf,
                    static_cast<uint32_t>(ranks_[r].vocab_shard.start),
                    static_cast<uint32_t>(ranks_[r].vocab_shard.end),
                    H, out_q, w_lm); !st.ok()) {
                return st;
            }
            blocks::LmHeadConfig lhc{};
            lhc.rank                = r;
            lhc.hidden_size         = H;
            lhc.vocab_local         = static_cast<uint32_t>(ranks_[r].vocab_shard.count());
            lhc.vocab_offset        = static_cast<uint32_t>(ranks_[r].vocab_shard.start);
            lhc.vocab_total         = V;
            lhc.rms_eps             = spec_.rms_eps;
            lhc.logit_scale         = spec_.logit_scale;
            lhc.final_logit_softcap = spec_.final_logit_softcap;
            lhc.topk_k              = 128u;
            blocks::LmHeadWeights lhw{};
            lhw.output_norm_w_f32 = ranks_[r].output_norm_w;
            lhw.W_lm_head         = w_lm;
            ranks_[r].lm_head     = blocks::LmHeadBlock(lhc, lhw);
            if (auto st = ranks_[r].lm_head.validate(); !st.ok()) return st;
        }
    }

    // 8b. Load all N layers (Mamba-2 / MoE / Attention)
    std::vector<uint64_t> rank_host_moe_cursor(ws, 0ull);
    uint64_t active_weight_bytes_acc = 0ull;
    uint64_t param_count_acc         = 0ull;

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const auto kind      = layer_metas_[l].kind;
        const uint32_t sub_i = layer_metas_[l].sub_index;

        // Pre-layer norm (attn_norm.weight, fallback ffn_norm.weight)
        const auto* t_pnorm = gguf.find_tensor(make_layer_name(l, "attn_norm.weight"));
        if (t_pnorm == nullptr) {
            t_pnorm = gguf.find_tensor(make_layer_name(l, "ffn_norm.weight"));
        }
        if (t_pnorm == nullptr) {
            return core::Status::Error(
                core::ErrorCode::CorruptFormat,
                "NemotronHMoeRunner: missing attn_norm.weight on layer " + std::to_string(l));
        }
        if (auto st = read_gguf_tensor_f32(gguf, io, *t_pnorm, f32_buf, raw_buf); !st.ok()) return st;
        for (uint32_t r = 0u; r < ws; ++r) {
            ranks_[r].layers[l].kind      = kind;
            ranks_[r].layers[l].sub_index = sub_i;
            if (auto st = upload_f32_vec(ranks_[r], f32_buf, ranks_[r].layers[l].pre_norm_w_f32); !st.ok()) {
                return st;
            }
        }

        if (kind == LayerKind::Mamba2) {
            const auto* t_in   = gguf.find_tensor(make_layer_name(l, "ssm_in.weight"));
            const auto* t_outm = gguf.find_tensor(make_layer_name(l, "ssm_out.weight"));
            const auto* t_cw   = gguf.find_tensor(make_layer_name(l, "ssm_conv1d.weight"));
            const auto* t_cb   = gguf.find_tensor(make_layer_name(l, "ssm_conv1d.bias"));
            const auto* t_a    = gguf.find_tensor(make_layer_name(l, "ssm_a"));
            const auto* t_d    = gguf.find_tensor(make_layer_name(l, "ssm_d"));
            const auto* t_dtb  = gguf.find_tensor(make_layer_name(l, "ssm_dt.bias"));
            const auto* t_sn   = gguf.find_tensor(make_layer_name(l, "ssm_norm.weight"));
            if (!t_in || !t_outm || !t_cw || !t_a || !t_d || !t_sn) {
                return core::Status::Error(
                    core::ErrorCode::CorruptFormat,
                    "NemotronHMoeRunner: missing Mamba-2 tensor on layer " + std::to_string(l));
            }
            const kernels::QuantId in_q  = kernels::quant_id_from_gguf(t_in->quant_type);
            const kernels::QuantId out_mq = kernels::quant_id_from_gguf(t_outm->quant_type);
            const uint32_t bs_in = kernels::gguf_quant_block_size(in_q);
            const uint32_t bb_in = kernels::gguf_quant_block_bytes(in_q);
            const size_t   row_b_in = static_cast<size_t>(H / bs_in) * bb_in;

            const uint32_t d_in_g   = global_mamba_cfg_.d_inner();
            const uint32_t n_grp_g  = global_mamba_cfg_.n_groups;
            const uint32_t d_st     = global_mamba_cfg_.d_state;
            const uint32_t d_conv   = global_mamba_cfg_.d_conv;
            const uint32_t bc_g     = n_grp_g * d_st;

            // Load ssm_in.weight and gather 5 slices [z_r, x_r, B_r, C_r, dt_r] per rank
            if (auto st = read_gguf_tensor_raw(gguf, io, *t_in, raw_buf); !st.ok()) return st;
            std::vector<kernels::WeightTensor> w_in_ranks(ws);
            for (uint32_t r = 0u; r < ws; ++r) {
                const auto& ms = ranks_[r].mamba_shard;
                if (ws == 1u) {
                    if (auto st = repack_and_upload_vram(
                            ranks_[r], raw_buf, 0u, ms.proj_dim_local, H, in_q, w_in_ranks[r]); !st.ok()) {
                        return st;
                    }
                } else {
                    slice_buf.resize(static_cast<size_t>(ms.proj_dim_local) * row_b_in);
                    size_t dst_row = 0u;
                    auto copy_rows = [&](uint32_t src_start, uint32_t count) {
                        std::memcpy(
                            slice_buf.data() + dst_row * row_b_in,
                            raw_buf.data() + static_cast<size_t>(src_start) * row_b_in,
                            static_cast<size_t>(count) * row_b_in);
                        dst_row += count;
                    };
                    copy_rows(ms.d_inner_start, ms.d_inner_local);                         // z_r
                    copy_rows(d_in_g + ms.d_inner_start, ms.d_inner_local);                // x_r
                    copy_rows(2u * d_in_g + ms.group_start * d_st, ms.n_groups_local * d_st);         // B_r
                    copy_rows(2u * d_in_g + bc_g + ms.group_start * d_st, ms.n_groups_local * d_st);  // C_r
                    copy_rows(2u * d_in_g + 2u * bc_g + ms.head_start, ms.n_heads_local);             // dt_r
                    if (auto st = repack_and_upload_vram(
                            ranks_[r], slice_buf, 0u, ms.proj_dim_local, H, in_q, w_in_ranks[r]); !st.ok()) {
                        return st;
                    }
                }
            }

            // Load ssm_out.weight [d_inner_g, H] -> col-slice [d_inner_start, +d_inner_local)
            if (auto st = read_gguf_tensor_raw(gguf, io, *t_outm, raw_buf); !st.ok()) return st;
            std::vector<kernels::WeightTensor> w_out_ranks(ws);
            for (uint32_t r = 0u; r < ws; ++r) {
                const auto& ms = ranks_[r].mamba_shard;
                kernels::QuantId eff_q = out_mq;
                if (ws == 1u) {
                    if (auto st = repack_and_upload_vram(
                            ranks_[r], raw_buf, 0u, H, d_in_g, out_mq, w_out_ranks[r]); !st.ok()) {
                        return st;
                    }
                } else {
                    if (auto st = extract_col_slice_raw(
                            raw_buf, H, d_in_g, ms.d_inner_start, ms.d_inner_local,
                            out_mq, eff_q, slice_buf); !st.ok()) {
                        return st;
                    }
                    if (auto st = repack_and_upload_vram(
                            ranks_[r], slice_buf, 0u, H, ms.d_inner_local, eff_q, w_out_ranks[r]); !st.ok()) {
                        return st;
                    }
                }
            }

            // Load conv1d.weight [d_conv, conv_dim_g] -> gather 3 slices [x_r, B_r, C_r]
            std::vector<float> cw_all, cb_all, a_all, d_all, dtb_all, sn_all;
            if (auto st = read_gguf_tensor_f32(gguf, io, *t_cw, cw_all, raw_buf); !st.ok()) return st;
            if (t_cb != nullptr) {
                if (auto st = read_gguf_tensor_f32(gguf, io, *t_cb, cb_all, raw_buf); !st.ok()) return st;
            }
            if (auto st = read_gguf_tensor_f32(gguf, io, *t_a, a_all, raw_buf); !st.ok()) return st;
            if (auto st = read_gguf_tensor_f32(gguf, io, *t_d, d_all, raw_buf); !st.ok()) return st;
            if (t_dtb != nullptr) {
                if (auto st = read_gguf_tensor_f32(gguf, io, *t_dtb, dtb_all, raw_buf); !st.ok()) return st;
            }
            if (auto st = read_gguf_tensor_f32(gguf, io, *t_sn, sn_all, raw_buf); !st.ok()) return st;

            for (uint32_t r = 0u; r < ws; ++r) {
                auto& rs = ranks_[r];
                const auto& ms = rs.mamba_shard;

                std::vector<float> cw_r;
                cw_r.reserve(static_cast<size_t>(ms.conv_dim_local) * d_conv);
                auto append_cw = [&](uint32_t ch_start, uint32_t ch_cnt) {
                    const size_t off = static_cast<size_t>(ch_start) * d_conv;
                    const size_t len = static_cast<size_t>(ch_cnt) * d_conv;
                    cw_r.insert(cw_r.end(), cw_all.begin() + static_cast<std::ptrdiff_t>(off),
                                cw_all.begin() + static_cast<std::ptrdiff_t>(off + len));
                };
                append_cw(ms.d_inner_start, ms.d_inner_local);
                append_cw(d_in_g + ms.group_start * d_st, ms.n_groups_local * d_st);
                append_cw(d_in_g + bc_g + ms.group_start * d_st, ms.n_groups_local * d_st);

                blocks::RecurrentBlockWeights rw{};
                rw.W_in  = w_in_ranks[r];
                rw.W_out = w_out_ranks[r];
                if (auto st = upload_f32_vec(rs, cw_r, rw.conv_w_f32); !st.ok()) return st;
                if (!cb_all.empty()) {
                    std::vector<float> cb_r;
                    cb_r.reserve(ms.conv_dim_local);
                    auto append_cb = [&](uint32_t ch_start, uint32_t ch_cnt) {
                        cb_r.insert(cb_r.end(), cb_all.begin() + static_cast<std::ptrdiff_t>(ch_start),
                                    cb_all.begin() + static_cast<std::ptrdiff_t>(ch_start + ch_cnt));
                    };
                    append_cb(ms.d_inner_start, ms.d_inner_local);
                    append_cb(d_in_g + ms.group_start * d_st, ms.n_groups_local * d_st);
                    append_cb(d_in_g + bc_g + ms.group_start * d_st, ms.n_groups_local * d_st);
                    if (auto st = upload_f32_vec(rs, cb_r, rw.conv_bias_f32); !st.ok()) return st;
                }
                if (auto st = upload_f32_vec(
                        rs, std::span<const float>(a_all.data() + ms.head_start, ms.n_heads_local), rw.A_f32); !st.ok()) return st;
                if (auto st = upload_f32_vec(
                        rs, std::span<const float>(d_all.data() + ms.head_start, ms.n_heads_local), rw.D_f32); !st.ok()) return st;
                if (!dtb_all.empty()) {
                    if (auto st = upload_f32_vec(
                            rs, std::span<const float>(dtb_all.data() + ms.head_start, ms.n_heads_local), rw.dt_bias_f32); !st.ok()) return st;
                }
                if (auto st = upload_f32_vec(
                        rs, std::span<const float>(sn_all.data() + ms.d_inner_start, ms.d_inner_local), rw.norm_w_f32); !st.ok()) return st;

                blocks::RecurrentBlockConfig rc{};
                rc.layer_idx           = l;
                rc.recurrent_layer_idx = sub_i;
                rc.rank                = r;
                rc.group_start         = ms.group_start;
                rc.head_start          = ms.head_start;
                rc.mamba               = ms.local_config(global_mamba_cfg_);
                rc.lora_in_kind        = ProjectionKind::SsmIn;
                rc.lora_out_kind       = ProjectionKind::SsmOut;
                rs.layers[l].recurrent = blocks::RecurrentBlock(rc, rw);
                if (auto st = rs.layers[l].recurrent.validate(); !st.ok()) return st;

                blocks::RecurrentLayerStaticParams sp_rec{};
                sp_rec.conv_w_f32    = rw.conv_w_f32;
                sp_rec.conv_bias_f32 = rw.conv_bias_f32;
                sp_rec.A_f32         = rw.A_f32;
                sp_rec.dt_bias_f32   = rw.dt_bias_f32;
                if (auto st = rs.rec_pool.register_layer_params(sub_i, sp_rec); !st.ok()) return st;
            }
            for (uint32_t r = 0u; r < ws; ++r) {
                active_weight_bytes_acc += w_in_ranks[r].total_bytes() + w_out_ranks[r].total_bytes();
            }
            param_count_acc += static_cast<uint64_t>(H) * (global_mamba_cfg_.proj_dim() + global_mamba_cfg_.d_inner());
        } else if (kind == LayerKind::Moe) {
            const uint32_t m = sub_i;
            const auto* t_rtr  = gguf.find_tensor(make_layer_name(l, "ffn_gate_inp.weight"));
            const auto* t_rb   = gguf.find_tensor(make_layer_name(l, "exp_probs_b.bias"));
            if (t_rb == nullptr) {
                t_rb = gguf.find_tensor(make_layer_name(l, "ffn_gate_inp.bias"));
            }
            const auto* t_up   = gguf.find_tensor(make_layer_name(l, "ffn_up_exps.weight"));
            const auto* t_dn   = gguf.find_tensor(make_layer_name(l, "ffn_down_exps.weight"));
            if (!t_rtr || !t_up || !t_dn) {
                return core::Status::Error(
                    core::ErrorCode::CorruptFormat,
                    "NemotronHMoeRunner: missing MoE tensors on layer " + std::to_string(l));
            }

            std::vector<float> rtr_w, rtr_b;
            if (auto st = read_gguf_tensor_f32(gguf, io, *t_rtr, rtr_w, raw_buf); !st.ok()) return st;
            if (t_rb != nullptr) {
                if (auto st = read_gguf_tensor_f32(gguf, io, *t_rb, rtr_b, raw_buf); !st.ok()) return st;
            }

            std::vector<const float*> rtr_w_dev(ws, nullptr);
            std::vector<const float*> rtr_b_dev(ws, nullptr);
            for (uint32_t r = 0u; r < ws; ++r) {
                if (auto st = upload_f32_vec(ranks_[r], rtr_w, rtr_w_dev[r]); !st.ok()) return st;
                if (!rtr_b.empty()) {
                    if (auto st = upload_f32_vec(ranks_[r], rtr_b, rtr_b_dev[r]); !st.ok()) return st;
                }
            }

            // Shared expert (optional)
            std::vector<kernels::WeightTensor> sh_up_ranks(ws), sh_dn_ranks(ws);
            if (moe_has_shexp[m]) {
                const auto* t_shu = gguf.find_tensor(make_layer_name(l, "ffn_up_shexp.weight"));
                const auto* t_shd = gguf.find_tensor(make_layer_name(l, "ffn_down_shexp.weight"));
                if (auto st = read_gguf_tensor_raw(gguf, io, *t_shu, raw_buf); !st.ok()) return st;
                for (uint32_t r = 0u; r < ws; ++r) {
                    const auto& ms = moe_layer_shards[m][r];
                    if (auto st = repack_and_upload_vram(
                            ranks_[r], raw_buf, ms.shared_ffn_offset,
                            ms.shared_ffn_offset + ms.shared_ffn_local, H,
                            moe_sh_up_quants[m], sh_up_ranks[r]); !st.ok()) {
                        return st;
                    }
                }
                if (auto st = read_gguf_tensor_raw(gguf, io, *t_shd, raw_buf); !st.ok()) return st;
                for (uint32_t r = 0u; r < ws; ++r) {
                    const auto& ms = moe_layer_shards[m][r];
                    kernels::QuantId eff_q = moe_sh_dn_quants[m];
                    if (ws == 1u) {
                        if (auto st = repack_and_upload_vram(
                                ranks_[r], raw_buf, 0u, H, shared_ffn_, eff_q, sh_dn_ranks[r]); !st.ok()) {
                            return st;
                        }
                    } else {
                        if (auto st = extract_col_slice_raw(
                                raw_buf, H, shared_ffn_, ms.shared_ffn_offset, ms.shared_ffn_local,
                                moe_sh_dn_quants[m], eff_q, slice_buf); !st.ok()) {
                            return st;
                        }
                        if (auto st = repack_and_upload_vram(
                                ranks_[r], slice_buf, 0u, H, ms.shared_ffn_local, eff_q, sh_dn_ranks[r]); !st.ok()) {
                            return st;
                        }
                    }
                }
                for (uint32_t r = 0u; r < ws; ++r) {
                    active_weight_bytes_acc += sh_up_ranks[r].total_bytes() + sh_dn_ranks[r].total_bytes();
                }
                param_count_acc += 2ull * static_cast<uint64_t>(H) * shared_ffn_;
            }

            // Routed experts: stream per-expert slices into VRAM or pinned host RAM
            const kernels::QuantId up_q = moe_up_quants[m];
            const kernels::QuantId dn_q = moe_dn_quants[m];
            const size_t up_exp_raw_b = static_cast<size_t>(t_up->byte_size / n_experts_);
            const size_t dn_exp_raw_b = static_cast<size_t>(t_dn->byte_size / n_experts_);

            std::vector<std::vector<kernels::WeightTensor>> rank_up_wts(ws, std::vector<kernels::WeightTensor>(n_experts_));
            std::vector<std::vector<kernels::WeightTensor>> rank_dn_wts(ws, std::vector<kernels::WeightTensor>(n_experts_));

            // Read up_exps once for this layer (trait-driven compact tail packing saves ~1.0-1.2 GiB!)
            if (auto st = read_gguf_tensor_raw(gguf, io, *t_up, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < ws; ++r) {
                auto& rs       = ranks_[r];
                const auto& ms = moe_layer_shards[m][r];
                const bool dyn_m = rs.dynamic_moe_cache_active && (rank_layer_is_dynamic[r][m] != 0u);
                const uint64_t up_rb = kernels::repacked_compact_matrix_bytes(up_q, ms.expert_ffn_local, H);
                repack_buf.resize(static_cast<size_t>(up_rb));
                for (uint32_t e = 0u; e < n_experts_; ++e) {
                    const auto exp_span = std::span<const uint8_t>(
                        raw_buf.data() + static_cast<size_t>(e) * up_exp_raw_b, up_exp_raw_b);
                    float w_scale = 1.0f;
                    if (auto st = kernels::repack_gguf_rows_compact(
                            up_q, exp_span, ms.expert_ffn_offset,
                            ms.expert_ffn_offset + ms.expert_ffn_local, H, repack_buf, &w_scale); !st.ok()) {
                        return st;
                    }
                    if (!std::isfinite(w_scale) || w_scale <= 0.0f) {
                        all_fp8_w_scales_finite_ = false;
                    }
                    const void* host_dev_ptr = nullptr;
                    if (dyn_m || rank_exp_in_host[r][m][e] != 0u) {
                        const uint64_t off = rank_host_moe_cursor[r];
                        rank_host_moe_cursor[r] += align_up_256(up_rb);
                        auto* h_dst = rs.host_moe_pinned_.host_as<uint8_t>() + off;
                        std::memcpy(h_dst, repack_buf.data(), static_cast<size_t>(up_rb));
                        host_dev_ptr = rs.host_moe_pinned_.device_as<uint8_t>() + off;
                        if (dyn_m) {
                            rs.moe_host_up_host[m][e] = h_dst;
                            rs.moe_host_up_dev[m][e]  = host_dev_ptr;
                        }
                    }
                    const void* dev_ptr = host_dev_ptr;
                    if (rank_exp_in_host[r][m][e] == 0u) {
                        auto d_res = rs.arena.alloc_static_weight(align_up_256(up_rb), kAlign256);
                        if (!d_res.ok()) return d_res.status();
                        if (auto st = upload_bytes_to_device(rs.device_id, d_res.value().ptr, repack_buf.data(), static_cast<size_t>(up_rb)); !st.ok()) {
                            return st;
                        }
                        dev_ptr = d_res.value().ptr;
                        if (dyn_m) {
                            const int32_t slot = rs.dynamic_moe_cache.expert_vram_slot(m, e);
                            if (slot >= 0 && static_cast<size_t>(slot) < rs.moe_vram_slot_up_dev[m].size()) {
                                rs.moe_vram_slot_up_dev[m][static_cast<size_t>(slot)] = d_res.value().ptr;
                            }
                        }
                    }
                    auto wt = kernels::WeightTensor::make_repacked_compact(dev_ptr, ms.expert_ffn_local, H, up_q);
                    wt.fp8_w_scale = (std::isfinite(w_scale) && w_scale > 0.0f) ? w_scale : 1.0f;
                    rank_up_wts[r][e] = wt;
                }
            }

            // Read down_exps once for this layer (trait-driven compact tail packing)
            if (auto st = read_gguf_tensor_raw(gguf, io, *t_dn, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < ws; ++r) {
                auto& rs       = ranks_[r];
                const auto& ms = moe_layer_shards[m][r];
                const bool dyn_m = rs.dynamic_moe_cache_active && (rank_layer_is_dynamic[r][m] != 0u);
                const kernels::QuantId dn_eff_q = effective_col_slice_quant(
                    dn_q, ms.expert_ffn_offset, ms.expert_ffn_local);
                const uint64_t dn_rb = kernels::repacked_compact_matrix_bytes(dn_eff_q, H, ms.expert_ffn_local);
                repack_buf.resize(static_cast<size_t>(dn_rb));
                for (uint32_t e = 0u; e < n_experts_; ++e) {
                    const auto exp_span = std::span<const uint8_t>(
                        raw_buf.data() + static_cast<size_t>(e) * dn_exp_raw_b, dn_exp_raw_b);
                    std::span<const uint8_t> src_for_repack = exp_span;
                    if (ws > 1u) {
                        kernels::QuantId eff_out = dn_q;
                        if (auto st = extract_col_slice_raw(
                                exp_span, H, expert_ffn_, ms.expert_ffn_offset, ms.expert_ffn_local,
                                dn_q, eff_out, slice_buf); !st.ok()) {
                            return st;
                        }
                        src_for_repack = slice_buf;
                    }
                    float w_scale = 1.0f;
                    if (auto st = kernels::repack_gguf_rows_compact(
                            dn_eff_q, src_for_repack, 0u, H, ms.expert_ffn_local, repack_buf, &w_scale); !st.ok()) {
                        return st;
                    }
                    if (!std::isfinite(w_scale) || w_scale <= 0.0f) {
                        all_fp8_w_scales_finite_ = false;
                    }
                    const void* host_dev_ptr = nullptr;
                    if (dyn_m || rank_exp_in_host[r][m][e] != 0u) {
                        const uint64_t off = rank_host_moe_cursor[r];
                        rank_host_moe_cursor[r] += align_up_256(dn_rb);
                        auto* h_dst = rs.host_moe_pinned_.host_as<uint8_t>() + off;
                        std::memcpy(h_dst, repack_buf.data(), static_cast<size_t>(dn_rb));
                        host_dev_ptr = rs.host_moe_pinned_.device_as<uint8_t>() + off;
                        if (dyn_m) {
                            rs.moe_host_dn_host[m][e] = h_dst;
                            rs.moe_host_dn_dev[m][e]  = host_dev_ptr;
                        }
                    }
                    const void* dev_ptr = host_dev_ptr;
                    if (rank_exp_in_host[r][m][e] == 0u) {
                        auto d_res = rs.arena.alloc_static_weight(align_up_256(dn_rb), kAlign256);
                        if (!d_res.ok()) return d_res.status();
                        if (auto st = upload_bytes_to_device(rs.device_id, d_res.value().ptr, repack_buf.data(), static_cast<size_t>(dn_rb)); !st.ok()) {
                            return st;
                        }
                        dev_ptr = d_res.value().ptr;
                        if (dyn_m) {
                            const int32_t slot = rs.dynamic_moe_cache.expert_vram_slot(m, e);
                            if (slot >= 0 && static_cast<size_t>(slot) < rs.moe_vram_slot_dn_dev[m].size()) {
                                rs.moe_vram_slot_dn_dev[m][static_cast<size_t>(slot)] = d_res.value().ptr;
                            }
                        }
                    }
                    auto wt = kernels::WeightTensor::make_repacked_compact(dev_ptr, H, ms.expert_ffn_local, dn_eff_q);
                    wt.fp8_w_scale = (std::isfinite(w_scale) && w_scale > 0.0f) ? w_scale : 1.0f;
                    rank_dn_wts[r][e] = wt;
                }

                // Build unified device pointer table + MoeBlock for this rank/layer
                auto tbl_res = blocks::MoeExpertPointerTable::create_in_arena(
                    rs.arena, tp_world_.stream(r), rank_up_wts[r], rank_dn_wts[r], rank_exp_in_host[r][m]);
                if (!tbl_res.ok()) return tbl_res.status();
                rs.layers[l].moe_table = std::move(tbl_res.value());

                blocks::MoeBlockConfig mc{};
                mc.layer_idx             = l;
                mc.rank                  = r;
                mc.hidden_size           = H;
                mc.expert_ffn_local      = ms.expert_ffn_local;
                mc.expert_ffn_row_offset = ms.expert_ffn_offset;
                mc.shared_ffn_local      = moe_has_shexp[m] ? ms.shared_ffn_local : 0u;
                mc.shared_ffn_row_offset = moe_has_shexp[m] ? ms.shared_ffn_offset : 0u;
                mc.n_experts             = n_experts_;
                mc.top_k                 = expert_used_count_;
                mc.expert_up_quant       = up_q;
                mc.expert_down_quant     = dn_eff_q;
                mc.router_activation     = kernels::MoeRouterActivation::Sigmoid;
                mc.normalize_weights     = expert_weights_norm_;
                mc.weight_scale          = expert_weights_scale_;
                mc.max_slab_tokens       = moe_slab_tokens_;

                blocks::MoeBlockWeights mw{};
                mw.router_w_f32    = rtr_w_dev[r];
                mw.router_bias_f32 = rtr_b_dev[r];
                mw.experts         = rs.layers[l].moe_table.device_table();
                mw.shared_up       = sh_up_ranks[r];
                mw.shared_down     = sh_dn_ranks[r];
                rs.layers[l].moe   = blocks::MoeBlock(mc, mw);
                if (auto st = rs.layers[l].moe.validate(); !st.ok()) return st;
            }
            // Active routed bytes per single token = router + top_k / n_experts of repacked expert bytes across all ranks
            uint64_t layer_exp_repacked_total = 0ull;
            for (uint32_t r = 0u; r < ws; ++r) {
                layer_exp_repacked_total +=
                    static_cast<uint64_t>(n_experts_) *
                    (rank_up_wts[r][0].total_bytes() + rank_dn_wts[r][0].total_bytes());
            }
            active_weight_bytes_acc +=
                static_cast<uint64_t>(n_experts_) * H * sizeof(float) +
                (layer_exp_repacked_total * expert_used_count_) / std::max<uint32_t>(1u, n_experts_);
            param_count_acc += 2ull * static_cast<uint64_t>(expert_used_count_) * H * expert_ffn_;
        } else {
            // Attention layer (NoPE GQA)
            const auto* t_q  = gguf.find_tensor(make_layer_name(l, "attn_q.weight"));
            const auto* t_k  = gguf.find_tensor(make_layer_name(l, "attn_k.weight"));
            const auto* t_v  = gguf.find_tensor(make_layer_name(l, "attn_v.weight"));
            const auto* t_o  = gguf.find_tensor(make_layer_name(l, "attn_output.weight"));
            const auto* t_qn = gguf.find_tensor(make_layer_name(l, "attn_q_norm.weight"));
            const auto* t_kn = gguf.find_tensor(make_layer_name(l, "attn_k_norm.weight"));

            std::vector<blocks::AttentionBlockWeights> aw_ranks(ws);
            const kernels::QuantId qq = kernels::quant_id_from_gguf(t_q->quant_type);
            const kernels::QuantId kq = kernels::quant_id_from_gguf(t_k->quant_type);
            const kernels::QuantId vq = kernels::quant_id_from_gguf(t_v->quant_type);
            const kernels::QuantId oq = kernels::quant_id_from_gguf(t_o->quant_type);

            if (auto st = read_gguf_tensor_raw(gguf, io, *t_q, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < ws; ++r) {
                const uint32_t s0 = ranks_[r].kv_assign.q_head_start * spec_.head_dim;
                const uint32_t cnt = ranks_[r].kv_assign.q_head_count * spec_.head_dim;
                if (auto st = repack_and_upload_vram(ranks_[r], raw_buf, s0, s0 + cnt, H, qq, aw_ranks[r].W_q); !st.ok()) return st;
            }
            if (auto st = read_gguf_tensor_raw(gguf, io, *t_k, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < ws; ++r) {
                const uint32_t s0 = ranks_[r].kv_assign.kv_head_start * spec_.head_dim;
                const uint32_t cnt = ranks_[r].kv_assign.kv_head_count * spec_.head_dim;
                if (auto st = repack_and_upload_vram(ranks_[r], raw_buf, s0, s0 + cnt, H, kq, aw_ranks[r].W_k); !st.ok()) return st;
            }
            if (auto st = read_gguf_tensor_raw(gguf, io, *t_v, raw_buf); !st.ok()) return st;
            for (uint32_t r = 0u; r < ws; ++r) {
                const uint32_t s0 = ranks_[r].kv_assign.kv_head_start * spec_.head_dim;
                const uint32_t cnt = ranks_[r].kv_assign.kv_head_count * spec_.head_dim;
                if (auto st = repack_and_upload_vram(ranks_[r], raw_buf, s0, s0 + cnt, H, vq, aw_ranks[r].W_v); !st.ok()) return st;
            }
            if (auto st = read_gguf_tensor_raw(gguf, io, *t_o, raw_buf); !st.ok()) return st;
            const uint32_t total_q_dim = spec_.n_head_q * spec_.head_dim;
            for (uint32_t r = 0u; r < ws; ++r) {
                const uint32_t s0  = ranks_[r].kv_assign.q_head_start * spec_.head_dim;
                const uint32_t cnt = ranks_[r].kv_assign.q_head_count * spec_.head_dim;
                kernels::QuantId eff_o = oq;
                if (ws == 1u) {
                    if (auto st = repack_and_upload_vram(ranks_[r], raw_buf, 0u, H, total_q_dim, oq, aw_ranks[r].W_o); !st.ok()) return st;
                } else {
                    if (auto st = extract_col_slice_raw(raw_buf, H, total_q_dim, s0, cnt, oq, eff_o, slice_buf); !st.ok()) return st;
                    if (auto st = repack_and_upload_vram(ranks_[r], slice_buf, 0u, H, cnt, eff_o, aw_ranks[r].W_o); !st.ok()) return st;
                }
            }
            if (t_qn != nullptr) {
                if (auto st = read_gguf_tensor_f32(gguf, io, *t_qn, f32_buf, raw_buf); !st.ok()) return st;
                for (uint32_t r = 0u; r < ws; ++r) {
                    if (auto st = upload_f32_vec(ranks_[r], f32_buf, aw_ranks[r].q_norm_w_f32); !st.ok()) return st;
                }
            }
            if (t_kn != nullptr) {
                if (auto st = read_gguf_tensor_f32(gguf, io, *t_kn, f32_buf, raw_buf); !st.ok()) return st;
                for (uint32_t r = 0u; r < ws; ++r) {
                    if (auto st = upload_f32_vec(ranks_[r], f32_buf, aw_ranks[r].k_norm_w_f32); !st.ok()) return st;
                }
            }

            const uint32_t gqa_global = (spec_.n_head_kv > 0u) ? (spec_.n_head_q / spec_.n_head_kv) : 1u;
            for (uint32_t r = 0u; r < ws; ++r) {
                blocks::AttentionBlockConfig ac{};
                ac.layer_idx        = l;
                ac.rank             = r;
                ac.hidden_size      = H;
                ac.n_head_q_local   = ranks_[r].kv_assign.q_head_count;
                ac.n_head_kv_local  = ranks_[r].kv_assign.kv_head_count;
                ac.q_head_start     = ranks_[r].kv_assign.q_head_start;
                ac.kv_head_start    = ranks_[r].kv_assign.kv_head_start;
                ac.gqa_ratio_global = gqa_global;
                ac.head_dim         = spec_.head_dim;
                ac.rope_dim         = 0u;
                ac.swa_window       = 0u;
                ac.swa_ring_blocks  = 0u;
                ac.rms_eps          = spec_.rms_eps;
                ac.freq_base        = spec_.rope_freq_base;
                ac.freq_scale       = 1.0f;
                ac.attn_scale       = 1.0f / std::sqrt(static_cast<float>(spec_.head_dim));
                ac.rope_mode        = kernels::RopeMode::None; // NoPE!
                ac.k_dtype          = cfg.kv_k_dtype;
                ac.v_dtype          = cfg.kv_v_dtype;
                ac.causal           = true;
                ranks_[r].layers[l].attn = blocks::AttentionBlock(ac, aw_ranks[r]);
                if (auto st = ranks_[r].layers[l].attn.validate(); !st.ok()) return st;
            }
            for (uint32_t r = 0u; r < ws; ++r) {
                active_weight_bytes_acc +=
                    aw_ranks[r].W_q.total_bytes() + aw_ranks[r].W_k.total_bytes() +
                    aw_ranks[r].W_v.total_bytes() + aw_ranks[r].W_o.total_bytes();
            }
            param_count_acc += 2ull * static_cast<uint64_t>(H) * (spec_.n_head_q + spec_.n_head_kv) * spec_.head_dim;
        }
    }

    // 9. Preload all required HIP kernel code objects onto every rank stream during load()
    for (uint32_t r = 0u; r < ws; ++r) {
        const auto& strm = tp_world_.stream(r);
        if (auto st = kernels::preload_fused_ops_module(strm); !st.ok()) return st;
        if (n_mamba_layers_ > 0u) {
            if (auto st = kernels::preload_mamba2_module(strm); !st.ok()) return st;
        }
        if (n_moe_layers_ > 0u) {
            if (auto st = kernels::preload_moe_kernels_module(strm); !st.ok()) return st;
        }
        if (n_attn_layers_ > 0u) {
            if (auto st = kernels::preload_paged_attention_module(strm, cfg.kv_k_dtype); !st.ok()) return st;
        }
        if (auto st = kernels::preload_tp_sampler_module(strm); !st.ok()) return st;
        if (auto st = kernels::preload_splitk_reduce_module(strm); !st.ok()) return st;
        for (const auto q : used_quants) {
            if (auto st = kernels::preload_quant_module(strm, q); !st.ok()) return st;
        }
    }
    if (auto st = tp_world_.synchronize_all(); !st.ok()) return st;

    uint64_t lm_head_repacked_total = 0ull;
    for (uint32_t r = 0u; r < ws; ++r) {
        lm_head_repacked_total += ranks_[r].lm_head.weights().W_lm_head.total_bytes();
    }
    layer_weight_bytes_        = (n_layers > 0u) ? (active_weight_bytes_acc / n_layers) : 0ull;
    total_active_weight_bytes_ = active_weight_bytes_acc + lm_head_repacked_total;
    layer_param_count_         = (n_layers > 0u) ? (param_count_acc / n_layers) : 0ull;

    // Configure RooflineProfiler aggregate GDDR bandwidth & pre-allocate GPU timing events if active
    {
        double total_peak_bw = 0.0;
        for (const auto& rinfo : tp_world_.config().ranks) {
            total_peak_bw += (rinfo.bandwidth_gbps > 0.0) ? rinfo.bandwidth_gbps : 640.0;
        }
        if (total_peak_bw <= 0.0) {
            total_peak_bw = 640.0;
        }
        roofline_profiler_.set_peak_gddr_gbps(total_peak_bw);
        if (roofline_profiler_.is_enabled() && !ranks_.empty()) {
            const size_t needed_events = static_cast<size_t>(n_layers) * 8u + 64u;
            (void)roofline_profiler_.reserve_gpu_events(needed_events, ranks_[0].device_id);
        }
    }

    if (!ranks_.empty()) {
        const auto& r0 = ranks_[0];
        const auto  vt = r0.arena.telemetry();
        const uint64_t host_pin_mib =
            r0.host_moe_pinned_.valid() ? (r0.host_moe_pinned_.size_bytes() >> 20u) : 0ull;
        const std::string vctx =
            "rank0_arena_mib=" + std::to_string(vt.total_vram_capacity_bytes >> 20u) +
            " static_mib=" + std::to_string(vt.static_weights.used_bytes >> 20u) +
            " state_kv_mib=" + std::to_string(vt.state_and_kv.used_bytes >> 20u) +
            " scratch_mib=" + std::to_string(vt.activation_scratch.used_bytes >> 20u) +
            " dyn_mib=" + std::to_string(vt.dynamic_pool.capacity_bytes >> 20u) +
            " moe_vram_experts=" + std::to_string(r0.moe_vram_experts) +
            " moe_host_experts=" + std::to_string(r0.moe_host_experts) +
            " dynamic_moe_cache=" + std::string(r0.dynamic_moe_cache_active ? "1" : "0") +
            " host_moe_pinned_mib=" + std::to_string(host_pin_mib);
        (void)core::log_diag_info(
            "engine", "nemotron_h_moe",
            "Loaded nemotron_h_moe VramArena & hybrid MoE expert placement",
            vctx,
            "No action required; verify rank0_arena_mib fits within planned_vram_budget_mib.");
    }

    // Build model fingerprint & KV fingerprint across ALL shards (M5 / CAT3-R5-M3)
    {
        core::Sha256 h;
        h.update(spec_.architecture);
        h.update_u64_le(sum.header_hash);
        h.update_u64_le(sum.total_tensor_bytes);
        h.update_u32_le(n_layers);
        h.update_u32_le(H);
        h.update_u32_le(V);
        h.update_u32_le(static_cast<uint32_t>(gguf.shards.size()));
        for (const auto& shard : gguf.shards) {
            h.update_u64_le(shard.header_hash);
            h.update_u64_le(shard.file_size);
            h.update_u64_le(static_cast<uint64_t>(shard.tensors.size()));
        }
        model_fingerprint_ = h.hex();
        rebuild_kv_fingerprint();
    }

    loaded_ = true;
    return core::Status::Ok();
#endif
}

void NemotronHMoeRunner::rebuild_kv_fingerprint() {
    kv_fingerprint_                      = kv::KvCacheFingerprint{};
    kv_fingerprint_.model_fingerprint    = model_fingerprint_;
    kv_fingerprint_.architecture         = spec_.architecture;
    kv_fingerprint_.n_layers             = std::max<uint32_t>(1u, n_attn_layers_);
    kv_fingerprint_.n_head_kv            = spec_.n_head_kv;
    kv_fingerprint_.head_dim             = spec_.head_dim;
    kv_fingerprint_.block_size           = kernels::kKvBlockSize;
    kv_fingerprint_.swa_window           = 0u;
    kv_fingerprint_.kv_k_dtype           = load_cfg_.kv_k_dtype;
    kv_fingerprint_.kv_v_dtype           = load_cfg_.kv_v_dtype;
    kv_fingerprint_.world_size           = world_size();
    kv_fingerprint_.cache_format_version = kv::kValkvFormatVersion;
    kv_fingerprint_.lora_fingerprint     = active_lora_fingerprint_;
    core::Sha256 sh;
    sh.update_u32_le(world_size());
    sh.update_u32_le(n_mamba_layers_);
    sh.update_u32_le(global_mamba_cfg_.n_heads);
    sh.update_u32_le(global_mamba_cfg_.n_groups);
    for (const auto& rs : ranks_) {
        sh.update_u32_le(rs.kv_assign.kv_head_start);
        sh.update_u32_le(rs.kv_assign.kv_head_count);
        sh.update_u32_le(rs.mamba_shard.head_start);
        sh.update_u32_le(rs.mamba_shard.n_heads_local);
    }
    kv_fingerprint_.tp_shard_hash = sh.hex();
}

core::Result<uint32_t> NemotronHMoeRunner::get_or_alloc_rec_slot(uint32_t seq_id) {
    if (auto it = seq_to_rec_slot_.find(seq_id); it != seq_to_rec_slot_.end()) {
        return it->second;
    }
    if (n_mamba_layers_ == 0u) {
        seq_to_rec_slot_[seq_id] = 0u;
        return 0u;
    }
    auto slot_res = ranks_[0].rec_pool.allocate_seq();
    if (!slot_res.ok()) {
        return slot_res.status();
    }
    const uint32_t slot = slot_res.value();
    for (uint32_t r = 1u; r < world_size(); ++r) {
        if (auto st = ranks_[r].rec_pool.acquire_seq(slot); !st.ok()) {
            for (uint32_t prev = 0u; prev < r; ++prev) {
                (void)ranks_[prev].rec_pool.free_seq(slot);
            }
            return st;
        }
    }
    if (auto st = reset_rec_slot_all_ranks(slot); !st.ok()) {
        for (uint32_t r = 0u; r < world_size(); ++r) {
            (void)ranks_[r].rec_pool.free_seq(slot);
        }
        return st;
    }
    seq_to_rec_slot_[seq_id] = slot;
    return slot;
}

std::optional<uint32_t> NemotronHMoeRunner::find_rec_slot(uint32_t seq_id) const noexcept {
    if (auto it = seq_to_rec_slot_.find(seq_id); it != seq_to_rec_slot_.end()) {
        return it->second;
    }
    return std::nullopt;
}

core::Status NemotronHMoeRunner::reset_rec_slot_all_ranks(uint32_t rec_slot) {
    if (n_mamba_layers_ == 0u) {
        return core::Status::Ok();
    }
    return tp_world_.parallel_for_ranks([&](uint32_t r) {
        return ranks_[r].rec_pool.reset_seq_async(tp_world_.stream(r), rec_slot);
    });
}

core::Status NemotronHMoeRunner::execute_cow_copies(std::span<const kv::BlockCopyOp> copies) {
    if (copies.empty() || n_attn_layers_ == 0u) {
        return core::Status::Ok();
    }
    return tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
        auto& rs   = ranks_[r];
        auto& strm = tp_world_.stream(r);
        for (const auto& op : copies) {
            for (uint32_t al = 0u; al < n_attn_layers_; ++al) {
                const auto& lp = rs.kv_pools.layer(al);
                kernels::KvCopyBlockPartialParams cp{};
                cp.k_pool       = lp.k_pool_dev;
                cp.v_pool       = lp.v_pool_dev;
                cp.src_block    = static_cast<uint32_t>(op.src_block);
                cp.dst_block    = static_cast<uint32_t>(op.dst_block);
                cp.valid_tokens = op.valid_tokens;
                cp.n_head_kv    = rs.kv_assign.kv_head_count;
                cp.head_dim     = spec_.head_dim;
                cp.k_dtype      = load_cfg_.kv_k_dtype;
                cp.v_dtype      = load_cfg_.kv_v_dtype;
                if (auto st = kernels::launch_kv_copy_block_partial(strm, cp); !st.ok()) {
                    return st;
                }
            }
        }
        return core::Status::Ok();
    });
}

core::Status NemotronHMoeRunner::maybe_run_elastic_kv_downquant() {
    if (!elastic_kv_ctrl_.enabled() || n_attn_layers_ == 0u) {
        return core::Status::Ok();
    }
    auto ops_res = elastic_kv_ctrl_.plan_downquant_batch(kv_mgr_);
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
        auto& rs   = ranks_[r];
        auto& strm = tp_world_.stream(r);
        if (rs.kv_assign.kv_head_count == 0u) {
            return core::Status::Ok();
        }
        if (rs.elastic_pairs_dev == nullptr || !rs.elastic_pairs_pinned_.valid() ||
            rs.elastic_pairs_capacity < num_pairs) {
            return core::Status::Error(
                core::ErrorCode::InternalError,
                "NemotronHMoeRunner: Elastic KV staging buffer not initialized or too small");
        }
        auto dg = runtime::HipDeviceGuard::make(rs.device_id);
        if (!dg.ok()) {
            return dg.status();
        }
        if (rs.elastic_upload_pending) {
            if (auto w = rs.elastic_upload_done_event.synchronize(); !w.ok()) {
                return w;
            }
            rs.elastic_upload_pending = false;
        }
        auto* h_pairs = rs.elastic_pairs_pinned_.host_as<kv::ElasticBlockPair>();
        for (uint32_t i = 0u; i < num_pairs; ++i) {
            h_pairs[i].src_block = ops[i].src_block;
            h_pairs[i].dst_block = ops[i].dst_block;
        }
        const hipError_t err = hipMemcpyAsync(
            rs.elastic_pairs_dev,
            h_pairs,
            pair_bytes,
            hipMemcpyHostToDevice,
            strm.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(
                err, "NemotronHMoeRunner: hipMemcpyAsync(elastic_pairs)", rs.device_id);
        }
        if (auto re = rs.elastic_upload_done_event.record(strm); !re.ok()) {
            return re;
        }
        rs.elastic_upload_pending = true;

        for (uint32_t al = 0u; al < n_attn_layers_; ++al) {
            const auto& lp = rs.kv_pools.layer(al);
            kv::ElasticKvDownquantParams dp{};
            dp.near_k_pool  = lp.k_pool_dev;
            dp.near_v_pool  = lp.v_pool_dev;
            dp.far_k_pool   = in_place ? lp.k_pool_dev : lp.far_k_pool_dev;
            dp.far_v_pool   = in_place ? lp.v_pool_dev : lp.far_v_pool_dev;
            dp.pairs_dev    = rs.elastic_pairs_dev;
            dp.num_pairs    = num_pairs;
            dp.n_head_kv    = rs.kv_assign.kv_head_count;
            dp.head_dim     = spec_.head_dim;
            dp.near_k_dtype = load_cfg_.kv_k_dtype;
            dp.near_v_dtype = load_cfg_.kv_v_dtype;
            dp.far_k_dtype  = load_cfg_.elastic_kv.far_k_dtype;
            dp.far_v_dtype  = load_cfg_.elastic_kv.far_v_dtype;
            dp.in_place     = in_place;
            if (auto st = kv::launch_elastic_kv_downquant(strm, dp); !st.ok()) {
                return st;
            }
        }
        return core::Status::Ok();
    });
    if (!launch_st.ok()) {
        elastic_kv_ctrl_.abort_downquant_batch(kv_mgr_, ops);
        return launch_st;
    }
    return elastic_kv_ctrl_.commit_downquant_batch(kv_mgr_, ops);
#else
    elastic_kv_ctrl_.abort_downquant_batch(kv_mgr_, ops);
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware, "Elastic KV downquant requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Result<kv::SlotAllocationResult> NemotronHMoeRunner::allocate_slots_with_pin_reclaim(
    uint32_t seq_id,
    uint32_t n_tokens) {
    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }
    auto alloc = kv_mgr_.allocate_slots(seq_id, n_tokens);
    if (alloc.ok() || alloc.error_code() != core::ErrorCode::OutOfMemory) {
        return alloc;
    }
    bool logged = false;
    while (prefix_tree_.unpin_oldest_unreferenced_prefix()) {
        if (!logged) {
            (void)core::log_diag_warn(
                "engine",
                "nemotron_h_moe",
                "KV pool OOM allocating slots; reclaiming unreferenced pinned VRAM prefix(es)",
                "seq_id=" + std::to_string(seq_id) +
                    " n_tokens=" + std::to_string(n_tokens) +
                    " remaining_pinned_full=" + std::to_string(kv_mgr_.pinned_full_blocks()),
                "Increase --ctx-size or reduce pinned system prompts if KV pressure persists.");
            logged = true;
        }
        alloc = kv_mgr_.allocate_slots(seq_id, n_tokens);
        if (alloc.ok() || alloc.error_code() != core::ErrorCode::OutOfMemory) {
            return alloc;
        }
    }
    return alloc;
}

void* NemotronHMoeRunner::resolve_tap_dst(
    const RankState& rs,
    uint32_t layer_idx,
    uint32_t T,
    bool capture_taps,
    bool capture_header_taps,
    bool use_prefill_pinned_taps,
    uint32_t prefill_tap_row_offset) const noexcept {
    if (!capture_taps) {
        return nullptr;
    }
    const auto it = tap_layer_to_slot_.find(layer_idx);
    if (it == tap_layer_to_slot_.end()) {
        return nullptr;
    }
    const uint32_t slot = it->second;
    if (capture_header_taps) {
        return (slot < rs.header_tap_bufs_f16.size() && T <= max_lm_t_)
                   ? rs.header_tap_bufs_f16[slot]
                   : nullptr;
    }
    if (use_prefill_pinned_taps) {
        return (slot < rs.prefill_tap_bufs_f16.size() &&
                static_cast<uint64_t>(prefill_tap_row_offset) + static_cast<uint64_t>(T) <= 2048ull)
                   ? static_cast<uint8_t*>(rs.prefill_tap_bufs_f16[slot]) +
                         static_cast<size_t>(prefill_tap_row_offset) * spec_.hidden_size * sizeof(uint16_t)
                   : nullptr;
    }
    return (slot < rs.tap_bufs_f16.size() && T <= max_tap_tokens_)
               ? rs.tap_bufs_f16[slot]
               : nullptr;
}

core::Status NemotronHMoeRunner::record_single_gpu_forward(
    RankState& rs,
    runtime::HipStream& stream,
    uint32_t rec_slot,
    uint32_t T,
    uint32_t T_lm,
    uint32_t pos_base,
    uint32_t n_kv,
    uint32_t n_kv_hint,
    uint32_t fa2_splits_override,
    bool is_verify,
    bool compute_logits,
    bool capture_taps,
    bool capture_header_taps,
    bool use_prefill_pinned_taps,
    uint32_t prefill_tap_row_offset,
    const SamplingConfig& sampling,
    uint32_t active_tree_nodes,
    uint32_t history_len,
    bool use_grammar,
    uint32_t mid_rec_ckpt_offset,
    uint32_t mid_rec_ckpt_slot) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)rs; (void)stream; (void)rec_slot; (void)T; (void)T_lm; (void)pos_base; (void)n_kv; (void)n_kv_hint;
    (void)fa2_splits_override; (void)is_verify; (void)compute_logits;
    (void)capture_taps; (void)capture_header_taps; (void)use_prefill_pinned_taps; (void)prefill_tap_row_offset;
    (void)sampling; (void)active_tree_nodes; (void)history_len; (void)use_grammar;
    (void)mid_rec_ckpt_offset; (void)mid_rec_ckpt_slot;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    const uint32_t H = spec_.hidden_size;
    const runtime::StepParams* sp_dev = rs.step_params.device_ptr();
    const bool fp8_base_ok =
        kernels::is_gfx12_native_wmma_enabled() &&
        kernels::is_gfx12_device(rs.device_id) &&
        (T >= kernels::kGfx12NativeWmmaMinTokens) &&
        (H >= kernels::kTileCols) &&
        (H <= 8192u) &&
        ((H & (kernels::kTileCols - 1u)) == 0u) &&
        (load_cfg_.lora_hook == nullptr) &&
        (rs.prefill_x_fp8 != nullptr) &&
        (rs.prefill_sx_tok != nullptr);
    auto can_fuse_layer_fp8 = [&](uint32_t layer_idx) noexcept -> bool {
        if (!fp8_base_ok || layer_idx >= rs.layers.size()) {
            return false;
        }
        const auto& l = rs.layers[layer_idx];
        if (l.kind == LayerKind::Mamba2) {
            return false; // Keep Mamba-2 ssm_in in exact FP16 (dt_raw * A sensitivity)
        }
        if (l.kind == LayerKind::Attention) {
            const auto& aw = l.attn.weights();
            auto ok_q = [](kernels::QuantId q) noexcept {
                return kernels::is_gfx12_native_prefill_quant(q) && kernels::is_quant_compiled(q);
            };
            return ok_q(aw.W_q.quant) && ok_q(aw.W_k.quant) && ok_q(aw.W_v.quant);
        }
        return false;
    };

    // 1. Embedding lookup
    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            &roofline_profiler_, stream, bench::Phase::Other,
            static_cast<uint64_t>(T) * H * 2ull);
        if (auto st = kernels::embed_lookup_repacked(
                stream, rs.W_embd, rs.active_tokens_dev, T, rs.residual_f32, 1.0f); !st.ok()) {
            return st;
        }
        if (load_cfg_.lora_hook != nullptr) {
            if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                    stream, rs.active_tokens_dev, T, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                return lst;
            }
        }
    }

    // 2. Initial pre-norm for layer 0
    {
        const bool fuse_l0 = can_fuse_layer_fp8(0u);
        kernels::MTurnParams mt0{};
        mt0.residual_f32   = rs.residual_f32;
        mt0.pre_norm_w_f32 = rs.layers[0].pre_norm_w_f32;
        mt0.norm_out_f16   = fuse_l0 ? nullptr : rs.h_norm_f16;
        mt0.T              = T;
        mt0.H              = H;
        mt0.rms_eps        = spec_.rms_eps;
        if (fuse_l0) {
            mt0.x_fp8_out  = rs.prefill_x_fp8;
            mt0.sx_tok_out = rs.prefill_sx_tok;
        }
        if (auto st = kernels::launch_m_turn(stream, mt0); !st.ok()) {
            return st;
        }
    }

    // 3. Layer loop (each layer has a single sublayer: Mamba2 OR Moe OR Attention)
    const uint32_t n_layers = spec_.n_layers;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        auto& layer = rs.layers[l];
        const bool fuse_cur = can_fuse_layer_fp8(l);
        if (layer.kind == LayerKind::Mamba2) {
            const auto& mcfg = layer.recurrent.config().mamba;
            const size_t proj_b = align_up_256_sz(static_cast<size_t>(T) * mcfg.proj_dim() * sizeof(uint16_t));
            const size_t yn_b   = align_up_256_sz(static_cast<size_t>(T) * mcfg.d_inner() * sizeof(uint16_t));
            const size_t gm_b   = align_up_256_sz(layer.recurrent.required_gemm_scratch_bytes(T, gemm_split_k_override_));
            auto* base          = static_cast<uint8_t*>(rs.sublayer_work_slab);

            blocks::RecurrentScratchBuffers rsb{};
            rsb.proj_f16      = base;
            rsb.y_norm_f16    = base + proj_b;
            rsb.gemm_scratch  = base + proj_b + yn_b;
            rsb.gemm_bytes    = gm_b;
            rsb.mamba_scratch = base + proj_b + yn_b + gm_b;
            rsb.mamba_bytes   = rs.sublayer_work_bytes - (proj_b + yn_b + gm_b);

            blocks::RecurrentForwardInputs rfi{};
            rfi.x_norm_f16       = fuse_cur ? nullptr : rs.h_norm_f16;
            rfi.out_partial_f32  = rs.sublayer_f32;
            rfi.state_pool       = &rs.rec_pool;
            rfi.seq_id           = rec_slot;
            rfi.T                = T;
            rfi.tree_parents_dev = is_verify ? rs.tree_parent_dev : nullptr;
            rfi.update_state     = !is_verify;
            rfi.record_spec_tail = is_verify;
            rfi.max_slab_chunks  = mamba_slab_chunks_;
            rfi.split_k_override = gemm_split_k_override_;
            rfi.lora_hook        = load_cfg_.lora_hook;
            rfi.profiler         = &roofline_profiler_;
            rfi.mid_checkpoint_tokens = mid_rec_ckpt_offset;
            rfi.mid_checkpoint_slot   = mid_rec_ckpt_slot;
            if (fuse_cur) {
                rfi.x_fp8_prequant  = rs.prefill_x_fp8;
                rfi.sx_tok_prequant = rs.prefill_sx_tok;
            }
            if (auto st = layer.recurrent.forward_local(stream, rfi, rsb); !st.ok()) {
                return st;
            }
        } else if (layer.kind == LayerKind::Moe) {
            int32_t* mirror_dev =
                (rs.dynamic_moe_cache_active && T <= rs.router_mirror_max_t &&
                 rs.router_ids_mirror_pinned_.valid())
                    ? (rs.router_ids_mirror_pinned_.device_as<int32_t>() +
                       static_cast<size_t>(layer.sub_index) * rs.router_mirror_max_t * expert_used_count_)
                    : nullptr;
            if (auto st = layer.moe.forward_local(
                    stream, rs.h_norm_f16, rs.sublayer_f32, T,
                    rs.sublayer_work_slab, rs.sublayer_work_bytes,
                    load_cfg_.lora_hook, gemm_split_k_override_, &roofline_profiler_,
                    nullptr, nullptr, mirror_dev); !st.ok()) {
                return st;
            }
        } else {
            const uint32_t q_dim  = rs.kv_assign.q_head_count * spec_.head_dim;
            const uint32_t kv_dim = rs.kv_assign.kv_head_count * spec_.head_dim;
            const size_t q_b  = align_up_256_sz(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
            const size_t k_b  = align_up_256_sz(static_cast<size_t>(T) * kv_dim * sizeof(uint16_t));
            const size_t v_b  = align_up_256_sz(static_cast<size_t>(T) * kv_dim * sizeof(uint16_t));
            const size_t ao_b = align_up_256_sz(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
            const size_t gm_b = align_up_256_sz(layer.attn.required_gemm_scratch_bytes(T, gemm_split_k_override_));
            auto* base        = static_cast<uint8_t*>(rs.sublayer_work_slab);

            blocks::AttentionScratchBuffers asb{};
            asb.q_f16        = base;
            asb.k_f16        = base + q_b;
            asb.v_f16        = base + q_b + k_b;
            asb.attn_out_f16 = base + q_b + k_b + v_b;
            asb.gemm_scratch = base + q_b + k_b + v_b + ao_b;
            asb.gemm_bytes   = gm_b;
            asb.fa2_scratch  = base + q_b + k_b + v_b + ao_b + gm_b;
            asb.fa2_bytes    = rs.sublayer_work_bytes - (q_b + k_b + v_b + ao_b + gm_b);

            const auto& lp = rs.kv_pools.layer(layer.sub_index);
            blocks::AttentionForwardInputs afi{};
            afi.x_norm_f16          = fuse_cur ? nullptr : rs.h_norm_f16;
            afi.out_partial_f32     = rs.sublayer_f32;
            afi.k_pool_dev          = lp.k_pool_dev;
            afi.v_pool_dev          = lp.v_pool_dev;
            afi.step_params_dev     = sp_dev;
            afi.block_table_dev     = rs.kv_pools.full_block_table_dev();
            afi.write_slots_dev     = rs.kv_pools.write_slots_dev();
            afi.positions_dev       = is_verify ? rs.positions_dev : nullptr;
            afi.tree_mask_dev       = is_verify ? rs.tree_mask_dev : nullptr;
            afi.T                   = T;
            afi.n_kv                = n_kv;
            afi.pos_base            = pos_base;
            afi.max_n_kv_hint       = n_kv_hint;
            afi.split_k_override    = gemm_split_k_override_;
            afi.fa2_splits_override = (lp.far_k_pool_dev != nullptr) ? 0u : fa2_splits_override;
            afi.lora_hook           = load_cfg_.lora_hook;
            afi.profiler            = &roofline_profiler_;
            afi.far_k_pool_dev      = lp.far_k_pool_dev;
            afi.far_v_pool_dev      = lp.far_v_pool_dev;
            afi.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
            afi.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
            if (fuse_cur) {
                afi.x_fp8_prequant  = rs.prefill_x_fp8;
                afi.sx_tok_prequant = rs.prefill_sx_tok;
            }
            if (auto st = layer.attn.forward_local(stream, afi, asb); !st.ok()) {
                return st;
            }
        }

        // Layer-end fused residual add + optional tap capture + next layer pre-norm (or final output_norm)
        void* tap_dst = resolve_tap_dst(
            rs, l, T, capture_taps, capture_header_taps, use_prefill_pinned_taps, prefill_tap_row_offset);

        const bool is_last = (l + 1u == n_layers);
        kernels::MTurnParams mt{};
        mt.residual_f32    = rs.residual_f32;
        mt.delta_f32       = rs.sublayer_f32;
        mt.tap_out_f16     = tap_dst;
        mt.step_params_dev = sp_dev;
        mt.T               = T;
        mt.H               = H;
        mt.rms_eps         = spec_.rms_eps;
        if (!is_last) {
            const bool fuse_next = can_fuse_layer_fp8(l + 1u);
            mt.pre_norm_w_f32 = rs.layers[l + 1u].pre_norm_w_f32;
            mt.norm_out_f16   = fuse_next ? nullptr : rs.h_norm_f16;
            if (fuse_next) {
                mt.x_fp8_out  = rs.prefill_x_fp8;
                mt.sx_tok_out = rs.prefill_sx_tok;
            }
        } else if (compute_logits && T_lm == T) {
            mt.pre_norm_w_f32 = rs.output_norm_w;
            mt.norm_out_f16   = rs.h_norm_f16;
        }
        if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) {
            return st;
        }
    }

    if (!compute_logits) {
        return core::Status::Ok();
    }

    // 4. LM Head + VTopK + On-GPU DFS Sampler
    const uint32_t lm_start = T - T_lm;
    const float* lm_res_ptr = rs.residual_f32 + static_cast<size_t>(lm_start) * H;
    void* lm_norm_ptr       = static_cast<uint8_t*>(rs.h_norm_f16) +
                              static_cast<size_t>(lm_start) * H * sizeof(uint16_t);

    blocks::LmHeadLocalInputs lhi{};
    lhi.residual_f32           = lm_res_ptr;
    lhi.norm_f16_buf           = lm_norm_ptr;
    lhi.logits_local_f32       = rs.logits_f32;
    lhi.vtopk_local_dev        = rs.vtopk_local_dev;
    lhi.gemm_scratch           = rs.lm_gemm_scratch;
    lhi.gemm_scratch_bytes     = rs.lm_gemm_scratch_b;
    lhi.vtopk_scratch          = rs.vtopk_scratch;
    lhi.vtopk_scratch_bytes    = rs.vtopk_scratch_b;
    lhi.step_params_dev        = sp_dev;
    lhi.grammar_bitmask_dev    = use_grammar ? rs.grammar_mask_dev : nullptr;
    lhi.bitmask_stride_words   = use_grammar ? rs.bitmask_words : 0u;
    lhi.T                      = T_lm;
    lhi.skip_norm              = (T_lm == T);
    lhi.preserve_scaled_logits = load_cfg_.capture_full_logits;
    lhi.split_k_override       = gemm_split_k_override_;
    lhi.lora_hook              = load_cfg_.lora_hook;
    lhi.profiler               = &roofline_profiler_;
    if (auto st = rs.lm_head.forward_local_logits_and_vtopk(stream, lhi); !st.ok()) {
        return st;
    }

    kernels::DfsSampleParams dsp{};
    dsp.vtopk_dev          = rs.vtopk_local_dev;
    dsp.draft_tokens_dev   = is_verify ? rs.active_tokens_dev : nullptr;
    dsp.tree_parent_dev    = is_verify ? rs.tree_parent_dev : nullptr;
    dsp.draft_probs_dev    = is_verify ? rs.draft_probs_dev : nullptr;
    dsp.history_tokens_dev = (history_len > 0u) ? rs.history_tokens_dev : nullptr;
    dsp.step_params_dev    = sp_dev;
    dsp.mailbox_dev        = mailbox_.device_ptr();
    dsp.T                  = T_lm;
    dsp.n_nodes            = is_verify ? active_tree_nodes : 1u;
    dsp.history_len        = history_len;
    dsp.temperature        = sampling.temperature;
    dsp.top_k              = sampling.top_k;
    dsp.top_p              = sampling.top_p;
    dsp.min_p              = sampling.min_p;
    dsp.typical_p          = sampling.typical_p;
    dsp.repeat_penalty     = sampling.repeat_penalty;
    dsp.presence_penalty   = sampling.presence_penalty;
    dsp.frequency_penalty  = sampling.frequency_penalty;
    dsp.rng_seed           = sampling.rng_seed;
    dsp.rng_counter        = sampling.rng_counter;
    return blocks::LmHeadBlock::merge_ranks_and_sample(
        stream, rank_vtopk_ptrs_dev_, 1u, merged_vtopk_dev_, dsp);
#endif
}

core::Status NemotronHMoeRunner::record_tp2_p2p_rank(
    uint32_t r,
    runtime::HipStream& stream,
    uint32_t rec_slot,
    uint32_t T,
    uint32_t T_lm,
    uint32_t pos_base,
    uint32_t n_kv,
    uint32_t n_kv_hint,
    uint32_t fa2_splits_override,
    bool is_verify,
    bool compute_logits,
    bool capture_taps,
    bool capture_header_taps,
    bool use_prefill_pinned_taps,
    uint32_t prefill_tap_row_offset,
    const SamplingConfig& sampling,
    uint32_t active_tree_nodes,
    uint32_t history_len,
    bool use_grammar,
    uint32_t mid_rec_ckpt_offset,
    uint32_t mid_rec_ckpt_slot) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)r; (void)stream; (void)rec_slot; (void)T; (void)T_lm; (void)pos_base; (void)n_kv; (void)n_kv_hint;
    (void)fa2_splits_override; (void)is_verify; (void)compute_logits;
    (void)capture_taps; (void)capture_header_taps; (void)use_prefill_pinned_taps; (void)prefill_tap_row_offset;
    (void)sampling; (void)active_tree_nodes; (void)history_len; (void)use_grammar;
    (void)mid_rec_ckpt_offset; (void)mid_rec_ckpt_slot;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    auto& rs   = ranks_[r];
    auto& peer = ranks_[1u - r];
    const uint32_t H = spec_.hidden_size;
    const runtime::StepParams* sp_dev = rs.step_params.device_ptr();

    if (auto st = kernels::embed_lookup_repacked(
            stream, rs.W_embd, rs.active_tokens_dev, T, rs.residual_f32, 1.0f); !st.ok()) {
        return st;
    }
    if (load_cfg_.lora_hook != nullptr) {
        if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                stream, rs.active_tokens_dev, T, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
            return lst;
        }
    }
    {
        kernels::MTurnParams mt0{};
        mt0.residual_f32   = rs.residual_f32;
        mt0.pre_norm_w_f32 = rs.layers[0].pre_norm_w_f32;
        mt0.norm_out_f16   = rs.h_norm_f16;
        mt0.T              = T;
        mt0.H              = H;
        mt0.rms_eps        = spec_.rms_eps;
        if (auto st = kernels::launch_m_turn(stream, mt0); !st.ok()) {
            return st;
        }
    }

    const uint32_t n_layers = spec_.n_layers;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        auto& layer = rs.layers[l];
        const uint32_t phase_id = l + 1u;
        const uint32_t ib       = phase_id & 1u;
        kernels::GemmPeerPushF16 pp{};
        pp.peer_dst_f16       = peer.peer_inbox_f32[ib];
        pp.local_done_counter = rs.local_done_ctr_dev;
        pp.peer_signal_dev    = peer.peer_signal_dev;
        pp.step_params_dev    = sp_dev;
        pp.phase_id           = phase_id;
        pp.local_also_f16     = false;

        const bool use_fused_pp = (load_cfg_.lora_hook == nullptr);
        bool local_is_f16       = false;
        if (layer.kind == LayerKind::Mamba2) {
            const auto& mcfg = layer.recurrent.config().mamba;
            const size_t proj_b = align_up_256_sz(static_cast<size_t>(T) * mcfg.proj_dim() * sizeof(uint16_t));
            const size_t yn_b   = align_up_256_sz(static_cast<size_t>(T) * mcfg.d_inner() * sizeof(uint16_t));
            const size_t gm_b   = align_up_256_sz(layer.recurrent.required_gemm_scratch_bytes(T, gemm_split_k_override_));
            auto* base          = static_cast<uint8_t*>(rs.sublayer_work_slab);
            blocks::RecurrentScratchBuffers rsb{
                base, base + proj_b, base + proj_b + yn_b, gm_b,
                base + proj_b + yn_b + gm_b, rs.sublayer_work_bytes - (proj_b + yn_b + gm_b)};
            const bool can_fuse_m = use_fused_pp &&
                                    kernels::can_fuse_gemm_peer_push_f16(
                                        H, mcfg.d_inner(), T, false, gemm_split_k_override_);
            pp.local_also_f16 = can_fuse_m;
            local_is_f16      = can_fuse_m;
            blocks::RecurrentForwardInputs rfi{};
            rfi.x_norm_f16       = rs.h_norm_f16;
            rfi.out_partial_f32  = rs.sublayer_f32;
            rfi.state_pool       = &rs.rec_pool;
            rfi.seq_id           = rec_slot;
            rfi.T                = T;
            rfi.tree_parents_dev = is_verify ? rs.tree_parent_dev : nullptr;
            rfi.update_state     = !is_verify;
            rfi.record_spec_tail = is_verify;
            rfi.max_slab_chunks  = mamba_slab_chunks_;
            rfi.split_k_override = gemm_split_k_override_;
            rfi.lora_hook        = load_cfg_.lora_hook;
            rfi.profiler         = (r == 0u) ? &roofline_profiler_ : nullptr;
            rfi.peer_push_f16    = use_fused_pp ? &pp : nullptr;
            rfi.mid_checkpoint_tokens = mid_rec_ckpt_offset;
            rfi.mid_checkpoint_slot   = mid_rec_ckpt_slot;
            if (auto st = layer.recurrent.forward_local(stream, rfi, rsb); !st.ok()) return st;
            if (!use_fused_pp) {
                if (auto st = kernels::launch_push_peer_and_signal_f32_to_f16(
                        stream, rs.sublayer_f32, peer.peer_inbox_f32[ib], static_cast<uint64_t>(T) * H,
                        rs.local_done_ctr_dev, peer.peer_signal_dev, sp_dev, phase_id); !st.ok()) {
                    return st;
                }
            }
        } else if (layer.kind == LayerKind::Moe) {
            int32_t* mirror_dev =
                (rs.dynamic_moe_cache_active && T <= rs.router_mirror_max_t &&
                 rs.router_ids_mirror_pinned_.valid())
                    ? (rs.router_ids_mirror_pinned_.device_as<int32_t>() +
                       static_cast<size_t>(layer.sub_index) * rs.router_mirror_max_t * expert_used_count_)
                    : nullptr;
            if (auto st = layer.moe.forward_local(
                    stream, rs.h_norm_f16, rs.sublayer_f32, T,
                    rs.sublayer_work_slab, rs.sublayer_work_bytes,
                    load_cfg_.lora_hook, gemm_split_k_override_,
                    (r == 0u) ? &roofline_profiler_ : nullptr, &pp, nullptr, mirror_dev); !st.ok()) {
                return st;
            }
        } else {
            const uint32_t q_dim  = rs.kv_assign.q_head_count * spec_.head_dim;
            const uint32_t kv_dim = rs.kv_assign.kv_head_count * spec_.head_dim;
            const size_t q_b  = align_up_256_sz(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
            const size_t k_b  = align_up_256_sz(static_cast<size_t>(T) * kv_dim * sizeof(uint16_t));
            const size_t v_b  = align_up_256_sz(static_cast<size_t>(T) * kv_dim * sizeof(uint16_t));
            const size_t ao_b = align_up_256_sz(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
            const size_t gm_b = align_up_256_sz(layer.attn.required_gemm_scratch_bytes(T, gemm_split_k_override_));
            auto* base        = static_cast<uint8_t*>(rs.sublayer_work_slab);
            blocks::AttentionScratchBuffers asb{};
            asb.q_f16        = base;
            asb.k_f16        = base + q_b;
            asb.v_f16        = base + q_b + k_b;
            asb.attn_out_f16 = base + q_b + k_b + v_b;
            asb.gemm_scratch = base + q_b + k_b + v_b + ao_b;
            asb.gemm_bytes   = gm_b;
            asb.fa2_scratch  = base + q_b + k_b + v_b + ao_b + gm_b;
            asb.fa2_bytes    = rs.sublayer_work_bytes - (q_b + k_b + v_b + ao_b + gm_b);

            const bool can_fuse_a = use_fused_pp &&
                                    kernels::can_fuse_gemm_peer_push_f16(
                                        H, q_dim, T, false, gemm_split_k_override_);
            pp.local_also_f16 = can_fuse_a;
            local_is_f16      = can_fuse_a;

            const auto& lp = rs.kv_pools.layer(layer.sub_index);
            blocks::AttentionForwardInputs afi{};
            afi.x_norm_f16          = rs.h_norm_f16;
            afi.out_partial_f32     = rs.sublayer_f32;
            afi.k_pool_dev          = lp.k_pool_dev;
            afi.v_pool_dev          = lp.v_pool_dev;
            afi.step_params_dev     = sp_dev;
            afi.block_table_dev     = rs.kv_pools.full_block_table_dev();
            afi.write_slots_dev     = rs.kv_pools.write_slots_dev();
            afi.positions_dev       = is_verify ? rs.positions_dev : nullptr;
            afi.tree_mask_dev       = is_verify ? rs.tree_mask_dev : nullptr;
            afi.T                   = T;
            afi.n_kv                = n_kv;
            afi.pos_base            = pos_base;
            afi.max_n_kv_hint       = n_kv_hint;
            afi.split_k_override    = gemm_split_k_override_;
            afi.fa2_splits_override = (lp.far_k_pool_dev != nullptr) ? 0u : fa2_splits_override;
            afi.lora_hook           = load_cfg_.lora_hook;
            afi.profiler            = (r == 0u) ? &roofline_profiler_ : nullptr;
            afi.peer_push_f16       = use_fused_pp ? &pp : nullptr;
            afi.far_k_pool_dev      = lp.far_k_pool_dev;
            afi.far_v_pool_dev      = lp.far_v_pool_dev;
            afi.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
            afi.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
            if (auto st = layer.attn.forward_local(stream, afi, asb); !st.ok()) return st;
            if (!use_fused_pp) {
                if (auto st = kernels::launch_push_peer_and_signal_f32_to_f16(
                        stream, rs.sublayer_f32, peer.peer_inbox_f32[ib], static_cast<uint64_t>(T) * H,
                        rs.local_done_ctr_dev, peer.peer_signal_dev, sp_dev, phase_id); !st.ok()) {
                    return st;
                }
            }
        }

        void* tap_dst = resolve_tap_dst(
            rs, l, T, capture_taps, capture_header_taps, use_prefill_pinned_taps, prefill_tap_row_offset);

        const bool is_last = (l + 1u == n_layers);
        kernels::MTurnParams mt{};
        mt.residual_f32       = rs.residual_f32;
        mt.delta_f32          = rs.sublayer_f32;
        mt.delta_peer_f16     = rs.peer_inbox_f32[ib];
        mt.local_delta_is_f16 = local_is_f16;
        mt.peer_first_order   = (r == 1u); // Deterministic r0 + r1 sum order!
        mt.wait_signal_dev    = rs.peer_signal_dev;
        mt.wait_phase_id      = phase_id;
        mt.tap_out_f16        = tap_dst;
        mt.step_params_dev    = sp_dev;
        mt.T                  = T;
        mt.H                  = H;
        mt.rms_eps            = spec_.rms_eps;
        if (!is_last) {
            mt.pre_norm_w_f32 = rs.layers[l + 1u].pre_norm_w_f32;
            mt.norm_out_f16   = rs.h_norm_f16;
        } else if (compute_logits && T_lm == T) {
            mt.pre_norm_w_f32 = rs.output_norm_w;
            mt.norm_out_f16   = rs.h_norm_f16;
        }
        if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) return st;
    }

    if (!compute_logits) {
        return core::Status::Ok();
    }

    const uint32_t lm_start = T - T_lm;
    blocks::LmHeadLocalInputs lhi{};
    lhi.residual_f32           = rs.residual_f32 + static_cast<size_t>(lm_start) * H;
    lhi.norm_f16_buf           = static_cast<uint8_t*>(rs.h_norm_f16) +
                                 static_cast<size_t>(lm_start) * H * sizeof(uint16_t);
    lhi.logits_local_f32       = rs.logits_f32;
    lhi.vtopk_local_dev        = rs.vtopk_local_dev;
    lhi.gemm_scratch           = rs.lm_gemm_scratch;
    lhi.gemm_scratch_bytes     = rs.lm_gemm_scratch_b;
    lhi.vtopk_scratch          = rs.vtopk_scratch;
    lhi.vtopk_scratch_bytes    = rs.vtopk_scratch_b;
    lhi.step_params_dev        = sp_dev;
    lhi.grammar_bitmask_dev    = use_grammar ? rs.grammar_mask_dev : nullptr;
    lhi.bitmask_stride_words   = use_grammar ? rs.bitmask_words : 0u;
    lhi.T                      = T_lm;
    lhi.skip_norm              = (T_lm == T);
    lhi.preserve_scaled_logits = load_cfg_.capture_full_logits;
    lhi.split_k_override       = gemm_split_k_override_;
    lhi.lora_hook              = load_cfg_.lora_hook;
    lhi.profiler               = (r == 0u) ? &roofline_profiler_ : nullptr;
    if (auto st = rs.lm_head.forward_local_logits_and_vtopk(stream, lhi); !st.ok()) return st;

    const uint32_t vtopk_phase = n_layers + 1u;
    if (r == 1u) {
        return kernels::launch_signal_peer_u64(stream, peer.peer_signal_dev, sp_dev, vtopk_phase);
    }
    if (auto st = kernels::launch_wait_peer_signal_u64(stream, rs.peer_signal_dev, sp_dev, vtopk_phase); !st.ok()) {
        return st;
    }
    kernels::DfsSampleParams dsp{};
    dsp.vtopk_dev          = merged_vtopk_dev_;
    dsp.draft_tokens_dev   = is_verify ? rs.active_tokens_dev : nullptr;
    dsp.tree_parent_dev    = is_verify ? rs.tree_parent_dev : nullptr;
    dsp.draft_probs_dev    = is_verify ? rs.draft_probs_dev : nullptr;
    dsp.history_tokens_dev = (history_len > 0u) ? rs.history_tokens_dev : nullptr;
    dsp.step_params_dev    = sp_dev;
    dsp.mailbox_dev        = mailbox_.device_ptr();
    dsp.T                  = T_lm;
    dsp.n_nodes            = is_verify ? active_tree_nodes : 1u;
    dsp.history_len        = history_len;
    dsp.temperature        = sampling.temperature;
    dsp.top_k              = sampling.top_k;
    dsp.top_p              = sampling.top_p;
    dsp.min_p              = sampling.min_p;
    dsp.typical_p          = sampling.typical_p;
    dsp.repeat_penalty     = sampling.repeat_penalty;
    dsp.presence_penalty   = sampling.presence_penalty;
    dsp.frequency_penalty  = sampling.frequency_penalty;
    dsp.rng_seed           = sampling.rng_seed;
    dsp.rng_counter        = sampling.rng_counter;
    return blocks::LmHeadBlock::merge_ranks_and_sample(
        stream, rank_vtopk_ptrs_dev_, 2u, merged_vtopk_dev_, dsp);
#endif
}

core::Status NemotronHMoeRunner::record_tp2_p2p_prefill_rank(
    uint32_t r,
    runtime::HipStream& stream,
    uint32_t rec_slot,
    uint32_t T,
    uint32_t T_lm,
    uint32_t pos_base,
    uint32_t n_kv,
    bool compute_logits,
    bool capture_taps,
    bool capture_header_taps,
    bool use_prefill_pinned_taps,
    uint32_t prefill_tap_row_offset,
    const SamplingConfig& sampling,
    uint32_t history_len,
    bool use_grammar,
    uint32_t mid_rec_ckpt_offset,
    uint32_t mid_rec_ckpt_slot) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)r; (void)stream; (void)rec_slot; (void)T; (void)T_lm; (void)pos_base; (void)n_kv;
    (void)compute_logits; (void)capture_taps; (void)capture_header_taps; (void)use_prefill_pinned_taps;
    (void)prefill_tap_row_offset; (void)sampling; (void)history_len; (void)use_grammar;
    (void)mid_rec_ckpt_offset; (void)mid_rec_ckpt_slot;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    auto& rs   = ranks_[r];
    auto& peer = ranks_[1u - r];
    const uint32_t H = spec_.hidden_size;
    const runtime::StepParams* sp_dev = rs.step_params.device_ptr();
    const uint64_t tp_elems = static_cast<uint64_t>(T) * H;
    const bool use_tp_q8    = runtime::should_use_tp_q8_allreduce(2u, T, tp_q8_prefill_threshold_);
    const auto q8_layout    = runtime::compute_tp_q8_slab_layout(tp_elems);
    auto q8_q_ptr = [&](void* base) noexcept -> int8_t* {
        return reinterpret_cast<int8_t*>(static_cast<uint8_t*>(base) + q8_layout.quants_offset);
    };
    auto q8_s_ptr = [&](void* base) noexcept -> uint16_t* {
        return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(base) + q8_layout.scales_offset);
    };

    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            (r == 0u) ? &roofline_profiler_ : nullptr, stream, bench::Phase::Other,
            static_cast<uint64_t>(T) * H * sizeof(float));
        if (auto st = kernels::embed_lookup_repacked(
                stream, rs.W_embd, rs.active_tokens_dev, T, rs.residual_f32, 1.0f); !st.ok()) {
            return st;
        }
        if (load_cfg_.lora_hook != nullptr) {
            if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                    stream, rs.active_tokens_dev, T, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                return lst;
            }
        }
    }
    {
        kernels::MTurnParams mt0{};
        mt0.residual_f32   = rs.residual_f32;
        mt0.pre_norm_w_f32 = rs.layers[0].pre_norm_w_f32;
        mt0.norm_out_f16   = rs.h_norm_f16;
        mt0.T              = T;
        mt0.H              = H;
        mt0.rms_eps        = spec_.rms_eps;
        if (auto st = kernels::launch_m_turn(stream, mt0); !st.ok()) {
            return st;
        }
    }

    const uint32_t n_layers = spec_.n_layers;
    const bool use_fused_pp = (load_cfg_.lora_hook == nullptr);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        auto& layer = rs.layers[l];
        const uint32_t phase_id = l + 1u;
        const uint32_t ib       = phase_id & 1u;

        kernels::GemmPeerPushQ8  qp8{};
        kernels::GemmPeerPushF16 pp{};
        if (use_tp_q8) {
            qp8.local_dst_q        = q8_q_ptr(rs.local_q8_slab_dev);
            qp8.local_dst_scales   = q8_s_ptr(rs.local_q8_slab_dev);
            qp8.peer_dst_q         = q8_q_ptr(peer.peer_inbox_f32[ib]);
            qp8.peer_dst_scales    = q8_s_ptr(peer.peer_inbox_f32[ib]);
            qp8.local_done_counter = rs.local_done_ctr_dev;
            qp8.peer_signal_dev    = peer.peer_signal_dev;
            qp8.step_params_dev    = sp_dev;
            qp8.phase_id           = phase_id;
        } else {
            pp.peer_dst_f16       = peer.peer_inbox_f32[ib];
            pp.local_done_counter = rs.local_done_ctr_dev;
            pp.peer_signal_dev    = peer.peer_signal_dev;
            pp.step_params_dev    = sp_dev;
            pp.phase_id           = phase_id;
            pp.local_also_f16     = false;
        }

        if (layer.kind == LayerKind::Mamba2) {
            const auto& mcfg = layer.recurrent.config().mamba;
            const size_t proj_b = align_up_256_sz(static_cast<size_t>(T) * mcfg.proj_dim() * sizeof(uint16_t));
            const size_t yn_b   = align_up_256_sz(static_cast<size_t>(T) * mcfg.d_inner() * sizeof(uint16_t));
            const size_t gm_b   = align_up_256_sz(layer.recurrent.required_gemm_scratch_bytes(T, gemm_split_k_override_));
            auto* base          = static_cast<uint8_t*>(rs.sublayer_work_slab);
            blocks::RecurrentScratchBuffers rsb{
                base, base + proj_b, base + proj_b + yn_b, gm_b,
                base + proj_b + yn_b + gm_b, rs.sublayer_work_bytes - (proj_b + yn_b + gm_b)};
            blocks::RecurrentForwardInputs rfi{};
            rfi.x_norm_f16       = rs.h_norm_f16;
            rfi.out_partial_f32  = rs.sublayer_f32;
            rfi.state_pool       = &rs.rec_pool;
            rfi.seq_id           = rec_slot;
            rfi.T                = T;
            rfi.update_state     = true;
            rfi.record_spec_tail = false;
            rfi.max_slab_chunks  = mamba_slab_chunks_;
            rfi.split_k_override = gemm_split_k_override_;
            rfi.lora_hook        = load_cfg_.lora_hook;
            rfi.profiler         = (r == 0u) ? &roofline_profiler_ : nullptr;
            rfi.mid_checkpoint_tokens = mid_rec_ckpt_offset;
            rfi.mid_checkpoint_slot   = mid_rec_ckpt_slot;
            if (use_fused_pp) {
                if (use_tp_q8) rfi.peer_push_q8 = &qp8;
                else           rfi.peer_push_f16 = &pp;
            }
            if (auto st = layer.recurrent.forward_local(stream, rfi, rsb); !st.ok()) return st;
        } else if (layer.kind == LayerKind::Moe) {
            if (auto st = layer.moe.forward_local(
                    stream, rs.h_norm_f16, rs.sublayer_f32, T,
                    rs.sublayer_work_slab, rs.sublayer_work_bytes,
                    load_cfg_.lora_hook, gemm_split_k_override_,
                    (r == 0u) ? &roofline_profiler_ : nullptr,
                    use_tp_q8 ? nullptr : &pp,
                    use_tp_q8 ? &qp8 : nullptr); !st.ok()) {
                return st;
            }
        } else {
            const uint32_t q_dim  = rs.kv_assign.q_head_count * spec_.head_dim;
            const uint32_t kv_dim = rs.kv_assign.kv_head_count * spec_.head_dim;
            const size_t q_b  = align_up_256_sz(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
            const size_t k_b  = align_up_256_sz(static_cast<size_t>(T) * kv_dim * sizeof(uint16_t));
            const size_t v_b  = align_up_256_sz(static_cast<size_t>(T) * kv_dim * sizeof(uint16_t));
            const size_t ao_b = align_up_256_sz(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
            const size_t gm_b = align_up_256_sz(layer.attn.required_gemm_scratch_bytes(T, gemm_split_k_override_));
            auto* base        = static_cast<uint8_t*>(rs.sublayer_work_slab);
            blocks::AttentionScratchBuffers asb{};
            asb.q_f16        = base;
            asb.k_f16        = base + q_b;
            asb.v_f16        = base + q_b + k_b;
            asb.attn_out_f16 = base + q_b + k_b + v_b;
            asb.gemm_scratch = base + q_b + k_b + v_b + ao_b;
            asb.gemm_bytes   = gm_b;
            asb.fa2_scratch  = base + q_b + k_b + v_b + ao_b + gm_b;
            asb.fa2_bytes    = rs.sublayer_work_bytes - (q_b + k_b + v_b + ao_b + gm_b);
            const auto& lp   = rs.kv_pools.layer(layer.sub_index);
            blocks::AttentionForwardInputs afi{};
            afi.x_norm_f16       = rs.h_norm_f16;
            afi.out_partial_f32  = rs.sublayer_f32;
            afi.k_pool_dev       = lp.k_pool_dev;
            afi.v_pool_dev       = lp.v_pool_dev;
            afi.step_params_dev  = sp_dev;
            afi.block_table_dev  = rs.kv_pools.full_block_table_dev();
            afi.write_slots_dev  = rs.kv_pools.write_slots_dev();
            afi.T                = T;
            afi.n_kv             = n_kv;
            afi.pos_base         = pos_base;
            afi.max_n_kv_hint    = n_kv;
            afi.split_k_override = gemm_split_k_override_;
            afi.lora_hook        = load_cfg_.lora_hook;
            afi.profiler         = (r == 0u) ? &roofline_profiler_ : nullptr;
            afi.far_k_pool_dev   = lp.far_k_pool_dev;
            afi.far_v_pool_dev   = lp.far_v_pool_dev;
            afi.far_k_dtype      = load_cfg_.elastic_kv.far_k_dtype;
            afi.far_v_dtype      = load_cfg_.elastic_kv.far_v_dtype;
            if (use_fused_pp) {
                if (use_tp_q8) afi.peer_push_q8 = &qp8;
                else           afi.peer_push_f16 = &pp;
            }
            if (auto st = layer.attn.forward_local(stream, afi, asb); !st.ok()) return st;
        }

        if (!use_fused_pp && layer.kind != LayerKind::Moe) {
            if (use_tp_q8) {
                kernels::PushPeerQ8Params qp{};
                qp.src_f32          = rs.sublayer_f32;
                qp.local_dst_q      = qp8.local_dst_q;
                qp.local_dst_scales = qp8.local_dst_scales;
                qp.peer_dst_q       = qp8.peer_dst_q;
                qp.peer_dst_scales  = qp8.peer_dst_scales;
                qp.count            = tp_elems;
                if (auto st = kernels::launch_push_peer_q8(stream, qp); !st.ok()) return st;
                if (auto st = kernels::launch_signal_peer_u64(stream, peer.peer_signal_dev, sp_dev, phase_id); !st.ok()) return st;
            } else {
                if (auto st = kernels::launch_push_peer_and_signal_f32_to_f16(
                        stream, rs.sublayer_f32, peer.peer_inbox_f32[ib], tp_elems,
                        rs.local_done_ctr_dev, peer.peer_signal_dev, sp_dev, phase_id); !st.ok()) {
                    return st;
                }
            }
        }

        void* tap_dst = resolve_tap_dst(
            rs, l, T, capture_taps, capture_header_taps, use_prefill_pinned_taps, prefill_tap_row_offset);

        const bool is_last = (l + 1u == n_layers);
        kernels::MTurnParams mt{};
        mt.residual_f32     = rs.residual_f32;
        mt.delta_f32        = use_tp_q8 ? nullptr : rs.sublayer_f32;
        mt.delta_peer_f16   = use_tp_q8 ? nullptr : rs.peer_inbox_f32[ib];
        mt.delta_local_q8        = use_tp_q8 ? q8_q_ptr(rs.local_q8_slab_dev) : nullptr;
        mt.delta_local_q8_scales = use_tp_q8 ? q8_s_ptr(rs.local_q8_slab_dev) : nullptr;
        mt.delta_peer_q8         = use_tp_q8 ? q8_q_ptr(rs.peer_inbox_f32[ib]) : nullptr;
        mt.delta_peer_q8_scales  = use_tp_q8 ? q8_s_ptr(rs.peer_inbox_f32[ib]) : nullptr;
        mt.peer_first_order = (r == 1u);
        mt.wait_signal_dev  = rs.peer_signal_dev;
        mt.wait_phase_id    = phase_id;
        mt.tap_out_f16      = tap_dst;
        mt.step_params_dev  = sp_dev;
        mt.T                = T;
        mt.H                = H;
        mt.rms_eps          = spec_.rms_eps;
        if (!is_last) {
            mt.pre_norm_w_f32 = rs.layers[l + 1u].pre_norm_w_f32;
            mt.norm_out_f16   = rs.h_norm_f16;
        } else if (compute_logits && T_lm == T) {
            mt.pre_norm_w_f32 = rs.output_norm_w;
            mt.norm_out_f16   = rs.h_norm_f16;
        }
        if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) return st;
    }

    if (!compute_logits) {
        return core::Status::Ok();
    }

    const uint32_t lm_start = T - T_lm;
    blocks::LmHeadLocalInputs lhi{};
    lhi.residual_f32           = rs.residual_f32 + static_cast<size_t>(lm_start) * H;
    lhi.norm_f16_buf           = static_cast<uint8_t*>(rs.h_norm_f16) +
                                 static_cast<size_t>(lm_start) * H * sizeof(uint16_t);
    lhi.logits_local_f32       = rs.logits_f32;
    lhi.vtopk_local_dev        = rs.vtopk_local_dev;
    lhi.gemm_scratch           = rs.lm_gemm_scratch;
    lhi.gemm_scratch_bytes     = rs.lm_gemm_scratch_b;
    lhi.vtopk_scratch          = rs.vtopk_scratch;
    lhi.vtopk_scratch_bytes    = rs.vtopk_scratch_b;
    lhi.step_params_dev        = sp_dev;
    lhi.grammar_bitmask_dev    = use_grammar ? rs.grammar_mask_dev : nullptr;
    lhi.bitmask_stride_words   = use_grammar ? rs.bitmask_words : 0u;
    lhi.T                      = T_lm;
    lhi.skip_norm              = (T_lm == T);
    lhi.preserve_scaled_logits = load_cfg_.capture_full_logits;
    lhi.split_k_override       = gemm_split_k_override_;
    lhi.lora_hook              = load_cfg_.lora_hook;
    lhi.profiler               = (r == 0u) ? &roofline_profiler_ : nullptr;
    if (auto st = rs.lm_head.forward_local_logits_and_vtopk(stream, lhi); !st.ok()) return st;

    const uint32_t vtopk_phase = n_layers + 1u;
    if (r == 1u) {
        return kernels::launch_signal_peer_u64(stream, peer.peer_signal_dev, sp_dev, vtopk_phase);
    }
    if (auto st = kernels::launch_wait_peer_signal_u64(stream, rs.peer_signal_dev, sp_dev, vtopk_phase); !st.ok()) {
        return st;
    }
    kernels::DfsSampleParams dsp{};
    dsp.vtopk_dev          = merged_vtopk_dev_;
    dsp.history_tokens_dev = (history_len > 0u) ? rs.history_tokens_dev : nullptr;
    dsp.step_params_dev    = sp_dev;
    dsp.mailbox_dev        = mailbox_.device_ptr();
    dsp.T                  = T_lm;
    dsp.n_nodes            = 1u;
    dsp.history_len        = history_len;
    dsp.temperature        = sampling.temperature;
    dsp.top_k              = sampling.top_k;
    dsp.top_p              = sampling.top_p;
    dsp.min_p              = sampling.min_p;
    dsp.typical_p          = sampling.typical_p;
    dsp.repeat_penalty     = sampling.repeat_penalty;
    dsp.presence_penalty   = sampling.presence_penalty;
    dsp.frequency_penalty  = sampling.frequency_penalty;
    dsp.rng_seed           = sampling.rng_seed;
    dsp.rng_counter        = sampling.rng_counter;
    return blocks::LmHeadBlock::merge_ranks_and_sample(
        stream, rank_vtopk_ptrs_dev_, 2u, merged_vtopk_dev_, dsp);
#endif
}

core::Status NemotronHMoeRunner::execute_forward_batch(
    uint32_t seq_id,
    uint32_t rec_slot,
    std::span<const int32_t> tokens,
    uint32_t pos_base,
    uint32_t n_kv_after,
    std::span<const int32_t> full_bt,
    std::span<const int32_t> write_slots,
    std::span<const int32_t> positions,
    std::span<const int32_t> tree_parents,
    std::span<const float> draft_probs,
    std::span<const uint32_t> tree_masks,
    const SamplingConfig& sampling,
    bool is_verify,
    bool capture_taps,
    std::span<const uint32_t> grammar_bitmask,
    std::span<const int32_t> history_tokens,
    uint32_t active_tree_nodes,
    bool compute_logits,
    uint32_t forced_lm_rows,
    bool capture_header_taps,
    bool use_prefill_pinned_taps,
    uint32_t prefill_tap_row_offset,
    uint32_t mid_rec_ckpt_offset,
    uint32_t mid_rec_ckpt_slot) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)seq_id; (void)rec_slot; (void)tokens; (void)pos_base; (void)n_kv_after;
    (void)full_bt; (void)write_slots; (void)positions; (void)tree_parents;
    (void)draft_probs; (void)tree_masks; (void)sampling; (void)is_verify;
    (void)capture_taps; (void)grammar_bitmask; (void)history_tokens;
    (void)active_tree_nodes; (void)compute_logits; (void)forced_lm_rows;
    (void)capture_header_taps; (void)use_prefill_pinned_taps; (void)prefill_tap_row_offset;
    (void)mid_rec_ckpt_offset; (void)mid_rec_ckpt_slot;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    const uint32_t ws   = world_size();
    const uint32_t T    = static_cast<uint32_t>(tokens.size());
    const uint32_t T_lm = compute_logits
                              ? (forced_lm_rows > 0u ? std::min(forced_lm_rows, T)
                                                     : (is_verify ? T : 1u))
                              : 0u;
    const uint64_t next_sq = ++step_seq_;
    const bool use_grammar = compute_logits && !grammar_bitmask.empty();
    const auto pen = resolve_penalty_history_window(
        sampling, history_tokens, ranks_[0].max_history_tokens, compute_logits);
    const uint32_t hist_len = static_cast<uint32_t>(pen.tokens.size());

    // 1. Upload StepParams, KV block tables, active_tokens, and optional verify/grammar/history metadata
    if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rs   = ranks_[r];
            auto& strm = tp_world_.stream(r);
            auto  dg   = runtime::HipDeviceGuard::make(rs.device_id);
            if (!dg.ok()) return dg.status();

            if (rs.meta_upload_pending) {
                if (auto ev_st = rs.meta_upload_done_event.synchronize(); !ev_st.ok()) {
                    return ev_st;
                }
                rs.meta_upload_pending = false;
            }

            if (n_attn_layers_ > 0u) {
                if (auto ust = rs.kv_pools.upload_step_tables_async(strm, full_bt, {}, write_slots); !ust.ok()) {
                    return ust;
                }
            }

            auto* stage = rs.step_staging_pinned_.host_as<uint8_t>();
            // Pack [active_tokens, positions, tree_parents, draft_probs, tree_masks] into ONE contiguous H2D copy!
            if (is_verify) {
                std::memcpy(stage, tokens.data(), tokens.size() * sizeof(int32_t));
                if (!positions.empty()) {
                    std::memcpy(stage + rs.off_positions_b, positions.data(), positions.size() * sizeof(int32_t));
                }
                if (!tree_parents.empty()) {
                    std::memcpy(stage + rs.off_tree_parent_b, tree_parents.data(), tree_parents.size() * sizeof(int32_t));
                }
                if (!draft_probs.empty()) {
                    std::memcpy(stage + rs.off_draft_probs_b, draft_probs.data(), draft_probs.size() * sizeof(float));
                }
                if (!tree_masks.empty()) {
                    std::memcpy(stage + rs.off_tree_mask_b, tree_masks.data(), tree_masks.size() * sizeof(uint32_t));
                }
                const hipError_t err = hipMemcpyAsync(
                    rs.step_meta_block_dev, stage, rs.verify_pack_bytes,
                    hipMemcpyHostToDevice, strm.native_handle());
                if (err != hipSuccess) {
                    return runtime::hip_error_status(err, "NemotronHMoeRunner: verify meta pack H2D", rs.device_id);
                }
            } else {
                const size_t tb = tokens.size() * sizeof(int32_t);
                std::memcpy(stage, tokens.data(), tb);
                const hipError_t err = hipMemcpyAsync(
                    rs.active_tokens_dev, stage, tb, hipMemcpyHostToDevice, strm.native_handle());
                if (err != hipSuccess) {
                    return runtime::hip_error_status(err, "NemotronHMoeRunner: active_tokens H2D", rs.device_id);
                }
            }
            size_t soff = rs.verify_pack_bytes;
            auto stage_copy = [&](void* dst_dev, const void* src, size_t bytes) -> core::Status {
                if (bytes == 0u) return core::Status::Ok();
                std::memcpy(stage + soff, src, bytes);
                const hipError_t err = hipMemcpyAsync(
                    dst_dev, stage + soff, bytes, hipMemcpyHostToDevice, strm.native_handle());
                soff += align_up_256_sz(bytes);
                if (err != hipSuccess) {
                    return runtime::hip_error_status(err, "NemotronHMoeRunner: stage_copy H2D", rs.device_id);
                }
                return core::Status::Ok();
            };
            if (use_grammar) {
                const size_t max_w = static_cast<size_t>(T_lm) * rs.bitmask_words;
                const size_t copy_w = std::min(grammar_bitmask.size(), max_w);
                if (auto st = stage_copy(rs.grammar_mask_dev, grammar_bitmask.data(), copy_w * sizeof(uint32_t)); !st.ok()) return st;
            }
            if (hist_len > 0u) {
                if (auto st = stage_copy(rs.history_tokens_dev, pen.tokens.data(), static_cast<size_t>(hist_len) * sizeof(int32_t)); !st.ok()) return st;
            }

            auto* sp = rs.step_params.host_ptr();
            sp->step_seq           = next_sq;
            sp->pos                = pos_base;
            sp->n_kv               = n_kv_after;
            sp->n_tokens           = T;
            sp->n_slots            = 1u;
            sp->seq_id             = seq_id;
            sp->max_blocks_per_seq = (n_attn_layers_ > 0u) ? rs.kv_pools.max_full_blocks_per_seq() : 0u;
            sp->swa_window         = 0u;
            sp->capture_taps       = capture_taps ? 1u : 0u;
            sp->loop_count         = 1u;
            sp->loop_iter          = 0u;
            sp->temperature        = sampling.temperature;
            sp->top_p              = sampling.top_p;
            sp->min_p              = sampling.min_p;
            sp->top_k              = sampling.top_k;
            sp->typical_p          = sampling.typical_p;
            sp->repeat_penalty     = pen.repeat_penalty;
            sp->presence_penalty   = pen.presence_penalty;
            sp->frequency_penalty  = pen.frequency_penalty;
            sp->history_len        = hist_len;
            sp->rng_seed           = sampling.rng_seed;
            sp->rng_counter        = sampling.rng_counter;
            sp->use_grammar_mask   = use_grammar ? 1u : 0u;
            sp->draft_n_nodes      = is_verify ? active_tree_nodes : 1u;
            sp->kv_block_table_dev = (n_attn_layers_ > 0u) ? rs.kv_pools.full_block_table_dev() : nullptr;
            sp->kv_write_slots_dev = (n_attn_layers_ > 0u) ? rs.kv_pools.write_slots_dev() : nullptr;
            sp->active_tokens_dev  = rs.active_tokens_dev;
            sp->tree_parent_dev    = is_verify ? rs.tree_parent_dev : nullptr;
            sp->tree_mask_dev      = is_verify ? rs.tree_mask_dev : nullptr;
            sp->grammar_mask_dev   = use_grammar ? rs.grammar_mask_dev : nullptr;
            sp->history_tokens_dev = (hist_len > 0u) ? rs.history_tokens_dev : nullptr;
            sp->mailbox_dev        = mailbox_.device_ptr();
            if (auto ust = rs.step_params.upload_async(strm); !ust.ok()) {
                return ust;
            }
            if (auto rec_st = rs.meta_upload_done_event.record(strm); !rec_st.ok()) {
                return rec_st;
            }
            rs.meta_upload_pending = true;
            return core::Status::Ok();
        }); !st.ok()) {
        return st;
    }

    const uint32_t bucket       = n_kv_bucket_for_graph(n_kv_after);
    const uint32_t n_kv_hint    = bucket_max_n_kv(bucket, spec_.max_ctx);
    const uint32_t fa2_splits   = (n_attn_layers_ > 0u)
                                      ? fa2_splits_for_bucket(
                                            is_verify ? T : 1u, n_kv_hint,
                                            ranks_[0].kv_assign.q_head_count, spec_.head_dim,
                                            ranks_[0].device_wgp_count)
                                      : 1u;
    const bool graph_eligible   = graphs_enabled_ && compute_logits && !capture_header_taps &&
                                  !use_prefill_pinned_taps && (mid_rec_ckpt_offset == 0u) &&
                                  (load_cfg_.lora_hook == nullptr) &&
                                  !roofline_profiler_.is_enabled() &&
                                  ((!is_verify && T == 1u) || (is_verify && T <= DraftTree::kMaxNodes));

    // 2. Single-GPU execution (with static HIP Graph capture/replay for decode & verify)
    if (ws == 1u) {
        auto& rs   = ranks_[0];
        auto& strm = tp_world_.stream(0u);
        if (graph_eligible) {
            const uint32_t tag = is_verify ? kGraphTagVerify : kGraphTagDecode1;
            const uint32_t aux = (rec_slot << 8u) | (bucket << 3u) |
                                 (use_grammar ? 4u : 0u) |
                                 (capture_taps ? 1u : 0u);
            const runtime::GraphKey key{tag, T, aux};
            if (auto st = rs.graph_cache.execute_or_capture(
                    key, strm, [&](runtime::HipStream& s) {
                        return record_single_gpu_forward(
                            rs, s, rec_slot, T, T_lm, pos_base, n_kv_after, n_kv_hint, fa2_splits, is_verify,
                            compute_logits, capture_taps, false, false, 0u, sampling, active_tree_nodes,
                            hist_len, use_grammar);
                    }); !st.ok()) {
                return st;
            }
        } else {
            if (auto st = record_single_gpu_forward(
                    rs, strm, rec_slot, T, T_lm, pos_base, n_kv_after,
                    compute_logits ? n_kv_hint : n_kv_after,
                    (T == 1u || is_verify) ? fa2_splits : 0u,
                    is_verify, compute_logits, capture_taps, capture_header_taps, use_prefill_pinned_taps,
                    prefill_tap_row_offset, sampling, active_tree_nodes, hist_len, use_grammar,
                    mid_rec_ckpt_offset, mid_rec_ckpt_slot); !st.ok()) {
                return st;
            }
        }
        strm.flush();
    } else if (tp_p2p_active_ && (T <= DraftTree::kMaxNodes)) {
        // 3. TP=2 BAR1 P2P whole-model fused path (with static HIP Graph capture/replay!)
        const uint32_t tag = is_verify ? kGraphTagTp2Verify : kGraphTagTp2Decode1;
        const uint32_t aux = (rec_slot << 8u) | (bucket << 3u) |
                             (use_grammar ? 4u : 0u) |
                             (capture_taps ? 1u : 0u);
        const runtime::GraphKey key{tag, T, aux};
        const bool fast_hit = graph_eligible &&
                              ranks_[0].graph_cache.contains(key) &&
                              ranks_[1].graph_cache.contains(key);
        if (fast_hit) {
            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& strm = tp_world_.stream(r);
                    auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                    if (!dg.ok()) return dg.status();
                    if (auto gst = ranks_[r].graph_cache.launch_cached(key, strm); !gst.ok()) return gst;
                    strm.flush();
                    return core::Status::Ok();
                }); !st.ok()) {
                return st;
            }
        } else if (graph_eligible) {
            auto cap_fn = [&](uint32_t r) -> core::Status {
                auto& strm = tp_world_.stream(r);
                auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                if (!dg.ok()) return dg.status();
                return ranks_[r].graph_cache.capture_if_missing(
                    key, strm, [&](runtime::HipStream& s) {
                        return record_tp2_p2p_rank(
                            r, s, rec_slot, T, T_lm, pos_base, n_kv_after, n_kv_hint, fa2_splits, is_verify,
                            compute_logits, capture_taps, false, false, 0u, sampling, active_tree_nodes,
                            hist_len, use_grammar);
                    });
            };
            bool ok_cap = tp_world_.config().same_gpu_virtual
                              ? (cap_fn(0u).ok() && cap_fn(1u).ok())
                              : tp_world_.parallel_for_ranks(cap_fn).ok();
            if (ok_cap) {
                if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& strm = tp_world_.stream(r);
                        auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                        if (!dg.ok()) return dg.status();
                        if (auto gst = ranks_[r].graph_cache.launch_cached(key, strm); !gst.ok()) return gst;
                        strm.flush();
                        return core::Status::Ok();
                    }); !st.ok()) {
                    return st;
                }
            } else {
                if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& strm = tp_world_.stream(r);
                        auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                        if (!dg.ok()) return dg.status();
                        auto rst = record_tp2_p2p_rank(
                            r, strm, rec_slot, T, T_lm, pos_base, n_kv_after, n_kv_hint, fa2_splits, is_verify,
                            compute_logits, capture_taps, capture_header_taps, use_prefill_pinned_taps,
                            prefill_tap_row_offset, sampling, active_tree_nodes, hist_len, use_grammar);
                        strm.flush();
                        return rst;
                    }); !st.ok()) {
                    return st;
                }
            }
        } else {
            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& strm = tp_world_.stream(r);
                    auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                    if (!dg.ok()) return dg.status();
                    auto rst = record_tp2_p2p_rank(
                        r, strm, rec_slot, T, T_lm, pos_base, n_kv_after, n_kv_hint, fa2_splits, is_verify,
                        compute_logits, capture_taps, capture_header_taps, use_prefill_pinned_taps,
                        prefill_tap_row_offset, sampling, active_tree_nodes, hist_len, use_grammar,
                        mid_rec_ckpt_offset, mid_rec_ckpt_slot);
                    strm.flush();
                    return rst;
                }); !st.ok()) {
                return st;
            }
        }
    } else if (tp_p2p_active_ && !tp_world_.config().same_gpu_virtual) {
        // 3b. Physical TP=2 BAR1-signaled Prefill (T > 16): single parallel_for_ranks pass, 0 host barriers!
        if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& strm = tp_world_.stream(r);
                auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                if (!dg.ok()) return dg.status();
                auto rst = record_tp2_p2p_prefill_rank(
                    r, strm, rec_slot, T, T_lm, pos_base, n_kv_after,
                    compute_logits, capture_taps, capture_header_taps, use_prefill_pinned_taps,
                    prefill_tap_row_offset, sampling, hist_len, use_grammar,
                    mid_rec_ckpt_offset, mid_rec_ckpt_slot);
                strm.flush();
                return rst;
            }); !st.ok()) {
            return st;
        }
    } else {
        // 4. General N-GPU TP path (supports --tp-same-gpu, Windows multi-GPU, & Q8 AllReduce)
        const uint32_t H = spec_.hidden_size;
        std::vector<float*> partial_ptrs(ws, nullptr);
        for (uint32_t r = 0u; r < ws; ++r) {
            partial_ptrs[r] = ranks_[r].sublayer_f32;
        }
        // Embedding + layer 0 pre-norm
        if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                auto& rs   = ranks_[r];
                auto& strm = tp_world_.stream(r);
                auto  dg   = runtime::HipDeviceGuard::make(rs.device_id);
                if (!dg.ok()) return dg.status();
                if (auto est = kernels::embed_lookup_repacked(
                        strm, rs.W_embd, rs.active_tokens_dev, T, rs.residual_f32, 1.0f); !est.ok()) {
                    return est;
                }
                if (load_cfg_.lora_hook != nullptr) {
                    if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                            strm, rs.active_tokens_dev, T, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) {
                        return lst;
                    }
                }
                kernels::MTurnParams mt0{};
                mt0.residual_f32   = rs.residual_f32;
                mt0.pre_norm_w_f32 = rs.layers[0].pre_norm_w_f32;
                mt0.norm_out_f16   = rs.h_norm_f16;
                mt0.T              = T;
                mt0.H              = H;
                mt0.rms_eps        = spec_.rms_eps;
                return kernels::launch_m_turn(strm, mt0);
            }); !st.ok()) {
            return st;
        }

        const uint32_t n_layers = spec_.n_layers;
        for (uint32_t l = 0u; l < n_layers; ++l) {
            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs    = ranks_[r];
                    auto& strm  = tp_world_.stream(r);
                    auto  dg    = runtime::HipDeviceGuard::make(rs.device_id);
                    if (!dg.ok()) return dg.status();
                    auto& layer = rs.layers[l];
                    if (layer.kind == LayerKind::Mamba2) {
                        const auto& mcfg = layer.recurrent.config().mamba;
                        const size_t proj_b = align_up_256_sz(static_cast<size_t>(T) * mcfg.proj_dim() * sizeof(uint16_t));
                        const size_t yn_b   = align_up_256_sz(static_cast<size_t>(T) * mcfg.d_inner() * sizeof(uint16_t));
                        const size_t gm_b   = align_up_256_sz(layer.recurrent.required_gemm_scratch_bytes(T, gemm_split_k_override_));
                        auto* base          = static_cast<uint8_t*>(rs.sublayer_work_slab);
                        blocks::RecurrentScratchBuffers rsb{
                            base, base + proj_b, base + proj_b + yn_b, gm_b,
                            base + proj_b + yn_b + gm_b, rs.sublayer_work_bytes - (proj_b + yn_b + gm_b)};
                        blocks::RecurrentForwardInputs rfi{};
                        rfi.x_norm_f16       = rs.h_norm_f16;
                        rfi.out_partial_f32  = rs.sublayer_f32;
                        rfi.state_pool       = &rs.rec_pool;
                        rfi.seq_id           = rec_slot;
                        rfi.T                = T;
                        rfi.tree_parents_dev = is_verify ? rs.tree_parent_dev : nullptr;
                        rfi.update_state     = !is_verify;
                        rfi.record_spec_tail = is_verify;
                        rfi.max_slab_chunks  = mamba_slab_chunks_;
                        rfi.split_k_override = gemm_split_k_override_;
                        rfi.lora_hook        = load_cfg_.lora_hook;
                        rfi.profiler         = (r == 0u) ? &roofline_profiler_ : nullptr;
                        rfi.mid_checkpoint_tokens = mid_rec_ckpt_offset;
                        rfi.mid_checkpoint_slot   = mid_rec_ckpt_slot;
                        return layer.recurrent.forward_local(strm, rfi, rsb);
                    }
                    if (layer.kind == LayerKind::Moe) {
                        int32_t* mirror_dev =
                            (rs.dynamic_moe_cache_active && T <= rs.router_mirror_max_t &&
                             rs.router_ids_mirror_pinned_.valid())
                                ? (rs.router_ids_mirror_pinned_.device_as<int32_t>() +
                                   static_cast<size_t>(layer.sub_index) * rs.router_mirror_max_t * expert_used_count_)
                                : nullptr;
                        return layer.moe.forward_local(
                            strm, rs.h_norm_f16, rs.sublayer_f32, T,
                            rs.sublayer_work_slab, rs.sublayer_work_bytes,
                            load_cfg_.lora_hook, gemm_split_k_override_,
                            (r == 0u) ? &roofline_profiler_ : nullptr,
                            nullptr, nullptr, mirror_dev);
                    }
                    const uint32_t q_dim  = rs.kv_assign.q_head_count * spec_.head_dim;
                    const uint32_t kv_dim = rs.kv_assign.kv_head_count * spec_.head_dim;
                    const size_t q_b  = align_up_256_sz(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
                    const size_t k_b  = align_up_256_sz(static_cast<size_t>(T) * kv_dim * sizeof(uint16_t));
                    const size_t v_b  = align_up_256_sz(static_cast<size_t>(T) * kv_dim * sizeof(uint16_t));
                    const size_t ao_b = align_up_256_sz(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
                    const size_t gm_b = align_up_256_sz(layer.attn.required_gemm_scratch_bytes(T, gemm_split_k_override_));
                    auto* base        = static_cast<uint8_t*>(rs.sublayer_work_slab);
                    blocks::AttentionScratchBuffers asb{};
                    asb.q_f16        = base;
                    asb.k_f16        = base + q_b;
                    asb.v_f16        = base + q_b + k_b;
                    asb.attn_out_f16 = base + q_b + k_b + v_b;
                    asb.gemm_scratch = base + q_b + k_b + v_b + ao_b;
                    asb.gemm_bytes   = gm_b;
                    asb.fa2_scratch  = base + q_b + k_b + v_b + ao_b + gm_b;
                    asb.fa2_bytes    = rs.sublayer_work_bytes - (q_b + k_b + v_b + ao_b + gm_b);
                    const auto& lp   = rs.kv_pools.layer(layer.sub_index);
                    blocks::AttentionForwardInputs afi{};
                    afi.x_norm_f16          = rs.h_norm_f16;
                    afi.out_partial_f32     = rs.sublayer_f32;
                    afi.k_pool_dev          = lp.k_pool_dev;
                    afi.v_pool_dev          = lp.v_pool_dev;
                    afi.step_params_dev     = rs.step_params.device_ptr();
                    afi.block_table_dev     = rs.kv_pools.full_block_table_dev();
                    afi.write_slots_dev     = rs.kv_pools.write_slots_dev();
                    afi.positions_dev       = is_verify ? rs.positions_dev : nullptr;
                    afi.tree_mask_dev       = is_verify ? rs.tree_mask_dev : nullptr;
                    afi.T                   = T;
                    afi.n_kv                = n_kv_after;
                    afi.pos_base            = pos_base;
                    afi.max_n_kv_hint       = n_kv_after;
                    afi.split_k_override    = gemm_split_k_override_;
                    afi.lora_hook           = load_cfg_.lora_hook;
                    afi.profiler            = (r == 0u) ? &roofline_profiler_ : nullptr;
                    afi.far_k_pool_dev      = lp.far_k_pool_dev;
                    afi.far_v_pool_dev      = lp.far_v_pool_dev;
                    afi.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
                    afi.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
                    return layer.attn.forward_local(strm, afi, asb);
                }); !st.ok()) {
                return st;
            }

            if (auto st = blocks::MoeBlock::allreduce_output(
                    tp_world_, partial_ptrs, T, H, tp_q8_prefill_threshold_); !st.ok()) {
                return st;
            }

            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs   = ranks_[r];
                    auto& strm = tp_world_.stream(r);
                    auto  dg   = runtime::HipDeviceGuard::make(rs.device_id);
                    if (!dg.ok()) return dg.status();
                    void* tap_dst = resolve_tap_dst(
                        rs, l, T, capture_taps, capture_header_taps, use_prefill_pinned_taps, prefill_tap_row_offset);
                    const bool is_last = (l + 1u == n_layers);
                    kernels::MTurnParams mt{};
                    mt.residual_f32    = rs.residual_f32;
                    mt.delta_f32       = rs.sublayer_f32;
                    mt.tap_out_f16     = tap_dst;
                    mt.step_params_dev = rs.step_params.device_ptr();
                    mt.T               = T;
                    mt.H               = H;
                    mt.rms_eps         = spec_.rms_eps;
                    if (!is_last) {
                        mt.pre_norm_w_f32 = rs.layers[l + 1u].pre_norm_w_f32;
                        mt.norm_out_f16   = rs.h_norm_f16;
                    } else if (compute_logits && T_lm == T) {
                        mt.pre_norm_w_f32 = rs.output_norm_w;
                        mt.norm_out_f16   = rs.h_norm_f16;
                    }
                    return kernels::launch_m_turn(strm, mt);
                }); !st.ok()) {
                return st;
            }
        }

        if (compute_logits) {
            const uint32_t lm_start = T - T_lm;
            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs   = ranks_[r];
                    auto& strm = tp_world_.stream(r);
                    auto  dg   = runtime::HipDeviceGuard::make(rs.device_id);
                    if (!dg.ok()) return dg.status();
                    blocks::LmHeadLocalInputs lhi{};
                    lhi.residual_f32           = rs.residual_f32 + static_cast<size_t>(lm_start) * H;
                    lhi.norm_f16_buf           = static_cast<uint8_t*>(rs.h_norm_f16) +
                                                 static_cast<size_t>(lm_start) * H * sizeof(uint16_t);
                    lhi.logits_local_f32       = rs.logits_f32;
                    lhi.vtopk_local_dev        = rs.vtopk_local_dev;
                    lhi.gemm_scratch           = rs.lm_gemm_scratch;
                    lhi.gemm_scratch_bytes     = rs.lm_gemm_scratch_b;
                    lhi.vtopk_scratch          = rs.vtopk_scratch;
                    lhi.vtopk_scratch_bytes    = rs.vtopk_scratch_b;
                    lhi.step_params_dev        = rs.step_params.device_ptr();
                    lhi.grammar_bitmask_dev    = use_grammar ? rs.grammar_mask_dev : nullptr;
                    lhi.bitmask_stride_words   = use_grammar ? rs.bitmask_words : 0u;
                    lhi.T                      = T_lm;
                    lhi.skip_norm              = (T_lm == T);
                    lhi.preserve_scaled_logits = load_cfg_.capture_full_logits;
                    lhi.split_k_override       = gemm_split_k_override_;
                    lhi.lora_hook              = load_cfg_.lora_hook;
                    lhi.profiler               = (r == 0u) ? &roofline_profiler_ : nullptr;
                    if (auto lst = rs.lm_head.forward_local_logits_and_vtopk(strm, lhi); !lst.ok()) return lst;
                    return rs.vtopk_ready_event.record(strm);
                }); !st.ok()) {
                return st;
            }

            auto& s0 = tp_world_.stream(0u);
            auto  dg = runtime::HipDeviceGuard::make(ranks_[0].device_id);
            if (!dg.ok()) return dg.status();
            for (uint32_t r = 1u; r < ws; ++r) {
                if (auto st = s0.wait(ranks_[r].vtopk_ready_event); !st.ok()) return st;
            }
            kernels::DfsSampleParams dsp{};
            dsp.vtopk_dev          = merged_vtopk_dev_;
            dsp.draft_tokens_dev   = is_verify ? ranks_[0].active_tokens_dev : nullptr;
            dsp.tree_parent_dev    = is_verify ? ranks_[0].tree_parent_dev : nullptr;
            dsp.draft_probs_dev    = is_verify ? ranks_[0].draft_probs_dev : nullptr;
            dsp.history_tokens_dev = (hist_len > 0u) ? ranks_[0].history_tokens_dev : nullptr;
            dsp.step_params_dev    = ranks_[0].step_params.device_ptr();
            dsp.mailbox_dev        = mailbox_.device_ptr();
            dsp.T                  = T_lm;
            dsp.n_nodes            = is_verify ? active_tree_nodes : 1u;
            dsp.history_len        = hist_len;
            dsp.temperature        = sampling.temperature;
            dsp.top_k              = sampling.top_k;
            dsp.top_p              = sampling.top_p;
            dsp.min_p              = sampling.min_p;
            dsp.typical_p          = sampling.typical_p;
            dsp.repeat_penalty     = sampling.repeat_penalty;
            dsp.presence_penalty   = sampling.presence_penalty;
            dsp.frequency_penalty  = sampling.frequency_penalty;
            dsp.rng_seed           = sampling.rng_seed;
            dsp.rng_counter        = sampling.rng_counter;
            if (auto st = blocks::LmHeadBlock::merge_ranks_and_sample(
                    s0, rank_vtopk_ptrs_dev_, ws, merged_vtopk_dev_, dsp); !st.ok()) {
                return st;
            }
            s0.flush();
        }
    }

    // 5. Wait for coherent mailbox completion when computing logits, or sync streams on
    //    intermediate prefill chunks so the next chunk never clobbers shared pinned staging/StepParams!
    if (compute_logits) {
        if (auto st = mailbox_.wait_for_seq(
                next_sq, std::chrono::milliseconds(60000), &tp_world_.stream(0u)); !st.ok()) {
            return st;
        }
        update_dynamic_expert_caches_async(T);
        if (roofline_profiler_.is_enabled()) {
            roofline_profiler_.flush_gpu_events();
        }
        if (load_cfg_.capture_full_logits) {
            if (auto st = gather_full_logits_from_ranks(T_lm); !st.ok()) {
                return st;
            }
        }
    } else {
        if (auto st = tp_world_.synchronize_all(); !st.ok()) {
            return st;
        }
        if (roofline_profiler_.is_enabled()) {
            roofline_profiler_.flush_gpu_events();
        }
    }
    return core::Status::Ok();
#endif
}

core::Status NemotronHMoeRunner::gather_full_logits_from_ranks(uint32_t T_lm) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)T_lm;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    if (!loaded_ || T_lm == 0u) {
        return core::Status::Ok();
    }
    const uint32_t V = spec_.vocab_size;
    last_logits_f32_.resize(V);
    const size_t last_row = static_cast<size_t>(T_lm - 1u);
    for (uint32_t r = 0u; r < world_size(); ++r) {
        const auto& rs = ranks_[r];
        const uint32_t v_local  = static_cast<uint32_t>(rs.vocab_shard.count());
        const uint32_t v_offset = static_cast<uint32_t>(rs.vocab_shard.start);
        auto dg = runtime::HipDeviceGuard::make(rs.device_id);
        if (!dg.ok()) return dg.status();
        if (auto st = tp_world_.stream(r).synchronize(); !st.ok()) return st;
        const hipError_t err = hipMemcpy(
            last_logits_f32_.data() + v_offset,
            rs.logits_f32 + last_row * v_local,
            static_cast<size_t>(v_local) * sizeof(float),
            hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "NemotronHMoeRunner: gather_full_logits D2H", rs.device_id);
        }
    }
    return core::Status::Ok();
#endif
}

core::Status NemotronHMoeRunner::compact_kv_tail_all_ranks(
    uint32_t base_slot,
    std::span<const int32_t> full_bt,
    std::span<const int32_t> accepted_slots) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)base_slot; (void)full_bt; (void)accepted_slots;
    return core::Status::Ok();
#else
    if (n_attn_layers_ == 0u || accepted_slots.empty() ||
        kernels::kv_compact_tail_is_noop(accepted_slots)) {
        return core::Status::Ok();
    }
    if (accepted_slots.size() > DraftTree::kMaxNodes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "NemotronHMoeRunner::compact_kv_tail_all_ranks: accepted_slots exceeds kMaxNodes");
    }
    for (uint32_t i = 0u; i < static_cast<uint32_t>(accepted_slots.size()); ++i) {
        const int32_t s = accepted_slots[i];
        const uint32_t dst_blk = (base_slot + i) / kernels::kKvBlockSize;
        if (s < 0 ||
            ((base_slot + static_cast<uint32_t>(s)) / kernels::kKvBlockSize) >= full_bt.size() ||
            dst_blk >= full_bt.size()) {
            (void)core::log_diag_error(
                "engine", "nemotron_h_moe", "Out-of-bounds slot in KV tail compaction",
                "base_slot=" + std::to_string(base_slot) + " i=" + std::to_string(i) +
                    " accepted_slot=" + std::to_string(s) +
                    " full_bt_size=" + std::to_string(full_bt.size()),
                "Aborting compaction before GPU launch to prevent illegal memory access.");
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "NemotronHMoeRunner::compact_kv_tail_all_ranks: accepted_slot out of full_bt bounds");
        }
    }
    ++kv_compact_launches_;
    return tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
        auto& rs   = ranks_[r];
        auto& strm = tp_world_.stream(r);
        auto  dg   = runtime::HipDeviceGuard::make(rs.device_id);
        if (!dg.ok()) return dg.status();
        if (rs.meta_upload_pending) {
            if (auto ev_st = rs.meta_upload_done_event.synchronize(); !ev_st.ok()) {
                return ev_st;
            }
            rs.meta_upload_pending = false;
        }
        if (auto st = rs.kv_pools.upload_step_tables_async(strm, full_bt, {}, {}); !st.ok()) {
            return st;
        }
        auto* stage = rs.compact_slots_pinned_.host_as<int32_t>();
        std::memcpy(stage, accepted_slots.data(), accepted_slots.size() * sizeof(int32_t));
        const hipError_t err = hipMemcpyAsync(
            rs.accepted_slots_dev, stage, accepted_slots.size() * sizeof(int32_t),
            hipMemcpyHostToDevice, strm.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "NemotronHMoeRunner: accepted_slots H2D", rs.device_id);
        }
        if (auto rec_st = rs.meta_upload_done_event.record(strm); !rec_st.ok()) {
            return rec_st;
        }
        rs.meta_upload_pending = true;
        kernels::KvCompactTailBatchedParams kp{};
        kp.layers_dev         = rs.kv_compact_descs_dev;
        kp.accepted_slots_dev = rs.accepted_slots_dev;
        kp.n_layers           = n_attn_layers_;
        kp.base_slot          = base_slot;
        kp.accepted_count     = static_cast<uint32_t>(accepted_slots.size());
        kp.n_head_kv          = rs.kv_assign.kv_head_count;
        kp.head_dim           = spec_.head_dim;
        kp.k_dtype            = load_cfg_.kv_k_dtype;
        kp.v_dtype            = load_cfg_.kv_v_dtype;
        return kernels::launch_kv_compact_tail_batched(strm, kp);
    });
#endif
}

core::Status NemotronHMoeRunner::commit_rec_tail_all_ranks(
    uint32_t rec_slot,
    std::span<const int32_t> accepted_slots,
    bool clear_spec_tail) {
    if (n_mamba_layers_ == 0u || accepted_slots.empty()) {
        return core::Status::Ok();
    }
    return tp_world_.parallel_for_ranks([&](uint32_t r) {
        return ranks_[r].rec_pool.commit_accepted_async(
            tp_world_.stream(r), rec_slot, accepted_slots,
            ranks_[r].sublayer_work_slab, ranks_[r].sublayer_work_bytes,
            clear_spec_tail);
    });
}

core::Status NemotronHMoeRunner::save_rec_checkpoint_all_ranks(
    uint32_t seq_id,
    uint32_t rec_slot,
    uint32_t token_len,
    bool pin_prompt_slot) {
    if (n_mamba_layers_ == 0u) {
        return core::Status::Ok();
    }
    auto& ring = seq_ckpt_ring_[seq_id];
    const uint32_t ckpt_slot = pin_prompt_slot ? 0u : (ring.prompt_slot_pinned ? 1u : (ring.next_slot & 1u));
    if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) {
            return ranks_[r].rec_pool.save_checkpoint_async(tp_world_.stream(r), rec_slot, ckpt_slot);
        });
        !st.ok()) {
        return st;
    }
    ring.slot_len[ckpt_slot] = token_len;
    if (pin_prompt_slot) {
        ring.prompt_slot_pinned = true;
        ring.next_slot          = 1u;
    } else if (!ring.prompt_slot_pinned) {
        ring.next_slot = ckpt_slot ^ 1u;
    }
    return core::Status::Ok();
}

core::Status NemotronHMoeRunner::commit_rec_tail_and_checkpoint_all_ranks(
    uint32_t seq_id,
    uint32_t rec_slot,
    uint32_t base_len,
    std::span<const int32_t> accepted_slots,
    uint32_t max_ckpt_acc) {
    if (n_mamba_layers_ == 0u || accepted_slots.empty()) {
        return core::Status::Ok();
    }
    const auto allow_it = seq_allow_prefix_cache_.find(seq_id);
    const bool allow_pc = (allow_it != seq_allow_prefix_cache_.end()) && allow_it->second;
    const uint32_t acc  = static_cast<uint32_t>(accepted_slots.size());
    const uint32_t ckpt_acc   = std::min(acc, max_ckpt_acc);
    const uint32_t ckpt_limit = base_len + ckpt_acc;
    const uint32_t k_boundary = (ckpt_limit / kernels::kKvBlockSize) * kernels::kKvBlockSize;
    const uint32_t prev_ckpt  = seq_ckpt_ring_[seq_id].max_len();
    if (allow_pc && k_boundary > base_len && k_boundary > prev_ckpt) {
        const uint32_t first_n = k_boundary - base_len;
        const bool has_rem     = (first_n < acc);
        if (auto st = commit_rec_tail_all_ranks(
                rec_slot, accepted_slots.subspan(0u, first_n), /*clear_spec_tail=*/!has_rem);
            !st.ok()) {
            return st;
        }
        if (auto st = save_rec_checkpoint_all_ranks(seq_id, rec_slot, k_boundary); !st.ok()) {
            return st;
        }
        if (has_rem) {
            return commit_rec_tail_all_ranks(
                rec_slot, accepted_slots.subspan(first_n), /*clear_spec_tail=*/true);
        }
        return core::Status::Ok();
    }
    return commit_rec_tail_all_ranks(rec_slot, accepted_slots, /*clear_spec_tail=*/true);
}

void NemotronHMoeRunner::recycle_recurrent_blob_set(
    std::vector<std::vector<uint8_t>> rank_blobs) noexcept {
    if (rank_blobs.empty()) {
        return;
    }
    if (recurrent_blob_freelist_.size() < max_recurrent_snapshots()) {
        recurrent_blob_freelist_.push_back(std::move(rank_blobs));
    }
}

std::vector<std::vector<uint8_t>> NemotronHMoeRunner::acquire_recurrent_blob_set(const std::string& key) {
    const size_t ws = world_size();
    if (auto existing = recurrent_prefix_cache_.find(key); existing != recurrent_prefix_cache_.end()) {
        auto blobs = std::move(existing->second.rank_blobs);
        recurrent_prefix_cache_.erase(existing);
        blobs.resize(ws);
        return blobs;
    }
    if (!recurrent_blob_freelist_.empty()) {
        auto blobs = std::move(recurrent_blob_freelist_.back());
        recurrent_blob_freelist_.pop_back();
        blobs.resize(ws);
        return blobs;
    }
    const size_t cap = max_recurrent_snapshots();
    if (recurrent_prefix_cache_.size() >= cap && !recurrent_prefix_cache_.empty()) {
        auto victim = recurrent_prefix_cache_.begin();
        for (auto it = recurrent_prefix_cache_.begin(); it != recurrent_prefix_cache_.end(); ++it) {
            if (it->second.lru_tick < victim->second.lru_tick) {
                victim = it;
            }
        }
        auto blobs = std::move(victim->second.rank_blobs);
        recurrent_prefix_cache_.erase(victim);
        blobs.resize(ws);
        return blobs;
    }
    return std::vector<std::vector<uint8_t>>(ws);
}

void NemotronHMoeRunner::put_recurrent_prefix_cache(
    std::string key,
    std::vector<std::vector<uint8_t>> rank_blobs) {
    const size_t cap = max_recurrent_snapshots();
    auto existing = recurrent_prefix_cache_.find(key);
    if (existing != recurrent_prefix_cache_.end()) {
        recycle_recurrent_blob_set(std::move(existing->second.rank_blobs));
        existing->second.rank_blobs = std::move(rank_blobs);
        existing->second.lru_tick   = ++recurrent_prefix_lru_clock_;
        return;
    }
    while (recurrent_prefix_cache_.size() >= cap) {
        auto victim = recurrent_prefix_cache_.begin();
        for (auto it = recurrent_prefix_cache_.begin(); it != recurrent_prefix_cache_.end(); ++it) {
            if (it->second.lru_tick < victim->second.lru_tick) {
                victim = it;
            }
        }
        recycle_recurrent_blob_set(std::move(victim->second.rank_blobs));
        recurrent_prefix_cache_.erase(victim);
    }
    RecurrentPrefixEntry entry{};
    entry.rank_blobs = std::move(rank_blobs);
    entry.lru_tick   = ++recurrent_prefix_lru_clock_;
    recurrent_prefix_cache_.emplace(std::move(key), std::move(entry));
}

core::Status NemotronHMoeRunner::snapshot_recurrent_prefix(
    uint32_t rec_slot,
    std::span<const int32_t> prefix_tokens) {
    if (n_mamba_layers_ == 0u || prefix_tokens.empty() ||
        (prefix_tokens.size() % kernels::kKvBlockSize) != 0u) {
        return core::Status::Ok();
    }
    std::string key = kv::KvPrefixSnapshot::compute_prefix_key_hex(kv_fingerprint_, prefix_tokens);
    std::vector<std::vector<uint8_t>> blobs = acquire_recurrent_blob_set(key);
    if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rs = ranks_[r];
            void* stage = rs.rec_state_pinned_.valid() ? rs.rec_state_pinned_.host_ptr() : nullptr;
            const uint64_t stage_b = rs.rec_state_pinned_.valid() ? rs.rec_state_pinned_.size_bytes() : 0u;
            return rs.rec_pool.export_seq_state_raw_into(
                tp_world_.stream(r), rec_slot, stage, stage_b, blobs[r]);
        }); !st.ok()) {
        recycle_recurrent_blob_set(std::move(blobs));
        return st;
    }
    put_recurrent_prefix_cache(std::move(key), std::move(blobs));
    return core::Status::Ok();
}

core::Status NemotronHMoeRunner::snapshot_recurrent_checkpoint(
    uint32_t rec_slot,
    uint32_t ckpt_slot,
    std::span<const int32_t> prefix_tokens) {
    if (n_mamba_layers_ == 0u || prefix_tokens.empty() ||
        (prefix_tokens.size() % kernels::kKvBlockSize) != 0u) {
        return core::Status::Ok();
    }
    std::string key = kv::KvPrefixSnapshot::compute_prefix_key_hex(kv_fingerprint_, prefix_tokens);
    std::vector<std::vector<uint8_t>> blobs = acquire_recurrent_blob_set(key);
    if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rs = ranks_[r];
            void* stage = rs.rec_state_pinned_.valid() ? rs.rec_state_pinned_.host_ptr() : nullptr;
            const uint64_t stage_b = rs.rec_state_pinned_.valid() ? rs.rec_state_pinned_.size_bytes() : 0u;
            return rs.rec_pool.export_checkpoint_raw_into(
                tp_world_.stream(r), rec_slot, ckpt_slot, stage, stage_b, blobs[r]);
        }); !st.ok()) {
        recycle_recurrent_blob_set(std::move(blobs));
        return st;
    }
    put_recurrent_prefix_cache(std::move(key), std::move(blobs));
    return core::Status::Ok();
}

core::Result<StepOutput> NemotronHMoeRunner::prefill(const ForwardRequest& req) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    }
    if (req.tokens.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner::prefill: empty tokens");
    }
    const uint32_t total_n = static_cast<uint32_t>(req.tokens.size());
    if (total_n > spec_.max_ctx) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "NemotronHMoeRunner::prefill: prompt length (" + std::to_string(total_n) +
                ") exceeds max_ctx (" + std::to_string(spec_.max_ctx) + ")");
    }

    // Release any previous state on this seq_id
    free_seq(req.seq_id);
    auto rec_res = get_or_alloc_rec_slot(req.seq_id);
    if (!rec_res.ok()) return rec_res.status();
    const uint32_t rec_slot = rec_res.value();

    clear_pending_taps();
    const auto t_start = std::chrono::steady_clock::now();

    // 1. Safe hybrid prefix reuse: ONLY reuse length K when BOTH Attention KV blocks AND exact VALREC01 exist!
    uint32_t matched_tokens = 0u;
    if (req.use_prefix_cache && total_n > kernels::kKvBlockSize) {
        const auto mres = prefix_tree_.match_prefix(req.tokens);
        uint32_t max_k  = std::min<uint32_t>(mres.matched_tokens, ((total_n - 1u) / kernels::kKvBlockSize) * kernels::kKvBlockSize);
        while (max_k >= kernels::kKvBlockSize) {
            const auto pref_span = req.tokens.subspan(0u, max_k);
            const std::string key = kv::KvPrefixSnapshot::compute_prefix_key_hex(kv_fingerprint_, pref_span);
            auto it = recurrent_prefix_cache_.find(key);
            if (n_mamba_layers_ == 0u ||
                (it != recurrent_prefix_cache_.end() && it->second.rank_blobs.size() == world_size())) {
                const uint32_t n_blks = max_k / kernels::kKvBlockSize;
                if (auto st = kv_mgr_.attach_prefix(
                        req.seq_id, max_k,
                        std::span<const int32_t>(mres.full_block_ids.data(), n_blks)); st.ok()) {
                    if (n_mamba_layers_ > 0u) {
                        const auto imp_st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                            auto& rs = ranks_[r];
                            void* stage = rs.rec_state_pinned_.valid() ? rs.rec_state_pinned_.host_ptr() : nullptr;
                            const uint64_t stage_b = rs.rec_state_pinned_.valid() ? rs.rec_state_pinned_.size_bytes() : 0u;
                            return rs.rec_pool.import_seq_state_raw(
                                tp_world_.stream(r), rec_slot, it->second.rank_blobs[r], stage, stage_b);
                        });
                        if (!imp_st.ok()) {
                            (void)kv_mgr_.free_seq(req.seq_id);
                            (void)reset_rec_slot_all_ranks(rec_slot);
                            max_k -= kernels::kKvBlockSize;
                            continue;
                        }
                        it->second.lru_tick = ++recurrent_prefix_lru_clock_;
                    }
                    matched_tokens = max_k;
                    prefix_reused_tokens_total_ += matched_tokens;
                    break;
                }
            }
            max_k -= kernels::kKvBlockSize;
        }
    }

    seq_allow_prefix_cache_[req.seq_id]     = req.use_prefix_cache;
    seq_ckpt_ring_[req.seq_id]              = SeqCheckpointRing{};
    seq_last_snap_len_[req.seq_id]          = matched_tokens;
    seq_initial_matched_tokens_[req.seq_id] = matched_tokens;

    const uint32_t n_new = total_n - matched_tokens;
    const bool want_taps = req.capture_taps && (drafter_ != nullptr) && !tap_layer_to_slot_.empty();

    // Optional drafter eviction during long prefills (and clean recovery if a previous
    // evicted prefill was cancelled or ended before its first speculative step).
    bool evicted_for_prefill = false;
    const auto drafter_action = plan_cascade3_prefill_drafter_action(
        want_taps,
        drafter_ != nullptr,
        drafter_ != nullptr && drafter_->is_evicted(),
        load_cfg_.spec_prefill_evict_tokens,
        n_new);
    if (drafter_action != Cascade3PrefillDrafterAction::None) {
        if (drafter_action == Cascade3PrefillDrafterAction::RestoreNow) {
            if (auto st = drafter_->restore_after_prefill(tp_world_.stream(0u), ranks_[0].arena); !st.ok()) {
                return st;
            }
            pending_drafter_restore_ = false;
        }
        drafter_->reset_state();
        (void)drafter_->observe_prompt(req.tokens);
        if (drafter_action == Cascade3PrefillDrafterAction::EvictNow) {
            if (drafter_->evict_for_prefill().ok()) {
                evicted_for_prefill      = true;
                pending_drafter_restore_ = true;
                ++spec_prefill_evict_cycles_;
            }
        } else if (drafter_action == Cascade3PrefillDrafterAction::KeepAlreadyEvicted) {
            evicted_for_prefill      = true;
            pending_drafter_restore_ = true;
        } else {
            evicted_for_prefill = drafter_->is_evicted();
            if (evicted_for_prefill) {
                pending_drafter_restore_ = true;
            }
        }
    }

    // Unified prefix snapshot policy (shared with prefill_slice):
    //   - Hybrid Mamba-2 (n_mamba_layers > 0): never split prompts into an extra (1..15)-token
    //     forward pass or stall TTFT with synchronous host D2H copies; capture 0.06 ms async
    //     in-VRAM checkpoints on natural 16-token boundaries and promote after [DONE].
    const PrefillSliceSnapshotPolicy snap_policy = plan_prefill_slice_snapshot_policy(
        req.use_prefix_cache,
        total_n,
        matched_tokens,
        /*max_slice_tokens=*/0u,
        n_mamba_layers_);
    const uint32_t snap_target = snap_policy.snap_target;

    const bool use_pinned_tap_pool = evicted_for_prefill && !ranks_[0].prefill_tap_bufs_f16.empty();
    const uint32_t tap_tail_cap = want_taps
                                      ? std::min<uint32_t>(
                                            drafter_->tap_tail_window(),
                                            use_pinned_tap_pool ? 2048u : max_tap_tokens_)
                                      : 0u;
    uint32_t tap_window_start =
        (want_taps && tap_tail_cap > 0u && total_n > tap_tail_cap)
            ? (total_n - tap_tail_cap)
            : matched_tokens;
    if (want_taps && load_cfg_.spec_skip_prefill_taps && n_mamba_layers_ > 0u &&
        tap_window_start > matched_tokens && tap_tail_cap >= kernels::kMamba2SsdChunkSize * 2u) {
        // Align tap_window_start up to a 64-token Mamba-2 SSD chunk boundary from matched_tokens
        // so chunked prefill preserves exact Mamba-2 chunking and >256 tail GEMM path bit-identically!
        const uint32_t rel = tap_window_start - matched_tokens;
        const uint32_t aligned_rel =
            ((rel + kernels::kMamba2SsdChunkSize - 1u) / kernels::kMamba2SsdChunkSize) *
            kernels::kMamba2SsdChunkSize;
        if (matched_tokens + aligned_rel < total_n) {
            tap_window_start = matched_tokens + aligned_rel;
        }
    }

    uint32_t cursor          = matched_tokens;
    uint32_t collected_taps  = 0u;
    uint32_t processed_new   = 0u;
    uint32_t tap_pin_cursor  = 0u;

    while (cursor < total_n) {
        uint32_t chunk = std::min<uint32_t>(max_batch_, total_n - cursor);
        if (load_cfg_.ubatch_fit_nkv && chunk > 512u) {
            const uint32_t cur_nkv = cursor + chunk;
            uint32_t fitted = max_batch_;
            if (cur_nkv >= 65536u)      fitted = std::min<uint32_t>(fitted, 1024u);
            else if (cur_nkv >= 16384u) fitted = std::min<uint32_t>(fitted, 2048u);
            if (fitted < chunk) {
                chunk = fitted;
                ++ubatch_fit_invocations_;
                last_prefill_nkv_bucket_    = cur_nkv;
                last_prefill_fitted_ubatch_ = fitted;
            }
        }
        // Land cleanly on snap_target when hybrid prefix caching is enabled
        if (snap_target > cursor && cursor + chunk > snap_target) {
            chunk = snap_target - cursor;
        }
        // Land cleanly on tap_window_start so tail tap ingestion aligns cleanly
        if (want_taps && load_cfg_.spec_skip_prefill_taps && tap_window_start > cursor &&
            cursor + chunk > tap_window_start) {
            chunk = tap_window_start - cursor;
        }
        // If capturing taps into fixed-size tap_bufs_f16 (or pinned buffer), cap chunk to remaining tap capacity
        const bool chunk_in_tap_window = want_taps && (cursor + chunk > tap_window_start);
        if (chunk_in_tap_window && !use_pinned_tap_pool && chunk > max_tap_tokens_) {
            chunk = max_tap_tokens_;
        }
        if (chunk_in_tap_window && use_pinned_tap_pool && tap_pin_cursor + chunk > 2048u) {
            chunk = std::max<uint32_t>(1u, 2048u - tap_pin_cursor);
        }
        if (elastic_kv_ctrl_.enabled() && kv_mgr_.config().has_far_full_pool()) {
            if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
                return dq;
            }
            const uint32_t avail_near = kv_mgr_.reclaimable_full_blocks();
            chunk = kv::compute_elastic_kv_prefill_chunk(chunk, avail_near);
        }

        const bool is_final_chunk = (cursor + chunk == total_n);
        const bool do_tap_chunk   = chunk_in_tap_window &&
                                    (!load_cfg_.spec_skip_prefill_taps || (cursor >= tap_window_start));
        if (want_taps && !do_tap_chunk) {
            ++prefill_taps_skipped_chunks_;
        }

        auto alloc_res = allocate_slots_with_pin_reclaim(req.seq_id, chunk);
        if (!alloc_res.ok()) return alloc_res.status();
        const auto& alloc = alloc_res.value();
        if (auto st = execute_cow_copies(alloc.cow_copies); !st.ok()) return st;

        const bool use_pinned_taps = do_tap_chunk && use_pinned_tap_pool;
        const uint32_t prompt_snap =
            (req.use_prefix_cache && n_mamba_layers_ > 0u && total_n >= kernels::kKvBlockSize)
                ? ((total_n / kernels::kKvBlockSize) * kernels::kKvBlockSize)
                : 0u;
        const bool do_mid_rec_ckpt =
            (prompt_snap > matched_tokens) && (cursor < prompt_snap) && (cursor + chunk > prompt_snap);
        const uint32_t mid_rec_off  = do_mid_rec_ckpt ? (prompt_snap - cursor) : 0u;
        const uint32_t mid_rec_slot = do_mid_rec_ckpt ? 0u : UINT32_MAX;

        if (auto st = execute_forward_batch(
                req.seq_id,
                rec_slot,
                req.tokens.subspan(cursor, chunk),
                alloc.start_pos,
                alloc.new_len,
                alloc.full_block_table,
                alloc.write_slots,
                {}, {}, {}, {},
                req.sampling,
                /*is_verify=*/false,
                /*capture_taps=*/do_tap_chunk,
                is_final_chunk ? req.grammar_bitmask : std::span<const uint32_t>{},
                is_final_chunk ? req.history_tokens : std::span<const int32_t>{},
                /*active_tree_nodes=*/1u,
                /*compute_logits=*/is_final_chunk,
                /*forced_lm_rows=*/0u,
                /*capture_header_taps=*/false,
                /*use_prefill_pinned_taps=*/use_pinned_taps,
                /*prefill_tap_row_offset=*/use_pinned_taps ? tap_pin_cursor : 0u,
                /*mid_rec_ckpt_offset=*/mid_rec_off,
                /*mid_rec_ckpt_slot=*/mid_rec_slot); !st.ok()) {
            return st;
        }

        if (do_mid_rec_ckpt) {
            for (uint32_t r = 0u; r < world_size(); ++r) {
                (void)ranks_[r].rec_pool.mark_checkpoint_valid(rec_slot, mid_rec_slot);
            }
            auto& ring              = seq_ckpt_ring_[req.seq_id];
            ring.slot_len[0]        = prompt_snap;
            ring.prompt_slot_pinned = true;
            ring.next_slot          = 1u;
        }

        cursor        += chunk;
        processed_new += chunk;

        if (elastic_kv_ctrl_.enabled()) {
            if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
                return dq;
            }
        }

        // Record Attention KV + Mamba-2 state without stalling hybrid TTFT:
        //   - Pure attention (sync_snapshot=true): insert block-aligned prefix into radix tree.
        //   - Hybrid Mamba-2 (sync_snapshot=false): save async in-VRAM checkpoint (0.06 ms, ZERO host sync!)
        //     on natural 16-token boundaries and defer host D2H export until promote_decoded_prefix() after [DONE].
        if (snap_policy.sync_snapshot) {
            if (snap_target > matched_tokens && cursor == snap_target) {
                if (auto st = snapshot_recurrent_prefix(rec_slot, req.tokens.subspan(0u, snap_target)); !st.ok()) {
                    return st;
                }
                (void)prefix_tree_.insert_prefix(
                    req.tokens.subspan(0u, snap_target), kv_mgr_.full_block_table(req.seq_id));
                seq_last_snap_len_[req.seq_id] = snap_target;
            }
        } else if (req.use_prefix_cache) {
            const auto snap_it       = seq_last_snap_len_.find(req.seq_id);
            const uint32_t last_snap = (snap_it != seq_last_snap_len_.end()) ? snap_it->second : 0u;
            if (should_save_recurrent_block_checkpoint(
                    n_mamba_layers_, req.use_prefix_cache, cursor,
                    seq_ckpt_ring_[req.seq_id].max_len(), last_snap)) {
                const bool is_prompt_end_snap = (prompt_snap > 0u && cursor == prompt_snap);
                if (auto st = save_rec_checkpoint_all_ranks(
                        req.seq_id, rec_slot, cursor, is_prompt_end_snap); !st.ok()) {
                    return st;
                }
            }
        }

        // Stream captured chunk taps into DFlash2 immediately (if resident) or defer until restore
        if (do_tap_chunk) {
            if (use_pinned_taps) {
                tap_pin_cursor += chunk;
                collected_taps  = tap_pin_cursor;
            } else if (evicted_for_prefill || (drafter_ != nullptr && drafter_->is_evicted())) {
                if (is_final_chunk && chunk <= max_tap_tokens_) {
                    collected_taps = chunk;
                }
            } else if (drafter_ != nullptr) {
                auto tptrs = tap_buffers_dev(0u);
                if (auto st = drafter_->ingest_taps(
                        tp_world_.stream(0u), tptrs.data(),
                        static_cast<uint32_t>(tptrs.size()), chunk, nullptr); !st.ok()) {
                    return st;
                }
            }
        }

        if (req.on_prefill_progress) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_start)
                                  .count();
            req.on_prefill_progress(matched_tokens, processed_new, n_new, ms);
        }
    }

    // If prompt length itself is block-aligned, record it without duplicating natural-boundary checkpoints
    if (req.use_prefix_cache && total_n >= kernels::kKvBlockSize && (total_n % kernels::kKvBlockSize) == 0u) {
        if (snap_policy.sync_snapshot || n_mamba_layers_ == 0u) {
            if (snapshot_recurrent_prefix(rec_slot, req.tokens).ok()) {
                (void)prefix_tree_.insert_prefix(req.tokens, kv_mgr_.full_block_table(req.seq_id));
                seq_last_snap_len_[req.seq_id] = total_n;
            }
        } else {
            const auto snap_it       = seq_last_snap_len_.find(req.seq_id);
            const uint32_t last_snap = (snap_it != seq_last_snap_len_.end()) ? snap_it->second : 0u;
            if (should_save_recurrent_block_checkpoint(
                    n_mamba_layers_, req.use_prefix_cache, total_n,
                    seq_ckpt_ring_[req.seq_id].max_len(), last_snap)) {
                (void)save_rec_checkpoint_all_ranks(req.seq_id, rec_slot, total_n);
            }
        }
    }

    if (evicted_for_prefill && collected_taps > 0u) {
        pending_prefill_tap_tokens_     = collected_taps;
        pending_prefill_tap_seq_id_     = req.seq_id;
        pending_prefill_taps_in_pinned_ = use_pinned_tap_pool;
    }
    if (drafter_ != nullptr && drafter_->is_evicted()) {
        pending_drafter_restore_ = true;
    }

    prefill_tokens_total_ += n_new;
    seq_tokens_[req.seq_id].assign(req.tokens.begin(), req.tokens.end());

    const auto* mb = mailbox_.host_ptr();
    StepOutput out{};
    out.accepted_count        = 1u;
    out.accepted_tokens[0]    = mb->next_anchor_id;
    out.accepted_slots[0]     = 0;
    out.next_token            = mb->next_anchor_id;
    out.prefix_matched_tokens = matched_tokens;
    out.prefilled_tokens      = n_new;
    out.seq_len_after         = kv_mgr_.seq_len(req.seq_id);
    out.step_seq              = mb->completed_seq;
    return out;
}

PrefillSliceSnapshotPolicy plan_prefill_slice_snapshot_policy(
    bool     use_prefix_cache,
    uint32_t total_n,
    uint32_t matched_tokens,
    uint32_t max_slice_tokens,
    uint32_t n_mamba_layers) noexcept {
    (void)max_slice_tokens;
    PrefillSliceSnapshotPolicy out{};
    if (!use_prefix_cache || total_n <= kernels::kKvBlockSize) {
        return out;
    }
    if (n_mamba_layers == 0u) {
        const uint32_t raw_target = ((total_n - 1u) / kernels::kKvBlockSize) * kernels::kKvBlockSize;
        const uint32_t eff_target = (raw_target > matched_tokens) ? raw_target : 0u;
        out.snap_target   = eff_target;
        out.sync_snapshot = true;
        return out;
    }
    // Hybrid Mamba-2 models never split prompts into an extra (1..15)-token forward pass or
    // stall TTFT with synchronous host D2H copies; async 0.06 ms in-VRAM checkpoints are taken
    // on natural 16-token chunk/decode boundaries and promoted after [DONE] into recycled buffers.
    out.snap_target   = 0u;
    out.sync_snapshot = false;
    return out;
}

core::Result<PrefillSliceOutput> NemotronHMoeRunner::prefill_slice(const PrefillSliceRequest& req) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    }
    if (req.full_prompt_tokens.empty()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner::prefill_slice: empty prompt");
    }
    const uint32_t total_n = static_cast<uint32_t>(req.full_prompt_tokens.size());
    if (req.cursor >= total_n || total_n > spec_.max_ctx) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner::prefill_slice: cursor out of range");
    }
    const uint32_t slice_max = (req.max_slice_tokens == 0u) ? (total_n - req.cursor) : req.max_slice_tokens;
    if (req.cursor == 0u && slice_max >= total_n) {
        ForwardRequest f{};
        f.seq_id           = req.seq_id;
        f.tokens           = req.full_prompt_tokens;
        f.sampling         = req.sampling;
        f.capture_taps     = req.capture_taps;
        f.use_prefix_cache = req.use_prefix_cache;
        f.grammar_bitmask  = req.grammar_bitmask;
        f.history_tokens   = req.history_tokens;
        auto pr = prefill(f);
        if (!pr.ok()) return pr.status();
        PrefillSliceOutput out{};
        out.new_cursor            = total_n;
        out.prefix_matched_tokens = pr.value().prefix_matched_tokens;
        out.prefilled_tokens      = pr.value().prefilled_tokens;
        out.completed             = true;
        out.next_token            = pr.value().next_token;
        out.accepted_count        = pr.value().accepted_count;
        out.accepted_tokens       = pr.value().accepted_tokens;
        out.seq_len_after         = pr.value().seq_len_after;
        out.step_seq              = pr.value().step_seq;
        return out;
    }

    uint32_t matched_tokens  = 0u;
    uint32_t initial_matched = 0u;
    uint32_t cursor          = req.cursor;
    uint32_t rec_slot        = 0u;
    if (cursor == 0u) {
        free_seq(req.seq_id);
        auto rr = get_or_alloc_rec_slot(req.seq_id);
        if (!rr.ok()) return rr.status();
        rec_slot = rr.value();
        if (req.use_prefix_cache && total_n > kernels::kKvBlockSize) {
            const auto mres = prefix_tree_.match_prefix(req.full_prompt_tokens);
            uint32_t max_k  = std::min<uint32_t>(mres.matched_tokens, ((total_n - 1u) / kernels::kKvBlockSize) * kernels::kKvBlockSize);
            while (max_k >= kernels::kKvBlockSize) {
                const auto pref_span = req.full_prompt_tokens.subspan(0u, max_k);
                const std::string key = kv::KvPrefixSnapshot::compute_prefix_key_hex(kv_fingerprint_, pref_span);
                auto it = recurrent_prefix_cache_.find(key);
                if (n_mamba_layers_ == 0u ||
                    (it != recurrent_prefix_cache_.end() && it->second.rank_blobs.size() == world_size())) {
                    if (kv_mgr_.attach_prefix(req.seq_id, max_k, std::span<const int32_t>(mres.full_block_ids.data(), max_k / kernels::kKvBlockSize)).ok()) {
                        bool ok_imp = true;
                        if (n_mamba_layers_ > 0u) {
                            const auto imp_st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                                auto& rs = ranks_[r];
                                void* stage = rs.rec_state_pinned_.valid() ? rs.rec_state_pinned_.host_ptr() : nullptr;
                                const uint64_t stage_b = rs.rec_state_pinned_.valid() ? rs.rec_state_pinned_.size_bytes() : 0u;
                                return rs.rec_pool.import_seq_state_raw(
                                    tp_world_.stream(r), rec_slot, it->second.rank_blobs[r], stage, stage_b);
                            });
                            ok_imp = imp_st.ok();
                        }
                        if (ok_imp) {
                            if (n_mamba_layers_ > 0u) {
                                it->second.lru_tick = ++recurrent_prefix_lru_clock_;
                            }
                            matched_tokens = max_k;
                            cursor         = max_k;
                            prefix_reused_tokens_total_ += matched_tokens;
                            break;
                        }
                        (void)kv_mgr_.free_seq(req.seq_id);
                        (void)reset_rec_slot_all_ranks(rec_slot);
                    }
                }
                max_k -= kernels::kKvBlockSize;
            }
        }
        seq_allow_prefix_cache_[req.seq_id]     = req.use_prefix_cache;
        seq_ckpt_ring_[req.seq_id]              = SeqCheckpointRing{};
        seq_last_snap_len_[req.seq_id]          = matched_tokens;
        seq_initial_matched_tokens_[req.seq_id] = matched_tokens;
        initial_matched                         = matched_tokens;
    } else {
        auto rs_opt = find_rec_slot(req.seq_id);
        if (!rs_opt.has_value()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner::prefill_slice: unknown seq_id");
        }
        rec_slot           = *rs_opt;
        const auto init_it = seq_initial_matched_tokens_.find(req.seq_id);
        initial_matched    = (init_it != seq_initial_matched_tokens_.end()) ? init_it->second : 0u;
    }

    const uint32_t target_end = std::min<uint32_t>(total_n, cursor + slice_max);
    const PrefillSliceSnapshotPolicy snap_policy = plan_prefill_slice_snapshot_policy(
        req.use_prefix_cache,
        total_n,
        initial_matched,
        req.max_slice_tokens,
        n_mamba_layers_);
    const uint32_t snap_target = snap_policy.snap_target;
    uint32_t prefilled_now     = 0u;
    while (cursor < target_end) {
        uint32_t chunk = std::min<uint32_t>(max_batch_, target_end - cursor);
        if (snap_target > cursor && cursor + chunk > snap_target) {
            chunk = snap_target - cursor;
        }
        if (elastic_kv_ctrl_.enabled() && kv_mgr_.config().has_far_full_pool()) {
            if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
                return dq;
            }
            const uint32_t avail_near = kv_mgr_.reclaimable_full_blocks();
            chunk = kv::compute_elastic_kv_prefill_chunk(chunk, avail_near);
        }
        const bool is_final  = (cursor + chunk == total_n);
        auto alloc_res       = allocate_slots_with_pin_reclaim(req.seq_id, chunk);
        if (!alloc_res.ok()) return alloc_res.status();
        const auto& alloc = alloc_res.value();
        if (auto st = execute_cow_copies(alloc.cow_copies); !st.ok()) return st;

        const uint32_t prompt_snap =
            (req.use_prefix_cache && n_mamba_layers_ > 0u && total_n >= kernels::kKvBlockSize)
                ? ((total_n / kernels::kKvBlockSize) * kernels::kKvBlockSize)
                : 0u;
        const bool do_mid_rec_ckpt =
            (prompt_snap > initial_matched) && (cursor < prompt_snap) && (cursor + chunk > prompt_snap);
        const uint32_t mid_rec_off  = do_mid_rec_ckpt ? (prompt_snap - cursor) : 0u;
        const uint32_t mid_rec_slot = do_mid_rec_ckpt ? 0u : UINT32_MAX;

        if (auto st = execute_forward_batch(
                req.seq_id, rec_slot, req.full_prompt_tokens.subspan(cursor, chunk),
                alloc.start_pos, alloc.new_len, alloc.full_block_table, alloc.write_slots,
                {}, {}, {}, {}, req.sampling, false, false,
                is_final ? req.grammar_bitmask : std::span<const uint32_t>{},
                is_final ? req.history_tokens : std::span<const int32_t>{},
                1u, is_final, 0u, false, false, 0u, mid_rec_off, mid_rec_slot); !st.ok()) {
            return st;
        }
        if (do_mid_rec_ckpt) {
            for (uint32_t r = 0u; r < world_size(); ++r) {
                (void)ranks_[r].rec_pool.mark_checkpoint_valid(rec_slot, mid_rec_slot);
            }
            auto& ring              = seq_ckpt_ring_[req.seq_id];
            ring.slot_len[0]        = prompt_snap;
            ring.prompt_slot_pinned = true;
            ring.next_slot          = 1u;
        }
        cursor        += chunk;
        prefilled_now += chunk;
        if (elastic_kv_ctrl_.enabled()) {
            if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
                return dq;
            }
        }
        if (snap_policy.sync_snapshot) {
            if (snap_target > 0u && cursor == snap_target) {
                if (snapshot_recurrent_prefix(rec_slot, req.full_prompt_tokens.subspan(0u, snap_target)).ok()) {
                    (void)prefix_tree_.insert_prefix(
                        req.full_prompt_tokens.subspan(0u, snap_target), kv_mgr_.full_block_table(req.seq_id));
                    seq_last_snap_len_[req.seq_id] = snap_target;
                }
            }
        } else if (req.use_prefix_cache) {
            const auto snap_it       = seq_last_snap_len_.find(req.seq_id);
            const uint32_t last_snap = (snap_it != seq_last_snap_len_.end()) ? snap_it->second : 0u;
            if (should_save_recurrent_block_checkpoint(
                    n_mamba_layers_, req.use_prefix_cache, cursor,
                    seq_ckpt_ring_[req.seq_id].max_len(), last_snap)) {
                const bool is_prompt_end_snap = (prompt_snap > 0u && cursor == prompt_snap);
                if (auto st = save_rec_checkpoint_all_ranks(
                        req.seq_id, rec_slot, cursor, is_prompt_end_snap); !st.ok()) {
                    return st;
                }
            }
        }
    }

    prefill_tokens_total_ += prefilled_now;
    PrefillSliceOutput out{};
    out.new_cursor            = cursor;
    out.prefix_matched_tokens = matched_tokens;
    out.prefilled_tokens      = prefilled_now;
    out.completed             = (cursor >= total_n);
    out.seq_len_after         = kv_mgr_.seq_len(req.seq_id);
    if (out.completed) {
        seq_tokens_[req.seq_id].assign(req.full_prompt_tokens.begin(), req.full_prompt_tokens.end());
        if (req.use_prefix_cache && total_n >= kernels::kKvBlockSize && (total_n % kernels::kKvBlockSize) == 0u) {
            if (snap_policy.sync_snapshot || n_mamba_layers_ == 0u) {
                if (snapshot_recurrent_prefix(rec_slot, req.full_prompt_tokens).ok()) {
                    (void)prefix_tree_.insert_prefix(req.full_prompt_tokens, kv_mgr_.full_block_table(req.seq_id));
                    seq_last_snap_len_[req.seq_id] = total_n;
                }
            } else {
                const auto snap_it       = seq_last_snap_len_.find(req.seq_id);
                const uint32_t last_snap = (snap_it != seq_last_snap_len_.end()) ? snap_it->second : 0u;
                if (should_save_recurrent_block_checkpoint(
                        n_mamba_layers_, req.use_prefix_cache, total_n,
                        seq_ckpt_ring_[req.seq_id].max_len(), last_snap)) {
                    (void)save_rec_checkpoint_all_ranks(req.seq_id, rec_slot, total_n);
                }
            }
        }
        const auto* mb         = mailbox_.host_ptr();
        out.next_token         = mb->next_anchor_id;
        out.accepted_count     = 1u;
        out.accepted_tokens[0] = mb->next_anchor_id;
        out.step_seq           = mb->completed_seq;
    }
    return out;
}

core::Result<StepOutput> NemotronHMoeRunner::decode_step(const ForwardRequest& req) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    }
    if (req.tokens.size() != 1u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner::decode_step requires exactly 1 token");
    }
    auto rec_res = get_or_alloc_rec_slot(req.seq_id);
    if (!rec_res.ok()) return rec_res.status();
    const uint32_t rec_slot = rec_res.value();

    auto alloc_res = allocate_slots_with_pin_reclaim(req.seq_id, 1u);
    if (!alloc_res.ok()) return alloc_res.status();
    const auto& alloc = alloc_res.value();
    if (auto st = execute_cow_copies(alloc.cow_copies); !st.ok()) return st;

    {
        runtime::HotLoopGuard guard;
        auto st = execute_forward_batch(
            req.seq_id, rec_slot, req.tokens, alloc.start_pos, alloc.new_len,
            alloc.full_block_table, alloc.write_slots, {}, {}, {}, {},
            req.sampling, /*is_verify=*/false, req.capture_taps,
            req.grammar_bitmask, req.history_tokens, 1u, /*compute_logits=*/true);
        hot_loop_violations_ = guard.violation_count();
        if (!st.ok()) return st;
    }

    ++decode_steps_total_;
    seq_tokens_[req.seq_id].push_back(req.tokens[0]);
    {
        const auto allow_it      = seq_allow_prefix_cache_.find(req.seq_id);
        const bool allow_pc      = (allow_it != seq_allow_prefix_cache_.end()) && allow_it->second;
        const auto snap_it       = seq_last_snap_len_.find(req.seq_id);
        const uint32_t last_snap = (snap_it != seq_last_snap_len_.end()) ? snap_it->second : 0u;
        if (should_save_recurrent_block_checkpoint(
                n_mamba_layers_, allow_pc, alloc.new_len, seq_ckpt_ring_[req.seq_id].max_len(), last_snap)) {
            (void)save_rec_checkpoint_all_ranks(req.seq_id, rec_slot, alloc.new_len);
        }
    }

    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }

    const auto* mb = mailbox_.host_ptr();
    StepOutput out{};
    out.accepted_count     = 1u;
    out.accepted_tokens[0] = mb->next_anchor_id;
    out.accepted_slots[0]  = 0;
    out.next_token         = mb->next_anchor_id;
    out.seq_len_after      = kv_mgr_.seq_len(req.seq_id);
    out.step_seq           = mb->completed_seq;
    return out;
}

core::Status NemotronHMoeRunner::record_single_gpu_batched_decode(
    RankState& rs,
    runtime::HipStream& stream,
    uint32_t B,
    uint32_t max_n_kv_hint,
    uint32_t fa2_splits_override) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)rs; (void)stream; (void)B; (void)max_n_kv_hint; (void)fa2_splits_override;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    const uint32_t H = spec_.hidden_size;
    const runtime::BatchStepParams* bsp_dev = rs.batch_step_params.device_ptr();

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
    {
        kernels::MTurnParams mt0{};
        mt0.residual_f32   = rs.residual_f32;
        mt0.pre_norm_w_f32 = rs.layers[0].pre_norm_w_f32;
        mt0.norm_out_f16   = rs.h_norm_f16;
        mt0.T              = B;
        mt0.H              = H;
        mt0.rms_eps        = spec_.rms_eps;
        if (auto st = kernels::launch_m_turn(stream, mt0); !st.ok()) return st;
    }

    const uint32_t n_layers = spec_.n_layers;
    for (uint32_t l = 0u; l < n_layers; ++l) {
        auto& layer = rs.layers[l];
        if (layer.kind == LayerKind::Mamba2) {
            const auto& mcfg = layer.recurrent.config().mamba;
            const size_t proj_b = align_up_256_sz(static_cast<size_t>(B) * mcfg.proj_dim() * sizeof(uint16_t));
            const size_t yn_b   = align_up_256_sz(static_cast<size_t>(B) * mcfg.d_inner() * sizeof(uint16_t));
            const size_t gm_b   = align_up_256_sz(layer.recurrent.required_gemm_scratch_bytes(B, gemm_split_k_override_));
            auto* base          = static_cast<uint8_t*>(rs.sublayer_work_slab);
            blocks::RecurrentScratchBuffers rsb{
                base, base + proj_b, base + proj_b + yn_b, gm_b,
                base + proj_b + yn_b + gm_b, rs.sublayer_work_bytes - (proj_b + yn_b + gm_b)};
            blocks::RecurrentBatchedForwardInputs rbi{};
            rbi.x_norm_f16       = rs.h_norm_f16;
            rbi.out_partial_f32  = rs.sublayer_f32;
            rbi.seq_ids_dev      = rs.rec_pool.batched_seq_ids_dev();
            rbi.state_pool       = &rs.rec_pool;
            rbi.B                = B;
            rbi.split_k_override = gemm_split_k_override_;
            rbi.lora_hook        = load_cfg_.lora_hook;
            rbi.profiler         = &roofline_profiler_;
            if (auto st = layer.recurrent.forward_local_batched(stream, rbi, rsb); !st.ok()) return st;
        } else if (layer.kind == LayerKind::Moe) {
            int32_t* mirror_dev =
                (rs.dynamic_moe_cache_active && B <= rs.router_mirror_max_t &&
                 rs.router_ids_mirror_pinned_.valid())
                    ? (rs.router_ids_mirror_pinned_.device_as<int32_t>() +
                       static_cast<size_t>(layer.sub_index) * rs.router_mirror_max_t * expert_used_count_)
                    : nullptr;
            if (auto st = layer.moe.forward_local(
                    stream, rs.h_norm_f16, rs.sublayer_f32, B,
                    rs.sublayer_work_slab, rs.sublayer_work_bytes,
                    load_cfg_.lora_hook, gemm_split_k_override_, &roofline_profiler_,
                    nullptr, nullptr, mirror_dev); !st.ok()) {
                return st;
            }
        } else {
            const uint32_t q_dim  = rs.kv_assign.q_head_count * spec_.head_dim;
            const uint32_t kv_dim = rs.kv_assign.kv_head_count * spec_.head_dim;
            const size_t q_b  = align_up_256_sz(static_cast<size_t>(B) * q_dim * sizeof(uint16_t));
            const size_t k_b  = align_up_256_sz(static_cast<size_t>(B) * kv_dim * sizeof(uint16_t));
            const size_t v_b  = align_up_256_sz(static_cast<size_t>(B) * kv_dim * sizeof(uint16_t));
            const size_t ao_b = align_up_256_sz(static_cast<size_t>(B) * q_dim * sizeof(uint16_t));
            const size_t gm_b = align_up_256_sz(layer.attn.required_gemm_scratch_bytes(B, gemm_split_k_override_));
            auto* base        = static_cast<uint8_t*>(rs.sublayer_work_slab);
            blocks::AttentionScratchBuffers asb{};
            asb.q_f16        = base;
            asb.k_f16        = base + q_b;
            asb.v_f16        = base + q_b + k_b;
            asb.attn_out_f16 = base + q_b + k_b + v_b;
            asb.gemm_scratch = base + q_b + k_b + v_b + ao_b;
            asb.gemm_bytes   = gm_b;
            asb.fa2_scratch  = base + q_b + k_b + v_b + ao_b + gm_b;
            asb.fa2_bytes    = rs.sublayer_work_bytes - (q_b + k_b + v_b + ao_b + gm_b);
            const auto& lp   = rs.kv_pools.layer(layer.sub_index);
            blocks::AttentionBatchedForwardInputs abi{};
            abi.x_norm_f16          = rs.h_norm_f16;
            abi.out_partial_f32     = rs.sublayer_f32;
            abi.k_pool_dev          = lp.k_pool_dev;
            abi.v_pool_dev          = lp.v_pool_dev;
            abi.batch_params_dev    = bsp_dev;
            abi.B                   = B;
            abi.max_n_kv_hint       = max_n_kv_hint;
            abi.split_k_override    = gemm_split_k_override_;
            abi.fa2_splits_override = (lp.far_k_pool_dev != nullptr) ? 0u : fa2_splits_override;
            abi.lora_hook           = load_cfg_.lora_hook;
            abi.profiler            = &roofline_profiler_;
            abi.far_k_pool_dev      = lp.far_k_pool_dev;
            abi.far_v_pool_dev      = lp.far_v_pool_dev;
            abi.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
            abi.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
            if (auto st = layer.attn.forward_local_batched(stream, abi, asb); !st.ok()) return st;
        }

        const bool is_last = (l + 1u == n_layers);
        kernels::MTurnParams mt{};
        mt.residual_f32   = rs.residual_f32;
        mt.delta_f32      = rs.sublayer_f32;
        mt.pre_norm_w_f32 = is_last ? rs.output_norm_w : rs.layers[l + 1u].pre_norm_w_f32;
        mt.norm_out_f16   = rs.h_norm_f16;
        mt.T              = B;
        mt.H              = H;
        mt.rms_eps        = spec_.rms_eps;
        if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) return st;
    }

    blocks::LmHeadLocalInputs lhi{};
    lhi.residual_f32           = rs.residual_f32;
    lhi.norm_f16_buf           = rs.h_norm_f16;
    lhi.logits_local_f32       = rs.logits_f32;
    lhi.vtopk_local_dev        = rs.vtopk_local_dev;
    lhi.gemm_scratch           = rs.lm_gemm_scratch;
    lhi.gemm_scratch_bytes     = rs.lm_gemm_scratch_b;
    lhi.vtopk_scratch          = rs.vtopk_scratch;
    lhi.vtopk_scratch_bytes    = rs.vtopk_scratch_b;
    lhi.batch_params_dev       = bsp_dev;
    lhi.T                      = B;
    lhi.skip_norm              = true;
    lhi.preserve_scaled_logits = false;
    lhi.split_k_override       = gemm_split_k_override_;
    lhi.lora_hook              = load_cfg_.lora_hook;
    lhi.profiler               = &roofline_profiler_;
    if (auto st = rs.lm_head.forward_local_logits_and_vtopk(stream, lhi); !st.ok()) return st;

    kernels::BatchSampleParams bsp{};
    bsp.vtopk_dev        = rs.vtopk_local_dev;
    bsp.batch_params_dev = bsp_dev;
    bsp.mailbox_dev      = batch_mailbox_.device_ptr();
    bsp.B                = B;
    return blocks::LmHeadBlock::merge_ranks_and_sample_batch(
        stream, rank_vtopk_ptrs_dev_, 1u, merged_vtopk_dev_, bsp);
#endif
}

core::Status NemotronHMoeRunner::record_tp2_p2p_batched_decode_rank(
    uint32_t r,
    runtime::HipStream& stream,
    uint32_t B,
    uint32_t max_n_kv_hint,
    uint32_t fa2_splits_override) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)r; (void)stream; (void)B; (void)max_n_kv_hint; (void)fa2_splits_override;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    auto& rs   = ranks_[r];
    auto& peer = ranks_[1u - r];
    const uint32_t H = spec_.hidden_size;
    const runtime::StepParams*      sp_dev  = rs.step_params.device_ptr();
    const runtime::BatchStepParams* bsp_dev = rs.batch_step_params.device_ptr();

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
    {
        kernels::MTurnParams mt0{};
        mt0.residual_f32   = rs.residual_f32;
        mt0.pre_norm_w_f32 = rs.layers[0].pre_norm_w_f32;
        mt0.norm_out_f16   = rs.h_norm_f16;
        mt0.T              = B;
        mt0.H              = H;
        mt0.rms_eps        = spec_.rms_eps;
        if (auto st = kernels::launch_m_turn(stream, mt0); !st.ok()) return st;
    }

    const uint32_t n_layers = spec_.n_layers;
    const bool use_fused_pp = (load_cfg_.lora_hook == nullptr);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        auto& layer = rs.layers[l];
        const uint32_t phase_id = l + 1u;
        const uint32_t ib       = phase_id & 1u;
        kernels::GemmPeerPushF16 pp{};
        pp.peer_dst_f16       = peer.peer_inbox_f32[ib];
        pp.local_done_counter = rs.local_done_ctr_dev;
        pp.peer_signal_dev    = peer.peer_signal_dev;
        pp.step_params_dev    = sp_dev;
        pp.phase_id           = phase_id;
        pp.local_also_f16     = false;
        bool local_is_f16     = false;

        if (layer.kind == LayerKind::Mamba2) {
            const auto& mcfg = layer.recurrent.config().mamba;
            const size_t proj_b = align_up_256_sz(static_cast<size_t>(B) * mcfg.proj_dim() * sizeof(uint16_t));
            const size_t yn_b   = align_up_256_sz(static_cast<size_t>(B) * mcfg.d_inner() * sizeof(uint16_t));
            const size_t gm_b   = align_up_256_sz(layer.recurrent.required_gemm_scratch_bytes(B, gemm_split_k_override_));
            auto* base          = static_cast<uint8_t*>(rs.sublayer_work_slab);
            blocks::RecurrentScratchBuffers rsb{
                base, base + proj_b, base + proj_b + yn_b, gm_b,
                base + proj_b + yn_b + gm_b, rs.sublayer_work_bytes - (proj_b + yn_b + gm_b)};
            const bool can_fuse_m = use_fused_pp &&
                                    kernels::can_fuse_gemm_peer_push_f16(
                                        H, mcfg.d_inner(), B, false, gemm_split_k_override_);
            pp.local_also_f16 = can_fuse_m;
            local_is_f16      = can_fuse_m;
            blocks::RecurrentBatchedForwardInputs rbi{};
            rbi.x_norm_f16       = rs.h_norm_f16;
            rbi.out_partial_f32  = rs.sublayer_f32;
            rbi.seq_ids_dev      = rs.rec_pool.batched_seq_ids_dev();
            rbi.state_pool       = &rs.rec_pool;
            rbi.B                = B;
            rbi.split_k_override = gemm_split_k_override_;
            rbi.lora_hook        = load_cfg_.lora_hook;
            rbi.profiler         = (r == 0u) ? &roofline_profiler_ : nullptr;
            rbi.peer_push_f16    = use_fused_pp ? &pp : nullptr;
            if (auto st = layer.recurrent.forward_local_batched(stream, rbi, rsb); !st.ok()) return st;
            if (!use_fused_pp) {
                if (auto st = kernels::launch_push_peer_and_signal_f32_to_f16(
                        stream, rs.sublayer_f32, peer.peer_inbox_f32[ib], static_cast<uint64_t>(B) * H,
                        rs.local_done_ctr_dev, peer.peer_signal_dev, sp_dev, phase_id); !st.ok()) {
                    return st;
                }
            }
        } else if (layer.kind == LayerKind::Moe) {
            int32_t* mirror_dev =
                (rs.dynamic_moe_cache_active && B <= rs.router_mirror_max_t &&
                 rs.router_ids_mirror_pinned_.valid())
                    ? (rs.router_ids_mirror_pinned_.device_as<int32_t>() +
                       static_cast<size_t>(layer.sub_index) * rs.router_mirror_max_t * expert_used_count_)
                    : nullptr;
            if (auto st = layer.moe.forward_local(
                    stream, rs.h_norm_f16, rs.sublayer_f32, B,
                    rs.sublayer_work_slab, rs.sublayer_work_bytes,
                    load_cfg_.lora_hook, gemm_split_k_override_,
                    (r == 0u) ? &roofline_profiler_ : nullptr, &pp, nullptr, mirror_dev); !st.ok()) {
                return st;
            }
        } else {
            const uint32_t q_dim  = rs.kv_assign.q_head_count * spec_.head_dim;
            const uint32_t kv_dim = rs.kv_assign.kv_head_count * spec_.head_dim;
            const size_t q_b  = align_up_256_sz(static_cast<size_t>(B) * q_dim * sizeof(uint16_t));
            const size_t k_b  = align_up_256_sz(static_cast<size_t>(B) * kv_dim * sizeof(uint16_t));
            const size_t v_b  = align_up_256_sz(static_cast<size_t>(B) * kv_dim * sizeof(uint16_t));
            const size_t ao_b = align_up_256_sz(static_cast<size_t>(B) * q_dim * sizeof(uint16_t));
            const size_t gm_b = align_up_256_sz(layer.attn.required_gemm_scratch_bytes(B, gemm_split_k_override_));
            auto* base        = static_cast<uint8_t*>(rs.sublayer_work_slab);
            blocks::AttentionScratchBuffers asb{};
            asb.q_f16        = base;
            asb.k_f16        = base + q_b;
            asb.v_f16        = base + q_b + k_b;
            asb.attn_out_f16 = base + q_b + k_b + v_b;
            asb.gemm_scratch = base + q_b + k_b + v_b + ao_b;
            asb.gemm_bytes   = gm_b;
            asb.fa2_scratch  = base + q_b + k_b + v_b + ao_b + gm_b;
            asb.fa2_bytes    = rs.sublayer_work_bytes - (q_b + k_b + v_b + ao_b + gm_b);
            const bool can_fuse_a = use_fused_pp &&
                                    kernels::can_fuse_gemm_peer_push_f16(
                                        H, q_dim, B, false, gemm_split_k_override_);
            pp.local_also_f16 = can_fuse_a;
            local_is_f16      = can_fuse_a;
            const auto& lp = rs.kv_pools.layer(layer.sub_index);
            blocks::AttentionBatchedForwardInputs abi{};
            abi.x_norm_f16          = rs.h_norm_f16;
            abi.out_partial_f32     = rs.sublayer_f32;
            abi.k_pool_dev          = lp.k_pool_dev;
            abi.v_pool_dev          = lp.v_pool_dev;
            abi.batch_params_dev    = bsp_dev;
            abi.B                   = B;
            abi.max_n_kv_hint       = max_n_kv_hint;
            abi.split_k_override    = gemm_split_k_override_;
            abi.fa2_splits_override = (lp.far_k_pool_dev != nullptr) ? 0u : fa2_splits_override;
            abi.lora_hook           = load_cfg_.lora_hook;
            abi.profiler            = (r == 0u) ? &roofline_profiler_ : nullptr;
            abi.peer_push_f16       = use_fused_pp ? &pp : nullptr;
            abi.far_k_pool_dev      = lp.far_k_pool_dev;
            abi.far_v_pool_dev      = lp.far_v_pool_dev;
            abi.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
            abi.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
            if (auto st = layer.attn.forward_local_batched(stream, abi, asb); !st.ok()) return st;
            if (!use_fused_pp) {
                if (auto st = kernels::launch_push_peer_and_signal_f32_to_f16(
                        stream, rs.sublayer_f32, peer.peer_inbox_f32[ib], static_cast<uint64_t>(B) * H,
                        rs.local_done_ctr_dev, peer.peer_signal_dev, sp_dev, phase_id); !st.ok()) {
                    return st;
                }
            }
        }

        const bool is_last = (l + 1u == n_layers);
        kernels::MTurnParams mt{};
        mt.residual_f32       = rs.residual_f32;
        mt.delta_f32          = rs.sublayer_f32;
        mt.delta_peer_f16     = rs.peer_inbox_f32[ib];
        mt.local_delta_is_f16 = local_is_f16;
        mt.peer_first_order   = (r == 1u);
        mt.wait_signal_dev    = rs.peer_signal_dev;
        mt.wait_phase_id      = phase_id;
        mt.step_params_dev    = sp_dev;
        mt.T                  = B;
        mt.H                  = H;
        mt.rms_eps            = spec_.rms_eps;
        mt.pre_norm_w_f32     = is_last ? rs.output_norm_w : rs.layers[l + 1u].pre_norm_w_f32;
        mt.norm_out_f16       = rs.h_norm_f16;
        if (auto st = kernels::launch_m_turn(stream, mt); !st.ok()) return st;
    }

    blocks::LmHeadLocalInputs lhi{};
    lhi.residual_f32           = rs.residual_f32;
    lhi.norm_f16_buf           = rs.h_norm_f16;
    lhi.logits_local_f32       = rs.logits_f32;
    lhi.vtopk_local_dev        = rs.vtopk_local_dev;
    lhi.gemm_scratch           = rs.lm_gemm_scratch;
    lhi.gemm_scratch_bytes     = rs.lm_gemm_scratch_b;
    lhi.vtopk_scratch          = rs.vtopk_scratch;
    lhi.vtopk_scratch_bytes    = rs.vtopk_scratch_b;
    lhi.batch_params_dev       = bsp_dev;
    lhi.T                      = B;
    lhi.skip_norm              = true;
    lhi.preserve_scaled_logits = false;
    lhi.split_k_override       = gemm_split_k_override_;
    lhi.lora_hook              = load_cfg_.lora_hook;
    lhi.profiler               = (r == 0u) ? &roofline_profiler_ : nullptr;
    if (auto st = rs.lm_head.forward_local_logits_and_vtopk(stream, lhi); !st.ok()) return st;

    const uint32_t vtopk_phase = n_layers + 1u;
    if (r == 1u) {
        return kernels::launch_signal_peer_u64(stream, peer.peer_signal_dev, sp_dev, vtopk_phase);
    }
    if (auto st = kernels::launch_wait_peer_signal_u64(stream, rs.peer_signal_dev, sp_dev, vtopk_phase); !st.ok()) {
        return st;
    }
    kernels::BatchSampleParams bsp{};
    bsp.vtopk_dev        = merged_vtopk_dev_;
    bsp.batch_params_dev = bsp_dev;
    bsp.mailbox_dev      = batch_mailbox_.device_ptr();
    bsp.B                = B;
    return blocks::LmHeadBlock::merge_ranks_and_sample_batch(
        stream, rank_vtopk_ptrs_dev_, 2u, merged_vtopk_dev_, bsp);
#endif
}

core::Result<BatchDecodeOutput> NemotronHMoeRunner::decode_batch(const BatchDecodeRequest& req) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)req;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    }
    if (req.items.empty()) {
        return BatchDecodeOutput{};
    }
    const uint32_t B = static_cast<uint32_t>(req.items.size());
    if (B > max_parallel_slots_) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "NemotronHMoeRunner::decode_batch: batch size exceeds max_parallel_slots");
    }
    if (B == 1u) {
        const auto& it = req.items[0];
        ForwardRequest f{};
        f.seq_id           = it.seq_id;
        const int32_t tok  = it.token_id;
        f.tokens           = std::span<const int32_t>(&tok, 1u);
        f.sampling         = it.sampling;
        f.grammar_bitmask  = it.grammar_bitmask;
        f.history_tokens   = it.history_tokens;
        f.use_prefix_cache = it.use_prefix_cache;
        auto dr = decode_step(f);
        if (!dr.ok()) return dr.status();
        BatchDecodeOutput out{};
        out.next_tokens    = {dr.value().next_token};
        out.seq_lens_after = {dr.value().seq_len_after};
        out.step_seq       = dr.value().step_seq;
        return out;
    }

    const uint32_t ws     = world_size();
    const uint32_t stride = (n_attn_layers_ > 0u) ? ranks_[0].kv_pools.max_full_blocks_per_seq() : 1u;
    std::vector<int32_t>  toks(B, 0);
    std::vector<uint32_t> rec_slots(B, 0u);
    std::vector<int32_t>  packed_bt(static_cast<size_t>(B) * stride, -1);
    std::vector<uint32_t> positions(B, 0u);
    std::vector<uint32_t> seq_lens(B, 0u);
    std::vector<int32_t>  full_wpages(B, 0);
    std::vector<uint32_t> kv_woffs(B, 0u);
    std::vector<runtime::BatchSlotSampleMeta> metas(B);
    std::vector<int32_t>  packed_hist;
    std::vector<uint32_t> packed_gram;
    uint32_t max_seq_len = 0u;

    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }

    for (uint32_t b = 0u; b < B; ++b) {
        const auto& item = req.items[b];
        toks[b]          = item.token_id;
        auto rr = get_or_alloc_rec_slot(item.seq_id);
        if (!rr.ok()) return rr.status();
        rec_slots[b] = rr.value();

        auto alloc_res = allocate_slots_with_pin_reclaim(item.seq_id, 1u);
        if (!alloc_res.ok()) return alloc_res.status();
        const auto& alloc = alloc_res.value();
        if (auto st = execute_cow_copies(alloc.cow_copies); !st.ok()) return st;

        positions[b] = alloc.start_pos;
        seq_lens[b]  = alloc.new_len;
        max_seq_len  = std::max(max_seq_len, alloc.new_len);
        const uint32_t slot = static_cast<uint32_t>(alloc.write_slots[0]);
        const uint32_t lblk = slot / kernels::kKvBlockSize;
        kv_woffs[b]         = slot % kernels::kKvBlockSize;
        full_wpages[b]      = (lblk < alloc.full_block_table.size()) ? alloc.full_block_table[lblk] : 0;
        const size_t n_copy = std::min<size_t>(alloc.full_block_table.size(), stride);
        std::memcpy(packed_bt.data() + static_cast<size_t>(b) * stride,
                    alloc.full_block_table.data(), n_copy * sizeof(int32_t));

        const auto pen = resolve_penalty_history_window(
            item.sampling, item.history_tokens, ranks_[0].max_history_tokens, /*enabled=*/true);
        auto& m             = metas[b];
        m.temperature       = item.sampling.temperature;
        m.top_p             = item.sampling.top_p;
        m.min_p             = item.sampling.min_p;
        m.top_k             = item.sampling.top_k;
        m.repeat_penalty    = pen.repeat_penalty;
        m.frequency_penalty = pen.frequency_penalty;
        m.presence_penalty  = pen.presence_penalty;
        m.typical_p         = item.sampling.typical_p;
        m.rng_seed          = item.sampling.rng_seed;
        m.rng_counter       = item.sampling.rng_counter;
        if (!pen.tokens.empty()) {
            m.history_offset = static_cast<uint32_t>(packed_hist.size());
            m.history_len    = static_cast<uint32_t>(pen.tokens.size());
            packed_hist.insert(packed_hist.end(), pen.tokens.begin(), pen.tokens.end());
        }
        if (!item.grammar_bitmask.empty()) {
            m.use_grammar_mask   = 1u;
            m.grammar_offset_u32 = static_cast<uint32_t>(packed_gram.size());
            const uint32_t bm_w  = ranks_[0].bitmask_words;
            const size_t   base  = packed_gram.size();
            packed_gram.resize(base + bm_w, 0xFFFFFFFFu);
            const size_t copy_w  = std::min<size_t>(item.grammar_bitmask.size(), bm_w);
            std::memcpy(packed_gram.data() + base, item.grammar_bitmask.data(), copy_w * sizeof(uint32_t));
        }
    }
    if (elastic_kv_ctrl_.enabled()) {
        // Refresh full block tables across all B slots in case a later slot triggered Elastic KV migration.
        std::fill(packed_bt.begin(), packed_bt.end(), -1);
        for (uint32_t b = 0u; b < B; ++b) {
            const auto     fbt  = kv_mgr_.full_block_table(req.items[b].seq_id);
            const uint32_t lblk = positions[b] / kernels::kKvBlockSize;
            full_wpages[b]      = (lblk < fbt.size()) ? fbt[lblk] : 0;
            const size_t n_copy = std::min<size_t>(fbt.size(), stride);
            if (n_copy > 0u) {
                std::memcpy(packed_bt.data() + static_cast<size_t>(b) * stride,
                            fbt.data(), n_copy * sizeof(int32_t));
            }
        }
    }

    const uint64_t next_sq    = ++step_seq_;
    const uint32_t bucket     = n_kv_bucket_for_graph(max_seq_len);
    const uint32_t n_kv_hint  = bucket_max_n_kv(bucket, spec_.max_ctx);
    const uint32_t fa2_splits = (n_attn_layers_ > 0u)
                                    ? kernels::select_paged_attention_batched_splits(
                                          B, ranks_[0].kv_assign.q_head_count, spec_.head_dim, n_kv_hint)
                                    : 1u;

    // Upload per-rank BatchStepParams, block tables, tokens, metas, and batched_seq_ids
    if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
            auto& rs   = ranks_[r];
            auto& strm = tp_world_.stream(r);
            auto  dg   = runtime::HipDeviceGuard::make(rs.device_id);
            if (!dg.ok()) return dg.status();

            if (rs.meta_upload_pending) {
                if (auto ev_st = rs.meta_upload_done_event.synchronize(); !ev_st.ok()) {
                    return ev_st;
                }
                rs.meta_upload_pending = false;
            }

            if (n_attn_layers_ > 0u) {
                if (auto ust = rs.kv_pools.upload_batch_tables_async(strm, packed_bt, {}); !ust.ok()) return ust;
            }
            if (n_mamba_layers_ > 0u) {
                if (auto ust = rs.rec_pool.upload_batched_seq_ids_async(strm, rec_slots); !ust.ok()) return ust;
            }

            auto* bs_base = rs.batch_staging_pinned_.host_as<uint8_t>();
            const size_t meta_b = static_cast<size_t>(B) * sizeof(runtime::BatchSlotSampleMeta);
            std::memcpy(bs_base, metas.data(), meta_b);
            hipError_t err = hipMemcpyAsync(rs.batch_meta_dev, bs_base, meta_b, hipMemcpyHostToDevice, strm.native_handle());
            if (err != hipSuccess) return runtime::hip_error_status(err, "decode_batch: meta H2D", rs.device_id);

            const size_t tok_off = align_up_256_sz(static_cast<size_t>(max_parallel_slots_) * sizeof(runtime::BatchSlotSampleMeta));
            std::memcpy(bs_base + tok_off, toks.data(), static_cast<size_t>(B) * sizeof(int32_t));
            err = hipMemcpyAsync(rs.active_tokens_dev, bs_base + tok_off, static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice, strm.native_handle());
            if (err != hipSuccess) return runtime::hip_error_status(err, "decode_batch: toks H2D", rs.device_id);

            auto* stg = rs.step_staging_pinned_.host_as<uint8_t>();
            size_t soff = 0u;
            if (!packed_hist.empty()) {
                const size_t hb = packed_hist.size() * sizeof(int32_t);
                std::memcpy(stg + soff, packed_hist.data(), hb);
                err = hipMemcpyAsync(rs.history_tokens_dev, stg + soff, hb, hipMemcpyHostToDevice, strm.native_handle());
                if (err != hipSuccess) return runtime::hip_error_status(err, "decode_batch: hist H2D", rs.device_id);
                soff += align_up_256_sz(hb);
            }
            if (!packed_gram.empty()) {
                const size_t gb = packed_gram.size() * sizeof(uint32_t);
                std::memcpy(stg + soff, packed_gram.data(), gb);
                err = hipMemcpyAsync(rs.grammar_mask_dev, stg + soff, gb, hipMemcpyHostToDevice, strm.native_handle());
                if (err != hipSuccess) return runtime::hip_error_status(err, "decode_batch: gram H2D", rs.device_id);
            }
            if (auto rec_st = rs.meta_upload_done_event.record(strm); !rec_st.ok()) {
                return rec_st;
            }
            rs.meta_upload_pending = true;

            auto* bsp = rs.batch_step_params.host_ptr();
            bsp->step_seq              = next_sq;
            bsp->batch_size            = B;
            bsp->max_blocks_per_seq    = stride;
            bsp->swa_ring_blocks       = 0u;
            bsp->swa_window            = 0u;
            bsp->full_bt_stride        = stride;
            bsp->swa_bt_stride         = 0u;
            bsp->max_seq_len           = max_seq_len;
            bsp->num_splits_full       = fa2_splits;
            bsp->num_splits_swa        = 1u;
            for (uint32_t b = 0u; b < B; ++b) {
                bsp->positions[b]        = positions[b];
                bsp->seq_lens[b]         = seq_lens[b];
                bsp->full_write_pages[b] = full_wpages[b];
                bsp->swa_write_pages[b]  = 0;
                bsp->kv_write_offsets[b] = kv_woffs[b];
                bsp->full_bt_offsets[b]  = b * stride;
                bsp->swa_bt_offsets[b]   = 0u;
            }
            bsp->full_block_tables_dev = (n_attn_layers_ > 0u) ? rs.kv_pools.batch_full_block_tables_dev() : nullptr;
            bsp->swa_block_tables_dev  = nullptr;
            bsp->active_tokens_dev     = rs.active_tokens_dev;
            bsp->sample_meta_dev       = rs.batch_meta_dev;
            bsp->history_tokens_dev    = packed_hist.empty() ? nullptr : rs.history_tokens_dev;
            bsp->grammar_masks_dev     = packed_gram.empty() ? nullptr : rs.grammar_mask_dev;
            bsp->mailbox_dev           = batch_mailbox_.device_ptr();
            if (tp_p2p_active_) {
                rs.step_params.host_ptr()->step_seq = next_sq;
                if (auto sst = rs.step_params.upload_async(strm); !sst.ok()) return sst;
            }
            return rs.batch_step_params.upload_async(strm);
        }); !st.ok()) {
        return st;
    }

    {
        runtime::HotLoopGuard guard;
        if (ws == 1u) {
            auto& rs   = ranks_[0];
            auto& strm = tp_world_.stream(0u);
            const bool graph_ok = graphs_enabled_ && (load_cfg_.lora_hook == nullptr) && !roofline_profiler_.is_enabled();
            if (graph_ok) {
                const runtime::GraphKey key{kGraphTagBatchDec, B, bucket};
                if (auto st = rs.graph_cache.execute_or_capture(
                        key, strm, [&](runtime::HipStream& s) {
                            return record_single_gpu_batched_decode(rs, s, B, n_kv_hint, fa2_splits);
                        }); !st.ok()) {
                    hot_loop_violations_ = guard.violation_count();
                    return st;
                }
            } else {
                if (auto st = record_single_gpu_batched_decode(rs, strm, B, n_kv_hint, fa2_splits); !st.ok()) {
                    hot_loop_violations_ = guard.violation_count();
                    return st;
                }
            }
            strm.flush();
        } else if (tp_p2p_active_ && B <= DraftTree::kMaxNodes) {
            // Physical TP=2 BAR1 P2P batched decode with whole-model static HIP Graph capture!
            const bool graph_ok = graphs_enabled_ && (load_cfg_.lora_hook == nullptr) && !roofline_profiler_.is_enabled();
            const runtime::GraphKey key{kGraphTagTp2BatchDec, B, bucket};
            const bool fast_hit = graph_ok &&
                                  ranks_[0].graph_cache.contains(key) &&
                                  ranks_[1].graph_cache.contains(key);
            if (fast_hit) {
                if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& strm = tp_world_.stream(r);
                        auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                        if (!dg.ok()) return dg.status();
                        if (auto gst = ranks_[r].graph_cache.launch_cached(key, strm); !gst.ok()) return gst;
                        strm.flush();
                        return core::Status::Ok();
                    }); !st.ok()) {
                    hot_loop_violations_ = guard.violation_count();
                    return st;
                }
            } else if (graph_ok) {
                auto cap_fn = [&](uint32_t r) -> core::Status {
                    auto& strm = tp_world_.stream(r);
                    auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                    if (!dg.ok()) return dg.status();
                    return ranks_[r].graph_cache.capture_if_missing(
                        key, strm, [&](runtime::HipStream& s) {
                            return record_tp2_p2p_batched_decode_rank(r, s, B, n_kv_hint, fa2_splits);
                        });
                };
                const bool ok_cap = tp_world_.config().same_gpu_virtual
                                        ? (cap_fn(0u).ok() && cap_fn(1u).ok())
                                        : tp_world_.parallel_for_ranks(cap_fn).ok();
                if (ok_cap) {
                    if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                            auto& strm = tp_world_.stream(r);
                            auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                            if (!dg.ok()) return dg.status();
                            if (auto gst = ranks_[r].graph_cache.launch_cached(key, strm); !gst.ok()) return gst;
                            strm.flush();
                            return core::Status::Ok();
                        }); !st.ok()) {
                        hot_loop_violations_ = guard.violation_count();
                        return st;
                    }
                } else {
                    if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                            auto& strm = tp_world_.stream(r);
                            auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                            if (!dg.ok()) return dg.status();
                            auto rst = record_tp2_p2p_batched_decode_rank(r, strm, B, n_kv_hint, fa2_splits);
                            strm.flush();
                            return rst;
                        }); !st.ok()) {
                        hot_loop_violations_ = guard.violation_count();
                        return st;
                    }
                }
            } else {
                if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& strm = tp_world_.stream(r);
                        auto  dg   = runtime::HipDeviceGuard::make(ranks_[r].device_id);
                        if (!dg.ok()) return dg.status();
                        auto rst = record_tp2_p2p_batched_decode_rank(r, strm, B, n_kv_hint, fa2_splits);
                        strm.flush();
                        return rst;
                    }); !st.ok()) {
                    hot_loop_violations_ = guard.violation_count();
                    return st;
                }
            }
        } else {
            // Multi-rank batched decode via TpWorld AllReduce
            const uint32_t H = spec_.hidden_size;
            std::vector<float*> partial_ptrs(ws, nullptr);
            for (uint32_t r = 0u; r < ws; ++r) partial_ptrs[r] = ranks_[r].sublayer_f32;

            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs   = ranks_[r];
                    auto& strm = tp_world_.stream(r);
                    auto  dg   = runtime::HipDeviceGuard::make(rs.device_id);
                    if (!dg.ok()) return dg.status();
                    if (auto est = kernels::embed_lookup_repacked(
                            strm, rs.W_embd, rs.active_tokens_dev, B, rs.residual_f32, 1.0f); !est.ok()) return est;
                    if (load_cfg_.lora_hook != nullptr) {
                        if (auto lst = load_cfg_.lora_hook->apply_embedding_delta(
                                strm, rs.active_tokens_dev, B, rs.residual_f32, spec_.hidden_size, spec_.vocab_size); !lst.ok()) return lst;
                    }
                    kernels::MTurnParams mt0{};
                    mt0.residual_f32   = rs.residual_f32;
                    mt0.pre_norm_w_f32 = rs.layers[0].pre_norm_w_f32;
                    mt0.norm_out_f16   = rs.h_norm_f16;
                    mt0.T              = B;
                    mt0.H              = H;
                    mt0.rms_eps        = spec_.rms_eps;
                    return kernels::launch_m_turn(strm, mt0);
                }); !st.ok()) {
                hot_loop_violations_ = guard.violation_count();
                return st;
            }

            const uint32_t n_layers = spec_.n_layers;
            for (uint32_t l = 0u; l < n_layers; ++l) {
                if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& rs    = ranks_[r];
                        auto& strm  = tp_world_.stream(r);
                        auto  dg    = runtime::HipDeviceGuard::make(rs.device_id);
                        if (!dg.ok()) return dg.status();
                        auto& layer = rs.layers[l];
                        if (layer.kind == LayerKind::Mamba2) {
                            const auto& mcfg = layer.recurrent.config().mamba;
                            const size_t proj_b = align_up_256_sz(static_cast<size_t>(B) * mcfg.proj_dim() * sizeof(uint16_t));
                            const size_t yn_b   = align_up_256_sz(static_cast<size_t>(B) * mcfg.d_inner() * sizeof(uint16_t));
                            const size_t gm_b   = align_up_256_sz(layer.recurrent.required_gemm_scratch_bytes(B, gemm_split_k_override_));
                            auto* base          = static_cast<uint8_t*>(rs.sublayer_work_slab);
                            blocks::RecurrentScratchBuffers rsb{
                                base, base + proj_b, base + proj_b + yn_b, gm_b,
                                base + proj_b + yn_b + gm_b, rs.sublayer_work_bytes - (proj_b + yn_b + gm_b)};
                            blocks::RecurrentBatchedForwardInputs rbi{};
                            rbi.x_norm_f16       = rs.h_norm_f16;
                            rbi.out_partial_f32  = rs.sublayer_f32;
                            rbi.seq_ids_dev      = rs.rec_pool.batched_seq_ids_dev();
                            rbi.state_pool       = &rs.rec_pool;
                            rbi.B                = B;
                            rbi.split_k_override = gemm_split_k_override_;
                            rbi.lora_hook        = load_cfg_.lora_hook;
                            return layer.recurrent.forward_local_batched(strm, rbi, rsb);
                        }
                        if (layer.kind == LayerKind::Moe) {
                            return layer.moe.forward_local(
                                strm, rs.h_norm_f16, rs.sublayer_f32, B,
                                rs.sublayer_work_slab, rs.sublayer_work_bytes,
                                load_cfg_.lora_hook, gemm_split_k_override_);
                        }
                        const uint32_t q_dim  = rs.kv_assign.q_head_count * spec_.head_dim;
                        const uint32_t kv_dim = rs.kv_assign.kv_head_count * spec_.head_dim;
                        const size_t q_b  = align_up_256_sz(static_cast<size_t>(B) * q_dim * sizeof(uint16_t));
                        const size_t k_b  = align_up_256_sz(static_cast<size_t>(B) * kv_dim * sizeof(uint16_t));
                        const size_t v_b  = align_up_256_sz(static_cast<size_t>(B) * kv_dim * sizeof(uint16_t));
                        const size_t ao_b = align_up_256_sz(static_cast<size_t>(B) * q_dim * sizeof(uint16_t));
                        const size_t gm_b = align_up_256_sz(layer.attn.required_gemm_scratch_bytes(B, gemm_split_k_override_));
                        auto* base        = static_cast<uint8_t*>(rs.sublayer_work_slab);
                        blocks::AttentionScratchBuffers asb{};
                        asb.q_f16        = base;
                        asb.k_f16        = base + q_b;
                        asb.v_f16        = base + q_b + k_b;
                        asb.attn_out_f16 = base + q_b + k_b + v_b;
                        asb.gemm_scratch = base + q_b + k_b + v_b + ao_b;
                        asb.gemm_bytes   = gm_b;
                        asb.fa2_scratch  = base + q_b + k_b + v_b + ao_b + gm_b;
                        asb.fa2_bytes    = rs.sublayer_work_bytes - (q_b + k_b + v_b + ao_b + gm_b);
                        const auto& lp   = rs.kv_pools.layer(layer.sub_index);
                        blocks::AttentionBatchedForwardInputs abi{};
                        abi.x_norm_f16          = rs.h_norm_f16;
                        abi.out_partial_f32     = rs.sublayer_f32;
                        abi.k_pool_dev          = lp.k_pool_dev;
                        abi.v_pool_dev          = lp.v_pool_dev;
                        abi.batch_params_dev    = rs.batch_step_params.device_ptr();
                        abi.B                   = B;
                        abi.max_n_kv_hint       = n_kv_hint;
                        abi.split_k_override    = gemm_split_k_override_;
                        abi.fa2_splits_override = (lp.far_k_pool_dev != nullptr) ? 0u : fa2_splits;
                        abi.lora_hook           = load_cfg_.lora_hook;
                        abi.far_k_pool_dev      = lp.far_k_pool_dev;
                        abi.far_v_pool_dev      = lp.far_v_pool_dev;
                        abi.far_k_dtype         = load_cfg_.elastic_kv.far_k_dtype;
                        abi.far_v_dtype         = load_cfg_.elastic_kv.far_v_dtype;
                        return layer.attn.forward_local_batched(strm, abi, asb);
                    }); !st.ok()) {
                    hot_loop_violations_ = guard.violation_count();
                    return st;
                }
                if (auto st = blocks::MoeBlock::allreduce_output(tp_world_, partial_ptrs, B, H, 0u); !st.ok()) {
                    hot_loop_violations_ = guard.violation_count();
                    return st;
                }
                if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                        auto& rs   = ranks_[r];
                        auto& strm = tp_world_.stream(r);
                        auto  dg   = runtime::HipDeviceGuard::make(rs.device_id);
                        if (!dg.ok()) return dg.status();
                        const bool is_last = (l + 1u == n_layers);
                        kernels::MTurnParams mt{};
                        mt.residual_f32   = rs.residual_f32;
                        mt.delta_f32      = rs.sublayer_f32;
                        mt.pre_norm_w_f32 = is_last ? rs.output_norm_w : rs.layers[l + 1u].pre_norm_w_f32;
                        mt.norm_out_f16   = rs.h_norm_f16;
                        mt.T              = B;
                        mt.H              = H;
                        mt.rms_eps        = spec_.rms_eps;
                        return kernels::launch_m_turn(strm, mt);
                    }); !st.ok()) {
                    hot_loop_violations_ = guard.violation_count();
                    return st;
                }
            }

            if (auto st = tp_world_.parallel_for_ranks([&](uint32_t r) -> core::Status {
                    auto& rs   = ranks_[r];
                    auto& strm = tp_world_.stream(r);
                    auto  dg   = runtime::HipDeviceGuard::make(rs.device_id);
                    if (!dg.ok()) return dg.status();
                    blocks::LmHeadLocalInputs lhi{};
                    lhi.residual_f32         = rs.residual_f32;
                    lhi.norm_f16_buf         = rs.h_norm_f16;
                    lhi.logits_local_f32     = rs.logits_f32;
                    lhi.vtopk_local_dev      = rs.vtopk_local_dev;
                    lhi.gemm_scratch         = rs.lm_gemm_scratch;
                    lhi.gemm_scratch_bytes   = rs.lm_gemm_scratch_b;
                    lhi.vtopk_scratch        = rs.vtopk_scratch;
                    lhi.vtopk_scratch_bytes  = rs.vtopk_scratch_b;
                    lhi.batch_params_dev     = rs.batch_step_params.device_ptr();
                    lhi.T                    = B;
                    lhi.skip_norm            = true;
                    lhi.split_k_override     = gemm_split_k_override_;
                    lhi.lora_hook            = load_cfg_.lora_hook;
                    if (auto lst = rs.lm_head.forward_local_logits_and_vtopk(strm, lhi); !lst.ok()) return lst;
                    return rs.vtopk_ready_event.record(strm);
                }); !st.ok()) {
                hot_loop_violations_ = guard.violation_count();
                return st;
            }
            auto& s0 = tp_world_.stream(0u);
            auto  dg = runtime::HipDeviceGuard::make(ranks_[0].device_id);
            if (!dg.ok()) return dg.status();
            for (uint32_t r = 1u; r < ws; ++r) {
                if (auto st = s0.wait(ranks_[r].vtopk_ready_event); !st.ok()) return st;
            }
            kernels::BatchSampleParams bsp{};
            bsp.vtopk_dev        = merged_vtopk_dev_;
            bsp.batch_params_dev = ranks_[0].batch_step_params.device_ptr();
            bsp.mailbox_dev      = batch_mailbox_.device_ptr();
            bsp.B                = B;
            if (auto st = blocks::LmHeadBlock::merge_ranks_and_sample_batch(
                    s0, rank_vtopk_ptrs_dev_, ws, merged_vtopk_dev_, bsp); !st.ok()) {
                hot_loop_violations_ = guard.violation_count();
                return st;
            }
            s0.flush();
        }

        auto wst = batch_mailbox_.wait_for_seq(
            next_sq, std::chrono::milliseconds(60000), &tp_world_.stream(0u));
        hot_loop_violations_ = guard.violation_count();
        if (!wst.ok()) return wst;
        update_dynamic_expert_caches_async(B);
        if (roofline_profiler_.is_enabled()) {
            roofline_profiler_.flush_gpu_events();
        }
    }

    ++batched_decode_steps_total_;
    decode_steps_total_ += B;
    const auto* bmb = batch_mailbox_.host_ptr();
    BatchDecodeOutput out{};
    out.next_tokens.resize(B);
    out.seq_lens_after.resize(B);
    out.step_seq = bmb->completed_seq;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t sid    = req.items[b].seq_id;
        out.next_tokens[b]    = bmb->sampled_tokens[b];
        out.seq_lens_after[b] = seq_lens[b];
        seq_tokens_[sid].push_back(req.items[b].token_id);

        const auto allow_it      = seq_allow_prefix_cache_.find(sid);
        const bool allow_pc      = (allow_it != seq_allow_prefix_cache_.end()) && allow_it->second;
        const auto snap_it       = seq_last_snap_len_.find(sid);
        const uint32_t last_snap = (snap_it != seq_last_snap_len_.end()) ? snap_it->second : 0u;
        if (should_save_recurrent_block_checkpoint(
                n_mamba_layers_, allow_pc, seq_lens[b], seq_ckpt_ring_[sid].max_len(), last_snap)) {
            (void)save_rec_checkpoint_all_ranks(sid, rec_slots[b], seq_lens[b]);
        } else if (n_mamba_layers_ == 0u && allow_pc &&
                   (seq_lens[b] % kernels::kKvBlockSize) == 0u &&
                   seq_lens[b] > last_snap) {
            const auto tok_it = seq_tokens_.find(sid);
            if (tok_it != seq_tokens_.end() && tok_it->second.size() >= seq_lens[b]) {
                const uint32_t n_blks = seq_lens[b] / kernels::kKvBlockSize;
                const auto bt = kv_mgr_.full_block_table(sid);
                if (bt.size() >= n_blks) {
                    (void)prefix_tree_.insert_prefix(
                        std::span<const int32_t>(tok_it->second.data(), seq_lens[b]),
                        std::span<const int32_t>(bt.data(), n_blks));
                    seq_last_snap_len_[sid] = seq_lens[b];
                }
            }
        }
    }
    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }
    return out;
#endif
}

core::Result<StepOutput> NemotronHMoeRunner::verify_tree_with_constraints_impl(
    uint32_t seq_id,
    const DraftTree& tree,
    const SamplingConfig& sampling,
    bool capture_taps,
    std::span<const uint32_t> grammar_bitmask,
    std::span<const int32_t> history_tokens,
    bool capture_header_taps,
    bool defer_rec_commit) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    }
    DraftTree validated = tree;
    if (auto st = validated.finalize_and_validate(); !st.ok()) {
        return st;
    }
    const uint32_t n_nodes = validated.n_nodes;
    const uint32_t T_pad   = std::clamp<uint32_t>(
        std::max<uint32_t>(validated.pad_to, n_nodes), 1u, DraftTree::kMaxNodes);

    auto rec_res = get_or_alloc_rec_slot(seq_id);
    if (!rec_res.ok()) return rec_res.status();
    const uint32_t rec_slot = rec_res.value();

    const uint32_t base_len = kv_mgr_.seq_len(seq_id);
    auto alloc_res          = allocate_slots_with_pin_reclaim(seq_id, T_pad);
    if (!alloc_res.ok()) return alloc_res.status();
    const auto& alloc = alloc_res.value();
    if (auto st = execute_cow_copies(alloc.cow_copies); !st.ok()) return st;

    std::array<int32_t, DraftTree::kMaxNodes>  toks{};
    std::array<int32_t, DraftTree::kMaxNodes>  parents{};
    std::array<int32_t, DraftTree::kMaxNodes>  pos{};
    std::array<float, DraftTree::kMaxNodes>    probs{};
    std::array<uint32_t, DraftTree::kMaxNodes> masks{};
    for (uint32_t i = 0u; i < T_pad; ++i) {
        if (i < n_nodes) {
            toks[i]    = validated.tokens[i];
            parents[i] = validated.parents[i];
            pos[i]     = static_cast<int32_t>(base_len + validated.depths[i]);
            probs[i]   = validated.draft_probs[i];
            masks[i]   = validated.tree_masks[i];
        } else {
            toks[i]    = 0;
            parents[i] = 0;
            pos[i]     = static_cast<int32_t>(base_len + 1u);
            probs[i]   = 1.0f;
            masks[i]   = 1u | (1u << i);
        }
    }

    {
        runtime::HotLoopGuard guard;
        auto st = execute_forward_batch(
            seq_id, rec_slot,
            std::span<const int32_t>(toks.data(), T_pad),
            base_len, alloc.new_len, alloc.full_block_table, alloc.write_slots,
            std::span<const int32_t>(pos.data(), T_pad),
            std::span<const int32_t>(parents.data(), T_pad),
            std::span<const float>(probs.data(), T_pad),
            std::span<const uint32_t>(masks.data(), T_pad),
            sampling, /*is_verify=*/true, capture_taps,
            grammar_bitmask, history_tokens, n_nodes, /*compute_logits=*/true,
            T_pad, capture_header_taps);
        hot_loop_violations_ = guard.violation_count();
        if (!st.ok()) {
            (void)kv_mgr_.truncate_seq(seq_id, base_len);
            return st;
        }
    }

    // CRITICAL: Explicitly mark spec-tail recorded on CPU for every rank/Mamba-2 layer
    // so cached HIP Graph hits (which skip CPU capture lambda) always commit cleanly!
    if (n_mamba_layers_ > 0u) {
        for (uint32_t r = 0u; r < world_size(); ++r) {
            for (uint32_t ml = 0u; ml < n_mamba_layers_; ++ml) {
                (void)ranks_[r].rec_pool.mark_spec_tail_recorded(rec_slot, ml, T_pad);
            }
        }
    }

    const auto* mb = mailbox_.host_ptr();
    const uint32_t acc = std::clamp<uint32_t>(mb->accepted_count, 1u, n_nodes);
    StepOutput out{};
    out.accepted_count = acc;
    for (uint32_t i = 0u; i < acc; ++i) {
        out.accepted_tokens[i] = mb->accepted_tokens[i];
        out.accepted_slots[i]  = mb->accepted_slots[i];
    }
    out.next_token = out.accepted_tokens[acc - 1u];
    out.step_seq   = mb->completed_seq;

    const auto acc_slots_span = std::span<const int32_t>(out.accepted_slots.data(), acc);
    if (kernels::kv_compact_tail_is_noop(acc_slots_span)) {
        ++spec_spine_accepts_;
    } else {
        ++spec_side_branch_accepts_;
        if (auto st = compact_kv_tail_all_ranks(base_len, alloc.full_block_table, acc_slots_span); !st.ok()) {
            return st;
        }
    }
    if (auto st = kv_mgr_.truncate_seq(seq_id, base_len + acc); !st.ok()) {
        return st;
    }

    if (!defer_rec_commit) {
        uint32_t ckpt_valid_acc = acc;
        if (spec_.eos_token_id >= 0) {
            for (uint32_t i = 0u; i < acc; ++i) {
                if (out.accepted_tokens[i] == spec_.eos_token_id) {
                    ckpt_valid_acc = i + 1u;
                    break;
                }
            }
        }
        if (auto st = commit_rec_tail_and_checkpoint_all_ranks(
                seq_id, rec_slot, base_len, acc_slots_span, ckpt_valid_acc); !st.ok()) {
            return st;
        }
        for (uint32_t i = 0u; i < acc; ++i) {
            const int32_t s = out.accepted_slots[i];
            if (s >= 0 && static_cast<uint32_t>(s) < n_nodes) {
                seq_tokens_[seq_id].push_back(validated.tokens[static_cast<size_t>(s)]);
            }
        }
    }

    if (elastic_kv_ctrl_.enabled()) {
        if (auto dq = maybe_run_elastic_kv_downquant(); !dq.ok()) {
            return dq;
        }
    }

    ++spec_steps_;
    spec_accepted_tokens_       += acc;
    spec_drafted_tokens_        += (n_nodes > 1u ? (n_nodes - 1u) : 0u);
    spec_accepted_draft_tokens_ += (acc > 1u ? (acc - 1u) : 0u);
    decode_steps_total_         += acc;
    out.seq_len_after            = kv_mgr_.seq_len(seq_id);
    return out;
}

core::Result<StepOutput> NemotronHMoeRunner::verify_tree(
    uint32_t seq_id,
    const DraftTree& tree,
    const SamplingConfig& sampling,
    bool capture_taps) {
    return verify_tree_with_constraints_impl(
        seq_id, tree, sampling, capture_taps, {}, {}, false, false);
}

core::Result<StepOutput> NemotronHMoeRunner::verify_tree_with_constraints(
    uint32_t seq_id,
    const DraftTree& tree,
    const SamplingConfig& sampling,
    bool capture_taps,
    std::span<const uint32_t> grammar_bitmask,
    std::span<const int32_t> history_tokens) {
    return verify_tree_with_constraints_impl(
        seq_id, tree, sampling, capture_taps, grammar_bitmask, history_tokens, false, false);
}

core::Status NemotronHMoeRunner::flush_deferred_drafter_work(uint32_t seq_id, bool force_sync) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)seq_id; (void)force_sync;
    return core::Status::Ok();
#else
    if (!loaded_ || drafter_ == nullptr) {
        clear_pending_taps();
        return core::Status::Ok();
    }
    if (pending_drafter_restore_ || drafter_->is_evicted()) {
        if (drafter_->is_evicted()) {
            if (auto st = drafter_->restore_after_prefill(tp_world_.stream(0u), ranks_[0].arena); !st.ok()) {
                return st;
            }
        }
        pending_drafter_restore_ = false;
    }
    if (has_pending_prefill_taps(seq_id)) {
        const auto tptrs = pending_prefill_taps_in_pinned_ && !ranks_[0].prefill_tap_bufs_f16.empty()
                               ? std::vector<const void*>(ranks_[0].prefill_tap_bufs_f16.begin(),
                                                          ranks_[0].prefill_tap_bufs_f16.end())
                               : tap_buffers_dev(0u);
        if (!tptrs.empty() && !drafter_->is_evicted()) {
            if (auto st = drafter_->ingest_taps(
                    tp_world_.stream(0u), tptrs.data(),
                    static_cast<uint32_t>(tptrs.size()), pending_prefill_tap_tokens_, nullptr); !st.ok()) {
                return st;
            }
        }
        pending_prefill_tap_tokens_     = 0u;
        pending_prefill_taps_in_pinned_ = false;
    }
    if (has_pending_header_taps(seq_id)) {
        const auto hptrs = header_tap_buffers_dev(0u);
        if (!hptrs.empty() && !drafter_->is_evicted()) {
            if (auto st = drafter_->ingest_taps(
                    tp_world_.stream(0u), hptrs.data(),
                    static_cast<uint32_t>(hptrs.size()), pending_header_tap_count_, nullptr); !st.ok()) {
                return st;
            }
        }
        pending_header_tap_count_ = 0u;
    }
    if (force_sync) {
        return tp_world_.synchronize_all();
    }
    return core::Status::Ok();
#endif
}

core::Result<StepOutput> NemotronHMoeRunner::speculative_step(
    uint32_t seq_id,
    int32_t anchor_token,
    const SamplingConfig& sampling,
    std::span<const int32_t> history_tokens) {
    if (!loaded_ || drafter_ == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner::speculative_step requires loaded runner & drafter");
    }
    if (auto st = flush_deferred_drafter_work(seq_id, false); !st.ok()) {
        return st;
    }

    TreeConfig eff_cfg = tree_cfg_;
    if (eff_cfg.max_nodes == 0u) eff_cfg.max_nodes = 7u;
    if (eff_cfg.pad_to < eff_cfg.max_nodes + 1u) {
        eff_cfg.pad_to = (eff_cfg.max_nodes <= 7u) ? 8u : DraftTree::kMaxNodes;
    }

    DraftTree tree{};
    if (auto st = drafter_->propose_tree(tp_world_.stream(0u), anchor_token, nullptr, eff_cfg, tree); !st.ok()) {
        return st;
    }
    if (eff_cfg.exclude_draft_token_count > 0u) {
        const uint32_t exc_n = std::min<uint32_t>(
            eff_cfg.exclude_draft_token_count, TreeConfig::kMaxExcludedDraftTokens);
        tree.prune_excluded_tokens(
            std::span<const int32_t>(eff_cfg.exclude_draft_tokens.data(), exc_n));
    }
    if (tree.n_nodes <= 1u) {
        ForwardRequest dec{};
        dec.seq_id           = seq_id;
        dec.tokens           = std::span<const int32_t>(&anchor_token, 1u);
        dec.sampling         = sampling;
        dec.capture_taps     = !tap_layer_to_slot_.empty();
        dec.use_prefix_cache = false;
        dec.history_tokens   = history_tokens;
        auto dr = decode_step(dec);
        if (!dr.ok()) return dr.status();
        if (!tap_layer_to_slot_.empty() && !drafter_->is_evicted()) {
            const auto tptrs = tap_buffers_dev(0u);
            const int32_t s0 = 0;
            (void)drafter_->ingest_taps(tp_world_.stream(0u), tptrs.data(),
                                        static_cast<uint32_t>(tptrs.size()), 1u, &s0);
        }
        const int32_t s0 = 0;
        (void)drafter_->commit_accepted(
            std::span<const int32_t>(&dr.value().next_token, 1u),
            std::span<const int32_t>(&s0, 1u));
        return dr;
    }

    const bool has_grammar = (grammar_matcher_ != nullptr) && grammar_matcher_->valid() &&
                             !grammar_matcher_->is_terminated();
    std::span<const uint32_t> mask_span;
    if (has_grammar) {
        const uint32_t pad_rows = std::max<uint32_t>(tree.pad_to, tree.n_nodes);
        grammar_mask_scratch_.assign(static_cast<size_t>(pad_rows) * grammar_matcher_->bitmask_words(), 0xFFFFFFFFu);
        if (auto st = grammar_matcher_->fill_draft_tree_bitmasks(tree, grammar_mask_scratch_); !st.ok()) {
            return st;
        }
        mask_span = grammar_mask_scratch_;
    }

    const uint32_t base_len = kv_mgr_.seq_len(seq_id);
    auto vr = verify_tree_with_constraints_impl(
        seq_id, tree, sampling, /*capture_taps=*/!tap_layer_to_slot_.empty(),
        mask_span, history_tokens, /*capture_header_taps=*/false,
        /*defer_rec_commit=*/has_grammar);
    if (!vr.ok()) return vr.status();

    auto out = vr.value();
    uint32_t valid_acc = out.accepted_count;
    if (has_grammar) {
        valid_acc = 0u;
        for (uint32_t i = 0u; i < out.accepted_count; ++i) {
            if (grammar_matcher_->is_terminated()) break;
            if (!grammar_matcher_->accept_token(out.accepted_tokens[i]).ok()) break;
            ++valid_acc;
        }
        if (valid_acc == 0u) valid_acc = 1u;
        if (valid_acc < out.accepted_count) {
            out.accepted_count = valid_acc;
            out.next_token     = out.accepted_tokens[valid_acc - 1u];
            (void)kv_mgr_.truncate_seq(seq_id, base_len + valid_acc);
            out.seq_len_after  = kv_mgr_.seq_len(seq_id);
        }
        if (auto rec_opt = find_rec_slot(seq_id); rec_opt.has_value()) {
            if (auto st = commit_rec_tail_and_checkpoint_all_ranks(
                    seq_id, *rec_opt, base_len,
                    std::span<const int32_t>(out.accepted_slots.data(), valid_acc)); !st.ok()) {
                return st;
            }
        }
        for (uint32_t i = 0u; i < valid_acc; ++i) {
            const int32_t s = out.accepted_slots[i];
            if (s >= 0 && static_cast<uint32_t>(s) < tree.n_nodes) {
                seq_tokens_[seq_id].push_back(tree.tokens[static_cast<size_t>(s)]);
            }
        }
    }

    if (!tap_layer_to_slot_.empty() && !drafter_->is_evicted()) {
        const auto tptrs = tap_buffers_dev(0u);
        if (auto st = drafter_->ingest_taps(
                tp_world_.stream(0u), tptrs.data(),
                static_cast<uint32_t>(tptrs.size()), valid_acc, out.accepted_slots.data()); !st.ok()) {
            return st;
        }
    }
    if (auto st = drafter_->commit_accepted(
            std::span<const int32_t>(out.accepted_tokens.data(), valid_acc),
            std::span<const int32_t>(out.accepted_slots.data(), valid_acc)); !st.ok()) {
        return st;
    }
    return out;
}

core::Result<StepOutput> NemotronHMoeRunner::speculative_header_step(
    uint32_t seq_id,
    const DraftTree& header_tree,
    const SamplingConfig& sampling,
    std::span<const int32_t> history_tokens) {
    auto vr = verify_tree_with_constraints_impl(
        seq_id, header_tree, sampling, /*capture_taps=*/!tap_layer_to_slot_.empty(),
        {}, history_tokens, /*capture_header_taps=*/true, /*defer_rec_commit=*/false);
    if (!vr.ok()) return vr.status();
    if (!tap_layer_to_slot_.empty()) {
        pending_header_tap_count_  = vr.value().accepted_count;
        pending_header_tap_seq_id_ = seq_id;
    }
    return vr;
}

core::Result<IModelRunner::SimpleGenerateResult> NemotronHMoeRunner::generate_simple(
    const SimpleGenerateOptions& opts) {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    }
    SimpleGenerateResult res{};
    ForwardRequest pre{};
    pre.seq_id           = opts.seq_id;
    pre.tokens           = opts.prompt_tokens;
    pre.sampling         = opts.sampling;
    pre.capture_taps     = (drafter_ != nullptr);
    pre.use_prefix_cache = opts.use_prefix_cache;
    pre.history_tokens   = opts.prompt_tokens;

    const bool has_grammar = (grammar_matcher_ != nullptr) && grammar_matcher_->valid() &&
                             !grammar_matcher_->is_terminated();
    if (has_grammar) {
        grammar_mask_scratch_.assign(grammar_matcher_->bitmask_words(), 0xFFFFFFFFu);
        if (auto st = grammar_matcher_->fill_next_token_bitmask(grammar_mask_scratch_); !st.ok()) {
            return st.status();
        }
        pre.grammar_bitmask = grammar_mask_scratch_;
    }

    auto pr = prefill(pre);
    if (!pr.ok()) return pr.status();
    res.prefix_matched_tokens = pr.value().prefix_matched_tokens;
    res.prefilled_tokens      = pr.value().prefilled_tokens;
    if (opts.max_tokens == 0u) {
        return res;
    }

    std::vector<int32_t> history(opts.prompt_tokens.begin(), opts.prompt_tokens.end());
    int32_t cur_tok  = pr.value().next_token;
    uint32_t cur_len = pr.value().seq_len_after;

    res.tokens.push_back(cur_tok);
    history.push_back(cur_tok);
    if (has_grammar && !grammar_matcher_->is_terminated()) {
        (void)grammar_matcher_->accept_token(cur_tok);
        if (grammar_matcher_->is_terminated()) {
            res.stopped_on_grammar = true;
        }
    }
    if (opts.on_token && !opts.on_token(cur_tok)) {
        res.stopped_by_callback = true;
        return res;
    }
    if (opts.stop_on_eos && cur_tok == spec_.eos_token_id) {
        res.stopped_on_eos = true;
        return res;
    }
    if (res.stopped_on_grammar) {
        return res;
    }

    if (drafter_ != nullptr) {
        const int32_t s0 = 0;
        (void)drafter_->commit_accepted(
            std::span<const int32_t>(&cur_tok, 1u),
            std::span<const int32_t>(&s0, 1u));
    }

    uint64_t step_idx = 0u;
    const uint32_t pad_req = std::max<uint32_t>(tree_cfg_.pad_to, 8u);
    while (res.tokens.size() < opts.max_tokens) {
        ++step_idx;
        SamplingConfig samp = opts.sampling;
        samp.rng_counter    = opts.sampling.rng_counter + step_idx;

        if (drafter_ != nullptr && (cur_len + pad_req <= spec_.max_ctx)) {
            auto sr = speculative_step(opts.seq_id, cur_tok, samp, history);
            if (!sr.ok()) return sr.status();
            const auto& out = sr.value();
            cur_len         = out.seq_len_after;
            for (uint32_t i = 0u; i < out.accepted_count && res.tokens.size() < opts.max_tokens; ++i) {
                cur_tok = out.accepted_tokens[i];
                res.tokens.push_back(cur_tok);
                history.push_back(cur_tok);
                if (opts.on_token && !opts.on_token(cur_tok)) {
                    res.stopped_by_callback = true;
                    return res;
                }
                if (opts.stop_on_eos && cur_tok == spec_.eos_token_id) {
                    res.stopped_on_eos = true;
                    return res;
                }
            }
            if (has_grammar && grammar_matcher_->is_terminated()) {
                res.stopped_on_grammar = true;
                return res;
            }
        } else {
            if (cur_len + 1u > spec_.max_ctx) break;
            ForwardRequest dec{};
            dec.seq_id           = opts.seq_id;
            dec.tokens           = std::span<const int32_t>(&cur_tok, 1u);
            dec.sampling         = samp;
            dec.use_prefix_cache = false;
            dec.history_tokens   = history;
            if (has_grammar && !grammar_matcher_->is_terminated()) {
                grammar_mask_scratch_.assign(grammar_matcher_->bitmask_words(), 0xFFFFFFFFu);
                if (auto st = grammar_matcher_->fill_next_token_bitmask(grammar_mask_scratch_); !st.ok()) {
                    return st.status();
                }
                dec.grammar_bitmask = grammar_mask_scratch_;
            }
            auto dr = decode_step(dec);
            if (!dr.ok()) return dr.status();
            cur_tok = dr.value().next_token;
            cur_len = dr.value().seq_len_after;
            res.tokens.push_back(cur_tok);
            history.push_back(cur_tok);
            if (has_grammar && !grammar_matcher_->is_terminated()) {
                (void)grammar_matcher_->accept_token(cur_tok);
                if (grammar_matcher_->is_terminated()) {
                    res.stopped_on_grammar = true;
                }
            }
            if (opts.on_token && !opts.on_token(cur_tok)) {
                res.stopped_by_callback = true;
                return res;
            }
            if (opts.stop_on_eos && cur_tok == spec_.eos_token_id) {
                res.stopped_on_eos = true;
                return res;
            }
            if (res.stopped_on_grammar) return res;
        }
    }
    return res;
}

core::Result<std::vector<float>> NemotronHMoeRunner::get_last_logits_f32() const {
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    }
    if (last_logits_f32_.empty()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "NemotronHMoeRunner: logits unavailable (enable capture_full_logits or call fetch_current_logits_f32)");
    }
    return last_logits_f32_;
}

uint32_t NemotronHMoeRunner::match_vram_prefix_tokens(std::span<const int32_t> tokens) const {
    if (!loaded_ || tokens.size() < kernels::kKvBlockSize) {
        return 0u;
    }
    uint32_t matched = prefix_tree_.peek_prefix_match_tokens(tokens);
    while (matched >= kernels::kKvBlockSize) {
        if (n_mamba_layers_ == 0u) {
            return matched;
        }
        const std::string key = kv::KvPrefixSnapshot::compute_prefix_key_hex(
            kv_fingerprint_, tokens.subspan(0u, matched));
        if (recurrent_prefix_cache_.find(key) != recurrent_prefix_cache_.end()) {
            return matched;
        }
        matched -= kernels::kKvBlockSize;
    }
    return 0u;
}

core::Result<kv::KvPrefixSnapshot> NemotronHMoeRunner::export_prefix_kv(
    uint32_t seq_id,
    std::span<const int32_t> tokens) {
    return export_prefix_kv_with_swa_floor(seq_id, tokens, 0u);
}

core::Result<kv::KvPrefixSnapshot> NemotronHMoeRunner::export_prefix_kv_with_swa_floor(
    uint32_t seq_id,
    std::span<const int32_t> tokens,
    uint32_t /*min_swa_prefix_tokens*/) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)seq_id; (void)tokens;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    }
    const uint32_t n_toks = static_cast<uint32_t>(tokens.size());
    if (n_toks == 0u || (n_toks % kernels::kKvBlockSize) != 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "NemotronHMoeRunner::export_prefix_kv: token count must be non-empty and block-aligned");
    }
    const uint32_t n_blks = n_toks / kernels::kKvBlockSize;

    // Resolve block IDs from live sequence or prefix tree
    std::vector<int32_t> full_blocks;
    if (kv_mgr_.has_seq(seq_id) && kv_mgr_.seq_len(seq_id) >= n_toks) {
        const auto bt = kv_mgr_.full_block_table(seq_id);
        if (bt.size() >= n_blks) {
            bool any_far = false;
            for (uint32_t bi = 0u; bi < n_blks; ++bi) {
                if (kv::is_encoded_far_block(bt[bi])) {
                    any_far = true;
                    break;
                }
            }
            if (!any_far) {
                full_blocks.assign(bt.begin(), bt.begin() + static_cast<std::ptrdiff_t>(n_blks));
            }
        }
    }
    if (full_blocks.empty()) {
        const auto mres = prefix_tree_.match_prefix(tokens);
        if (mres.matched_tokens == n_toks && mres.full_block_ids.size() >= n_blks) {
            full_blocks.assign(mres.full_block_ids.begin(),
                               mres.full_block_ids.begin() + static_cast<std::ptrdiff_t>(n_blks));
        }
    }
    if (full_blocks.size() != n_blks) {
        return core::Status::Error(
            core::ErrorCode::NotFound,
            "NemotronHMoeRunner::export_prefix_kv: prefix blocks not resident for seq_id");
    }

    kv::KvPrefixSnapshot snap{};
    snap.fingerprint           = kv_fingerprint_;
    snap.tokens.assign(tokens.begin(), tokens.end());
    snap.swa_start_logical_blk = 0u;
    snap.num_full_blocks       = n_blks;
    snap.num_swa_blocks        = 0u;
    snap.rank_payloads.resize(world_size());

    // Export Attention KV blocks for every rank
    for (uint32_t r = 0u; r < world_size(); ++r) {
        auto& rs = ranks_[r];
        auto  dg = runtime::HipDeviceGuard::make(rs.device_id);
        if (!dg.ok()) return dg.status();
        if (auto st = tp_world_.stream(r).synchronize(); !st.ok()) return st;

        const size_t k_blk_b = kernels::kv_block_bytes(load_cfg_.kv_k_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);
        const size_t v_blk_b = kernels::kv_block_bytes(load_cfg_.kv_v_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);
        const size_t total_b = static_cast<size_t>(n_attn_layers_) * n_blks * (k_blk_b + v_blk_b);
        snap.rank_payloads[r].resize(total_b);
        size_t off = 0u;
        for (uint32_t al = 0u; al < n_attn_layers_; ++al) {
            const auto& lp = rs.kv_pools.layer(al);
            const auto* k_base = static_cast<const uint8_t*>(lp.k_pool_dev);
            const auto* v_base = static_cast<const uint8_t*>(lp.v_pool_dev);
            for (uint32_t bi = 0u; bi < n_blks; ++bi) {
                const int32_t pid = kv::decode_physical_block_id(full_blocks[bi]);
                const hipError_t ek = hipMemcpy(
                    snap.rank_payloads[r].data() + off,
                    k_base + static_cast<size_t>(pid) * k_blk_b, k_blk_b, hipMemcpyDeviceToHost);
                if (ek != hipSuccess) return runtime::hip_error_status(ek, "export_prefix_kv: K D2H", rs.device_id);
                off += k_blk_b;
                const hipError_t ev = hipMemcpy(
                    snap.rank_payloads[r].data() + off,
                    v_base + static_cast<size_t>(pid) * v_blk_b, v_blk_b, hipMemcpyDeviceToHost);
                if (ev != hipSuccess) return runtime::hip_error_status(ev, "export_prefix_kv: V D2H", rs.device_id);
                off += v_blk_b;
            }
        }
    }

    // Export exact Mamba-2 VALREC01 recurrent state for every rank!
    if (n_mamba_layers_ > 0u) {
        const std::string key = kv::KvPrefixSnapshot::compute_prefix_key_hex(kv_fingerprint_, tokens);
        if (kv_mgr_.has_seq(seq_id) && kv_mgr_.seq_len(seq_id) == n_toks) {
            auto rec_opt = find_rec_slot(seq_id);
            if (!rec_opt.has_value()) {
                return core::Status::Error(core::ErrorCode::NotFound, "export_prefix_kv: missing recurrent slot for seq_id");
            }
            snap.rank_recurrent_payloads.resize(world_size());
            for (uint32_t r = 0u; r < world_size(); ++r) {
                auto ex = ranks_[r].rec_pool.export_seq_state(tp_world_.stream(r), *rec_opt);
                if (!ex.ok()) return ex.status();
                snap.rank_recurrent_payloads[r] = std::move(ex.value());
            }
        } else if (auto it = recurrent_prefix_cache_.find(key);
                   it != recurrent_prefix_cache_.end() && it->second.rank_blobs.size() == world_size()) {
            snap.rank_recurrent_payloads.resize(world_size());
            for (uint32_t r = 0u; r < world_size(); ++r) {
                auto wrapped = ranks_[r].rec_pool.wrap_raw_state_to_valrec(it->second.rank_blobs[r]);
                if (!wrapped.ok()) return wrapped.status();
                snap.rank_recurrent_payloads[r] = std::move(wrapped.value());
            }
        } else {
            return core::Status::Error(
                core::ErrorCode::NotFound,
                "NemotronHMoeRunner::export_prefix_kv: exact VALREC01 recurrent snapshot not cached at length " +
                    std::to_string(n_toks));
        }
    }

    return snap;
#endif
}

core::Status NemotronHMoeRunner::import_prefix_kv(const kv::KvPrefixSnapshot& snap, bool pin_in_radix) {
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
    (void)snap; (void)pin_in_radix;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "HIP disabled");
#else
    if (!loaded_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    }
    if (auto st = snap.validate(); !st.ok()) return st;
    if (snap.fingerprint != kv_fingerprint_) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner::import_prefix_kv: fingerprint mismatch");
    }
    if (n_mamba_layers_ > 0u && snap.rank_recurrent_payloads.size() != world_size()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "NemotronHMoeRunner::import_prefix_kv: snapshot missing VALREC01 recurrent state payloads");
    }

    const uint32_t n_blks = snap.num_full_blocks;
    std::vector<int32_t> acquired;
    acquired.reserve(n_blks);
    auto rollback_acquired = [&]() {
        for (int32_t bid : acquired) {
            (void)kv_mgr_.release_block(bid);
        }
    };
    bool reclaim_logged = false;
    auto acquire_with_reclaim = [&]() -> core::Result<int32_t> {
        auto blk = kv_mgr_.acquire_block();
        if (blk.ok() || blk.error_code() != core::ErrorCode::OutOfMemory) {
            return blk;
        }
        while (prefix_tree_.unpin_oldest_unreferenced_prefix()) {
            if (!reclaim_logged) {
                (void)core::log_diag_warn(
                    "engine",
                    "nemotron_h_moe",
                    "KV pool OOM in import_prefix_kv; reclaiming unreferenced pinned VRAM prefix(es)",
                    "num_full_blocks=" + std::to_string(n_blks) +
                        " remaining_pinned_full=" + std::to_string(kv_mgr_.pinned_full_blocks()),
                    "Increase --ctx-size or reduce pinned system prompts if KV pressure persists.");
                reclaim_logged = true;
            }
            blk = kv_mgr_.acquire_block();
            if (blk.ok() || blk.error_code() != core::ErrorCode::OutOfMemory) {
                return blk;
            }
        }
        return blk;
    };
    for (uint32_t bi = 0u; bi < n_blks; ++bi) {
        auto b_res = acquire_with_reclaim();
        if (!b_res.ok()) {
            rollback_acquired();
            return b_res.status();
        }
        acquired.push_back(b_res.value());
    }

    for (uint32_t r = 0u; r < world_size(); ++r) {
        auto& rs = ranks_[r];
        auto  dg = runtime::HipDeviceGuard::make(rs.device_id);
        if (!dg.ok()) { rollback_acquired(); return dg.status(); }

        const size_t k_blk_b = kernels::kv_block_bytes(load_cfg_.kv_k_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);
        const size_t v_blk_b = kernels::kv_block_bytes(load_cfg_.kv_v_dtype, rs.kv_assign.kv_head_count, spec_.head_dim);
        const size_t expect  = static_cast<size_t>(n_attn_layers_) * n_blks * (k_blk_b + v_blk_b);
        if (snap.rank_payloads[r].size() != expect) {
            rollback_acquired();
            return core::Status::Error(core::ErrorCode::CorruptFormat, "import_prefix_kv: KV payload size mismatch");
        }
        size_t off = 0u;
        for (uint32_t al = 0u; al < n_attn_layers_; ++al) {
            const auto& lp = rs.kv_pools.layer(al);
            auto* k_base = static_cast<uint8_t*>(lp.k_pool_dev);
            auto* v_base = static_cast<uint8_t*>(lp.v_pool_dev);
            for (uint32_t bi = 0u; bi < n_blks; ++bi) {
                const int32_t pid = acquired[bi];
                const hipError_t ek = hipMemcpy(
                    k_base + static_cast<size_t>(pid) * k_blk_b,
                    snap.rank_payloads[r].data() + off, k_blk_b, hipMemcpyHostToDevice);
                if (ek != hipSuccess) { rollback_acquired(); return runtime::hip_error_status(ek, "import_prefix_kv: K H2D", rs.device_id); }
                off += k_blk_b;
                const hipError_t ev = hipMemcpy(
                    v_base + static_cast<size_t>(pid) * v_blk_b,
                    snap.rank_payloads[r].data() + off, v_blk_b, hipMemcpyHostToDevice);
                if (ev != hipSuccess) { rollback_acquired(); return runtime::hip_error_status(ev, "import_prefix_kv: V H2D", rs.device_id); }
                off += v_blk_b;
            }
        }
    }

    if (auto st = prefix_tree_.insert_prefix(snap.tokens, acquired); !st.ok()) {
        rollback_acquired();
        return st;
    }
    // Release active refs now that prefix_tree_ holds cached refs
    for (int32_t bid : acquired) {
        (void)kv_mgr_.release_block(bid);
    }
    if (pin_in_radix) {
        (void)prefix_tree_.pin_prefix(snap.tokens);
    }
    if (n_mamba_layers_ > 0u) {
        std::vector<std::vector<uint8_t>> raw_payloads(world_size());
        for (uint32_t r = 0u; r < world_size(); ++r) {
            auto un = ranks_[r].rec_pool.unwrap_valrec_to_raw(snap.rank_recurrent_payloads[r]);
            if (!un.ok()) {
                (void)prefix_tree_.unpin_prefix(snap.tokens);
                return un.status();
            }
            raw_payloads[r] = std::move(un.value());
        }
        std::string key = snap.prefix_key_hex();
        put_recurrent_prefix_cache(std::move(key), std::move(raw_payloads));
    }
    return core::Status::Ok();
#endif
}

core::Status NemotronHMoeRunner::pin_vram_prefix(std::span<const int32_t> tokens) {
    if (!loaded_) return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    return prefix_tree_.pin_prefix(tokens);
}

core::Status NemotronHMoeRunner::unpin_vram_prefix(std::span<const int32_t> tokens) {
    if (!loaded_) return core::Status::Error(core::ErrorCode::InvalidArgument, "NemotronHMoeRunner not loaded");
    return prefix_tree_.unpin_prefix(tokens);
}

void NemotronHMoeRunner::promote_decoded_prefix(uint32_t seq_id, uint32_t max_valid_tokens) noexcept {
    if (!loaded_ || n_mamba_layers_ == 0u) {
        return;
    }
    const auto allow_it = seq_allow_prefix_cache_.find(seq_id);
    if (allow_it == seq_allow_prefix_cache_.end() || !allow_it->second) {
        return;
    }
    const auto ring_it = seq_ckpt_ring_.find(seq_id);
    if (ring_it == seq_ckpt_ring_.end()) {
        return;
    }
    const auto snap_it = seq_last_snap_len_.find(seq_id);
    const uint32_t last_snap = (snap_it != seq_last_snap_len_.end()) ? snap_it->second : 0u;

    // Promote all distinct valid block-aligned checkpoints in ascending length order:
    //   1. slot 0 (prefill prompt_end, preserving stripped-reasoning multi-turn hits)
    //   2. slot 1 (decode checkpoint <= max_valid_tokens, kept overshoot-free via scheduler remaining-token clamp & EOS guard)
    struct CkptCand {
        uint32_t len  = 0u;
        uint32_t slot = 0u;
    };
    auto is_valid_len = [&](uint32_t len) noexcept -> bool {
        return len >= kernels::kKvBlockSize &&
               (len % kernels::kKvBlockSize) == 0u &&
               len > last_snap &&
               (max_valid_tokens == 0u || len <= max_valid_tokens);
    };
    std::array<CkptCand, 2> cands{};
    size_t n_cands = 0u;
    for (uint32_t s = 0u; s < 2u; ++s) {
        const uint32_t len = ring_it->second.slot_len[s];
        if (is_valid_len(len)) {
            cands[n_cands++] = CkptCand{len, s};
        }
    }
    if (n_cands == 0u) {
        return;
    }
    if (n_cands == 2u && cands[0].len > cands[1].len) {
        std::swap(cands[0], cands[1]);
    }
    const auto rec_opt = find_rec_slot(seq_id);
    const auto tok_it  = seq_tokens_.find(seq_id);
    if (!rec_opt.has_value() || tok_it == seq_tokens_.end() || !kv_mgr_.has_seq(seq_id)) {
        return;
    }
    const uint32_t cur_kv_len = kv_mgr_.seq_len(seq_id);
    const auto bt             = kv_mgr_.full_block_table(seq_id);
    uint32_t promoted_max     = last_snap;
    for (size_t ci = 0u; ci < n_cands; ++ci) {
        const uint32_t ckpt_len  = cands[ci].len;
        const uint32_t ckpt_slot = cands[ci].slot;
        if (ckpt_len <= promoted_max || tok_it->second.size() < ckpt_len || cur_kv_len < ckpt_len) {
            continue;
        }
        const uint32_t n_blks = ckpt_len / kernels::kKvBlockSize;
        if (bt.size() < n_blks) {
            continue;
        }
        const std::span<const int32_t> pref_toks(tok_it->second.data(), ckpt_len);
        const std::span<const int32_t> pref_blks(bt.data(), n_blks);
        if (snapshot_recurrent_checkpoint(*rec_opt, ckpt_slot, pref_toks).ok()) {
            (void)prefix_tree_.insert_prefix(pref_toks, pref_blks);
            promoted_max               = ckpt_len;
            seq_last_snap_len_[seq_id] = ckpt_len;
        }
    }
}

void NemotronHMoeRunner::reset_graphs() noexcept {
    for (auto& rs : ranks_) {
        rs.graph_cache.clear();
    }
}

void NemotronHMoeRunner::clear_kv() noexcept {
    if (!loaded_) return;
    (void)tp_world_.synchronize_all();
    prefix_tree_.clear();
    kv_mgr_.reset_all();
    elastic_kv_ctrl_.reset_all();
    for (auto& kv : recurrent_prefix_cache_) {
        recycle_recurrent_blob_set(std::move(kv.second.rank_blobs));
    }
    recurrent_prefix_cache_.clear();
    seq_tokens_.clear();
    seq_to_rec_slot_.clear();
    seq_allow_prefix_cache_.clear();
    seq_ckpt_ring_.clear();
    seq_last_snap_len_.clear();
    seq_initial_matched_tokens_.clear();
    for (uint32_t r = 0u; r < world_size(); ++r) {
        ranks_[r].meta_upload_pending = false;
        if (n_mamba_layers_ > 0u) {
            (void)ranks_[r].rec_pool.clear_all();
        }
    }
    clear_pending_taps();
}

void NemotronHMoeRunner::clear_prefix_cache() noexcept {
    prefix_tree_.clear();
    for (auto& kv : recurrent_prefix_cache_) {
        recycle_recurrent_blob_set(std::move(kv.second.rank_blobs));
    }
    recurrent_prefix_cache_.clear();
}

void NemotronHMoeRunner::free_seq(uint32_t seq_id) noexcept {
    if (!loaded_) return;
    (void)kv_mgr_.free_seq(seq_id);
    seq_tokens_.erase(seq_id);
    seq_allow_prefix_cache_.erase(seq_id);
    seq_ckpt_ring_.erase(seq_id);
    seq_last_snap_len_.erase(seq_id);
    seq_initial_matched_tokens_.erase(seq_id);
    if (auto it = seq_to_rec_slot_.find(seq_id); it != seq_to_rec_slot_.end()) {
        const uint32_t slot = it->second;
        for (uint32_t r = 0u; r < world_size(); ++r) {
            if (n_mamba_layers_ > 0u) {
                (void)ranks_[r].rec_pool.free_seq(slot);
            }
        }
        seq_to_rec_slot_.erase(it);
    }
    if (pending_prefill_tap_seq_id_ == seq_id) {
        pending_prefill_tap_tokens_     = 0u;
        pending_prefill_taps_in_pinned_ = false;
    }
    if (pending_header_tap_seq_id_ == seq_id) {
        pending_header_tap_count_ = 0u;
    }
}

void NemotronHMoeRunner::set_graphs_enabled(bool enabled) noexcept {
    graphs_enabled_ = enabled;
    for (auto& rs : ranks_) {
        rs.graph_cache.set_enabled(enabled);
    }
}

void NemotronHMoeRunner::set_kernel_toggles(
    bool /*disable_fusion*/,
    bool /*dense_f16*/,
    bool /*wres_fuse*/,
    bool /*moe_shadow_patch*/) noexcept {}

void NemotronHMoeRunner::set_profile_roofline(bool enabled) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (enabled && !ranks_.empty()) {
        const size_t needed_events = static_cast<size_t>(std::max<uint32_t>(1u, spec_.n_layers)) * 8u + 64u;
        (void)roofline_profiler_.reserve_gpu_events(needed_events, ranks_[0].device_id);
    }
#endif
    roofline_profiler_.set_enabled(enabled);
    if (enabled) {
        reset_graphs();
    }
}

void NemotronHMoeRunner::set_gemm_split_k_override(uint32_t split_k) noexcept {
    if (gemm_split_k_override_ != split_k) {
        gemm_split_k_override_ = split_k;
        reset_graphs();
    }
}

kernels::WeightTensor NemotronHMoeRunner::shared_token_embd_tensor(uint32_t rank) const noexcept {
    return (rank < ranks_.size()) ? ranks_[rank].W_embd : kernels::WeightTensor{};
}

kernels::WeightTensor NemotronHMoeRunner::shared_lm_head_tensor(uint32_t rank) const noexcept {
    return (rank < ranks_.size()) ? ranks_[rank].lm_head.weights().W_lm_head : kernels::WeightTensor{};
}

std::vector<const void*> NemotronHMoeRunner::tap_buffers_dev(uint32_t rank) const {
    std::vector<const void*> out;
    if (rank < ranks_.size()) {
        out.reserve(ranks_[rank].tap_bufs_f16.size());
        for (void* p : ranks_[rank].tap_bufs_f16) {
            out.push_back(p);
        }
    }
    return out;
}

std::vector<const void*> NemotronHMoeRunner::header_tap_buffers_dev(uint32_t rank) const {
    std::vector<const void*> out;
    if (rank < ranks_.size()) {
        out.reserve(ranks_[rank].header_tap_bufs_f16.size());
        for (void* p : ranks_[rank].header_tap_bufs_f16) {
            out.push_back(p);
        }
    }
    return out;
}

RunnerTelemetry NemotronHMoeRunner::telemetry() const noexcept {
    RunnerTelemetry t{};
    t.prefill_tokens_total       = prefill_tokens_total_;
    t.decode_steps_total         = decode_steps_total_;
    t.batched_decode_steps_total = batched_decode_steps_total_;
    t.prefix_reused_tokens_total = prefix_reused_tokens_total_;
    t.spec_steps                 = spec_steps_;
    t.spec_accepted_tokens       = spec_accepted_tokens_;
    t.spec_drafted_tokens        = spec_drafted_tokens_;
    t.spec_accepted_draft_tokens = spec_accepted_draft_tokens_;
    t.spec_spine_accepts         = spec_spine_accepts_;
    t.spec_side_branch_accepts   = spec_side_branch_accepts_;
    t.kv_compact_launches        = kv_compact_launches_;
    t.hot_loop_violations        = hot_loop_violations_;
    t.host_embed_active          = load_cfg_.host_embed;
    t.prefill_taps_skipped_chunks = prefill_taps_skipped_chunks_;
    t.ubatch_fit_invocations     = ubatch_fit_invocations_;
    t.last_prefill_nkv_bucket    = last_prefill_nkv_bucket_;
    t.last_prefill_fitted_ubatch = last_prefill_fitted_ubatch_;
    t.spec_prefill_evict_cycles  = spec_prefill_evict_cycles_;
    if (elastic_kv_ctrl_.enabled()) {
        const auto es = elastic_kv_ctrl_.stats();
        t.elastic_kv_blocks_downquantized = es.blocks_downquantized;
        t.elastic_kv_bytes_saved          = es.bytes_saved_estimate;
        t.elastic_kv_pressure_events      = es.pressure_events;
        t.elastic_kv_active_far_blocks    = es.active_far_blocks;
    }
    t.tp_allreduce               = tp_world_.allreduce_stats();

    const auto kvs = kv_mgr_.stats();
    t.kv_blocks_used        = kvs.active_full_blocks + kvs.cached_full_blocks;
    t.kv_blocks_total       = kvs.total_full_blocks;
    t.kv_blocks_reclaimable = kv_mgr_.reclaimable_full_blocks();

    const auto pstats = prefix_tree_.stats();
    t.prompt_cache_entries   = pstats.cached_nodes;
    t.prompt_cache_hits      = pstats.match_calls;
    t.prompt_cache_evictions = pstats.evictions;

    if (!ranks_.empty()) {
        const auto gs = ranks_[0].graph_cache.stats();
        t.graph_hits            = gs.hits;
        t.graph_misses          = gs.misses;
        t.graph_captures        = gs.captures;
        t.graph_direct_launches = gs.direct_launches;
        t.moe_vram_experts      = ranks_[0].moe_vram_experts;
        t.moe_host_experts      = ranks_[0].moe_host_experts;
        t.rank_vram.reserve(ranks_.size());
        for (const auto& rs : ranks_) {
            t.rank_vram.push_back(rs.arena.telemetry());
        }
    }
    return t;
}

LoraTpShardPlan build_nemotron_h_moe_lora_tp_shard_plan(
    std::span<const NemotronRankShardGeometry> ranks,
    uint32_t head_dim,
    const kernels::Mamba2Config* global_mamba_cfg_opt) {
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
        const uint32_t v_start  = static_cast<uint32_t>(g.vocab_shard.start);
        const uint32_t v_local  = static_cast<uint32_t>(g.vocab_shard.count());

        rp.set_default(ProjectionKind::AttnQ,  LoraProjectionShard::make_col_parallel_contiguous(q_start, q_local));
        rp.set_default(ProjectionKind::AttnK,  LoraProjectionShard::make_col_parallel_contiguous(kv_start, kv_local));
        rp.set_default(ProjectionKind::AttnV,  LoraProjectionShard::make_col_parallel_contiguous(kv_start, kv_local));
        rp.set_default(ProjectionKind::AttnO,  LoraProjectionShard::make_row_parallel(q_start, q_local));
        rp.set_default(ProjectionKind::LmHead, LoraProjectionShard::make_col_parallel_contiguous(v_start, v_local));

        if (global_mamba_cfg_opt != nullptr) {
            auto spans_res = blocks::compute_mamba2_ssm_in_row_spans(*global_mamba_cfg_opt, g.mamba_shard);
            if (spans_res.ok()) {
                rp.set_default(
                    ProjectionKind::SsmIn,
                    LoraProjectionShard::make_col_parallel_gathered(std::move(spans_res.value())));
            }
            rp.set_default(
                ProjectionKind::SsmOut,
                LoraProjectionShard::make_row_parallel(g.mamba_shard.d_inner_start, g.mamba_shard.d_inner_local));
        }

        bool set_moe_default = false;
        for (const auto& ml : g.shared_ffn_layers) {
            auto up_sh = LoraProjectionShard::make_col_parallel_contiguous(ml.shared_ffn_start, ml.shared_ffn_local);
            auto dn_sh = LoraProjectionShard::make_row_parallel(ml.shared_ffn_start, ml.shared_ffn_local);
            if (!set_moe_default) {
                rp.set_default(ProjectionKind::MoeUp, up_sh);
                rp.set_default(ProjectionKind::MoeDown, dn_sh);
                set_moe_default = true;
            }
            rp.add_layer_override(ml.layer_idx, ProjectionKind::MoeUp, std::move(up_sh));
            rp.add_layer_override(ml.layer_idx, ProjectionKind::MoeDown, std::move(dn_sh));
        }
        plan.ranks.push_back(std::move(rp));
    }
    return plan;
}

LoraTpShardPlan NemotronHMoeRunner::build_lora_tp_shard_plan() const {
    if (!loaded_ || ranks_.empty()) {
        return LoraTpShardPlan{};
    }
    std::vector<NemotronRankShardGeometry> geom;
    geom.reserve(ranks_.size());
    for (const auto& rs : ranks_) {
        NemotronRankShardGeometry g{};
        g.device_id   = rs.device_id;
        g.kv_assign   = rs.kv_assign;
        g.mamba_shard = rs.mamba_shard;
        g.vocab_shard = rs.vocab_shard;
        for (uint32_t l = 0u; l < rs.layers.size(); ++l) {
            if (rs.layers[l].kind == LayerKind::Moe && rs.layers[l].moe.has_shared_expert()) {
                const auto& mc = rs.layers[l].moe.config();
                g.shared_ffn_layers.push_back(NemotronSharedFfnLayerShard{
                    l, mc.shared_ffn_row_offset, mc.shared_ffn_local});
            }
        }
        geom.push_back(std::move(g));
    }
    const kernels::Mamba2Config* mamba_opt = (n_mamba_layers_ > 0u) ? &global_mamba_cfg_ : nullptr;
    return build_nemotron_h_moe_lora_tp_shard_plan(geom, spec_.head_dim, mamba_opt);
}

} // namespace valinor::engine::models

namespace valinor::engine {

std::unique_ptr<IModelRunner> make_nemotron_h_moe_runner() {
    return std::make_unique<models::NemotronHMoeRunner>();
}

} // namespace valinor::engine
