#include "valinor/engine/kernels/moe_kernels.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/core/diagnostics.hpp"
#include "quant_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace valinor::engine::kernels {

namespace {

constexpr size_t align_up_128_sz(size_t bytes) noexcept {
    return (bytes + 127u) & ~size_t{127u};
}

constexpr uint32_t align_up_32_u32(uint32_t v) noexcept {
    return (v + 31u) & ~31u;
}

} // namespace

std::string_view moe_router_activation_name(MoeRouterActivation act) noexcept {
    switch (act) {
        case MoeRouterActivation::Sigmoid: return "sigmoid";
        case MoeRouterActivation::Softmax: return "softmax";
    }
    return "unknown";
}

core::Status validate_moe_router_config(const MoeRouterConfig& cfg) {
    if (cfg.hidden_size == 0u || cfg.n_experts == 0u || cfg.n_experts > kMaxMoeExperts ||
        cfg.top_k == 0u || cfg.top_k > kMaxMoeTopK || cfg.top_k > cfg.n_experts) {
        const std::string ctx =
            "H=" + std::to_string(cfg.hidden_size) +
            " E=" + std::to_string(cfg.n_experts) +
            " K=" + std::to_string(cfg.top_k);
        core::log_diag_error(
            "engine", "moe", "Invalid MoE router configuration",
            ctx,
            "Ensure H > 0, 1 <= E <= 1024, and 1 <= top_k <= min(16, E)");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "validate_moe_router_config: invalid dimensions (" + ctx + ")");
    }
    if (!std::isfinite(cfg.weight_scale) || cfg.weight_scale <= 0.0f) {
        const std::string ctx = "weight_scale=" + std::to_string(cfg.weight_scale);
        core::log_diag_error(
            "engine", "moe", "Invalid MoE router weight_scale",
            ctx,
            "Provide a finite positive router weight_scale (e.g. 1.0 or 2.5)");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "validate_moe_router_config: weight_scale must be finite and > 0");
    }
    return core::Status::Ok();
}

core::Status validate_moe_dispatch_config(const MoeDispatchConfig& cfg) {
    MoeRouterConfig rcfg{};
    rcfg.hidden_size       = cfg.hidden_size;
    rcfg.n_experts         = cfg.n_experts;
    rcfg.top_k             = cfg.top_k;
    rcfg.activation        = cfg.router_activation;
    rcfg.normalize_weights = cfg.normalize_weights;
    rcfg.weight_scale      = cfg.weight_scale;
    if (auto st = validate_moe_router_config(rcfg); !st.ok()) {
        return st;
    }
    if (cfg.expert_ffn_local == 0u) {
        core::log_diag_error(
            "engine", "moe", "Invalid MoE expert_ffn_local=0",
            "expert_ffn_local=0",
            "Ensure local expert intermediate width > 0 before MoE kernel dispatch");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "validate_moe_dispatch_config: expert_ffn_local must be > 0");
    }
    if (!is_valid_quant_id(cfg.up_quant) || !is_valid_quant_id(cfg.down_quant)) {
        const std::string ctx =
            "up_quant=" + std::string(quant_id_name(cfg.up_quant)) +
            " down_quant=" + std::string(quant_id_name(cfg.down_quant));
        core::log_diag_error(
            "engine", "moe", "Invalid MoE expert quant type",
            ctx,
            "Use an active Tier-A quantization format for expert up/down weights");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "validate_moe_dispatch_config: invalid up_quant or down_quant");
    }
    return core::Status::Ok();
}

MoeScratchLayout plan_moe_scratch(const MoeDispatchConfig& cfg, uint32_t T) noexcept {
    MoeScratchLayout lay{};
    if (T == 0u || cfg.hidden_size == 0u || cfg.expert_ffn_local == 0u ||
        cfg.n_experts == 0u || cfg.n_experts > kMaxMoeExperts ||
        cfg.top_k == 0u || cfg.top_k > kMaxMoeTopK || cfg.top_k > cfg.n_experts) {
        return lay;
    }

    const uint32_t eff_max_slab = (cfg.max_slab_tokens == 0u) ? kDefaultMoePrefillSlabToks : cfg.max_slab_tokens;
    const uint32_t slab_T       = std::min(T, eff_max_slab);
    const uint32_t M            = slab_T * cfg.top_k;
    const uint32_t E            = cfg.n_experts;
    const uint32_t H            = cfg.hidden_size;
    const uint32_t N            = cfg.expert_ffn_local;
    // Use BM=128 grouped prefill tiles once average routed tokens/expert >= 32 (e.g. T >= 683 on E=128,K=6)
    // so experts with <= 128 tokens fit in a single M-tile (nearly halving GDDR6 + PCIe expert weight reads!).
    const uint32_t tile_bm      = (slab_T <= 16u) ? 16u : ((M >= E * 32u) ? 128u : 64u);
    const uint32_t max_tiles    = std::min(M, E + (M + tile_bm - 1u) / tile_bm);
    const uint32_t n_blocks     = (M > kMoeBucketChunkPairs)
                                      ? ((M + kMoeBucketChunkPairs - 1u) / kMoeBucketChunkPairs)
                                      : 0u;

    lay.slab_tokens     = slab_T;
    lay.tile_bm         = tile_bm;
    lay.max_m_tiles     = max_tiles;
    lay.n_bucket_blocks = n_blocks;

    size_t cur = 0u;
    auto alloc = [&](size_t bytes) noexcept -> size_t {
        const size_t off = cur;
        cur += align_up_128_sz(bytes);
        return off;
    };

    lay.router_logits_off   = alloc(static_cast<size_t>(slab_T) * E * sizeof(float));
    lay.topk_ids_off        = alloc(static_cast<size_t>(M) * sizeof(int32_t));
    lay.topk_weights_off    = alloc(static_cast<size_t>(M) * sizeof(float));
    lay.expert_counts_off   = alloc(static_cast<size_t>(E) * sizeof(uint32_t));
    lay.expert_offsets_off  = alloc(static_cast<size_t>(E + 1u) * sizeof(uint32_t));
    lay.sorted_pair_idx_off = alloc(static_cast<size_t>(M) * sizeof(uint32_t));
    lay.pair_to_sorted_off  = alloc(static_cast<size_t>(M) * sizeof(uint32_t));
    lay.tile_count_off      = alloc(sizeof(uint32_t));
    lay.tile_expert_id_off  = alloc(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
    lay.tile_m_start_off    = alloc(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
    lay.tile_m_count_off    = alloc(static_cast<size_t>(max_tiles) * sizeof(uint32_t));
    lay.block_hist_off      = (n_blocks > 0u)
                                  ? alloc(static_cast<size_t>(n_blocks) * E * sizeof(uint32_t))
                                  : cur;

    // Aliased I/O region:
    //   UP phase:   x_sorted_f16 [M, H] (FP16) OR x_sorted_fp8 [M, align32(H)] + sx_sorted [M]
    //   DOWN phase: down_sorted_f32 [M, H] (FP32)
    const size_t x_sorted_f16_bytes = align_up_128_sz(static_cast<size_t>(M) * H * sizeof(uint16_t));
    const size_t x_fp8_bytes        = align_up_128_sz(static_cast<size_t>(M) * align_up_32_u32(H));
    const size_t sx_bytes           = align_up_128_sz(static_cast<size_t>(M) * sizeof(float));
    const size_t x_fp8_total        = x_fp8_bytes + sx_bytes;
    const size_t down_f32_bytes     = align_up_128_sz(static_cast<size_t>(M) * H * sizeof(float));
    const size_t io_alias_bytes     = std::max({x_sorted_f16_bytes, x_fp8_total, down_f32_bytes});

    lay.io_alias_off        = alloc(io_alias_bytes);
    lay.x_sorted_sx_rel_off = x_fp8_bytes;

    // Persistent UP -> DOWN intermediate buffer (down_exps always uses exact FP16 WMMA due to ReLU^2 range)
    lay.inter_f16_off = alloc(static_cast<size_t>(M) * N * sizeof(uint16_t));
    lay.inter_fp8_off = cur;
    lay.sx_inter_off  = cur;

    lay.total_bytes = cur;
    return lay;
}

size_t moe_required_scratch_bytes(const MoeDispatchConfig& cfg, uint32_t T) noexcept {
    return plan_moe_scratch(cfg, T).total_bytes;
}

core::Status launch_moe_router_topk(
    const runtime::HipStream& stream,
    const MoeRouterConfig& cfg,
    const void* x_norm_f16,
    const float* router_w_f32,
    const float* router_bias_f32,
    uint32_t T,
    float* router_logits_scratch_f32,
    int32_t* topk_ids_out,
    float* topk_weights_out) {
    if (auto st = validate_moe_router_config(cfg); !st.ok()) {
        return st;
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (x_norm_f16 == nullptr || router_w_f32 == nullptr || router_logits_scratch_f32 == nullptr ||
        topk_ids_out == nullptr || topk_weights_out == nullptr) {
        core::log_diag_error(
            "engine", "moe", "Null buffer passed to launch_moe_router_topk",
            "T=" + std::to_string(T) + " E=" + std::to_string(cfg.n_experts),
            "Provide valid device pointers for x_norm_f16, router_w_f32, logits scratch, and outputs");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_moe_router_topk: null device pointer");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_moe_router_topk: invalid HipStream");
    }
    return detail::hip_launch_moe_router_topk(
        stream,
        x_norm_f16,
        router_w_f32,
        router_bias_f32,
        T,
        cfg.hidden_size,
        cfg.n_experts,
        cfg.top_k,
        static_cast<uint32_t>(cfg.activation),
        cfg.normalize_weights,
        cfg.weight_scale,
        router_logits_scratch_f32,
        topk_ids_out,
        topk_weights_out);
#else
    (void)stream;
    (void)router_bias_f32;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_moe_router_topk requires HIP");
#endif
}

core::Status launch_relu2_inplace_f16(
    const runtime::HipStream& stream,
    void* data_f16,
    uint64_t count) {
    if (count == 0ull) {
        return core::Status::Ok();
    }
    if (data_f16 == nullptr) {
        core::log_diag_error(
            "engine", "moe", "Null data_f16 passed to launch_relu2_inplace_f16",
            "count=" + std::to_string(count),
            "Provide a valid device FP16 buffer pointer");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_relu2_inplace_f16: null data_f16");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_relu2_inplace_f16: invalid HipStream");
    }
    return detail::hip_launch_relu2_inplace_f16(stream, data_f16, count);
#else
    (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_relu2_inplace_f16 requires HIP");
#endif
}

core::Status moe_routed_forward_f16_in_f32_out(
    const runtime::HipStream& stream,
    const MoeDispatchConfig& cfg,
    const MoeExpertDeviceTable& experts,
    const void* x_norm_f16,
    const float* router_w_f32,
    const float* router_bias_f32,
    float* out_partial_f32,
    uint32_t T,
    void* scratch_dev,
    size_t scratch_bytes,
    bool accumulate_out,
    int32_t* router_ids_mirror_dev,
    const GemmPeerPushF16* peer_push_f16) {
    if (auto st = validate_moe_dispatch_config(cfg); !st.ok()) {
        return st;
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (!experts.valid() || experts.n_experts != cfg.n_experts ||
        experts.expert_ffn_local != cfg.expert_ffn_local ||
        experts.hidden_size != cfg.hidden_size ||
        experts.up_quant != cfg.up_quant ||
        experts.down_quant != cfg.down_quant) {
        core::log_diag_error(
            "engine", "moe", "MoeExpertDeviceTable mismatch with MoeDispatchConfig",
            "cfg_E=" + std::to_string(cfg.n_experts) +
                " tbl_E=" + std::to_string(experts.n_experts) +
                " cfg_N=" + std::to_string(cfg.expert_ffn_local) +
                " tbl_N=" + std::to_string(experts.expert_ffn_local),
            "Rebuild MoeExpertPointerTable to match layer dimensions and quant types");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "moe_routed_forward: invalid or mismatched MoeExpertDeviceTable");
    }
    if (x_norm_f16 == nullptr || router_w_f32 == nullptr || out_partial_f32 == nullptr) {
        core::log_diag_error(
            "engine", "moe", "Null I/O pointer passed to moe_routed_forward",
            "T=" + std::to_string(T),
            "Provide valid device pointers for x_norm_f16, router_w_f32, and out_partial_f32");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "moe_routed_forward: null x_norm_f16, router_w_f32, or out_partial_f32");
    }

    const MoeScratchLayout full_lay = plan_moe_scratch(cfg, T);
    if (scratch_dev == nullptr || scratch_bytes < full_lay.total_bytes) {
        const std::string ctx =
            "required=" + std::to_string(full_lay.total_bytes) +
            " provided=" + std::to_string(scratch_bytes) +
            " T=" + std::to_string(T);
        core::log_diag_error(
            "engine", "moe", "Insufficient MoE scratch buffer",
            ctx,
            "Pre-allocate at least moe_required_scratch_bytes(cfg, max_T) bytes in ActivationScratch");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "moe_routed_forward: insufficient scratch buffer (" + ctx + ")");
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "moe_routed_forward: invalid HipStream");
    }
    const detail::QuantKernelOps* up_ops   = detail::find_quant_ops(cfg.up_quant);
    const detail::QuantKernelOps* down_ops = detail::find_quant_ops(cfg.down_quant);
    if (up_ops == nullptr || up_ops->moe_up_relu2_f16 == nullptr ||
        down_ops == nullptr || down_ops->moe_down_f32 == nullptr) {
        const std::string ctx =
            "up_quant=" + std::string(quant_id_name(cfg.up_quant)) +
            " down_quant=" + std::string(quant_id_name(cfg.down_quant));
        core::log_diag_error(
            "engine", "moe", "MoE quant kernel ops not compiled in active binary",
            ctx,
            "Configure CMake with -DVALINOR_QUANTS=ALL to enable all 33 Tier-A quant kernels");
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "moe_routed_forward: quant not compiled (" + ctx + ")");
    }

    const uint32_t eff_max_slab = (cfg.max_slab_tokens == 0u) ? kDefaultMoePrefillSlabToks : cfg.max_slab_tokens;
    const bool     g12_dev      = is_gfx12_native_wmma_enabled() && is_gfx12_device(stream.device_id());

    auto* const base_ptr = static_cast<uint8_t*>(scratch_dev);
    const auto* x_bytes  = static_cast<const uint8_t*>(x_norm_f16);

    for (uint32_t t_off = 0u; t_off < T; t_off += eff_max_slab) {
        const uint32_t slab_T = std::min(eff_max_slab, T - t_off);
        const MoeScratchLayout lay = plan_moe_scratch(cfg, slab_T);
        const uint32_t M = slab_T * cfg.top_k;

        auto* logits_f32      = reinterpret_cast<float*>(base_ptr + lay.router_logits_off);
        auto* topk_ids        = reinterpret_cast<int32_t*>(base_ptr + lay.topk_ids_off);
        auto* topk_weights    = reinterpret_cast<float*>(base_ptr + lay.topk_weights_off);
        auto* expert_counts   = reinterpret_cast<uint32_t*>(base_ptr + lay.expert_counts_off);
        auto* expert_offsets  = reinterpret_cast<uint32_t*>(base_ptr + lay.expert_offsets_off);
        auto* sorted_pair_idx = reinterpret_cast<uint32_t*>(base_ptr + lay.sorted_pair_idx_off);
        auto* pair_to_sorted  = reinterpret_cast<uint32_t*>(base_ptr + lay.pair_to_sorted_off);
        auto* tile_count_dev  = reinterpret_cast<uint32_t*>(base_ptr + lay.tile_count_off);
        auto* tile_expert_id  = reinterpret_cast<uint32_t*>(base_ptr + lay.tile_expert_id_off);
        auto* tile_m_start    = reinterpret_cast<uint32_t*>(base_ptr + lay.tile_m_start_off);
        auto* tile_m_count    = reinterpret_cast<uint32_t*>(base_ptr + lay.tile_m_count_off);
        auto* block_hist      = reinterpret_cast<uint32_t*>(base_ptr + lay.block_hist_off);
        auto* io_alias        = base_ptr + lay.io_alias_off;
        auto* inter_f16       = static_cast<void*>(base_ptr + lay.inter_f16_off);
        auto* inter_fp8       = base_ptr + lay.inter_fp8_off;
        auto* sx_inter        = reinterpret_cast<float*>(base_ptr + lay.sx_inter_off);

        const void* slab_x   = x_bytes + static_cast<size_t>(t_off) * cfg.hidden_size * sizeof(uint16_t);
        float*      slab_out = out_partial_f32 + static_cast<size_t>(t_off) * cfg.hidden_size;

        // 1. Router + optional fused zero-atomic bucketing for decode/verify (T in [2..16], E <= 256, M <= 256)
        int32_t* mirror_ptr = (router_ids_mirror_dev != nullptr && t_off == 0u && slab_T <= 32u)
                                  ? router_ids_mirror_dev
                                  : nullptr;
        const bool fuse_topk_bucket =
            (slab_T >= 2u && slab_T <= 16u && cfg.n_experts <= 256u && cfg.top_k <= 16u && M <= 256u);
        const GemmPeerPushF16* slab_peer_f16 = (T <= eff_max_slab) ? peer_push_f16 : nullptr;

        if (fuse_topk_bucket) {
            if (auto st = detail::hip_launch_moe_router_topk_and_bucket(
                    stream, slab_x, router_w_f32, router_bias_f32,
                    slab_T, cfg.hidden_size, cfg.n_experts, cfg.top_k, lay.tile_bm,
                    static_cast<uint32_t>(cfg.router_activation),
                    cfg.normalize_weights, cfg.weight_scale,
                    logits_f32, topk_ids, topk_weights, mirror_ptr,
                    expert_counts, expert_offsets, sorted_pair_idx, pair_to_sorted,
                    tile_count_dev, tile_expert_id, tile_m_start, tile_m_count); !st.ok()) {
                return st;
            }
        } else {
            if (auto st = detail::hip_launch_moe_router_topk(
                    stream, slab_x, router_w_f32, router_bias_f32,
                    slab_T, cfg.hidden_size, cfg.n_experts, cfg.top_k,
                    static_cast<uint32_t>(cfg.router_activation),
                    cfg.normalize_weights, cfg.weight_scale,
                    logits_f32, topk_ids, topk_weights, mirror_ptr); !st.ok()) {
                return st;
            }
        }

        detail::MoeGroupedSchedule sched{};
        sched.tile_count_dev        = tile_count_dev;
        sched.tile_expert_id        = tile_expert_id;
        sched.tile_m_start          = tile_m_start;
        sched.tile_m_count          = tile_m_count;
        sched.max_m_tiles           = lay.max_m_tiles;
        sched.row_tile_stride_bytes = experts.up_row_tile_stride;
        sched.tile_bm               = lay.tile_bm;

        if (slab_T == 1u) {
            // Ultra-low-latency T = 1 direct indexed path (skips bucketing & gather completely!)
            if (auto st = up_ops->moe_up_relu2_f16(
                    stream, experts.up_ptrs_dev, topk_ids, sched,
                    slab_x, inter_f16, 1u, cfg.top_k, cfg.expert_ffn_local, cfg.hidden_size); !st.ok()) {
                return st;
            }
            sched.row_tile_stride_bytes = experts.down_row_tile_stride;
            auto* down_f32 = reinterpret_cast<float*>(io_alias);
            if (auto st = down_ops->moe_down_f32(
                    stream, experts.down_ptrs_dev, topk_ids, sched,
                    inter_f16, down_f32, 1u, cfg.top_k, cfg.hidden_size, cfg.expert_ffn_local); !st.ok()) {
                return st;
            }
            if (auto st = detail::hip_launch_moe_scatter_weighted_reduce(
                    stream, down_f32, nullptr, topk_weights, slab_out,
                    1u, cfg.top_k, cfg.hidden_size, accumulate_out, slab_peer_f16); !st.ok()) {
                return st;
            }
            continue;
        }

        // 2. Zero-atomic GPU expert bucketing & dynamic tile schedule generation (when not fused above)
        if (!fuse_topk_bucket) {
            if (auto st = detail::hip_launch_moe_bucket_tokens(
                    stream, topk_ids, M, cfg.n_experts, lay.tile_bm, lay.n_bucket_blocks,
                    block_hist, expert_counts, expert_offsets, sorted_pair_idx, pair_to_sorted,
                    tile_count_dev, tile_expert_id, tile_m_start, tile_m_count); !st.ok()) {
                return st;
            }
        }

        // Routed MoE projections feed squared-ReLU (ReLU^2), which squares any per-expert
        // single-scale FP8 E4M3 quantization error across all 23 MoE layers (causing >1.3 logit
        // swings and top-1 flips on multi-turn chat / 2K prompts while being weight-bandwidth
        // bound at low tokens/expert). Keep exact FP16 WMMA on both up_exps and down_exps!
        const bool use_fp8_up   = false;
        const bool use_fp8_down = false;
        (void)g12_dev;

        // 3. Gather activations into expert-contiguous order + Grouped Up + ReLU²
        if (use_fp8_up) {
            const uint32_t H_pad32 = align_up_32_u32(cfg.hidden_size);
            auto*          x_fp8   = io_alias;
            auto*          sx_srt  = reinterpret_cast<float*>(io_alias + lay.x_sorted_sx_rel_off);
            if (auto st = detail::hip_launch_moe_gather_quantize_fp8(
                    stream, slab_x, sorted_pair_idx, x_fp8, sx_srt,
                    M, cfg.top_k, cfg.hidden_size, H_pad32); !st.ok()) {
                return st;
            }
            if (auto st = up_ops->moe_up_relu2_f16_gfx12_fp8(
                    stream, experts.up_ptrs_dev, experts.up_fp8_scales_dev, sched,
                    x_fp8, sx_srt, inter_f16, cfg.expert_ffn_local, cfg.hidden_size, H_pad32); !st.ok()) {
                return st;
            }
        } else {
            // Gather-free UP across ALL T (decode, verify, and FP16 prefill): index slab_x [T, H] directly
            // via sorted_pair_idx[s] / top_k! Eliminates 23 k_moe_gather_f16 launches/chunk AND shrinks
            // X cache footprint by top_k (6x, fitting inside 64/80 MiB MALL/IC!).
            sched.sorted_pair_idx = sorted_pair_idx;
            if (auto st = up_ops->moe_up_relu2_f16(
                    stream, experts.up_ptrs_dev, topk_ids, sched,
                    slab_x, inter_f16, slab_T, cfg.top_k, cfg.expert_ffn_local, cfg.hidden_size); !st.ok()) {
                return st;
            }
            sched.sorted_pair_idx = nullptr;
        }

        // 4. Grouped Down projection (reuses io_alias as down_sorted_f32!)
        sched.row_tile_stride_bytes = experts.down_row_tile_stride;
        auto* down_sorted_f32 = reinterpret_cast<float*>(io_alias);
        if (use_fp8_down) {
            const uint32_t N_pad32 = align_up_32_u32(cfg.expert_ffn_local);
            if (auto st = detail::hip_launch_moe_quantize_f16_to_fp8(
                    stream, inter_f16, inter_fp8, sx_inter,
                    M, cfg.expert_ffn_local, N_pad32); !st.ok()) {
                return st;
            }
            if (auto st = down_ops->moe_down_f32_gfx12_fp8(
                    stream, experts.down_ptrs_dev, experts.down_fp8_scales_dev, sched,
                    inter_fp8, sx_inter, down_sorted_f32, cfg.hidden_size, cfg.expert_ffn_local, N_pad32); !st.ok()) {
                return st;
            }
        } else {
            if (auto st = down_ops->moe_down_f32(
                    stream, experts.down_ptrs_dev, topk_ids, sched,
                    inter_f16, down_sorted_f32, slab_T, cfg.top_k, cfg.hidden_size, cfg.expert_ffn_local); !st.ok()) {
                return st;
            }
        }

        // 5. Deterministic weighted scatter-reduce (zero atomicAdd!, optional fused BAR1 FP16 peer push + signal)
        if (auto st = detail::hip_launch_moe_scatter_weighted_reduce(
                stream, down_sorted_f32, pair_to_sorted, topk_weights, slab_out,
                slab_T, cfg.top_k, cfg.hidden_size, accumulate_out, slab_peer_f16); !st.ok()) {
            return st;
        }
    }
    return core::Status::Ok();
#else
    (void)stream;
    (void)router_bias_f32;
    (void)accumulate_out;
    (void)router_ids_mirror_dev;
    (void)peer_push_f16;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "moe_routed_forward requires HIP");
#endif
}

core::Status preload_moe_kernels_module(const runtime::HipStream& stream) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "preload_moe_kernels_module: invalid HipStream");
    }
    return detail::hip_preload_moe_kernels_module(stream);
#else
    (void)stream;
    return core::Status::Ok();
#endif
}

// ---------------------------------------------------------------------------
// Zone 1 Pure-C++ FP64 CPU References
// ---------------------------------------------------------------------------
core::Status moe_router_reference_cpu(
    const MoeRouterConfig& cfg,
    std::span<const uint16_t> x_norm_f16,
    std::span<const float> router_w_f32,
    std::span<const float> router_bias_f32,
    uint32_t T,
    std::span<int32_t> topk_ids_out,
    std::span<float> topk_weights_out) {
    if (auto st = validate_moe_router_config(cfg); !st.ok()) {
        return st;
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    const size_t H = cfg.hidden_size;
    const size_t E = cfg.n_experts;
    const size_t K = cfg.top_k;
    if (x_norm_f16.size() < static_cast<size_t>(T) * H ||
        router_w_f32.size() < E * H ||
        (!router_bias_f32.empty() && router_bias_f32.size() < E) ||
        topk_ids_out.size() < static_cast<size_t>(T) * K ||
        topk_weights_out.size() < static_cast<size_t>(T) * K) {
        core::log_diag_error(
            "engine", "moe", "Buffer size mismatch in moe_router_reference_cpu",
            "T=" + std::to_string(T) + " H=" + std::to_string(H) + " E=" + std::to_string(E) + " K=" + std::to_string(K),
            "Ensure input/output spans match [T, H], [E, H], and [T, K] sizes");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "moe_router_reference_cpu: buffer size mismatch");
    }

    std::vector<double> logits(E);
    std::vector<double> probs(E);
    std::vector<double> scores(E);
    std::vector<uint8_t> used(E);

    for (uint32_t t = 0u; t < T; ++t) {
        const size_t x_off = static_cast<size_t>(t) * H;
        for (size_t e = 0u; e < E; ++e) {
            double acc = 0.0;
            const size_t w_off = e * H;
            for (size_t h = 0u; h < H; ++h) {
                acc += static_cast<double>(f16_to_f32(x_norm_f16[x_off + h])) *
                       static_cast<double>(router_w_f32[w_off + h]);
            }
            logits[e] = acc;
        }

        if (cfg.activation == MoeRouterActivation::Sigmoid) {
            for (size_t e = 0u; e < E; ++e) {
                const double lc = std::isfinite(logits[e]) ? std::clamp(logits[e], -88.0, 88.0) : -88.0;
                const double p  = 1.0 / (1.0 + std::exp(-lc));
                probs[e]        = p;
                const double b  = router_bias_f32.empty() ? 0.0 : static_cast<double>(router_bias_f32[e]);
                scores[e]       = p + b;
            }
        } else {
            double max_l = -std::numeric_limits<double>::infinity();
            for (size_t e = 0u; e < E; ++e) {
                const double v = std::isfinite(logits[e]) ? logits[e] : -88.0;
                max_l          = std::max(max_l, v);
            }
            double sum_ex = 0.0;
            for (size_t e = 0u; e < E; ++e) {
                const double v = std::isfinite(logits[e]) ? std::max(logits[e] - max_l, -88.0) : -88.0;
                probs[e]       = std::exp(v);
                sum_ex        += probs[e];
            }
            const double inv_s = (sum_ex > 0.0) ? (1.0 / sum_ex) : 0.0;
            for (size_t e = 0u; e < E; ++e) {
                probs[e]      *= inv_s;
                const double b = router_bias_f32.empty() ? 0.0 : static_cast<double>(router_bias_f32[e]);
                scores[e]      = probs[e] + b;
            }
        }

        std::fill(used.begin(), used.end(), uint8_t{0});
        double w_denom = 0.0;
        const size_t out_off = static_cast<size_t>(t) * K;
        for (size_t k = 0u; k < K; ++k) {
            double best_s = -std::numeric_limits<double>::infinity();
            size_t best_e = 0u;
            bool   found  = false;
            for (size_t e = 0u; e < E; ++e) {
                if (used[e] != 0u) {
                    continue;
                }
                if (!found || scores[e] > best_s) {
                    // Strict > guarantees lower expert ID wins exact ties!
                    best_s = scores[e];
                    best_e = e;
                    found  = true;
                }
            }
            used[best_e]             = 1u;
            topk_ids_out[out_off + k] = static_cast<int32_t>(best_e);
            w_denom                  += probs[best_e];
        }
        for (size_t k = 0u; k < K; ++k) {
            const size_t e = static_cast<size_t>(topk_ids_out[out_off + k]);
            double       w = probs[e];
            if (cfg.normalize_weights) {
                w = w / (w_denom + 1e-20);
            }
            w *= static_cast<double>(cfg.weight_scale);
            topk_weights_out[out_off + k] = static_cast<float>(w);
        }
    }
    return core::Status::Ok();
}

core::Status moe_reference_cpu(
    const MoeCpuReferenceParams& params,
    std::span<float> out_f32,
    std::span<int32_t> optional_topk_ids_out,
    std::span<float> optional_topk_weights_out) {
    if (auto st = validate_moe_router_config(params.router); !st.ok()) {
        return st;
    }
    if (params.T == 0u) {
        return core::Status::Ok();
    }
    const size_t T = params.T;
    const size_t H = params.router.hidden_size;
    const size_t E = params.router.n_experts;
    const size_t K = params.router.top_k;
    const size_t N = params.expert_ffn_local;
    const size_t S = params.shared_ffn_local;

    if (out_f32.size() < T * H || params.x_norm_f16.size() < T * H) {
        core::log_diag_error(
            "engine", "moe", "Output/input span too small in moe_reference_cpu",
            "T=" + std::to_string(T) + " H=" + std::to_string(H),
            "Provide x_norm_f16 and out_f32 spans of size >= T * H");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "moe_reference_cpu: x_norm_f16 or out_f32 too small");
    }
    if (N > 0u) {
        if (params.up_experts_f32.size() != E || params.down_experts_f32.size() != E) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "moe_reference_cpu: up_experts_f32/down_experts_f32 count must equal n_experts");
        }
        for (size_t e = 0u; e < E; ++e) {
            if (params.up_experts_f32[e].size() < N * H || params.down_experts_f32[e].size() < H * N) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "moe_reference_cpu: expert weight span size mismatch");
            }
        }
    }
    if (S > 0u && (params.shared_up_f32.size() < S * H || params.shared_down_f32.size() < H * S)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "moe_reference_cpu: shared expert weight span size mismatch");
    }

    std::vector<int32_t> topk_ids(T * K, 0);
    std::vector<float>   topk_weights(T * K, 0.0f);
    if (N > 0u) {
        if (auto st = moe_router_reference_cpu(
                params.router, params.x_norm_f16, params.router_w_f32, params.router_bias_f32,
                params.T, topk_ids, topk_weights); !st.ok()) {
            return st;
        }
        if (optional_topk_ids_out.size() >= T * K) {
            std::copy(topk_ids.begin(), topk_ids.end(), optional_topk_ids_out.begin());
        }
        if (optional_topk_weights_out.size() >= T * K) {
            std::copy(topk_weights.begin(), topk_weights.end(), optional_topk_weights_out.begin());
        }
    }

    std::vector<double> inter(std::max(N, S), 0.0);
    for (size_t t = 0u; t < T; ++t) {
        const size_t x_off = t * H;
        std::vector<double> acc_out(H, 0.0);

        // Shared expert: ReLU²(x @ W_sh_up^T) @ W_sh_down^T
        if (S > 0u) {
            for (size_t s = 0u; s < S; ++s) {
                double dot = 0.0;
                const size_t w_off = s * H;
                for (size_t h = 0u; h < H; ++h) {
                    dot += static_cast<double>(f16_to_f32(params.x_norm_f16[x_off + h])) *
                           static_cast<double>(params.shared_up_f32[w_off + h]);
                }
                const double r = (dot > 0.0) ? (dot * dot) : 0.0;
                // Match FP16 intermediate boundary
                inter[s] = static_cast<double>(f16_to_f32(f32_to_f16(static_cast<float>(r))));
            }
            for (size_t h = 0u; h < H; ++h) {
                double dot = 0.0;
                const size_t w_off = h * S;
                for (size_t s = 0u; s < S; ++s) {
                    dot += inter[s] * static_cast<double>(params.shared_down_f32[w_off + s]);
                }
                acc_out[h] += dot;
            }
        }

        // Routed experts: sum_k w_k * (ReLU²(x @ W_up[e_k]^T) @ W_down[e_k]^T)
        if (N > 0u) {
            for (size_t k = 0u; k < K; ++k) {
                const size_t e = static_cast<size_t>(topk_ids[t * K + k]);
                const double w = static_cast<double>(topk_weights[t * K + k]);
                const auto   w_up   = params.up_experts_f32[e];
                const auto   w_down = params.down_experts_f32[e];
                for (size_t n = 0u; n < N; ++n) {
                    double dot = 0.0;
                    const size_t w_off = n * H;
                    for (size_t h = 0u; h < H; ++h) {
                        dot += static_cast<double>(f16_to_f32(params.x_norm_f16[x_off + h])) *
                               static_cast<double>(w_up[w_off + h]);
                    }
                    const double r = (dot > 0.0) ? (dot * dot) : 0.0;
                    inter[n] = static_cast<double>(f16_to_f32(f32_to_f16(static_cast<float>(r))));
                }
                for (size_t h = 0u; h < H; ++h) {
                    double dot = 0.0;
                    const size_t w_off = h * N;
                    for (size_t n = 0u; n < N; ++n) {
                        dot += inter[n] * static_cast<double>(w_down[w_off + n]);
                    }
                    acc_out[h] += w * dot;
                }
            }
        }

        for (size_t h = 0u; h < H; ++h) {
            out_f32[x_off + h] = static_cast<float>(acc_out[h]);
        }
    }
    return core::Status::Ok();
}

} // namespace valinor::engine::kernels
