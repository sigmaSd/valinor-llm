#include "valinor/engine/blocks/attention_block.hpp"

#include "valinor/engine/kv/elastic_kv.hpp"

#include <algorithm>

namespace valinor::engine::blocks {

core::Status AttentionBlock::validate() const {
    if (cfg_.hidden_size == 0u || cfg_.head_dim == 0u || (cfg_.head_dim % kernels::kKvSubBlock) != 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "AttentionBlock: invalid hidden_size or head_dim");
    }
    if (!has_local_work()) {
        return core::Status::Ok();
    }
    if (cfg_.n_head_kv_local == 0u || cfg_.gqa_ratio_global == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "AttentionBlock: invalid KV head geometry");
    }
    const uint32_t q_dim  = cfg_.n_head_q_local * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.n_head_kv_local * cfg_.head_dim;
    if (!weights_.W_q.valid() || weights_.W_q.rows != q_dim || weights_.W_q.cols != cfg_.hidden_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "AttentionBlock: invalid W_q");
    }
    if (!weights_.W_k.valid() || weights_.W_k.rows != kv_dim || weights_.W_k.cols != cfg_.hidden_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "AttentionBlock: invalid W_k");
    }
    if (!weights_.W_v.valid() || weights_.W_v.rows != kv_dim || weights_.W_v.cols != cfg_.hidden_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "AttentionBlock: invalid W_v");
    }
    if (weights_.has_gate &&
        (!weights_.W_gate.valid() || weights_.W_gate.rows != q_dim || weights_.W_gate.cols != cfg_.hidden_size)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "AttentionBlock: invalid W_gate");
    }
    if (!weights_.W_o.valid() || weights_.W_o.rows != cfg_.hidden_size || weights_.W_o.cols != q_dim) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "AttentionBlock: invalid W_o");
    }
    return core::Status::Ok();
}

size_t AttentionBlock::required_gemm_scratch_bytes(uint32_t T, uint32_t split_k_override) const noexcept {
    if (!has_local_work() || T == 0u) {
        return 0u;
    }
    const uint32_t q_dim  = cfg_.n_head_q_local * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.n_head_kv_local * cfg_.head_dim;
    const uint32_t g_dim  = weights_.has_gate ? q_dim : 0u;
    const size_t   qkvg   = kernels::gemm_qkvg_required_scratch_bytes(
        q_dim, kv_dim, kv_dim, g_dim, cfg_.hidden_size, T, split_k_override);
    const size_t   wo     = kernels::gemm_required_scratch_bytes(
        cfg_.hidden_size, q_dim, T, split_k_override);
    return std::max(qkvg, wo);
}

size_t AttentionBlock::required_fa2_scratch_bytes(uint32_t T, uint32_t max_n_kv, bool elastic_kv) const noexcept {
    if (!has_local_work() || T == 0u) {
        return 0u;
    }
    const uint32_t eff_hint = (cfg_.swa_window > 0u)
                                  ? std::min(max_n_kv, cfg_.swa_window + T)
                                  : max_n_kv;
    size_t req = kernels::paged_attention_required_scratch_bytes(
        T, cfg_.n_head_q_local, cfg_.head_dim, eff_hint);
    if (elastic_kv && cfg_.swa_window == 0u) {
        req = std::max(
            req,
            kv::elastic_kv_attention_required_scratch_bytes(
                T, cfg_.n_head_q_local, cfg_.head_dim, eff_hint));
    }
    return req;
}

size_t AttentionBlock::required_fa2_batched_scratch_bytes(uint32_t B, uint32_t max_n_kv, bool elastic_kv) const noexcept {
    if (!has_local_work() || B == 0u) {
        return 0u;
    }
    const uint32_t eff_hint = (cfg_.swa_window > 0u)
                                  ? std::min(max_n_kv, cfg_.swa_window + 1u)
                                  : max_n_kv;
    size_t req = kernels::paged_attention_batched_required_scratch_bytes(
        B, cfg_.n_head_q_local, cfg_.head_dim, eff_hint);
    if (elastic_kv && cfg_.swa_window == 0u) {
        req = std::max(
            req,
            kv::elastic_kv_attention_batched_required_scratch_bytes(
                B, cfg_.n_head_q_local, cfg_.head_dim, eff_hint));
    }
    return req;
}

core::Status AttentionBlock::forward_local(
    const runtime::HipStream& stream,
    const AttentionForwardInputs& in,
    const AttentionScratchBuffers& scratch) const {
    if (auto st = validate(); !st.ok()) {
        return st;
    }
    if (in.T == 0u) {
        return core::Status::Ok();
    }
    if (in.out_partial_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "AttentionBlock: null out_partial_f32");
    }
    const bool has_far_k = (in.far_k_pool_dev != nullptr);
    const bool has_far_v = (in.far_v_pool_dev != nullptr);
    if (has_far_k != has_far_v) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "AttentionBlock: far_k_pool_dev and far_v_pool_dev must both be null or both be non-null");
    }
    if (has_far_k &&
        (!kernels::is_valid_kv_dtype(in.far_k_dtype) || !kernels::is_valid_kv_dtype(in.far_v_dtype))) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "AttentionBlock: invalid far_k_dtype or far_v_dtype");
    }

    if (!has_local_work()) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        auto guard = runtime::HipDeviceGuard::make(stream.device_id());
        if (!guard.ok()) {
            return guard.status();
        }
        const size_t bytes = static_cast<size_t>(in.T) * cfg_.hidden_size * sizeof(float);
        hipError_t err = hipMemsetAsync(in.out_partial_f32, 0, bytes, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "AttentionBlock::forward: hipMemsetAsync", stream.device_id());
        }
        return core::Status::Ok();
#else
        (void)stream;
        return core::Status::Error(core::ErrorCode::UnsupportedHardware, "AttentionBlock requires HIP");
#endif
    }

    const uint32_t q_dim  = cfg_.n_head_q_local * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.n_head_kv_local * cfg_.head_dim;

    // 1. Fused Q + K + V (+ optional Gate) projection
    const kernels::WeightTensor* w_gate_opt = weights_.has_gate ? &weights_.W_gate : nullptr;
    void*                        y_gate_opt = weights_.has_gate ? scratch.gate_f16 : nullptr;

    {
        const uint64_t qkvg_bytes = weights_.W_q.total_bytes() + weights_.W_k.total_bytes() +
                                    weights_.W_v.total_bytes() +
                                    (weights_.has_gate ? weights_.W_gate.total_bytes() : 0u);
        bench::RooflineProfiler::ScopedGpuPhase prof(in.profiler, stream, bench::Phase::Gemm, qkvg_bytes);
        if (auto st = kernels::gemm_qkvg_f16_in_f16_out(
                stream,
                weights_.W_q,
                weights_.W_k,
                weights_.W_v,
                w_gate_opt,
                in.x_norm_f16,
                scratch.q_f16,
                scratch.k_f16,
                scratch.v_f16,
                y_gate_opt,
                in.T,
                scratch.gemm_scratch,
                scratch.gemm_bytes,
                in.split_k_override,
                in.x_fp8_prequant,
                in.sx_tok_prequant); !st.ok()) {
            return st;
        }
    }

    // Optional Day-1 LoRA side-branch deltas (nullptr == zero cost)
    if (in.lora_hook != nullptr) {
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnQ,
                in.x_norm_f16, scratch.q_f16, false, in.T, cfg_.hidden_size, q_dim,
                cfg_.q_head_start * cfg_.head_dim); !st.ok()) {
            return st;
        }
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnK,
                in.x_norm_f16, scratch.k_f16, false, in.T, cfg_.hidden_size, kv_dim,
                cfg_.kv_head_start * cfg_.head_dim); !st.ok()) {
            return st;
        }
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnV,
                in.x_norm_f16, scratch.v_f16, false, in.T, cfg_.hidden_size, kv_dim,
                cfg_.kv_head_start * cfg_.head_dim); !st.ok()) {
            return st;
        }
        if (weights_.has_gate) {
            if (auto st = in.lora_hook->apply_delta(
                    stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnGate,
                    in.x_norm_f16, scratch.gate_f16, false, in.T, cfg_.hidden_size, q_dim,
                    cfg_.q_head_start * cfg_.head_dim); !st.ok()) {
                return st;
            }
        }
    }

    // 2. Single-launch Q/K RMSNorm + RoPE + Split-Scale Planar Paged KV write
    kernels::QkvPrepParams prep{};
    prep.q_in_f16        = scratch.q_f16;
    prep.k_in_f16        = scratch.k_f16;
    prep.v_in_f16        = scratch.v_f16;
    prep.q_out_f16       = scratch.q_f16; // In-place Q norm + RoPE
    prep.k_pool          = in.k_pool_dev;
    prep.v_pool          = in.v_pool_dev;
    prep.q_norm_w_f32    = weights_.q_norm_w_f32;
    prep.k_norm_w_f32    = weights_.k_norm_w_f32;
    prep.q_bias_f32      = weights_.q_bias_f32;
    prep.k_bias_f32      = weights_.k_bias_f32;
    prep.v_bias_f32      = weights_.v_bias_f32;
    prep.rope_freqs_f32  = weights_.rope_freqs_f32;
    prep.step_params_dev = in.step_params_dev;
    prep.block_table_dev = in.block_table_dev;
    prep.write_slots_dev = in.write_slots_dev;
    prep.positions_dev   = in.positions_dev;
    prep.T               = in.T;
    prep.n_head_q        = cfg_.n_head_q_local;
    prep.n_head_kv       = cfg_.n_head_kv_local;
    prep.head_dim        = cfg_.head_dim;
    prep.rope_dim        = cfg_.rope_dim;
    prep.pos_base        = in.pos_base;
    prep.swa_ring_blocks = cfg_.swa_ring_blocks;
    prep.rms_eps         = cfg_.rms_eps;
    prep.freq_base       = cfg_.freq_base;
    prep.freq_scale      = cfg_.freq_scale;
    prep.rope_mode       = cfg_.rope_mode;
    prep.k_dtype         = cfg_.k_dtype;
    prep.v_dtype         = cfg_.v_dtype;
    {
        const uint64_t eff_n_kv = std::max<uint64_t>(1u, in.n_kv > 0u ? in.n_kv : in.max_n_kv_hint);
        const uint64_t kv_bytes = eff_n_kv * cfg_.n_head_kv_local * cfg_.head_dim * 2u;
        bench::RooflineProfiler::ScopedGpuPhase prof(in.profiler, stream, bench::Phase::Attention, kv_bytes);
        if (auto st = kernels::launch_qkv_prep(stream, prep); !st.ok()) {
            return st;
        }

        // 3. Paged Split-Scale FlashAttention (+ fused sigmoid gate, SWA, DFS tree mask)
        //    Dispatches mixed-tier Elastic KV kernel ONLY when far pools are active on full-attention layers
        //    (0.000 ms overhead & identical fast path when far_k_pool_dev == nullptr).
        const bool aligned_gqa =
            (cfg_.n_head_kv_local == 1u) ||
            ((cfg_.n_head_q_local % cfg_.n_head_kv_local) == 0u &&
             (cfg_.q_head_start % cfg_.gqa_ratio_global) == 0u &&
             (cfg_.n_head_q_local / cfg_.n_head_kv_local) == cfg_.gqa_ratio_global);
        if (has_far_k && cfg_.swa_window == 0u) {
            kv::ElasticKvAttentionParams efa{};
            efa.q_f16               = scratch.q_f16;
            efa.near_k_pool         = in.k_pool_dev;
            efa.near_v_pool         = in.v_pool_dev;
            efa.far_k_pool          = in.far_k_pool_dev;
            efa.far_v_pool          = in.far_v_pool_dev;
            efa.gate_f16_opt        = y_gate_opt;
            efa.out_f16             = scratch.attn_out_f16;
            efa.out_f32             = nullptr;
            efa.step_params_dev     = in.step_params_dev;
            efa.block_table_dev     = in.block_table_dev;
            efa.tree_mask_dev       = in.tree_mask_dev;
            efa.scratch             = scratch.fa2_scratch;
            efa.scratch_bytes       = scratch.fa2_bytes;
            efa.T                   = in.T;
            efa.n_head_q            = cfg_.n_head_q_local;
            efa.n_head_kv           = cfg_.n_head_kv_local;
            efa.head_dim            = cfg_.head_dim;
            efa.n_kv                = in.n_kv;
            efa.q_pos_base          = in.pos_base;
            efa.swa_window          = 0u;
            efa.swa_ring_blocks     = 0u;
            efa.max_n_kv_hint       = in.max_n_kv_hint;
            efa.num_splits_override = in.fa2_splits_override;
            efa.scale               = cfg_.attn_scale;
            efa.causal              = cfg_.causal;
            efa.near_k_dtype        = cfg_.k_dtype;
            efa.near_v_dtype        = cfg_.v_dtype;
            efa.far_k_dtype         = in.far_k_dtype;
            efa.far_v_dtype         = in.far_v_dtype;
            if (!aligned_gqa) {
                efa.gqa_ratio_override = cfg_.gqa_ratio_global;
                efa.gqa_q_offset       = cfg_.q_head_start;
                efa.gqa_kv_offset      = cfg_.kv_head_start;
            }
            if (auto st = kv::launch_elastic_kv_paged_attention_decode(stream, efa); !st.ok()) {
                return st;
            }
        } else {
            kernels::PagedAttentionParams fa2{};
            fa2.q_f16           = scratch.q_f16;
            fa2.k_pool          = in.k_pool_dev;
            fa2.v_pool          = in.v_pool_dev;
            fa2.gate_f16_opt    = y_gate_opt;
            fa2.out_f16         = scratch.attn_out_f16;
            fa2.out_f32         = nullptr;
            fa2.step_params_dev = in.step_params_dev;
            fa2.block_table_dev = in.block_table_dev;
            fa2.tree_mask_dev   = in.tree_mask_dev;
            fa2.scratch         = scratch.fa2_scratch;
            fa2.scratch_bytes   = scratch.fa2_bytes;
            fa2.T               = in.T;
            fa2.n_head_q        = cfg_.n_head_q_local;
            fa2.n_head_kv       = cfg_.n_head_kv_local;
            fa2.head_dim        = cfg_.head_dim;
            fa2.n_kv            = in.n_kv;
            fa2.q_pos_base      = in.pos_base;
            fa2.swa_window      = cfg_.swa_window;
            fa2.swa_ring_blocks = cfg_.swa_ring_blocks;
            fa2.max_n_kv_hint   = (cfg_.swa_window > 0u && in.max_n_kv_hint > 0u)
                                      ? std::min(in.max_n_kv_hint, cfg_.swa_window + in.T)
                                      : in.max_n_kv_hint;
            fa2.num_splits_override = in.fa2_splits_override;
            fa2.scale               = cfg_.attn_scale;
            fa2.causal              = cfg_.causal;
            fa2.k_dtype             = cfg_.k_dtype;
            fa2.v_dtype             = cfg_.v_dtype;

            // Enable exact straddling GQA mapping when a TP rank spans multiple KV heads non-uniformly
            if (!aligned_gqa) {
                fa2.gqa_ratio_override = cfg_.gqa_ratio_global;
                fa2.gqa_q_offset       = cfg_.q_head_start;
                fa2.gqa_kv_offset      = cfg_.kv_head_start;
            }

            if (auto st = kernels::launch_paged_attention(stream, fa2); !st.ok()) {
                return st;
            }
        }
    }

    // 4. Row-parallel output projection W_o -> FP32 partial (with optional fused BAR1 P2P epilogue!)
    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            in.profiler, stream, bench::Phase::Gemm, weights_.W_o.total_bytes());
        if (in.lora_hook == nullptr && in.peer_push_f16 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                    stream,
                    weights_.W_o,
                    scratch.attn_out_f16,
                    in.out_partial_f32,
                    in.T,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    *in.peer_push_f16,
                    false,
                    in.split_k_override); !st.ok()) {
                return st;
            }
        } else if (in.lora_hook == nullptr && in.peer_push_q8 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_q8(
                    stream,
                    weights_.W_o,
                    scratch.attn_out_f16,
                    in.out_partial_f32,
                    in.T,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    *in.peer_push_q8,
                    false,
                    in.split_k_override); !st.ok()) {
                return st;
            }
        } else {
            if (auto st = kernels::gemm_f16_in_f32_out(
                    stream,
                    weights_.W_o,
                    scratch.attn_out_f16,
                    in.out_partial_f32,
                    in.T,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    false,
                    in.split_k_override); !st.ok()) {
                return st;
            }
        }
    }

    if (in.lora_hook != nullptr) {
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnO,
                scratch.attn_out_f16, in.out_partial_f32, true, in.T, q_dim, cfg_.hidden_size, 0u); !st.ok()) {
            return st;
        }
    }

    return core::Status::Ok();
}

core::Status AttentionBlock::forward_local_batched(
    const runtime::HipStream& stream,
    const AttentionBatchedForwardInputs& in,
    const AttentionScratchBuffers& scratch) const {
    if (auto st = validate(); !st.ok()) {
        return st;
    }
    if (in.B == 0u) {
        return core::Status::Ok();
    }
    if (in.B > runtime::kMaxParallelSlots) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "AttentionBlock: B exceeds kMaxParallelSlots");
    }
    if (in.out_partial_f32 == nullptr || in.batch_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "AttentionBlock: null out_partial_f32 or batch_params_dev");
    }
    const bool has_far_k = (in.far_k_pool_dev != nullptr);
    const bool has_far_v = (in.far_v_pool_dev != nullptr);
    if (has_far_k != has_far_v) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "AttentionBlock: far_k_pool_dev and far_v_pool_dev must both be null or both be non-null");
    }
    if (has_far_k &&
        (!kernels::is_valid_kv_dtype(in.far_k_dtype) || !kernels::is_valid_kv_dtype(in.far_v_dtype))) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "AttentionBlock: invalid far_k_dtype or far_v_dtype");
    }

    if (!has_local_work()) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        auto guard = runtime::HipDeviceGuard::make(stream.device_id());
        if (!guard.ok()) {
            return guard.status();
        }
        const size_t bytes = static_cast<size_t>(in.B) * cfg_.hidden_size * sizeof(float);
        hipError_t err = hipMemsetAsync(in.out_partial_f32, 0, bytes, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "AttentionBlock::forward_batched: hipMemsetAsync", stream.device_id());
        }
        return core::Status::Ok();
#else
        (void)stream;
        return core::Status::Error(core::ErrorCode::UnsupportedHardware, "AttentionBlock requires HIP");
#endif
    }

    const uint32_t q_dim  = cfg_.n_head_q_local * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.n_head_kv_local * cfg_.head_dim;

    // 1. Batched QKVG GEMM across all B decode slots in one weight read
    const kernels::WeightTensor* w_gate_opt = weights_.has_gate ? &weights_.W_gate : nullptr;
    void*                        y_gate_opt = weights_.has_gate ? scratch.gate_f16 : nullptr;

    {
        const uint64_t qkvg_bytes = weights_.W_q.total_bytes() + weights_.W_k.total_bytes() +
                                    weights_.W_v.total_bytes() +
                                    (weights_.has_gate ? weights_.W_gate.total_bytes() : 0u);
        bench::RooflineProfiler::ScopedGpuPhase prof(in.profiler, stream, bench::Phase::Gemm, qkvg_bytes);
        if (auto st = kernels::gemm_qkvg_f16_in_f16_out(
                stream,
                weights_.W_q,
                weights_.W_k,
                weights_.W_v,
                w_gate_opt,
                in.x_norm_f16,
                scratch.q_f16,
                scratch.k_f16,
                scratch.v_f16,
                y_gate_opt,
                in.B,
                scratch.gemm_scratch,
                scratch.gemm_bytes,
                in.split_k_override); !st.ok()) {
            return st;
        }
    }

    if (in.lora_hook != nullptr) {
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnQ,
                in.x_norm_f16, scratch.q_f16, false, in.B, cfg_.hidden_size, q_dim,
                cfg_.q_head_start * cfg_.head_dim); !st.ok()) {
            return st;
        }
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnK,
                in.x_norm_f16, scratch.k_f16, false, in.B, cfg_.hidden_size, kv_dim,
                cfg_.kv_head_start * cfg_.head_dim); !st.ok()) {
            return st;
        }
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnV,
                in.x_norm_f16, scratch.v_f16, false, in.B, cfg_.hidden_size, kv_dim,
                cfg_.kv_head_start * cfg_.head_dim); !st.ok()) {
            return st;
        }
        if (weights_.has_gate) {
            if (auto st = in.lora_hook->apply_delta(
                    stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnGate,
                    in.x_norm_f16, scratch.gate_f16, false, in.B, cfg_.hidden_size, q_dim,
                    cfg_.q_head_start * cfg_.head_dim); !st.ok()) {
                return st;
            }
        }
    }

    // 2. Batched Q/K RMSNorm + per-slot RoPE + per-slot Paged KV write
    kernels::QkvPrepBatchedParams prep{};
    prep.q_in_f16         = scratch.q_f16;
    prep.k_in_f16         = scratch.k_f16;
    prep.v_in_f16         = scratch.v_f16;
    prep.q_out_f16        = scratch.q_f16;
    prep.k_pool           = in.k_pool_dev;
    prep.v_pool           = in.v_pool_dev;
    prep.q_norm_w_f32     = weights_.q_norm_w_f32;
    prep.k_norm_w_f32     = weights_.k_norm_w_f32;
    prep.q_bias_f32       = weights_.q_bias_f32;
    prep.k_bias_f32       = weights_.k_bias_f32;
    prep.v_bias_f32       = weights_.v_bias_f32;
    prep.rope_freqs_f32   = weights_.rope_freqs_f32;
    prep.batch_params_dev = in.batch_params_dev;
    prep.B                = in.B;
    prep.n_head_q         = cfg_.n_head_q_local;
    prep.n_head_kv        = cfg_.n_head_kv_local;
    prep.head_dim         = cfg_.head_dim;
    prep.rope_dim         = cfg_.rope_dim;
    prep.is_swa           = (cfg_.swa_ring_blocks > 0u);
    prep.rms_eps          = cfg_.rms_eps;
    prep.freq_base        = cfg_.freq_base;
    prep.freq_scale       = cfg_.freq_scale;
    prep.rope_mode        = cfg_.rope_mode;
    prep.k_dtype          = cfg_.k_dtype;
    prep.v_dtype          = cfg_.v_dtype;

    {
        const uint64_t eff_n_kv = std::max<uint64_t>(1u, in.max_n_kv_hint);
        const uint64_t kv_bytes = static_cast<uint64_t>(in.B) * eff_n_kv * cfg_.n_head_kv_local * cfg_.head_dim * 2u;
        bench::RooflineProfiler::ScopedGpuPhase prof(in.profiler, stream, bench::Phase::Attention, kv_bytes);
        if (auto st = kernels::launch_qkv_prep_batched(stream, prep); !st.ok()) {
            return st;
        }

        // 3. Batched Paged Split-Scale FlashAttention across all B slots
        //    Dispatches mixed-tier Elastic KV kernel ONLY when far pools are active on full-attention layers.
        const bool aligned_gqa =
            (cfg_.n_head_kv_local == 1u) ||
            ((cfg_.n_head_q_local % cfg_.n_head_kv_local) == 0u &&
             (cfg_.q_head_start % cfg_.gqa_ratio_global) == 0u &&
             (cfg_.n_head_q_local / cfg_.n_head_kv_local) == cfg_.gqa_ratio_global);
        if (has_far_k && cfg_.swa_window == 0u) {
            kv::ElasticKvAttentionBatchedParams efa{};
            efa.q_f16               = scratch.q_f16;
            efa.near_k_pool         = in.k_pool_dev;
            efa.near_v_pool         = in.v_pool_dev;
            efa.far_k_pool          = in.far_k_pool_dev;
            efa.far_v_pool          = in.far_v_pool_dev;
            efa.gate_f16_opt        = y_gate_opt;
            efa.out_f16             = scratch.attn_out_f16;
            efa.out_f32             = nullptr;
            efa.batch_params_dev    = in.batch_params_dev;
            efa.scratch             = scratch.fa2_scratch;
            efa.scratch_bytes       = scratch.fa2_bytes;
            efa.B                   = in.B;
            efa.n_head_q            = cfg_.n_head_q_local;
            efa.n_head_kv           = cfg_.n_head_kv_local;
            efa.head_dim            = cfg_.head_dim;
            efa.swa_window          = 0u;
            efa.swa_ring_blocks     = 0u;
            efa.max_n_kv_hint       = in.max_n_kv_hint;
            efa.num_splits_override = in.fa2_splits_override;
            efa.scale               = cfg_.attn_scale;
            efa.causal              = cfg_.causal;
            efa.near_k_dtype        = cfg_.k_dtype;
            efa.near_v_dtype        = cfg_.v_dtype;
            efa.far_k_dtype         = in.far_k_dtype;
            efa.far_v_dtype         = in.far_v_dtype;
            if (!aligned_gqa) {
                efa.gqa_ratio_override = cfg_.gqa_ratio_global;
                efa.gqa_q_offset       = cfg_.q_head_start;
                efa.gqa_kv_offset      = cfg_.kv_head_start;
            }
            if (auto st = kv::launch_elastic_kv_paged_attention_batched(stream, efa); !st.ok()) {
                return st;
            }
        } else {
            kernels::PagedAttentionBatchedParams fa2{};
            fa2.q_f16               = scratch.q_f16;
            fa2.k_pool              = in.k_pool_dev;
            fa2.v_pool              = in.v_pool_dev;
            fa2.gate_f16_opt        = y_gate_opt;
            fa2.out_f16             = scratch.attn_out_f16;
            fa2.out_f32             = nullptr;
            fa2.batch_params_dev    = in.batch_params_dev;
            fa2.scratch             = scratch.fa2_scratch;
            fa2.scratch_bytes       = scratch.fa2_bytes;
            fa2.B                   = in.B;
            fa2.n_head_q            = cfg_.n_head_q_local;
            fa2.n_head_kv           = cfg_.n_head_kv_local;
            fa2.head_dim            = cfg_.head_dim;
            fa2.swa_window          = cfg_.swa_window;
            fa2.swa_ring_blocks     = cfg_.swa_ring_blocks;
            fa2.max_n_kv_hint       = (cfg_.swa_window > 0u && in.max_n_kv_hint > 0u)
                                          ? std::min(in.max_n_kv_hint, cfg_.swa_window + 1u)
                                          : in.max_n_kv_hint;
            fa2.num_splits_override = in.fa2_splits_override;
            fa2.scale               = cfg_.attn_scale;
            fa2.causal              = cfg_.causal;
            fa2.k_dtype             = cfg_.k_dtype;
            fa2.v_dtype             = cfg_.v_dtype;

            if (!aligned_gqa) {
                fa2.gqa_ratio_override = cfg_.gqa_ratio_global;
                fa2.gqa_q_offset       = cfg_.q_head_start;
                fa2.gqa_kv_offset      = cfg_.kv_head_start;
            }

            if (auto st = kernels::launch_paged_attention_batched(stream, fa2); !st.ok()) {
                return st;
            }
        }
    }

    // 4. Batched row-parallel output projection W_o -> FP32 partial (with optional fused BAR1 FP16 epilogue!)
    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            in.profiler, stream, bench::Phase::Gemm, weights_.W_o.total_bytes());
        if (in.lora_hook == nullptr && in.peer_push_f16 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                    stream,
                    weights_.W_o,
                    scratch.attn_out_f16,
                    in.out_partial_f32,
                    in.B,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    *in.peer_push_f16,
                    false,
                    in.split_k_override); !st.ok()) {
                return st;
            }
        } else {
            if (auto st = kernels::gemm_f16_in_f32_out(
                    stream,
                    weights_.W_o,
                    scratch.attn_out_f16,
                    in.out_partial_f32,
                    in.B,
                    scratch.gemm_scratch,
                    scratch.gemm_bytes,
                    false,
                    in.split_k_override); !st.ok()) {
                return st;
            }
        }
    }

    if (in.lora_hook != nullptr) {
        if (auto st = in.lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::AttnO,
                scratch.attn_out_f16, in.out_partial_f32, true, in.B, q_dim, cfg_.hidden_size, 0u); !st.ok()) {
            return st;
        }
    }

    return core::Status::Ok();
}

core::Status AttentionBlock::allreduce_output(
    runtime::TpWorld& tp_world,
    std::span<float* const> rank_partials_f32,
    uint32_t T,
    uint32_t hidden_size,
    uint32_t q8_prefill_threshold) {
    if (tp_world.world_size() <= 1u || T == 0u || hidden_size == 0u) {
        return core::Status::Ok();
    }
    const size_t count = static_cast<size_t>(T) * static_cast<size_t>(hidden_size);
    if (runtime::should_use_tp_q8_allreduce(tp_world.world_size(), T, q8_prefill_threshold)) {
        return tp_world.allreduce_sum_q8(rank_partials_f32, count, T);
    }
    return tp_world.allreduce_sum_fp32(rank_partials_f32, count, T);
}

} // namespace valinor::engine::blocks
