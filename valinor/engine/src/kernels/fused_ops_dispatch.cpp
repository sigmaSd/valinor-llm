#include "valinor/engine/kernels/fused_ops.hpp"
#include "fused_ops_internal.hpp"

namespace valinor::engine::kernels {

core::Status launch_m_turn(
    const runtime::HipStream& stream,
    const MTurnParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_m_turn: invalid HipStream");
    }
    if (params.T == 0u || params.H == 0u) {
        return core::Status::Ok();
    }
    if (params.residual_f32 == nullptr && !(params.replace_residual && params.delta_f32 != nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_m_turn: residual_f32 is null");
    }
    const bool any_q8 = (params.delta_local_q8 != nullptr || params.delta_local_q8_scales != nullptr ||
                         params.delta_peer_q8 != nullptr || params.delta_peer_q8_scales != nullptr);
    if (any_q8 && (params.delta_local_q8 == nullptr || params.delta_local_q8_scales == nullptr ||
                   params.delta_peer_q8 == nullptr || params.delta_peer_q8_scales == nullptr)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_m_turn: Q8 peer AllReduce requires all 4 delta_{local,peer}_q8{_scales} pointers");
    }
    if ((params.x_fp8_out != nullptr) != (params.sx_tok_out != nullptr)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_m_turn: x_fp8_out and sx_tok_out must both be non-null or both null");
    }
    return detail::hip_launch_m_turn(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_m_turn requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_rmsnorm_f32_to_f16(
    const runtime::HipStream& stream,
    const float* x_f32,
    const float* norm_w_f32,
    void* out_f16,
    uint32_t T,
    uint32_t H,
    float rms_eps) {
    MTurnParams p{};
    p.residual_f32   = const_cast<float*>(x_f32);
    p.delta_f32      = nullptr;
    p.pre_norm_w_f32 = norm_w_f32;
    p.norm_out_f16   = out_f16;
    p.T              = T;
    p.H              = H;
    p.rms_eps        = rms_eps;
    p.capture_taps   = false;
    return launch_m_turn(stream, p);
}

core::Status launch_push_peer_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_f32: invalid HipStream");
    }
    if (count == 0u) {
        return core::Status::Ok();
    }
    if (src_f32 == nullptr || peer_dst_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_f32: null pointer");
    }
    return detail::hip_launch_push_peer_f32(stream, src_f32, peer_dst_f32, count);
#else
    (void)stream;
    (void)src_f32;
    (void)peer_dst_f32;
    (void)count;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_push_peer_f32 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_push_peer_f32_to_f16(
    const runtime::HipStream& stream,
    const float* src_f32,
    void* peer_dst_f16,
    uint64_t count) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_f32_to_f16: invalid HipStream");
    }
    if (count == 0u) {
        return core::Status::Ok();
    }
    if (src_f32 == nullptr || peer_dst_f16 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_f32_to_f16: null pointer");
    }
    return detail::hip_launch_push_peer_f32_to_f16(stream, src_f32, peer_dst_f16, count);
#else
    (void)stream;
    (void)src_f32;
    (void)peer_dst_f16;
    (void)count;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_push_peer_f32_to_f16 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_push_peer_q8(
    const runtime::HipStream& stream,
    const PushPeerQ8Params& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_q8: invalid HipStream");
    }
    if (params.count == 0u) {
        return core::Status::Ok();
    }
    if (params.src_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_q8: null src_f32");
    }
    const bool has_local = (params.local_dst_q != nullptr || params.local_dst_scales != nullptr);
    const bool has_peer  = (params.peer_dst_q != nullptr || params.peer_dst_scales != nullptr);
    if (!has_local && !has_peer) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_q8: no destination buffer");
    }
    if (has_local && (params.local_dst_q == nullptr || params.local_dst_scales == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_q8: incomplete local_dst pair");
    }
    if (has_peer && (params.peer_dst_q == nullptr || params.peer_dst_scales == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_q8: incomplete peer_dst pair");
    }
    return detail::hip_launch_push_peer_q8(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_push_peer_q8 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_push_peer_and_signal_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || local_done_counter_dev == nullptr || peer_signal_dev == nullptr || step_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_and_signal_f32: invalid argument");
    }
    if (count > 0u && (src_f32 == nullptr || peer_dst_f32 == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_and_signal_f32: null buffer pointer");
    }
    return detail::hip_launch_push_peer_and_signal_f32(
        stream, src_f32, peer_dst_f32, count, local_done_counter_dev, peer_signal_dev, step_params_dev, phase_id);
#else
    (void)stream; (void)src_f32; (void)peer_dst_f32; (void)count;
    (void)local_done_counter_dev; (void)peer_signal_dev; (void)step_params_dev; (void)phase_id;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_push_peer_and_signal_f32 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_push_peer_and_signal_f32_to_f16(
    const runtime::HipStream& stream,
    const float* src_f32,
    void* peer_dst_f16,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || local_done_counter_dev == nullptr || peer_signal_dev == nullptr || step_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_and_signal_f32_to_f16: invalid argument");
    }
    if (count > 0u && (src_f32 == nullptr || peer_dst_f16 == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_push_peer_and_signal_f32_to_f16: null buffer pointer");
    }
    return detail::hip_launch_push_peer_and_signal_f32_to_f16(
        stream, src_f32, peer_dst_f16, count, local_done_counter_dev, peer_signal_dev, step_params_dev, phase_id);
#else
    (void)stream; (void)src_f32; (void)peer_dst_f16; (void)count;
    (void)local_done_counter_dev; (void)peer_signal_dev; (void)step_params_dev; (void)phase_id;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_push_peer_and_signal_f32_to_f16 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_signal_peer_u64(
    const runtime::HipStream& stream,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || peer_signal_dev == nullptr || step_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_signal_peer_u64: invalid argument");
    }
    return detail::hip_launch_signal_peer_u64(stream, peer_signal_dev, step_params_dev, phase_id);
#else
    (void)stream; (void)peer_signal_dev; (void)step_params_dev; (void)phase_id;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_signal_peer_u64 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_wait_peer_signal_u64(
    const runtime::HipStream& stream,
    const uint64_t* local_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || local_signal_dev == nullptr || step_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_wait_peer_signal_u64: invalid argument");
    }
    return detail::hip_launch_wait_peer_signal_u64(stream, local_signal_dev, step_params_dev, phase_id);
#else
    (void)stream; (void)local_signal_dev; (void)step_params_dev; (void)phase_id;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_wait_peer_signal_u64 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_dense_stream_wait_dma(
    const runtime::HipStream& stream,
    const uint64_t* dma_done_dev,
    const uint64_t* target_seq_dev) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || dma_done_dev == nullptr || target_seq_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dense_stream_wait_dma: invalid argument");
    }
    return detail::hip_launch_dense_stream_wait_dma(stream, dma_done_dev, target_seq_dev);
#else
    (void)stream; (void)dma_done_dev; (void)target_seq_dev;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_dense_stream_wait_dma requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_dense_stream_signal_compute(
    const runtime::HipStream& stream,
    uint64_t* comp_done_dev,
    const uint64_t* target_seq_dev) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || comp_done_dev == nullptr || target_seq_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_dense_stream_signal_compute: invalid argument");
    }
    return detail::hip_launch_dense_stream_signal_compute(stream, comp_done_dev, target_seq_dev);
#else
    (void)stream; (void)comp_done_dev; (void)target_seq_dev;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_dense_stream_signal_compute requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_logit_scale_softcap(
    const runtime::HipStream& stream,
    float* logits_f32,
    uint32_t T,
    uint32_t vocab_local,
    float logit_scale,
    float softcap) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_logit_scale_softcap: invalid HipStream");
    }
    if (T == 0u || vocab_local == 0u) {
        return core::Status::Ok();
    }
    if (logits_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_logit_scale_softcap: logits_f32 is null");
    }
    return detail::hip_launch_logit_scale_softcap(stream, logits_f32, T, vocab_local, logit_scale, softcap);
#else
    (void)stream;
    (void)logits_f32;
    (void)T;
    (void)vocab_local;
    (void)logit_scale;
    (void)softcap;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_logit_scale_softcap requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_qkv_prep(
    const runtime::HipStream& stream,
    const QkvPrepParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: invalid HipStream");
    }
    if (params.T == 0u) {
        return core::Status::Ok();
    }
    if (params.n_head_kv == 0u ||
        params.head_dim == 0u || (params.head_dim % kKvSubBlock) != 0u || params.head_dim > 512u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: invalid head geometry");
    }
    if (!is_valid_kv_dtype(params.k_dtype) || !is_valid_kv_dtype(params.v_dtype)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: invalid K/V dtype");
    }
    const uint32_t rdim = (params.rope_dim == 0u) ? params.head_dim : params.rope_dim;
    if (rdim > params.head_dim || (rdim & 1u) != 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: invalid rope_dim");
    }
    if (params.n_head_q > 0u && (params.q_in_f16 == nullptr || params.q_out_f16 == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: null Q tensor pointer");
    }
    if (params.k_in_f16 == nullptr || params.v_in_f16 == nullptr ||
        params.k_pool == nullptr || params.v_pool == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: null KV tensor or KV pool pointer");
    }
    if (params.step_params_dev == nullptr && params.block_table_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep: missing block_table");
    }
    return detail::hip_launch_qkv_prep(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_qkv_prep requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_qkv_prep_batched(
    const runtime::HipStream& stream,
    const QkvPrepBatchedParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep_batched: invalid HipStream");
    }
    if (params.B == 0u) {
        return core::Status::Ok();
    }
    if (params.B > runtime::kMaxParallelSlots) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep_batched: B exceeds kMaxParallelSlots");
    }
    if (params.n_head_kv == 0u ||
        params.head_dim == 0u || (params.head_dim % kKvSubBlock) != 0u || params.head_dim > 512u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep_batched: invalid head geometry");
    }
    if (!is_valid_kv_dtype(params.k_dtype) || !is_valid_kv_dtype(params.v_dtype)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep_batched: invalid K/V dtype");
    }
    const uint32_t rdim = (params.rope_dim == 0u) ? params.head_dim : params.rope_dim;
    if (rdim > params.head_dim || (rdim & 1u) != 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep_batched: invalid rope_dim");
    }
    if (params.n_head_q > 0u && (params.q_in_f16 == nullptr || params.q_out_f16 == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep_batched: null Q tensor pointer");
    }
    if (params.k_in_f16 == nullptr || params.v_in_f16 == nullptr ||
        params.k_pool == nullptr || params.v_pool == nullptr ||
        params.batch_params_dev == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_qkv_prep_batched: null KV/batch pointer");
    }
    return detail::hip_launch_qkv_prep_batched(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "launch_qkv_prep_batched requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_loop_iter_condition(
    const runtime::HipStream& stream,
    const LoopIterConditionParams& params) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_loop_iter_condition: invalid HipStream");
    }
    if (params.T == 0u || params.H == 0u) {
        return core::Status::Ok();
    }
    if (params.residual_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_loop_iter_condition: residual_f32 is null");
    }
    if (params.rank > 0u &&
        (params.down_w_f32 == nullptr || params.up_w_f32 == nullptr || params.scratch_x_f32 == nullptr)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_loop_iter_condition: low-rank adapter requires down_w, up_w, and scratch_x");
    }
    return detail::hip_launch_loop_iter_condition(stream, params);
#else
    (void)stream;
    (void)params;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_loop_iter_condition requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_swiglu_mul_f16(
    const runtime::HipStream& stream,
    void* gate_inout_f16,
    const void* up_f16,
    uint64_t count) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_swiglu_mul_f16: invalid HipStream");
    }
    if (count == 0u) {
        return core::Status::Ok();
    }
    if (gate_inout_f16 == nullptr || up_f16 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "launch_swiglu_mul_f16: null buffer");
    }
    return detail::hip_launch_swiglu_mul_f16(stream, gate_inout_f16, up_f16, count);
#else
    (void)stream;
    (void)gate_inout_f16;
    (void)up_f16;
    (void)count;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_swiglu_mul_f16 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status preload_fused_ops_module(const runtime::HipStream& stream) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "preload_fused_ops_module: invalid HipStream");
    }
    return detail::hip_preload_fused_ops_module(stream);
#else
    (void)stream;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "preload_fused_ops_module requires VALINOR_ENABLE_HIP=ON");
#endif
}

} // namespace valinor::engine::kernels
