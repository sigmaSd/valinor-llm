#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"

namespace valinor::engine::kernels::detail {

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP

[[nodiscard]] core::Status hip_launch_m_turn(
    const runtime::HipStream& stream,
    const MTurnParams& params);

[[nodiscard]] core::Status hip_launch_push_peer_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count);

[[nodiscard]] core::Status hip_launch_push_peer_f32_to_f16(
    const runtime::HipStream& stream,
    const float* src_f32,
    void* peer_dst_f16,
    uint64_t count);

[[nodiscard]] core::Status hip_launch_push_peer_q8(
    const runtime::HipStream& stream,
    const PushPeerQ8Params& params);

[[nodiscard]] core::Status hip_launch_push_peer_and_signal_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id);

[[nodiscard]] core::Status hip_launch_push_peer_and_signal_f32_to_f16(
    const runtime::HipStream& stream,
    const float* src_f32,
    void* peer_dst_f16,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id);

[[nodiscard]] core::Status hip_launch_signal_peer_u64(
    const runtime::HipStream& stream,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id);

[[nodiscard]] core::Status hip_launch_wait_peer_signal_u64(
    const runtime::HipStream& stream,
    const uint64_t* local_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id);

[[nodiscard]] core::Status hip_launch_dense_stream_wait_dma(
    const runtime::HipStream& stream,
    const uint64_t* dma_done_dev,
    const uint64_t* target_seq_dev);

[[nodiscard]] core::Status hip_launch_dense_stream_signal_compute(
    const runtime::HipStream& stream,
    uint64_t* comp_done_dev,
    const uint64_t* target_seq_dev);

[[nodiscard]] core::Status hip_launch_logit_scale_softcap(
    const runtime::HipStream& stream,
    float* logits_f32,
    uint32_t T,
    uint32_t vocab_local,
    float logit_scale,
    float softcap);

[[nodiscard]] core::Status hip_launch_qkv_prep(
    const runtime::HipStream& stream,
    const QkvPrepParams& params);

[[nodiscard]] core::Status hip_launch_qkv_prep_batched(
    const runtime::HipStream& stream,
    const QkvPrepBatchedParams& params);

[[nodiscard]] core::Status hip_launch_loop_iter_condition(
    const runtime::HipStream& stream,
    const LoopIterConditionParams& params);

[[nodiscard]] core::Status hip_launch_swiglu_mul_f16(
    const runtime::HipStream& stream,
    void* gate_inout_f16,
    const void* up_f16,
    uint64_t count);

[[nodiscard]] core::Status hip_preload_fused_ops_module(const runtime::HipStream& stream);

#endif

} // namespace valinor::engine::kernels::detail
