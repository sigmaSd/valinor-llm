#include "valinor/engine/blocks/dense_ffn_block.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"

#include <algorithm>
#include <cmath>

namespace valinor::engine::blocks {

namespace {

inline constexpr size_t align_up_256_ffn(size_t bytes) noexcept {
    return (bytes + 255u) & ~size_t{255u};
}

} // namespace

core::Result<DenseFfnLoraSwigluScratchPlan> plan_dense_ffn_lora_swiglu_scratch(
    const DenseFfnConfig& cfg,
    uint32_t T,
    uint32_t split_k_override,
    void* gemm_scratch,
    size_t gemm_scratch_bytes,
    const ILoRAHook* lora_hook) {
    if (cfg.hidden_size == 0u || cfg.ffn_local_size == 0u || T == 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "plan_dense_ffn_lora_swiglu_scratch: invalid dimensions");
    }
    const size_t min_gemm = kernels::gemm_required_scratch_bytes(
        cfg.ffn_local_size, cfg.hidden_size, T, split_k_override);
    if (lora_hook != nullptr) {
        if (void* hook_up = lora_hook->ffn_up_scratch_f16(cfg.rank, T, cfg.ffn_local_size);
            hook_up != nullptr) {
            if (min_gemm > 0u && (gemm_scratch == nullptr || gemm_scratch_bytes < min_gemm)) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "DenseFfnBlock: gemm_scratch too small for split FfnGate/FfnUp LoRA");
            }
            return DenseFfnLoraSwigluScratchPlan{
                hook_up,
                gemm_scratch,
                gemm_scratch_bytes,
                true,
            };
        }
    }

    const size_t up_bytes = align_up_256_ffn(
        static_cast<size_t>(T) * cfg.ffn_local_size * sizeof(uint16_t));
    if (gemm_scratch != nullptr && gemm_scratch_bytes >= up_bytes + min_gemm) {
        auto* const base      = static_cast<uint8_t*>(gemm_scratch);
        const size_t rem_bytes = gemm_scratch_bytes - up_bytes;
        return DenseFfnLoraSwigluScratchPlan{
            base,
            (rem_bytes > 0u) ? static_cast<void*>(base + up_bytes) : nullptr,
            rem_bytes,
            false,
        };
    }

    (void)core::log_diag_error(
        "engine",
        "lora",
        "Insufficient FP16 scratch for split FfnGate/FfnUp LoRA execution",
        "layer=" + std::to_string(cfg.layer_idx) +
            " rank=" + std::to_string(cfg.rank) +
            " T=" + std::to_string(T) +
            " ffn_local=" + std::to_string(cfg.ffn_local_size) +
            " need_up_bytes=" + std::to_string(up_bytes) +
            " min_gemm_bytes=" + std::to_string(min_gemm) +
            " avail_gemm_bytes=" + std::to_string(gemm_scratch_bytes),
        "Initialize LoraHook via init_gpu_ranks() with max_T >= T or provide sufficient gemm_scratch.");
    return core::Status::Error(
        core::ErrorCode::OutOfMemory,
        "DenseFfnBlock: insufficient scratch for FfnGate/FfnUp LoRA (need " +
            std::to_string(up_bytes + min_gemm) + " B)");
}

void swiglu_mul_f16_cpu(
    std::span<uint16_t> gate_inout_f16,
    std::span<const uint16_t> up_f16) noexcept {
    const size_t n = std::min(gate_inout_f16.size(), up_f16.size());
    for (size_t i = 0u; i < n; ++i) {
        const float g      = kernels::f16_to_f32(gate_inout_f16[i]);
        const float u      = kernels::f16_to_f32(up_f16[i]);
        const float silu_g = g / (1.0f + std::exp(-g));
        gate_inout_f16[i]  = kernels::f32_to_f16(silu_g * u);
    }
}

core::Status DenseFfnBlock::validate() const {
    if (cfg_.hidden_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: hidden_size must be > 0");
    }
    if (!has_local_work()) {
        return core::Status::Ok();
    }
    if (!weights_.W_gate.valid() || weights_.W_gate.rows != cfg_.ffn_local_size ||
        weights_.W_gate.cols != cfg_.hidden_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_gate");
    }
    if (!weights_.W_up.valid() || weights_.W_up.rows != cfg_.ffn_local_size ||
        weights_.W_up.cols != cfg_.hidden_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_up");
    }
    if (!weights_.W_down.valid() || weights_.W_down.rows != cfg_.hidden_size ||
        weights_.W_down.cols != cfg_.ffn_local_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_down");
    }
    return core::Status::Ok();
}

size_t DenseFfnBlock::required_gemm_scratch_bytes(uint32_t T, uint32_t split_k_override) const noexcept {
    if (!has_local_work() || T == 0u) {
        return 0u;
    }
    const size_t swiglu = kernels::gemm_swiglu_required_scratch_bytes(
        cfg_.ffn_local_size, cfg_.hidden_size, T, split_k_override);
    const size_t down   = kernels::gemm_required_scratch_bytes(
        cfg_.hidden_size, cfg_.ffn_local_size, T, split_k_override);
    return std::max(swiglu, down);
}

core::Status DenseFfnBlock::forward_local(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    void* ffn_hidden_f16,
    float* out_partial_f32,
    uint32_t T,
    void* gemm_scratch,
    size_t gemm_scratch_bytes,
    ILoRAHook* lora_hook,
    uint32_t split_k_override,
    bench::RooflineProfiler* profiler,
    const kernels::GemmPeerPushF16* peer_push_f16,
    const kernels::GemmPeerPushQ8* peer_push_q8,
    void* down_gemm_scratch,
    size_t down_gemm_scratch_bytes,
    const uint8_t* x_fp8_prequant,
    const float* sx_tok_prequant) const {
    return forward_local_with_weights(
        stream, weights_, x_norm_f16, ffn_hidden_f16, out_partial_f32,
        T, gemm_scratch, gemm_scratch_bytes, lora_hook, split_k_override, profiler,
        peer_push_f16, peer_push_q8, down_gemm_scratch, down_gemm_scratch_bytes,
        x_fp8_prequant, sx_tok_prequant);
}

core::Status DenseFfnBlock::forward_swiglu_with_weights(
    const runtime::HipStream& stream,
    const kernels::WeightTensor& W_gate,
    const kernels::WeightTensor& W_up,
    const void* x_norm_f16,
    void* ffn_hidden_f16,
    uint32_t T,
    void* gemm_scratch,
    size_t gemm_scratch_bytes,
    uint32_t split_k_override,
    bench::RooflineProfiler* profiler,
    const uint8_t* x_fp8_prequant,
    const float* sx_tok_prequant,
    ILoRAHook* lora_hook) const {
    if (cfg_.hidden_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: hidden_size must be > 0");
    }
    if (!has_local_work()) {
        return core::Status::Ok();
    }
    if (!W_gate.valid() || W_gate.rows != cfg_.ffn_local_size || W_gate.cols != cfg_.hidden_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_gate");
    }
    if (!W_up.valid() || W_up.rows != cfg_.ffn_local_size || W_up.cols != cfg_.hidden_size) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_up");
    }
    if (T == 0u) {
        return core::Status::Ok();
    }

    // Zero-cost O(1) check when no FfnGate/FfnUp LoRA is active on this layer.
    const bool has_gate_lora =
        (lora_hook != nullptr) && lora_hook->has_active_pair(cfg_.layer_idx, ProjectionKind::FfnGate);
    const bool has_up_lora =
        (lora_hook != nullptr) && lora_hook->has_active_pair(cfg_.layer_idx, ProjectionKind::FfnUp);

    if (has_gate_lora || has_up_lora) {
        if (x_norm_f16 == nullptr || ffn_hidden_f16 == nullptr) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "DenseFfnBlock: FfnGate/FfnUp LoRA requires non-null x_norm_f16 and ffn_hidden_f16");
        }
        auto sp_res = plan_dense_ffn_lora_swiglu_scratch(
            cfg_, T, split_k_override, gemm_scratch, gemm_scratch_bytes, lora_hook);
        if (!sp_res.ok()) {
            return sp_res.status();
        }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        const auto& sp = sp_res.value();
        {
            const uint64_t swiglu_bytes = W_gate.total_bytes() + W_up.total_bytes();
            bench::RooflineProfiler::ScopedGpuPhase prof(profiler, stream, bench::Phase::Gemm, swiglu_bytes);
            if (auto st = kernels::gemm_f16_in_f16_out(
                    stream, W_gate, x_norm_f16, ffn_hidden_f16, T,
                    sp.sub_gemm_scratch, sp.sub_gemm_scratch_bytes, false, split_k_override); !st.ok()) {
                return st;
            }
            if (has_gate_lora) {
                if (auto st = lora_hook->apply_delta(
                        stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::FfnGate,
                        x_norm_f16, ffn_hidden_f16, false, T,
                        cfg_.hidden_size, cfg_.ffn_local_size, cfg_.ffn_row_offset); !st.ok()) {
                    return st;
                }
            }
            if (auto st = kernels::gemm_f16_in_f16_out(
                    stream, W_up, x_norm_f16, sp.up_buf_f16, T,
                    sp.sub_gemm_scratch, sp.sub_gemm_scratch_bytes, false, split_k_override); !st.ok()) {
                return st;
            }
            if (has_up_lora) {
                if (auto st = lora_hook->apply_delta(
                        stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::FfnUp,
                        x_norm_f16, sp.up_buf_f16, false, T,
                        cfg_.hidden_size, cfg_.ffn_local_size, cfg_.ffn_row_offset); !st.ok()) {
                    return st;
                }
            }
            return kernels::launch_swiglu_mul_f16(
                stream, ffn_hidden_f16, sp.up_buf_f16,
                static_cast<uint64_t>(T) * static_cast<uint64_t>(cfg_.ffn_local_size));
        }
#else
        (void)stream;
        (void)profiler;
        (void)x_fp8_prequant;
        (void)sx_tok_prequant;
        return core::Status::Error(core::ErrorCode::UnsupportedHardware, "DenseFfnBlock requires HIP");
#endif
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const uint64_t swiglu_bytes = W_gate.total_bytes() + W_up.total_bytes();
    bench::RooflineProfiler::ScopedGpuPhase prof(profiler, stream, bench::Phase::Gemm, swiglu_bytes);
    return kernels::gemm_swiglu_f16_in_f16_out(
        stream,
        W_gate,
        W_up,
        x_norm_f16,
        ffn_hidden_f16,
        T,
        gemm_scratch,
        gemm_scratch_bytes,
        split_k_override,
        x_fp8_prequant,
        sx_tok_prequant);
#else
    (void)stream;
    (void)x_norm_f16;
    (void)ffn_hidden_f16;
    (void)gemm_scratch;
    (void)gemm_scratch_bytes;
    (void)split_k_override;
    (void)profiler;
    (void)x_fp8_prequant;
    (void)sx_tok_prequant;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "DenseFfnBlock requires HIP");
#endif
}

core::Status DenseFfnBlock::forward_down_with_weights(
    const runtime::HipStream& stream,
    const kernels::WeightTensor& W_down,
    const void* ffn_hidden_f16,
    float* out_partial_f32,
    uint32_t T,
    void* down_gemm_scratch,
    size_t down_gemm_scratch_bytes,
    ILoRAHook* lora_hook,
    uint32_t split_k_override,
    bench::RooflineProfiler* profiler,
    const kernels::GemmPeerPushF16* peer_push_f16,
    const kernels::GemmPeerPushQ8* peer_push_q8) const {
    if (cfg_.hidden_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: hidden_size must be > 0");
    }
    if (has_local_work()) {
        if (!W_down.valid() || W_down.rows != cfg_.hidden_size || W_down.cols != cfg_.ffn_local_size) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_down");
        }
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (out_partial_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: null out_partial_f32");
    }

    if (!has_local_work()) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
        auto guard = runtime::HipDeviceGuard::make(stream.device_id());
        if (!guard.ok()) {
            return guard.status();
        }
        const size_t bytes = static_cast<size_t>(T) * cfg_.hidden_size * sizeof(float);
        hipError_t err = hipMemsetAsync(out_partial_f32, 0, bytes, stream.native_handle());
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "DenseFfnBlock::forward: hipMemsetAsync", stream.device_id());
        }
        return core::Status::Ok();
#else
        (void)stream;
        return core::Status::Error(core::ErrorCode::UnsupportedHardware, "DenseFfnBlock requires HIP");
#endif
    }

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    {
        bench::RooflineProfiler::ScopedGpuPhase prof(
            profiler, stream, bench::Phase::Gemm, W_down.total_bytes());
        if (lora_hook == nullptr && peer_push_f16 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_f16(
                    stream,
                    W_down,
                    ffn_hidden_f16,
                    out_partial_f32,
                    T,
                    down_gemm_scratch,
                    down_gemm_scratch_bytes,
                    *peer_push_f16,
                    false,
                    split_k_override); !st.ok()) {
                return st;
            }
        } else if (lora_hook == nullptr && peer_push_q8 != nullptr) {
            if (auto st = kernels::gemm_f16_in_f32_out_peer_push_q8(
                    stream,
                    W_down,
                    ffn_hidden_f16,
                    out_partial_f32,
                    T,
                    down_gemm_scratch,
                    down_gemm_scratch_bytes,
                    *peer_push_q8,
                    false,
                    split_k_override); !st.ok()) {
                return st;
            }
        } else {
            if (auto st = kernels::gemm_f16_in_f32_out(
                    stream,
                    W_down,
                    ffn_hidden_f16,
                    out_partial_f32,
                    T,
                    down_gemm_scratch,
                    down_gemm_scratch_bytes,
                    false,
                    split_k_override); !st.ok()) {
                return st;
            }
        }
    }

    if (lora_hook != nullptr) {
        if (auto st = lora_hook->apply_delta(
                stream, cfg_.rank, cfg_.layer_idx, ProjectionKind::FfnDown,
                ffn_hidden_f16, out_partial_f32, true, T, cfg_.ffn_local_size, cfg_.hidden_size, 0u); !st.ok()) {
            return st;
        }
    }

    return core::Status::Ok();
#else
    (void)stream;
    (void)ffn_hidden_f16;
    (void)down_gemm_scratch;
    (void)down_gemm_scratch_bytes;
    (void)lora_hook;
    (void)split_k_override;
    (void)profiler;
    (void)peer_push_f16;
    (void)peer_push_q8;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "DenseFfnBlock requires HIP");
#endif
}

core::Status DenseFfnBlock::forward_local_with_weights(
    const runtime::HipStream& stream,
    const DenseFfnWeights& w,
    const void* x_norm_f16,
    void* ffn_hidden_f16,
    float* out_partial_f32,
    uint32_t T,
    void* gemm_scratch,
    size_t gemm_scratch_bytes,
    ILoRAHook* lora_hook,
    uint32_t split_k_override,
    bench::RooflineProfiler* profiler,
    const kernels::GemmPeerPushF16* peer_push_f16,
    const kernels::GemmPeerPushQ8* peer_push_q8,
    void* down_gemm_scratch,
    size_t down_gemm_scratch_bytes,
    const uint8_t* x_fp8_prequant,
    const float* sx_tok_prequant) const {
    if (cfg_.hidden_size == 0u) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: hidden_size must be > 0");
    }
    if (has_local_work()) {
        if (!w.W_gate.valid() || w.W_gate.rows != cfg_.ffn_local_size || w.W_gate.cols != cfg_.hidden_size) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_gate");
        }
        if (!w.W_up.valid() || w.W_up.rows != cfg_.ffn_local_size || w.W_up.cols != cfg_.hidden_size) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_up");
        }
        if (!w.W_down.valid() || w.W_down.rows != cfg_.hidden_size || w.W_down.cols != cfg_.ffn_local_size) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: invalid W_down");
        }
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (out_partial_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "DenseFfnBlock: null out_partial_f32");
    }
    if (auto st = forward_swiglu_with_weights(
            stream, w.W_gate, w.W_up, x_norm_f16, ffn_hidden_f16, T,
            gemm_scratch, gemm_scratch_bytes, split_k_override, profiler,
            x_fp8_prequant, sx_tok_prequant, lora_hook); !st.ok()) {
        return st;
    }
    void*  const eff_down_gs   = (down_gemm_scratch != nullptr) ? down_gemm_scratch : gemm_scratch;
    size_t const eff_down_gs_b = (down_gemm_scratch != nullptr) ? down_gemm_scratch_bytes : gemm_scratch_bytes;
    return forward_down_with_weights(
        stream, w.W_down, ffn_hidden_f16, out_partial_f32, T,
        eff_down_gs, eff_down_gs_b, lora_hook, split_k_override, profiler,
        peer_push_f16, peer_push_q8);
}

core::Status DenseFfnBlock::allreduce_output(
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
