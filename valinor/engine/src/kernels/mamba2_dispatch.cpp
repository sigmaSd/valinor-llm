#include "valinor/engine/kernels/mamba2.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace valinor::engine::kernels {

namespace {

inline constexpr size_t align_up_256_m2(size_t bytes) noexcept {
    return (bytes + 255u) & ~size_t{255u};
}

inline double cpu_silu_f64(double x) noexcept {
    if (x >= 0.0) {
        return x / (1.0 + std::exp(-x));
    }
    const double ex = std::exp(x);
    return (x * ex) / (1.0 + ex);
}

inline double cpu_softplus_f64(double v) noexcept {
    if (v > 20.0) {
        return v;
    }
    if (v < -20.0) {
        return std::exp(v);
    }
    return std::log1p(std::exp(v));
}

core::Status validate_tree_parents_cpu(
    std::span<const int32_t> parents,
    uint32_t T) {
    if (parents.empty()) {
        return core::Status::Ok();
    }
    if (parents.size() < T) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "mamba2_reference_cpu: tree_parents length is smaller than T");
    }
    if (parents[0] != -1) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "mamba2_reference_cpu: DFS tree root parents[0] must be -1");
    }
    for (uint32_t i = 1u; i < T; ++i) {
        if (parents[i] < 0 || static_cast<uint32_t>(parents[i]) >= i) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "mamba2_reference_cpu: DFS tree node " + std::to_string(i) +
                    " has invalid parent " + std::to_string(parents[i]));
        }
    }
    return core::Status::Ok();
}

} // namespace

core::Status Mamba2Config::validate() const {
    if (d_model == 0u || n_heads == 0u || head_dim == 0u || d_state == 0u || n_groups == 0u) {
        const std::string ctx =
            "d_model=" + std::to_string(d_model) +
            " n_heads=" + std::to_string(n_heads) +
            " head_dim=" + std::to_string(head_dim) +
            " d_state=" + std::to_string(d_state) +
            " n_groups=" + std::to_string(n_groups);
        core::log_diag_error(
            "engine", "mamba2", "Invalid zero Mamba-2 dimension",
            ctx, "Ensure all Mamba-2 geometry fields are non-zero");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "Mamba2Config: zero dimension (" + ctx + ")");
    }
    if ((n_heads % n_groups) != 0u) {
        const std::string ctx =
            "n_heads=" + std::to_string(n_heads) + " n_groups=" + std::to_string(n_groups);
        core::log_diag_error(
            "engine", "mamba2", "n_heads is not divisible by n_groups",
            ctx, "Choose a TP rank sharding that partitions n_groups evenly");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "Mamba2Config: n_heads must be divisible by n_groups (" + ctx + ")");
    }
    if (d_conv < kMamba2MinConvKernel || d_conv > kMamba2MaxConvKernel) {
        const std::string ctx = "d_conv=" + std::to_string(d_conv);
        core::log_diag_error(
            "engine", "mamba2", "Unsupported Mamba-2 conv1d kernel width",
            ctx, "Use d_conv in [2, 8] (Cascade-3 uses d_conv=4)");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "Mamba2Config: d_conv must be in [2, 8] (" + ctx + ")");
    }
    if (d_state > kMamba2MaxStateDim) {
        const std::string ctx = "d_state=" + std::to_string(d_state);
        core::log_diag_error(
            "engine", "mamba2", "Mamba-2 d_state exceeds Wave32 kernel limit",
            ctx, "Use d_state <= 256 (Cascade-3 uses d_state=128)");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "Mamba2Config: d_state exceeds 256 (" + ctx + ")");
    }
    if (!std::isfinite(rms_eps) || rms_eps <= 0.0f) {
        core::log_diag_error(
            "engine", "mamba2", "Invalid Mamba-2 RMSNorm epsilon",
            "rms_eps=" + std::to_string(rms_eps),
            "Set rms_eps to a finite positive value (e.g. 1e-5)");
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "Mamba2Config: rms_eps must be finite and > 0");
    }
    const uint64_t di64 = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(head_dim);
    const uint64_t bc64 = 2ull * static_cast<uint64_t>(n_groups) * static_cast<uint64_t>(d_state);
    const uint64_t pr64 = di64 + di64 + bc64 + static_cast<uint64_t>(n_heads);
    if (di64 > std::numeric_limits<uint32_t>::max() ||
        pr64 > std::numeric_limits<uint32_t>::max()) {
        core::log_diag_error(
            "engine", "mamba2", "Mamba-2 projection dimension overflow",
            "proj_dim=" + std::to_string(pr64),
            "Verify GGUF ssm.inner_size / ssm.state_size metadata");
        return core::Status::Error(
            core::ErrorCode::Overflow,
            "Mamba2Config: dimension overflow");
    }
    return core::Status::Ok();
}

Mamba2SsdScratchLayout compute_mamba2_ssd_scratch_layout(
    const Mamba2Config& cfg,
    uint32_t T,
    uint32_t max_slab_chunks) noexcept {
    Mamba2SsdScratchLayout out{};
    if (T == 0u || cfg.n_heads == 0u || cfg.head_dim == 0u || cfg.d_state == 0u ||
        cfg.n_groups == 0u || (cfg.n_heads % cfg.n_groups) != 0u) {
        return out;
    }
    const uint32_t cap_chunks = std::clamp<uint32_t>(max_slab_chunks, 1u, kMamba2MaxSlabChunks);
    const uint32_t req_chunks = (T + kMamba2SsdChunkSize - 1u) / kMamba2SsdChunkSize;
    out.slab_chunks           = std::min(req_chunks, cap_chunks);
    out.slab_tokens           = std::min(T, out.slab_chunks * kMamba2SsdChunkSize);

    size_t cursor         = 0u;
    out.conv_out_off      = cursor;
    cursor               += align_up_256_m2(static_cast<size_t>(out.slab_tokens) * cfg.conv_dim() * sizeof(float));
    out.dt_off            = cursor;
    cursor               += align_up_256_m2(static_cast<size_t>(out.slab_tokens) * cfg.n_heads * sizeof(float));
    out.a_off             = cursor;
    cursor               += align_up_256_m2(static_cast<size_t>(out.slab_tokens) * cfg.n_heads * sizeof(float));
    out.chunk_states_off  = cursor;
    cursor               += align_up_256_m2(
        static_cast<size_t>(out.slab_chunks) * static_cast<size_t>(cfg.ssm_state_elems()) * sizeof(float));
    out.y_pre_norm_off    = cursor;
    cursor               += align_up_256_m2(static_cast<size_t>(out.slab_tokens) * cfg.d_inner() * sizeof(float));
    out.total_bytes       = cursor;
    return out;
}

Mamba2StepScratchLayout compute_mamba2_step_scratch_layout(
    const Mamba2Config& cfg,
    uint32_t T) noexcept {
    Mamba2StepScratchLayout out{};
    if (T == 0u || cfg.n_heads == 0u || cfg.head_dim == 0u || cfg.d_state == 0u ||
        cfg.n_groups == 0u || (cfg.n_heads % cfg.n_groups) != 0u) {
        return out;
    }
    out.T              = T;
    out.conv_out_off   = 0u;
    const size_t c_b   = align_up_256_m2(static_cast<size_t>(T) * cfg.conv_dim() * sizeof(float));
    out.y_pre_norm_off = c_b;
    const size_t y_b   = align_up_256_m2(static_cast<size_t>(T) * cfg.d_inner() * sizeof(float));
    out.total_bytes    = c_b + y_b;
    return out;
}

size_t mamba2_step_required_scratch_bytes(const Mamba2Config& cfg, uint32_t T) noexcept {
    return compute_mamba2_step_scratch_layout(cfg, T).total_bytes;
}

size_t mamba2_batched_required_scratch_bytes(const Mamba2Config& cfg, uint32_t B) noexcept {
    return compute_mamba2_step_scratch_layout(cfg, B).total_bytes;
}

size_t mamba2_prefill_required_scratch_bytes(
    const Mamba2Config& cfg,
    uint32_t T,
    uint32_t max_slab_chunks) noexcept {
    return compute_mamba2_ssd_scratch_layout(cfg, T, max_slab_chunks).total_bytes;
}

size_t mamba2_required_scratch_bytes(
    const Mamba2Config& cfg,
    uint32_t max_T,
    uint32_t max_slab_chunks) noexcept {
    if (max_T == 0u) {
        return 0u;
    }
    const size_t step_b = mamba2_step_required_scratch_bytes(cfg, std::min(max_T, kMamba2MaxSpecNodes));
    const size_t ssd_b  = mamba2_prefill_required_scratch_bytes(cfg, max_T, max_slab_chunks);
    return std::max(step_b, ssd_b);
}

size_t mamba2_commit_tail_required_scratch_bytes(
    const Mamba2Config& cfg,
    uint32_t max_accepted) noexcept {
    if (max_accepted == 0u || cfg.n_heads == 0u || cfg.head_dim == 0u ||
        cfg.d_state == 0u || cfg.n_groups == 0u) {
        return 0u;
    }
    return align_up_256_m2(static_cast<size_t>(max_accepted) * cfg.conv_dim() * sizeof(float));
}

size_t mamba2_spec_tail_conv_bytes(const Mamba2Config& cfg, uint32_t max_nodes) noexcept {
    if (max_nodes == 0u || cfg.n_heads == 0u || cfg.head_dim == 0u ||
        cfg.d_state == 0u || cfg.n_groups == 0u) {
        return 0u;
    }
    return align_up_256_m2(static_cast<size_t>(max_nodes) * cfg.conv_dim() * sizeof(uint16_t));
}

size_t mamba2_spec_tail_dt_bytes(const Mamba2Config& cfg, uint32_t max_nodes) noexcept {
    if (max_nodes == 0u || cfg.n_heads == 0u) {
        return 0u;
    }
    return align_up_256_m2(static_cast<size_t>(max_nodes) * cfg.n_heads * sizeof(uint16_t));
}

size_t mamba2_spec_tail_total_bytes(const Mamba2Config& cfg, uint32_t max_nodes) noexcept {
    return mamba2_spec_tail_conv_bytes(cfg, max_nodes) + mamba2_spec_tail_dt_bytes(cfg, max_nodes);
}

// ---------------------------------------------------------------------------
// Host Validation + Dispatch Wrappers (Zone 1 testable)
// ---------------------------------------------------------------------------

core::Status launch_mamba2_decode_step(
    const runtime::HipStream& stream,
    const Mamba2StepParams& params) {
    if (auto st = params.cfg.validate(); !st.ok()) {
        return st;
    }
    if (params.T == 0u) {
        return core::Status::Ok();
    }
    if (params.T > kMamba2MaxSpecNodes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_decode_step: T=" + std::to_string(params.T) +
                " exceeds kMamba2MaxSpecNodes (16); use launch_mamba2_prefill_ssd");
    }
    if (params.proj_f16 == nullptr || params.conv_w_f32 == nullptr ||
        params.A_f32 == nullptr || params.D_f32 == nullptr || params.norm_w_f32 == nullptr ||
        params.conv_state_f32 == nullptr || params.ssm_state_f32 == nullptr ||
        params.y_norm_f16 == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_decode_step: required tensor or state pointer is null");
    }
    if ((params.spec_tail_conv_f16 != nullptr) != (params.spec_tail_dt_f16 != nullptr)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_decode_step: spec_tail_conv_f16 and spec_tail_dt_f16 must both be set or both null");
    }
    const size_t req_scratch = mamba2_step_required_scratch_bytes(params.cfg, params.T);
    if (params.scratch == nullptr || params.scratch_bytes < req_scratch) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_decode_step: insufficient scratch buffer (need " +
                std::to_string(req_scratch) + " B, got " + std::to_string(params.scratch_bytes) + " B)");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_decode_step: invalid HipStream");
    }
    return detail::hip_launch_mamba2_decode_step(stream, params);
#else
    (void)stream;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_mamba2_decode_step requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_mamba2_batched_decode(
    const runtime::HipStream& stream,
    const Mamba2BatchedDecodeParams& params) {
    if (auto st = params.cfg.validate(); !st.ok()) {
        return st;
    }
    if (params.B == 0u) {
        return core::Status::Ok();
    }
    if (params.B > runtime::kMaxParallelSlots) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_batched_decode: B=" + std::to_string(params.B) +
                " exceeds kMaxParallelSlots (32)");
    }
    if (params.proj_f16 == nullptr || params.conv_w_f32 == nullptr ||
        params.A_f32 == nullptr || params.D_f32 == nullptr || params.norm_w_f32 == nullptr ||
        params.conv_state_pool_f32 == nullptr || params.ssm_state_pool_f32 == nullptr ||
        params.seq_ids_dev == nullptr || params.y_norm_f16 == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_batched_decode: required tensor, pool, or seq_ids pointer is null");
    }
    if (params.B > 1u && params.state_seq_stride_floats == 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_batched_decode: state_seq_stride_floats must be > 0 for B > 1");
    }
    const size_t req_scratch = mamba2_batched_required_scratch_bytes(params.cfg, params.B);
    if (params.scratch == nullptr || params.scratch_bytes < req_scratch) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_batched_decode: insufficient scratch buffer (need " +
                std::to_string(req_scratch) + " B, got " + std::to_string(params.scratch_bytes) + " B)");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_batched_decode: invalid HipStream");
    }
    return detail::hip_launch_mamba2_batched_decode(stream, params);
#else
    (void)stream;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_mamba2_batched_decode requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_mamba2_prefill_ssd(
    const runtime::HipStream& stream,
    const Mamba2PrefillParams& params) {
    if (auto st = params.cfg.validate(); !st.ok()) {
        return st;
    }
    if (params.T == 0u) {
        return core::Status::Ok();
    }
    if (params.max_slab_chunks == 0u) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_prefill_ssd: max_slab_chunks must be >= 1");
    }
    if (params.proj_f16 == nullptr || params.conv_w_f32 == nullptr ||
        params.A_f32 == nullptr || params.D_f32 == nullptr || params.norm_w_f32 == nullptr ||
        params.conv_state_f32 == nullptr || params.ssm_state_f32 == nullptr ||
        params.y_norm_f16 == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_prefill_ssd: required tensor or state pointer is null");
    }
    const size_t req_scratch = mamba2_prefill_required_scratch_bytes(
        params.cfg, params.T, params.max_slab_chunks);
    if (params.scratch == nullptr || params.scratch_bytes < req_scratch) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_prefill_ssd: insufficient scratch buffer (need " +
                std::to_string(req_scratch) + " B, got " + std::to_string(params.scratch_bytes) + " B)");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_prefill_ssd: invalid HipStream");
    }
    return detail::hip_launch_mamba2_prefill_ssd(stream, params);
#else
    (void)stream;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_mamba2_prefill_ssd requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_mamba2_commit_tail(
    const runtime::HipStream& stream,
    const Mamba2CommitTailParams& params) {
    if (auto st = params.cfg.validate(); !st.ok()) {
        return st;
    }
    if (params.n_accepted == 0u) {
        return core::Status::Ok();
    }
    if (params.n_accepted > kMamba2MaxSpecNodes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_commit_tail: n_accepted=" + std::to_string(params.n_accepted) +
                " exceeds kMamba2MaxSpecNodes (16)");
    }
    if (params.spec_tail_conv_f16 == nullptr || params.spec_tail_dt_f16 == nullptr ||
        params.accepted_slots_dev == nullptr || params.conv_w_f32 == nullptr ||
        params.A_f32 == nullptr || params.conv_state_f32 == nullptr ||
        params.ssm_state_f32 == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_commit_tail: required pointer is null");
    }
    const size_t req_scratch = mamba2_commit_tail_required_scratch_bytes(params.cfg, params.n_accepted);
    if (params.scratch == nullptr || params.scratch_bytes < req_scratch) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_commit_tail: insufficient scratch buffer (need " +
                std::to_string(req_scratch) + " B, got " + std::to_string(params.scratch_bytes) + " B)");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_commit_tail: invalid HipStream");
    }
    return detail::hip_launch_mamba2_commit_tail(stream, params);
#else
    (void)stream;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_mamba2_commit_tail requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status launch_mamba2_commit_tail_batched(
    const runtime::HipStream& stream,
    const Mamba2CommitTailBatchedParams& params) {
    if (auto st = params.cfg.validate(); !st.ok()) {
        return st;
    }
    if (params.n_layers == 0u || params.n_accepted == 0u) {
        return core::Status::Ok();
    }
    if (params.n_accepted > kMamba2MaxSpecNodes || params.layers_dev == nullptr ||
        params.accepted_slots_dev == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_commit_tail_batched: invalid n_accepted or null descriptor/slots pointer");
    }
    const size_t per_layer_b = mamba2_commit_tail_required_scratch_bytes(params.cfg, params.n_accepted);
    const size_t req_scratch = static_cast<size_t>(params.n_layers) * per_layer_b;
    if (params.conv_out_scratch == nullptr || params.conv_out_scratch_bytes < req_scratch) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_commit_tail_batched: insufficient conv_out_scratch buffer");
    }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "launch_mamba2_commit_tail_batched: invalid HipStream");
    }
    return detail::hip_launch_mamba2_commit_tail_batched(stream, params);
#else
    (void)stream;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "launch_mamba2_commit_tail_batched requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status preload_mamba2_module(const runtime::HipStream& stream) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "preload_mamba2_module: invalid HipStream");
    }
    return detail::hip_preload_mamba2_module(stream);
#else
    (void)stream;
    return core::Status::Error(
        core::ErrorCode::UnsupportedHardware,
        "preload_mamba2_module requires VALINOR_ENABLE_HIP=ON");
#endif
}

// ---------------------------------------------------------------------------
// Golden Pure-C++20 CPU Reference Implementation (FP64 Accumulation)
// ---------------------------------------------------------------------------

core::Status mamba2_reference_cpu(
    const Mamba2Config& cfg,
    std::span<const uint16_t> proj_f16,
    std::span<const float> conv_w_f32,
    std::span<const float> conv_bias_f32,
    std::span<const float> A_f32,
    std::span<const float> D_f32,
    std::span<const float> dt_bias_f32,
    std::span<const float> norm_w_f32,
    std::span<float> conv_state_f32,
    std::span<float> ssm_state_f32,
    std::span<uint16_t> y_norm_f16,
    uint32_t T,
    std::span<const int32_t> tree_parents,
    bool update_state,
    std::span<uint16_t> spec_tail_conv_f16,
    std::span<uint16_t> spec_tail_dt_f16) {
    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (auto st = validate_tree_parents_cpu(tree_parents, T); !st.ok()) {
        return st;
    }

    const uint32_t d_inner         = cfg.d_inner();
    const uint32_t conv_dim        = cfg.conv_dim();
    const uint32_t proj_dim        = cfg.proj_dim();
    const uint32_t conv_hist       = cfg.conv_hist();
    const uint32_t heads_per_group = cfg.heads_per_group();
    const uint32_t group_size      = cfg.group_size();
    const size_t   ssm_elems       = static_cast<size_t>(cfg.ssm_state_elems());
    const size_t   conv_st_elems   = static_cast<size_t>(cfg.conv_state_elems());

    if (proj_f16.size() < static_cast<size_t>(T) * proj_dim ||
        conv_w_f32.size() < static_cast<size_t>(conv_dim) * cfg.d_conv ||
        (!conv_bias_f32.empty() && conv_bias_f32.size() < conv_dim) ||
        A_f32.size() < cfg.n_heads ||
        D_f32.size() < cfg.n_heads ||
        (!dt_bias_f32.empty() && dt_bias_f32.size() < cfg.n_heads) ||
        norm_w_f32.size() < d_inner ||
        conv_state_f32.size() < conv_st_elems ||
        ssm_state_f32.size() < ssm_elems ||
        y_norm_f16.size() < static_cast<size_t>(T) * d_inner) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "mamba2_reference_cpu: buffer span smaller than required geometry");
    }
    if (!spec_tail_conv_f16.empty() && spec_tail_conv_f16.size() < static_cast<size_t>(T) * conv_dim) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "mamba2_reference_cpu: spec_tail_conv_f16 too small");
    }
    if (!spec_tail_dt_f16.empty() && spec_tail_dt_f16.size() < static_cast<size_t>(T) * cfg.n_heads) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "mamba2_reference_cpu: spec_tail_dt_f16 too small");
    }

    const bool is_tree = !tree_parents.empty();
    // For tree mode, keep per-node FP64 SSM states (T <= 16 typically); for sequential chain, keep 1 rolling FP64 state.
    std::vector<double> rolling_ssm;
    std::vector<std::vector<double>> tree_ssm;
    if (is_tree) {
        tree_ssm.resize(T);
    } else {
        rolling_ssm.resize(ssm_elems);
        for (size_t i = 0u; i < ssm_elems; ++i) {
            rolling_ssm[i] = static_cast<double>(ssm_state_f32[i]);
        }
    }

    std::vector<double> cur_conv_state(conv_st_elems);
    for (size_t i = 0u; i < conv_st_elems; ++i) {
        cur_conv_state[i] = static_cast<double>(conv_state_f32[i]);
    }
    std::vector<double> conv_out(conv_dim, 0.0);
    std::vector<double> y_pre(d_inner, 0.0);

    for (uint32_t t = 0u; t < T; ++t) {
        const size_t p_off = static_cast<size_t>(t) * proj_dim;

        // Optional K-tail raw FP16 capture
        if (!spec_tail_conv_f16.empty()) {
            const size_t dst = static_cast<size_t>(t) * conv_dim;
            for (uint32_t c = 0u; c < conv_dim; ++c) {
                spec_tail_conv_f16[dst + c] = proj_f16[p_off + d_inner + c];
            }
        }
        if (!spec_tail_dt_f16.empty()) {
            const size_t dst = static_cast<size_t>(t) * cfg.n_heads;
            for (uint32_t h = 0u; h < cfg.n_heads; ++h) {
                spec_tail_dt_f16[dst + h] = proj_f16[p_off + d_inner + conv_dim + h];
            }
        }

        // 1. Causal depthwise conv1d + bias + SiLU
        for (uint32_t c = 0u; c < conv_dim; ++c) {
            double acc = conv_bias_f32.empty() ? 0.0 : static_cast<double>(conv_bias_f32[c]);
            if (is_tree) {
                int32_t  cur        = static_cast<int32_t>(t);
                uint32_t state_back = 0u;
                for (int32_t k = static_cast<int32_t>(cfg.d_conv) - 1; k >= 0; --k) {
                    double xk = 0.0;
                    if (cur >= 0) {
                        xk  = static_cast<double>(f16_to_f32(
                            proj_f16[static_cast<size_t>(cur) * proj_dim + d_inner + c]));
                        cur = tree_parents[static_cast<size_t>(cur)];
                    } else {
                        const uint32_t s_idx = (conv_hist - 1u) - state_back;
                        xk = static_cast<double>(conv_state_f32[static_cast<size_t>(s_idx) * conv_dim + c]);
                        ++state_back;
                    }
                    acc += static_cast<double>(conv_w_f32[static_cast<size_t>(c) * cfg.d_conv + static_cast<uint32_t>(k)]) * xk;
                }
            } else {
                const double x_new = static_cast<double>(f16_to_f32(proj_f16[p_off + d_inner + c]));
                acc += static_cast<double>(conv_w_f32[static_cast<size_t>(c) * cfg.d_conv + (cfg.d_conv - 1u)]) * x_new;
                for (int32_t k = static_cast<int32_t>(conv_hist) - 1; k >= 0; --k) {
                    const double xk = cur_conv_state[static_cast<size_t>(k) * conv_dim + c];
                    acc += static_cast<double>(conv_w_f32[static_cast<size_t>(c) * cfg.d_conv + static_cast<uint32_t>(k)]) * xk;
                }
                for (uint32_t k = 0u; k + 1u < conv_hist; ++k) {
                    cur_conv_state[static_cast<size_t>(k) * conv_dim + c] =
                        cur_conv_state[static_cast<size_t>(k + 1u) * conv_dim + c];
                }
                cur_conv_state[static_cast<size_t>(conv_hist - 1u) * conv_dim + c] = x_new;
            }
            conv_out[c] = cpu_silu_f64(acc);
        }

        // 2. Discretized SSM step
        double*       dst_state = nullptr;
        const double* src_state = nullptr;
        std::vector<double> anchor_f64;
        if (is_tree) {
            tree_ssm[t].resize(ssm_elems);
            dst_state = tree_ssm[t].data();
            const int32_t par = tree_parents[t];
            if (par < 0) {
                anchor_f64.resize(ssm_elems);
                for (size_t i = 0u; i < ssm_elems; ++i) {
                    anchor_f64[i] = static_cast<double>(ssm_state_f32[i]);
                }
                src_state = anchor_f64.data();
            } else {
                src_state = tree_ssm[static_cast<size_t>(par)].data();
            }
        } else {
            src_state = rolling_ssm.data();
            dst_state = rolling_ssm.data();
        }

        const size_t b_base = d_inner;
        const size_t c_base = d_inner + static_cast<size_t>(cfg.n_groups) * cfg.d_state;

        for (uint32_t h = 0u; h < cfg.n_heads; ++h) {
            const uint32_t g      = h / heads_per_group;
            const double   dt_raw = static_cast<double>(f16_to_f32(proj_f16[p_off + d_inner + conv_dim + h]));
            const double   dt_b   = dt_bias_f32.empty() ? 0.0 : static_cast<double>(dt_bias_f32[h]);
            const double   dt_val = cpu_softplus_f64(dt_raw + dt_b);
            const double   dA_val = std::exp(dt_val * static_cast<double>(A_f32[h]));
            const double   D_val  = static_cast<double>(D_f32[h]);

            for (uint32_t p = 0u; p < cfg.head_dim; ++p) {
                const uint32_t hp    = h * cfg.head_dim + p;
                const double   x_val = conv_out[hp];
                const size_t   row   = static_cast<size_t>(hp) * cfg.d_state;
                double         y_acc = 0.0;
                for (uint32_t n = 0u; n < cfg.d_state; ++n) {
                    const double b_val = conv_out[b_base + static_cast<size_t>(g) * cfg.d_state + n];
                    const double c_val = conv_out[c_base + static_cast<size_t>(g) * cfg.d_state + n];
                    const double s_new = dA_val * src_state[row + n] + (dt_val * b_val) * x_val;
                    dst_state[row + n] = s_new;
                    y_acc += s_new * c_val;
                }
                y_pre[hp] = y_acc + D_val * x_val;
            }
        }

        // 3. Post-SSM gated GroupRMSNorm -> FP16 output
        const size_t y_off = static_cast<size_t>(t) * d_inner;
        for (uint32_t g = 0u; g < cfg.n_groups; ++g) {
            const uint32_t g_start = g * group_size;
            double         sum_sq  = 0.0;
            for (uint32_t i = 0u; i < group_size; ++i) {
                const uint32_t idx = g_start + i;
                const double   z_v = static_cast<double>(f16_to_f32(proj_f16[p_off + idx]));
                const double   v   = cfg.norm_before_gate ? y_pre[idx] : (y_pre[idx] * cpu_silu_f64(z_v));
                sum_sq += v * v;
            }
            const double rstd = 1.0 / std::sqrt(sum_sq / static_cast<double>(group_size) +
                                                static_cast<double>(cfg.rms_eps));
            for (uint32_t i = 0u; i < group_size; ++i) {
                const uint32_t idx = g_start + i;
                const double   z_v = static_cast<double>(f16_to_f32(proj_f16[p_off + idx]));
                const double   gz  = cpu_silu_f64(z_v);
                const double   val = cfg.norm_before_gate
                                         ? ((y_pre[idx] * rstd) * gz) * static_cast<double>(norm_w_f32[idx])
                                         : ((y_pre[idx] * gz) * rstd) * static_cast<double>(norm_w_f32[idx]);
                y_norm_f16[y_off + idx] = f32_to_f16(static_cast<float>(val));
            }
        }
    }

    if (update_state) {
        if (is_tree) {
            // Update state along path ending at node T - 1
            for (uint32_t c = 0u; c < conv_dim; ++c) {
                int32_t  cur        = static_cast<int32_t>(T - 1u);
                uint32_t state_back = 0u;
                std::vector<float> new_hist(conv_hist, 0.0f);
                for (int32_t k = static_cast<int32_t>(conv_hist) - 1; k >= 0; --k) {
                    if (cur >= 0) {
                        new_hist[static_cast<size_t>(k)] = f16_to_f32(
                            proj_f16[static_cast<size_t>(cur) * proj_dim + d_inner + c]);
                        cur = tree_parents[static_cast<size_t>(cur)];
                    } else {
                        const uint32_t s_idx = (conv_hist - 1u) - state_back;
                        new_hist[static_cast<size_t>(k)] = conv_state_f32[static_cast<size_t>(s_idx) * conv_dim + c];
                        ++state_back;
                    }
                }
                for (uint32_t k = 0u; k < conv_hist; ++k) {
                    conv_state_f32[static_cast<size_t>(k) * conv_dim + c] = new_hist[k];
                }
            }
            for (size_t i = 0u; i < ssm_elems; ++i) {
                ssm_state_f32[i] = static_cast<float>(tree_ssm[T - 1u][i]);
            }
        } else {
            for (size_t i = 0u; i < conv_st_elems; ++i) {
                conv_state_f32[i] = static_cast<float>(cur_conv_state[i]);
            }
            for (size_t i = 0u; i < ssm_elems; ++i) {
                ssm_state_f32[i] = static_cast<float>(rolling_ssm[i]);
            }
        }
    }

    return core::Status::Ok();
}

core::Status mamba2_commit_tail_reference_cpu(
    const Mamba2Config& cfg,
    std::span<const uint16_t> spec_tail_conv_f16,
    std::span<const uint16_t> spec_tail_dt_f16,
    std::span<const int32_t> accepted_slots,
    std::span<const float> conv_w_f32,
    std::span<const float> conv_bias_f32,
    std::span<const float> A_f32,
    std::span<const float> dt_bias_f32,
    std::span<float> conv_state_f32,
    std::span<float> ssm_state_f32) {
    if (auto st = cfg.validate(); !st.ok()) {
        return st;
    }
    if (accepted_slots.empty()) {
        return core::Status::Ok();
    }
    if (accepted_slots.size() > kMamba2MaxSpecNodes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "mamba2_commit_tail_reference_cpu: accepted_slots exceeds kMamba2MaxSpecNodes");
    }

    const uint32_t d_inner         = cfg.d_inner();
    const uint32_t conv_dim        = cfg.conv_dim();
    const uint32_t conv_hist       = cfg.conv_hist();
    const uint32_t heads_per_group = cfg.heads_per_group();
    const size_t   ssm_elems       = static_cast<size_t>(cfg.ssm_state_elems());
    const size_t   conv_st_elems   = static_cast<size_t>(cfg.conv_state_elems());

    if (conv_w_f32.size() < static_cast<size_t>(conv_dim) * cfg.d_conv ||
        (!conv_bias_f32.empty() && conv_bias_f32.size() < conv_dim) ||
        A_f32.size() < cfg.n_heads ||
        (!dt_bias_f32.empty() && dt_bias_f32.size() < cfg.n_heads) ||
        conv_state_f32.size() < conv_st_elems ||
        ssm_state_f32.size() < ssm_elems) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "mamba2_commit_tail_reference_cpu: weight or state buffer too small");
    }

    for (int32_t slot : accepted_slots) {
        if (slot < 0) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "mamba2_commit_tail_reference_cpu: negative slot index");
        }
        const size_t u = static_cast<size_t>(slot);
        if ((u + 1u) * conv_dim > spec_tail_conv_f16.size() ||
            (u + 1u) * cfg.n_heads > spec_tail_dt_f16.size()) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "mamba2_commit_tail_reference_cpu: accepted slot out of range of spec_tail buffers");
        }
    }

    std::vector<double> conv_out(conv_dim, 0.0);
    std::vector<double> cur_conv_state(conv_st_elems);
    for (size_t i = 0u; i < conv_st_elems; ++i) {
        cur_conv_state[i] = static_cast<double>(conv_state_f32[i]);
    }
    std::vector<double> cur_ssm_state(ssm_elems);
    for (size_t i = 0u; i < ssm_elems; ++i) {
        cur_ssm_state[i] = static_cast<double>(ssm_state_f32[i]);
    }

    const size_t b_base = d_inner;

    for (int32_t slot : accepted_slots) {
        const size_t u = static_cast<size_t>(slot);
        // 1. Conv1d + shift
        for (uint32_t c = 0u; c < conv_dim; ++c) {
            const double x_new = static_cast<double>(f16_to_f32(spec_tail_conv_f16[u * conv_dim + c]));
            double acc = conv_bias_f32.empty() ? 0.0 : static_cast<double>(conv_bias_f32[c]);
            acc += static_cast<double>(conv_w_f32[static_cast<size_t>(c) * cfg.d_conv + (cfg.d_conv - 1u)]) * x_new;
            for (int32_t k = static_cast<int32_t>(conv_hist) - 1; k >= 0; --k) {
                const double xk = cur_conv_state[static_cast<size_t>(k) * conv_dim + c];
                acc += static_cast<double>(conv_w_f32[static_cast<size_t>(c) * cfg.d_conv + static_cast<uint32_t>(k)]) * xk;
            }
            for (uint32_t k = 0u; k + 1u < conv_hist; ++k) {
                cur_conv_state[static_cast<size_t>(k) * conv_dim + c] =
                    cur_conv_state[static_cast<size_t>(k + 1u) * conv_dim + c];
            }
            cur_conv_state[static_cast<size_t>(conv_hist - 1u) * conv_dim + c] = x_new;
            conv_out[c] = cpu_silu_f64(acc);
        }

        // 2. SSM state recurrence
        for (uint32_t h = 0u; h < cfg.n_heads; ++h) {
            const uint32_t g      = h / heads_per_group;
            const double   dt_raw = static_cast<double>(f16_to_f32(spec_tail_dt_f16[u * cfg.n_heads + h]));
            const double   dt_b   = dt_bias_f32.empty() ? 0.0 : static_cast<double>(dt_bias_f32[h]);
            const double   dt_val = cpu_softplus_f64(dt_raw + dt_b);
            const double   dA_val = std::exp(dt_val * static_cast<double>(A_f32[h]));
            for (uint32_t p = 0u; p < cfg.head_dim; ++p) {
                const uint32_t hp    = h * cfg.head_dim + p;
                const double   x_val = conv_out[hp];
                const size_t   row   = static_cast<size_t>(hp) * cfg.d_state;
                for (uint32_t n = 0u; n < cfg.d_state; ++n) {
                    const double b_val = conv_out[b_base + static_cast<size_t>(g) * cfg.d_state + n];
                    cur_ssm_state[row + n] = dA_val * cur_ssm_state[row + n] + (dt_val * b_val) * x_val;
                }
            }
        }
    }

    for (size_t i = 0u; i < conv_st_elems; ++i) {
        conv_state_f32[i] = static_cast<float>(cur_conv_state[i]);
    }
    for (size_t i = 0u; i < ssm_elems; ++i) {
        ssm_state_f32[i] = static_cast<float>(cur_ssm_state[i]);
    }
    return core::Status::Ok();
}

} // namespace valinor::engine::kernels
