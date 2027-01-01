#include "valinor/engine/hooks/lora_hook.hpp"

#include "kernels/kv_device_helpers.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif
#if !defined(__GFX11__) && !defined(__GFX12__)
#error "Valinor Native GPU kernels target RDNA3 (__GFX11__) and RDNA4 (__GFX12__) Wave32 only (ADR-0003)"
#endif
#endif

namespace valinor::engine::hooks::detail {

namespace {

using namespace valinor::engine::kernels::device;

constexpr uint32_t kLoraThreads = 128u; // 4 Wave32s
constexpr uint32_t kLoraWaves   = 4u;

// ---------------------------------------------------------------------------
// k_lora_proj_a: [T, in_dim] FP16 x [rank, in_dim]^T FP16 -> [T, rank] FP32
//   Grid: (rank, T, 1), Block: (128, 1, 1) (4 Wave32s, deterministic order, 0 atomics, 0 B spill)
// ---------------------------------------------------------------------------
__launch_bounds__(kLoraThreads)
__global__ void k_lora_proj_a(
    const uint16_t* __restrict__ input_f16,
    const uint16_t* __restrict__ a_f16,
    float* __restrict__ mid_f32,
    uint32_t in_dim,
    uint32_t rank) {
    __shared__ float s_wave[kLoraWaves];

    const uint32_t r       = blockIdx.x;
    const uint32_t t       = blockIdx.y;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint16_t* x_row = input_f16 + static_cast<size_t>(t) * in_dim;
    const uint16_t* a_row = a_f16 + static_cast<size_t>(r) * in_dim;

    float acc = 0.0f;
    // Coalesced 64-bit (4 x FP16) vectorized main loop when aligned
    const bool vec4_ok =
        ((in_dim & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_row) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(a_row) & 7u) == 0u);
    if (vec4_ok) {
        const uint32_t n4 = in_dim >> 2u;
        const auto*    x4 = reinterpret_cast<const uint2*>(x_row);
        const auto*    a4 = reinterpret_cast<const uint2*>(a_row);
        for (uint32_t idx = tid; idx < n4; idx += kLoraThreads) {
            const uint2 xv = x4[idx];
            const uint2 av = a4[idx];
            acc = fmaf(kv_u16_f16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu)),
                       kv_u16_f16_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu)), acc);
            acc = fmaf(kv_u16_f16_to_f32(static_cast<uint16_t>(xv.x >> 16u)),
                       kv_u16_f16_to_f32(static_cast<uint16_t>(av.x >> 16u)), acc);
            acc = fmaf(kv_u16_f16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu)),
                       kv_u16_f16_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu)), acc);
            acc = fmaf(kv_u16_f16_to_f32(static_cast<uint16_t>(xv.y >> 16u)),
                       kv_u16_f16_to_f32(static_cast<uint16_t>(av.y >> 16u)), acc);
        }
    } else {
        for (uint32_t k = tid; k < in_dim; k += kLoraThreads) {
            acc = fmaf(kv_u16_f16_to_f32(x_row[k]), kv_u16_f16_to_f32(a_row[k]), acc);
        }
    }

    const float wsum = wave32_sum(acc);
    if (lane == 0u) {
        s_wave[wave_id] = wsum;
    }
    __syncthreads();

    if (tid == 0u) {
        const float total = (s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3]);
        mid_f32[static_cast<size_t>(t) * rank + r] = total;
    }
}

// ---------------------------------------------------------------------------
// k_lora_proj_b_add: output[t, o] += eff_scale * sum_r mid[t, r] * B[out_row_offset + o, r]
//   Grid: (ceil(out_dim / 128), T, 1), Block: (128, 1, 1) (shares mid[t, 0..rank-1] in LDS)
//   Supports output_is_f32 == 1 (FP32) and output_is_f32 == 0 (FP16), 0 atomics, 0 B spill.
// ---------------------------------------------------------------------------
__launch_bounds__(kLoraThreads)
__global__ void k_lora_proj_b_add(
    const float* __restrict__ mid_f32,
    const uint16_t* __restrict__ b_f16,
    void* __restrict__ output_buf,
    uint32_t output_is_f32,
    uint32_t rank,
    uint32_t out_dim,
    uint32_t out_row_offset,
    float eff_scale) {
    __shared__ float s_mid[kMaxLoraRank];

    const uint32_t t   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t o   = blockIdx.x * kLoraThreads + tid;

    const float* mid_row = mid_f32 + static_cast<size_t>(t) * rank;
    for (uint32_t r = tid; r < rank; r += kLoraThreads) {
        s_mid[r] = mid_row[r];
    }
    __syncthreads();

    if (o >= out_dim) {
        return;
    }

    const uint16_t* b_row = b_f16 + static_cast<size_t>(out_row_offset + o) * rank;
    float acc = 0.0f;
    for (uint32_t r = 0u; r < rank; ++r) {
        acc = fmaf(s_mid[r], kv_u16_f16_to_f32(b_row[r]), acc);
    }

    const float  delta = acc * eff_scale;
    const size_t idx   = static_cast<size_t>(t) * out_dim + o;
    if (output_is_f32 != 0u) {
        auto* out_f32 = static_cast<float*>(output_buf);
        out_f32[idx] += delta;
    } else {
        auto* out_f16 = static_cast<uint16_t*>(output_buf);
        out_f16[idx]  = kv_f32_to_u16_f16(kv_u16_f16_to_f32(out_f16[idx]) + delta);
    }
}

// ---------------------------------------------------------------------------
// k_lora_embed_add_f32:
//   residual[t, h] += eff_scale * sum_{k=0}^{rank-1} B[h, k] * A[token_ids[t], k]
//   Grid: (ceil(hidden_size / 128), T, 1), Block: (128, 1, 1) (4 Wave32s, 0 atomics, 0 B spill)
// ---------------------------------------------------------------------------
__launch_bounds__(kLoraThreads)
__global__ void k_lora_embed_add_f32(
    const int32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ a_f16,
    const uint16_t* __restrict__ b_f16,
    float* __restrict__ residual_f32,
    uint32_t rank,
    uint32_t hidden_size,
    uint32_t vocab_size,
    float eff_scale) {
    __shared__ float s_a[kMaxLoraRank];

    const uint32_t t      = blockIdx.y;
    const int32_t  tok_id = token_ids[t];
    if (tok_id < 0 || static_cast<uint32_t>(tok_id) >= vocab_size) {
        return;
    }

    const uint32_t  tid   = threadIdx.x;
    const uint32_t  h     = blockIdx.x * kLoraThreads + tid;
    const uint16_t* a_row = a_f16 + static_cast<size_t>(tok_id) * rank;
    for (uint32_t k = tid; k < rank; k += kLoraThreads) {
        s_a[k] = kv_u16_f16_to_f32(a_row[k]);
    }
    __syncthreads();

    if (h >= hidden_size) {
        return;
    }

    const uint16_t* b_row = b_f16 + static_cast<size_t>(h) * rank;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < rank; ++k) {
        acc = fmaf(kv_u16_f16_to_f32(b_row[k]), s_a[k], acc);
    }
    residual_f32[static_cast<size_t>(t) * hidden_size + h] += acc * eff_scale;
}

} // namespace

core::Status hip_launch_lora_proj_a(
    const runtime::HipStream& stream,
    const LoraProjAParams& params) {
    if (params.T == 0u || params.rank == 0u || params.in_dim == 0u) {
        return core::Status::Ok();
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    hipLaunchKernelGGL(
        k_lora_proj_a,
        dim3(params.rank, params.T, 1u),
        dim3(kLoraThreads, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const uint16_t*>(params.input_f16),
        static_cast<const uint16_t*>(params.a_f16),
        params.mid_f32,
        params.in_dim,
        params.rank);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_lora_proj_a", stream.device_id());
    }
    return core::Status::Ok();
}

core::Status hip_launch_lora_proj_b_add(
    const runtime::HipStream& stream,
    const LoraProjBAddParams& params) {
    if (params.T == 0u || params.rank == 0u || params.out_dim == 0u) {
        return core::Status::Ok();
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    const uint32_t grid_x = (params.out_dim + kLoraThreads - 1u) / kLoraThreads;
    hipLaunchKernelGGL(
        k_lora_proj_b_add,
        dim3(grid_x, params.T, 1u),
        dim3(kLoraThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.mid_f32,
        static_cast<const uint16_t*>(params.b_f16),
        params.output_buf,
        params.output_is_f32 ? 1u : 0u,
        params.rank,
        params.out_dim,
        params.out_row_offset,
        params.eff_scale);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_lora_proj_b_add", stream.device_id());
    }
    return core::Status::Ok();
}

core::Status hip_launch_lora_embed_add_f32(
    const runtime::HipStream& stream,
    const LoraEmbedAddParams& params) {
    if (params.T == 0u || params.rank == 0u || params.hidden_size == 0u || params.vocab_size == 0u) {
        return core::Status::Ok();
    }
    if (params.rank > kMaxLoraRank) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "hip_launch_lora_embed_add_f32: rank exceeds kMaxLoraRank (256)");
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    const uint32_t grid_x = (params.hidden_size + kLoraThreads - 1u) / kLoraThreads;
    hipLaunchKernelGGL(
        k_lora_embed_add_f32,
        dim3(grid_x, params.T, 1u),
        dim3(kLoraThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.token_ids,
        static_cast<const uint16_t*>(params.a_f16),
        static_cast<const uint16_t*>(params.b_f16),
        params.residual_f32,
        params.rank,
        params.hidden_size,
        params.vocab_size,
        params.eff_scale);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_lora_embed_add_f32", stream.device_id());
    }
    return core::Status::Ok();
}

} // namespace valinor::engine::hooks::detail
