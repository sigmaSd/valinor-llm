#include "lora_kernels.hpp"

#include "kv_device_helpers.cuh"
#include "valinor/engine/lora_adapter.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>

namespace valinor::engine::kernels::detail {

namespace {

constexpr uint32_t kLoraThreads = 256u;
constexpr uint32_t kLoraGroups  = kLoraThreads / 16u;
constexpr uint32_t kMaxRank     = LoraAdapter::kMaxRank;

// One workgroup per token.
__launch_bounds__(kLoraThreads)
__global__ void k_lora_delta(
    const uint16_t* __restrict__ x_f16,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out_f32,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scale) {
    __shared__ float part[kLoraThreads];
    __shared__ float part16[kLoraGroups];
    __shared__ float coef[kMaxRank];
    const uint32_t  tid = threadIdx.x;
    const uint16_t* x   = x_f16 + static_cast<size_t>(blockIdx.x) * in_dim;
    float*          out = out_f32 + static_cast<size_t>(blockIdx.x) * out_dim;

    for (uint32_t j = 0u; j < rank; ++j) {
        const float* aj  = a + static_cast<size_t>(j) * in_dim;
        float        sum = 0.0f;
        for (uint32_t i = tid; i < in_dim; i += kLoraThreads) {
            sum += device::kv_u16_f16_to_f32(x[i]) * aj[i];
        }
        part[tid] = sum;
        __syncthreads();
        if (tid < kLoraGroups) {
            float s = 0.0f;
            for (uint32_t i = 0u; i < 16u; ++i) {
                s += part[tid * 16u + i];
            }
            part16[tid] = s;
        }
        __syncthreads();
        if (tid == 0u) {
            float s = 0.0f;
            for (uint32_t i = 0u; i < kLoraGroups; ++i) {
                s += part16[i];
            }
            coef[j] = s * scale;
        }
        __syncthreads();
    }
    for (uint32_t h = tid; h < out_dim; h += kLoraThreads) {
        float d = 0.0f;
        for (uint32_t j = 0u; j < rank; ++j) {
            d += coef[j] * b[static_cast<size_t>(h) * rank + j];
        }
        out[h] += d;
    }
}

__launch_bounds__(kLoraThreads)
__global__ void k_lora_embedding(
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out_f32,
    uint32_t vocab,
    uint32_t out_dim,
    uint32_t rank,
    float scale) {
    const uint32_t id = static_cast<uint32_t>(token_ids[blockIdx.x]);
    if (id >= vocab) {
        return;
    }
    const float* row = a + static_cast<size_t>(id) * rank;
    float*       out = out_f32 + static_cast<size_t>(blockIdx.x) * out_dim;
    for (uint32_t h = threadIdx.x; h < out_dim; h += kLoraThreads) {
        float d = 0.0f;
        for (uint32_t j = 0u; j < rank; ++j) {
            d += row[j] * b[static_cast<size_t>(h) * rank + j];
        }
        out[h] += d * scale;
    }
}

core::Status check_launch(const char* name) {
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    return core::Status::Error(core::ErrorCode::InternalError, std::string(name) + ": " + hipGetErrorName(err));
}

} // namespace

core::Status hip_launch_lora_delta(
    const runtime::HipStream& stream,
    const uint16_t* x_f16,
    const float* a,
    const float* b,
    float* out_f32,
    uint32_t T,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scale) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_lora_delta, dim3(T, 1u, 1u), dim3(kLoraThreads, 1u, 1u), 0, stream.native_handle(),
        x_f16, a, b, out_f32, in_dim, out_dim, rank, scale);
    return check_launch("k_lora_delta");
}

core::Status hip_launch_lora_embedding(
    const runtime::HipStream& stream,
    const int32_t* token_ids,
    const float* a,
    const float* b,
    float* out_f32,
    uint32_t T,
    uint32_t vocab,
    uint32_t out_dim,
    uint32_t rank,
    float scale) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_lora_embedding, dim3(T, 1u, 1u), dim3(kLoraThreads, 1u, 1u), 0, stream.native_handle(),
        token_ids, a, b, out_f32, vocab, out_dim, rank, scale);
    return check_launch("k_lora_embedding");
}

} // namespace valinor::engine::kernels::detail
