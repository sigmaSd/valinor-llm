#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <cstdint>

namespace valinor::engine::kernels::detail {

// out[t] += scale * B * (A * x[t]), x FP16 [T, in_dim], out FP32 [T, out_dim].
[[nodiscard]] core::Status hip_launch_lora_delta(
    const runtime::HipStream& stream,
    const uint16_t* x_f16,
    const float* a,
    const float* b,
    float* out_f32,
    uint32_t T,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t rank,
    float scale);

// out[t] += scale * B * A[token[t]].
[[nodiscard]] core::Status hip_launch_lora_embedding(
    const runtime::HipStream& stream,
    const int32_t* token_ids,
    const float* a,
    const float* b,
    float* out_f32,
    uint32_t T,
    uint32_t vocab,
    uint32_t out_dim,
    uint32_t rank,
    float scale);

} // namespace valinor::engine::kernels::detail
