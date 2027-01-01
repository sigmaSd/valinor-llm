#include "quant_registry.hpp"
#include "wmma_adapter.cuh"

#include "valinor/core/result.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native MoE kernels require Wave32 (ADR-0003)");
#endif
#endif

namespace valinor::engine::kernels::detail {

namespace {

constexpr uint32_t kMoeAuxThreads = 256u;
constexpr uint32_t kBucketChunk   = 2048u;
constexpr uint32_t kMaxExpertsLds = 1024u;
constexpr uint32_t kMaxTopKLds    = 16u;

inline core::Status check_moe_hip(const char* name) {
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    std::string msg(name);
    msg += ": ";
    msg += hipGetErrorName(err);
    return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
}

// ---------------------------------------------------------------------------
// 1. Router Logits: logits[t, e] = dot(x_norm_f16[t, :], router_w_f32[e, :])
//    - Vectorized uint4 (8x FP16) + 2x float4 (8x FP32) loads + Wave32 reduction.
//    - Multi-token tiling (up to 4 tokens per wave) loads router_w_f32 ONCE per
//      4 tokens (4x lower weight bandwidth on verify & prefill -> ~2-4 us/call!).
//    - At T == 1, uses 2 waves/WG (64 WGs for E=128) to saturate all CUs!
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void k_moe_router_logits_vec8_t4(
    const _Float16* __restrict__ x_norm_f16,
    const float*    __restrict__ router_w_f32,
    float*          __restrict__ logits_f32,
    uint32_t T,
    uint32_t H,
    uint32_t E) {
    const uint32_t wid    = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t e      = (blockIdx.x << 3u) + wid;
    const uint32_t t_base = blockIdx.y << 2u;
    if (e >= E || t_base >= T) {
        return;
    }

    const uint32_t t_cnt = (T - t_base >= 4u) ? 4u : (T - t_base);
    const uint32_t t0    = t_base;
    const uint32_t t1    = (t_cnt > 1u) ? (t_base + 1u) : t_base;
    const uint32_t t2    = (t_cnt > 2u) ? (t_base + 2u) : t_base;
    const uint32_t t3    = (t_cnt > 3u) ? (t_base + 3u) : t_base;

    const auto* x0 = reinterpret_cast<const uint4*>(x_norm_f16 + static_cast<size_t>(t0) * H);
    const auto* x1 = reinterpret_cast<const uint4*>(x_norm_f16 + static_cast<size_t>(t1) * H);
    const auto* x2 = reinterpret_cast<const uint4*>(x_norm_f16 + static_cast<size_t>(t2) * H);
    const auto* x3 = reinterpret_cast<const uint4*>(x_norm_f16 + static_cast<size_t>(t3) * H);
    const auto* w4 = reinterpret_cast<const float4*>(router_w_f32 + static_cast<size_t>(e) * H);

    const uint32_t h8_cnt = H >> 3u;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;

    auto dot8 = [](const uint4& xv, const float4& wlo, const float4& whi, float acc) -> float {
        _Float16 hx[8];
        __builtin_memcpy(hx, &xv, 16u);
        acc = fmaf(static_cast<float>(hx[0]), wlo.x, acc);
        acc = fmaf(static_cast<float>(hx[1]), wlo.y, acc);
        acc = fmaf(static_cast<float>(hx[2]), wlo.z, acc);
        acc = fmaf(static_cast<float>(hx[3]), wlo.w, acc);
        acc = fmaf(static_cast<float>(hx[4]), whi.x, acc);
        acc = fmaf(static_cast<float>(hx[5]), whi.y, acc);
        acc = fmaf(static_cast<float>(hx[6]), whi.z, acc);
        acc = fmaf(static_cast<float>(hx[7]), whi.w, acc);
        return acc;
    };

    for (uint32_t idx = lane; idx < h8_cnt; idx += 32u) {
        const float4 wlo = w4[idx * 2u + 0u];
        const float4 whi = w4[idx * 2u + 1u];
        a0 = dot8(x0[idx], wlo, whi, a0);
        if (t_cnt > 1u) a1 = dot8(x1[idx], wlo, whi, a1);
        if (t_cnt > 2u) a2 = dot8(x2[idx], wlo, whi, a2);
        if (t_cnt > 3u) a3 = dot8(x3[idx], wlo, whi, a3);
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        a0 += __shfl_xor(a0, d, 32);
        if (t_cnt > 1u) a1 += __shfl_xor(a1, d, 32);
        if (t_cnt > 2u) a2 += __shfl_xor(a2, d, 32);
        if (t_cnt > 3u) a3 += __shfl_xor(a3, d, 32);
    }
    if (lane == 0u) {
        logits_f32[static_cast<size_t>(t0) * E + e] = a0;
        if (t_cnt > 1u) logits_f32[static_cast<size_t>(t1) * E + e] = a1;
        if (t_cnt > 2u) logits_f32[static_cast<size_t>(t2) * E + e] = a2;
        if (t_cnt > 3u) logits_f32[static_cast<size_t>(t3) * E + e] = a3;
    }
}

// 4-wave-per-expert single-pass router logits for T in [2..8]:
// 100% contiguous 512B coalesced NT streaming loads on router_w_f32 (keeps X hot in L1 -> ~2.6 us!).
__launch_bounds__(128)
__global__ void k_moe_router_logits_vec4_t8_4w(
    const _Float16* __restrict__ x_norm_f16,
    const float*    __restrict__ router_w_f32,
    float*          __restrict__ logits_f32,
    uint32_t T,
    uint32_t H,
    uint32_t E) {
    const uint32_t e    = blockIdx.x;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (e >= E) {
        return;
    }

    __shared__ float s_red[4][8];

    const uint32_t h4_cnt = H >> 2u;
    const auto*    x_base = reinterpret_cast<const uint2*>(x_norm_f16);
    const auto*    w_u4   = reinterpret_cast<const uint4*>(router_w_f32 + static_cast<size_t>(e) * H);

    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;

    auto dot4 = [](const uint2& xv, const float4& wv, float acc) -> float {
        _Float16 hx[4];
        __builtin_memcpy(hx, &xv, 8u);
        acc = fmaf(static_cast<float>(hx[0]), wv.x, acc);
        acc = fmaf(static_cast<float>(hx[1]), wv.y, acc);
        acc = fmaf(static_cast<float>(hx[2]), wv.z, acc);
        acc = fmaf(static_cast<float>(hx[3]), wv.w, acc);
        return acc;
    };

    for (uint32_t idx = (wid << 5u) | lane; idx < h4_cnt; idx += 128u) {
        const uint4 raw_w = device::load_u4_nt_dev(w_u4 + idx);
        float4      wv{};
        __builtin_memcpy(&wv, &raw_w, 16u);
        const uint2* xp = x_base + idx;
        a0 = dot4(*xp, wv, a0);
        if (T > 1u) { xp += h4_cnt; a1 = dot4(*xp, wv, a1); }
        if (T > 2u) { xp += h4_cnt; a2 = dot4(*xp, wv, a2); }
        if (T > 3u) { xp += h4_cnt; a3 = dot4(*xp, wv, a3); }
        if (T > 4u) { xp += h4_cnt; a4 = dot4(*xp, wv, a4); }
        if (T > 5u) { xp += h4_cnt; a5 = dot4(*xp, wv, a5); }
        if (T > 6u) { xp += h4_cnt; a6 = dot4(*xp, wv, a6); }
        if (T > 7u) { xp += h4_cnt; a7 = dot4(*xp, wv, a7); }
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        a0 += __shfl_xor(a0, d, 32);
        if (T > 1u) a1 += __shfl_xor(a1, d, 32);
        if (T > 2u) a2 += __shfl_xor(a2, d, 32);
        if (T > 3u) a3 += __shfl_xor(a3, d, 32);
        if (T > 4u) a4 += __shfl_xor(a4, d, 32);
        if (T > 5u) a5 += __shfl_xor(a5, d, 32);
        if (T > 6u) a6 += __shfl_xor(a6, d, 32);
        if (T > 7u) a7 += __shfl_xor(a7, d, 32);
    }
    if (lane == 0u) {
        s_red[wid][0] = a0;
        if (T > 1u) s_red[wid][1] = a1;
        if (T > 2u) s_red[wid][2] = a2;
        if (T > 3u) s_red[wid][3] = a3;
        if (T > 4u) s_red[wid][4] = a4;
        if (T > 5u) s_red[wid][5] = a5;
        if (T > 6u) s_red[wid][6] = a6;
        if (T > 7u) s_red[wid][7] = a7;
    }
    device::lds_barrier();
    if (wid == 0u && lane < T) {
        const float sum = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
        logits_f32[static_cast<size_t>(lane) * E + e] = sum;
    }
}

__launch_bounds__(64)
__global__ void k_moe_router_logits_vec8_t4_2w(
    const _Float16* __restrict__ x_norm_f16,
    const float*    __restrict__ router_w_f32,
    float*          __restrict__ logits_f32,
    uint32_t T,
    uint32_t H,
    uint32_t E) {
    const uint32_t wid    = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t e      = (blockIdx.x << 1u) + wid;
    const uint32_t t_base = blockIdx.y << 2u;
    if (e >= E || t_base >= T) {
        return;
    }

    const uint32_t t_cnt = (T - t_base >= 4u) ? 4u : (T - t_base);
    const uint32_t t0    = t_base;
    const uint32_t t1    = (t_cnt > 1u) ? (t_base + 1u) : t_base;
    const uint32_t t2    = (t_cnt > 2u) ? (t_base + 2u) : t_base;
    const uint32_t t3    = (t_cnt > 3u) ? (t_base + 3u) : t_base;

    const auto* x0 = reinterpret_cast<const uint4*>(x_norm_f16 + static_cast<size_t>(t0) * H);
    const auto* x1 = reinterpret_cast<const uint4*>(x_norm_f16 + static_cast<size_t>(t1) * H);
    const auto* x2 = reinterpret_cast<const uint4*>(x_norm_f16 + static_cast<size_t>(t2) * H);
    const auto* x3 = reinterpret_cast<const uint4*>(x_norm_f16 + static_cast<size_t>(t3) * H);
    const auto* w4 = reinterpret_cast<const float4*>(router_w_f32 + static_cast<size_t>(e) * H);

    const uint32_t h8_cnt = H >> 3u;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;

    auto dot8 = [](const uint4& xv, const float4& wlo, const float4& whi, float acc) -> float {
        _Float16 hx[8];
        __builtin_memcpy(hx, &xv, 16u);
        acc = fmaf(static_cast<float>(hx[0]), wlo.x, acc);
        acc = fmaf(static_cast<float>(hx[1]), wlo.y, acc);
        acc = fmaf(static_cast<float>(hx[2]), wlo.z, acc);
        acc = fmaf(static_cast<float>(hx[3]), wlo.w, acc);
        acc = fmaf(static_cast<float>(hx[4]), whi.x, acc);
        acc = fmaf(static_cast<float>(hx[5]), whi.y, acc);
        acc = fmaf(static_cast<float>(hx[6]), whi.z, acc);
        acc = fmaf(static_cast<float>(hx[7]), whi.w, acc);
        return acc;
    };

    for (uint32_t idx = lane; idx < h8_cnt; idx += 32u) {
        const float4 wlo = w4[idx * 2u + 0u];
        const float4 whi = w4[idx * 2u + 1u];
        a0 = dot8(x0[idx], wlo, whi, a0);
        if (t_cnt > 1u) a1 = dot8(x1[idx], wlo, whi, a1);
        if (t_cnt > 2u) a2 = dot8(x2[idx], wlo, whi, a2);
        if (t_cnt > 3u) a3 = dot8(x3[idx], wlo, whi, a3);
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        a0 += __shfl_xor(a0, d, 32);
        if (t_cnt > 1u) a1 += __shfl_xor(a1, d, 32);
        if (t_cnt > 2u) a2 += __shfl_xor(a2, d, 32);
        if (t_cnt > 3u) a3 += __shfl_xor(a3, d, 32);
    }
    if (lane == 0u) {
        logits_f32[static_cast<size_t>(t0) * E + e] = a0;
        if (t_cnt > 1u) logits_f32[static_cast<size_t>(t1) * E + e] = a1;
        if (t_cnt > 2u) logits_f32[static_cast<size_t>(t2) * E + e] = a2;
        if (t_cnt > 3u) logits_f32[static_cast<size_t>(t3) * E + e] = a3;
    }
}

__launch_bounds__(64)
__global__ void k_moe_router_logits_vec8_t1(
    const _Float16* __restrict__ x_norm_f16,
    const float*    __restrict__ router_w_f32,
    float*          __restrict__ logits_f32,
    uint32_t H,
    uint32_t E) {
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t e    = (blockIdx.x << 1u) + wid;
    if (e >= E) {
        return;
    }
    const auto*    x8     = reinterpret_cast<const uint4*>(x_norm_f16);
    const auto*    w4     = reinterpret_cast<const float4*>(router_w_f32 + static_cast<size_t>(e) * H);
    const uint32_t h8_cnt = H >> 3u;
    float acc = 0.0f;
    for (uint32_t idx = lane; idx < h8_cnt; idx += 32u) {
        const uint4  xv  = x8[idx];
        const float4 wlo = w4[idx * 2u + 0u];
        const float4 whi = w4[idx * 2u + 1u];
        _Float16 hx[8];
        __builtin_memcpy(hx, &xv, 16u);
        acc = fmaf(static_cast<float>(hx[0]), wlo.x, acc);
        acc = fmaf(static_cast<float>(hx[1]), wlo.y, acc);
        acc = fmaf(static_cast<float>(hx[2]), wlo.z, acc);
        acc = fmaf(static_cast<float>(hx[3]), wlo.w, acc);
        acc = fmaf(static_cast<float>(hx[4]), whi.x, acc);
        acc = fmaf(static_cast<float>(hx[5]), whi.y, acc);
        acc = fmaf(static_cast<float>(hx[6]), whi.z, acc);
        acc = fmaf(static_cast<float>(hx[7]), whi.w, acc);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        acc += __shfl_xor(acc, d, 32);
    }
    if (lane == 0u) {
        logits_f32[e] = acc;
    }
}

__launch_bounds__(256)
__global__ void k_moe_router_logits(
    const _Float16* __restrict__ x_norm_f16,
    const float*    __restrict__ router_w_f32,
    float*          __restrict__ logits_f32,
    uint32_t T,
    uint32_t H,
    uint32_t E) {
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t e    = (blockIdx.x << 3u) + wid;
    const uint32_t t    = blockIdx.y;
    if (e >= E || t >= T) {
        return;
    }

    const _Float16* x_row = x_norm_f16 + static_cast<size_t>(t) * H;
    const float*    w_row = router_w_f32 + static_cast<size_t>(e) * H;

    float acc = 0.0f;
    for (uint32_t h = lane; h < H; h += 32u) {
        acc = fmaf(static_cast<float>(x_row[h]), w_row[h], acc);
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        acc += __shfl_xor(acc, d, 32);
    }
    if (lane == 0u) {
        logits_f32[static_cast<size_t>(t) * E + e] = acc;
    }
}

// ---------------------------------------------------------------------------
// 2. Router Top-K Selection (Zero Atomics, Deterministic Lowest-ID Tie-Break)
//    Grid: (T), Block: 256 (8 waves). Supports E <= 1024, K <= 16.
//    - Sigmoid (0): p = sigmoid(logit), select top-K by (p + bias), output unbiased p
//    - Softmax (1): p = softmax(logit), select top-K by (p + bias), output unbiased p
//    - Optional weight normalization: w_k = p_k / (sum_j p_j + 1e-20f), then * weight_scale.
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void k_moe_router_select_topk(
    const float* __restrict__ logits_f32,
    const float* __restrict__ router_bias_f32,
    int32_t*     __restrict__ topk_ids_out,
    float*       __restrict__ topk_weights_out,
    int32_t*     __restrict__ mirror_ids_out,
    uint32_t T,
    uint32_t E,
    uint32_t K,
    uint32_t activation_kind,
    bool normalize_weights,
    float weight_scale) {
    const uint32_t t = blockIdx.x;
    if (t >= T) {
        return;
    }

    __shared__ float   s_prob[kMaxExpertsLds];
    __shared__ float   s_score[kMaxExpertsLds];
    __shared__ float   s_wave_val[8];
    __shared__ int32_t s_wave_id[8];
    __shared__ int32_t s_top_id[kMaxTopKLds];
    __shared__ float   s_top_prob[kMaxTopKLds];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float*   lrow = logits_f32 + static_cast<size_t>(t) * E;

    if (activation_kind == 0u) {
        // Sigmoid activation (Nemotron-H / Cascade-3)
        for (uint32_t e = tid; e < E; e += 256u) {
            const float raw = lrow[e];
            const float lc  = isfinite(raw) ? fminf(fmaxf(raw, -88.0f), 88.0f) : -88.0f;
            const float p   = 1.0f / (1.0f + expf(-lc));
            s_prob[e]       = p;
            const float b   = (router_bias_f32 != nullptr) ? router_bias_f32[e] : 0.0f;
            s_score[e]      = p + b;
        }
    } else {
        // Softmax activation
        float local_max = -INFINITY;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float raw = lrow[e];
            const float v   = isfinite(raw) ? raw : -88.0f;
            local_max       = fmaxf(local_max, v);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor(local_max, d, 32));
        }
        if (lane == 0u) {
            s_wave_val[wid] = local_max;
        }
        device::lds_barrier();
        if (tid == 0u) {
            float m = -INFINITY;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                m = fmaxf(m, s_wave_val[w]);
            }
            s_wave_val[0] = m;
        }
        device::lds_barrier();
        const float max_l = s_wave_val[0];

        float local_sum = 0.0f;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float raw = lrow[e];
            const float v   = isfinite(raw) ? fmaxf(raw - max_l, -88.0f) : -88.0f;
            const float ex  = expf(v);
            s_prob[e]       = ex;
            local_sum      += ex;
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_sum += __shfl_xor(local_sum, d, 32);
        }
        if (lane == 0u) {
            s_wave_val[wid] = local_sum;
        }
        device::lds_barrier();
        if (tid == 0u) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                s += s_wave_val[w];
            }
            s_wave_val[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
        device::lds_barrier();
        const float inv_s = s_wave_val[0];
        for (uint32_t e = tid; e < E; e += 256u) {
            const float p = s_prob[e] * inv_s;
            s_prob[e]     = p;
            const float b = (router_bias_f32 != nullptr) ? router_bias_f32[e] : 0.0f;
            s_score[e]    = p + b;
        }
    }
    device::lds_barrier();

    // Deterministic top-K extraction: strict > wins; on equal score, smaller expert ID wins!
    for (uint32_t k = 0u; k < K; ++k) {
        float   best_v = -INFINITY;
        int32_t best_i = static_cast<int32_t>(E);
        for (uint32_t e = tid; e < E; e += 256u) {
            const float v = s_score[e];
            if (v > best_v || (v == best_v && static_cast<int32_t>(e) < best_i)) {
                best_v = v;
                best_i = static_cast<int32_t>(e);
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float   pv = __shfl_xor(best_v, d, 32);
            const int32_t pi = __shfl_xor(best_i, d, 32);
            if (pv > best_v || (pv == best_v && pi < best_i)) {
                best_v = pv;
                best_i = pi;
            }
        }
        if (lane == 0u) {
            s_wave_val[wid] = best_v;
            s_wave_id[wid]  = best_i;
        }
        device::lds_barrier();
        if (tid == 0u) {
            float   win_v = -INFINITY;
            int32_t win_i = 0;
            bool    has_w = false;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float   wv = s_wave_val[w];
                const int32_t wi = s_wave_id[w];
                if (wi < static_cast<int32_t>(E)) {
                    if (!has_w || wv > win_v || (wv == win_v && wi < win_i)) {
                        win_v = wv;
                        win_i = wi;
                        has_w = true;
                    }
                }
            }
            s_top_id[k]    = win_i;
            s_top_prob[k]  = s_prob[win_i];
            s_score[win_i] = -INFINITY;
        }
        device::lds_barrier();
    }

    if (tid < K) {
        float denom = 0.0f;
        for (uint32_t j = 0u; j < K; ++j) {
            denom += s_top_prob[j];
        }
        float w = s_top_prob[tid];
        if (normalize_weights) {
            w = w / (denom + 1e-20f);
        }
        w *= weight_scale;
        const size_t out_off      = static_cast<size_t>(t) * K + tid;
        topk_ids_out[out_off]     = s_top_id[tid];
        topk_weights_out[out_off] = w;
        if (mirror_ids_out != nullptr) {
            mirror_ids_out[out_off] = s_top_id[tid];
        }
    }
}

// ---------------------------------------------------------------------------
// Shared 256-thread exclusive prefix sum over up to 1024 uint32s in LDS (zero atomics!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t block_exclusive_scan_1024_exact(
    const uint32_t* __restrict__ in_arr,
    uint32_t* __restrict__ out_arr,
    uint32_t E,
    uint32_t s_wave[9],
    uint32_t tid) {
    const uint32_t base = tid << 2u;
    const uint32_t a0   = (base + 0u < E) ? in_arr[base + 0u] : 0u;
    const uint32_t a1   = (base + 1u < E) ? in_arr[base + 1u] : 0u;
    const uint32_t a2   = (base + 2u < E) ? in_arr[base + 2u] : 0u;
    const uint32_t a3   = (base + 3u < E) ? in_arr[base + 3u] : 0u;
    const uint32_t sum4 = a0 + a1 + a2 + a3;

    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;

    uint32_t incl = sum4;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const uint32_t up = __shfl_up(incl, d, 32);
        if (lane >= d) {
            incl += up;
        }
    }
    if (lane == 31u) {
        s_wave[wid] = incl;
    }
    device::lds_barrier();

    if (tid == 0u) {
        uint32_t running = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t v = s_wave[w];
            s_wave[w]        = running;
            running         += v;
        }
        s_wave[8] = running;
    }
    device::lds_barrier();

    const uint32_t prefix = s_wave[wid] + (incl - sum4);
    if (base + 0u < E) out_arr[base + 0u] = prefix;
    if (base + 1u < E) out_arr[base + 1u] = prefix + a0;
    if (base + 2u < E) out_arr[base + 2u] = prefix + a0 + a1;
    if (base + 3u < E) out_arr[base + 3u] = prefix + a0 + a1 + a2;
    device::lds_barrier();
    return s_wave[8];
}

// ---------------------------------------------------------------------------
// 3A-Fused. Single-WG Fused Top-K + Deterministic Expert Bucketing (T <= 16, E <= 256, M <= 256)
//           Phase 1: 1 Wave32 per token does register-only deterministic Top-K (0 barriers!)
//           Phase 2: 2 lds_barrier() total — single-pass packed (cnt<<16)|nt warp scan +
//                    packed 8-hit register scatter (0 second scan for T <= 8, 0 B spill!).
// ---------------------------------------------------------------------------
template <uint32_t kMaxChunks>
__launch_bounds__(256)
__global__ void k_moe_topk_and_bucket_single_wg(
    const float* __restrict__ logits_f32,
    const float* __restrict__ router_bias_f32,
    int32_t*     __restrict__ topk_ids_out,
    float*       __restrict__ topk_weights_out,
    int32_t*     __restrict__ mirror_ids_out,
    uint32_t T,
    uint32_t E,
    uint32_t K,
    uint32_t tile_bm,
    uint32_t activation_kind,
    bool normalize_weights,
    float weight_scale,
    uint32_t* __restrict__ expert_counts,
    uint32_t* __restrict__ expert_offsets,
    uint32_t* __restrict__ sorted_pair_idx,
    uint32_t* __restrict__ pair_to_sorted,
    uint32_t* __restrict__ tile_count_dev,
    uint32_t* __restrict__ tile_expert_id,
    uint32_t* __restrict__ tile_m_start,
    uint32_t* __restrict__ tile_m_count) {
    __shared__ int32_t  s_ids[256];
    __shared__ uint32_t s_wave[8];
    __shared__ float    s_top_prob[8][kMaxTopKLds];
    __shared__ int32_t  s_top_id[8][kMaxTopKLds];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t M    = T * K;

    // Phase 1: Register-only 1-wave-per-token Top-K (ZERO workgroup barriers!)
    for (uint32_t t = wid; t < T; t += 8u) {
        const float* lrow = logits_f32 + static_cast<size_t>(t) * E;
        float r_prob[kMaxChunks];
        float r_score[kMaxChunks];

        if (activation_kind == 0u) {
            #pragma unroll
            for (uint32_t j = 0u; j < kMaxChunks; ++j) {
                const uint32_t e = (j << 5u) | lane;
                if (e < E) {
                    const float raw = lrow[e];
                    const float lc  = isfinite(raw) ? fminf(fmaxf(raw, -88.0f), 88.0f) : -88.0f;
                    const float p   = 1.0f / (1.0f + expf(-lc));
                    const float b   = (router_bias_f32 != nullptr) ? router_bias_f32[e] : 0.0f;
                    r_prob[j]       = p;
                    r_score[j]      = p + b;
                } else {
                    r_prob[j]  = 0.0f;
                    r_score[j] = -INFINITY;
                }
            }
        } else {
            float local_max = -INFINITY;
            #pragma unroll
            for (uint32_t j = 0u; j < kMaxChunks; ++j) {
                const uint32_t e = (j << 5u) | lane;
                if (e < E) {
                    const float raw = lrow[e];
                    const float v   = isfinite(raw) ? raw : -88.0f;
                    r_prob[j]       = v;
                    local_max       = fmaxf(local_max, v);
                } else {
                    r_prob[j] = -INFINITY;
                }
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor(local_max, d, 32));
            }
            float local_sum = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kMaxChunks; ++j) {
                const uint32_t e = (j << 5u) | lane;
                if (e < E) {
                    const float ex = expf(fmaxf(r_prob[j] - local_max, -88.0f));
                    r_prob[j]      = ex;
                    local_sum     += ex;
                } else {
                    r_prob[j] = 0.0f;
                }
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                local_sum += __shfl_xor(local_sum, d, 32);
            }
            const float inv_s = (local_sum > 0.0f) ? (1.0f / local_sum) : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kMaxChunks; ++j) {
                const uint32_t e = (j << 5u) | lane;
                if (e < E) {
                    const float p = r_prob[j] * inv_s;
                    const float b = (router_bias_f32 != nullptr) ? router_bias_f32[e] : 0.0f;
                    r_prob[j]     = p;
                    r_score[j]    = p + b;
                } else {
                    r_prob[j]  = 0.0f;
                    r_score[j] = -INFINITY;
                }
            }
        }

        for (uint32_t k = 0u; k < K; ++k) {
            float   best_v = -INFINITY;
            int32_t best_i = static_cast<int32_t>(E);
            #pragma unroll
            for (uint32_t j = 0u; j < kMaxChunks; ++j) {
                const int32_t ei = static_cast<int32_t>((j << 5u) | lane);
                const float   v  = r_score[j];
                if (ei < static_cast<int32_t>(E) && (v > best_v || (v == best_v && ei < best_i))) {
                    best_v = v;
                    best_i = ei;
                }
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float   pv = __shfl_xor(best_v, d, 32);
                const int32_t pi = __shfl_xor(best_i, d, 32);
                if (pv > best_v || (pv == best_v && pi < best_i)) {
                    best_v = pv;
                    best_i = pi;
                }
            }
            const int32_t win_i = (best_i < static_cast<int32_t>(E)) ? best_i : 0;
            float my_p = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < kMaxChunks; ++j) {
                const int32_t ei = static_cast<int32_t>((j << 5u) | lane);
                if (ei == win_i) {
                    my_p       = r_prob[j];
                    r_score[j] = -INFINITY;
                }
            }
            const float win_p = __shfl(my_p, win_i & 31, 32);
            if (lane == 0u) {
                s_top_id[wid][k]   = win_i;
                s_top_prob[wid][k] = win_p;
            }
        }

        if (lane < K) {
            float denom = 0.0f;
            for (uint32_t j = 0u; j < K; ++j) {
                denom += s_top_prob[wid][j];
            }
            float w = s_top_prob[wid][lane];
            if (normalize_weights) {
                w = w / (denom + 1e-20f);
            }
            w *= weight_scale;
            const uint32_t out_off    = t * K + lane;
            const int32_t  eid        = s_top_id[wid][lane];
            s_ids[out_off]            = eid;
            topk_ids_out[out_off]     = eid;
            topk_weights_out[out_off] = w;
            if (mirror_ids_out != nullptr) {
                mirror_ids_out[out_off] = eid;
            }
        }
    }
    device::lds_barrier();

    // Phase 2: Single-pass count + packed 8-hit capture + fused 1-barrier packed prefix scan!
    uint32_t cnt    = 0u;
    uint32_t nt     = 0u;
    uint32_t hit0   = 0u;
    uint32_t hit1   = 0u;
    uint32_t packed = 0u;
    if (tid < E) {
        const int32_t ei = static_cast<int32_t>(tid);
        #pragma unroll 4
        for (uint32_t p = 0u; p < M; ++p) {
            if (s_ids[p] == ei) {
                if (cnt < 4u) {
                    hit0 |= (p << (cnt << 3u));
                } else if (cnt < 8u) {
                    hit1 |= (p << ((cnt - 4u) << 3u));
                }
                ++cnt;
            }
        }
        nt                 = (cnt > 0u) ? ((cnt + tile_bm - 1u) / tile_bm) : 0u;
        expert_counts[tid] = cnt;
        packed             = (cnt << 16u) | nt;
    }

    uint32_t incl = packed;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const uint32_t up = __shfl_up(incl, d, 32);
        if (lane >= d) {
            incl += up;
        }
    }
    if (lane == 31u) {
        s_wave[wid] = incl;
    }
    device::lds_barrier();

    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            tot += s_wave[w];
        }
        expert_offsets[E] = tot >> 16u;
        tile_count_dev[0] = tot & 0xFFFFu;
    }
    if (tid < E) {
        uint32_t w_pref = 0u;
        for (uint32_t w = 0u; w < wid; ++w) {
            w_pref += s_wave[w];
        }
        const uint32_t ex_packed = w_pref + (incl - packed);
        const uint32_t m0        = ex_packed >> 16u;
        const uint32_t t0        = ex_packed & 0xFFFFu;
        expert_offsets[tid]      = m0;

        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint32_t off      = ti * tile_bm;
            const uint32_t rem      = cnt - off;
            tile_expert_id[t0 + ti] = tid;
            tile_m_start[t0 + ti]   = m0 + off;
            tile_m_count[t0 + ti]   = (rem < tile_bm) ? rem : tile_bm;
        }

        if (cnt > 0u) {
            if (cnt <= 8u) {
                for (uint32_t c = 0u; c < cnt; ++c) {
                    const uint32_t p = (c < 4u)
                        ? ((hit0 >> (c << 3u)) & 0xFFu)
                        : ((hit1 >> ((c - 4u) << 3u)) & 0xFFu);
                    sorted_pair_idx[m0 + c] = p;
                    pair_to_sorted[p]       = m0 + c;
                }
            } else {
                uint32_t      dst = m0;
                const int32_t ei  = static_cast<int32_t>(tid);
                for (uint32_t p = 0u; p < M; ++p) {
                    if (s_ids[p] == ei) {
                        sorted_pair_idx[dst] = p;
                        pair_to_sorted[p]    = dst;
                        ++dst;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3A. Single-WG Zero-Atomic Expert Bucketing (M <= 2048: all decode/verify + medium prefill)
//     Produces exact expert_counts, expert_offsets, sorted_pair_idx (ascending),
//     pair_to_sorted, and dynamic tile schedule (tile_count, expert_id, m_start, m_count).
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void k_moe_bucket_single_wg(
    const int32_t* __restrict__ topk_ids,
    uint32_t M,
    uint32_t E,
    uint32_t tile_bm,
    uint32_t* __restrict__ expert_counts,
    uint32_t* __restrict__ expert_offsets,
    uint32_t* __restrict__ sorted_pair_idx,
    uint32_t* __restrict__ pair_to_sorted,
    uint32_t* __restrict__ tile_count_dev,
    uint32_t* __restrict__ tile_expert_id,
    uint32_t* __restrict__ tile_m_start,
    uint32_t* __restrict__ tile_m_count) {
    __shared__ int32_t  s_ids[kBucketChunk];
    __shared__ uint32_t s_counts[kMaxExpertsLds];
    __shared__ uint32_t s_ntiles[kMaxExpertsLds];
    __shared__ uint32_t s_offsets[kMaxExpertsLds];
    __shared__ uint32_t s_tile_offs[kMaxExpertsLds];
    __shared__ uint32_t s_wave[9];

    const uint32_t tid = threadIdx.x;
    for (uint32_t p = tid; p < M; p += 256u) {
        s_ids[p] = topk_ids[p];
    }
    device::lds_barrier();

    // Per-expert deterministic count (100% broadcast LDS reads, ZERO atomics!)
    for (uint32_t e = tid; e < E; e += 256u) {
        uint32_t cnt = 0u;
        const int32_t ei = static_cast<int32_t>(e);
        for (uint32_t p = 0u; p < M; ++p) {
            cnt += (s_ids[p] == ei) ? 1u : 0u;
        }
        s_counts[e]      = cnt;
        s_ntiles[e]      = (cnt > 0u) ? ((cnt + tile_bm - 1u) / tile_bm) : 0u;
        expert_counts[e] = cnt;
    }
    device::lds_barrier();

    const uint32_t total_m     = block_exclusive_scan_1024_exact(s_counts, s_offsets, E, s_wave, tid);
    const uint32_t total_tiles = block_exclusive_scan_1024_exact(s_ntiles, s_tile_offs, E, s_wave, tid);

    if (tid == 0u) {
        expert_offsets[E] = total_m;
        tile_count_dev[0] = total_tiles;
    }
    for (uint32_t e = tid; e < E; e += 256u) {
        const uint32_t cnt = s_counts[e];
        const uint32_t m0  = s_offsets[e];
        const uint32_t t0  = s_tile_offs[e];
        const uint32_t nt  = s_ntiles[e];
        expert_offsets[e]  = m0;

        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint32_t off      = ti * tile_bm;
            const uint32_t rem      = cnt - off;
            tile_expert_id[t0 + ti] = e;
            tile_m_start[t0 + ti]   = m0 + off;
            tile_m_count[t0 + ti]   = (rem < tile_bm) ? rem : tile_bm;
        }

        if (cnt > 0u) {
            uint32_t      dst = m0;
            const int32_t ei  = static_cast<int32_t>(e);
            for (uint32_t p = 0u; p < M; ++p) {
                if (s_ids[p] == ei) {
                    sorted_pair_idx[dst] = p;
                    pair_to_sorted[p]    = dst;
                    ++dst;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3B. Multi-Block Zero-Atomic Expert Bucketing (M > 2048: large prefill slabs)
//     3 tiny kernels, zero atomics, identical ascending pair_idx output!
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void k_moe_bucket_block_count(
    const int32_t* __restrict__ topk_ids,
    uint32_t M,
    uint32_t E,
    uint32_t* __restrict__ block_hist) {
    __shared__ int32_t s_ids[kBucketChunk];

    const uint32_t b     = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t p_lo  = b * kBucketChunk;
    const uint32_t p_hi  = (p_lo + kBucketChunk < M) ? (p_lo + kBucketChunk) : M;
    const uint32_t chunk = p_hi - p_lo;

    for (uint32_t i = tid; i < chunk; i += 256u) {
        s_ids[i] = topk_ids[p_lo + i];
    }
    device::lds_barrier();

    for (uint32_t e = tid; e < E; e += 256u) {
        uint32_t      cnt = 0u;
        const int32_t ei  = static_cast<int32_t>(e);
        for (uint32_t i = 0u; i < chunk; ++i) {
            cnt += (s_ids[i] == ei) ? 1u : 0u;
        }
        block_hist[static_cast<size_t>(b) * E + e] = cnt;
    }
}

__launch_bounds__(256)
__global__ void k_moe_bucket_scan_blocks(
    uint32_t* __restrict__ block_hist,
    uint32_t n_blocks,
    uint32_t E,
    uint32_t tile_bm,
    uint32_t* __restrict__ expert_counts,
    uint32_t* __restrict__ expert_offsets,
    uint32_t* __restrict__ tile_count_dev,
    uint32_t* __restrict__ tile_expert_id,
    uint32_t* __restrict__ tile_m_start,
    uint32_t* __restrict__ tile_m_count) {
    __shared__ uint32_t s_counts[kMaxExpertsLds];
    __shared__ uint32_t s_ntiles[kMaxExpertsLds];
    __shared__ uint32_t s_offsets[kMaxExpertsLds];
    __shared__ uint32_t s_tile_offs[kMaxExpertsLds];
    __shared__ uint32_t s_wave[9];

    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < E; e += 256u) {
        uint32_t run = 0u;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const size_t   idx = static_cast<size_t>(b) * E + e;
            const uint32_t c   = block_hist[idx];
            block_hist[idx]    = run;
            run               += c;
        }
        s_counts[e]      = run;
        s_ntiles[e]      = (run > 0u) ? ((run + tile_bm - 1u) / tile_bm) : 0u;
        expert_counts[e] = run;
    }
    device::lds_barrier();

    const uint32_t total_m     = block_exclusive_scan_1024_exact(s_counts, s_offsets, E, s_wave, tid);
    const uint32_t total_tiles = block_exclusive_scan_1024_exact(s_ntiles, s_tile_offs, E, s_wave, tid);

    if (tid == 0u) {
        expert_offsets[E] = total_m;
        tile_count_dev[0] = total_tiles;
    }
    for (uint32_t e = tid; e < E; e += 256u) {
        const uint32_t cnt = s_counts[e];
        const uint32_t m0  = s_offsets[e];
        const uint32_t t0  = s_tile_offs[e];
        const uint32_t nt  = s_ntiles[e];
        expert_offsets[e]  = m0;

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            block_hist[static_cast<size_t>(b) * E + e] += m0;
        }
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint32_t off      = ti * tile_bm;
            const uint32_t rem      = cnt - off;
            tile_expert_id[t0 + ti] = e;
            tile_m_start[t0 + ti]   = m0 + off;
            tile_m_count[t0 + ti]   = (rem < tile_bm) ? rem : tile_bm;
        }
    }
}

__launch_bounds__(256)
__global__ void k_moe_bucket_block_scatter(
    const int32_t*  __restrict__ topk_ids,
    const uint32_t* __restrict__ block_hist,
    uint32_t M,
    uint32_t E,
    uint32_t* __restrict__ sorted_pair_idx,
    uint32_t* __restrict__ pair_to_sorted) {
    __shared__ int32_t s_ids[kBucketChunk];

    const uint32_t b     = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t p_lo  = b * kBucketChunk;
    const uint32_t p_hi  = (p_lo + kBucketChunk < M) ? (p_lo + kBucketChunk) : M;
    const uint32_t chunk = p_hi - p_lo;

    for (uint32_t i = tid; i < chunk; i += 256u) {
        s_ids[i] = topk_ids[p_lo + i];
    }
    device::lds_barrier();

    for (uint32_t e = tid; e < E; e += 256u) {
        uint32_t      dst = block_hist[static_cast<size_t>(b) * E + e];
        const int32_t ei  = static_cast<int32_t>(e);
        for (uint32_t i = 0u; i < chunk; ++i) {
            if (s_ids[i] == ei) {
                const uint32_t p     = p_lo + i;
                sorted_pair_idx[dst] = p;
                pair_to_sorted[p]    = dst;
                ++dst;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Expert-Contiguous Activation Gather & FP8 Quantizers
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void k_moe_gather_f16(
    const uint16_t* __restrict__ x_norm_f16,
    const uint32_t* __restrict__ sorted_pair_idx,
    uint16_t*       __restrict__ x_sorted_f16,
    uint32_t M,
    uint32_t top_k,
    uint32_t H) {
    const uint32_t s = blockIdx.x;
    if (s >= M) {
        return;
    }
    const uint32_t  t   = sorted_pair_idx[s] / top_k;
    const uint16_t* src = x_norm_f16 + static_cast<size_t>(t) * H;
    uint16_t*       dst = x_sorted_f16 + static_cast<size_t>(s) * H;

    if (((H & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        const uint32_t h8   = H >> 3u;
        const auto*    s_u4 = reinterpret_cast<const uint4*>(src);
        auto*          d_u4 = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = threadIdx.x; i < h8; i += 256u) {
            d_u4[i] = s_u4[i];
        }
    } else {
        for (uint32_t h = threadIdx.x; h < H; h += 256u) {
            dst[h] = src[h];
        }
    }
}

__launch_bounds__(256)
__global__ void k_moe_gather_or_quantize_fp8(
    const _Float16* __restrict__ src_f16,
    const uint32_t* __restrict__ sorted_pair_idx, // nullptr => direct row s (inter_f16 -> inter_fp8)
    uint8_t*        __restrict__ dst_fp8,
    float*          __restrict__ sx_out,
    uint32_t M,
    uint32_t top_k,
    uint32_t K,
    uint32_t K_pad32) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    const uint32_t s = blockIdx.x;
    if (s >= M) {
        return;
    }
    const uint32_t  src_row = (sorted_pair_idx != nullptr) ? (sorted_pair_idx[s] / top_k) : s;
    const _Float16* src     = src_f16 + static_cast<size_t>(src_row) * K;
    uint8_t*        dst     = dst_fp8 + static_cast<size_t>(s) * K_pad32;
    const uint32_t  tid     = threadIdx.x;

    float amax = 0.0f;
    for (uint32_t k = tid; k < K; k += 256u) {
        amax = fmaxf(amax, fabsf(static_cast<float>(src[k])));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, d, 32));
    }
    __shared__ float s_max[8];
    if ((tid & 31u) == 0u) {
        s_max[tid >> 5u] = amax;
    }
    device::lds_barrier();
    if (tid == 0u) {
        float m = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            m = fmaxf(m, s_max[w]);
        }
        s_max[0]  = m;
        sx_out[s] = (m > 1e-30f) ? (m * (1.0f / 240.0f)) : 0.0f;
    }
    device::lds_barrier();

    const float    m     = s_max[0];
    const float    inv_s = (m > 1e-30f) ? (240.0f / m) : 0.0f;
    const uint32_t k4    = K_pad32 >> 2u;
    auto*          dst4  = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t i = tid; i < k4; i += 256u) {
        const uint32_t k0 = i << 2u;
        const float    v0 = (k0 + 0u < K) ? (static_cast<float>(src[k0 + 0u]) * inv_s) : 0.0f;
        const float    v1 = (k0 + 1u < K) ? (static_cast<float>(src[k0 + 1u]) * inv_s) : 0.0f;
        const float    v2 = (k0 + 2u < K) ? (static_cast<float>(src[k0 + 2u]) * inv_s) : 0.0f;
        const float    v3 = (k0 + 3u < K) ? (static_cast<float>(src[k0 + 3u]) * inv_s) : 0.0f;
        uint32_t       p  = device::cvt_pk_fp8_f32_gfx12<false>(v0, v1, 0u);
        p                 = device::cvt_pk_fp8_f32_gfx12<true>(v2, v3, p);
        dst4[i]           = p;
    }
#else
    (void)src_f16;
    (void)sorted_pair_idx;
    (void)dst_fp8;
    (void)sx_out;
    (void)M;
    (void)top_k;
    (void)K;
    (void)K_pad32;
#endif
}

// ---------------------------------------------------------------------------
// 5. Deterministic Fixed-Order Weighted Scatter-Reduce (ZERO atomicAdd!)
//    Each thread owns (t, h) exclusively and accumulates k = 0..top_k-1 in fixed order.
//    When pair_to_sorted == nullptr (T == 1 fast path), uses s_k = t * top_k + k directly!
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void k_moe_scatter_weighted_reduce(
    const float*    __restrict__ down_sorted_f32,
    const uint32_t* __restrict__ pair_to_sorted,
    const float*    __restrict__ topk_weights,
    float*          __restrict__ out_partial_f32,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    bool accumulate_out) {
    const uint32_t h = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= H || t >= T) {
        return;
    }

    const size_t out_idx = static_cast<size_t>(t) * H + h;
    float        acc     = accumulate_out ? out_partial_f32[out_idx] : 0.0f;
    const size_t p_base  = static_cast<size_t>(t) * top_k;

    for (uint32_t k = 0u; k < top_k; ++k) {
        const size_t   p = p_base + k;
        const uint32_t s = (pair_to_sorted != nullptr) ? pair_to_sorted[p] : static_cast<uint32_t>(p);
        const float    w = topk_weights[p];
        acc              = fmaf(w, down_sorted_f32[static_cast<size_t>(s) * H + h], acc);
    }
    out_partial_f32[out_idx] = acc;
}

template <uint32_t kThreads>
__launch_bounds__(kThreads)
__global__ void k_moe_scatter_weighted_reduce_peer_f16(
    const float*               __restrict__ down_sorted_f32,
    const uint32_t*            __restrict__ pair_to_sorted,
    const float*               __restrict__ topk_weights,
    float*                     __restrict__ out_partial_f32,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    bool accumulate_out,
    uint16_t*                  __restrict__ peer_dst_f16,
    uint32_t*                  __restrict__ local_done_counter,
    uint64_t*                  __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    const uint32_t h       = blockIdx.x * kThreads + threadIdx.x;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_h0 = blockIdx.x * kThreads + (threadIdx.x & ~31u);
    const bool     full_vec =
        (wave_h0 + 32u <= H) &&
        ((H & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(peer_dst_f16) & 15u) == 0u);
    if (h < H) {
        for (uint32_t t = blockIdx.y; t < T; t += gridDim.y) {
            const size_t out_idx = static_cast<size_t>(t) * H + h;
            float        acc     = accumulate_out ? out_partial_f32[out_idx] : 0.0f;
            const size_t p_base  = static_cast<size_t>(t) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const size_t   p = p_base + k;
                const uint32_t s = (pair_to_sorted != nullptr) ? pair_to_sorted[p] : static_cast<uint32_t>(p);
                const float    w = topk_weights[p];
                acc              = fmaf(w, down_sorted_f32[static_cast<size_t>(s) * H + h], acc);
            }
            out_partial_f32[out_idx] = acc;
            const uint16_t h16       = device::f32_to_u16_f16(acc);
            if (full_vec) {
                const uint32_t u0 = static_cast<uint32_t>(h16);
                const uint32_t p0 = u0 | (__shfl_down(u0, 1) << 16u);
                const uint32_t p1 = __shfl_down(p0, 2);
                const uint32_t p2 = __shfl_down(p0, 4);
                const uint32_t p3 = __shfl_down(p0, 6);
                if ((lane & 7u) == 0u) {
                    *reinterpret_cast<uint4*>(peer_dst_f16 + out_idx) = make_uint4(p0, p1, p2, p3);
                }
            } else {
                peer_dst_f16[out_idx] = h16;
            }
        }
    }
    if (peer_signal_dev != nullptr && local_done_counter != nullptr && step_params_dev != nullptr) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint32_t total_wgs = gridDim.x * gridDim.y;
            const uint32_t done = __hip_atomic_fetch_add(
                local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (done == total_wgs) {
                __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
                __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. In-Place ReLU² Activation on FP16 (Shared Expert: ffn_up_shexp -> ReLU²)
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void k_relu2_inplace_f16(uint16_t* __restrict__ data_f16, uint64_t count) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    if (idx < count) {
        const float v = device::u16_f16_to_f32(data_f16[idx]);
        const float r = (v > 0.0f) ? (v * v) : 0.0f;
        data_f16[idx] = device::f32_to_u16_f16(r);
    }
}

__launch_bounds__(256)
__global__ void k_relu2_inplace_f16_vec8(uint4* __restrict__ data_u4, uint64_t count8) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    if (idx < count8) {
        const uint4 raw = data_u4[idx];
        uint16_t    h[8];
        __builtin_memcpy(h, &raw, 16u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = device::u16_f16_to_f32(h[i]);
            const float r = (v > 0.0f) ? (v * v) : 0.0f;
            h[i]          = device::f32_to_u16_f16(r);
        }
        uint4 out{};
        __builtin_memcpy(&out, h, 16u);
        data_u4[idx] = out;
    }
}

__launch_bounds__(32)
__global__ void k_moe_module_preload_nop() {}

} // namespace

core::Status hip_launch_moe_router_topk(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    const float* router_w_f32,
    const float* router_bias_f32,
    uint32_t T,
    uint32_t H,
    uint32_t E,
    uint32_t K,
    uint32_t activation_kind,
    bool normalize_weights,
    float weight_scale,
    float* logits_scratch_f32,
    int32_t* topk_ids_out,
    float* topk_weights_out,
    int32_t* mirror_ids_out) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const bool vec8_ok =
        ((H & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_norm_f16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(router_w_f32) & 15u) == 0u);
    if (vec8_ok && T == 1u) {
        const uint32_t grid_e = (E + 1u) >> 1u;
        hipLaunchKernelGGL(
            k_moe_router_logits_vec8_t1,
            dim3(grid_e, 1u),
            dim3(64u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_norm_f16),
            router_w_f32,
            logits_scratch_f32,
            H, E);
        if (auto st = check_moe_hip("k_moe_router_logits_vec8_t1"); !st.ok()) {
            return st;
        }
    } else if (vec8_ok && T >= 2u && T <= 8u) {
        hipLaunchKernelGGL(
            k_moe_router_logits_vec4_t8_4w,
            dim3(E, 1u),
            dim3(128u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_norm_f16),
            router_w_f32,
            logits_scratch_f32,
            T, H, E);
        if (auto st = check_moe_hip("k_moe_router_logits_vec4_t8_4w"); !st.ok()) {
            return st;
        }
    } else if (vec8_ok && T <= 16u) {
        const uint32_t grid_e = (E + 1u) >> 1u;
        const uint32_t grid_t = (T + 3u) >> 2u;
        hipLaunchKernelGGL(
            k_moe_router_logits_vec8_t4_2w,
            dim3(grid_e, grid_t),
            dim3(64u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_norm_f16),
            router_w_f32,
            logits_scratch_f32,
            T, H, E);
        if (auto st = check_moe_hip("k_moe_router_logits_vec8_t4_2w"); !st.ok()) {
            return st;
        }
    } else if (vec8_ok) {
        const uint32_t grid_e = (E + 7u) >> 3u;
        const uint32_t grid_t = (T + 3u) >> 2u;
        hipLaunchKernelGGL(
            k_moe_router_logits_vec8_t4,
            dim3(grid_e, grid_t),
            dim3(kMoeAuxThreads),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_norm_f16),
            router_w_f32,
            logits_scratch_f32,
            T, H, E);
        if (auto st = check_moe_hip("k_moe_router_logits_vec8_t4"); !st.ok()) {
            return st;
        }
    } else {
        const uint32_t grid_e = (E + 7u) / 8u;
        hipLaunchKernelGGL(
            k_moe_router_logits,
            dim3(grid_e, T),
            dim3(kMoeAuxThreads),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_norm_f16),
            router_w_f32,
            logits_scratch_f32,
            T, H, E);
        if (auto st = check_moe_hip("k_moe_router_logits"); !st.ok()) {
            return st;
        }
    }
    hipLaunchKernelGGL(
        k_moe_router_select_topk,
        dim3(T),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        logits_scratch_f32,
        router_bias_f32,
        topk_ids_out,
        topk_weights_out,
        mirror_ids_out,
        T, E, K, activation_kind, normalize_weights, weight_scale);
    return check_moe_hip("k_moe_router_select_topk");
}

core::Status hip_launch_moe_router_topk_and_bucket(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    const float* router_w_f32,
    const float* router_bias_f32,
    uint32_t T,
    uint32_t H,
    uint32_t E,
    uint32_t K,
    uint32_t tile_bm,
    uint32_t activation_kind,
    bool normalize_weights,
    float weight_scale,
    float* logits_scratch_f32,
    int32_t* topk_ids_out,
    float* topk_weights_out,
    int32_t* mirror_ids_out,
    uint32_t* expert_counts_dev,
    uint32_t* expert_offsets_dev,
    uint32_t* sorted_pair_idx_dev,
    uint32_t* pair_to_sorted_dev,
    uint32_t* tile_count_dev,
    uint32_t* tile_expert_id_dev,
    uint32_t* tile_m_start_dev,
    uint32_t* tile_m_count_dev) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const bool vec8_ok =
        ((H & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_norm_f16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(router_w_f32) & 15u) == 0u);
    if (vec8_ok && T == 1u) {
        const uint32_t grid_e = (E + 1u) >> 1u;
        hipLaunchKernelGGL(
            k_moe_router_logits_vec8_t1,
            dim3(grid_e, 1u),
            dim3(64u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_norm_f16),
            router_w_f32,
            logits_scratch_f32,
            H, E);
        if (auto st = check_moe_hip("k_moe_router_logits_vec8_t1"); !st.ok()) {
            return st;
        }
    } else if (vec8_ok && T <= 8u) {
        hipLaunchKernelGGL(
            k_moe_router_logits_vec4_t8_4w,
            dim3(E, 1u),
            dim3(128u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_norm_f16),
            router_w_f32,
            logits_scratch_f32,
            T, H, E);
        if (auto st = check_moe_hip("k_moe_router_logits_vec4_t8_4w"); !st.ok()) {
            return st;
        }
    } else if (vec8_ok) {
        const uint32_t grid_e = (E + 1u) >> 1u;
        const uint32_t grid_t = (T + 3u) >> 2u;
        hipLaunchKernelGGL(
            k_moe_router_logits_vec8_t4_2w,
            dim3(grid_e, grid_t),
            dim3(64u),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_norm_f16),
            router_w_f32,
            logits_scratch_f32,
            T, H, E);
        if (auto st = check_moe_hip("k_moe_router_logits_vec8_t4_2w"); !st.ok()) {
            return st;
        }
    } else {
        const uint32_t grid_e = (E + 7u) / 8u;
        hipLaunchKernelGGL(
            k_moe_router_logits,
            dim3(grid_e, T),
            dim3(kMoeAuxThreads),
            0,
            stream.native_handle(),
            static_cast<const _Float16*>(x_norm_f16),
            router_w_f32,
            logits_scratch_f32,
            T, H, E);
        if (auto st = check_moe_hip("k_moe_router_logits"); !st.ok()) {
            return st;
        }
    }
    if (E <= 128u) {
        hipLaunchKernelGGL(
            (k_moe_topk_and_bucket_single_wg<4u>),
            dim3(1u),
            dim3(kMoeAuxThreads),
            0,
            stream.native_handle(),
            logits_scratch_f32,
            router_bias_f32,
            topk_ids_out,
            topk_weights_out,
            mirror_ids_out,
            T, E, K, tile_bm, activation_kind, normalize_weights, weight_scale,
            expert_counts_dev, expert_offsets_dev, sorted_pair_idx_dev, pair_to_sorted_dev,
            tile_count_dev, tile_expert_id_dev, tile_m_start_dev, tile_m_count_dev);
        return check_moe_hip("k_moe_topk_and_bucket_single_wg_4");
    }
    hipLaunchKernelGGL(
        (k_moe_topk_and_bucket_single_wg<8u>),
        dim3(1u),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        logits_scratch_f32,
        router_bias_f32,
        topk_ids_out,
        topk_weights_out,
        mirror_ids_out,
        T, E, K, tile_bm, activation_kind, normalize_weights, weight_scale,
        expert_counts_dev, expert_offsets_dev, sorted_pair_idx_dev, pair_to_sorted_dev,
        tile_count_dev, tile_expert_id_dev, tile_m_start_dev, tile_m_count_dev);
    return check_moe_hip("k_moe_topk_and_bucket_single_wg_8");
}

core::Status hip_launch_moe_bucket_tokens(
    const runtime::HipStream& stream,
    const int32_t* topk_ids_dev,
    uint32_t M,
    uint32_t E,
    uint32_t tile_bm,
    uint32_t n_bucket_blocks,
    uint32_t* block_hist_dev,
    uint32_t* expert_counts_dev,
    uint32_t* expert_offsets_dev,
    uint32_t* sorted_pair_idx_dev,
    uint32_t* pair_to_sorted_dev,
    uint32_t* tile_count_dev,
    uint32_t* tile_expert_id_dev,
    uint32_t* tile_m_start_dev,
    uint32_t* tile_m_count_dev) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    if (M <= kBucketChunk) {
        hipLaunchKernelGGL(
            k_moe_bucket_single_wg,
            dim3(1u),
            dim3(kMoeAuxThreads),
            0,
            stream.native_handle(),
            topk_ids_dev, M, E, tile_bm,
            expert_counts_dev, expert_offsets_dev, sorted_pair_idx_dev, pair_to_sorted_dev,
            tile_count_dev, tile_expert_id_dev, tile_m_start_dev, tile_m_count_dev);
        return check_moe_hip("k_moe_bucket_single_wg");
    }

    hipLaunchKernelGGL(
        k_moe_bucket_block_count,
        dim3(n_bucket_blocks),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        topk_ids_dev, M, E, block_hist_dev);
    if (auto st = check_moe_hip("k_moe_bucket_block_count"); !st.ok()) {
        return st;
    }

    hipLaunchKernelGGL(
        k_moe_bucket_scan_blocks,
        dim3(1u),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        block_hist_dev, n_bucket_blocks, E, tile_bm,
        expert_counts_dev, expert_offsets_dev, tile_count_dev,
        tile_expert_id_dev, tile_m_start_dev, tile_m_count_dev);
    if (auto st = check_moe_hip("k_moe_bucket_scan_blocks"); !st.ok()) {
        return st;
    }

    hipLaunchKernelGGL(
        k_moe_bucket_block_scatter,
        dim3(n_bucket_blocks),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        topk_ids_dev, block_hist_dev, M, E, sorted_pair_idx_dev, pair_to_sorted_dev);
    return check_moe_hip("k_moe_bucket_block_scatter");
}

core::Status hip_launch_moe_gather_f16(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    const uint32_t* sorted_pair_idx_dev,
    void* x_sorted_f16,
    uint32_t M,
    uint32_t top_k,
    uint32_t H) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_moe_gather_f16,
        dim3(M),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        static_cast<const uint16_t*>(x_norm_f16),
        sorted_pair_idx_dev,
        static_cast<uint16_t*>(x_sorted_f16),
        M, top_k, H);
    return check_moe_hip("k_moe_gather_f16");
}

core::Status hip_launch_moe_gather_quantize_fp8(
    const runtime::HipStream& stream,
    const void* x_norm_f16,
    const uint32_t* sorted_pair_idx_dev,
    uint8_t* x_sorted_fp8,
    float* sx_sorted_f32,
    uint32_t M,
    uint32_t top_k,
    uint32_t H,
    uint32_t H_pad32) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_moe_gather_or_quantize_fp8,
        dim3(M),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        static_cast<const _Float16*>(x_norm_f16),
        sorted_pair_idx_dev,
        x_sorted_fp8,
        sx_sorted_f32,
        M, top_k, H, H_pad32);
    return check_moe_hip("k_moe_gather_quantize_fp8");
}

core::Status hip_launch_moe_quantize_f16_to_fp8(
    const runtime::HipStream& stream,
    const void* src_f16,
    uint8_t* dst_fp8,
    float* sx_out_f32,
    uint32_t M,
    uint32_t K,
    uint32_t K_pad32) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_moe_gather_or_quantize_fp8,
        dim3(M),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        static_cast<const _Float16*>(src_f16),
        static_cast<const uint32_t*>(nullptr),
        dst_fp8,
        sx_out_f32,
        M, 1u, K, K_pad32);
    return check_moe_hip("k_moe_quantize_f16_to_fp8");
}

core::Status hip_launch_moe_scatter_weighted_reduce(
    const runtime::HipStream& stream,
    const float* down_sorted_f32,
    const uint32_t* pair_to_sorted_dev,
    const float* topk_weights_dev,
    float* out_partial_f32,
    uint32_t T,
    uint32_t top_k,
    uint32_t H,
    bool accumulate_out,
    const GemmPeerPushF16* peer_push_f16) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t grid_h = (H + kMoeAuxThreads - 1u) / kMoeAuxThreads;
    if (peer_push_f16 != nullptr && peer_push_f16->peer_dst_f16 != nullptr) {
        // Keep T <= 16 on 1D grid (grid_h WGs looping over t=0..T-1) so only grid_h (~11) WGs
        // execute __threadfence_system() + atomic completion vs grid_h*T (~168) BAR1 fence stalls,
        // while still emitting coalesced 128-bit uint4 BAR1 peer writes!
        const uint32_t grid_t = (T <= 16u) ? 1u : T;
        hipLaunchKernelGGL(
            (k_moe_scatter_weighted_reduce_peer_f16<kMoeAuxThreads>),
            dim3(grid_h, grid_t),
            dim3(kMoeAuxThreads),
            0,
            stream.native_handle(),
            down_sorted_f32,
            pair_to_sorted_dev,
            topk_weights_dev,
            out_partial_f32,
            T, top_k, H, accumulate_out,
            static_cast<uint16_t*>(peer_push_f16->peer_dst_f16),
            peer_push_f16->local_done_counter,
            peer_push_f16->peer_signal_dev,
            peer_push_f16->step_params_dev,
            peer_push_f16->phase_id);
        return check_moe_hip("k_moe_scatter_weighted_reduce_peer_f16");
    }
    hipLaunchKernelGGL(
        k_moe_scatter_weighted_reduce,
        dim3(grid_h, T),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        down_sorted_f32,
        pair_to_sorted_dev,
        topk_weights_dev,
        out_partial_f32,
        T, top_k, H, accumulate_out);
    return check_moe_hip("k_moe_scatter_weighted_reduce");
}

core::Status hip_launch_relu2_inplace_f16(
    const runtime::HipStream& stream,
    void* data_f16,
    uint64_t count) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    if (count == 0ull) {
        return core::Status::Ok();
    }
    if (((count & 7ull) == 0ull) && ((reinterpret_cast<uintptr_t>(data_f16) & 15u) == 0u)) {
        const uint64_t count8 = count >> 3u;
        const uint32_t grid8  = static_cast<uint32_t>((count8 + kMoeAuxThreads - 1ull) / kMoeAuxThreads);
        hipLaunchKernelGGL(
            k_relu2_inplace_f16_vec8,
            dim3(grid8),
            dim3(kMoeAuxThreads),
            0,
            stream.native_handle(),
            static_cast<uint4*>(data_f16),
            count8);
        return check_moe_hip("k_relu2_inplace_f16_vec8");
    }
    const uint32_t grid = static_cast<uint32_t>((count + kMoeAuxThreads - 1ull) / kMoeAuxThreads);
    hipLaunchKernelGGL(
        k_relu2_inplace_f16,
        dim3(grid),
        dim3(kMoeAuxThreads),
        0,
        stream.native_handle(),
        static_cast<uint16_t*>(data_f16),
        count);
    return check_moe_hip("k_relu2_inplace_f16");
}

core::Status hip_preload_moe_kernels_module(const runtime::HipStream& stream) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_moe_module_preload_nop,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle());
    return check_moe_hip("k_moe_module_preload_nop");
}

} // namespace valinor::engine::kernels::detail
