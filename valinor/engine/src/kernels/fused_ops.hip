#include "fused_ops_internal.hpp"
#include "kv_device_helpers.cuh"
#include "valinor/engine/kernels/gemm.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif

#if defined(__HIP_DEVICE_COMPILE__)
extern "C" __device__ float __ocml_native_exp2_f32(float);
#endif

namespace valinor::engine::kernels::detail {

namespace {

using namespace valinor::engine::kernels::device;

constexpr uint32_t kMTurnThreads    = 256u;
constexpr uint32_t kMTurnWaves      = kMTurnThreads / 32u;
constexpr uint32_t kMTurnRegThreads = 512u;
constexpr uint32_t kMTurnRegWaves   = kMTurnRegThreads / 32u;
constexpr uint32_t kMTurnRegMaxH    = 8192u;

__device__ __forceinline__ void mturn_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void qkv_wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float qkv_fast_exp2f(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __ocml_native_exp2_f32(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float block512_sum_once(float val, float* s_wave) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float    wsum    = wave32_sum(val);
    if (lane == 0u) {
        s_wave[wave_id] = wsum;
    }
    mturn_lds_barrier();
    float total = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kMTurnRegWaves; ++w) {
        total += s_wave[w];
    }
    return total;
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__GFX12__)
__device__ __forceinline__ float block512_max_once(float val, float* s_wave) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float    wmax    = wave32_max(val);
    if (lane == 0u) {
        s_wave[wave_id] = wmax;
    }
    mturn_lds_barrier();
    float m = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kMTurnRegWaves; ++w) {
        m = fmaxf(m, s_wave[w]);
    }
    return m;
}

__device__ __forceinline__ uint32_t pack_f32x4_to_fp8x4_gfx12(
    float a, float b, float c, float d, float inv_s) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    uint32_t p = 0u;
    p = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(a * inv_s, b * inv_s, static_cast<int>(p), false));
    p = static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(c * inv_s, d * inv_s, static_cast<int>(p), true));
    return p;
#else
    (void)a; (void)b; (void)c; (void)d; (void)inv_s;
    return 0u;
#endif
}
#endif

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__GFX12__)
constexpr bool kMTurnSkipFp8OnTarget = true;
#else
constexpr bool kMTurnSkipFp8OnTarget = false;
#endif

__device__ __forceinline__ float block256_sum_deterministic(float val, float* s_wave) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float    wsum    = wave32_sum(val);
    if (lane == 0u) {
        s_wave[wave_id] = wsum;
    }
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (uint32_t w = 0; w < kMTurnWaves; ++w) {
        total += s_wave[w];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float read_delta_elem(
    const float* __restrict__ delta_f32,
    const uint16_t* __restrict__ delta_local_f16,
    const float* __restrict__ delta_peer_f32,
    const uint16_t* __restrict__ delta_peer_f16,
    size_t idx,
    bool peer_first) {
    if (delta_local_f16 != nullptr) {
        const float a16 = kv_u16_f16_to_f32(delta_local_f16[idx]);
        if (delta_peer_f16 != nullptr) {
            const float b16 = kv_u16_f16_to_f32(delta_peer_f16[idx]);
            return peer_first ? (b16 + a16) : (a16 + b16);
        }
        return a16;
    }
    const float a = delta_f32[idx];
    if (delta_peer_f16 != nullptr) {
        // Round local partial to FP16 identically to peer so Rank 0 (r0 + r1) and Rank 1 (r0 + r1)
        // produce bit-identical post-AllReduce residuals across all layers (M6).
        const float a16 = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a));
        const float b16 = kv_u16_f16_to_f32(delta_peer_f16[idx]);
        return peer_first ? (b16 + a16) : (a16 + b16);
    }
    if (delta_peer_f32 == nullptr) {
        return a;
    }
    const float b = delta_peer_f32[idx];
    return peer_first ? (b + a) : (a + b);
}

__device__ __forceinline__ float4 read_delta_f4(
    const float4* __restrict__ delta_f4,
    const uint2* __restrict__ delta_local_u2,
    const float4* __restrict__ delta_peer_f4,
    const uint2* __restrict__ delta_peer_u2,
    size_t idx4,
    bool peer_first) {
    if (delta_local_u2 != nullptr) {
        const uint2 la = delta_local_u2[idx4];
        const float ax = kv_u16_f16_to_f32(static_cast<uint16_t>(la.x & 0xFFFFu));
        const float ay = kv_u16_f16_to_f32(static_cast<uint16_t>(la.x >> 16u));
        const float az = kv_u16_f16_to_f32(static_cast<uint16_t>(la.y & 0xFFFFu));
        const float aw = kv_u16_f16_to_f32(static_cast<uint16_t>(la.y >> 16u));
        if (delta_peer_u2 != nullptr) {
            const uint2 p  = delta_peer_u2[idx4];
            const float bx = kv_u16_f16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu));
            const float by = kv_u16_f16_to_f32(static_cast<uint16_t>(p.x >> 16u));
            const float bz = kv_u16_f16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu));
            const float bw = kv_u16_f16_to_f32(static_cast<uint16_t>(p.y >> 16u));
            if (peer_first) {
                return make_float4(bx + ax, by + ay, bz + az, bw + aw);
            }
            return make_float4(ax + bx, ay + by, az + bz, aw + bw);
        }
        return make_float4(ax, ay, az, aw);
    }
    const float4 a = delta_f4[idx4];
    if (delta_peer_u2 != nullptr) {
        const float ax = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a.x));
        const float ay = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a.y));
        const float az = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a.z));
        const float aw = kv_u16_f16_to_f32(kv_f32_to_u16_f16(a.w));
        const uint2 p  = delta_peer_u2[idx4];
        const float bx = kv_u16_f16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu));
        const float by = kv_u16_f16_to_f32(static_cast<uint16_t>(p.x >> 16u));
        const float bz = kv_u16_f16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu));
        const float bw = kv_u16_f16_to_f32(static_cast<uint16_t>(p.y >> 16u));
        if (peer_first) {
            return make_float4(bx + ax, by + ay, bz + az, bw + aw);
        }
        return make_float4(ax + bx, ay + by, az + bz, aw + bw);
    }
    if (delta_peer_f4 == nullptr) {
        return a;
    }
    const float4 b = delta_peer_f4[idx4];
    if (peer_first) {
        return make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
    }
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ uint2 pack_f32x4_to_u16x4(float a, float b, float c, float d) {
    const uint32_t lo = static_cast<uint32_t>(kv_f32_to_u16_f16(a)) |
                        (static_cast<uint32_t>(kv_f32_to_u16_f16(b)) << 16u);
    const uint32_t hi = static_cast<uint32_t>(kv_f32_to_u16_f16(c)) |
                        (static_cast<uint32_t>(kv_f32_to_u16_f16(d)) << 16u);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ float read_delta_q8_elem(
    const int8_t* __restrict__ local_q,
    const uint16_t* __restrict__ local_scales,
    const int8_t* __restrict__ peer_q,
    const uint16_t* __restrict__ peer_scales,
    size_t idx,
    bool peer_first) {
    const size_t sb = idx >> 5u;
    const float  a  = static_cast<float>(local_q[idx]) * kv_u16_f16_to_f32(local_scales[sb]);
    const float  b  = static_cast<float>(peer_q[idx])  * kv_u16_f16_to_f32(peer_scales[sb]);
    return peer_first ? (b + a) : (a + b);
}

__device__ __forceinline__ float4 read_delta_q8_f4(
    const uint32_t* __restrict__ local_q_u32,
    const uint16_t* __restrict__ local_scales,
    const uint32_t* __restrict__ peer_q_u32,
    const uint16_t* __restrict__ peer_scales,
    size_t idx4,
    bool peer_first) {
    const size_t   sb = idx4 >> 3u;
    const uint32_t lq = local_q_u32[idx4];
    const float    ls = kv_u16_f16_to_f32(local_scales[sb]);
    const uint32_t pq = peer_q_u32[idx4];
    const float    ps = kv_u16_f16_to_f32(peer_scales[sb]);
    const float ax = static_cast<float>(static_cast<int8_t>(lq & 0xFFu)) * ls;
    const float ay = static_cast<float>(static_cast<int8_t>((lq >> 8u) & 0xFFu)) * ls;
    const float az = static_cast<float>(static_cast<int8_t>((lq >> 16u) & 0xFFu)) * ls;
    const float aw = static_cast<float>(static_cast<int8_t>((lq >> 24u) & 0xFFu)) * ls;
    const float bx = static_cast<float>(static_cast<int8_t>(pq & 0xFFu)) * ps;
    const float by = static_cast<float>(static_cast<int8_t>((pq >> 8u) & 0xFFu)) * ps;
    const float bz = static_cast<float>(static_cast<int8_t>((pq >> 16u) & 0xFFu)) * ps;
    const float bw = static_cast<float>(static_cast<int8_t>((pq >> 24u) & 0xFFu)) * ps;
    if (peer_first) {
        return make_float4(bx + ax, by + ay, bz + az, bw + aw);
    }
    return make_float4(ax + bx, ay + by, az + bz, aw + bw);
}

// Ultra-fast 512-thread register-cached k_m_turn for H <= 8192 && (H % 4 == 0):
//   - 16 waves/WG (100% CU wave saturation on small T=1..16 decode), ZERO LDS data buffer (only 128 B wave sums!)
//   - Holds up to 4 x float4 (16 floats/thread = 8192 floats/WG) purely in VGPRs -> ZERO LDS round-trip & 0 spills!
//   - Separate s_wave_post / s_wave_pre slots cut barrier count in half (1 lds_barrier per RMSNorm instead of 2 __syncthreads!)
//   - kEmitFp8 == false: bit-identical decode/non-FP8 path (zero extra VGPRs/branches)
//   - kEmitFp8 == true (gfx12): fuses per-token OCP FP8 E4M3FN quantization (bit-exact with FP16 round-trip!)
//     directly out of VGPRs, eliminating both the h_norm_f16 DRAM write and standalone quantizer launch!
//   - kTiledFp8 == true (WP 1D.2): emits [T_pad/128, H/32, 128, 32] contiguous tiles with tail zero-padding.
template <bool kEmitFp8, bool kTiledFp8 = false>
__launch_bounds__(kMTurnRegThreads)
__global__ void k_m_turn_reg8k(
    float* __restrict__ residual_f32,
    const float* __restrict__ delta_f32,
    const float* __restrict__ delta_peer_f32,
    const uint16_t* __restrict__ delta_peer_f16,
    const float* __restrict__ post_norm_w_f32,
    uint16_t* __restrict__ tap_out_f16,
    float* __restrict__ tap_out_f32,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    uint8_t* __restrict__ x_fp8_out,
    float* __restrict__ sx_tok_out,
    const runtime::StepParams* __restrict__ step_params_dev,
    const uint64_t* __restrict__ wait_signal_dev,
    uint32_t wait_phase_id,
    uint32_t T,
    uint32_t H,
    float rms_eps,
    uint32_t mturn_flags) {
    if constexpr (kEmitFp8 && kMTurnSkipFp8OnTarget) {
        (void)residual_f32; (void)delta_f32; (void)delta_peer_f32; (void)delta_peer_f16;
        (void)post_norm_w_f32; (void)tap_out_f16; (void)tap_out_f32; (void)pre_norm_w_f32;
        (void)norm_out_f16; (void)x_fp8_out; (void)sx_tok_out; (void)step_params_dev;
        (void)wait_signal_dev; (void)wait_phase_id; (void)T; (void)H; (void)rms_eps; (void)mturn_flags;
        return;
    } else {
        __shared__ float s_wave_post[kMTurnRegWaves];
        __shared__ float s_wave_pre[kMTurnRegWaves];

        if constexpr (!kEmitFp8) {
            (void)x_fp8_out;
            (void)sx_tok_out;
        }
        if constexpr (!(kEmitFp8 && kTiledFp8)) {
            (void)T;
        }

        const uint32_t t   = blockIdx.x;
        const uint32_t tid = threadIdx.x;

        // WP 1D.2: Tail blocks [T, T_pad) zero-fill their disjoint tiled x_fp8 rows directly
        // without touching residual/delta/sx_tok or waiting on TP peer signals.
        if constexpr (kEmitFp8 && kTiledFp8) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__GFX12__)
            if (t >= T) {
                const uint32_t H4        = H >> 2u;
                const uint32_t total_sb  = H >> 5u;
                const uint32_t t_blk     = t >> 7u;
                const uint32_t t_loc     = t & 127u;
                uint8_t* const row_blk_0 = x_fp8_out
                                         + static_cast<size_t>(t_blk) * total_sb * 4096ull
                                         + static_cast<size_t>(t_loc) * 32ull;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t h4 = tid + k * kMTurnRegThreads;
                    if (h4 < H4) {
                        const uint32_t sb_abs  = h4 >> 3u;
                        const uint32_t w_in_sb = h4 & 7u;
                        *reinterpret_cast<uint32_t*>(
                            row_blk_0 + static_cast<size_t>(sb_abs) * 4096ull + w_in_sb * 4u) = 0u;
                    }
                }
                return;
            }
#endif
        }
        if (wait_signal_dev != nullptr && step_params_dev != nullptr) {
            if (tid == 0u) {
                const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(wait_phase_id);
                while (__hip_atomic_load(
                           const_cast<uint64_t*>(wait_signal_dev),
                           __ATOMIC_ACQUIRE,
                           __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
                    __builtin_amdgcn_s_sleep(1);
#endif
                }
            }
            __syncthreads();
        }

        const uint32_t H4       = H >> 2u;
        const size_t   row_off4 = static_cast<size_t>(t) * static_cast<size_t>(H4);
        const float    inv_h    = 1.0f / static_cast<float>(H);

        const bool do_tap = (step_params_dev != nullptr)
                                ? (step_params_dev->capture_taps != 0u)
                                : ((mturn_flags & 1u) != 0u);
        const bool norm_res_in_place = (delta_f32 == nullptr) && ((mturn_flags & 2u) != 0u);
        const bool peer_first        = ((mturn_flags & 4u) != 0u);
        const bool local_is_f16      = ((mturn_flags & 8u) != 0u);
        const bool replace_res       = ((mturn_flags & 16u) != 0u);

        auto*       res4      = (residual_f32 != nullptr) ? (reinterpret_cast<float4*>(residual_f32) + row_off4) : nullptr;
        const auto* del4      = (!local_is_f16 && delta_f32 != nullptr) ? (reinterpret_cast<const float4*>(delta_f32) + row_off4) : nullptr;
        const auto* del_u2    = (local_is_f16 && delta_f32 != nullptr) ? (reinterpret_cast<const uint2*>(delta_f32) + row_off4) : nullptr;
        const bool  has_delta = (delta_f32 != nullptr);
        const auto* peer4     = (delta_peer_f32 != nullptr) ? (reinterpret_cast<const float4*>(delta_peer_f32) + row_off4) : nullptr;
        const auto* peer_u2   = (delta_peer_f16 != nullptr) ? (reinterpret_cast<const uint2*>(delta_peer_f16) + row_off4) : nullptr;
        const auto* post_w4   = reinterpret_cast<const float4*>(post_norm_w_f32);
        const auto* pre_w4    = reinterpret_cast<const float4*>(pre_norm_w_f32);
        auto*       tap16_u2  = (tap_out_f16 != nullptr) ? (reinterpret_cast<uint2*>(tap_out_f16) + row_off4) : nullptr;
        auto*       tap32_f4  = (tap_out_f32 != nullptr) ? (reinterpret_cast<float4*>(tap_out_f32) + row_off4) : nullptr;
        auto*       norm16_u2 = (norm_out_f16 != nullptr) ? (reinterpret_cast<uint2*>(norm_out_f16) + row_off4) : nullptr;

        float4 reg[4];
        float inv_rms_post = 1.0f;
        if (has_delta && post_w4 != nullptr) {
            float ss = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t h4 = tid + k * kMTurnRegThreads;
                if (h4 < H4) {
                    const float4 d = read_delta_f4(del4, del_u2, peer4, peer_u2, h4, peer_first);
                    reg[k] = d;
                    ss = fmaf(d.x, d.x, ss);
                    ss = fmaf(d.y, d.y, ss);
                    ss = fmaf(d.z, d.z, ss);
                    ss = fmaf(d.w, d.w, ss);
                }
            }
            const float sum_ss = block512_sum_once(ss, s_wave_post);
            inv_rms_post = rsqrtf(sum_ss * inv_h + rms_eps);
        }

        const bool want_out      = (norm16_u2 != nullptr) || kEmitFp8;
        const bool need_pre_norm = want_out && (pre_w4 != nullptr);
        const bool direct_f16    = want_out && (pre_w4 == nullptr);
        float      ss_pre        = 0.0f;
        float      amax          = 0.0f;

        auto emit_norm_vec4 = [&](uint32_t k_idx, uint32_t h4, float v0, float v1, float v2, float v3) {
            const uint16_t u0 = kv_f32_to_u16_f16(v0);
            const uint16_t u1 = kv_f32_to_u16_f16(v1);
            const uint16_t u2 = kv_f32_to_u16_f16(v2);
            const uint16_t u3 = kv_f32_to_u16_f16(v3);
            if (norm16_u2 != nullptr) {
                norm16_u2[h4] = make_uint2(
                    static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16u),
                    static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16u));
            }
            if constexpr (kEmitFp8) {
                const float h0 = kv_u16_f16_to_f32(u0);
                const float h1 = kv_u16_f16_to_f32(u1);
                const float h2 = kv_u16_f16_to_f32(u2);
                const float h3 = kv_u16_f16_to_f32(u3);
                reg[k_idx] = make_float4(h0, h1, h2, h3);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
            } else {
                (void)k_idx;
            }
        };

        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t h4 = tid + k * kMTurnRegThreads;
            if (h4 < H4) {
                float4 r = (replace_res || res4 == nullptr) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : res4[h4];
                if (has_delta) {
                    float4 d = (post_w4 != nullptr) ? reg[k] : read_delta_f4(del4, del_u2, peer4, peer_u2, h4, peer_first);
                    if (post_w4 != nullptr) {
                        const float4 pw = post_w4[h4];
                        d.x = (d.x * inv_rms_post) * pw.x;
                        d.y = (d.y * inv_rms_post) * pw.y;
                        d.z = (d.z * inv_rms_post) * pw.z;
                        d.w = (d.w * inv_rms_post) * pw.w;
                    }
                    r.x += d.x;
                    r.y += d.y;
                    r.z += d.z;
                    r.w += d.w;
                    if (res4 != nullptr) {
                        res4[h4] = r;
                    }
                }
                if (do_tap && !norm_res_in_place) {
                    if (tap16_u2 != nullptr) {
                        tap16_u2[h4] = pack_f32x4_to_u16x4(r.x, r.y, r.z, r.w);
                    }
                    if (tap32_f4 != nullptr) {
                        tap32_f4[h4] = r;
                    }
                }
                if (need_pre_norm || norm_res_in_place) {
                    reg[k] = r;
                    ss_pre = fmaf(r.x, r.x, ss_pre);
                    ss_pre = fmaf(r.y, r.y, ss_pre);
                    ss_pre = fmaf(r.z, r.z, ss_pre);
                    ss_pre = fmaf(r.w, r.w, ss_pre);
                } else if (direct_f16) {
                    emit_norm_vec4(k, h4, r.x, r.y, r.z, r.w);
                }
            }
        }

        if (norm_res_in_place) {
            const float mean_sq     = block512_sum_once(ss_pre, s_wave_pre) * inv_h;
            const float inv_rms_emb = rsqrtf(mean_sq + rms_eps);
            const float inv_rms_pre = rsqrtf(mean_sq * (inv_rms_emb * inv_rms_emb) + rms_eps);
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t h4 = tid + k * kMTurnRegThreads;
                if (h4 < H4) {
                    const float4 r  = reg[k];
                    const float4 rn = make_float4(
                        r.x * inv_rms_emb, r.y * inv_rms_emb, r.z * inv_rms_emb, r.w * inv_rms_emb);
                    res4[h4] = rn;
                    reg[k]   = rn;
                    if (do_tap) {
                        if (tap16_u2 != nullptr) {
                            tap16_u2[h4] = pack_f32x4_to_u16x4(rn.x, rn.y, rn.z, rn.w);
                        }
                        if (tap32_f4 != nullptr) {
                            tap32_f4[h4] = rn;
                        }
                    }
                }
            }
            if (need_pre_norm) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t h4 = tid + k * kMTurnRegThreads;
                    if (h4 < H4) {
                        const float4 rn = reg[k];
                        const float4 pw = pre_w4[h4];
                        emit_norm_vec4(
                            k, h4,
                            (rn.x * inv_rms_pre) * pw.x,
                            (rn.y * inv_rms_pre) * pw.y,
                            (rn.z * inv_rms_pre) * pw.z,
                            (rn.w * inv_rms_pre) * pw.w);
                    }
                }
            } else if (direct_f16) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t h4 = tid + k * kMTurnRegThreads;
                    if (h4 < H4) {
                        const float4 rn = reg[k];
                        emit_norm_vec4(k, h4, rn.x, rn.y, rn.z, rn.w);
                    }
                }
            }
        } else if (need_pre_norm) {
            const float sum_pre     = block512_sum_once(ss_pre, s_wave_pre);
            const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t h4 = tid + k * kMTurnRegThreads;
                if (h4 < H4) {
                    const float4 r  = reg[k];
                    const float4 pw = pre_w4[h4];
                    emit_norm_vec4(
                        k, h4,
                        (r.x * inv_rms_pre) * pw.x,
                        (r.y * inv_rms_pre) * pw.y,
                        (r.z * inv_rms_pre) * pw.z,
                        (r.w * inv_rms_pre) * pw.w);
                }
            }
        }

        if constexpr (kEmitFp8) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__GFX12__)
            // In norm_res_in_place / need_pre_norm paths, s_wave_pre just completed a barrier so s_wave_post
            // is guaranteed idle; in !norm_res_in_place && direct_f16, s_wave_pre was never touched!
            float* const s_max_slot = (!norm_res_in_place && direct_f16) ? s_wave_pre : s_wave_post;
            const float  m          = block512_max_once(amax, s_max_slot);
            if (tid == 0u) {
                sx_tok_out[t] = (m > 1e-30f) ? (m * (1.0f / 240.0f)) : 0.0f;
            }
            const float inv_s = (m > 1e-30f) ? (240.0f / m) : 0.0f;
            if constexpr (kTiledFp8) {
                const uint32_t total_sb  = H >> 5u;
                const uint32_t t_blk     = t >> 7u;
                const uint32_t t_loc     = t & 127u;
                uint8_t* const row_blk_0 = x_fp8_out
                                         + static_cast<size_t>(t_blk) * total_sb * 4096ull
                                         + static_cast<size_t>(t_loc) * 32ull;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t h4 = tid + k * kMTurnRegThreads;
                    if (h4 < H4) {
                        const float4   hv      = reg[k];
                        const uint32_t sb_abs  = h4 >> 3u;
                        const uint32_t w_in_sb = h4 & 7u;
                        *reinterpret_cast<uint32_t*>(
                            row_blk_0 + static_cast<size_t>(sb_abs) * 4096ull + w_in_sb * 4u) =
                            pack_f32x4_to_fp8x4_gfx12(hv.x, hv.y, hv.z, hv.w, inv_s);
                    }
                }
            } else {
                auto* fp8_u32 = reinterpret_cast<uint32_t*>(x_fp8_out) + row_off4;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t h4 = tid + k * kMTurnRegThreads;
                    if (h4 < H4) {
                        const float4 hv = reg[k];
                        fp8_u32[h4] = pack_f32x4_to_fp8x4_gfx12(hv.x, hv.y, hv.z, hv.w, inv_s);
                    }
                }
            }
#endif
        } else {
            (void)amax;
        }
    }
}

// Fast vectorized LDS-cached k_m_turn for H <= 8160 && (H % 4 == 0):
//   - 128-bit float4 global loads/stores, 64-bit uint2 FP16 stores
//   - Single read of delta_f32 & optional BAR1 P2P delta_peer_f32/f16
//   - Single read + single write of residual_f32 (zero second global pass!)
//   - Deterministic rank sum order (peer_first ? peer + local : local + peer)
//   - Zero VGPR spills (~22 VGPRs, 32,672 B LDS <= 32 KiB -> 2 WGs/CU on RDNA3/4!)
constexpr uint32_t kMTurnFastMaxH = 8160u;

__launch_bounds__(kMTurnThreads)
__global__ void k_m_turn_lds8k(
    float* __restrict__ residual_f32,
    const float* __restrict__ delta_f32,
    const float* __restrict__ delta_peer_f32,
    const uint16_t* __restrict__ delta_peer_f16,
    const float* __restrict__ post_norm_w_f32,
    uint16_t* __restrict__ tap_out_f16,
    float* __restrict__ tap_out_f32,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    const runtime::StepParams* __restrict__ step_params_dev,
    const uint64_t* __restrict__ wait_signal_dev,
    uint32_t wait_phase_id,
    uint32_t H,
    float rms_eps,
    uint32_t mturn_flags) {
    __shared__ float s_buf[kMTurnFastMaxH];
    __shared__ float s_wave[kMTurnWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (wait_signal_dev != nullptr && step_params_dev != nullptr) {
        if (tid == 0u) {
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(wait_phase_id);
            while (__hip_atomic_load(
                       const_cast<uint64_t*>(wait_signal_dev),
                       __ATOMIC_ACQUIRE,
                       __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(1);
#endif
            }
        }
        __syncthreads();
    }
    const uint32_t H4      = H >> 2u;
    const size_t   row_off4 = static_cast<size_t>(t) * static_cast<size_t>(H4);
    const float    inv_h   = 1.0f / static_cast<float>(H);

    const bool do_tap = (step_params_dev != nullptr)
                            ? (step_params_dev->capture_taps != 0u)
                            : ((mturn_flags & 1u) != 0u);
    const bool norm_res_in_place = (delta_f32 == nullptr) && ((mturn_flags & 2u) != 0u);
    const bool peer_first        = ((mturn_flags & 4u) != 0u);
    const bool local_is_f16      = ((mturn_flags & 8u) != 0u);
    const bool replace_res       = ((mturn_flags & 16u) != 0u);

    auto*       res4      = (residual_f32 != nullptr) ? (reinterpret_cast<float4*>(residual_f32) + row_off4) : nullptr;
    const auto* del4      = (!local_is_f16 && delta_f32 != nullptr) ? (reinterpret_cast<const float4*>(delta_f32) + row_off4) : nullptr;
    const auto* del_u2    = (local_is_f16 && delta_f32 != nullptr) ? (reinterpret_cast<const uint2*>(delta_f32) + row_off4) : nullptr;
    const bool  has_delta = (delta_f32 != nullptr);
    const auto* peer4     = (delta_peer_f32 != nullptr) ? (reinterpret_cast<const float4*>(delta_peer_f32) + row_off4) : nullptr;
    const auto* peer_u2   = (delta_peer_f16 != nullptr) ? (reinterpret_cast<const uint2*>(delta_peer_f16) + row_off4) : nullptr;
    const auto* post_w4   = reinterpret_cast<const float4*>(post_norm_w_f32);
    const auto* pre_w4    = reinterpret_cast<const float4*>(pre_norm_w_f32);
    auto*       tap16_u2  = (tap_out_f16 != nullptr) ? (reinterpret_cast<uint2*>(tap_out_f16) + row_off4) : nullptr;
    auto*       tap32_f4  = (tap_out_f32 != nullptr) ? (reinterpret_cast<float4*>(tap_out_f32) + row_off4) : nullptr;
    auto*       norm16_u2 = (norm_out_f16 != nullptr) ? (reinterpret_cast<uint2*>(norm_out_f16) + row_off4) : nullptr;
    auto*       s_buf4    = reinterpret_cast<float4*>(s_buf);

    float inv_rms_post = 1.0f;
    if (has_delta && post_w4 != nullptr) {
        float ss = 0.0f;
        for (uint32_t h4 = tid; h4 < H4; h4 += kMTurnThreads) {
            const float4 d = read_delta_f4(del4, del_u2, peer4, peer_u2, h4, peer_first);
            s_buf4[h4] = d;
            ss = fmaf(d.x, d.x, ss);
            ss = fmaf(d.y, d.y, ss);
            ss = fmaf(d.z, d.z, ss);
            ss = fmaf(d.w, d.w, ss);
        }
        const float sum_ss = block256_sum_deterministic(ss, s_wave);
        inv_rms_post = rsqrtf(sum_ss * inv_h + rms_eps);
    }

    const bool need_pre_norm = (norm16_u2 != nullptr) && (pre_w4 != nullptr);
    const bool direct_f16    = (norm16_u2 != nullptr) && (pre_w4 == nullptr);
    float      ss_pre        = 0.0f;

    for (uint32_t h4 = tid; h4 < H4; h4 += kMTurnThreads) {
        float4 r = (replace_res || res4 == nullptr) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : res4[h4];
        if (has_delta) {
            float4 d = (post_w4 != nullptr) ? s_buf4[h4] : read_delta_f4(del4, del_u2, peer4, peer_u2, h4, peer_first);
            if (post_w4 != nullptr) {
                const float4 pw = post_w4[h4];
                d.x = (d.x * inv_rms_post) * pw.x;
                d.y = (d.y * inv_rms_post) * pw.y;
                d.z = (d.z * inv_rms_post) * pw.z;
                d.w = (d.w * inv_rms_post) * pw.w;
            }
            r.x += d.x;
            r.y += d.y;
            r.z += d.z;
            r.w += d.w;
            if (res4 != nullptr) {
                res4[h4] = r;
            }
        }
        if (do_tap && !norm_res_in_place) {
            if (tap16_u2 != nullptr) {
                tap16_u2[h4] = pack_f32x4_to_u16x4(r.x, r.y, r.z, r.w);
            }
            if (tap32_f4 != nullptr) {
                tap32_f4[h4] = r;
            }
        }
        if (need_pre_norm || norm_res_in_place) {
            s_buf4[h4] = r;
            ss_pre = fmaf(r.x, r.x, ss_pre);
            ss_pre = fmaf(r.y, r.y, ss_pre);
            ss_pre = fmaf(r.z, r.z, ss_pre);
            ss_pre = fmaf(r.w, r.w, ss_pre);
        } else if (direct_f16) {
            norm16_u2[h4] = pack_f32x4_to_u16x4(r.x, r.y, r.z, r.w);
        }
    }

    if (norm_res_in_place) {
        const float mean_sq     = block256_sum_deterministic(ss_pre, s_wave) * inv_h;
        const float inv_rms_emb = rsqrtf(mean_sq + rms_eps);
        const float inv_rms_pre = rsqrtf(mean_sq * (inv_rms_emb * inv_rms_emb) + rms_eps);
        for (uint32_t h4 = tid; h4 < H4; h4 += kMTurnThreads) {
            const float4 r = s_buf4[h4];
            const float4 rn = make_float4(
                r.x * inv_rms_emb, r.y * inv_rms_emb, r.z * inv_rms_emb, r.w * inv_rms_emb);
            res4[h4] = rn;
            if (do_tap) {
                if (tap16_u2 != nullptr) {
                    tap16_u2[h4] = pack_f32x4_to_u16x4(rn.x, rn.y, rn.z, rn.w);
                }
                if (tap32_f4 != nullptr) {
                    tap32_f4[h4] = rn;
                }
            }
            if (need_pre_norm) {
                const float4 pw = pre_w4[h4];
                norm16_u2[h4] = pack_f32x4_to_u16x4(
                    (rn.x * inv_rms_pre) * pw.x,
                    (rn.y * inv_rms_pre) * pw.y,
                    (rn.z * inv_rms_pre) * pw.z,
                    (rn.w * inv_rms_pre) * pw.w);
            } else if (direct_f16) {
                norm16_u2[h4] = pack_f32x4_to_u16x4(rn.x, rn.y, rn.z, rn.w);
            }
        }
    } else if (need_pre_norm) {
        const float sum_pre     = block256_sum_deterministic(ss_pre, s_wave);
        const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
        for (uint32_t h4 = tid; h4 < H4; h4 += kMTurnThreads) {
            const float4 r  = s_buf4[h4];
            const float4 pw = pre_w4[h4];
            norm16_u2[h4] = pack_f32x4_to_u16x4(
                (r.x * inv_rms_pre) * pw.x,
                (r.y * inv_rms_pre) * pw.y,
                (r.z * inv_rms_pre) * pw.z,
                (r.w * inv_rms_pre) * pw.w);
        }
    }
}

__launch_bounds__(kMTurnThreads)
__global__ void k_m_turn(
    float* __restrict__ residual_f32,
    const float* __restrict__ delta_f32,
    const float* __restrict__ delta_peer_f32,
    const uint16_t* __restrict__ delta_peer_f16,
    const float* __restrict__ post_norm_w_f32,
    uint16_t* __restrict__ tap_out_f16,
    float* __restrict__ tap_out_f32,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    const runtime::StepParams* __restrict__ step_params_dev,
    const uint64_t* __restrict__ wait_signal_dev,
    uint32_t wait_phase_id,
    uint32_t H,
    float rms_eps,
    uint32_t mturn_flags) {
    __shared__ float s_wave[kMTurnWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (wait_signal_dev != nullptr && step_params_dev != nullptr) {
        if (tid == 0u) {
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(wait_phase_id);
            while (__hip_atomic_load(
                       const_cast<uint64_t*>(wait_signal_dev),
                       __ATOMIC_ACQUIRE,
                       __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(1);
#endif
            }
        }
        __syncthreads();
    }
    const size_t   row_off = static_cast<size_t>(t) * static_cast<size_t>(H);
    const float    inv_h   = 1.0f / static_cast<float>(H);

    const bool do_tap = (step_params_dev != nullptr)
                            ? (step_params_dev->capture_taps != 0u)
                            : ((mturn_flags & 1u) != 0u);
    const bool norm_res_in_place = (delta_f32 == nullptr) && ((mturn_flags & 2u) != 0u);
    const bool peer_first        = ((mturn_flags & 4u) != 0u);
    const bool local_is_f16      = ((mturn_flags & 8u) != 0u);
    const bool replace_res       = ((mturn_flags & 16u) != 0u);
    const uint16_t* delta_local_f16 =
        (local_is_f16 && delta_f32 != nullptr) ? reinterpret_cast<const uint16_t*>(delta_f32) : nullptr;

    float inv_rms_post = 1.0f;
    if (delta_f32 != nullptr && post_norm_w_f32 != nullptr) {
        float ss = 0.0f;
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float d = read_delta_elem(delta_f32, delta_local_f16, delta_peer_f32, delta_peer_f16, row_off + h, peer_first);
            ss = fmaf(d, d, ss);
        }
        const float sum_ss = block256_sum_deterministic(ss, s_wave);
        inv_rms_post = rsqrtf(sum_ss * inv_h + rms_eps);
    }

    const bool need_pre_norm = (norm_out_f16 != nullptr) && (pre_norm_w_f32 != nullptr);
    const bool direct_f16    = (norm_out_f16 != nullptr) && (pre_norm_w_f32 == nullptr);
    float      ss_pre        = 0.0f;

    for (uint32_t h = tid; h < H; h += kMTurnThreads) {
        float r = (replace_res || residual_f32 == nullptr) ? 0.0f : residual_f32[row_off + h];
        if (delta_f32 != nullptr) {
            float d = read_delta_elem(delta_f32, delta_local_f16, delta_peer_f32, delta_peer_f16, row_off + h, peer_first);
            if (post_norm_w_f32 != nullptr) {
                d = (d * inv_rms_post) * post_norm_w_f32[h];
            }
            r += d;
            if (residual_f32 != nullptr) {
                residual_f32[row_off + h] = r;
            }
        }
        if (do_tap && !norm_res_in_place) {
            if (tap_out_f16 != nullptr) {
                tap_out_f16[row_off + h] = kv_f32_to_u16_f16(r);
            }
            if (tap_out_f32 != nullptr) {
                tap_out_f32[row_off + h] = r;
            }
        }
        if (need_pre_norm || norm_res_in_place) {
            ss_pre = fmaf(r, r, ss_pre);
        } else if (direct_f16) {
            norm_out_f16[row_off + h] = kv_f32_to_u16_f16(r);
        }
    }

    if (norm_res_in_place) {
        const float mean_sq     = block256_sum_deterministic(ss_pre, s_wave) * inv_h;
        const float inv_rms_emb = rsqrtf(mean_sq + rms_eps);
        const float inv_rms_pre = rsqrtf(mean_sq * (inv_rms_emb * inv_rms_emb) + rms_eps);
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float r_norm = residual_f32[row_off + h] * inv_rms_emb;
            residual_f32[row_off + h] = r_norm;
            if (do_tap) {
                if (tap_out_f16 != nullptr) {
                    tap_out_f16[row_off + h] = kv_f32_to_u16_f16(r_norm);
                }
                if (tap_out_f32 != nullptr) {
                    tap_out_f32[row_off + h] = r_norm;
                }
            }
            if (need_pre_norm) {
                norm_out_f16[row_off + h] = kv_f32_to_u16_f16((r_norm * inv_rms_pre) * pre_norm_w_f32[h]);
            } else if (direct_f16) {
                norm_out_f16[row_off + h] = kv_f32_to_u16_f16(r_norm);
            }
        }
    } else if (need_pre_norm) {
        const float sum_pre     = block256_sum_deterministic(ss_pre, s_wave);
        const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            float r = 0.0f;
            if (residual_f32 != nullptr) {
                r = residual_f32[row_off + h];
            } else if (delta_f32 != nullptr) {
                r = read_delta_elem(delta_f32, delta_local_f16, delta_peer_f32, delta_peer_f16, row_off + h, peer_first);
                if (post_norm_w_f32 != nullptr) {
                    r = (r * inv_rms_post) * post_norm_w_f32[h];
                }
            }
            norm_out_f16[row_off + h] = kv_f32_to_u16_f16((r * inv_rms_pre) * pre_norm_w_f32[h]);
        }
    }
}

// Q8-fused register-cached k_m_turn for H <= 8192 && (H % 4 == 0):
// Symmetrically dequantizes local_q8 + peer_q8 in deterministic rank order (r0 == r1 bit-identical!)
// and fuses post-norm + residual add + optional tap + pre-norm -> FP16 in ONE single launch!
__launch_bounds__(kMTurnRegThreads)
__global__ void k_m_turn_reg8k_q8(
    float* __restrict__ residual_f32,
    const uint32_t* __restrict__ local_q_u32,
    const uint16_t* __restrict__ local_scales,
    const uint32_t* __restrict__ peer_q_u32,
    const uint16_t* __restrict__ peer_scales,
    const float* __restrict__ post_norm_w_f32,
    uint16_t* __restrict__ tap_out_f16,
    float* __restrict__ tap_out_f32,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    const runtime::StepParams* __restrict__ step_params_dev,
    const uint64_t* __restrict__ wait_signal_dev,
    uint32_t wait_phase_id,
    uint32_t H,
    float rms_eps,
    uint32_t mturn_flags) {
    __shared__ float s_wave_post[kMTurnRegWaves];
    __shared__ float s_wave_pre[kMTurnRegWaves];

    const uint32_t t        = blockIdx.x;
    const uint32_t tid      = threadIdx.x;
    if (wait_signal_dev != nullptr && step_params_dev != nullptr) {
        if (tid == 0u) {
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(wait_phase_id);
            while (__hip_atomic_load(
                       const_cast<uint64_t*>(wait_signal_dev),
                       __ATOMIC_ACQUIRE,
                       __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(1);
#endif
            }
        }
        __syncthreads();
    }
    const uint32_t H4       = H >> 2u;
    const size_t   row_off4 = static_cast<size_t>(t) * static_cast<size_t>(H4);
    const float    inv_h    = 1.0f / static_cast<float>(H);

    const bool do_tap = (step_params_dev != nullptr)
                            ? (step_params_dev->capture_taps != 0u)
                            : ((mturn_flags & 1u) != 0u);
    const bool peer_first = ((mturn_flags & 4u) != 0u);

    auto*       res4      = reinterpret_cast<float4*>(residual_f32) + row_off4;
    const auto* post_w4   = reinterpret_cast<const float4*>(post_norm_w_f32);
    const auto* pre_w4    = reinterpret_cast<const float4*>(pre_norm_w_f32);
    auto*       tap16_u2  = (tap_out_f16 != nullptr) ? (reinterpret_cast<uint2*>(tap_out_f16) + row_off4) : nullptr;
    auto*       tap32_f4  = (tap_out_f32 != nullptr) ? (reinterpret_cast<float4*>(tap_out_f32) + row_off4) : nullptr;
    auto*       norm16_u2 = (norm_out_f16 != nullptr) ? (reinterpret_cast<uint2*>(norm_out_f16) + row_off4) : nullptr;

    float4 reg[4];
    float inv_rms_post = 1.0f;
    if (post_w4 != nullptr) {
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t h4 = tid + k * kMTurnRegThreads;
            if (h4 < H4) {
                const float4 d = read_delta_q8_f4(
                    local_q_u32, local_scales, peer_q_u32, peer_scales, row_off4 + h4, peer_first);
                reg[k] = d;
                ss = fmaf(d.x, d.x, ss);
                ss = fmaf(d.y, d.y, ss);
                ss = fmaf(d.z, d.z, ss);
                ss = fmaf(d.w, d.w, ss);
            }
        }
        const float sum_ss = block512_sum_once(ss, s_wave_post);
        inv_rms_post = rsqrtf(sum_ss * inv_h + rms_eps);
    }

    const bool need_pre_norm = (norm16_u2 != nullptr) && (pre_w4 != nullptr);
    const bool direct_f16    = (norm16_u2 != nullptr) && (pre_w4 == nullptr);
    float      ss_pre        = 0.0f;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t h4 = tid + k * kMTurnRegThreads;
        if (h4 < H4) {
            float4 r = res4[h4];
            float4 d = (post_w4 != nullptr)
                           ? reg[k]
                           : read_delta_q8_f4(
                                 local_q_u32, local_scales, peer_q_u32, peer_scales, row_off4 + h4, peer_first);
            if (post_w4 != nullptr) {
                const float4 pw = post_w4[h4];
                d.x = (d.x * inv_rms_post) * pw.x;
                d.y = (d.y * inv_rms_post) * pw.y;
                d.z = (d.z * inv_rms_post) * pw.z;
                d.w = (d.w * inv_rms_post) * pw.w;
            }
            r.x += d.x;
            r.y += d.y;
            r.z += d.z;
            r.w += d.w;
            res4[h4] = r;

            if (do_tap) {
                if (tap16_u2 != nullptr) {
                    tap16_u2[h4] = pack_f32x4_to_u16x4(r.x, r.y, r.z, r.w);
                }
                if (tap32_f4 != nullptr) {
                    tap32_f4[h4] = r;
                }
            }
            if (need_pre_norm) {
                reg[k] = r;
                ss_pre = fmaf(r.x, r.x, ss_pre);
                ss_pre = fmaf(r.y, r.y, ss_pre);
                ss_pre = fmaf(r.z, r.z, ss_pre);
                ss_pre = fmaf(r.w, r.w, ss_pre);
            } else if (direct_f16) {
                norm16_u2[h4] = pack_f32x4_to_u16x4(r.x, r.y, r.z, r.w);
            }
        }
    }

    if (need_pre_norm) {
        const float sum_pre     = block512_sum_once(ss_pre, s_wave_pre);
        const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t h4 = tid + k * kMTurnRegThreads;
            if (h4 < H4) {
                const float4 r  = reg[k];
                const float4 pw = pre_w4[h4];
                norm16_u2[h4] = pack_f32x4_to_u16x4(
                    (r.x * inv_rms_pre) * pw.x,
                    (r.y * inv_rms_pre) * pw.y,
                    (r.z * inv_rms_pre) * pw.z,
                    (r.w * inv_rms_pre) * pw.w);
            }
        }
    }
}

__launch_bounds__(kMTurnThreads)
__global__ void k_m_turn_q8(
    float* __restrict__ residual_f32,
    const int8_t* __restrict__ local_q,
    const uint16_t* __restrict__ local_scales,
    const int8_t* __restrict__ peer_q,
    const uint16_t* __restrict__ peer_scales,
    const float* __restrict__ post_norm_w_f32,
    uint16_t* __restrict__ tap_out_f16,
    float* __restrict__ tap_out_f32,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    const runtime::StepParams* __restrict__ step_params_dev,
    const uint64_t* __restrict__ wait_signal_dev,
    uint32_t wait_phase_id,
    uint32_t H,
    float rms_eps,
    uint32_t mturn_flags) {
    __shared__ float s_wave[kMTurnWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (wait_signal_dev != nullptr && step_params_dev != nullptr) {
        if (tid == 0u) {
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(wait_phase_id);
            while (__hip_atomic_load(
                       const_cast<uint64_t*>(wait_signal_dev),
                       __ATOMIC_ACQUIRE,
                       __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_s_sleep(1);
#endif
            }
        }
        __syncthreads();
    }
    const size_t   row_off = static_cast<size_t>(t) * static_cast<size_t>(H);
    const float    inv_h   = 1.0f / static_cast<float>(H);

    const bool do_tap = (step_params_dev != nullptr)
                            ? (step_params_dev->capture_taps != 0u)
                            : ((mturn_flags & 1u) != 0u);
    const bool peer_first = ((mturn_flags & 4u) != 0u);

    float inv_rms_post = 1.0f;
    if (post_norm_w_f32 != nullptr) {
        float ss = 0.0f;
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float d = read_delta_q8_elem(local_q, local_scales, peer_q, peer_scales, row_off + h, peer_first);
            ss = fmaf(d, d, ss);
        }
        const float sum_ss = block256_sum_deterministic(ss, s_wave);
        inv_rms_post = rsqrtf(sum_ss * inv_h + rms_eps);
    }

    const bool need_pre_norm = (norm_out_f16 != nullptr) && (pre_norm_w_f32 != nullptr);
    const bool direct_f16    = (norm_out_f16 != nullptr) && (pre_norm_w_f32 == nullptr);
    float      ss_pre        = 0.0f;

    for (uint32_t h = tid; h < H; h += kMTurnThreads) {
        float r = residual_f32[row_off + h];
        float d = read_delta_q8_elem(local_q, local_scales, peer_q, peer_scales, row_off + h, peer_first);
        if (post_norm_w_f32 != nullptr) {
            d = (d * inv_rms_post) * post_norm_w_f32[h];
        }
        r += d;
        residual_f32[row_off + h] = r;
        if (do_tap) {
            if (tap_out_f16 != nullptr) {
                tap_out_f16[row_off + h] = kv_f32_to_u16_f16(r);
            }
            if (tap_out_f32 != nullptr) {
                tap_out_f32[row_off + h] = r;
            }
        }
        if (need_pre_norm) {
            ss_pre = fmaf(r, r, ss_pre);
        } else if (direct_f16) {
            norm_out_f16[row_off + h] = kv_f32_to_u16_f16(r);
        }
    }

    if (need_pre_norm) {
        const float sum_pre     = block256_sum_deterministic(ss_pre, s_wave);
        const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float r = residual_f32[row_off + h];
            norm_out_f16[row_off + h] = kv_f32_to_u16_f16((r * inv_rms_pre) * pre_norm_w_f32[h]);
        }
    }
}

// Single-launch symmetric per-32-element Q8 quantize + 100% coalesced 128-bit BAR1 P2P push:
//   - 256 threads (8 Wave32s) process 4,096 elements (128 subblocks) per WG tile
//   - Zero-LDS Wave32 __shfl_xor absmax reduction; 4.25 KiB LDS stages 256x uint4 + 16x uint4 scales
//   - Saturates full-duplex PCIe BAR1 posted write bursts at 1.0625 B/elem (3.76x less than FP32!)
__launch_bounds__(256)
__global__ void k_q8_quant_and_push_peer(
    const float* __restrict__ src_f32,
    int8_t* __restrict__ local_dst_q,
    uint16_t* __restrict__ local_dst_scales,
    int8_t* __restrict__ peer_dst_q,
    uint16_t* __restrict__ peer_dst_scales,
    uint64_t count,
    uint32_t vec16_flags) {
    __shared__ alignas(16) uint32_t s_q_u32[1024];
    __shared__ alignas(16) uint16_t s_sc[128];

    const uint32_t tid      = threadIdx.x;
    const uint32_t wave_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint64_t total_wg = (count + 4095ull) >> 12u;
    const bool local_vec16  = ((vec16_flags & 1u) != 0u);
    const bool peer_vec16   = ((vec16_flags & 2u) != 0u);

    for (uint64_t wg = blockIdx.x; wg < total_wg; wg += gridDim.x) {
        const uint64_t wg_elem_base = wg << 12u;
        const uint64_t wg_sb_base   = wg << 7u;
        const bool     full_wg      = (wg_elem_base + 4096ull <= count);

        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint32_t sb_local  = (wave_id << 4u) + k;
            const uint64_t sb_global = wg_sb_base + sb_local;
            const uint64_t sb_elem0  = sb_global << 5u;
            if (full_wg || (sb_elem0 < count)) {
                const uint64_t elem   = sb_elem0 + lane;
                const float    raw    = (full_wg || (elem < count)) ? src_f32[elem] : 0.0f;
                const float    x      = isfinite(raw) ? raw : 0.0f;
                const float    absmax = wave32_max(fabsf(x));
                const float    raw_s  = fminf(absmax * (1.0f / 127.0f), 65504.0f);
                const uint16_t su     = kv_f32_to_u16_f16(raw_s);
                const float    sf     = kv_u16_f16_to_f32(su);
                const float    inv_s  = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                const float    qf     = fminf(fmaxf(rintf(x * inv_s), -127.0f), 127.0f);
                const uint32_t b0     = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(qf))));
                const uint32_t b1     = __shfl_down(b0, 1);
                const uint32_t b2     = __shfl_down(b0, 2);
                const uint32_t b3     = __shfl_down(b0, 3);
                if ((lane & 3u) == 0u) {
                    s_q_u32[(sb_local << 3u) | (lane >> 2u)] =
                        b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                }
                if (lane == 0u) {
                    s_sc[sb_local] = su;
                }
            }
        }

        mturn_lds_barrier();

        if (full_wg) {
            const uint4    qv     = reinterpret_cast<const uint4*>(s_q_u32)[tid];
            const uint64_t q_u4_i = (wg_elem_base >> 4u) + tid;
            if (local_dst_q != nullptr) {
                if (local_vec16) {
                    reinterpret_cast<uint4*>(local_dst_q)[q_u4_i] = qv;
                } else {
                    const uint64_t dst_b = wg_elem_base + static_cast<uint64_t>(tid) * 16ull;
                    const int8_t*  src_b = reinterpret_cast<const int8_t*>(s_q_u32) + static_cast<size_t>(tid) * 16u;
                    #pragma unroll
                    for (uint32_t bi = 0u; bi < 16u; ++bi) {
                        local_dst_q[dst_b + bi] = src_b[bi];
                    }
                }
            }
            if (peer_dst_q != nullptr) {
                if (peer_vec16) {
                    reinterpret_cast<uint4*>(peer_dst_q)[q_u4_i] = qv;
                } else {
                    const uint64_t dst_b = wg_elem_base + static_cast<uint64_t>(tid) * 16ull;
                    const int8_t*  src_b = reinterpret_cast<const int8_t*>(s_q_u32) + static_cast<size_t>(tid) * 16u;
                    #pragma unroll
                    for (uint32_t bi = 0u; bi < 16u; ++bi) {
                        peer_dst_q[dst_b + bi] = src_b[bi];
                    }
                }
            }
            if (tid < 16u) {
                const uint4    sv      = reinterpret_cast<const uint4*>(s_sc)[tid];
                const uint64_t sc_u4_i = (wg_sb_base >> 3u) + tid;
                if (local_dst_scales != nullptr) {
                    if (local_vec16) {
                        reinterpret_cast<uint4*>(local_dst_scales)[sc_u4_i] = sv;
                    } else {
                        #pragma unroll
                        for (uint32_t si = 0u; si < 8u; ++si) {
                            local_dst_scales[wg_sb_base + tid * 8u + si] = s_sc[tid * 8u + si];
                        }
                    }
                }
                if (peer_dst_scales != nullptr) {
                    if (peer_vec16) {
                        reinterpret_cast<uint4*>(peer_dst_scales)[sc_u4_i] = sv;
                    } else {
                        #pragma unroll
                        for (uint32_t si = 0u; si < 8u; ++si) {
                            peer_dst_scales[wg_sb_base + tid * 8u + si] = s_sc[tid * 8u + si];
                        }
                    }
                }
            }
        } else {
            const uint32_t rem_elems = static_cast<uint32_t>(count - wg_elem_base);
            const uint32_t rem_sbs   = (rem_elems + 31u) >> 5u;
            const uint32_t rem_u4    = rem_elems >> 4u;
            if (tid < rem_u4) {
                const uint4    qv     = reinterpret_cast<const uint4*>(s_q_u32)[tid];
                const uint64_t q_u4_i = (wg_elem_base >> 4u) + tid;
                if (local_dst_q != nullptr) {
                    if (local_vec16) {
                        reinterpret_cast<uint4*>(local_dst_q)[q_u4_i] = qv;
                    } else {
                        const uint64_t dst_b = wg_elem_base + static_cast<uint64_t>(tid) * 16ull;
                        const int8_t*  src_b = reinterpret_cast<const int8_t*>(s_q_u32) + static_cast<size_t>(tid) * 16u;
                        for (uint32_t bi = 0u; bi < 16u; ++bi) {
                            local_dst_q[dst_b + bi] = src_b[bi];
                        }
                    }
                }
                if (peer_dst_q != nullptr) {
                    if (peer_vec16) {
                        reinterpret_cast<uint4*>(peer_dst_q)[q_u4_i] = qv;
                    } else {
                        const uint64_t dst_b = wg_elem_base + static_cast<uint64_t>(tid) * 16ull;
                        const int8_t*  src_b = reinterpret_cast<const int8_t*>(s_q_u32) + static_cast<size_t>(tid) * 16u;
                        for (uint32_t bi = 0u; bi < 16u; ++bi) {
                            peer_dst_q[dst_b + bi] = src_b[bi];
                        }
                    }
                }
            }
            const uint32_t tail_off = rem_u4 << 4u;
            if (tail_off + tid < rem_elems) {
                const int8_t val = reinterpret_cast<const int8_t*>(s_q_u32)[tail_off + tid];
                if (local_dst_q != nullptr) {
                    local_dst_q[wg_elem_base + tail_off + tid] = val;
                }
                if (peer_dst_q != nullptr) {
                    peer_dst_q[wg_elem_base + tail_off + tid] = val;
                }
            }
            if (tid < rem_sbs) {
                const uint16_t sv = s_sc[tid];
                if (local_dst_scales != nullptr) {
                    local_dst_scales[wg_sb_base + tid] = sv;
                }
                if (peer_dst_scales != nullptr) {
                    peer_dst_scales[wg_sb_base + tid] = sv;
                }
            }
        }

        if (wg + gridDim.x < total_wg) {
            mturn_lds_barrier();
        }
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_f32_vec4(
    const float4* __restrict__ src4,
    float4* __restrict__ peer_dst4,
    uint64_t n4) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n4) {
        peer_dst4[idx] = src4[idx];
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_f32_scalar(
    const float* __restrict__ src,
    float* __restrict__ peer_dst,
    uint64_t n) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n) {
        peer_dst[idx] = src[idx];
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_f32_to_f16_vec8(
    const float4* __restrict__ src4,
    uint4* __restrict__ peer_dst_u4,
    uint64_t n8) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n8) {
        const float4 a = src4[idx * 2ull];
        const float4 b = src4[idx * 2ull + 1ull];
        const uint2  p0 = pack_f32x4_to_u16x4(a.x, a.y, a.z, a.w);
        const uint2  p1 = pack_f32x4_to_u16x4(b.x, b.y, b.z, b.w);
        peer_dst_u4[idx] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_f32_to_f16_scalar(
    const float* __restrict__ src,
    uint16_t* __restrict__ peer_dst,
    uint64_t n) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n) {
        peer_dst[idx] = kv_f32_to_u16_f16(src[idx]);
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_and_signal_f32_vec4(
    const float4* __restrict__ src4,
    float4* __restrict__ peer_dst4,
    uint64_t n4,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n4) {
        peer_dst4[idx] = src4[idx];
    }
    // Every wave flushes its posted BAR1 writes to PCIe fabric BEFORE workgroup sync!
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t done = __hip_atomic_fetch_add(
            local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == gridDim.x) {
            __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
            __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_and_signal_f32_scalar(
    const float* __restrict__ src,
    float* __restrict__ peer_dst,
    uint64_t n,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n) {
        peer_dst[idx] = src[idx];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t done = __hip_atomic_fetch_add(
            local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == gridDim.x) {
            __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
            __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_and_signal_f32_to_f16_vec8(
    const float4* __restrict__ src4,
    uint4* __restrict__ peer_dst_u4,
    uint64_t n8,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n8) {
        const float4 a = src4[idx * 2ull];
        const float4 b = src4[idx * 2ull + 1ull];
        const uint2  p0 = pack_f32x4_to_u16x4(a.x, a.y, a.z, a.w);
        const uint2  p1 = pack_f32x4_to_u16x4(b.x, b.y, b.z, b.w);
        peer_dst_u4[idx] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t done = __hip_atomic_fetch_add(
            local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == gridDim.x) {
            __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
            __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__launch_bounds__(256)
__global__ void k_push_peer_and_signal_f32_to_f16_scalar(
    const float* __restrict__ src,
    uint16_t* __restrict__ peer_dst,
    uint64_t n,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    if (idx < n) {
        peer_dst[idx] = kv_f32_to_u16_f16(src[idx]);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t done = __hip_atomic_fetch_add(
            local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == gridDim.x) {
            __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
            __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__launch_bounds__(32)
__global__ void k_signal_peer_u64(
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    if (threadIdx.x == 0u) {
        const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
        __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__launch_bounds__(32)
__global__ void k_wait_peer_signal_u64(
    uint64_t* __restrict__ local_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    if (threadIdx.x == 0u) {
        const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
        while (__hip_atomic_load(local_signal_dev, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
    }
}

__launch_bounds__(32)
__global__ void k_dense_stream_wait_dma(
    uint64_t* __restrict__ dma_done_dev,
    uint64_t* __restrict__ target_seq_dev) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const uint64_t target = __hip_atomic_load(target_seq_dev, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(dma_done_dev, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
    }
}

__launch_bounds__(32)
__global__ void k_dense_stream_signal_compute(
    uint64_t* __restrict__ comp_done_dev,
    uint64_t* __restrict__ target_seq_dev) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const uint64_t target = __hip_atomic_load(target_seq_dev, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(comp_done_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Fast compiler-guarded hardware tanh(z) using OCML native exp2 + rcpf (< 3e-7 max error,
// 0 inline transcendental asm, 0 VALUTransUseHazard, ~3x faster than 45-inst libm tanhf).
__device__ __forceinline__ float fast_tanh_f32(float z) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float a = fabsf(z);
    if (a < 0.004f) {
        return z;
    }
    if (a >= 9.5f) {
        return copysignf(1.0f, z);
    }
    const float e = __ocml_native_exp2_f32(-2.88539008177792681472f * a);
    return copysignf((1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e), z);
#else
    return tanhf(z);
#endif
}

__launch_bounds__(256)
__global__ void k_logit_scale_softcap(
    float* __restrict__ logits_f32,
    uint64_t total_elems,
    float logit_scale,
    float softcap,
    float inv_softcap) {
    const uint64_t vec_idx = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    const uint64_t base    = vec_idx << 2u;
    if (((reinterpret_cast<uintptr_t>(logits_f32) & 15u) == 0u) && (base + 4ull <= total_elems)) {
        float4 v = reinterpret_cast<const float4*>(logits_f32)[vec_idx];
        v.x *= logit_scale;
        v.y *= logit_scale;
        v.z *= logit_scale;
        v.w *= logit_scale;
        if (softcap > 0.0f) {
            v.x = softcap * fast_tanh_f32(v.x * inv_softcap);
            v.y = softcap * fast_tanh_f32(v.y * inv_softcap);
            v.z = softcap * fast_tanh_f32(v.z * inv_softcap);
            v.w = softcap * fast_tanh_f32(v.w * inv_softcap);
        }
        reinterpret_cast<float4*>(logits_f32)[vec_idx] = v;
        return;
    }
    for (uint64_t idx = base; idx < total_elems; ++idx) {
        float x = logits_f32[idx] * logit_scale;
        if (softcap > 0.0f) {
            x = softcap * fast_tanh_f32(x * inv_softcap);
        }
        logits_f32[idx] = x;
    }
}

__launch_bounds__(32)
__global__ void k_qkv_prep(
    const uint16_t* __restrict__ q_in_f16,
    const uint16_t* __restrict__ k_in_f16,
    const uint16_t* __restrict__ v_in_f16,
    uint16_t* __restrict__ q_out_f16,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const float* __restrict__ q_norm_w_f32,
    const float* __restrict__ k_norm_w_f32,
    const float* __restrict__ q_bias_f32,
    const float* __restrict__ k_bias_f32,
    const float* __restrict__ v_bias_f32,
    const float* __restrict__ rope_freqs_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const int32_t* __restrict__ write_slots_override,
    const int32_t* __restrict__ positions_dev,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t pos_base_fallback,
    uint32_t swa_ring_blocks,
    float rms_eps,
    float log_freq_base,
    float freq_scale,
    uint32_t rope_mode_u32,
    uint32_t k_dtype_u32,
    uint32_t v_dtype_u32) {
    __shared__ float smem[512];

    const uint32_t lane      = threadIdx.x; // 0..31 (single Wave32)
    const uint32_t head_work = blockIdx.x;
    const uint32_t t         = blockIdx.y;
    if (step_params_dev != nullptr && step_params_dev->n_tokens > 0u && t >= step_params_dev->n_tokens) {
        return;
    }

    const int32_t* bt = (block_table_override != nullptr)
                            ? block_table_override
                            : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const int32_t* wslots = (write_slots_override != nullptr)
                                ? write_slots_override
                                : ((step_params_dev != nullptr) ? step_params_dev->kv_write_slots_dev : nullptr);
    const uint32_t base_pos = (step_params_dev != nullptr) ? step_params_dev->pos : pos_base_fallback;

    const int32_t slot = (wslots != nullptr) ? wslots[t] : static_cast<int32_t>(base_pos + t);
    const int32_t rpos = (positions_dev != nullptr)
                             ? positions_dev[t]
                             : ((slot >= 0) ? slot : static_cast<int32_t>(base_pos + t));

    const uint32_t n_sub       = head_dim >> 5u;
    const uint32_t half_r      = rope_dim >> 1u;
    const float    inv_rd      = -2.0f / static_cast<float>(rope_dim);
    const float    inv_rd_log2 = inv_rd * log_freq_base * 1.44269504088896340736f;

    auto apply_norm_and_rope_smem = [&](const float* norm_w) {
        if (norm_w != nullptr) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                const float x = smem[d];
                ss = fmaf(x, x, ss);
            }
            const float inv_rms = rsqrtf(wave32_sum(ss) / static_cast<float>(head_dim) + rms_eps);
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                smem[d] = (smem[d] * inv_rms) * norm_w[d];
            }
        }
        qkv_wave_lds_fence();
        if (rope_mode_u32 != 2u) {
            for (uint32_t i = lane; i < half_r; i += 32u) {
                float inv_freq = qkv_fast_exp2f(static_cast<float>(i) * inv_rd_log2);
                if (rope_freqs_f32 != nullptr) {
                    inv_freq /= rope_freqs_f32[i];
                }
                const float theta = static_cast<float>(rpos) * freq_scale * inv_freq;
                float       s     = 0.0f;
                float       c     = 0.0f;
                sincosf(theta, &s, &c);
                const uint32_t idx0 = (rope_mode_u32 == 0u) ? i : (i << 1u);
                const uint32_t idx1 = (rope_mode_u32 == 0u) ? (i + half_r) : ((i << 1u) + 1u);
                const float    x0   = smem[idx0];
                const float    x1   = smem[idx1];
                smem[idx0]          = x0 * c - x1 * s;
                smem[idx1]          = x0 * s + x1 * c;
            }
            qkv_wave_lds_fence();
        }
    };

    if (head_work < n_head_q) {
        // Q head: optional Q bias + Q-RMSNorm + RoPE -> q_out_f16
        const uint32_t h_q       = head_work;
        const size_t   base      = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_q) * head_dim;
        if (head_dim == 128u && q_bias_f32 == nullptr) {
            const uint2 raw = reinterpret_cast<const uint2*>(q_in_f16 + base)[lane];
            const uint32_t d0 = lane * 4u;
            smem[d0 + 0u] = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            smem[d0 + 1u] = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.x >> 16u));
            smem[d0 + 2u] = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            smem[d0 + 3u] = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.y >> 16u));
            apply_norm_and_rope_smem(q_norm_w_f32);
            reinterpret_cast<uint2*>(q_out_f16 + base)[lane] = pack_f32x4_to_u16x4(
                smem[d0 + 0u], smem[d0 + 1u], smem[d0 + 2u], smem[d0 + 3u]);
        } else {
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                float val = kv_u16_f16_to_f32(q_in_f16[base + d]);
                if (q_bias_f32 != nullptr) {
                    val += q_bias_f32[bias_base + d];
                }
                smem[d] = val;
            }
            apply_norm_and_rope_smem(q_norm_w_f32);
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                q_out_f16[base + d] = kv_f32_to_u16_f16(smem[d]);
            }
        }
        return;
    }

    if (slot < 0) {
        return; // Padded dummy slot skips KV write
    }

    const uint32_t u_slot      = static_cast<uint32_t>(slot);
    const uint32_t logical_blk = u_slot / kKvBlockSize;
    const uint32_t tok_in_blk  = u_slot % kKvBlockSize;
    const uint32_t bt_idx      = (swa_ring_blocks > 0u) ? (logical_blk % swa_ring_blocks) : logical_blk;
    const uint32_t phys_blk    = static_cast<uint32_t>(bt[bt_idx]);

    if (head_work < n_head_q + n_head_kv) {
        // K head: optional K bias + K-RMSNorm + RoPE + quantize & scatter into paged K pool
        const uint32_t h_kv      = head_work - n_head_q;
        const size_t   base      = (static_cast<size_t>(t) * n_head_kv + h_kv) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_kv) * head_dim;
        const KvDtype  ktype     = static_cast<KvDtype>(k_dtype_u32);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float val = kv_u16_f16_to_f32(k_in_f16[base + d]);
            if (k_bias_f32 != nullptr) {
                val += k_bias_f32[bias_base + d];
            }
            smem[d] = val;
        }
        apply_norm_and_rope_smem(k_norm_w_f32);
        uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(ktype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            kv_quantize_subblock_wave32_dev(ktype, k_head_base, head_dim, tok_in_blk, sb, lane, smem[(sb << 5u) + lane]);
        }
    } else {
        // V head: optional V bias + direct quantize & scatter into paged V pool (no norm, no RoPE)
        const uint32_t h_kv      = head_work - n_head_q - n_head_kv;
        const size_t   base      = (static_cast<size_t>(t) * n_head_kv + h_kv) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_kv) * head_dim;
        const KvDtype  vtype     = static_cast<KvDtype>(v_dtype_u32);
        uint8_t*       v_head_base = v_pool + kv_head_base_offset_dev(vtype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t d = (sb << 5u) + lane;
            float v_val = kv_u16_f16_to_f32(v_in_f16[base + d]);
            if (v_bias_f32 != nullptr) {
                v_val += v_bias_f32[bias_base + d];
            }
            kv_quantize_subblock_wave32_dev(vtype, v_head_base, head_dim, tok_in_blk, sb, lane, v_val);
        }
    }
}

// Fast 4-head/WG (128 threads = 4 independent Wave32s) QKV prep for head_dim == 128:
// Cuts grid launch count by 4x (768 -> 192 WGs) and uses 64-bit uint2 loads/stores for Q, K, and V!
__launch_bounds__(128)
__global__ void k_qkv_prep_4w128(
    const uint16_t* __restrict__ q_in_f16,
    const uint16_t* __restrict__ k_in_f16,
    const uint16_t* __restrict__ v_in_f16,
    uint16_t* __restrict__ q_out_f16,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const float* __restrict__ q_norm_w_f32,
    const float* __restrict__ k_norm_w_f32,
    const float* __restrict__ q_bias_f32,
    const float* __restrict__ k_bias_f32,
    const float* __restrict__ v_bias_f32,
    const float* __restrict__ rope_freqs_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const int32_t* __restrict__ write_slots_override,
    const int32_t* __restrict__ positions_dev,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t total_heads,
    uint32_t rope_dim,
    uint32_t pos_base_fallback,
    uint32_t swa_ring_blocks,
    float rms_eps,
    float log_freq_base,
    float freq_scale,
    uint32_t rope_mode_u32,
    uint32_t k_dtype_u32,
    uint32_t v_dtype_u32) {
    __shared__ float smem_all[4][136];

    const uint32_t wave_id   = threadIdx.x >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t head_work = blockIdx.x * 4u + wave_id;
    const uint32_t t         = blockIdx.y;
    if (head_work >= total_heads) {
        return;
    }
    if (step_params_dev != nullptr && step_params_dev->n_tokens > 0u && t >= step_params_dev->n_tokens) {
        return;
    }

    float* smem = smem_all[wave_id];

    const int32_t* bt = (block_table_override != nullptr)
                            ? block_table_override
                            : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const int32_t* wslots = (write_slots_override != nullptr)
                                ? write_slots_override
                                : ((step_params_dev != nullptr) ? step_params_dev->kv_write_slots_dev : nullptr);
    const uint32_t base_pos = (step_params_dev != nullptr) ? step_params_dev->pos : pos_base_fallback;

    const int32_t slot = (wslots != nullptr) ? wslots[t] : static_cast<int32_t>(base_pos + t);
    const int32_t rpos = (positions_dev != nullptr)
                             ? positions_dev[t]
                             : ((slot >= 0) ? slot : static_cast<int32_t>(base_pos + t));

    const uint32_t half_r      = rope_dim >> 1u;
    const float    inv_rd_log2 = (-2.0f / static_cast<float>(rope_dim)) * log_freq_base * 1.44269504088896340736f;

    auto apply_norm_and_rope_128 = [&](const float* norm_w) __attribute__((always_inline)) {
        if (norm_w != nullptr) {
            float ss = 0.0f;
            #pragma unroll
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                const float x = smem[sb * 32u + lane];
                ss = fmaf(x, x, ss);
            }
            const float inv_rms = rsqrtf(wave32_sum(ss) * (1.0f / 128.0f) + rms_eps);
            #pragma unroll
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                const uint32_t d = sb * 32u + lane;
                smem[d] = (smem[d] * inv_rms) * norm_w[d];
            }
        }
        qkv_wave_lds_fence();
        if (rope_mode_u32 != 2u) {
            for (uint32_t i = lane; i < half_r; i += 32u) {
                float inv_freq = qkv_fast_exp2f(static_cast<float>(i) * inv_rd_log2);
                if (rope_freqs_f32 != nullptr) {
                    inv_freq /= rope_freqs_f32[i];
                }
                const float theta = static_cast<float>(rpos) * freq_scale * inv_freq;
                float       s     = 0.0f;
                float       c     = 0.0f;
                sincosf(theta, &s, &c);
                const uint32_t idx0 = (rope_mode_u32 == 0u) ? i : (i << 1u);
                const uint32_t idx1 = (rope_mode_u32 == 0u) ? (i + half_r) : ((i << 1u) + 1u);
                const float    x0   = smem[idx0];
                const float    x1   = smem[idx1];
                smem[idx0]          = x0 * c - x1 * s;
                smem[idx1]          = x0 * s + x1 * c;
            }
            qkv_wave_lds_fence();
        }
    };

    const uint32_t d0 = lane * 4u;
    if (head_work < n_head_q) {
        if (q_norm_w_f32 == nullptr && q_bias_f32 == nullptr && rope_mode_u32 == 2u && q_out_f16 == q_in_f16) {
            return;
        }
        const uint32_t h_q       = head_work;
        const size_t   base      = (static_cast<size_t>(t) * n_head_q + h_q) * 128u;
        const uint2    raw       = reinterpret_cast<const uint2*>(q_in_f16 + base)[lane];
        float v0 = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        float v1 = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.x >> 16u));
        float v2 = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        float v3 = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.y >> 16u));
        if (q_bias_f32 != nullptr) {
            const float4 b4 = reinterpret_cast<const float4*>(q_bias_f32 + static_cast<size_t>(h_q) * 128u)[lane];
            v0 += b4.x; v1 += b4.y; v2 += b4.z; v3 += b4.w;
        }
        smem[d0 + 0u] = v0; smem[d0 + 1u] = v1; smem[d0 + 2u] = v2; smem[d0 + 3u] = v3;
        apply_norm_and_rope_128(q_norm_w_f32);
        reinterpret_cast<uint2*>(q_out_f16 + base)[lane] = pack_f32x4_to_u16x4(
            smem[d0 + 0u], smem[d0 + 1u], smem[d0 + 2u], smem[d0 + 3u]);
        return;
    }

    if (slot < 0) {
        return;
    }

    const uint32_t u_slot      = static_cast<uint32_t>(slot);
    const uint32_t logical_blk = u_slot / kKvBlockSize;
    const uint32_t tok_in_blk  = u_slot % kKvBlockSize;
    const uint32_t bt_idx      = (swa_ring_blocks > 0u) ? (logical_blk % swa_ring_blocks) : logical_blk;
    const uint32_t phys_blk    = static_cast<uint32_t>(bt[bt_idx]);

    if (head_work < n_head_q + n_head_kv) {
        const uint32_t h_kv  = head_work - n_head_q;
        const size_t   base  = (static_cast<size_t>(t) * n_head_kv + h_kv) * 128u;
        const KvDtype  ktype = static_cast<KvDtype>(k_dtype_u32);
        uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(ktype, n_head_kv, 128u, phys_blk, h_kv);
        if (k_norm_w_f32 == nullptr && rope_mode_u32 == 2u) {
            // NoPE + no K-RMSNorm: bypass LDS completely (direct vectorized copy or quantize like V!)
            if (ktype == KvDtype::F16 && k_bias_f32 == nullptr) {
                reinterpret_cast<uint2*>(k_head_base + static_cast<size_t>(tok_in_blk) * 256u)[lane] =
                    reinterpret_cast<const uint2*>(k_in_f16 + base)[lane];
            } else {
                #pragma unroll
                for (uint32_t sb = 0u; sb < 4u; ++sb) {
                    const uint32_t d = (sb << 5u) + lane;
                    float k_val = kv_u16_f16_to_f32(k_in_f16[base + d]);
                    if (k_bias_f32 != nullptr) {
                        k_val += k_bias_f32[static_cast<size_t>(h_kv) * 128u + d];
                    }
                    kv_quantize_subblock_wave32_dev(ktype, k_head_base, 128u, tok_in_blk, sb, lane, k_val);
                }
            }
            return;
        }
        const uint2    raw   = reinterpret_cast<const uint2*>(k_in_f16 + base)[lane];
        float v0 = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        float v1 = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.x >> 16u));
        float v2 = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        float v3 = kv_u16_f16_to_f32(static_cast<uint16_t>(raw.y >> 16u));
        if (k_bias_f32 != nullptr) {
            const float4 b4 = reinterpret_cast<const float4*>(k_bias_f32 + static_cast<size_t>(h_kv) * 128u)[lane];
            v0 += b4.x; v1 += b4.y; v2 += b4.z; v3 += b4.w;
        }
        smem[d0 + 0u] = v0; smem[d0 + 1u] = v1; smem[d0 + 2u] = v2; smem[d0 + 3u] = v3;
        apply_norm_and_rope_128(k_norm_w_f32);
        if (ktype == KvDtype::F16) {
            reinterpret_cast<uint2*>(k_head_base + static_cast<size_t>(tok_in_blk) * 256u)[lane] =
                pack_f32x4_to_u16x4(smem[d0 + 0u], smem[d0 + 1u], smem[d0 + 2u], smem[d0 + 3u]);
        } else {
            #pragma unroll
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                kv_quantize_subblock_wave32_dev(ktype, k_head_base, 128u, tok_in_blk, sb, lane, smem[(sb << 5u) + lane]);
            }
        }
    } else {
        const uint32_t h_kv  = head_work - n_head_q - n_head_kv;
        const size_t   base  = (static_cast<size_t>(t) * n_head_kv + h_kv) * 128u;
        const KvDtype  vtype = static_cast<KvDtype>(v_dtype_u32);
        uint8_t* v_head_base = v_pool + kv_head_base_offset_dev(vtype, n_head_kv, 128u, phys_blk, h_kv);
        if (vtype == KvDtype::F16 && v_bias_f32 == nullptr) {
            // Direct 64-bit F16 copy from V projection straight into paged V pool (0 FP32 conversion!)
            reinterpret_cast<uint2*>(v_head_base + static_cast<size_t>(tok_in_blk) * 256u)[lane] =
                reinterpret_cast<const uint2*>(v_in_f16 + base)[lane];
        } else {
            #pragma unroll
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                const uint32_t d = (sb << 5u) + lane;
                float v_val = kv_u16_f16_to_f32(v_in_f16[base + d]);
                if (v_bias_f32 != nullptr) {
                    v_val += v_bias_f32[static_cast<size_t>(h_kv) * 128u + d];
                }
                kv_quantize_subblock_wave32_dev(vtype, v_head_base, 128u, tok_in_blk, sb, lane, v_val);
            }
        }
    }
}

__launch_bounds__(32)
__global__ void k_qkv_prep_batched(
    const uint16_t* __restrict__ q_in_f16,
    const uint16_t* __restrict__ k_in_f16,
    const uint16_t* __restrict__ v_in_f16,
    uint16_t* __restrict__ q_out_f16,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const float* __restrict__ q_norm_w_f32,
    const float* __restrict__ k_norm_w_f32,
    const float* __restrict__ q_bias_f32,
    const float* __restrict__ k_bias_f32,
    const float* __restrict__ v_bias_f32,
    const float* __restrict__ rope_freqs_f32,
    const runtime::BatchStepParams* __restrict__ batch_params_dev,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t is_swa_u32,
    float rms_eps,
    float log_freq_base,
    float freq_scale,
    uint32_t rope_mode_u32,
    uint32_t k_dtype_u32,
    uint32_t v_dtype_u32) {
    __shared__ float smem[512];

    const uint32_t lane      = threadIdx.x; // 0..31 (single Wave32)
    const uint32_t head_work = blockIdx.x;
    const uint32_t b         = blockIdx.y;

    const uint32_t rpos   = batch_params_dev->positions[b];
    const uint32_t n_sub  = head_dim >> 5u;
    const uint32_t half_r = rope_dim >> 1u;
    const float    inv_rd = -2.0f / static_cast<float>(rope_dim);

    auto apply_norm_and_rope_smem = [&](const float* norm_w) {
        if (norm_w != nullptr) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                const float x = smem[d];
                ss = fmaf(x, x, ss);
            }
            const float inv_rms = rsqrtf(wave32_sum(ss) / static_cast<float>(head_dim) + rms_eps);
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                smem[d] = (smem[d] * inv_rms) * norm_w[d];
            }
        }
        __syncthreads();
        if (rope_mode_u32 != 2u) {
            for (uint32_t i = lane; i < half_r; i += 32u) {
                float inv_freq = expf(static_cast<float>(i) * inv_rd * log_freq_base);
                if (rope_freqs_f32 != nullptr) {
                    inv_freq /= rope_freqs_f32[i];
                }
                const float theta = static_cast<float>(rpos) * freq_scale * inv_freq;
                float       s        = 0.0f;
                float       c        = 0.0f;
                sincosf(theta, &s, &c);
                const uint32_t idx0 = (rope_mode_u32 == 0u) ? i : (i << 1u);
                const uint32_t idx1 = (rope_mode_u32 == 0u) ? (i + half_r) : ((i << 1u) + 1u);
                const float    x0   = smem[idx0];
                const float    x1   = smem[idx1];
                smem[idx0]          = x0 * c - x1 * s;
                smem[idx1]          = x0 * s + x1 * c;
            }
            __syncthreads();
        }
    };

    if (head_work < n_head_q) {
        const uint32_t h_q       = head_work;
        const size_t   base      = (static_cast<size_t>(b) * n_head_q + h_q) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_q) * head_dim;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float val = kv_u16_f16_to_f32(q_in_f16[base + d]);
            if (q_bias_f32 != nullptr) {
                val += q_bias_f32[bias_base + d];
            }
            smem[d] = val;
        }
        apply_norm_and_rope_smem(q_norm_w_f32);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            q_out_f16[base + d] = kv_f32_to_u16_f16(smem[d]);
        }
        return;
    }

    const int32_t phys_blk_i = (is_swa_u32 != 0u)
                                   ? batch_params_dev->swa_write_pages[b]
                                   : batch_params_dev->full_write_pages[b];
    if (phys_blk_i < 0) {
        return;
    }
    const uint32_t phys_blk   = static_cast<uint32_t>(phys_blk_i);
    const uint32_t tok_in_blk = batch_params_dev->kv_write_offsets[b];

    if (head_work < n_head_q + n_head_kv) {
        const uint32_t h_kv      = head_work - n_head_q;
        const size_t   base      = (static_cast<size_t>(b) * n_head_kv + h_kv) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_kv) * head_dim;
        const KvDtype  ktype     = static_cast<KvDtype>(k_dtype_u32);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float val = kv_u16_f16_to_f32(k_in_f16[base + d]);
            if (k_bias_f32 != nullptr) {
                val += k_bias_f32[bias_base + d];
            }
            smem[d] = val;
        }
        apply_norm_and_rope_smem(k_norm_w_f32);
        uint8_t* k_head_base = k_pool + kv_head_base_offset_dev(ktype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            kv_quantize_subblock_wave32_dev(ktype, k_head_base, head_dim, tok_in_blk, sb, lane, smem[(sb << 5u) + lane]);
        }
    } else {
        const uint32_t h_kv      = head_work - n_head_q - n_head_kv;
        const size_t   base      = (static_cast<size_t>(b) * n_head_kv + h_kv) * head_dim;
        const size_t   bias_base = static_cast<size_t>(h_kv) * head_dim;
        const KvDtype  vtype     = static_cast<KvDtype>(v_dtype_u32);
        uint8_t*       v_head_base = v_pool + kv_head_base_offset_dev(vtype, n_head_kv, head_dim, phys_blk, h_kv);
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t d = (sb << 5u) + lane;
            float v_val = kv_u16_f16_to_f32(v_in_f16[base + d]);
            if (v_bias_f32 != nullptr) {
                v_val += v_bias_f32[bias_base + d];
            }
            kv_quantize_subblock_wave32_dev(vtype, v_head_base, head_dim, tok_in_blk, sb, lane, v_val);
        }
    }
}

core::Status check_hip_launch(const char* name) {
    const hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    std::string msg(name);
    msg += ": ";
    msg += hipGetErrorName(err);
    return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
}

} // namespace

core::Status hip_launch_m_turn(
    const runtime::HipStream& stream,
    const MTurnParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t mturn_flags =
        (params.capture_taps ? 1u : 0u) |
        (params.normalize_residual_in_place ? 2u : 0u) |
        (params.peer_first_order ? 4u : 0u) |
        (params.local_delta_is_f16 ? 8u : 0u) |
        (params.replace_residual ? 16u : 0u);

    auto aligned16 = [](const void* p) noexcept -> bool {
        return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u);
    };
    auto aligned8 = [](const void* p) noexcept -> bool {
        return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u);
    };
    auto aligned4 = [](const void* p) noexcept -> bool {
        return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u);
    };

    if (params.delta_local_q8 != nullptr && params.delta_peer_q8 != nullptr) {
        if (params.x_fp8_out != nullptr) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_m_turn: fused FP8 output is not supported with Q8 peer AllReduce");
        }
        const bool can_fast_q8 =
            (params.H <= kMTurnRegMaxH) &&
            ((params.H & 3u) == 0u) &&
            aligned16(params.residual_f32) &&
            aligned4(params.delta_local_q8) &&
            aligned4(params.delta_peer_q8) &&
            aligned16(params.post_norm_w_f32) &&
            aligned16(params.pre_norm_w_f32) &&
            aligned16(params.tap_out_f32) &&
            aligned8(params.tap_out_f16) &&
            aligned8(params.norm_out_f16);
        if (can_fast_q8) {
            hipLaunchKernelGGL(
                k_m_turn_reg8k_q8,
                dim3(params.T, 1u, 1u),
                dim3(kMTurnRegThreads, 1u, 1u),
                0,
                stream.native_handle(),
                params.residual_f32,
                reinterpret_cast<const uint32_t*>(params.delta_local_q8),
                params.delta_local_q8_scales,
                reinterpret_cast<const uint32_t*>(params.delta_peer_q8),
                params.delta_peer_q8_scales,
                params.post_norm_w_f32,
                static_cast<uint16_t*>(params.tap_out_f16),
                params.tap_out_f32,
                params.pre_norm_w_f32,
                static_cast<uint16_t*>(params.norm_out_f16),
                params.step_params_dev,
                params.wait_signal_dev,
                params.wait_phase_id,
                params.H,
                params.rms_eps,
                mturn_flags);
            return check_hip_launch("k_m_turn_reg8k_q8");
        }
        hipLaunchKernelGGL(
            k_m_turn_q8,
            dim3(params.T, 1u, 1u),
            dim3(kMTurnThreads, 1u, 1u),
            0,
            stream.native_handle(),
            params.residual_f32,
            params.delta_local_q8,
            params.delta_local_q8_scales,
            params.delta_peer_q8,
            params.delta_peer_q8_scales,
            params.post_norm_w_f32,
            static_cast<uint16_t*>(params.tap_out_f16),
            params.tap_out_f32,
            params.pre_norm_w_f32,
            static_cast<uint16_t*>(params.norm_out_f16),
            params.step_params_dev,
            params.wait_signal_dev,
            params.wait_phase_id,
            params.H,
            params.rms_eps,
            mturn_flags);
        return check_hip_launch("k_m_turn_q8");
    }

    const bool delta_aligned = params.local_delta_is_f16 ? aligned8(params.delta_f32) : aligned16(params.delta_f32);
    const bool can_fast_reg8k =
        (params.H <= kMTurnRegMaxH) &&
        ((params.H & 3u) == 0u) &&
        aligned16(params.residual_f32) &&
        delta_aligned &&
        aligned16(params.delta_peer_f32) &&
        aligned8(params.delta_peer_f16) &&
        aligned16(params.post_norm_w_f32) &&
        aligned16(params.pre_norm_w_f32) &&
        aligned16(params.tap_out_f32) &&
        aligned8(params.tap_out_f16) &&
        aligned8(params.norm_out_f16);

    if (params.x_fp8_out != nullptr) {
        if (!can_fast_reg8k || !aligned4(params.x_fp8_out) || !aligned4(params.sx_tok_out)) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "launch_m_turn: fused FP8 output requires H <= 8192 (H % 4 == 0) and aligned buffers");
        }
        if (!is_gfx12_device(stream.device_id())) {
            return core::Status::Error(
                core::ErrorCode::UnsupportedHardware,
                "launch_m_turn: fused FP8 output requires RDNA4 (gfx12) GPU");
        }
        const bool tiled_fp8 = is_gfx12_tiled_act_enabled() && ((params.H & 255u) == 0u);
        if (tiled_fp8) {
            if ((params.H & 31u) != 0u) {
                return core::Status::Error(
                    core::ErrorCode::InvalidArgument,
                    "launch_m_turn: tiled FP8 output requires H % 32 == 0");
            }
            const uint32_t t_pad = gfx12_act_fp8_padded_tokens(params.T);
            hipLaunchKernelGGL(
                (k_m_turn_reg8k<true, true>),
                dim3(t_pad, 1u, 1u),
                dim3(kMTurnRegThreads, 1u, 1u),
                0,
                stream.native_handle(),
                params.residual_f32,
                params.delta_f32,
                params.delta_peer_f32,
                static_cast<const uint16_t*>(params.delta_peer_f16),
                params.post_norm_w_f32,
                static_cast<uint16_t*>(params.tap_out_f16),
                params.tap_out_f32,
                params.pre_norm_w_f32,
                static_cast<uint16_t*>(params.norm_out_f16),
                params.x_fp8_out,
                params.sx_tok_out,
                params.step_params_dev,
                params.wait_signal_dev,
                params.wait_phase_id,
                params.T,
                params.H,
                params.rms_eps,
                mturn_flags);
            return check_hip_launch("k_m_turn_reg8k<true, true>");
        }
        hipLaunchKernelGGL(
            (k_m_turn_reg8k<true, false>),
            dim3(params.T, 1u, 1u),
            dim3(kMTurnRegThreads, 1u, 1u),
            0,
            stream.native_handle(),
            params.residual_f32,
            params.delta_f32,
            params.delta_peer_f32,
            static_cast<const uint16_t*>(params.delta_peer_f16),
            params.post_norm_w_f32,
            static_cast<uint16_t*>(params.tap_out_f16),
            params.tap_out_f32,
            params.pre_norm_w_f32,
            static_cast<uint16_t*>(params.norm_out_f16),
            params.x_fp8_out,
            params.sx_tok_out,
            params.step_params_dev,
            params.wait_signal_dev,
            params.wait_phase_id,
            params.T,
            params.H,
            params.rms_eps,
            mturn_flags);
        return check_hip_launch("k_m_turn_reg8k<true, false>");
    }

    if (can_fast_reg8k) {
        hipLaunchKernelGGL(
            (k_m_turn_reg8k<false, false>),
            dim3(params.T, 1u, 1u),
            dim3(kMTurnRegThreads, 1u, 1u),
            0,
            stream.native_handle(),
            params.residual_f32,
            params.delta_f32,
            params.delta_peer_f32,
            static_cast<const uint16_t*>(params.delta_peer_f16),
            params.post_norm_w_f32,
            static_cast<uint16_t*>(params.tap_out_f16),
            params.tap_out_f32,
            params.pre_norm_w_f32,
            static_cast<uint16_t*>(params.norm_out_f16),
            static_cast<uint8_t*>(nullptr),
            static_cast<float*>(nullptr),
            params.step_params_dev,
            params.wait_signal_dev,
            params.wait_phase_id,
            params.T,
            params.H,
            params.rms_eps,
            mturn_flags);
        return check_hip_launch("k_m_turn_reg8k");
    }

    const bool can_fast_lds8k =
        (params.H <= kMTurnFastMaxH) &&
        ((params.H & 3u) == 0u) &&
        aligned16(params.residual_f32) &&
        delta_aligned &&
        aligned16(params.delta_peer_f32) &&
        aligned8(params.delta_peer_f16) &&
        aligned16(params.post_norm_w_f32) &&
        aligned16(params.pre_norm_w_f32) &&
        aligned16(params.tap_out_f32) &&
        aligned8(params.tap_out_f16) &&
        aligned8(params.norm_out_f16);

    if (can_fast_lds8k) {
        hipLaunchKernelGGL(
            k_m_turn_lds8k,
            dim3(params.T, 1u, 1u),
            dim3(kMTurnThreads, 1u, 1u),
            0,
            stream.native_handle(),
            params.residual_f32,
            params.delta_f32,
            params.delta_peer_f32,
            static_cast<const uint16_t*>(params.delta_peer_f16),
            params.post_norm_w_f32,
            static_cast<uint16_t*>(params.tap_out_f16),
            params.tap_out_f32,
            params.pre_norm_w_f32,
            static_cast<uint16_t*>(params.norm_out_f16),
            params.step_params_dev,
            params.wait_signal_dev,
            params.wait_phase_id,
            params.H,
            params.rms_eps,
            mturn_flags);
        return check_hip_launch("k_m_turn_lds8k");
    }

    hipLaunchKernelGGL(
        k_m_turn,
        dim3(params.T, 1u, 1u),
        dim3(kMTurnThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.residual_f32,
        params.delta_f32,
        params.delta_peer_f32,
        static_cast<const uint16_t*>(params.delta_peer_f16),
        params.post_norm_w_f32,
        static_cast<uint16_t*>(params.tap_out_f16),
        params.tap_out_f32,
        params.pre_norm_w_f32,
        static_cast<uint16_t*>(params.norm_out_f16),
        params.step_params_dev,
        params.wait_signal_dev,
        params.wait_phase_id,
        params.H,
        params.rms_eps,
        mturn_flags);
    return check_hip_launch("k_m_turn");
}

core::Status hip_launch_push_peer_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const bool aligned = ((count & 3ull) == 0ull) &&
                         ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(peer_dst_f32) & 15u) == 0u);
    if (aligned) {
        const uint64_t n4   = count >> 2u;
        const uint32_t grid = static_cast<uint32_t>((n4 + 255ull) / 256ull);
        hipLaunchKernelGGL(
            k_push_peer_f32_vec4,
            dim3(grid, 1u, 1u),
            dim3(256u, 1u, 1u),
            0,
            stream.native_handle(),
            reinterpret_cast<const float4*>(src_f32),
            reinterpret_cast<float4*>(peer_dst_f32),
            n4);
        return check_hip_launch("k_push_peer_f32_vec4");
    }
    const uint32_t grid = static_cast<uint32_t>((count + 255ull) / 256ull);
    hipLaunchKernelGGL(
        k_push_peer_f32_scalar,
        dim3(grid, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        src_f32,
        peer_dst_f32,
        count);
    return check_hip_launch("k_push_peer_f32_scalar");
}

core::Status hip_launch_push_peer_f32_to_f16(
    const runtime::HipStream& stream,
    const float* src_f32,
    void* peer_dst_f16,
    uint64_t count) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const bool aligned = ((count & 7ull) == 0ull) &&
                         ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(peer_dst_f16) & 15u) == 0u);
    if (aligned) {
        const uint64_t n8   = count >> 3u;
        const uint32_t grid = static_cast<uint32_t>((n8 + 255ull) / 256ull);
        hipLaunchKernelGGL(
            k_push_peer_f32_to_f16_vec8,
            dim3(grid, 1u, 1u),
            dim3(256u, 1u, 1u),
            0,
            stream.native_handle(),
            reinterpret_cast<const float4*>(src_f32),
            reinterpret_cast<uint4*>(peer_dst_f16),
            n8);
        return check_hip_launch("k_push_peer_f32_to_f16_vec8");
    }
    const uint32_t grid = static_cast<uint32_t>((count + 255ull) / 256ull);
    hipLaunchKernelGGL(
        k_push_peer_f32_to_f16_scalar,
        dim3(grid, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        src_f32,
        static_cast<uint16_t*>(peer_dst_f16),
        count);
    return check_hip_launch("k_push_peer_f32_to_f16_scalar");
}

core::Status hip_launch_push_peer_q8(
    const runtime::HipStream& stream,
    const PushPeerQ8Params& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint64_t total_wgs = (params.count + 4095ull) >> 12u;
    uint64_t       grid64    = total_wgs;
    if (params.max_grid_wgs > 0u && grid64 > static_cast<uint64_t>(params.max_grid_wgs)) {
        grid64 = static_cast<uint64_t>(params.max_grid_wgs);
    }
    if (grid64 > 65535ull) {
        grid64 = 65535ull;
    }
    const bool local_vec16 =
        (params.local_dst_q == nullptr) ||
        (((reinterpret_cast<uintptr_t>(params.local_dst_q) & 15u) == 0u) &&
         ((reinterpret_cast<uintptr_t>(params.local_dst_scales) & 15u) == 0u));
    const bool peer_vec16 =
        (params.peer_dst_q == nullptr) ||
        (((reinterpret_cast<uintptr_t>(params.peer_dst_q) & 15u) == 0u) &&
         ((reinterpret_cast<uintptr_t>(params.peer_dst_scales) & 15u) == 0u));
    const uint32_t vec16_flags = (local_vec16 ? 1u : 0u) | (peer_vec16 ? 2u : 0u);

    hipLaunchKernelGGL(
        k_q8_quant_and_push_peer,
        dim3(static_cast<uint32_t>(grid64), 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        params.src_f32,
        params.local_dst_q,
        params.local_dst_scales,
        params.peer_dst_q,
        params.peer_dst_scales,
        params.count,
        vec16_flags);
    return check_hip_launch("k_q8_quant_and_push_peer");
}

core::Status hip_launch_push_peer_and_signal_f32(
    const runtime::HipStream& stream,
    const float* src_f32,
    float* peer_dst_f32,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
    if (count == 0u) {
        return hip_launch_signal_peer_u64(stream, peer_signal_dev, step_params_dev, phase_id);
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const bool aligned = ((count & 3ull) == 0ull) &&
                         ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(peer_dst_f32) & 15u) == 0u);
    if (aligned) {
        const uint64_t n4   = count >> 2u;
        const uint32_t grid = static_cast<uint32_t>((n4 + 255ull) / 256ull);
        hipLaunchKernelGGL(
            k_push_peer_and_signal_f32_vec4,
            dim3(grid, 1u, 1u),
            dim3(256u, 1u, 1u),
            0,
            stream.native_handle(),
            reinterpret_cast<const float4*>(src_f32),
            reinterpret_cast<float4*>(peer_dst_f32),
            n4,
            local_done_counter_dev,
            peer_signal_dev,
            step_params_dev,
            phase_id);
        return check_hip_launch("k_push_peer_and_signal_f32_vec4");
    }
    const uint32_t grid = static_cast<uint32_t>((count + 255ull) / 256ull);
    hipLaunchKernelGGL(
        k_push_peer_and_signal_f32_scalar,
        dim3(grid, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        src_f32,
        peer_dst_f32,
        count,
        local_done_counter_dev,
        peer_signal_dev,
        step_params_dev,
        phase_id);
    return check_hip_launch("k_push_peer_and_signal_f32_scalar");
}

core::Status hip_launch_push_peer_and_signal_f32_to_f16(
    const runtime::HipStream& stream,
    const float* src_f32,
    void* peer_dst_f16,
    uint64_t count,
    uint32_t* local_done_counter_dev,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
    if (count == 0u) {
        return hip_launch_signal_peer_u64(stream, peer_signal_dev, step_params_dev, phase_id);
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const bool aligned = ((count & 7ull) == 0ull) &&
                         ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(peer_dst_f16) & 15u) == 0u);
    if (aligned) {
        const uint64_t n8   = count >> 3u;
        const uint32_t grid = static_cast<uint32_t>((n8 + 255ull) / 256ull);
        hipLaunchKernelGGL(
            k_push_peer_and_signal_f32_to_f16_vec8,
            dim3(grid, 1u, 1u),
            dim3(256u, 1u, 1u),
            0,
            stream.native_handle(),
            reinterpret_cast<const float4*>(src_f32),
            reinterpret_cast<uint4*>(peer_dst_f16),
            n8,
            local_done_counter_dev,
            peer_signal_dev,
            step_params_dev,
            phase_id);
        return check_hip_launch("k_push_peer_and_signal_f32_to_f16_vec8");
    }
    const uint32_t grid = static_cast<uint32_t>((count + 255ull) / 256ull);
    hipLaunchKernelGGL(
        k_push_peer_and_signal_f32_to_f16_scalar,
        dim3(grid, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        src_f32,
        static_cast<uint16_t*>(peer_dst_f16),
        count,
        local_done_counter_dev,
        peer_signal_dev,
        step_params_dev,
        phase_id);
    return check_hip_launch("k_push_peer_and_signal_f32_to_f16_scalar");
}

core::Status hip_launch_signal_peer_u64(
    const runtime::HipStream& stream,
    uint64_t* peer_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_signal_peer_u64,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        peer_signal_dev,
        step_params_dev,
        phase_id);
    return check_hip_launch("k_signal_peer_u64");
}

core::Status hip_launch_wait_peer_signal_u64(
    const runtime::HipStream& stream,
    const uint64_t* local_signal_dev,
    const runtime::StepParams* step_params_dev,
    uint32_t phase_id) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_wait_peer_signal_u64,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        const_cast<uint64_t*>(local_signal_dev),
        step_params_dev,
        phase_id);
    return check_hip_launch("k_wait_peer_signal_u64");
}

core::Status hip_launch_dense_stream_wait_dma(
    const runtime::HipStream& stream,
    const uint64_t* dma_done_dev,
    const uint64_t* target_seq_dev) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_dense_stream_wait_dma,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        const_cast<uint64_t*>(dma_done_dev),
        const_cast<uint64_t*>(target_seq_dev));
    return check_hip_launch("k_dense_stream_wait_dma");
}

core::Status hip_launch_dense_stream_signal_compute(
    const runtime::HipStream& stream,
    uint64_t* comp_done_dev,
    const uint64_t* target_seq_dev) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_dense_stream_signal_compute,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        comp_done_dev,
        const_cast<uint64_t*>(target_seq_dev));
    return check_hip_launch("k_dense_stream_signal_compute");
}

core::Status hip_launch_logit_scale_softcap(
    const runtime::HipStream& stream,
    float* logits_f32,
    uint32_t T,
    uint32_t vocab_local,
    float logit_scale,
    float softcap) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint64_t total       = static_cast<uint64_t>(T) * static_cast<uint64_t>(vocab_local);
    const uint64_t total_vec4  = (total + 3ull) >> 2u;
    const uint32_t grid        = static_cast<uint32_t>((total_vec4 + 255ull) / 256ull);
    const float    inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    hipLaunchKernelGGL(
        k_logit_scale_softcap,
        dim3(grid, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        logits_f32,
        total,
        logit_scale,
        softcap,
        inv_softcap);
    return check_hip_launch("k_logit_scale_softcap");
}

core::Status hip_launch_qkv_prep(
    const runtime::HipStream& stream,
    const QkvPrepParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t rdim          = (params.rope_dim == 0u) ? params.head_dim : params.rope_dim;
    const uint32_t total_heads   = params.n_head_q + 2u * params.n_head_kv;
    const float    log_freq_base = std::log(params.freq_base);
    if (params.head_dim == 128u && total_heads >= 4u) {
        const uint32_t grid_x = (total_heads + 3u) >> 2u;
        hipLaunchKernelGGL(
            k_qkv_prep_4w128,
            dim3(grid_x, params.T, 1u),
            dim3(128u, 1u, 1u),
            0,
            stream.native_handle(),
            static_cast<const uint16_t*>(params.q_in_f16),
            static_cast<const uint16_t*>(params.k_in_f16),
            static_cast<const uint16_t*>(params.v_in_f16),
            static_cast<uint16_t*>(params.q_out_f16),
            static_cast<uint8_t*>(params.k_pool),
            static_cast<uint8_t*>(params.v_pool),
            params.q_norm_w_f32,
            params.k_norm_w_f32,
            params.q_bias_f32,
            params.k_bias_f32,
            params.v_bias_f32,
            params.rope_freqs_f32,
            params.step_params_dev,
            params.block_table_dev,
            params.write_slots_dev,
            params.positions_dev,
            params.n_head_q,
            params.n_head_kv,
            total_heads,
            rdim,
            params.pos_base,
            params.swa_ring_blocks,
            params.rms_eps,
            log_freq_base,
            params.freq_scale,
            static_cast<uint32_t>(params.rope_mode),
            static_cast<uint32_t>(params.k_dtype),
            static_cast<uint32_t>(params.v_dtype));
        return check_hip_launch("k_qkv_prep_4w128");
    }
    hipLaunchKernelGGL(
        k_qkv_prep,
        dim3(total_heads, params.T, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const uint16_t*>(params.q_in_f16),
        static_cast<const uint16_t*>(params.k_in_f16),
        static_cast<const uint16_t*>(params.v_in_f16),
        static_cast<uint16_t*>(params.q_out_f16),
        static_cast<uint8_t*>(params.k_pool),
        static_cast<uint8_t*>(params.v_pool),
        params.q_norm_w_f32,
        params.k_norm_w_f32,
        params.q_bias_f32,
        params.k_bias_f32,
        params.v_bias_f32,
        params.rope_freqs_f32,
        params.step_params_dev,
        params.block_table_dev,
        params.write_slots_dev,
        params.positions_dev,
        params.n_head_q,
        params.n_head_kv,
        params.head_dim,
        rdim,
        params.pos_base,
        params.swa_ring_blocks,
        params.rms_eps,
        log_freq_base,
        params.freq_scale,
        static_cast<uint32_t>(params.rope_mode),
        static_cast<uint32_t>(params.k_dtype),
        static_cast<uint32_t>(params.v_dtype));
    return check_hip_launch("k_qkv_prep");
}

core::Status hip_launch_qkv_prep_batched(
    const runtime::HipStream& stream,
    const QkvPrepBatchedParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t rdim          = (params.rope_dim == 0u) ? params.head_dim : params.rope_dim;
    const uint32_t total_heads   = params.n_head_q + 2u * params.n_head_kv;
    const float    log_freq_base = std::log(params.freq_base);
    hipLaunchKernelGGL(
        k_qkv_prep_batched,
        dim3(total_heads, params.B, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const uint16_t*>(params.q_in_f16),
        static_cast<const uint16_t*>(params.k_in_f16),
        static_cast<const uint16_t*>(params.v_in_f16),
        static_cast<uint16_t*>(params.q_out_f16),
        static_cast<uint8_t*>(params.k_pool),
        static_cast<uint8_t*>(params.v_pool),
        params.q_norm_w_f32,
        params.k_norm_w_f32,
        params.q_bias_f32,
        params.k_bias_f32,
        params.v_bias_f32,
        params.rope_freqs_f32,
        params.batch_params_dev,
        params.n_head_q,
        params.n_head_kv,
        params.head_dim,
        rdim,
        params.is_swa ? 1u : 0u,
        params.rms_eps,
        log_freq_base,
        params.freq_scale,
        static_cast<uint32_t>(params.rope_mode),
        static_cast<uint32_t>(params.k_dtype),
        static_cast<uint32_t>(params.v_dtype));
    return check_hip_launch("k_qkv_prep_batched");
}

namespace {

constexpr uint32_t kLoopRankTile = 64u;

__launch_bounds__(kMTurnThreads)
__global__ void k_loop_iter_condition(
    float* __restrict__ residual_f32,
    float* __restrict__ save_entry_f32,
    const float* __restrict__ entry_f32,
    float* __restrict__ scratch_x_f32,
    const float* __restrict__ mix_vec_f32,
    float mix_scalar,
    const float* __restrict__ iter_norm_w_f32,
    const float* __restrict__ scale_vec_f32,
    float scale_scalar,
    const float* __restrict__ down_w_f32,
    const float* __restrict__ up_w_f32,
    uint32_t rank,
    const float* __restrict__ pre_norm_w_f32,
    uint16_t* __restrict__ norm_out_f16,
    uint32_t H,
    float rms_eps,
    float iter_rms_eps) {
    __shared__ float s_wave[kMTurnWaves];
    __shared__ float s_z[kLoopRankTile];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const size_t   row_off = static_cast<size_t>(t) * static_cast<size_t>(H);
    const float    inv_h   = 1.0f / static_cast<float>(H);

    // 1. Optional loop-entry snapshot before iter 0 conditioning
    if (save_entry_f32 != nullptr) {
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            save_entry_f32[row_off + h] = residual_f32[row_off + h];
        }
        __syncthreads();
    }

    // 2. Optional residual input mixing: x = (1 - a) * x + a * entry
    if (entry_f32 != nullptr && (mix_vec_f32 != nullptr || mix_scalar != 0.0f)) {
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float a = (mix_vec_f32 != nullptr) ? mix_vec_f32[h] : mix_scalar;
            const float x = residual_f32[row_off + h];
            const float e = entry_f32[row_off + h];
            residual_f32[row_off + h] = fmaf(a, e - x, x);
        }
        __syncthreads();
    }

    // 3. Optional per-iteration RMSNorm gain
    if (iter_norm_w_f32 != nullptr) {
        float ss = 0.0f;
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float x = residual_f32[row_off + h];
            ss = fmaf(x, x, ss);
        }
        const float sum_ss  = block256_sum_deterministic(ss, s_wave);
        const float inv_rms = rsqrtf(sum_ss * inv_h + iter_rms_eps);
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            residual_f32[row_off + h] = (residual_f32[row_off + h] * inv_rms) * iter_norm_w_f32[h];
        }
        __syncthreads();
    }

    // 4. Optional per-iteration residual scaling
    if (scale_vec_f32 != nullptr || scale_scalar != 1.0f) {
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            const float sc = (scale_vec_f32 != nullptr) ? scale_vec_f32[h] : scale_scalar;
            residual_f32[row_off + h] *= sc;
        }
        __syncthreads();
    }

    // 5. Optional per-iteration low-rank residual adapter: x += up(down(x))
    if (down_w_f32 != nullptr && up_w_f32 != nullptr && scratch_x_f32 != nullptr && rank > 0u) {
        for (uint32_t h = tid; h < H; h += kMTurnThreads) {
            scratch_x_f32[row_off + h] = residual_f32[row_off + h];
        }
        __syncthreads();

        const uint32_t wave_id = tid >> 5u;
        const uint32_t lane    = tid & 31u;
        for (uint32_t r0 = 0u; r0 < rank; r0 += kLoopRankTile) {
            const uint32_t tile_r = (rank - r0 < kLoopRankTile) ? (rank - r0) : kLoopRankTile;
            for (uint32_t dr = wave_id; dr < tile_r; dr += kMTurnWaves) {
                const uint32_t r = r0 + dr;
                const float* drow = down_w_f32 + static_cast<size_t>(r) * static_cast<size_t>(H);
                float acc = 0.0f;
                for (uint32_t h = lane; h < H; h += 32u) {
                    acc = fmaf(drow[h], scratch_x_f32[row_off + h], acc);
                }
                const float sum = wave32_sum(acc);
                if (lane == 0u) {
                    s_z[dr] = sum;
                }
            }
            __syncthreads();

            for (uint32_t h = tid; h < H; h += kMTurnThreads) {
                const float* urow = up_w_f32 + static_cast<size_t>(h) * static_cast<size_t>(rank) + r0;
                float delta = 0.0f;
                for (uint32_t dr = 0u; dr < tile_r; ++dr) {
                    delta = fmaf(urow[dr], s_z[dr], delta);
                }
                residual_f32[row_off + h] += delta;
            }
            __syncthreads();
        }
    }

    // 6. Optional fused pre-attention RMSNorm -> FP16 for next looped layer
    if (norm_out_f16 != nullptr) {
        if (pre_norm_w_f32 != nullptr) {
            float ss_pre = 0.0f;
            for (uint32_t h = tid; h < H; h += kMTurnThreads) {
                const float x = residual_f32[row_off + h];
                ss_pre = fmaf(x, x, ss_pre);
            }
            const float sum_pre     = block256_sum_deterministic(ss_pre, s_wave);
            const float inv_rms_pre = rsqrtf(sum_pre * inv_h + rms_eps);
            for (uint32_t h = tid; h < H; h += kMTurnThreads) {
                const float x = residual_f32[row_off + h];
                norm_out_f16[row_off + h] = kv_f32_to_u16_f16((x * inv_rms_pre) * pre_norm_w_f32[h]);
            }
        } else {
            for (uint32_t h = tid; h < H; h += kMTurnThreads) {
                norm_out_f16[row_off + h] = kv_f32_to_u16_f16(residual_f32[row_off + h]);
            }
        }
    }
}

} // namespace

core::Status hip_launch_loop_iter_condition(
    const runtime::HipStream& stream,
    const LoopIterConditionParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_loop_iter_condition,
        dim3(params.T, 1u, 1u),
        dim3(kMTurnThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.residual_f32,
        params.save_entry_f32,
        params.entry_f32,
        params.scratch_x_f32,
        params.mix_vec_f32,
        params.mix_scalar,
        params.iter_norm_w_f32,
        params.scale_vec_f32,
        params.scale_scalar,
        params.down_w_f32,
        params.up_w_f32,
        params.rank,
        params.pre_norm_w_f32,
        static_cast<uint16_t*>(params.norm_out_f16),
        params.H,
        params.rms_eps,
        params.iter_rms_eps);
    return check_hip_launch("k_loop_iter_condition");
}

namespace {
__launch_bounds__(256)
__global__ void k_swiglu_mul_f16(
    uint16_t* __restrict__ gate_inout_f16,
    const uint16_t* __restrict__ up_f16,
    uint64_t count) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
         idx < count;
         idx += stride) {
        const float g      = kv_u16_f16_to_f32(gate_inout_f16[idx]);
        const float u      = kv_u16_f16_to_f32(up_f16[idx]);
        const float silu_g = g / (1.0f + expf(-g));
        gate_inout_f16[idx] = kv_f32_to_u16_f16(silu_g * u);
    }
}

__launch_bounds__(32)
__global__ void k_fused_ops_preload_nop() {}
} // namespace

core::Status hip_launch_swiglu_mul_f16(
    const runtime::HipStream& stream,
    void* gate_inout_f16,
    const void* up_f16,
    uint64_t count) {
    if (count == 0u) {
        return core::Status::Ok();
    }
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint64_t blocks = (count + 255ull) >> 8u;
    const uint32_t grid_x = static_cast<uint32_t>((blocks > 65535ull) ? 65535ull : blocks);
    hipLaunchKernelGGL(
        k_swiglu_mul_f16,
        dim3(grid_x, 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<uint16_t*>(gate_inout_f16),
        static_cast<const uint16_t*>(up_f16),
        count);
    return check_hip_launch("k_swiglu_mul_f16");
}

core::Status hip_preload_fused_ops_module(const runtime::HipStream& stream) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_fused_ops_preload_nop,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle());
    return check_hip_launch("k_fused_ops_preload_nop");
}

} // namespace valinor::engine::kernels::detail
