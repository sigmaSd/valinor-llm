#include "kv_device_helpers.cuh"
#include "tp_sampler_internal.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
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

constexpr uint32_t kTpThreads = 256u;
constexpr uint32_t kTpWaves   = kTpThreads / 32u;

__device__ __forceinline__ void tp_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float tp_fast_exp2f(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __ocml_native_exp2_f32(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float tp_fast_tanh_f32(float z) {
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

// Exact Philox4x32-10 RNG on GPU (bit-identical to philox_uniform_f32_cpu)
__device__ __forceinline__ float philox_uniform_f32_dev(
    uint64_t seed,
    uint64_t counter,
    uint32_t sub_idx,
    uint32_t extra = 0u) {
    constexpr uint32_t kMul0  = 0xD2511F53u;
    constexpr uint32_t kMul1  = 0xCD9E8D57u;
    constexpr uint32_t kWeyl0 = 0x9E3779B9u;
    constexpr uint32_t kWeyl1 = 0xBB67AE85u;

    uint32_t c0 = static_cast<uint32_t>(counter & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32u);
    uint32_t c2 = sub_idx;
    uint32_t c3 = extra;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32u);

    #pragma unroll
    for (uint32_t r = 0u; r < 10u; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(kMul0) * static_cast<uint64_t>(c0);
        const uint64_t p1  = static_cast<uint64_t>(kMul1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFull);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kWeyl0;
        k1 += kWeyl1;
    }
    return (static_cast<float>(c0 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ bool vtopk_better_dev(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

__device__ __forceinline__ float block256_sum_det(float v, float* s_wave) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float    wsum    = wave32_sum(v);
    if (lane == 0u) {
        s_wave[wave_id] = wsum;
    }
    tp_lds_barrier();
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kTpWaves; ++w) {
        tot += s_wave[w];
    }
    tp_lds_barrier();
    return tot;
}

__device__ __forceinline__ float block256_max_det(float v, float* s_wave) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const float    wmax    = wave32_max(v);
    if (lane == 0u) {
        s_wave[wave_id] = wmax;
    }
    tp_lds_barrier();
    float tot = -INFINITY;
    #pragma unroll
    for (uint32_t w = 0u; w < kTpWaves; ++w) {
        tot = fmaxf(tot, s_wave[w]);
    }
    tp_lds_barrier();
    return tot;
}

// Parallel 512-element bitonic sort in LDS (strict descending (val, -id) order) using 256 threads.
__device__ __forceinline__ void bitonic_sort_512_desc(float* s_val, int32_t* s_id) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t k_shift = 1u; k_shift <= 9u; ++k_shift) {
        const uint32_t k = 1u << k_shift;
        for (int32_t j_shift = static_cast<int32_t>(k_shift) - 1; j_shift >= 0; --j_shift) {
            const uint32_t j        = 1u << static_cast<uint32_t>(j_shift);
            const uint32_t block_id = tid >> static_cast<uint32_t>(j_shift);
            const uint32_t in_block = tid & (j - 1u);
            const uint32_t i        = (block_id << (static_cast<uint32_t>(j_shift) + 1u)) | in_block;
            const uint32_t ixj      = i + j;
            const bool     desc     = ((i & k) == 0u);

            const float   vi       = s_val[i];
            const int32_t idi      = s_id[i];
            const float   vj       = s_val[ixj];
            const int32_t idj      = s_id[ixj];
            const bool    i_better = vtopk_better_dev(vi, idi, vj, idj);
            if (desc ? !i_better : i_better) {
                s_val[i]   = vj;
                s_id[i]    = idj;
                s_val[ixj] = vi;
                s_id[ixj]  = idi;
            }
            tp_lds_barrier();
        }
    }
}

// Parallel 256-element bitonic sort in LDS (strict descending (val, -id) order) using 256 threads.
__device__ __forceinline__ void bitonic_sort_256_desc(float* s_val, int32_t* s_id) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t k_shift = 1u; k_shift <= 8u; ++k_shift) {
        const uint32_t k = 1u << k_shift;
        for (int32_t j_shift = static_cast<int32_t>(k_shift) - 1; j_shift >= 0; --j_shift) {
            if (tid < 128u) {
                const uint32_t j        = 1u << static_cast<uint32_t>(j_shift);
                const uint32_t block_id = tid >> static_cast<uint32_t>(j_shift);
                const uint32_t in_block = tid & (j - 1u);
                const uint32_t i        = (block_id << (static_cast<uint32_t>(j_shift) + 1u)) | in_block;
                const uint32_t ixj      = i + j;
                const bool     desc     = ((i & k) == 0u);

                const float   vi       = s_val[i];
                const int32_t idi      = s_id[i];
                const float   vj       = s_val[ixj];
                const int32_t idj      = s_id[ixj];
                const bool    i_better = vtopk_better_dev(vi, idi, vj, idj);
                if (desc ? !i_better : i_better) {
                    s_val[i]   = vj;
                    s_id[i]    = idj;
                    s_val[ixj] = vi;
                    s_id[ixj]  = idi;
                }
            }
            tp_lds_barrier();
        }
    }
}

__device__ __forceinline__ float read_tp_partial_elem(
    const void* ptr,
    uint64_t idx,
    uint32_t is_fp16) {
    if (is_fp16 != 0u) {
        return kv_u16_f16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    }
    return static_cast<const float*>(ptr)[idx];
}

// ---------------------------------------------------------------------------
// 1. tp_add_peer (elementwise path when post_norm_w == nullptr)
// ---------------------------------------------------------------------------
__launch_bounds__(kTpThreads)
__global__ void k_tp_add_peer_elem(
    const void* __restrict__ local_partial,
    const void* __restrict__ peer_partial,
    const void* const* __restrict__ peer_ptrs,
    float* __restrict__ residual_f32,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint32_t world_size,
    uint64_t total_elems,
    uint32_t is_fp16) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * kTpThreads + static_cast<uint64_t>(threadIdx.x);
    if (idx >= total_elems) {
        return;
    }
    float acc = 0.0f;
    if (peer_ptrs != nullptr) {
        for (uint32_t r = 0u; r < world_size; ++r) {
            acc += read_tp_partial_elem(peer_ptrs[r], idx, is_fp16);
        }
    } else {
        acc = read_tp_partial_elem(local_partial, idx, is_fp16) +
              read_tp_partial_elem(peer_partial, idx, is_fp16);
    }
    if (residual_f32 != nullptr) {
        acc = residual_f32[idx] + acc;
        residual_f32[idx] = acc;
    }
    if (out_f32 != nullptr) {
        out_f32[idx] = acc;
    }
    if (out_f16 != nullptr) {
        out_f16[idx] = kv_f32_to_u16_f16(acc);
    }
}

// ---------------------------------------------------------------------------
// 1b. tp_add_peer with fused post-norm + residual add
// ---------------------------------------------------------------------------
__launch_bounds__(kTpThreads)
__global__ void k_tp_add_peer_postnorm(
    const void* __restrict__ local_partial,
    const void* __restrict__ peer_partial,
    const void* const* __restrict__ peer_ptrs,
    const float* __restrict__ post_norm_w,
    float* __restrict__ residual_f32,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint32_t world_size,
    uint32_t H,
    float rms_eps,
    uint32_t is_fp16) {
    __shared__ float s_wave[kTpWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint64_t row_off = static_cast<uint64_t>(t) * static_cast<uint64_t>(H);

    // Pass 1: sum ranks and accumulate sum-of-squares
    float ss = 0.0f;
    for (uint32_t h = tid; h < H; h += kTpThreads) {
        const uint64_t idx = row_off + h;
        float acc = 0.0f;
        if (peer_ptrs != nullptr) {
            for (uint32_t r = 0u; r < world_size; ++r) {
                acc += read_tp_partial_elem(peer_ptrs[r], idx, is_fp16);
            }
        } else {
            acc = read_tp_partial_elem(local_partial, idx, is_fp16) +
                  read_tp_partial_elem(peer_partial, idx, is_fp16);
        }
        ss = fmaf(acc, acc, ss);
    }
    const float sum_ss  = block256_sum_det(ss, s_wave);
    const float inv_rms = rsqrtf(sum_ss / static_cast<float>(H) + rms_eps);

    // Pass 2: normalize, add residual, emit outputs (partials hot in L1/L2 cache)
    for (uint32_t h = tid; h < H; h += kTpThreads) {
        const uint64_t idx = row_off + h;
        float acc = 0.0f;
        if (peer_ptrs != nullptr) {
            for (uint32_t r = 0u; r < world_size; ++r) {
                acc += read_tp_partial_elem(peer_ptrs[r], idx, is_fp16);
            }
        } else {
            acc = read_tp_partial_elem(local_partial, idx, is_fp16) +
                  read_tp_partial_elem(peer_partial, idx, is_fp16);
        }
        float v = (acc * inv_rms) * post_norm_w[h];
        if (residual_f32 != nullptr) {
            v = residual_f32[idx] + v;
            residual_f32[idx] = v;
        }
        if (out_f32 != nullptr) {
            out_f32[idx] = v;
        }
        if (out_f16 != nullptr) {
            out_f16[idx] = kv_f32_to_u16_f16(v);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. k_apply_grammar_bitmask (1 workgroup per token t, split-row TP safe)
// ---------------------------------------------------------------------------
__launch_bounds__(kTpThreads)
__global__ void k_apply_grammar_bitmask(
    float* __restrict__ logits_f32,
    const uint32_t* __restrict__ bitmask_override,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t vocab_local,
    uint32_t vocab_offset,
    uint32_t vocab_total,
    uint32_t bitmask_stride_words) {
    __shared__ uint32_t s_wave_or[kTpWaves];

    if (step_params_dev != nullptr && step_params_dev->use_grammar_mask == 0u) {
        return;
    }
    const uint32_t* mask_base = (bitmask_override != nullptr)
                                    ? bitmask_override
                                    : ((step_params_dev != nullptr) ? step_params_dev->grammar_mask_dev : nullptr);
    if (mask_base == nullptr) {
        return;
    }

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const size_t    mask_off  = (bitmask_stride_words > 0u) ? (static_cast<size_t>(t) * bitmask_stride_words) : 0u;
    const uint32_t* mask_row  = mask_base + mask_off;
    const uint32_t  eff_total = (vocab_total > 0u) ? vocab_total : (vocab_offset + vocab_local);
    const uint32_t  n_words   = (eff_total + 31u) >> 5u;
    const uint32_t  rem_bits  = eff_total & 31u;

    // Check if at least one token is allowed across [0, eff_total)
    uint32_t local_or = 0u;
    for (uint32_t w = tid; w < n_words; w += kTpThreads) {
        uint32_t word = mask_row[w];
        if (rem_bits > 0u && w + 1u == n_words) {
            word &= ((1u << rem_bits) - 1u);
        }
        local_or |= word;
    }
    local_or |= __shfl_xor(local_or, 16);
    local_or |= __shfl_xor(local_or, 8);
    local_or |= __shfl_xor(local_or, 4);
    local_or |= __shfl_xor(local_or, 2);
    local_or |= __shfl_xor(local_or, 1);
    if (lane == 0u) {
        s_wave_or[wave_id] = local_or;
    }
    __syncthreads();

    uint32_t any_allowed = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < kTpWaves; ++w) {
        any_allowed |= s_wave_or[w];
    }
    if (any_allowed == 0u) {
        return; // Degenerate all-zero mask: preserve logits safely without NaN
    }

    float* row = logits_f32 + static_cast<size_t>(t) * vocab_local;
    for (uint32_t v = tid; v < vocab_local; v += kTpThreads) {
        const uint32_t gtok = vocab_offset + v;
        const uint32_t word = mask_row[gtok >> 5u];
        if (((word >> (gtok & 31u)) & 1u) == 0u) {
            row[v] = -INFINITY;
        }
    }
}

__launch_bounds__(kTpThreads)
__global__ void k_apply_grammar_bitmask_batched(
    float* __restrict__ logits_f32,
    const runtime::BatchStepParams* __restrict__ batch_params_dev,
    uint32_t vocab_local,
    uint32_t vocab_offset,
    uint32_t vocab_total) {
    __shared__ uint32_t s_wave_or[kTpWaves];

    if (batch_params_dev == nullptr ||
        batch_params_dev->sample_meta_dev == nullptr ||
        batch_params_dev->grammar_masks_dev == nullptr) {
        return;
    }

    const uint32_t b = blockIdx.x;
    const runtime::BatchSlotSampleMeta& meta = batch_params_dev->sample_meta_dev[b];
    if (meta.use_grammar_mask == 0u) {
        return;
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint32_t* mask_row  = batch_params_dev->grammar_masks_dev + meta.grammar_offset_u32;
    const uint32_t  eff_total = (vocab_total > 0u) ? vocab_total : (vocab_offset + vocab_local);
    const uint32_t  n_words   = (eff_total + 31u) >> 5u;
    const uint32_t  rem_bits  = eff_total & 31u;

    uint32_t local_or = 0u;
    for (uint32_t w = tid; w < n_words; w += kTpThreads) {
        uint32_t word = mask_row[w];
        if (rem_bits > 0u && w + 1u == n_words) {
            word &= ((1u << rem_bits) - 1u);
        }
        local_or |= word;
    }
    local_or |= __shfl_xor(local_or, 16);
    local_or |= __shfl_xor(local_or, 8);
    local_or |= __shfl_xor(local_or, 4);
    local_or |= __shfl_xor(local_or, 2);
    local_or |= __shfl_xor(local_or, 1);
    if (lane == 0u) {
        s_wave_or[wave_id] = local_or;
    }
    __syncthreads();

    uint32_t any_allowed = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < kTpWaves; ++w) {
        any_allowed |= s_wave_or[w];
    }
    if (any_allowed == 0u) {
        return;
    }

    float* row = logits_f32 + static_cast<size_t>(b) * vocab_local;
    for (uint32_t v = tid; v < vocab_local; v += kTpThreads) {
        const uint32_t gtok = vocab_offset + v;
        const uint32_t word = mask_row[gtok >> 5u];
        if (((word >> (gtok & 31u)) & 1u) == 0u) {
            row[v] = -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// 3a. k_vtopk_block_pass — Exact per-chunk Top-K (K <= 256) + Optional Exact (max, sum_exp)
// ---------------------------------------------------------------------------
template <bool kSkipLse = false, bool kHasTransform = false>
__launch_bounds__(kTpThreads)
__global__ void k_vtopk_block_pass(
    const float* __restrict__ logits_f32,
    VTopKRow* __restrict__ out_partials,
    uint32_t vocab_local,
    uint32_t vocab_offset,
    uint32_t num_blocks,
    uint32_t k,
    float logit_scale,
    float softcap,
    float inv_softcap) {
    __shared__ float    s_val[512];
    __shared__ int32_t  s_id[512];
    __shared__ float    s_wave_f[kTpWaves];
    __shared__ uint32_t s_wave_cnt[2][kTpWaves];

    const uint32_t blk     = blockIdx.x;
    const uint32_t t       = blockIdx.y;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint32_t c_start = static_cast<uint32_t>((static_cast<uint64_t>(vocab_local) * blk) / num_blocks);
    const uint32_t c_end   = static_cast<uint32_t>((static_cast<uint64_t>(vocab_local) * (blk + 1u)) / num_blocks);
    const float*   row     = logits_f32 + static_cast<size_t>(t) * vocab_local;

    // Pass 1: Exact deterministic max_logit + per-thread top-2 local bests (exact lower bound for Top-K!)
    float   m_thr    = -INFINITY;
    float   best_v0  = -INFINITY;
    int32_t best_id0 = INT_MAX;
    float   best_v1  = -INFINITY;
    int32_t best_id1 = INT_MAX;
    auto update_top2 = [&](float x, int32_t gid) __attribute__((always_inline)) {
        if (vtopk_better_dev(x, gid, best_v0, best_id0)) {
            best_v1  = best_v0;
            best_id1 = best_id0;
            best_v0  = x;
            best_id0 = gid;
        } else if (vtopk_better_dev(x, gid, best_v1, best_id1)) {
            best_v1  = x;
            best_id1 = gid;
        }
    };
    auto xform_logit = [&](float x) __attribute__((always_inline)) -> float {
        if constexpr (kHasTransform) {
            x *= logit_scale;
            if (softcap > 0.0f) {
                x = softcap * tp_fast_tanh_f32(x * inv_softcap);
            }
        }
        return x;
    };

    const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row + c_start) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t n_elems = c_end - c_start;
        const uint32_t n_vec4  = n_elems >> 2u;
        const float4*  row4    = reinterpret_cast<const float4*>(row + c_start);
        for (uint32_t idx4 = tid; idx4 < n_vec4; idx4 += kTpThreads) {
            const float4   f4 = row4[idx4];
            const uint32_t v0 = c_start + (idx4 << 2u);
            const float    xs[4] = {f4.x, f4.y, f4.z, f4.w};
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const float x = xform_logit(xs[q]);
                if (!isnan(x)) {
                    m_thr = fmaxf(m_thr, x);
                    update_top2(x, static_cast<int32_t>(vocab_offset + v0 + q));
                }
            }
        }
        const uint32_t tail_start = c_start + (n_vec4 << 2u);
        for (uint32_t v = tail_start + tid; v < c_end; v += kTpThreads) {
            const float x = xform_logit(row[v]);
            if (!isnan(x)) {
                m_thr = fmaxf(m_thr, x);
                update_top2(x, static_cast<int32_t>(vocab_offset + v));
            }
        }
    } else {
        for (uint32_t v = c_start + tid; v < c_end; v += kTpThreads) {
            const float x = xform_logit(row[v]);
            if (!isnan(x)) {
                m_thr = fmaxf(m_thr, x);
                update_top2(x, static_cast<int32_t>(vocab_offset + v));
            }
        }
    }
    const float m_blk = block256_max_det(m_thr, s_wave_f);
    const bool  m_fin = isfinite(m_blk);

    // Seed s_val[0..255] with disjoint per-thread bests:
    //   - For eff_k <= 64 (DFlash2): 256 seeds sorted via fast 256-bitonic sort.
    //   - For eff_k >  64 (Target K=256): 512 seeds (top-2/thread) sorted via 512-bitonic sort,
    //     yielding a tight 256th-of-512 exact lower bound that eliminates ~95% of Pass 2 sorts!
    const uint32_t eff_k = (k < kVTopKMaxK) ? k : kVTopKMaxK;
    s_val[tid] = best_v0;
    s_id[tid]  = best_id0;
    if (eff_k > 64u) {
        s_val[256u + tid] = best_v1;
        s_id[256u + tid]  = best_id1;
        tp_lds_barrier();
        bitonic_sort_512_desc(s_val, s_id);
        s_val[256u + tid] = -INFINITY;
        s_id[256u + tid]  = INT_MAX;
        tp_lds_barrier();
    } else {
        best_id1 = INT_MAX; // Not seeded into s_val[0..255]; must remain eligible in Pass 2!
        s_val[256u + tid] = -INFINITY;
        s_id[256u + tid]  = INT_MAX;
        tp_lds_barrier();
        bitonic_sort_256_desc(s_val, s_id);
    }

    float          thresh_val = s_val[eff_k - 1u];
    int32_t        thresh_id  = s_id[eff_k - 1u];
    uint32_t       staged     = 0u;
    float          s_thr      = 0.0f;
    constexpr float kLog2E    = 1.44269504088896340736f;

    // Merged Pass 2: 128-bit float4 (or 4x unrolled scalar fallback) optional sum_exp + exact Top-K refinement
    // Partitioning matches Pass 1 identically so each thread's seeded best_id0/best_id1 are skipped once!
    uint32_t pp = 0u;
    auto process_batch4 = [&](const float raw_vals[4], const uint32_t vs[4], const bool inbs[4]) __attribute__((always_inline)) {
        float   vals[4];
        int32_t gids[4];
        bool    hits[4];
        bool    any_local = false;

        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            float   val = -INFINITY;
            int32_t gid = INT_MAX;
            if (inbs[j]) {
                const float raw = xform_logit(raw_vals[j]);
                if constexpr (!kSkipLse) {
                    if (m_fin && isfinite(raw)) {
                        s_thr += tp_fast_exp2f((raw - m_blk) * kLog2E);
                    }
                }
                val = isnan(raw) ? -INFINITY : raw;
                gid = static_cast<int32_t>(vocab_offset + vs[j]);
            }
            const bool h = inbs[j] && (gid != best_id0) && (gid != best_id1) &&
                           vtopk_better_dev(val, gid, thresh_val, thresh_id);
            vals[j]   = val;
            gids[j]   = gid;
            hits[j]   = h;
            any_local = any_local || h;
        }

        const uint32_t any_mask = static_cast<uint32_t>(__ballot(any_local));
        if (lane == 0u) {
            s_wave_cnt[pp][wave_id] = (any_mask != 0u) ? 1u : 0u;
        }
        tp_lds_barrier();

        uint32_t blk_any = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < kTpWaves; ++w) {
            blk_any |= s_wave_cnt[pp][w];
        }
        pp ^= 1u;
        if (blk_any == 0u) {
            return;
        }

        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const bool     hit      = hits[j] && vtopk_better_dev(vals[j], gids[j], thresh_val, thresh_id);
            const uint32_t mask     = static_cast<uint32_t>(__ballot(hit));
            const uint32_t wave_cnt = static_cast<uint32_t>(__popc(mask));
            const uint32_t lane_off = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (lane == 0u) {
                s_wave_cnt[pp][wave_id] = wave_cnt;
            }
            tp_lds_barrier();

            uint32_t wave_base  = 0u;
            uint32_t batch_hits = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < kTpWaves; ++w) {
                if (w < wave_id) {
                    wave_base += s_wave_cnt[pp][w];
                }
                batch_hits += s_wave_cnt[pp][w];
            }
            pp ^= 1u;
            if (batch_hits == 0u) {
                continue;
            }
            if (staged + batch_hits > 256u) {
                if (tid >= staged) {
                    s_val[256u + tid] = -INFINITY;
                    s_id[256u + tid]  = INT_MAX;
                }
                tp_lds_barrier();
                bitonic_sort_512_desc(s_val, s_id);
                thresh_val = s_val[eff_k - 1u];
                thresh_id  = s_id[eff_k - 1u];
                staged     = 0u;
                tp_lds_barrier();
            }
            if (hit) {
                const uint32_t pos = 256u + staged + wave_base + lane_off;
                s_val[pos] = vals[j];
                s_id[pos]  = gids[j];
            }
            staged += batch_hits;
            tp_lds_barrier();
        }
    };

    if (vec4_ok) {
        const uint32_t n_elems    = c_end - c_start;
        const uint32_t n_vec4     = n_elems >> 2u;
        const float4*  row4       = reinterpret_cast<const float4*>(row + c_start);
        for (uint32_t base4 = 0u; base4 < n_vec4; base4 += kTpThreads) {
            const uint32_t idx4 = base4 + tid;
            const bool     inb4 = (idx4 < n_vec4);
            const float4   f4   = inb4 ? row4[idx4] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            const uint32_t v0   = c_start + (idx4 << 2u);
            const float    raw_vals[4] = {f4.x, f4.y, f4.z, f4.w};
            const uint32_t vs[4]       = {v0, v0 + 1u, v0 + 2u, v0 + 3u};
            const bool     inbs[4]     = {inb4, inb4, inb4, inb4};
            process_batch4(raw_vals, vs, inbs);
        }
        const uint32_t tail_start = c_start + (n_vec4 << 2u);
        if (tail_start < c_end) {
            const uint32_t v   = tail_start + tid;
            const bool     inb = (v < c_end);
            const float    raw_vals[4] = {inb ? row[v] : -INFINITY, -INFINITY, -INFINITY, -INFINITY};
            const uint32_t vs[4]       = {v, 0u, 0u, 0u};
            const bool     inbs[4]     = {inb, false, false, false};
            process_batch4(raw_vals, vs, inbs);
        }
    } else {
        for (uint32_t base = c_start; base < c_end; base += kTpThreads * 4u) {
            float    raw_vals[4];
            uint32_t vs[4];
            bool     inbs[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t v = base + j * kTpThreads + tid;
                vs[j]       = v;
                inbs[j]     = (v < c_end);
                raw_vals[j] = inbs[j] ? row[v] : -INFINITY;
            }
            process_batch4(raw_vals, vs, inbs);
        }
    }

    if (staged > 0u) {
        if (tid >= staged) {
            s_val[256u + tid] = -INFINITY;
            s_id[256u + tid]  = INT_MAX;
        }
        tp_lds_barrier();
        bitonic_sort_512_desc(s_val, s_id);
    }
    const float s_blk = kSkipLse ? 0.0f : block256_sum_det(s_thr, s_wave_f);

    VTopKRow& dst = out_partials[static_cast<size_t>(t) * num_blocks + blk];
    const uint32_t chunk_len = c_end - c_start;
    const uint32_t out_k     = (eff_k < chunk_len) ? eff_k : chunk_len;
    if (tid == 0u) {
        dst.max_logit = m_blk;
        dst.sum_exp   = s_blk;
        dst.lse       = (!kSkipLse && s_blk > 0.0f && isfinite(m_blk)) ? (m_blk + logf(s_blk)) : -INFINITY;
        dst.k         = out_k;
    }
    if (tid < out_k && s_id[tid] != INT_MAX) {
        dst.ids[tid]    = s_id[tid];
        dst.logits[tid] = s_val[tid];
    } else {
        dst.ids[tid]    = -1;
        dst.logits[tid] = -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// 3b. k_vtopk_reduce_blocks — Deterministic reduction of num_blocks chunks per token t
// ---------------------------------------------------------------------------
__launch_bounds__(kTpThreads)
__global__ void k_vtopk_reduce_blocks(
    const VTopKRow* __restrict__ partials,
    VTopKRow* __restrict__ out_rows,
    uint32_t num_blocks,
    uint32_t k) {
    __shared__ float    s_val[512];
    __shared__ int32_t  s_id[512];
    __shared__ uint32_t s_wave_cnt[2][kTpWaves];

    const uint32_t t       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t eff_k   = (k < kVTopKMaxK) ? k : kVTopKMaxK;

    s_val[tid]        = -INFINITY;
    s_id[tid]         = INT_MAX;
    s_val[256u + tid] = -INFINITY;
    s_id[256u + tid]  = INT_MAX;
    tp_lds_barrier();

    // Deterministic LSE accumulation across b = 0..num_blocks-1 + find highest-logit seed block!
    float    m_acc       = -INFINITY;
    float    s_acc       = 0.0f;
    uint32_t total_valid = 0u;
    uint32_t seed_b      = 0u;
    float    seed_max    = -INFINITY;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        const VTopKRow& src = partials[static_cast<size_t>(t) * num_blocks + b];
        const float     mb  = src.max_logit;
        const float     sb  = src.sum_exp;
        if (sb > 0.0f && isfinite(mb)) {
            if (!isfinite(m_acc) || s_acc == 0.0f) {
                m_acc = mb;
                s_acc = sb;
            } else {
                const float m_new = fmaxf(m_acc, mb);
                s_acc = s_acc * expf(m_acc - m_new) + sb * expf(mb - m_new);
                m_acc = m_new;
            }
        } else if (isfinite(mb)) {
            m_acc = fmaxf(m_acc, mb);
        }
        const uint32_t bk = (src.k < kVTopKMaxK) ? src.k : kVTopKMaxK;
        total_valid += bk;
        if (bk > 0u && mb > seed_max) {
            seed_max = mb;
            seed_b   = b;
        }
    }

    // Fast single-sort path when all candidates across blocks fit in 256 slots (e.g. DFlash2
    // 8 blocks * k=16 = 128 slots): avoids sequential multi-block staging & cuts reduce time by ~3x!
    const uint32_t total_slots = num_blocks * eff_k;
    if (total_slots <= 256u) {
        if (tid < total_slots) {
            const uint32_t  b   = tid / eff_k;
            const uint32_t  idx = tid - b * eff_k;
            const VTopKRow& src = partials[static_cast<size_t>(t) * num_blocks + b];
            const uint32_t  bk  = (src.k < kVTopKMaxK) ? src.k : kVTopKMaxK;
            if (idx < bk && src.ids[idx] >= 0) {
                s_val[tid] = src.logits[idx];
                s_id[tid]  = src.ids[idx];
            }
        }
        tp_lds_barrier();
        bitonic_sort_256_desc(s_val, s_id);
    } else {
        // Seed s_val[0..255] with the highest-max_logit block first (maximizes fast-skip of other blocks!)
        {
            const VTopKRow& src = partials[static_cast<size_t>(t) * num_blocks + seed_b];
            const uint32_t  bk  = (src.k < kVTopKMaxK) ? src.k : kVTopKMaxK;
            if (tid < bk && src.ids[tid] >= 0) {
                s_val[tid] = src.logits[tid];
                s_id[tid]  = src.ids[tid];
            }
            tp_lds_barrier();
        }
        float    thresh_val = s_val[eff_k - 1u];
        int32_t  thresh_id  = s_id[eff_k - 1u];
        uint32_t staged     = 0u;
        uint32_t pp         = 0u;

        for (uint32_t b = 0u; b < num_blocks; ++b) {
            if (b == seed_b) {
                continue;
            }
            const VTopKRow& src = partials[static_cast<size_t>(t) * num_blocks + b];
            const uint32_t  bk  = (src.k < kVTopKMaxK) ? src.k : kVTopKMaxK;
            if (bk == 0u) {
                continue;
            }

            // Fast-skip: since src is sorted descending, if its #1 element cannot beat thresh, skip entire block!
            const int32_t top_id = src.ids[0];
            if (top_id < 0 || !vtopk_better_dev(src.logits[0], top_id, thresh_val, thresh_id)) {
                continue;
            }

            float   val = -INFINITY;
            int32_t gid = INT_MAX;
            bool    hit = false;
            if (tid < bk && src.ids[tid] >= 0) {
                val = src.logits[tid];
                gid = src.ids[tid];
                hit = vtopk_better_dev(val, gid, thresh_val, thresh_id);
            }

            const uint32_t mask     = static_cast<uint32_t>(__ballot(hit));
            const uint32_t wave_cnt = static_cast<uint32_t>(__popc(mask));
            const uint32_t lane_off = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (lane == 0u) {
                s_wave_cnt[pp][wave_id] = wave_cnt;
            }
            tp_lds_barrier();

            uint32_t wave_base  = 0u;
            uint32_t batch_hits = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < kTpWaves; ++w) {
                if (w < wave_id) {
                    wave_base += s_wave_cnt[pp][w];
                }
                batch_hits += s_wave_cnt[pp][w];
            }
            pp ^= 1u;

            if (batch_hits == 0u) {
                continue;
            }
            if (staged + batch_hits > 256u) {
                if (tid >= staged) {
                    s_val[256u + tid] = -INFINITY;
                    s_id[256u + tid]  = INT_MAX;
                }
                tp_lds_barrier();
                bitonic_sort_512_desc(s_val, s_id);
                thresh_val = s_val[eff_k - 1u];
                thresh_id  = s_id[eff_k - 1u];
                staged     = 0u;
                tp_lds_barrier();
            }
            if (hit) {
                const uint32_t pos = 256u + staged + wave_base + lane_off;
                s_val[pos] = val;
                s_id[pos]  = gid;
            }
            staged += batch_hits;
            tp_lds_barrier();
        }

        if (staged > 0u) {
            if (tid >= staged) {
                s_val[256u + tid] = -INFINITY;
                s_id[256u + tid]  = INT_MAX;
            }
            tp_lds_barrier();
            bitonic_sort_512_desc(s_val, s_id);
        }
    }

    VTopKRow& dst = out_rows[t];
    const uint32_t out_k = (eff_k < total_valid) ? eff_k : total_valid;
    if (tid == 0u) {
        dst.max_logit = m_acc;
        dst.sum_exp   = s_acc;
        dst.lse       = (s_acc > 0.0f && isfinite(m_acc)) ? (m_acc + logf(s_acc)) : -INFINITY;
        dst.k         = out_k;
    }
    if (tid < out_k && s_id[tid] != INT_MAX) {
        dst.ids[tid]    = s_id[tid];
        dst.logits[tid] = s_val[tid];
    } else {
        dst.ids[tid]    = -1;
        dst.logits[tid] = -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// 3c. k_vtopk_merge_ranks — Deterministic rank-0 merge of N ranks (order 0..world_size-1)
// ---------------------------------------------------------------------------
__launch_bounds__(kTpThreads)
__global__ void k_vtopk_merge_ranks(
    const VTopKRow* const* __restrict__ rank_rows,
    VTopKRow* __restrict__ out_rows,
    uint32_t world_size,
    uint32_t k) {
    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];

    const uint32_t t     = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t eff_k = (k < kVTopKMaxK) ? k : kVTopKMaxK;

    s_val[tid] = -INFINITY;
    s_id[tid]  = INT_MAX;
    __syncthreads();

    float    m_acc       = -INFINITY;
    float    s_acc       = 0.0f;
    uint32_t total_valid = 0u;

    for (uint32_t r = 0u; r < world_size; ++r) {
        const VTopKRow& src = rank_rows[r][t];
        const float     mr  = src.max_logit;
        const float     sr  = src.sum_exp;
        if (sr > 0.0f && isfinite(mr)) {
            if (!isfinite(m_acc) || s_acc == 0.0f) {
                m_acc = mr;
                s_acc = sr;
            } else {
                const float m_new = fmaxf(m_acc, mr);
                s_acc = s_acc * expf(m_acc - m_new) + sr * expf(mr - m_new);
                m_acc = m_new;
            }
        }
        const uint32_t rk = (src.k < kVTopKMaxK) ? src.k : kVTopKMaxK;
        total_valid += rk;
        if (tid < rk && src.ids[tid] >= 0) {
            s_val[256u + tid] = src.logits[tid];
            s_id[256u + tid]  = src.ids[tid];
        } else {
            s_val[256u + tid] = -INFINITY;
            s_id[256u + tid]  = INT_MAX;
        }
        __syncthreads();
        bitonic_sort_512_desc(s_val, s_id);
    }

    VTopKRow& dst = out_rows[t];
    const uint32_t out_k = (eff_k < total_valid) ? eff_k : total_valid;
    if (tid == 0u) {
        dst.max_logit = m_acc;
        dst.sum_exp   = s_acc;
        dst.lse       = (s_acc > 0.0f && isfinite(m_acc)) ? (m_acc + logf(s_acc)) : -INFINITY;
        dst.k         = out_k;
    }
    if (tid < out_k && s_id[tid] != INT_MAX) {
        dst.ids[tid]    = s_id[tid];
        dst.logits[tid] = s_val[tid];
    } else {
        dst.ids[tid]    = -1;
        dst.logits[tid] = -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// 4. k_gpu_dfs_reject_sample — Single-Workgroup On-GPU DFS Tree Rejection +
//    Gumbel-Max Sampler publishing directly to CoherentMailbox (ADR-0006)
// ---------------------------------------------------------------------------
__launch_bounds__(kTpThreads)
__global__ void k_gpu_dfs_reject_sample(
    const VTopKRow* __restrict__ vtopk_rows,
    const int32_t* __restrict__ draft_tokens_override,
    const int32_t* __restrict__ tree_parent_override,
    const float* __restrict__ draft_probs,
    const int32_t* __restrict__ history_tokens_override,
    const runtime::StepParams* __restrict__ step_params_dev,
    runtime::CoherentMailbox* __restrict__ mailbox_override,
    uint64_t step_seq_fallback,
    uint32_t T,
    uint32_t n_nodes_fallback,
    uint32_t history_len_fallback,
    float temp_fallback,
    int32_t top_k_fallback,
    float top_p_fallback,
    float min_p_fallback,
    float typical_p_fallback,
    float repeat_penalty_fallback,
    float presence_penalty_fallback,
    float frequency_penalty_fallback,
    uint64_t rng_seed_fallback,
    uint64_t rng_counter_fallback) {
    __shared__ float    s_logits[256];
    __shared__ int32_t  s_ids[256];
    __shared__ int32_t  s_idx[256];
    __shared__ float    s_probs[256];
    __shared__ float    s_pres[256];
    __shared__ float    s_wave_f[kTpWaves];
    __shared__ int32_t  s_wave_i[kTpWaves];
    __shared__ int32_t  s_acc_toks[runtime::CoherentMailbox::kMaxAcceptedTokens];
    __shared__ int32_t  s_acc_slots[runtime::CoherentMailbox::kMaxAcceptedTokens];
    __shared__ uint32_t s_cur;
    __shared__ uint32_t s_acc_count;
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_accepted_child;
    __shared__ uint32_t s_kept;
    __shared__ int32_t  s_next_anchor;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const uint64_t step_seq    = (step_params_dev != nullptr) ? step_params_dev->step_seq : step_seq_fallback;
    const float    temperature = (step_params_dev != nullptr) ? step_params_dev->temperature : temp_fallback;
    const int32_t  top_k       = (step_params_dev != nullptr) ? step_params_dev->top_k : top_k_fallback;
    const float    top_p       = (step_params_dev != nullptr) ? step_params_dev->top_p : top_p_fallback;
    const float    min_p       = (step_params_dev != nullptr) ? step_params_dev->min_p : min_p_fallback;
    const float    typical_p   = (step_params_dev != nullptr) ? step_params_dev->typical_p : typical_p_fallback;
    const float    raw_rep_pen = (step_params_dev != nullptr && step_params_dev->repeat_penalty > 0.0f)
                                     ? step_params_dev->repeat_penalty
                                     : repeat_penalty_fallback;
    const float    repeat_penalty    = (raw_rep_pen > 0.0f) ? raw_rep_pen : 1.0f;
    const float    presence_penalty  = (step_params_dev != nullptr)
                                           ? step_params_dev->presence_penalty
                                           : presence_penalty_fallback;
    const float    frequency_penalty = (step_params_dev != nullptr)
                                           ? step_params_dev->frequency_penalty
                                           : frequency_penalty_fallback;
    const uint64_t rng_seed    = (step_params_dev != nullptr) ? step_params_dev->rng_seed : rng_seed_fallback;
    const uint64_t rng_counter = (step_params_dev != nullptr) ? step_params_dev->rng_counter : rng_counter_fallback;

    const uint32_t raw_nodes = (step_params_dev != nullptr && step_params_dev->draft_n_nodes > 0u)
                                   ? step_params_dev->draft_n_nodes
                                   : n_nodes_fallback;
    const uint32_t n_nodes = (raw_nodes == 0u) ? 1u : ((raw_nodes < T) ? raw_nodes : T);

    const int32_t* draft_tokens = (draft_tokens_override != nullptr)
                                      ? draft_tokens_override
                                      : ((step_params_dev != nullptr) ? step_params_dev->active_tokens_dev : nullptr);
    const int32_t* tree_parent  = (tree_parent_override != nullptr)
                                      ? tree_parent_override
                                      : ((step_params_dev != nullptr) ? step_params_dev->tree_parent_dev : nullptr);
    const int32_t* history_tokens = (step_params_dev != nullptr)
                                        ? step_params_dev->history_tokens_dev
                                        : history_tokens_override;
    const uint32_t history_len    = (step_params_dev != nullptr)
                                        ? step_params_dev->history_len
                                        : history_len_fallback;
    runtime::CoherentMailbox* mailbox = (mailbox_override != nullptr)
                                            ? mailbox_override
                                            : ((step_params_dev != nullptr) ? step_params_dev->mailbox_dev : nullptr);

    const bool has_penalties =
        (repeat_penalty != 1.0f) || (presence_penalty != 0.0f) || (frequency_penalty != 0.0f);

    if (tid == 0u) {
        s_cur            = 0u;
        s_acc_count      = 0u;
        s_done           = 0u;
        s_accepted_child = 0u;
        s_kept           = 0u;
        s_next_anchor    = -1;
    }
    __syncthreads();

    while (s_done == 0u && s_acc_count < runtime::CoherentMailbox::kMaxAcceptedTokens) {
        const uint32_t  cur = s_cur;
        const VTopKRow& row = vtopk_rows[cur];
        const uint32_t  K   = (row.k < kVTopKMaxK) ? row.k : kVTopKMaxK;
        if (K == 0u) {
            break;
        }

        // Load candidates & apply penalties in parallel across 256 threads
        float   logit = -INFINITY;
        int32_t tok   = INT_MAX;
        if (tid < K) {
            logit = row.logits[tid];
            tok   = row.ids[tid];
            if (has_penalties && tok >= 0 && isfinite(logit)) {
                uint32_t cnt = 0u;
                if (history_tokens != nullptr) {
                    for (uint32_t h = 0u; h < history_len; ++h) {
                        if (history_tokens[h] == tok) {
                            ++cnt;
                        }
                    }
                }
                const uint32_t ac = s_acc_count;
                for (uint32_t a = 0u; a < ac; ++a) {
                    if (s_acc_toks[a] == tok) {
                        ++cnt;
                    }
                }
                if (cnt > 0u) {
                    if (repeat_penalty != 1.0f) {
                        logit = (logit > 0.0f) ? (logit / repeat_penalty) : (logit * repeat_penalty);
                    }
                    logit -= presence_penalty + frequency_penalty * static_cast<float>(cnt);
                }
            }
        }
        s_logits[tid] = logit;
        s_ids[tid]    = tok;
        __syncthreads();

        if (has_penalties) {
            bitonic_sort_256_desc(s_logits, s_ids);
        }

        // Greedy path (temperature <= 0)
        if (temperature <= 0.0f) {
            if (tid == 0u) {
                const int32_t  target_tok = s_ids[0];
                const uint32_t ac         = s_acc_count;
                s_acc_toks[ac]            = target_tok;
                s_acc_slots[ac]           = static_cast<int32_t>(cur);
                s_acc_count               = ac + 1u;
                s_next_anchor             = target_tok;

                uint32_t next_node = n_nodes;
                if (tree_parent != nullptr && draft_tokens != nullptr) {
                    for (uint32_t c = cur + 1u; c < n_nodes; ++c) {
                        if (tree_parent[c] == static_cast<int32_t>(cur) && draft_tokens[c] == target_tok) {
                            next_node = c;
                            break;
                        }
                    }
                }
                if (next_node < n_nodes) {
                    s_cur = next_node;
                } else {
                    s_done = 1u;
                }
            }
            __syncthreads();
            continue;
        }

        // Stochastic path: top_k -> softmax -> min_p -> top_p -> renormalize
        const uint32_t active_k = (top_k > 0 && static_cast<uint32_t>(top_k) < K)
                                      ? static_cast<uint32_t>(top_k)
                                      : K;
        const bool use_exact_lse =
            !has_penalties && (temperature == 1.0f) && (top_k <= 0) &&
            (top_p >= 1.0f) && (min_p <= 0.0f) && (typical_p >= 1.0f) && isfinite(row.lse);

        float p_val = 0.0f;
        if (use_exact_lse) {
            if (tid < active_k && isfinite(s_logits[tid])) {
                p_val = expf(s_logits[tid] - row.lse);
            }
            s_probs[tid] = p_val;
            __syncthreads();
        } else {
            const float inv_t = 1.0f / temperature;
            const float max_s = s_logits[0] * inv_t;
            float       w     = 0.0f;
            if (tid < active_k && isfinite(s_logits[tid])) {
                w = expf(s_logits[tid] * inv_t - max_s);
            }
            const float sum_w   = block256_sum_det(w, s_wave_f);
            const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            p_val               = w * inv_sum;
            s_probs[tid]        = p_val;
            __syncthreads();
        }

        if (tid == 0u) {
            uint32_t kept = active_k;
            if (min_p > 0.0f && kept > 1u) {
                const float thresh = min_p * s_probs[0];
                uint32_t    m      = 1u;
                while (m < kept && s_probs[m] >= thresh) {
                    ++m;
                }
                kept = m;
            }
            if (top_p > 0.0f && top_p < 1.0f && kept > 1u) {
                float    cum = 0.0f;
                uint32_t m   = 0u;
                while (m < kept) {
                    cum += s_probs[m];
                    ++m;
                    if (cum >= top_p) {
                        break;
                    }
                }
                kept = (m > 0u) ? m : 1u;
            }
            s_kept           = kept;
            s_accepted_child = 0u;
        }
        __syncthreads();

        uint32_t kept = s_kept;
        if (typical_p > 0.0f && typical_p < 1.0f && kept > 1u) {
            const float sum_t = block256_sum_det((tid < kept) ? s_probs[tid] : 0.0f, s_wave_f);
            const float inv_t = (sum_t > 0.0f) ? (1.0f / sum_t) : 0.0f;
            const float p_norm = (tid < kept) ? (s_probs[tid] * inv_t) : 0.0f;
            const float h_term = (p_norm > 0.0f) ? (-p_norm * logf(p_norm)) : 0.0f;
            const float entropy = block256_sum_det(h_term, s_wave_f);
            s_logits[tid] = (tid < kept && p_norm > 0.0f) ? (-fabsf(-logf(p_norm) - entropy)) : -INFINITY;
            s_idx[tid]    = (tid < kept) ? static_cast<int32_t>(tid) : INT_MAX;
            __syncthreads();
            bitonic_sort_256_desc(s_logits, s_idx);
            const int32_t ord    = s_idx[tid];
            const bool    valid  = (tid < kept && ord >= 0 && ord < 256);
            const int32_t new_id = valid ? s_ids[ord] : INT_MAX;
            const float   new_p  = valid ? (s_probs[ord] * inv_t) : 0.0f;
            __syncthreads();
            s_ids[tid]   = new_id;
            s_probs[tid] = new_p;
            __syncthreads();
            if (tid == 0u) {
                float    cum = 0.0f;
                uint32_t m   = 0u;
                while (m < kept) {
                    cum += s_probs[m];
                    ++m;
                    if (cum >= typical_p) {
                        break;
                    }
                }
                s_kept = (m > 0u) ? m : 1u;
            }
            __syncthreads();
            kept = s_kept;
        }
        if (!use_exact_lse) {
            const float pk       = (tid < kept) ? s_probs[tid] : 0.0f;
            const float sum_kept = block256_sum_det(pk, s_wave_f);
            const float inv_kept = (sum_kept > 0.0f) ? (1.0f / sum_kept) : 0.0f;
            s_probs[tid]         = pk * inv_kept;
        }
        const float init_rem_mass = use_exact_lse
                                        ? block256_sum_det((tid < kept) ? s_probs[tid] : 0.0f, s_wave_f)
                                        : 1.0f;
        s_pres[tid] = (tid < kept) ? s_probs[tid] : 0.0f;
        __syncthreads();

        // Speculative DFS rejection walk over direct children of `cur`.
        // Deterministic tree proposals (draft_probs == nullptr or q == 1.0f) use exact
        // sequential conditional sampling (alpha_j = p_j / rem_mass) so arbitrary branching
        // deterministic trees (DFlash2, SuffixDrafter) match the target distribution with 0 bias.
        if (tid == 0u && tree_parent != nullptr && draft_tokens != nullptr) {
            uint32_t child_ord = 0u;
            float    rem_mass  = init_rem_mass;
            for (uint32_t c = cur + 1u; c < n_nodes; ++c) {
                if (tree_parent[c] != static_cast<int32_t>(cur)) {
                    continue;
                }
                const int32_t dtok      = draft_tokens[c];
                int32_t       match_idx = -1;
                for (uint32_t i = 0u; i < kept; ++i) {
                    if (s_ids[i] == dtok) {
                        match_idx = static_cast<int32_t>(i);
                        break;
                    }
                }
                const float p_tok        = (match_idx >= 0) ? s_pres[match_idx] : 0.0f;
                const bool  det_proposal = (draft_probs == nullptr) || (draft_probs[c] <= 0.0f) || (draft_probs[c] == 1.0f);
                const float q_tok        = det_proposal ? 1.0f : draft_probs[c];
                const float u            = philox_uniform_f32_dev(rng_seed, rng_counter, cur * 32u + child_ord);
                ++child_ord;

                const float alpha = det_proposal
                                        ? ((rem_mass > 0.0f) ? fminf(1.0f, p_tok / rem_mass) : 0.0f)
                                        : fminf(1.0f, p_tok / q_tok);
                if (u < alpha) {
                    const uint32_t ac = s_acc_count;
                    s_acc_toks[ac]    = dtok;
                    s_acc_slots[ac]   = static_cast<int32_t>(cur);
                    s_acc_count       = ac + 1u;
                    s_next_anchor     = dtok;
                    s_cur             = c;
                    s_accepted_child  = 1u;
                    break;
                }
                if (match_idx >= 0) {
                    if (det_proposal) {
                        s_pres[match_idx] = 0.0f;
                        rem_mass          = fmaxf(0.0f, rem_mass - p_tok);
                    } else {
                        s_pres[match_idx] = fmaxf(0.0f, p_tok - q_tok);
                    }
                }
            }
        }
        __syncthreads();

        if (s_accepted_child != 0u) {
            continue;
        }

        // Residual Gumbel-Max resampling in parallel across 256 threads
        const float res_sum = block256_sum_det((tid < kept) ? s_pres[tid] : 0.0f, s_wave_f);
        float       g_score = -INFINITY;
        int32_t     g_id    = INT_MAX;
        if (tid < kept) {
            const float p_use = (res_sum > 0.0f) ? s_pres[tid] : s_probs[tid];
            if (p_use > 0.0f) {
                const float u = philox_uniform_f32_dev(rng_seed, rng_counter, 1024u + cur * 256u + tid);
                g_score       = logf(p_use) - logf(-logf(u));
                g_id          = s_ids[tid];
            }
        }

        // Deterministic Wave32 butterfly argmax with lowest-ID tie-break
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float   peer_s  = __shfl_xor(g_score, offset);
            const int32_t peer_id = __shfl_xor(g_id, offset);
            if (vtopk_better_dev(peer_s, peer_id, g_score, g_id)) {
                g_score = peer_s;
                g_id    = peer_id;
            }
        }
        if (lane == 0u) {
            s_wave_f[wave_id] = g_score;
            s_wave_i[wave_id] = g_id;
        }
        __syncthreads();

        if (tid == 0u) {
            float   best_s  = -INFINITY;
            int32_t best_id = s_ids[0];
            #pragma unroll
            for (uint32_t w = 0u; w < kTpWaves; ++w) {
                if (vtopk_better_dev(s_wave_f[w], s_wave_i[w], best_s, best_id)) {
                    best_s  = s_wave_f[w];
                    best_id = s_wave_i[w];
                }
            }
            const uint32_t ac = s_acc_count;
            s_acc_toks[ac]    = best_id;
            s_acc_slots[ac]   = static_cast<int32_t>(cur);
            s_acc_count       = ac + 1u;
            s_next_anchor     = best_id;
            s_done            = 1u;
        }
        __syncthreads();
    }

    // Thread 0 writes payload + system-scope release store to CoherentMailbox (zero hipStreamSynchronize!)
    if (tid == 0u && mailbox != nullptr) {
        const uint32_t n = (s_acc_count <= runtime::CoherentMailbox::kMaxAcceptedTokens)
                               ? s_acc_count
                               : runtime::CoherentMailbox::kMaxAcceptedTokens;
        for (uint32_t i = 0u; i < n; ++i) {
            mailbox->accepted_tokens[i] = s_acc_toks[i];
            mailbox->accepted_slots[i]  = s_acc_slots[i];
        }
        runtime::mailbox_publish_device(mailbox, step_seq, n, s_next_anchor, 0u);
    }
}

// ---------------------------------------------------------------------------
// 5. k_gpu_batch_sample — Single-Workgroup On-GPU Batched Multi-Slot Sampler
// ---------------------------------------------------------------------------
__launch_bounds__(kTpThreads)
__global__ void k_gpu_batch_sample(
    const VTopKRow* __restrict__ vtopk_rows,
    const runtime::BatchStepParams* __restrict__ batch_params_dev,
    runtime::BatchDecodeMailbox* __restrict__ mailbox_override,
    uint32_t B) {
    __shared__ float    s_logits[256];
    __shared__ int32_t  s_ids[256];
    __shared__ int32_t  s_idx[256];
    __shared__ float    s_probs[256];
    __shared__ float    s_wave_f[kTpWaves];
    __shared__ int32_t  s_wave_i[kTpWaves];
    __shared__ uint32_t s_kept;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;

    const runtime::BatchSlotSampleMeta* metas = batch_params_dev->sample_meta_dev;
    const int32_t* all_history                = batch_params_dev->history_tokens_dev;
    runtime::BatchDecodeMailbox* mailbox      = (mailbox_override != nullptr)
                                                    ? mailbox_override
                                                    : batch_params_dev->mailbox_dev;
    const uint64_t step_seq = batch_params_dev->step_seq;
    const uint32_t eff_b    = (B <= runtime::kMaxParallelSlots) ? B : runtime::kMaxParallelSlots;

    for (uint32_t b = 0u; b < eff_b; ++b) {
        const VTopKRow& row = vtopk_rows[b];
        const uint32_t  K   = (row.k < kVTopKMaxK) ? row.k : kVTopKMaxK;
        if (K == 0u) {
            if (tid == 0u && mailbox != nullptr) {
                mailbox->sampled_tokens[b] = -1;
            }
            __syncthreads();
            continue;
        }

        const float    temperature       = (metas != nullptr) ? metas[b].temperature : 0.0f;
        const int32_t  top_k             = (metas != nullptr) ? metas[b].top_k : 0;
        const float    top_p             = (metas != nullptr) ? metas[b].top_p : 1.0f;
        const float    min_p             = (metas != nullptr) ? metas[b].min_p : 0.0f;
        const float    typical_p         = (metas != nullptr) ? metas[b].typical_p : 1.0f;
        const float    repeat_penalty    = (metas != nullptr) ? metas[b].repeat_penalty : 1.0f;
        const float    frequency_penalty = (metas != nullptr) ? metas[b].frequency_penalty : 0.0f;
        const float    presence_penalty  = (metas != nullptr) ? metas[b].presence_penalty : 0.0f;
        const uint32_t history_off       = (metas != nullptr) ? metas[b].history_offset : 0u;
        const uint32_t history_len       = (metas != nullptr) ? metas[b].history_len : 0u;
        const uint64_t rng_seed          = (metas != nullptr) ? metas[b].rng_seed : 0u;
        const uint64_t rng_counter       = (metas != nullptr) ? metas[b].rng_counter : 0u;

        const bool has_penalties =
            (repeat_penalty != 1.0f) || (presence_penalty != 0.0f) || (frequency_penalty != 0.0f);

        float   logit = -INFINITY;
        int32_t tok   = INT_MAX;
        if (tid < K) {
            logit = row.logits[tid];
            tok   = row.ids[tid];
            if (has_penalties && tok >= 0 && isfinite(logit) && all_history != nullptr && history_len > 0u) {
                const int32_t* hist = all_history + history_off;
                uint32_t cnt = 0u;
                for (uint32_t h = 0u; h < history_len; ++h) {
                    if (hist[h] == tok) {
                        ++cnt;
                    }
                }
                if (cnt > 0u) {
                    if (repeat_penalty != 1.0f) {
                        logit = (logit > 0.0f) ? (logit / repeat_penalty) : (logit * repeat_penalty);
                    }
                    logit -= presence_penalty + frequency_penalty * static_cast<float>(cnt);
                }
            }
        }
        s_logits[tid] = logit;
        s_ids[tid]    = tok;
        __syncthreads();

        if (has_penalties) {
            bitonic_sort_256_desc(s_logits, s_ids);
        }

        if (temperature <= 0.0f) {
            if (tid == 0u && mailbox != nullptr) {
                mailbox->sampled_tokens[b] = s_ids[0];
            }
            __syncthreads();
            continue;
        }

        const uint32_t active_k = (top_k > 0 && static_cast<uint32_t>(top_k) < K)
                                      ? static_cast<uint32_t>(top_k)
                                      : K;
        const bool use_exact_lse =
            !has_penalties && (temperature == 1.0f) && (top_k <= 0) &&
            (top_p >= 1.0f) && (min_p <= 0.0f) && (typical_p >= 1.0f) && isfinite(row.lse);

        float p_val = 0.0f;
        if (use_exact_lse) {
            if (tid < active_k && isfinite(s_logits[tid])) {
                p_val = expf(s_logits[tid] - row.lse);
            }
            s_probs[tid] = p_val;
            __syncthreads();
        } else {
            const float inv_t = 1.0f / temperature;
            const float max_s = s_logits[0] * inv_t;
            float       w     = 0.0f;
            if (tid < active_k && isfinite(s_logits[tid])) {
                w = expf(s_logits[tid] * inv_t - max_s);
            }
            const float sum_w   = block256_sum_det(w, s_wave_f);
            const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
            p_val               = w * inv_sum;
            s_probs[tid]        = p_val;
            __syncthreads();
        }

        if (tid == 0u) {
            uint32_t kept = active_k;
            if (min_p > 0.0f && kept > 1u) {
                const float thresh = min_p * s_probs[0];
                uint32_t    m      = 1u;
                while (m < kept && s_probs[m] >= thresh) {
                    ++m;
                }
                kept = m;
            }
            if (top_p > 0.0f && top_p < 1.0f && kept > 1u) {
                float    cum = 0.0f;
                uint32_t m   = 0u;
                while (m < kept) {
                    cum += s_probs[m];
                    ++m;
                    if (cum >= top_p) {
                        break;
                    }
                }
                kept = (m > 0u) ? m : 1u;
            }
            s_kept = kept;
        }
        __syncthreads();

        uint32_t kept = s_kept;
        if (typical_p > 0.0f && typical_p < 1.0f && kept > 1u) {
            const float sum_t = block256_sum_det((tid < kept) ? s_probs[tid] : 0.0f, s_wave_f);
            const float inv_t = (sum_t > 0.0f) ? (1.0f / sum_t) : 0.0f;
            const float p_norm = (tid < kept) ? (s_probs[tid] * inv_t) : 0.0f;
            const float h_term = (p_norm > 0.0f) ? (-p_norm * logf(p_norm)) : 0.0f;
            const float entropy = block256_sum_det(h_term, s_wave_f);
            s_logits[tid] = (tid < kept && p_norm > 0.0f) ? (-fabsf(-logf(p_norm) - entropy)) : -INFINITY;
            s_idx[tid]    = (tid < kept) ? static_cast<int32_t>(tid) : INT_MAX;
            __syncthreads();
            bitonic_sort_256_desc(s_logits, s_idx);
            const int32_t ord    = s_idx[tid];
            const bool    valid  = (tid < kept && ord >= 0 && ord < 256);
            const int32_t new_id = valid ? s_ids[ord] : INT_MAX;
            const float   new_p  = valid ? (s_probs[ord] * inv_t) : 0.0f;
            __syncthreads();
            s_ids[tid]   = new_id;
            s_probs[tid] = new_p;
            __syncthreads();
            if (tid == 0u) {
                float    cum = 0.0f;
                uint32_t m   = 0u;
                while (m < kept) {
                    cum += s_probs[m];
                    ++m;
                    if (cum >= typical_p) {
                        break;
                    }
                }
                s_kept = (m > 0u) ? m : 1u;
            }
            __syncthreads();
            kept = s_kept;
        }
        if (!use_exact_lse) {
            const float pk       = (tid < kept) ? s_probs[tid] : 0.0f;
            const float sum_kept = block256_sum_det(pk, s_wave_f);
            const float inv_kept = (sum_kept > 0.0f) ? (1.0f / sum_kept) : 0.0f;
            s_probs[tid]         = pk * inv_kept;
            __syncthreads();
        }

        float   g_score = -INFINITY;
        int32_t g_id    = INT_MAX;
        if (tid < kept) {
            const float p_use = s_probs[tid];
            if (p_use > 0.0f) {
                const float u = philox_uniform_f32_dev(rng_seed, rng_counter, 1024u + tid);
                g_score       = logf(p_use) - logf(-logf(u));
                g_id          = s_ids[tid];
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float   peer_s  = __shfl_xor(g_score, offset);
            const int32_t peer_id = __shfl_xor(g_id, offset);
            if (vtopk_better_dev(peer_s, peer_id, g_score, g_id)) {
                g_score = peer_s;
                g_id    = peer_id;
            }
        }
        if (lane == 0u) {
            s_wave_f[wave_id] = g_score;
            s_wave_i[wave_id] = g_id;
        }
        __syncthreads();

        if (tid == 0u && mailbox != nullptr) {
            float   best_s  = -INFINITY;
            int32_t best_id = s_ids[0];
            #pragma unroll
            for (uint32_t w = 0u; w < kTpWaves; ++w) {
                if (vtopk_better_dev(s_wave_f[w], s_wave_i[w], best_s, best_id)) {
                    best_s  = s_wave_f[w];
                    best_id = s_wave_i[w];
                }
            }
            mailbox->sampled_tokens[b] = best_id;
        }
        __syncthreads();
    }

    if (tid == 0u && mailbox != nullptr) {
        runtime::batch_mailbox_publish_device(mailbox, step_seq, eff_b, 0u);
    }
}

core::Status check_tp_launch(const char* name) {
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

core::Status hip_launch_tp_add_peer(
    const runtime::HipStream& stream,
    const TpAddPeerParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t is_fp16 = params.inputs_are_fp16 ? 1u : 0u;
    if (params.post_norm_w_f32 == nullptr) {
        const uint64_t total = static_cast<uint64_t>(params.T) * static_cast<uint64_t>(params.H);
        const uint32_t grid  = static_cast<uint32_t>((total + kTpThreads - 1ull) / kTpThreads);
        hipLaunchKernelGGL(
            k_tp_add_peer_elem,
            dim3(grid, 1u, 1u),
            dim3(kTpThreads, 1u, 1u),
            0,
            stream.native_handle(),
            params.local_partial_dev,
            params.peer_partial_dev,
            params.peer_ptrs_dev,
            params.residual_f32,
            params.out_f32,
            static_cast<uint16_t*>(params.out_f16),
            params.world_size,
            total,
            is_fp16);
        return check_tp_launch("k_tp_add_peer_elem");
    }
    hipLaunchKernelGGL(
        k_tp_add_peer_postnorm,
        dim3(params.T, 1u, 1u),
        dim3(kTpThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.local_partial_dev,
        params.peer_partial_dev,
        params.peer_ptrs_dev,
        params.post_norm_w_f32,
        params.residual_f32,
        params.out_f32,
        static_cast<uint16_t*>(params.out_f16),
        params.world_size,
        params.H,
        params.rms_eps,
        is_fp16);
    return check_tp_launch("k_tp_add_peer_postnorm");
}

core::Status hip_launch_apply_grammar_bitmask(
    const runtime::HipStream& stream,
    const GrammarBitmaskParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_apply_grammar_bitmask,
        dim3(params.T, 1u, 1u),
        dim3(kTpThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.logits_f32,
        params.bitmask_dev,
        params.step_params_dev,
        params.vocab_local,
        params.vocab_offset,
        params.vocab_total,
        params.bitmask_stride_words);
    return check_tp_launch("k_apply_grammar_bitmask");
}

core::Status hip_launch_apply_grammar_bitmask_batched(
    const runtime::HipStream& stream,
    const GrammarBitmaskBatchedParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_apply_grammar_bitmask_batched,
        dim3(params.B, 1u, 1u),
        dim3(kTpThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.logits_f32,
        params.batch_params_dev,
        params.vocab_local,
        params.vocab_offset,
        params.vocab_total);
    return check_tp_launch("k_apply_grammar_bitmask_batched");
}

core::Status hip_launch_tp_vtopk_local(
    const runtime::HipStream& stream,
    const VTopKLocalParams& params,
    uint32_t num_blocks) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    VTopKRow* block_dst = (num_blocks == 1u) ? params.out_rows_dev : static_cast<VTopKRow*>(params.scratch);
    const bool  has_xform   = (std::fabs(params.logit_scale - 1.0f) > 1e-7f) || (params.softcap > 0.0f);
    const float inv_softcap = (params.softcap > 0.0f) ? (1.0f / params.softcap) : 0.0f;
    if (params.skip_lse) {
        if (has_xform) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_vtopk_block_pass<true, true>),
                dim3(num_blocks, params.T, 1u),
                dim3(kTpThreads, 1u, 1u),
                0,
                stream.native_handle(),
                params.logits_f32,
                block_dst,
                params.vocab_local,
                params.vocab_offset,
                num_blocks,
                params.k,
                params.logit_scale,
                params.softcap,
                inv_softcap);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_vtopk_block_pass<true, false>),
                dim3(num_blocks, params.T, 1u),
                dim3(kTpThreads, 1u, 1u),
                0,
                stream.native_handle(),
                params.logits_f32,
                block_dst,
                params.vocab_local,
                params.vocab_offset,
                num_blocks,
                params.k,
                1.0f,
                0.0f,
                0.0f);
        }
    } else {
        if (has_xform) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_vtopk_block_pass<false, true>),
                dim3(num_blocks, params.T, 1u),
                dim3(kTpThreads, 1u, 1u),
                0,
                stream.native_handle(),
                params.logits_f32,
                block_dst,
                params.vocab_local,
                params.vocab_offset,
                num_blocks,
                params.k,
                params.logit_scale,
                params.softcap,
                inv_softcap);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_vtopk_block_pass<false, false>),
                dim3(num_blocks, params.T, 1u),
                dim3(kTpThreads, 1u, 1u),
                0,
                stream.native_handle(),
                params.logits_f32,
                block_dst,
                params.vocab_local,
                params.vocab_offset,
                num_blocks,
                params.k,
                1.0f,
                0.0f,
                0.0f);
        }
    }
    if (auto st = check_tp_launch("k_vtopk_block_pass"); !st.ok()) {
        return st;
    }
    if (num_blocks > 1u) {
        hipLaunchKernelGGL(
            k_vtopk_reduce_blocks,
            dim3(params.T, 1u, 1u),
            dim3(kTpThreads, 1u, 1u),
            0,
            stream.native_handle(),
            static_cast<const VTopKRow*>(params.scratch),
            params.out_rows_dev,
            num_blocks,
            params.k);
        return check_tp_launch("k_vtopk_reduce_blocks");
    }
    return core::Status::Ok();
}

core::Status hip_launch_tp_vtopk_merge_ranks(
    const runtime::HipStream& stream,
    const VTopKMergeRanksParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_vtopk_merge_ranks,
        dim3(params.T, 1u, 1u),
        dim3(kTpThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.rank_rows_dev,
        params.out_rows_dev,
        params.world_size,
        params.k);
    return check_tp_launch("k_vtopk_merge_ranks");
}

core::Status hip_launch_gpu_dfs_reject_sample(
    const runtime::HipStream& stream,
    const DfsSampleParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_gpu_dfs_reject_sample,
        dim3(1u, 1u, 1u),
        dim3(kTpThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.vtopk_dev,
        params.draft_tokens_dev,
        params.tree_parent_dev,
        params.draft_probs_dev,
        params.history_tokens_dev,
        params.step_params_dev,
        params.mailbox_dev,
        params.step_seq,
        params.T,
        params.n_nodes,
        params.history_len,
        params.temperature,
        params.top_k,
        params.top_p,
        params.min_p,
        params.typical_p,
        params.repeat_penalty,
        params.presence_penalty,
        params.frequency_penalty,
        params.rng_seed,
        params.rng_counter);
    return check_tp_launch("k_gpu_dfs_reject_sample");
}

core::Status hip_launch_gpu_batch_sample(
    const runtime::HipStream& stream,
    const BatchSampleParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_gpu_batch_sample,
        dim3(1u, 1u, 1u),
        dim3(kTpThreads, 1u, 1u),
        0,
        stream.native_handle(),
        params.vtopk_dev,
        params.batch_params_dev,
        params.mailbox_dev,
        params.B);
    return check_tp_launch("k_gpu_batch_sample");
}

namespace {
__launch_bounds__(32)
__global__ void k_tp_sampler_preload_nop() {}
} // namespace

core::Status hip_preload_tp_sampler_module(const runtime::HipStream& stream) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        k_tp_sampler_preload_nop,
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle());
    return check_tp_launch("k_tp_sampler_preload_nop");
}

} // namespace valinor::engine::kernels::detail
