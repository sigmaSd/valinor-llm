#include "valinor/engine/kv/elastic_kv.hpp"

#include "kernels/kv_device_helpers.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "Valinor Native GPU kernels require Wave32 (ADR-0003)");
#endif
#if !defined(__GFX11__) && !defined(__GFX12__)
#error "Valinor Native GPU kernels target RDNA3 (__GFX11__) and RDNA4 (__GFX12__) Wave32 only (ADR-0003)"
#endif
#endif

namespace valinor::engine::kv::detail {

namespace {

using namespace valinor::engine::kernels;
using namespace valinor::engine::kernels::device;

constexpr uint32_t kElasticThreads  = 128u; // 4 Wave32s
constexpr uint32_t kElasticWaves    = 4u;
constexpr uint32_t kElasticMaxSubs  = 8u;   // head_dim <= 256

__device__ __forceinline__ float elastic_dequant_lane_runtime_dev(
    KvDtype dtype,
    const uint8_t* __restrict__ head_base,
    uint32_t head_dim,
    uint32_t tok_in_blk,
    uint32_t sb,
    uint32_t lane) {
    switch (dtype) {
        case KvDtype::F16: return kv_dequant_lane_dev<KvDtype::F16>(head_base, head_dim, tok_in_blk, sb, lane);
        case KvDtype::Fp8: return kv_dequant_lane_dev<KvDtype::Fp8>(head_base, head_dim, tok_in_blk, sb, lane);
        case KvDtype::Q8:  return kv_dequant_lane_dev<KvDtype::Q8>(head_base, head_dim, tok_in_blk, sb, lane);
        case KvDtype::Q6:  return kv_dequant_lane_dev<KvDtype::Q6>(head_base, head_dim, tok_in_blk, sb, lane);
        case KvDtype::Q5:  return kv_dequant_lane_dev<KvDtype::Q5>(head_base, head_dim, tok_in_blk, sb, lane);
        default:           return kv_dequant_lane_dev<KvDtype::Q4>(head_base, head_dim, tok_in_blk, sb, lane);
    }
}

__device__ __forceinline__ float elastic_sigmoid_dev(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return 1.0f;
    }
    return 1.0f / (1.0f + expf(-x));
}

// Shared Wave32 body for both K and V down-quantization:
// Grid: (num_pairs, n_head_kv, 1), Block: (128, 1, 1) = 4 Wave32s.
// Stages all 16 tokens of one head into LDS before writing destination so BOTH
// dual-tier pool migration (src != dst) and in-place re-encoding (src == dst) are 100% race-free.
__device__ __forceinline__ void elastic_kv_downquant_plane_body(
    const uint8_t* __restrict__ near_pool,
    uint8_t* __restrict__ far_pool,
    const ElasticBlockPair* __restrict__ pairs,
    uint32_t n_head_kv,
    uint32_t head_dim,
    KvDtype near_dtype,
    KvDtype far_dtype,
    uint32_t in_place_flag) {
    __shared__ float vals_lds[kKvBlockSize][256];

    const uint32_t pair_idx = blockIdx.x;
    const uint32_t h_kv     = blockIdx.y;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;
    const uint32_t n_sub    = head_dim >> 5u;

    const ElasticBlockPair pair = pairs[pair_idx];
    const uint32_t src_blk      = static_cast<uint32_t>(pair.src_block);
    const uint32_t dst_blk      = static_cast<uint32_t>(pair.dst_block);

    const uint8_t* src_head_base =
        near_pool + kv_head_base_offset_dev(near_dtype, n_head_kv, head_dim, src_blk, h_kv);

    for (uint32_t tok = wave_id; tok < kKvBlockSize; tok += kElasticWaves) {
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            vals_lds[tok][(sb << 5u) + lane] =
                elastic_dequant_lane_runtime_dev(near_dtype, src_head_base, head_dim, tok, sb, lane);
        }
    }
    __syncthreads();

    uint8_t* dst_head_base =
        (in_place_flag != 0u)
            ? (far_pool + kv_head_base_offset_dev(near_dtype, n_head_kv, head_dim, dst_blk, h_kv))
            : (far_pool + kv_head_base_offset_dev(far_dtype, n_head_kv, head_dim, dst_blk, h_kv));

    for (uint32_t tok = wave_id; tok < kKvBlockSize; tok += kElasticWaves) {
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const float val = vals_lds[tok][(sb << 5u) + lane];
            kv_quantize_subblock_wave32_dev(far_dtype, dst_head_base, head_dim, tok, sb, lane, val);
        }
    }
}

__launch_bounds__(kElasticThreads)
__global__ void k_elastic_kv_downquant_k(
    const uint8_t* __restrict__ near_k_pool,
    uint8_t* __restrict__ far_k_pool,
    const ElasticBlockPair* __restrict__ pairs,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t near_k_dtype_u32,
    uint32_t far_k_dtype_u32,
    uint32_t in_place_flag) {
    elastic_kv_downquant_plane_body(
        near_k_pool,
        far_k_pool,
        pairs,
        n_head_kv,
        head_dim,
        static_cast<KvDtype>(near_k_dtype_u32),
        static_cast<KvDtype>(far_k_dtype_u32),
        in_place_flag);
}

__launch_bounds__(kElasticThreads)
__global__ void k_elastic_kv_downquant_v(
    const uint8_t* __restrict__ near_v_pool,
    uint8_t* __restrict__ far_v_pool,
    const ElasticBlockPair* __restrict__ pairs,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t near_v_dtype_u32,
    uint32_t far_v_dtype_u32,
    uint32_t in_place_flag) {
    elastic_kv_downquant_plane_body(
        near_v_pool,
        far_v_pool,
        pairs,
        n_head_kv,
        head_dim,
        static_cast<KvDtype>(near_v_dtype_u32),
        static_cast<KvDtype>(far_v_dtype_u32),
        in_place_flag);
}

// ---------------------------------------------------------------------------
// k_elastic_kv_paged_attention_decode — Wave32 Mixed-Tier Paged Attention Decode
//   Reads near blocks from near_{k,v}_pool (near_{k,v}_dtype) and far blocks
//   (bit-30 tagged in block_table OR block_tiers_dev[idx] != 0) from far_{k,v}_pool
//   (dual-tier) or near_{k,v}_pool at near head stride (in-place), keeping existing
//   uniform paged_attention_k_*.hip 100% untouched.
// ---------------------------------------------------------------------------
__launch_bounds__(kElasticThreads)
__global__ void k_elastic_kv_paged_attention_decode(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ near_k_pool,
    const uint8_t* __restrict__ near_v_pool,
    const uint8_t* __restrict__ far_k_pool,
    const uint8_t* __restrict__ far_v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    float* __restrict__ scratch_f32,
    const runtime::StepParams* __restrict__ step_params_dev,
    const int32_t* __restrict__ block_table_override,
    const uint8_t* __restrict__ block_tiers_dev,
    const uint32_t* __restrict__ tree_mask_override,
    uint32_t T,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t n_kv_fallback,
    uint32_t q_pos_base_fallback,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t num_splits,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag,
    uint32_t near_k_dtype_u32,
    uint32_t near_v_dtype_u32,
    uint32_t far_k_dtype_u32,
    uint32_t far_v_dtype_u32) {
    __shared__ float q_lds[256];
    __shared__ float s_wave_m[kElasticWaves];
    __shared__ float s_wave_l[kElasticWaves];
    __shared__ float s_wave_o[kElasticWaves][256];

    const uint32_t h_q      = blockIdx.x;
    const uint32_t t        = blockIdx.y;
    const uint32_t split_id = blockIdx.z;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_q) / gqa_ratio - gqa_kv_offset)
                                   : (h_q / gqa_ratio);
    const uint32_t n_sub     = head_dim >> 5u;
    const size_t   q_off     = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;

    for (uint32_t d = tid; d < head_dim; d += kElasticThreads) {
        q_lds[d] = kv_u16_f16_to_f32(q_f16[q_off + d]);
    }
    __syncthreads();

    const uint32_t  n_kv_dyn   = (step_params_dev != nullptr) ? step_params_dev->n_kv : n_kv_fallback;
    const uint32_t  q_base_dyn = (step_params_dev != nullptr) ? step_params_dev->pos : q_pos_base_fallback;
    const int32_t*  bt         = (block_table_override != nullptr)
                                     ? block_table_override
                                     : ((step_params_dev != nullptr) ? step_params_dev->kv_block_table_dev : nullptr);
    const uint32_t* tmask      = (tree_mask_override != nullptr)
                                     ? tree_mask_override
                                     : ((step_params_dev != nullptr) ? step_params_dev->tree_mask_dev : nullptr);

    const bool     has_tree   = (tmask != nullptr);
    const uint32_t n_prefix   = (has_tree && n_kv_dyn >= T) ? (n_kv_dyn - T) : 0u;
    const uint32_t tmask_bits = has_tree ? tmask[t] : 0u;
    const uint32_t q_depth    = (has_tree && tmask_bits != 0u)
                                    ? (static_cast<uint32_t>(__popc(tmask_bits)) - 1u)
                                    : t;
    const uint32_t q_pos      = q_base_dyn + q_depth;

    const uint32_t kv_end = (!has_tree && (causal_flag != 0u))
                                ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                                : n_kv_dyn;
    const uint32_t kv_start = (swa_window > 0u && q_pos >= swa_window)
                                  ? (q_pos - swa_window + 1u)
                                  : 0u;

    const uint32_t b_min      = kv_start / kKvBlockSize;
    const uint32_t b_max      = (kv_end > kv_start) ? ((kv_end + kKvBlockSize - 1u) / kKvBlockSize) : b_min;
    const uint32_t total_blks = b_max - b_min;
    const uint32_t blk_start  = b_min + (total_blks * split_id) / num_splits;
    const uint32_t blk_end    = b_min + (total_blks * (split_id + 1u)) / num_splits;

    const KvDtype near_k_dt  = static_cast<KvDtype>(near_k_dtype_u32);
    const KvDtype near_v_dt  = static_cast<KvDtype>(near_v_dtype_u32);
    const KvDtype far_k_dt   = static_cast<KvDtype>(far_k_dtype_u32);
    const KvDtype far_v_dt   = static_cast<KvDtype>(far_v_dtype_u32);
    const bool    in_place_k = (far_k_pool == nullptr || far_k_pool == near_k_pool);
    const bool    in_place_v = (far_v_pool == nullptr || far_v_pool == near_v_pool);

    float o_acc[kElasticMaxSubs];
    #pragma unroll
    for (uint32_t sb = 0u; sb < kElasticMaxSubs; ++sb) {
        o_acc[sb] = 0.0f;
    }
    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (uint32_t b = blk_start + wave_id; b < blk_end; b += kElasticWaves) {
        const uint32_t bt_idx    = (swa_ring_blocks > 0u) ? (b % swa_ring_blocks) : b;
        const int32_t  raw_entry = bt[bt_idx];
        const bool     is_far    = ((raw_entry & kElasticFarBlockBit) != 0) ||
                                   (block_tiers_dev != nullptr && block_tiers_dev[bt_idx] != 0u);
        const uint32_t phys_blk  = static_cast<uint32_t>(raw_entry & ~kElasticFarBlockBit);

        const KvDtype  blk_k_dt = is_far ? far_k_dt : near_k_dt;
        const KvDtype  blk_v_dt = is_far ? far_v_dt : near_v_dt;
        const uint8_t* k_head_base =
            (!is_far)
                ? (near_k_pool + kv_head_base_offset_dev(near_k_dt, n_head_kv, head_dim, phys_blk, h_kv))
                : (in_place_k
                       ? (near_k_pool + kv_head_base_offset_dev(near_k_dt, n_head_kv, head_dim, phys_blk, h_kv))
                       : (far_k_pool + kv_head_base_offset_dev(far_k_dt, n_head_kv, head_dim, phys_blk, h_kv)));
        const uint8_t* v_head_base =
            (!is_far)
                ? (near_v_pool + kv_head_base_offset_dev(near_v_dt, n_head_kv, head_dim, phys_blk, h_kv))
                : (in_place_v
                       ? (near_v_pool + kv_head_base_offset_dev(near_v_dt, n_head_kv, head_dim, phys_blk, h_kv))
                       : (far_v_pool + kv_head_base_offset_dev(far_v_dt, n_head_kv, head_dim, phys_blk, h_kv)));
        const uint32_t blk_kv0 = b * kKvBlockSize;

        float lane_score = -INFINITY;
        float m_blk      = -INFINITY;

        for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
            const uint32_t kv_pos = blk_kv0 + tok;
            bool valid = (kv_pos >= kv_start && kv_pos < kv_end);
            if (valid && has_tree && kv_pos >= n_prefix) {
                const uint32_t tree_idx = kv_pos - n_prefix;
                valid = (tree_idx < 32u) && (((tmask_bits >> tree_idx) & 1u) != 0u);
            }
            float score = -INFINITY;
            if (valid) {
                float dot = 0.0f;
                for (uint32_t sb = 0u; sb < n_sub; ++sb) {
                    const float qv = q_lds[(sb << 5u) + lane];
                    const float kv = elastic_dequant_lane_runtime_dev(blk_k_dt, k_head_base, head_dim, tok, sb, lane);
                    dot = fmaf(qv, kv, dot);
                }
                score = wave32_sum(dot) * scale;
            }
            if (lane == tok) {
                lane_score = score;
            }
            m_blk = fmaxf(m_blk, score);
        }

        if (isfinite(m_blk)) {
            const float m_new = fmaxf(m_w, m_blk);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            #pragma unroll
            for (uint32_t sb = 0u; sb < kElasticMaxSubs; ++sb) {
                o_acc[sb] *= alpha;
            }
            l_w *= alpha;
            m_w = m_new;

            const float lane_p = (lane < kKvBlockSize && isfinite(lane_score)) ? expf(lane_score - m_w) : 0.0f;

            for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
                const float p = __shfl(lane_p, static_cast<int>(tok));
                if (p > 0.0f) {
                    l_w += p;
                    for (uint32_t sb = 0u; sb < n_sub; ++sb) {
                        const float vv = elastic_dequant_lane_runtime_dev(blk_v_dt, v_head_base, head_dim, tok, sb, lane);
                        o_acc[sb] = fmaf(p, vv, o_acc[sb]);
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        s_wave_m[wave_id] = m_w;
        s_wave_l[wave_id] = l_w;
    }
    #pragma unroll
    for (uint32_t sb = 0u; sb < kElasticMaxSubs; ++sb) {
        if (sb < n_sub) {
            s_wave_o[wave_id][(sb << 5u) + lane] = o_acc[sb];
        }
    }
    __syncthreads();

    if (wave_id != 0u) {
        return;
    }

    float m_tot = -INFINITY;
    #pragma unroll
    for (uint32_t w = 0u; w < kElasticWaves; ++w) {
        if (s_wave_l[w] > 0.0f) {
            m_tot = fmaxf(m_tot, s_wave_m[w]);
        }
    }

    float l_tot = 0.0f;
    float w_sc0 = 0.0f, w_sc1 = 0.0f, w_sc2 = 0.0f, w_sc3 = 0.0f;
    if (s_wave_l[0] > 0.0f) { w_sc0 = expf(s_wave_m[0] - m_tot); l_tot += s_wave_l[0] * w_sc0; }
    if (s_wave_l[1] > 0.0f) { w_sc1 = expf(s_wave_m[1] - m_tot); l_tot += s_wave_l[1] * w_sc1; }
    if (s_wave_l[2] > 0.0f) { w_sc2 = expf(s_wave_m[2] - m_tot); l_tot += s_wave_l[2] * w_sc2; }
    if (s_wave_l[3] > 0.0f) { w_sc3 = expf(s_wave_m[3] - m_tot); l_tot += s_wave_l[3] * w_sc3; }

    if (num_splits == 1u) {
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t d = (sb << 5u) + lane;
            float o_val = s_wave_o[0][d] * w_sc0 + s_wave_o[1][d] * w_sc1 +
                          s_wave_o[2][d] * w_sc2 + s_wave_o[3][d] * w_sc3;
            o_val *= inv_l;
            if (gate_f16 != nullptr) {
                o_val *= elastic_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
            }
            if (out_f16 != nullptr) {
                out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
            }
            if (out_f32 != nullptr) {
                out_f32[q_off + d] = o_val;
            }
        }
    } else {
        const size_t slot_stride = static_cast<size_t>(head_dim) + 4u;
        const size_t slot_idx    = (static_cast<size_t>(t) * n_head_q + h_q) * num_splits + split_id;
        float*       dst         = scratch_f32 + slot_idx * slot_stride;
        if (lane == 0u) {
            dst[0] = m_tot;
            dst[1] = l_tot;
        }
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t d = (sb << 5u) + lane;
            dst[4u + d] = s_wave_o[0][d] * w_sc0 + s_wave_o[1][d] * w_sc1 +
                          s_wave_o[2][d] * w_sc2 + s_wave_o[3][d] * w_sc3;
        }
    }
}

// ---------------------------------------------------------------------------
// k_elastic_kv_paged_attention_decode_batched — Wave32 Mixed-Tier Batched Decode
//   Reads per-slot positions, seq_lens, and block tables from BatchStepParams.
// ---------------------------------------------------------------------------
__launch_bounds__(kElasticThreads)
__global__ void k_elastic_kv_paged_attention_decode_batched(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ near_k_pool,
    const uint8_t* __restrict__ near_v_pool,
    const uint8_t* __restrict__ far_k_pool,
    const uint8_t* __restrict__ far_v_pool,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    float* __restrict__ scratch_f32,
    const runtime::BatchStepParams* __restrict__ batch_params_dev,
    uint32_t n_head_q,
    uint32_t n_head_kv,
    uint32_t head_dim,
    uint32_t swa_window,
    uint32_t swa_ring_blocks,
    uint32_t num_splits,
    uint32_t gqa_ratio_override,
    uint32_t gqa_q_offset,
    uint32_t gqa_kv_offset,
    float scale,
    uint32_t causal_flag,
    uint32_t near_k_dtype_u32,
    uint32_t near_v_dtype_u32,
    uint32_t far_k_dtype_u32,
    uint32_t far_v_dtype_u32) {
    __shared__ float q_lds[256];
    __shared__ float s_wave_m[kElasticWaves];
    __shared__ float s_wave_l[kElasticWaves];
    __shared__ float s_wave_o[kElasticWaves][256];

    const uint32_t h_q      = blockIdx.x;
    const uint32_t slot_b   = blockIdx.y;
    const uint32_t split_id = blockIdx.z;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave_id  = tid >> 5u;
    const uint32_t lane     = tid & 31u;

    const uint32_t gqa_ratio = (gqa_ratio_override > 0u) ? gqa_ratio_override : (n_head_q / n_head_kv);
    const uint32_t h_kv      = (gqa_ratio_override > 0u)
                                   ? ((gqa_q_offset + h_q) / gqa_ratio - gqa_kv_offset)
                                   : (h_q / gqa_ratio);
    const uint32_t n_sub     = head_dim >> 5u;
    const size_t   q_off     = (static_cast<size_t>(slot_b) * n_head_q + h_q) * head_dim;

    for (uint32_t d = tid; d < head_dim; d += kElasticThreads) {
        q_lds[d] = kv_u16_f16_to_f32(q_f16[q_off + d]);
    }
    __syncthreads();

    const uint32_t q_pos    = batch_params_dev->positions[slot_b];
    const uint32_t n_kv_dyn = batch_params_dev->seq_lens[slot_b];
    const int32_t* bt       = (swa_ring_blocks > 0u)
                                  ? (batch_params_dev->swa_block_tables_dev + batch_params_dev->swa_bt_offsets[slot_b])
                                  : (batch_params_dev->full_block_tables_dev + batch_params_dev->full_bt_offsets[slot_b]);

    const uint32_t kv_end   = (causal_flag != 0u)
                                  ? ((q_pos + 1u < n_kv_dyn) ? (q_pos + 1u) : n_kv_dyn)
                                  : n_kv_dyn;
    const uint32_t kv_start = (swa_window > 0u && q_pos >= swa_window)
                                  ? (q_pos - swa_window + 1u)
                                  : 0u;

    const uint32_t b_min      = kv_start / kKvBlockSize;
    const uint32_t b_max      = (kv_end > kv_start) ? ((kv_end + kKvBlockSize - 1u) / kKvBlockSize) : b_min;
    const uint32_t total_blks = b_max - b_min;
    const uint32_t blk_start  = b_min + (total_blks * split_id) / num_splits;
    const uint32_t blk_end    = b_min + (total_blks * (split_id + 1u)) / num_splits;

    const KvDtype near_k_dt  = static_cast<KvDtype>(near_k_dtype_u32);
    const KvDtype near_v_dt  = static_cast<KvDtype>(near_v_dtype_u32);
    const KvDtype far_k_dt   = static_cast<KvDtype>(far_k_dtype_u32);
    const KvDtype far_v_dt   = static_cast<KvDtype>(far_v_dtype_u32);
    const bool    in_place_k = (far_k_pool == nullptr || far_k_pool == near_k_pool);
    const bool    in_place_v = (far_v_pool == nullptr || far_v_pool == near_v_pool);

    float o_acc[kElasticMaxSubs];
    #pragma unroll
    for (uint32_t sb = 0u; sb < kElasticMaxSubs; ++sb) {
        o_acc[sb] = 0.0f;
    }
    float m_w = -INFINITY;
    float l_w = 0.0f;

    for (uint32_t b = blk_start + wave_id; b < blk_end; b += kElasticWaves) {
        const uint32_t bt_idx    = (swa_ring_blocks > 0u) ? (b % swa_ring_blocks) : b;
        const int32_t  raw_entry = bt[bt_idx];
        const bool     is_far    = ((raw_entry & kElasticFarBlockBit) != 0);
        const uint32_t phys_blk  = static_cast<uint32_t>(raw_entry & ~kElasticFarBlockBit);

        const KvDtype  blk_k_dt = is_far ? far_k_dt : near_k_dt;
        const KvDtype  blk_v_dt = is_far ? far_v_dt : near_v_dt;
        const uint8_t* k_head_base =
            (!is_far)
                ? (near_k_pool + kv_head_base_offset_dev(near_k_dt, n_head_kv, head_dim, phys_blk, h_kv))
                : (in_place_k
                       ? (near_k_pool + kv_head_base_offset_dev(near_k_dt, n_head_kv, head_dim, phys_blk, h_kv))
                       : (far_k_pool + kv_head_base_offset_dev(far_k_dt, n_head_kv, head_dim, phys_blk, h_kv)));
        const uint8_t* v_head_base =
            (!is_far)
                ? (near_v_pool + kv_head_base_offset_dev(near_v_dt, n_head_kv, head_dim, phys_blk, h_kv))
                : (in_place_v
                       ? (near_v_pool + kv_head_base_offset_dev(near_v_dt, n_head_kv, head_dim, phys_blk, h_kv))
                       : (far_v_pool + kv_head_base_offset_dev(far_v_dt, n_head_kv, head_dim, phys_blk, h_kv)));
        const uint32_t blk_kv0 = b * kKvBlockSize;

        float lane_score = -INFINITY;
        float m_blk      = -INFINITY;

        for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
            const uint32_t kv_pos = blk_kv0 + tok;
            const bool     valid  = (kv_pos >= kv_start && kv_pos < kv_end);
            float          score  = -INFINITY;
            if (valid) {
                float dot = 0.0f;
                for (uint32_t sb = 0u; sb < n_sub; ++sb) {
                    const float qv = q_lds[(sb << 5u) + lane];
                    const float kv = elastic_dequant_lane_runtime_dev(blk_k_dt, k_head_base, head_dim, tok, sb, lane);
                    dot = fmaf(qv, kv, dot);
                }
                score = wave32_sum(dot) * scale;
            }
            if (lane == tok) {
                lane_score = score;
            }
            m_blk = fmaxf(m_blk, score);
        }

        if (isfinite(m_blk)) {
            const float m_new = fmaxf(m_w, m_blk);
            const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            #pragma unroll
            for (uint32_t sb = 0u; sb < kElasticMaxSubs; ++sb) {
                o_acc[sb] *= alpha;
            }
            l_w *= alpha;
            m_w = m_new;

            const float lane_p = (lane < kKvBlockSize && isfinite(lane_score)) ? expf(lane_score - m_w) : 0.0f;

            for (uint32_t tok = 0u; tok < kKvBlockSize; ++tok) {
                const float p = __shfl(lane_p, static_cast<int>(tok));
                if (p > 0.0f) {
                    l_w += p;
                    for (uint32_t sb = 0u; sb < n_sub; ++sb) {
                        const float vv = elastic_dequant_lane_runtime_dev(blk_v_dt, v_head_base, head_dim, tok, sb, lane);
                        o_acc[sb] = fmaf(p, vv, o_acc[sb]);
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        s_wave_m[wave_id] = m_w;
        s_wave_l[wave_id] = l_w;
    }
    #pragma unroll
    for (uint32_t sb = 0u; sb < kElasticMaxSubs; ++sb) {
        if (sb < n_sub) {
            s_wave_o[wave_id][(sb << 5u) + lane] = o_acc[sb];
        }
    }
    __syncthreads();

    if (wave_id != 0u) {
        return;
    }

    float m_tot = -INFINITY;
    #pragma unroll
    for (uint32_t w = 0u; w < kElasticWaves; ++w) {
        if (s_wave_l[w] > 0.0f) {
            m_tot = fmaxf(m_tot, s_wave_m[w]);
        }
    }

    float l_tot = 0.0f;
    float w_sc0 = 0.0f, w_sc1 = 0.0f, w_sc2 = 0.0f, w_sc3 = 0.0f;
    if (s_wave_l[0] > 0.0f) { w_sc0 = expf(s_wave_m[0] - m_tot); l_tot += s_wave_l[0] * w_sc0; }
    if (s_wave_l[1] > 0.0f) { w_sc1 = expf(s_wave_m[1] - m_tot); l_tot += s_wave_l[1] * w_sc1; }
    if (s_wave_l[2] > 0.0f) { w_sc2 = expf(s_wave_m[2] - m_tot); l_tot += s_wave_l[2] * w_sc2; }
    if (s_wave_l[3] > 0.0f) { w_sc3 = expf(s_wave_m[3] - m_tot); l_tot += s_wave_l[3] * w_sc3; }

    if (num_splits == 1u) {
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t d = (sb << 5u) + lane;
            float o_val = s_wave_o[0][d] * w_sc0 + s_wave_o[1][d] * w_sc1 +
                          s_wave_o[2][d] * w_sc2 + s_wave_o[3][d] * w_sc3;
            o_val *= inv_l;
            if (gate_f16 != nullptr) {
                o_val *= elastic_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
            }
            if (out_f16 != nullptr) {
                out_f16[q_off + d] = kv_f32_to_u16_f16(o_val);
            }
            if (out_f32 != nullptr) {
                out_f32[q_off + d] = o_val;
            }
        }
    } else {
        const size_t slot_stride = static_cast<size_t>(head_dim) + 4u;
        const size_t slot_idx    = (static_cast<size_t>(slot_b) * n_head_q + h_q) * num_splits + split_id;
        float*       dst         = scratch_f32 + slot_idx * slot_stride;
        if (lane == 0u) {
            dst[0] = m_tot;
            dst[1] = l_tot;
        }
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t d = (sb << 5u) + lane;
            dst[4u + d] = s_wave_o[0][d] * w_sc0 + s_wave_o[1][d] * w_sc1 +
                          s_wave_o[2][d] * w_sc2 + s_wave_o[3][d] * w_sc3;
        }
    }
}

// Deterministic Split-KV merge in fixed order 0..num_splits-1 (ZERO atomicAdd, Wave32)
__launch_bounds__(32)
__global__ void k_elastic_kv_split_merge(
    const float* __restrict__ scratch_f32,
    const uint16_t* __restrict__ gate_f16,
    uint16_t* __restrict__ out_f16,
    float* __restrict__ out_f32,
    uint32_t n_head_q,
    uint32_t head_dim,
    uint32_t num_splits) {
    const uint32_t h_q   = blockIdx.x;
    const uint32_t t     = blockIdx.y;
    const uint32_t lane  = threadIdx.x;
    const uint32_t n_sub = head_dim >> 5u;

    const size_t slot_stride = static_cast<size_t>(head_dim) + 4u;
    const size_t base_slot   = (static_cast<size_t>(t) * n_head_q + h_q) * num_splits;
    const size_t q_off       = (static_cast<size_t>(t) * n_head_q + h_q) * head_dim;

    const float ms0      = (lane < num_splits) ? scratch_f32[(base_slot + lane) * slot_stride + 0u] : -INFINITY;
    const float ls0      = (lane < num_splits) ? scratch_f32[(base_slot + lane) * slot_stride + 1u] : 0.0f;
    const float m_global = wave32_max((ls0 > 0.0f) ? ms0 : -INFINITY);
    const float w0       = (ls0 > 0.0f) ? expf(ms0 - m_global) : 0.0f;
    const float l_global = wave32_sum(ls0 * w0);
    const float inv_l    = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    float o_acc[kElasticMaxSubs];
    #pragma unroll
    for (uint32_t sb = 0u; sb < kElasticMaxSubs; ++sb) {
        o_acc[sb] = 0.0f;
    }

    for (uint32_t s = 0u; s < num_splits; ++s) {
        const float w = __shfl(w0, static_cast<int>(s));
        if (w == 0.0f) {
            continue;
        }
        const float* src = scratch_f32 + (base_slot + s) * slot_stride;
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t d = (sb << 5u) + lane;
            o_acc[sb] = fmaf(src[4u + d], w, o_acc[sb]);
        }
    }

    for (uint32_t sb = 0u; sb < n_sub; ++sb) {
        const uint32_t d = (sb << 5u) + lane;
        float val = o_acc[sb] * inv_l;
        if (gate_f16 != nullptr) {
            val *= elastic_sigmoid_dev(kv_u16_f16_to_f32(gate_f16[q_off + d]));
        }
        if (out_f16 != nullptr) {
            out_f16[q_off + d] = kv_f32_to_u16_f16(val);
        }
        if (out_f32 != nullptr) {
            out_f32[q_off + d] = val;
        }
    }
}

} // namespace

core::Status hip_launch_elastic_kv_downquant(
    const runtime::HipStream& stream,
    const ElasticKvDownquantParams& params) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    const dim3 grid(params.num_pairs, params.n_head_kv, 1u);
    const dim3 block(kElasticThreads, 1u, 1u);
    const uint32_t in_place_flag = params.in_place ? 1u : 0u;

    if (params.near_k_pool != nullptr) {
        uint8_t* dst_k = static_cast<uint8_t*>(
            params.in_place ? const_cast<void*>(params.near_k_pool) : params.far_k_pool);
        hipLaunchKernelGGL(
            k_elastic_kv_downquant_k,
            grid,
            block,
            0,
            stream.native_handle(),
            static_cast<const uint8_t*>(params.near_k_pool),
            dst_k,
            params.pairs_dev,
            params.n_head_kv,
            params.head_dim,
            static_cast<uint32_t>(params.near_k_dtype),
            static_cast<uint32_t>(params.far_k_dtype),
            in_place_flag);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_elastic_kv_downquant_k", stream.device_id());
        }
    }

    if (params.near_v_pool != nullptr) {
        uint8_t* dst_v = static_cast<uint8_t*>(
            params.in_place ? const_cast<void*>(params.near_v_pool) : params.far_v_pool);
        hipLaunchKernelGGL(
            k_elastic_kv_downquant_v,
            grid,
            block,
            0,
            stream.native_handle(),
            static_cast<const uint8_t*>(params.near_v_pool),
            dst_v,
            params.pairs_dev,
            params.n_head_kv,
            params.head_dim,
            static_cast<uint32_t>(params.near_v_dtype),
            static_cast<uint32_t>(params.far_v_dtype),
            in_place_flag);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_elastic_kv_downquant_v", stream.device_id());
        }
    }

    return core::Status::Ok();
}

core::Status hip_launch_elastic_kv_paged_attention_decode(
    const runtime::HipStream& stream,
    const ElasticKvAttentionParams& params,
    uint32_t num_splits) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    const float eff_scale =
        (params.scale > 0.0f) ? params.scale : (1.0f / std::sqrt(static_cast<float>(params.head_dim)));

    hipLaunchKernelGGL(
        k_elastic_kv_paged_attention_decode,
        dim3(params.n_head_q, params.T, num_splits),
        dim3(kElasticThreads, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const uint16_t*>(params.q_f16),
        static_cast<const uint8_t*>(params.near_k_pool),
        static_cast<const uint8_t*>(params.near_v_pool),
        static_cast<const uint8_t*>(params.far_k_pool),
        static_cast<const uint8_t*>(params.far_v_pool),
        static_cast<const uint16_t*>(params.gate_f16_opt),
        static_cast<uint16_t*>(params.out_f16),
        params.out_f32,
        static_cast<float*>(params.scratch),
        params.step_params_dev,
        params.block_table_dev,
        params.block_tiers_dev,
        params.tree_mask_dev,
        params.T,
        params.n_head_q,
        params.n_head_kv,
        params.head_dim,
        params.n_kv,
        params.q_pos_base,
        params.swa_window,
        params.swa_ring_blocks,
        num_splits,
        params.gqa_ratio_override,
        params.gqa_q_offset,
        params.gqa_kv_offset,
        eff_scale,
        params.causal ? 1u : 0u,
        static_cast<uint32_t>(params.near_k_dtype),
        static_cast<uint32_t>(params.near_v_dtype),
        static_cast<uint32_t>(params.far_k_dtype),
        static_cast<uint32_t>(params.far_v_dtype));
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_elastic_kv_paged_attention_decode", stream.device_id());
    }

    if (num_splits > 1u) {
        hipLaunchKernelGGL(
            k_elastic_kv_split_merge,
            dim3(params.n_head_q, params.T, 1u),
            dim3(32u, 1u, 1u),
            0,
            stream.native_handle(),
            static_cast<const float*>(params.scratch),
            static_cast<const uint16_t*>(params.gate_f16_opt),
            static_cast<uint16_t*>(params.out_f16),
            params.out_f32,
            params.n_head_q,
            params.head_dim,
            num_splits);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_elastic_kv_split_merge", stream.device_id());
        }
    }

    return core::Status::Ok();
}

core::Status hip_launch_elastic_kv_paged_attention_batched(
    const runtime::HipStream& stream,
    const ElasticKvAttentionBatchedParams& params,
    uint32_t num_splits) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }

    const float eff_scale =
        (params.scale > 0.0f) ? params.scale : (1.0f / std::sqrt(static_cast<float>(params.head_dim)));

    hipLaunchKernelGGL(
        k_elastic_kv_paged_attention_decode_batched,
        dim3(params.n_head_q, params.B, num_splits),
        dim3(kElasticThreads, 1u, 1u),
        0,
        stream.native_handle(),
        static_cast<const uint16_t*>(params.q_f16),
        static_cast<const uint8_t*>(params.near_k_pool),
        static_cast<const uint8_t*>(params.near_v_pool),
        static_cast<const uint8_t*>(params.far_k_pool),
        static_cast<const uint8_t*>(params.far_v_pool),
        static_cast<const uint16_t*>(params.gate_f16_opt),
        static_cast<uint16_t*>(params.out_f16),
        params.out_f32,
        static_cast<float*>(params.scratch),
        params.batch_params_dev,
        params.n_head_q,
        params.n_head_kv,
        params.head_dim,
        params.swa_window,
        params.swa_ring_blocks,
        num_splits,
        params.gqa_ratio_override,
        params.gqa_q_offset,
        params.gqa_kv_offset,
        eff_scale,
        params.causal ? 1u : 0u,
        static_cast<uint32_t>(params.near_k_dtype),
        static_cast<uint32_t>(params.near_v_dtype),
        static_cast<uint32_t>(params.far_k_dtype),
        static_cast<uint32_t>(params.far_v_dtype));
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_elastic_kv_paged_attention_decode_batched", stream.device_id());
    }

    if (num_splits > 1u) {
        hipLaunchKernelGGL(
            k_elastic_kv_split_merge,
            dim3(params.n_head_q, params.B, 1u),
            dim3(32u, 1u, 1u),
            0,
            stream.native_handle(),
            static_cast<const float*>(params.scratch),
            static_cast<const uint16_t*>(params.gate_f16_opt),
            static_cast<uint16_t*>(params.out_f16),
            params.out_f32,
            params.n_head_q,
            params.head_dim,
            num_splits);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return runtime::hip_error_status(err, "k_elastic_kv_split_merge", stream.device_id());
        }
    }

    return core::Status::Ok();
}

} // namespace valinor::engine::kv::detail
