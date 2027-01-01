#pragma once

// Equal-Citizenship All-33-Quant MoE GPU Kernels (ADR-0003, ADR-0008, Mandate #4).
// Included at the bottom of gemm_engine.cuh so EVERY quants/<name>.hip TU automatically
// instantiates and registers first-class Tier-A MoE decode, grouped verify/batch,
// grouped FP16 prefill, and RDNA 4 (gfx12) native OCP FP8 grouped prefill kernels!
//
// Zero QuantId branching, zero GPU atomics, zero VGPR spill (private_segment_size == 0),
// zero inline transcendental ASM, and 100% static HIP Graph capturable.

namespace valinor::engine::kernels::device {

__device__ __forceinline__ float moe_apply_relu2(float v) {
    return (v > 0.0f) ? (v * v) : 0.0f;
}

template <typename OutT, bool kRelu2>
__device__ __forceinline__ void moe_store_elem(OutT* dst, size_t idx, float val) {
    if constexpr (kRelu2) {
        val = moe_apply_relu2(val);
    }
    if constexpr (std::is_same_v<OutT, uint16_t>) {
        dst[idx] = f32_to_u16_f16(val);
    } else {
        dst[idx] = val;
    }
}

__device__ __forceinline__ float moe_dot16_f16_vec(
    const _Float16 w16[16],
    const _Float16* __restrict__ xp,
    uint32_t k_off,
    uint32_t K,
    bool fast_k16,
    float acc) {
    if (fast_k16 && k_off + 16u <= K) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(xp + k_off);
        const uint4 v1 = *reinterpret_cast<const uint4*>(xp + k_off + 8u);
#if defined(__HIP_DEVICE_COMPILE__)
        Half2 wh[8];
        Half2 xh[8];
        __builtin_memcpy(wh, w16, 32u);
        __builtin_memcpy(xh, &v0, 16u);
        __builtin_memcpy(xh + 4u, &v1, 16u);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            acc = __builtin_amdgcn_fdot2(wh[i], xh[i], acc, false);
        }
#else
        _Float16 hx[16];
        __builtin_memcpy(hx, &v0, 16u);
        __builtin_memcpy(hx + 8u, &v1, 16u);
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            acc = fmaf(static_cast<float>(w16[i]), static_cast<float>(hx[i]), acc);
        }
#endif
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float xv = (k_off + i < K) ? static_cast<float>(xp[k_off + i]) : 0.0f;
            acc = fmaf(static_cast<float>(w16[i]), xv, acc);
        }
    }
    return acc;
}

// ---------------------------------------------------------------------------
// 1. T = 1 Direct Indexed Expert Decode Kernel (4 waves = 128t, 32 rows/WG)
//    - Grid: (n_row_tiles, top_k), Block: 128
//    - Balanced contiguous subblock partitioning across all 4 waves (0% wave tail
//      imbalance for ALL K, compact-tail safe, NT streaming + LDS-LUT + fdot2!)
//    - x_per_slot == false (UP):   all K slots read x_f16[0, K]
//    - x_per_slot == true  (DOWN): slot k reads x_f16[k, K]
//    - Zero CPU sync, zero bucketing overhead, supports VRAM + pinned-host pointers.
// ---------------------------------------------------------------------------
template <typename Trait, bool kRelu2, typename OutT>
__launch_bounds__(128)
__global__ void k_moe_decode_t1(
    const void* const* __restrict__ expert_ptrs,
    const int32_t*     __restrict__ topk_ids,
    const _Float16*    __restrict__ x_f16,
    OutT*              __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t n_col_tiles,
    uint32_t row_tile_stride_bytes,
    bool x_per_slot) {
    (void)n_col_tiles;
    union MoeT1Shared {
        float red[4][32];
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
    };
    __shared__ MoeT1Shared smem;

    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, 128u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }

    const uint32_t wave_id  = threadIdx.x >> 5u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t row_tile = blockIdx.x;
    const uint32_t k_slot   = blockIdx.y;

    const int32_t  expert_id = topk_ids[k_slot];
    const auto*    w_data    = static_cast<const uint8_t*>(expert_ptrs[expert_id]);
    const uint8_t* row_tile_base =
        w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(row_tile_stride_bytes);
    const _Float16* x_vec = x_per_slot ? (x_f16 + static_cast<size_t>(k_slot) * K) : x_f16;
    const bool fast_k16   = ((K & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(x_vec) & 15u) == 0u);

    const uint32_t total_sb = (K + 31u) >> 5u;
    const uint32_t sb_begin = (wave_id * total_sb) >> 2u;
    const uint32_t sb_end   = ((wave_id + 1u) * total_sb) >> 2u;

    float acc = 0.0f;
    uint32_t cur_kt = ~0u;
    const uint8_t* tile_ptr = nullptr;
    typename Trait::TileHeader hdr{};

    #pragma unroll 1
    for (uint32_t sb_abs = sb_begin; sb_abs < sb_end; ++sb_abs) {
        const uint32_t kt = sb_abs >> 3u;
        const uint32_t sb = sb_abs & 7u;
        if (kt != cur_kt) {
            cur_kt   = kt;
            tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
            if constexpr (HasNonTemporalDecode<Trait>) {
                hdr = Trait::load_header_nt(tile_ptr, lane);
            } else {
                hdr = Trait::load_header(tile_ptr, lane);
            }
        }
        typename Trait::Chunk32 c;
        if constexpr (HasNonTemporalDecode<Trait>) {
            c = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb);
        } else {
            c = Trait::load_chunk32(tile_ptr, hdr, lane, sb);
        }
        const uint32_t k_sb = sb_abs << 5u;
        #pragma unroll
        for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
            _Float16 w16[16];
            if constexpr (kUseLdsLutDecode<Trait>) {
                Trait::decode_half16_f16_lds(c, half_idx, lds_lut_ptr, w16);
            } else {
                Trait::decode_half16_f16(c, half_idx, w16);
            }
            acc = moe_dot16_f16_vec(w16, x_vec, k_sb + half_idx * 16u, K, fast_k16, acc);
        }
    }

    if constexpr (kUseLdsLutDecode<Trait>) {
        lds_barrier();
    }
    smem.red[wave_id][lane] = acc;
    lds_barrier();

    if (wave_id == 0u) {
        const float sum = (smem.red[0][lane] + smem.red[1][lane]) +
                          (smem.red[2][lane] + smem.red[3][lane]);
        const uint32_t row = row_tile * kTileRows + lane;
        if (row < N) {
            moe_store_elem<OutT, kRelu2>(y_out, static_cast<size_t>(k_slot) * N + row, sum);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. T = 2..16 Grouped Decode/Verify Kernel (Low-M Register-Direct + Wave32 WMMA)
//    - Balanced contiguous subblock partitioning across all 4 waves (0% wave tail
//      imbalance for ALL K, compact-tail safe, 128t / 8 KiB LDS -> 8 WGs/WGP!)
//    - m_cnt == 1:     NT streaming + LDS-LUT + fdot2 (ZERO slow scalar dot_tile_t1!)
//    - m_cnt == 2..4:  loads each weight chunk ONCE and fdot2s against 2..4 vectors in VGPRs
//    - m_cnt == 5..16: non-temporal register-direct Wave32 WMMA (BM=16).
//    - Grid: (n_row_tiles, max_m_tiles), Block: 128 (4 waves).
//    - Works uniformly across ALL 33 active Tier-A QuantTrait<Q> specializations!
// ---------------------------------------------------------------------------
template <typename Trait, bool kRelu2, typename OutT>
__launch_bounds__(128)
__global__ void k_moe_grouped_decode_wmma(
    const void* const* __restrict__ expert_ptrs,
    const uint32_t*    __restrict__ tile_count_dev,
    const uint32_t*    __restrict__ tile_expert_id,
    const uint32_t*    __restrict__ tile_m_start,
    const uint32_t*    __restrict__ tile_m_count,
    const uint32_t*    __restrict__ sorted_pair_idx,
    const _Float16*    __restrict__ x_sorted_f16,
    OutT*              __restrict__ y_sorted,
    uint32_t N,
    uint32_t K,
    uint32_t top_k,
    uint32_t n_col_tiles,
    uint32_t row_tile_stride_bytes) {
    (void)n_col_tiles;
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= tile_count_dev[0]) {
        return;
    }
    const uint32_t m_cnt = tile_m_count[tile_idx];
    if (m_cnt == 0u) {
        return;
    }

    union MoeDecShared {
        float red[4][16][32];
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
    };
    __shared__ MoeDecShared smem;

    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, 128u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }

    const uint32_t wave_id  = threadIdx.x >> 5u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t row_tile = blockIdx.x;

    const uint32_t expert_id = tile_expert_id[tile_idx];
    const uint32_t m_start   = tile_m_start[tile_idx];

    const auto*    w_data = static_cast<const uint8_t*>(expert_ptrs[expert_id]);
    const uint8_t* row_tile_base =
        w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(row_tile_stride_bytes);

    OutT*           y_tile   = y_sorted + static_cast<size_t>(m_start) * N;
    const uint32_t  row      = row_tile * kTileRows + lane;
    const uint32_t  total_sb = (K + 31u) >> 5u;
    const uint32_t  sb_begin = (wave_id * total_sb) >> 2u;
    const uint32_t  sb_end   = ((wave_id + 1u) * total_sb) >> 2u;

    auto resolve_x_row = [&](uint32_t local_m) -> const _Float16* {
        const uint32_t idx = (sorted_pair_idx != nullptr)
            ? (sorted_pair_idx[m_start + local_m] / top_k)
            : (m_start + local_m);
        return x_sorted_f16 + static_cast<size_t>(idx) * K;
    };

    // Fast path A: m_cnt == 1 (NT streaming + LDS-LUT + fdot2 across all 33 quants!)
    if (m_cnt == 1u) {
        const _Float16* x0       = resolve_x_row(0u);
        const bool      fast_k16 = ((K & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(x0) & 15u) == 0u);
        float           acc      = 0.0f;
        uint32_t cur_kt = ~0u;
        const uint8_t* tile_ptr = nullptr;
        typename Trait::TileHeader hdr{};

        #pragma unroll 1
        for (uint32_t sb_abs = sb_begin; sb_abs < sb_end; ++sb_abs) {
            const uint32_t kt = sb_abs >> 3u;
            const uint32_t sb = sb_abs & 7u;
            if (kt != cur_kt) {
                cur_kt   = kt;
                tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
                if constexpr (HasNonTemporalDecode<Trait>) {
                    hdr = Trait::load_header_nt(tile_ptr, lane);
                } else {
                    hdr = Trait::load_header(tile_ptr, lane);
                }
            }
            typename Trait::Chunk32 c;
            if constexpr (HasNonTemporalDecode<Trait>) {
                c = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb);
            } else {
                c = Trait::load_chunk32(tile_ptr, hdr, lane, sb);
            }
            const uint32_t k_sb = sb_abs << 5u;
            #pragma unroll
            for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
                _Float16 w16[16];
                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(c, half_idx, lds_lut_ptr, w16);
                } else {
                    Trait::decode_half16_f16(c, half_idx, w16);
                }
                acc = moe_dot16_f16_vec(w16, x0, k_sb + half_idx * 16u, K, fast_k16, acc);
            }
        }
        if constexpr (kUseLdsLutDecode<Trait>) {
            lds_barrier();
        }
        smem.red[wave_id][0][lane] = acc;
        lds_barrier();
        if (wave_id == 0u && row < N) {
            const float sum = (smem.red[0][0][lane] + smem.red[1][0][lane]) +
                              (smem.red[2][0][lane] + smem.red[3][0][lane]);
            moe_store_elem<OutT, kRelu2>(y_tile, row, sum);
        }
        return;
    }

    // Fast path B: m_cnt == 2..4 (load weight chunk ONCE, fdot2 against 2..4 vectors in registers!)
    if (m_cnt <= 4u) {
        const _Float16* x0 = resolve_x_row(0u);
        const _Float16* x1 = resolve_x_row(1u);
        const _Float16* x2 = (m_cnt > 2u) ? resolve_x_row(2u) : x0;
        const _Float16* x3 = (m_cnt > 3u) ? resolve_x_row(3u) : x0;
        const bool fast_k16 = ((K & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(x_sorted_f16) & 15u) == 0u);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        uint32_t cur_kt = ~0u;
        const uint8_t* tile_ptr = nullptr;
        typename Trait::TileHeader hdr{};

        #pragma unroll 1
        for (uint32_t sb_abs = sb_begin; sb_abs < sb_end; ++sb_abs) {
            const uint32_t kt = sb_abs >> 3u;
            const uint32_t sb = sb_abs & 7u;
            if (kt != cur_kt) {
                cur_kt   = kt;
                tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
                if constexpr (HasNonTemporalDecode<Trait>) {
                    hdr = Trait::load_header_nt(tile_ptr, lane);
                } else {
                    hdr = Trait::load_header(tile_ptr, lane);
                }
            }
            typename Trait::Chunk32 c;
            if constexpr (HasNonTemporalDecode<Trait>) {
                c = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb);
            } else {
                c = Trait::load_chunk32(tile_ptr, hdr, lane, sb);
            }
            const uint32_t k_sb = sb_abs << 5u;
            #pragma unroll
            for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
                _Float16 w16[16];
                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(c, half_idx, lds_lut_ptr, w16);
                } else {
                    Trait::decode_half16_f16(c, half_idx, w16);
                }
                const uint32_t k_off = k_sb + half_idx * 16u;
                acc0 = moe_dot16_f16_vec(w16, x0, k_off, K, fast_k16, acc0);
                acc1 = moe_dot16_f16_vec(w16, x1, k_off, K, fast_k16, acc1);
                if (m_cnt > 2u) acc2 = moe_dot16_f16_vec(w16, x2, k_off, K, fast_k16, acc2);
                if (m_cnt > 3u) acc3 = moe_dot16_f16_vec(w16, x3, k_off, K, fast_k16, acc3);
            }
        }

        if constexpr (kUseLdsLutDecode<Trait>) {
            lds_barrier();
        }
        smem.red[wave_id][0][lane] = acc0;
        smem.red[wave_id][1][lane] = acc1;
        if (m_cnt > 2u) smem.red[wave_id][2][lane] = acc2;
        if (m_cnt > 3u) smem.red[wave_id][3][lane] = acc3;
        lds_barrier();

        if (wave_id < m_cnt && row < N) {
            const float sum = (smem.red[0][wave_id][lane] + smem.red[1][wave_id][lane]) +
                              (smem.red[2][wave_id][lane] + smem.red[3][wave_id][lane]);
            moe_store_elem<OutT, kRelu2>(y_tile, static_cast<size_t>(wave_id) * N + row, sum);
        }
        return;
    }

    // Path C: m_cnt == 5..16 (Wave32 Register-Direct WMMA, balanced subblock range!)
    const uint32_t  t_lane    = lane & 15u;
    const uint32_t  t_clamped = (t_lane < m_cnt) ? t_lane : 0u;
    const _Float16* x_row     = resolve_x_row(t_clamped);
    const bool      fast_k16  = ((K & 15u) == 0u);

    Float8 acc_top = wmma_zero_acc();
    Float8 acc_bot = wmma_zero_acc();
    uint32_t cur_kt = ~0u;
    const uint8_t* tile_ptr = nullptr;
    typename Trait::TileHeader hdr{};

    #pragma unroll 1
    for (uint32_t sb_abs = sb_begin; sb_abs < sb_end; ++sb_abs) {
        const uint32_t kt = sb_abs >> 3u;
        const uint32_t sb = sb_abs & 7u;
        if (kt != cur_kt) {
            cur_kt   = kt;
            tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
            if constexpr (HasNonTemporalDecode<Trait>) {
                hdr = Trait::load_header_nt(tile_ptr, lane);
            } else {
                hdr = Trait::load_header(tile_ptr, lane);
            }
        }
        typename Trait::Chunk32 c;
        if constexpr (HasNonTemporalDecode<Trait>) {
            c = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb);
        } else {
            c = Trait::load_chunk32(tile_ptr, hdr, lane, sb);
        }
        wmma_accum_chunk32_decode<Trait, false>(
            c, x_row, K, sb_abs << 5u, fast_k16, lane, lds_lut_ptr, acc_top, acc_bot);
    }

    if constexpr (kUseLdsLutDecode<Trait>) {
        lds_barrier();
    }

    const uint32_t col = wmma_out_col(lane);
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t t    = wmma_out_row(lane, i);
        const uint32_t swiz = (t & 1u) << 4u;
        smem.red[wave_id][t][col ^ swiz]         = acc_top[i];
        smem.red[wave_id][t][(col + 16u) ^ swiz] = acc_bot[i];
    }
    lds_barrier();

    if (row < N) {
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t t = wave_id + step * 4u;
            if (t < m_cnt) {
                const uint32_t src_col = lane ^ ((t & 1u) << 4u);
                const float sum = (smem.red[0][t][src_col] + smem.red[1][t][src_col]) +
                                  (smem.red[2][t][src_col] + smem.red[3][t][src_col]);
                moe_store_elem<OutT, kRelu2>(y_tile, static_cast<size_t>(t) * N + row, sum);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. T >= 17 Universal Grouped FP16 WMMA Prefill Kernel (Double-Buffered + Pipelined)
//    - Grid: (ceil(N/64), max_m_tiles), Block: 128 (4 waves), BM=64, BN=64, BK=32
//    - Double-buffered LDS (20 KiB total -> 1 barrier per 32-K subblock vs 2!)
//    - Software-prefetched uint4 X + HasRawPrefetch16 / overlapped W decode across WMMAs!
//    - 32 acc VGPRs/wave -> 0 B spill across ALL 33 quants!
// ---------------------------------------------------------------------------
template <typename Trait, bool kRelu2, typename OutT>
__launch_bounds__(128, 2)
__global__ void k_moe_grouped_prefill_fp16(
    const void* const* __restrict__ expert_ptrs,
    const uint32_t*    __restrict__ tile_count_dev,
    const uint32_t*    __restrict__ tile_expert_id,
    const uint32_t*    __restrict__ tile_m_start,
    const uint32_t*    __restrict__ tile_m_count,
    const uint32_t*    __restrict__ sorted_pair_idx,
    const _Float16*    __restrict__ x_sorted_f16,
    OutT*              __restrict__ y_sorted,
    uint32_t N,
    uint32_t K,
    uint32_t top_k,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t row_tile_stride_bytes) {
    (void)n_col_tiles;
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= tile_count_dev[0]) {
        return;
    }
    const uint32_t m_cnt    = tile_m_count[tile_idx];
    const uint32_t total_sb = (K + 31u) >> 5u;
    if (m_cnt == 0u || total_sb == 0u) {
        return;
    }

    __shared__ _Float16 lds_x[2][64][40];
    __shared__ _Float16 lds_w[2][64][40];

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane    = tid & 31u;
    const uint32_t wave_m  = wave_id >> 1u; // 0: tokens 0..31, 1: tokens 32..63
    const uint32_t wave_n  = wave_id & 1u;  // 0: rows   0..31, 1: rows   32..63

    const uint32_t pref_n_tile = blockIdx.x;
    const uint32_t r_base      = pref_n_tile * 64u;
    const uint32_t rt_local    = wave_id >> 1u; // 0..1: 2 row tiles = 64 output rows
    const uint32_t dec_rt      = pref_n_tile * 2u + rt_local;
    const bool     valid_rt    = (dec_rt < n_row_tiles);
    const uint32_t tile_row    = (wave_id & 1u) * 16u + (lane >> 1u); // 0..31
    const uint32_t col_half    = lane & 1u;                            // 0..1 (16 cols)
    const uint32_t lds_w_row   = rt_local * 32u + tile_row;
    const uint32_t lds_w_col   = col_half * 16u;

    const uint32_t x_r0  = tid >> 2u;       // 0..31
    const uint32_t x_r1  = x_r0 + 32u;      // 32..63
    const uint32_t x_col = (tid & 3u) * 8u; // 0, 8, 16, 24

    const uint32_t expert_id = tile_expert_id[tile_idx];
    const uint32_t m_start   = tile_m_start[tile_idx];

    const auto*     w_data = static_cast<const uint8_t*>(expert_ptrs[expert_id]);
    const uint8_t*  w_base = valid_rt ? (w_data + static_cast<size_t>(dec_rt) * static_cast<size_t>(row_tile_stride_bytes)) : nullptr;
    OutT*           y_tile = y_sorted + static_cast<size_t>(m_start) * N;

    const bool fast_k8 = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_sorted_f16) & 15u) == 0u);
    const bool valid_x0 = (x_r0 < m_cnt);
    const bool valid_x1 = (x_r1 < m_cnt);
    const uint32_t x_row_idx0 = valid_x0
        ? ((sorted_pair_idx != nullptr) ? (sorted_pair_idx[m_start + x_r0] / top_k) : (m_start + x_r0))
        : 0u;
    const uint32_t x_row_idx1 = valid_x1
        ? ((sorted_pair_idx != nullptr) ? (sorted_pair_idx[m_start + x_r1] / top_k) : (m_start + x_r1))
        : 0u;
    const _Float16* x_ptr0 = valid_x0 ? (x_sorted_f16 + static_cast<size_t>(x_row_idx0) * K) : nullptr;
    const _Float16* x_ptr1 = valid_x1 ? (x_sorted_f16 + static_cast<size_t>(x_row_idx1) * K) : nullptr;

    auto load_x8_vec = [&](const _Float16* xp, uint32_t k_sb) -> uint4 {
        if (xp == nullptr) {
            return make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t gk = k_sb + x_col;
        if (fast_k8 && gk + 8u <= K) {
            return *reinterpret_cast<const uint4*>(xp + gk);
        }
        _Float16 tmp[8];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            tmp[i] = (gk + i < K) ? xp[gk + i] : static_cast<_Float16>(0.0f);
        }
        uint4 v{};
        __builtin_memcpy(&v, tmp, 16u);
        return v;
    };

    Float8 acc00 = wmma_zero_acc();
    Float8 acc01 = wmma_zero_acc();
    Float8 acc10 = wmma_zero_acc();
    Float8 acc11 = wmma_zero_acc();

    const bool wave_has_m0 = (wave_m * 32u < m_cnt);
    const bool wave_has_m1 = (wave_m * 32u + 16u < m_cnt);
    constexpr bool kHasRawPrefetch = HasRawPrefetch16<Trait>;

    // Prologue: load subblock 0 into buffer 0
    const uint8_t*             dec_tile_ptr = w_base;
    typename Trait::TileHeader hdr{};
    {
        *reinterpret_cast<uint4*>(&lds_x[0][x_r0][x_col]) = load_x8_vec(x_ptr0, 0u);
        *reinterpret_cast<uint4*>(&lds_x[0][x_r1][x_col]) = load_x8_vec(x_ptr1, 0u);
        if (valid_rt) {
            hdr = Trait::load_header(dec_tile_ptr, tile_row);
            _Float16 w16[16];
            Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, col_half, w16);
            uint4 tv0{}, tv1{};
            __builtin_memcpy(&tv0, w16, 16u);
            __builtin_memcpy(&tv1, w16 + 8u, 16u);
            *reinterpret_cast<uint4*>(&lds_w[0][lds_w_row][lds_w_col])      = tv0;
            *reinterpret_cast<uint4*>(&lds_w[0][lds_w_row][lds_w_col + 8u]) = tv1;
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&lds_w[0][lds_w_row][lds_w_col])      = z;
            *reinterpret_cast<uint4*>(&lds_w[0][lds_w_row][lds_w_col + 8u]) = z;
        }
    }
    lds_barrier();

    // Double-buffered pipelined K loop (1 barrier per 32-K subblock!)
    #pragma unroll 1
    for (uint32_t sb_abs = 0u; sb_abs < total_sb; ++sb_abs) {
        const uint32_t cur_buf    = sb_abs & 1u;
        const uint32_t nxt_buf    = cur_buf ^ 1u;
        const uint32_t nxt_sb_abs = sb_abs + 1u;
        const bool     has_next   = (nxt_sb_abs < total_sb);
        const uint32_t nxt_sb     = nxt_sb_abs & 7u;

        uint4 next_xv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 next_xv1 = make_uint4(0u, 0u, 0u, 0u);
        typename TraitRaw16OrEmpty<Trait>::type next_raw_w{};
        if (has_next) {
            const uint32_t k_next = nxt_sb_abs * 32u;
            next_xv0 = load_x8_vec(x_ptr0, k_next);
            next_xv1 = load_x8_vec(x_ptr1, k_next);
            if (valid_rt) {
                if (nxt_sb == 0u) {
                    dec_tile_ptr = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                    hdr          = Trait::load_header(dec_tile_ptr, tile_row);
                }
                if constexpr (kHasRawPrefetch) {
                    next_raw_w = Trait::prefetch_raw_16(dec_tile_ptr, tile_row, nxt_sb * 2u + col_half);
                }
            }
        }

        // First 4 WMMAs (ks = 0) reading from cur_buf
        if (wave_has_m0) {
            const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[cur_buf][wave_m * 32u][0u], 40u, lane);
            const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[cur_buf][wave_n * 32u][0u], 40u, lane);
            const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[cur_buf][wave_n * 32u + 16u][0u], 40u, lane);
            acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
            acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
            if (wave_has_m1) {
                const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[cur_buf][wave_m * 32u + 16u][0u], 40u, lane);
                acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
            }
        }

        // Stage next X & decode next W into nxt_buf (completely independent of cur_buf!)
        if (has_next) {
            *reinterpret_cast<uint4*>(&lds_x[nxt_buf][x_r0][x_col]) = next_xv0;
            *reinterpret_cast<uint4*>(&lds_x[nxt_buf][x_r1][x_col]) = next_xv1;
            if (valid_rt) {
                _Float16 w16[16];
                if constexpr (kHasRawPrefetch) {
                    Trait::decode_raw_16_f16(next_raw_w, hdr, nxt_sb * 2u + col_half, w16);
                } else {
                    Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, nxt_sb * 2u + col_half, w16);
                }
                uint4 tv0{}, tv1{};
                __builtin_memcpy(&tv0, w16, 16u);
                __builtin_memcpy(&tv1, w16 + 8u, 16u);
                *reinterpret_cast<uint4*>(&lds_w[nxt_buf][lds_w_row][lds_w_col])      = tv0;
                *reinterpret_cast<uint4*>(&lds_w[nxt_buf][lds_w_row][lds_w_col + 8u]) = tv1;
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&lds_w[nxt_buf][lds_w_row][lds_w_col])      = z;
                *reinterpret_cast<uint4*>(&lds_w[nxt_buf][lds_w_row][lds_w_col + 8u]) = z;
            }
        }

        // Second 4 WMMAs (ks = 1) reading from cur_buf
        if (wave_has_m0) {
            const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[cur_buf][wave_m * 32u][16u], 40u, lane);
            const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[cur_buf][wave_n * 32u][16u], 40u, lane);
            const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[cur_buf][wave_n * 32u + 16u][16u], 40u, lane);
            acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
            acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
            if (wave_has_m1) {
                const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[cur_buf][wave_m * 32u + 16u][16u], 40u, lane);
                acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
            }
        }
        lds_barrier();
    }

    const uint32_t col  = wmma_out_col(lane);
    const uint32_t row0 = r_base + wave_n * 32u + col;
    const uint32_t row1 = row0 + 16u;
    const uint32_t t0_b = wave_m * 32u;
    const uint32_t t1_b = t0_b + 16u;

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t rm  = wmma_out_row(lane, i);
        const uint32_t lt0 = t0_b + rm;
        const uint32_t lt1 = t1_b + rm;
        if (lt0 < m_cnt) {
            const size_t base0 = static_cast<size_t>(lt0) * N;
            if (row0 < N) moe_store_elem<OutT, kRelu2>(y_tile, base0 + row0, acc00[i]);
            if (row1 < N) moe_store_elem<OutT, kRelu2>(y_tile, base0 + row1, acc01[i]);
        }
        if (lt1 < m_cnt) {
            const size_t base1 = static_cast<size_t>(lt1) * N;
            if (row0 < N) moe_store_elem<OutT, kRelu2>(y_tile, base1 + row0, acc10[i]);
            if (row1 < N) moe_store_elem<OutT, kRelu2>(y_tile, base1 + row1, acc11[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. High-Throughput Grouped FP16 WMMA Prefill Kernel (BM=128, BN=128, BK=32)
//     - Grid: (ceil(N/128), max_m_tiles), Block: 256 (8 waves), ONLY 20 KiB LDS!
//     - Fits experts with <= 128 routed tokens into a SINGLE M-tile -> cuts
//       GDDR6 + PCIe expert weight reads & dequant ALU nearly in HALF vs BM=64!
//     - Software-prefetched uint4 X + HasRawPrefetch16 W across all 16 WMMAs
//       with ping-pong B fragments (exact same 20 KiB / 0 B spill layout as
//       run_gemm_prefill_wmma_128x128_body across ALL 33 Tier-A quants!).
// ---------------------------------------------------------------------------
template <typename Trait, bool kRelu2, typename OutT>
__launch_bounds__(256)
__global__ void k_moe_grouped_prefill_fp16_128x128(
    const void* const* __restrict__ expert_ptrs,
    const uint32_t*    __restrict__ tile_count_dev,
    const uint32_t*    __restrict__ tile_expert_id,
    const uint32_t*    __restrict__ tile_m_start,
    const uint32_t*    __restrict__ tile_m_count,
    const uint32_t*    __restrict__ sorted_pair_idx,
    const _Float16*    __restrict__ x_sorted_f16,
    OutT*              __restrict__ y_sorted,
    uint32_t N,
    uint32_t K,
    uint32_t top_k,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t row_tile_stride_bytes) {
    (void)n_col_tiles;
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= tile_count_dev[0]) {
        return;
    }
    const uint32_t m_cnt    = tile_m_count[tile_idx];
    const uint32_t total_sb = (K + 31u) >> 5u;
    if (m_cnt == 0u || total_sb == 0u) {
        return;
    }

    __shared__ _Float16 lds_x[128][40];
    __shared__ _Float16 lds_w[128][40];

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 5u; // 0..7
    const uint32_t lane    = tid & 31u; // 0..31
    const uint32_t wave_m  = wave_id >> 1u; // 0..3: tokens 0..31, 32..63, 64..95, 96..127
    const uint32_t wave_n  = wave_id & 1u;  // 0..1: rows   0..63, 64..127

    const uint32_t pref_n_tile  = blockIdx.x;
    const uint32_t r_base       = pref_n_tile * 128u;
    const uint32_t rt_idx       = wave_id >> 1u; // 0..3: 4 row tiles = 128 output rows
    const uint32_t dec_rt       = pref_n_tile * 4u + rt_idx;
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);
    const uint32_t tile_row     = (wave_id & 1u) * 16u + (lane >> 1u); // 0..31
    const uint32_t col_half     = lane & 1u;                            // 0..1 (16 cols)
    const uint32_t lds_w_row    = rt_idx * 32u + tile_row;
    const uint32_t lds_w_col    = col_half * 16u;

    const uint32_t x_r0  = tid >> 2u;       // 0..63
    const uint32_t x_r1  = x_r0 + 64u;      // 64..127
    const uint32_t x_col = (tid & 3u) * 8u; // 0, 8, 16, 24

    const uint32_t expert_id = tile_expert_id[tile_idx];
    const uint32_t m_start   = tile_m_start[tile_idx];

    const auto*     w_data = static_cast<const uint8_t*>(expert_ptrs[expert_id]);
    const uint8_t*  w_base = valid_dec_rt ? (w_data + static_cast<size_t>(dec_rt) * static_cast<size_t>(row_tile_stride_bytes)) : nullptr;
    OutT*           y_tile = y_sorted + static_cast<size_t>(m_start) * N;

    const bool fast_k8 = ((K & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(x_sorted_f16) & 15u) == 0u);
    const uint32_t x_row_idx0 = (x_r0 < m_cnt)
        ? ((sorted_pair_idx != nullptr) ? (sorted_pair_idx[m_start + x_r0] / top_k) : (m_start + x_r0))
        : 0u;
    const uint32_t x_row_idx1 = (x_r1 < m_cnt)
        ? ((sorted_pair_idx != nullptr) ? (sorted_pair_idx[m_start + x_r1] / top_k) : (m_start + x_r1))
        : 0u;
    const _Float16* x_ptr0 = (x_r0 < m_cnt) ? (x_sorted_f16 + static_cast<size_t>(x_row_idx0) * K) : nullptr;
    const _Float16* x_ptr1 = (x_r1 < m_cnt) ? (x_sorted_f16 + static_cast<size_t>(x_row_idx1) * K) : nullptr;

    auto load_x8_vec = [&](const _Float16* xp, uint32_t k_sb) -> uint4 {
        if (xp == nullptr) {
            return make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t gk = k_sb + x_col;
        if (fast_k8 && gk + 8u <= K) {
            return *reinterpret_cast<const uint4*>(xp + gk);
        }
        _Float16 tmp[8];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            tmp[i] = (gk + i < K) ? xp[gk + i] : static_cast<_Float16>(0.0f);
        }
        uint4 v{};
        __builtin_memcpy(&v, tmp, 16u);
        return v;
    };

    Float8 acc00 = wmma_zero_acc();
    Float8 acc01 = wmma_zero_acc();
    Float8 acc02 = wmma_zero_acc();
    Float8 acc03 = wmma_zero_acc();
    Float8 acc10 = wmma_zero_acc();
    Float8 acc11 = wmma_zero_acc();
    Float8 acc12 = wmma_zero_acc();
    Float8 acc13 = wmma_zero_acc();

    const bool wave_has_m0 = (wave_m * 32u < m_cnt);
    const bool wave_has_m1 = (wave_m * 32u + 16u < m_cnt);
    constexpr bool kHasRawPrefetch = HasRawPrefetch16<Trait>;

    // Prologue: prefetch subblock 0
    uint4 xv0 = load_x8_vec(x_ptr0, 0u);
    uint4 xv1 = load_x8_vec(x_ptr1, 0u);
    const uint8_t* dec_tile_ptr = w_base;
    typename Trait::TileHeader hdr{};
    typename TraitRaw16OrEmpty<Trait>::type raw_w{};
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
    if (valid_dec_rt) {
        hdr = Trait::load_header(dec_tile_ptr, tile_row);
        if constexpr (kHasRawPrefetch) {
            raw_w = Trait::prefetch_raw_16(dec_tile_ptr, tile_row, col_half);
        } else {
            _Float16 w16[16];
            Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, col_half, w16);
            __builtin_memcpy(&wv0, w16, 16u);
            __builtin_memcpy(&wv1, w16 + 8u, 16u);
        }
    }

    #pragma unroll 1
    for (uint32_t sb_abs = 0u; sb_abs < total_sb; ++sb_abs) {
        const uint32_t cur_sb     = sb_abs & 7u;
        const uint32_t nxt_sb_abs = sb_abs + 1u;
        const bool     has_next   = (nxt_sb_abs < total_sb);
        const uint32_t nxt_sb     = nxt_sb_abs & 7u;

        *reinterpret_cast<uint4*>(&lds_x[x_r0][x_col]) = xv0;
        *reinterpret_cast<uint4*>(&lds_x[x_r1][x_col]) = xv1;
        if constexpr (kHasRawPrefetch) {
            if (valid_dec_rt) {
                _Float16 w16[16];
                Trait::decode_raw_16_f16(raw_w, hdr, cur_sb * 2u + col_half, w16);
                uint4 tv0{}, tv1{};
                __builtin_memcpy(&tv0, w16, 16u);
                __builtin_memcpy(&tv1, w16 + 8u, 16u);
                *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = tv0;
                *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = tv1;
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = z;
                *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = z;
            }
        } else {
            *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = wv0;
            *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = wv1;
        }
        lds_barrier();

        // Prefetch NEXT X and NEXT raw W payload BEFORE all 16 WMMAs (hides GDDR6 & PCIe latency!)
        if (has_next) {
            const uint32_t k_next = nxt_sb_abs * 32u;
            xv0 = load_x8_vec(x_ptr0, k_next);
            xv1 = load_x8_vec(x_ptr1, k_next);
            if constexpr (kHasRawPrefetch) {
                if (valid_dec_rt) {
                    if (nxt_sb == 0u) {
                        dec_tile_ptr = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                        hdr          = Trait::load_header(dec_tile_ptr, tile_row);
                    }
                    raw_w = Trait::prefetch_raw_16(dec_tile_ptr, tile_row, nxt_sb * 2u + col_half);
                }
            }
        }

        // First 8 WMMAs (ks = 0) with ping-pong B fragments
        if (wave_has_m0) {
            const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][0u], 40u, lane);
            WmmaFragAB       b0 = wmma_load_frag_lds(&lds_w[wave_n * 64u + 0u][0u], 40u, lane);
            WmmaFragAB       b1 = wmma_load_frag_lds(&lds_w[wave_n * 64u + 16u][0u], 40u, lane);
            if (wave_has_m1) {
                const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][0u], 40u, lane);
                acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                b0    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 32u][0u], 40u, lane);
                acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
                b1    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 48u][0u], 40u, lane);
                acc02 = wmma_f32_16x16x16_f16(a0, b0, acc02);
                acc12 = wmma_f32_16x16x16_f16(a1, b0, acc12);
                acc03 = wmma_f32_16x16x16_f16(a0, b1, acc03);
                acc13 = wmma_f32_16x16x16_f16(a1, b1, acc13);
            } else {
                acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                b0    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 32u][0u], 40u, lane);
                acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                b1    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 48u][0u], 40u, lane);
                acc02 = wmma_f32_16x16x16_f16(a0, b0, acc02);
                acc03 = wmma_f32_16x16x16_f16(a0, b1, acc03);
            }
        }

        // Decode NEXT W chunk interleaved between ks=0 and ks=1 WMMAs for non-raw-prefetch traits
        if constexpr (!kHasRawPrefetch) {
            if (has_next && valid_dec_rt) {
                if (nxt_sb == 0u) {
                    dec_tile_ptr = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                    hdr          = Trait::load_header(dec_tile_ptr, tile_row);
                }
                _Float16 w16[16];
                Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, nxt_sb * 2u + col_half, w16);
                __builtin_memcpy(&wv0, w16, 16u);
                __builtin_memcpy(&wv1, w16 + 8u, 16u);
            }
        }

        // Second 8 WMMAs (ks = 1) with ping-pong B fragments
        if (wave_has_m0) {
            const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][16u], 40u, lane);
            WmmaFragAB       b0 = wmma_load_frag_lds(&lds_w[wave_n * 64u + 0u][16u], 40u, lane);
            WmmaFragAB       b1 = wmma_load_frag_lds(&lds_w[wave_n * 64u + 16u][16u], 40u, lane);
            if (wave_has_m1) {
                const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][16u], 40u, lane);
                acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                b0    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 32u][16u], 40u, lane);
                acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
                b1    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 48u][16u], 40u, lane);
                acc02 = wmma_f32_16x16x16_f16(a0, b0, acc02);
                acc12 = wmma_f32_16x16x16_f16(a1, b0, acc12);
                acc03 = wmma_f32_16x16x16_f16(a0, b1, acc03);
                acc13 = wmma_f32_16x16x16_f16(a1, b1, acc13);
            } else {
                acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                b0    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 32u][16u], 40u, lane);
                acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                b1    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 48u][16u], 40u, lane);
                acc02 = wmma_f32_16x16x16_f16(a0, b0, acc02);
                acc03 = wmma_f32_16x16x16_f16(a0, b1, acc03);
            }
        }
        lds_barrier();
    }

    if (!wave_has_m0) {
        return;
    }

    const uint32_t col  = wmma_out_col(lane);
    const uint32_t row0 = r_base + wave_n * 64u + col;
    const uint32_t row1 = row0 + 16u;
    const uint32_t row2 = row0 + 32u;
    const uint32_t row3 = row0 + 48u;
    const uint32_t t0_b = wave_m * 32u;
    const uint32_t t1_b = t0_b + 16u;

    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t rm  = wmma_out_row(lane, i);
        const uint32_t lt0 = t0_b + rm;
        const uint32_t lt1 = t1_b + rm;
        if (lt0 < m_cnt) {
            const size_t base0 = static_cast<size_t>(lt0) * N;
            if (row0 < N) moe_store_elem<OutT, kRelu2>(y_tile, base0 + row0, acc00[i]);
            if (row1 < N) moe_store_elem<OutT, kRelu2>(y_tile, base0 + row1, acc01[i]);
            if (row2 < N) moe_store_elem<OutT, kRelu2>(y_tile, base0 + row2, acc02[i]);
            if (row3 < N) moe_store_elem<OutT, kRelu2>(y_tile, base0 + row3, acc03[i]);
        }
        if (wave_has_m1 && lt1 < m_cnt) {
            const size_t base1 = static_cast<size_t>(lt1) * N;
            if (row0 < N) moe_store_elem<OutT, kRelu2>(y_tile, base1 + row0, acc10[i]);
            if (row1 < N) moe_store_elem<OutT, kRelu2>(y_tile, base1 + row1, acc11[i]);
            if (row2 < N) moe_store_elem<OutT, kRelu2>(y_tile, base1 + row2, acc12[i]);
            if (row3 < N) moe_store_elem<OutT, kRelu2>(y_tile, base1 + row3, acc13[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. RDNA 4 (gfx12) Native OCP FP8 E4M3FN Grouped WMMA Prefill Kernel
//    - Works for ALL 33 Tier-A quants via Gfx12Fp8Codec<Trait> AND arbitrary K
//      (including non-256-divisible Cascade-3 dims: 2688, 1856, 960, 896)!
//    - BM=64, BN=64, BK=32, 4 waves (128t), 8 KiB XOR-swizzled double-buffered LDS,
//      only 32 acc VGPRs/wave -> 0 B spill across ALL 33 quants!
// ---------------------------------------------------------------------------
template <typename Trait, bool kRelu2, typename OutT>
__launch_bounds__(128, 2)
__global__ void k_moe_grouped_prefill_gfx12_fp8(
    const void* const* __restrict__ expert_ptrs,
    const float*       __restrict__ fp8_scales,
    const uint32_t*    __restrict__ tile_count_dev,
    const uint32_t*    __restrict__ tile_expert_id,
    const uint32_t*    __restrict__ tile_m_start,
    const uint32_t*    __restrict__ tile_m_count,
    const uint8_t*     __restrict__ x_sorted_fp8,
    const float*       __restrict__ sx_sorted,
    OutT*              __restrict__ y_sorted,
    uint32_t N,
    uint32_t K,
    uint32_t K_pad32,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t row_tile_stride_bytes) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    (void)n_col_tiles;
    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= tile_count_dev[0]) {
        return;
    }
    const uint32_t m_cnt    = tile_m_count[tile_idx];
    const uint32_t total_sb = (K + 31u) >> 5u;
    if (m_cnt == 0u || total_sb == 0u) {
        return;
    }

    using Codec = Gfx12Fp8Codec<Trait>;

    const uint32_t expert_id = tile_expert_id[tile_idx];
    const uint32_t m_start   = tile_m_start[tile_idx];
    const float    raw_ws    = (fp8_scales != nullptr) ? fp8_scales[expert_id] : 1.0f;
    const float    w_scale   = (raw_ws > 0.0f) ? raw_ws : 1.0f;
    const float    inv_ws    = 1.0f / w_scale;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t w_m  = wid >> 1u; // 0..1 -> 32 weight rows each
    const uint32_t w_n  = wid & 1u;  // 0..1 -> 32 tokens each
    const uint32_t half = lane >> 4u;
    const uint32_t r16  = lane & 15u;

    __shared__ uint2 smem_w[2][64][4];
    __shared__ uint2 smem_x[2][64][4];

    Float8 acc[2][2];
    acc[0][0] = wmma_zero_acc();
    acc[0][1] = wmma_zero_acc();
    acc[1][0] = wmma_zero_acc();
    acc[1][1] = wmma_zero_acc();

    const uint32_t w_r     = tid >> 1u; // 0..63
    const uint32_t w_seg   = tid & 1u;  // 0..1 (16 weights/thread)
    const uint32_t w_rt    = (blockIdx.x << 1u) + wave_uniform_u32(wid >> 1u);
    const bool     w_valid = (w_rt < n_row_tiles);
    const uint32_t w_rl    = w_r & 31u;

    const auto*    w_data = static_cast<const uint8_t*>(expert_ptrs[expert_id]);
    const uint8_t* w_base =
        w_valid ? (w_data + static_cast<size_t>(w_rt) * static_cast<size_t>(row_tile_stride_bytes)) : nullptr;
    const uint8_t* x_row_ptr =
        (w_r < m_cnt) ? (x_sorted_fp8 + static_cast<size_t>(m_start + w_r) * K_pad32) : nullptr;

    const uint32_t ws0 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 0u);
    const uint32_t ws1 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 1u);

    const uint32_t row0  = w_m * 32u + r16;
    const uint32_t row1  = row0 + 16u;
    const uint32_t wr_c0 = gfx12_fp8_swiz8(row0, half);
    const uint32_t wr_c1 = gfx12_fp8_swiz8(row0, 2u + half);

    // Prologue: subblock 0
    const uint8_t*             tp = w_base;
    typename Trait::TileHeader hdr{};
    {
        uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
        if (w_valid) {
            const auto raw_h = Codec::prefetch_hdr(tp, w_rl);
            hdr              = Codec::unpack_hdr(tp, w_rl, raw_h, w_scale);
            const auto raw_q = Codec::prefetch_16(tp, w_rl, w_seg);
            w_fp8            = Codec::decode_16_no_grid(tp, w_rl, raw_q, hdr, w_seg, w_scale);
        }
        smem_w[0][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
        smem_w[0][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);

        const uint4 xv = (x_row_ptr != nullptr)
                             ? *reinterpret_cast<const uint4*>(x_row_ptr + w_seg * 16u)
                             : make_uint4(0u, 0u, 0u, 0u);
        smem_x[0][w_r][ws0] = make_uint2(xv.x, xv.y);
        smem_x[0][w_r][ws1] = make_uint2(xv.z, xv.w);
    }
    lds_barrier();

    const uint32_t wave_t0 = wave_uniform_u32(w_n * 32u);
    const bool     act_n0  = (wave_t0 < m_cnt);
    const bool     act_n1  = (wave_t0 + 16u < m_cnt);

    auto run_step = [&]<uint32_t kCur, bool kAlwaysNext, bool kAlwaysSameKt>(uint32_t sb_cur) __attribute__((always_inline)) {
        constexpr uint32_t kNxt       = kCur ^ 1u;
        const uint32_t     nxt_sb_abs = sb_cur + 1u;
        const bool         has_next   = kAlwaysNext ? true : (nxt_sb_abs < total_sb);
        const uint32_t     n_sb       = nxt_sb_abs & 7u;
        const bool         new_kt     = kAlwaysSameKt ? false : (n_sb == 0u);

        typename Codec::RawHdr next_hdr{};
        typename Codec::Raw16  next_raw{};
        uint4                  next_xv = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (w_valid) {
                if constexpr (!kAlwaysSameKt) {
                    if (new_kt) {
                        tp       = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                        next_hdr = Codec::prefetch_hdr(tp, w_rl);
                    }
                }
                next_raw = Codec::prefetch_16(tp, w_rl, n_sb * 2u + w_seg);
            }
            if (x_row_ptr != nullptr) {
                next_xv = *reinterpret_cast<const uint4*>(
                    x_row_ptr + static_cast<size_t>(nxt_sb_abs) * 32u + w_seg * 16u);
            }
        }

        if (act_n0) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
                const uint2    a0u = smem_w[kCur][row0][wc];
                const uint2    a1u = smem_w[kCur][row1][wc];
                const Int32x2  a0  = {static_cast<int32_t>(a0u.x), static_cast<int32_t>(a0u.y)};
                const Int32x2  a1  = {static_cast<int32_t>(a1u.x), static_cast<int32_t>(a1u.y)};
                const uint2    b0u = smem_x[kCur][w_n * 32u + r16][wc];
                const Int32x2  b0  = {static_cast<int32_t>(b0u.x), static_cast<int32_t>(b0u.y)};
                acc[0][0] = wmma_f32_16x16x16_fp8_fp8(a0, b0, acc[0][0]);
                acc[1][0] = wmma_f32_16x16x16_fp8_fp8(a1, b0, acc[1][0]);
                if (act_n1) {
                    const uint2   b1u = smem_x[kCur][w_n * 32u + 16u + r16][wc];
                    const Int32x2 b1  = {static_cast<int32_t>(b1u.x), static_cast<int32_t>(b1u.y)};
                    acc[0][1] = wmma_f32_16x16x16_fp8_fp8(a0, b1, acc[0][1]);
                    acc[1][1] = wmma_f32_16x16x16_fp8_fp8(a1, b1, acc[1][1]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        if (has_next) {
            smem_x[kNxt][w_r][ws0] = make_uint2(next_xv.x, next_xv.y);
            smem_x[kNxt][w_r][ws1] = make_uint2(next_xv.z, next_xv.w);
            uint4 w_fp8            = make_uint4(0u, 0u, 0u, 0u);
            if (w_valid) {
                if constexpr (!kAlwaysSameKt) {
                    if (new_kt) {
                        hdr = Codec::unpack_hdr(tp, w_rl, next_hdr, w_scale);
                    }
                }
                w_fp8 = Codec::decode_16_no_grid(tp, w_rl, next_raw, hdr, n_sb * 2u + w_seg, w_scale);
            }
            smem_w[kNxt][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
            smem_w[kNxt][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
        }
        lds_barrier();
    };

    uint32_t sb_abs = 0u;
    for (; sb_abs + 1u < total_sb; sb_abs += 2u) {
        run_step.template operator()<0u, true, true>(sb_abs);
        run_step.template operator()<1u, false, false>(sb_abs + 1u);
    }
    if (sb_abs < total_sb) {
        run_step.template operator()<0u, false, true>(sb_abs);
    }

    // Epilogue: single rescale per output element across the full K dimension
    const uint32_t n_block = blockIdx.x << 6u;
    const uint32_t row_off = half << 3u;
    const uint32_t n0      = n_block + w_m * 32u + row_off;
    const uint32_t n1      = n0 + 16u;

    #pragma unroll
    for (uint32_t ni = 0u; ni < 2u; ++ni) {
        const uint32_t t_loc = w_n * 32u + ni * 16u + r16;
        if (t_loc < m_cnt) {
            const uint32_t m_g    = m_start + t_loc;
            const float    scale  = sx_sorted[m_g] * inv_ws;
            const size_t   y_base = static_cast<size_t>(m_g) * N;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                if (n0 + e < N) {
                    moe_store_elem<OutT, kRelu2>(y_sorted, y_base + n0 + e, acc[0][ni][e] * scale);
                }
                if (n1 + e < N) {
                    moe_store_elem<OutT, kRelu2>(y_sorted, y_base + n1 + e, acc[1][ni][e] * scale);
                }
            }
        }
    }
#else
    (void)expert_ptrs;
    (void)fp8_scales;
    (void)tile_count_dev;
    (void)tile_expert_id;
    (void)tile_m_start;
    (void)tile_m_count;
    (void)x_sorted_fp8;
    (void)sx_sorted;
    (void)y_sorted;
    (void)N;
    (void)K;
    (void)K_pad32;
    (void)n_row_tiles;
    (void)n_col_tiles;
    (void)row_tile_stride_bytes;
#endif
}

// ---------------------------------------------------------------------------
// Per-Trait MoE Launch Wrappers (Registered in QuantKernelOps via make_trait_ops)
// ---------------------------------------------------------------------------
template <typename Trait>
core::Status launch_trait_moe_up_relu2_f16(
    const runtime::HipStream& stream,
    const void* const* expert_ptrs_dev,
    const int32_t* topk_ids_dev,
    const detail::MoeGroupedSchedule& sched,
    const void* x_f16,
    void* inter_f16,
    uint32_t T,
    uint32_t top_k,
    uint32_t N_local,
    uint32_t K) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto*    x_ptr       = static_cast<const _Float16*>(x_f16);
    auto*          y_ptr       = static_cast<uint16_t*>(inter_f16);
    const uint32_t n_row_tiles = (N_local + kTileRows - 1u) / kTileRows;
    const uint32_t n_col_tiles = (K + kTileCols - 1u) / kTileCols;
    const uint32_t row_stride  = (sched.row_tile_stride_bytes > 0u)
                                     ? sched.row_tile_stride_bytes
                                     : (n_col_tiles * Trait::kTileBytes);

    if (T == 1u) {
        hipLaunchKernelGGL(
            (k_moe_decode_t1<Trait, true, uint16_t>),
            dim3(n_row_tiles, top_k),
            dim3(128u),
            0,
            stream.native_handle(),
            expert_ptrs_dev, topk_ids_dev, x_ptr, y_ptr, N_local, K, n_col_tiles, row_stride, false);
        return detail_launch::check_hip_launch("k_moe_decode_t1_up_relu2");
    }
    if (T <= 16u) {
        hipLaunchKernelGGL(
            (k_moe_grouped_decode_wmma<Trait, true, uint16_t>),
            dim3(n_row_tiles, sched.max_m_tiles),
            dim3(128u),
            0,
            stream.native_handle(),
            expert_ptrs_dev, sched.tile_count_dev, sched.tile_expert_id,
            sched.tile_m_start, sched.tile_m_count, sched.sorted_pair_idx,
            x_ptr, y_ptr, N_local, K, top_k, n_col_tiles, row_stride);
        return detail_launch::check_hip_launch("k_moe_grouped_decode_wmma_up_relu2");
    }
    if (sched.tile_bm == 128u) {
        const uint32_t grid_x = (N_local + 127u) / 128u;
        hipLaunchKernelGGL(
            (k_moe_grouped_prefill_fp16_128x128<Trait, true, uint16_t>),
            dim3(grid_x, sched.max_m_tiles),
            dim3(256u),
            0,
            stream.native_handle(),
            expert_ptrs_dev, sched.tile_count_dev, sched.tile_expert_id,
            sched.tile_m_start, sched.tile_m_count, sched.sorted_pair_idx,
            x_ptr, y_ptr, N_local, K, top_k, n_row_tiles, n_col_tiles, row_stride);
        return detail_launch::check_hip_launch("k_moe_grouped_prefill_fp16_128x128_up_relu2");
    }
    const uint32_t grid_x = (N_local + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_moe_grouped_prefill_fp16<Trait, true, uint16_t>),
        dim3(grid_x, sched.max_m_tiles),
        dim3(128u),
        0,
        stream.native_handle(),
        expert_ptrs_dev, sched.tile_count_dev, sched.tile_expert_id,
        sched.tile_m_start, sched.tile_m_count, sched.sorted_pair_idx,
        x_ptr, y_ptr, N_local, K, top_k, n_row_tiles, n_col_tiles, row_stride);
    return detail_launch::check_hip_launch("k_moe_grouped_prefill_fp16_up_relu2");
}

template <typename Trait>
core::Status launch_trait_moe_down_f32(
    const runtime::HipStream& stream,
    const void* const* expert_ptrs_dev,
    const int32_t* topk_ids_dev,
    const detail::MoeGroupedSchedule& sched,
    const void* inter_f16,
    float* down_f32,
    uint32_t T,
    uint32_t top_k,
    uint32_t N_out,
    uint32_t K_local) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto*    x_ptr       = static_cast<const _Float16*>(inter_f16);
    const uint32_t n_row_tiles = (N_out + kTileRows - 1u) / kTileRows;
    const uint32_t n_col_tiles = (K_local + kTileCols - 1u) / kTileCols;
    const uint32_t row_stride  = (sched.row_tile_stride_bytes > 0u)
                                     ? sched.row_tile_stride_bytes
                                     : (n_col_tiles * Trait::kTileBytes);

    if (T == 1u) {
        hipLaunchKernelGGL(
            (k_moe_decode_t1<Trait, false, float>),
            dim3(n_row_tiles, top_k),
            dim3(128u),
            0,
            stream.native_handle(),
            expert_ptrs_dev, topk_ids_dev, x_ptr, down_f32, N_out, K_local, n_col_tiles, row_stride, true);
        return detail_launch::check_hip_launch("k_moe_decode_t1_down");
    }
    if (T <= 16u) {
        hipLaunchKernelGGL(
            (k_moe_grouped_decode_wmma<Trait, false, float>),
            dim3(n_row_tiles, sched.max_m_tiles),
            dim3(128u),
            0,
            stream.native_handle(),
            expert_ptrs_dev, sched.tile_count_dev, sched.tile_expert_id,
            sched.tile_m_start, sched.tile_m_count, static_cast<const uint32_t*>(nullptr),
            x_ptr, down_f32, N_out, K_local, top_k, n_col_tiles, row_stride);
        return detail_launch::check_hip_launch("k_moe_grouped_decode_wmma_down");
    }
    if (sched.tile_bm == 128u) {
        const uint32_t grid_x = (N_out + 127u) / 128u;
        hipLaunchKernelGGL(
            (k_moe_grouped_prefill_fp16_128x128<Trait, false, float>),
            dim3(grid_x, sched.max_m_tiles),
            dim3(256u),
            0,
            stream.native_handle(),
            expert_ptrs_dev, sched.tile_count_dev, sched.tile_expert_id,
            sched.tile_m_start, sched.tile_m_count, static_cast<const uint32_t*>(nullptr),
            x_ptr, down_f32, N_out, K_local, top_k, n_row_tiles, n_col_tiles, row_stride);
        return detail_launch::check_hip_launch("k_moe_grouped_prefill_fp16_128x128_down");
    }
    const uint32_t grid_x = (N_out + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_moe_grouped_prefill_fp16<Trait, false, float>),
        dim3(grid_x, sched.max_m_tiles),
        dim3(128u),
        0,
        stream.native_handle(),
        expert_ptrs_dev, sched.tile_count_dev, sched.tile_expert_id,
        sched.tile_m_start, sched.tile_m_count, static_cast<const uint32_t*>(nullptr),
        x_ptr, down_f32, N_out, K_local, top_k, n_row_tiles, n_col_tiles, row_stride);
    return detail_launch::check_hip_launch("k_moe_grouped_prefill_fp16_down");
}

template <typename Trait>
core::Status launch_trait_moe_up_relu2_f16_gfx12_fp8(
    const runtime::HipStream& stream,
    const void* const* expert_ptrs_dev,
    const float* fp8_scales_dev,
    const detail::MoeGroupedSchedule& sched,
    const uint8_t* x_fp8,
    const float* sx_sorted,
    void* inter_f16,
    uint32_t N_local,
    uint32_t K,
    uint32_t K_pad32) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t n_row_tiles = (N_local + kTileRows - 1u) / kTileRows;
    const uint32_t n_col_tiles = (K + kTileCols - 1u) / kTileCols;
    const uint32_t row_stride  = (sched.row_tile_stride_bytes > 0u)
                                     ? sched.row_tile_stride_bytes
                                     : (n_col_tiles * Trait::kTileBytes);
    const uint32_t grid_x      = (N_local + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_moe_grouped_prefill_gfx12_fp8<Trait, true, uint16_t>),
        dim3(grid_x, sched.max_m_tiles),
        dim3(128u),
        0,
        stream.native_handle(),
        expert_ptrs_dev, fp8_scales_dev, sched.tile_count_dev, sched.tile_expert_id,
        sched.tile_m_start, sched.tile_m_count, x_fp8, sx_sorted,
        static_cast<uint16_t*>(inter_f16), N_local, K, K_pad32, n_row_tiles, n_col_tiles, row_stride);
    return detail_launch::check_hip_launch("k_moe_grouped_prefill_gfx12_fp8_up_relu2");
}

template <typename Trait>
core::Status launch_trait_moe_down_f32_gfx12_fp8(
    const runtime::HipStream& stream,
    const void* const* expert_ptrs_dev,
    const float* fp8_scales_dev,
    const detail::MoeGroupedSchedule& sched,
    const uint8_t* inter_fp8,
    const float* sx_inter,
    float* down_f32,
    uint32_t N_out,
    uint32_t K_local,
    uint32_t K_local_pad32) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t n_row_tiles = (N_out + kTileRows - 1u) / kTileRows;
    const uint32_t n_col_tiles = (K_local + kTileCols - 1u) / kTileCols;
    const uint32_t row_stride  = (sched.row_tile_stride_bytes > 0u)
                                     ? sched.row_tile_stride_bytes
                                     : (n_col_tiles * Trait::kTileBytes);
    const uint32_t grid_x      = (N_out + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_moe_grouped_prefill_gfx12_fp8<Trait, false, float>),
        dim3(grid_x, sched.max_m_tiles),
        dim3(128u),
        0,
        stream.native_handle(),
        expert_ptrs_dev, fp8_scales_dev, sched.tile_count_dev, sched.tile_expert_id,
        sched.tile_m_start, sched.tile_m_count, inter_fp8, sx_inter,
        down_f32, N_out, K_local, K_local_pad32, n_row_tiles, n_col_tiles, row_stride);
    return detail_launch::check_hip_launch("k_moe_grouped_prefill_gfx12_fp8_down");
}

} // namespace valinor::engine::kernels::device
