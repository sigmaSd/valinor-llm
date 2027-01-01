#pragma once

#include "kernels/wmma_adapter.cuh"
#include "quant_registry.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace valinor::engine::kernels::device {

// SFINAE trait detector for specialized RDNA 4 (gfx12) native OCP FP8 pipelined weight codecs
// (Q4_K, Q8_0, MXFP4, FP8). All other active Tier-A quants use the universal zero-spill
// Gfx12Fp8Codec<Trait> fallback below so every quant unlocks 2x-rate RDNA 4 FP8 WMMA prefill!
template <typename Trait, typename = void>
struct has_gfx12_fp8 : std::false_type {};

template <typename Trait>
struct has_gfx12_fp8<Trait, std::void_t<decltype(Trait::kSupportsGfx12Fp8)>>
    : std::bool_constant<Trait::kSupportsGfx12Fp8> {};

template <typename Trait>
inline constexpr bool has_gfx12_fp8_v = has_gfx12_fp8<Trait>::value;

struct Gfx12Fp8EmptyRaw {};

template <typename Trait, typename = void>
struct has_gfx12_fp8_grid_prefetch : std::false_type {};

template <typename Trait>
struct has_gfx12_fp8_grid_prefetch<Trait, std::void_t<typename Trait::Grid16Fp8>>
    : std::true_type {};

template <typename Trait>
inline constexpr bool has_gfx12_fp8_grid_prefetch_v = has_gfx12_fp8_grid_prefetch<Trait>::value;

template <typename Trait, bool kHasGrid = has_gfx12_fp8_grid_prefetch_v<Trait>>
struct TraitGrid16Fp8OrEmpty {
    using type = Gfx12Fp8EmptyRaw;
};

template <typename Trait>
struct TraitGrid16Fp8OrEmpty<Trait, true> {
    using type = typename Trait::Grid16Fp8;
};

template <typename Trait, typename = void>
struct has_gfx12_fp8_unpack_hdr_ptr : std::false_type {};

template <typename Trait>
struct has_gfx12_fp8_unpack_hdr_ptr<
    Trait,
    std::void_t<decltype(Trait::unpack_hdr_fp8_ptr(
        static_cast<const uint8_t*>(nullptr), 0u, std::declval<typename Trait::RawHdrFp8>(), 1.0f))>>
    : std::true_type {};

template <typename Trait>
inline constexpr bool has_gfx12_fp8_unpack_hdr_ptr_v = has_gfx12_fp8_unpack_hdr_ptr<Trait>::value;

template <typename Trait, bool kNative = has_gfx12_fp8_v<Trait>>
struct Gfx12Fp8Codec;

template <typename Trait>
struct Gfx12Fp8Codec<Trait, true> {
    static constexpr bool kHasGridPrefetch = has_gfx12_fp8_grid_prefetch_v<Trait>;
    using RawHdr = typename Trait::RawHdrFp8;
    using Raw16  = typename Trait::Raw16Fp8;
    using Grid16 = typename TraitGrid16Fp8OrEmpty<Trait>::type;

    __device__ static __forceinline__ RawHdr prefetch_hdr(const uint8_t* __restrict__ tp, uint32_t rl) {
        return Trait::prefetch_raw_hdr_fp8(tp, rl);
    }
    __device__ static __forceinline__ typename Trait::TileHeader unpack_hdr(
        const uint8_t* __restrict__ tp,
        uint32_t rl,
        const RawHdr& raw_h,
        float w_scale) {
        if constexpr (has_gfx12_fp8_unpack_hdr_ptr_v<Trait>) {
            return Trait::unpack_hdr_fp8_ptr(tp, rl, raw_h, w_scale);
        } else {
            (void)tp; (void)rl;
            return Trait::unpack_hdr_fp8(raw_h, w_scale);
        }
    }
    __device__ static __forceinline__ Raw16 prefetch_16(
        const uint8_t* __restrict__ tp,
        uint32_t rl,
        uint32_t chunk16) {
        return Trait::prefetch_raw_16_fp8(tp, rl, chunk16);
    }
    __device__ static __forceinline__ Grid16 prefetch_grid_16(
        const Raw16& raw_q,
        const typename Trait::TileHeader& hdr,
        uint32_t chunk16) {
        if constexpr (kHasGridPrefetch) {
            return Trait::prefetch_grid_16_fp8(raw_q, hdr, chunk16);
        } else {
            (void)raw_q; (void)hdr; (void)chunk16;
            return {};
        }
    }
    __device__ static __forceinline__ uint4 decode_16(
        const uint8_t* __restrict__ /*tp*/,
        uint32_t /*rl*/,
        const Raw16& raw_q,
        const Grid16& grid_q,
        const typename Trait::TileHeader& hdr,
        uint32_t chunk16,
        float w_scale) {
        if constexpr (kHasGridPrefetch) {
            return Trait::decode_raw_16_fp8_with_grid(raw_q, grid_q, hdr, chunk16, w_scale);
        } else {
            (void)grid_q;
            return Trait::decode_raw_16_fp8(raw_q, hdr, chunk16, w_scale);
        }
    }
    __device__ static __forceinline__ uint4 decode_16_no_grid(
        const uint8_t* __restrict__ /*tp*/,
        uint32_t /*rl*/,
        const Raw16& raw_q,
        const typename Trait::TileHeader& hdr,
        uint32_t chunk16,
        float w_scale) {
        return Trait::decode_raw_16_fp8(raw_q, hdr, chunk16, w_scale);
    }
};

// Universal zero-spill RDNA 4 OCP FP8 E4M3FN codec for all remaining active Tier-A quants:
// keeps 0 extra VGPRs live across the 16-WMMA loop and converts 16 decoded FP32 weights
// directly via 8 hardware v_cvt_pk_fp8_f32 instructions!
template <typename Trait>
struct Gfx12Fp8Codec<Trait, false> {
    static constexpr bool kHasGridPrefetch = false;
    using RawHdr = Gfx12Fp8EmptyRaw;
    using Raw16  = Gfx12Fp8EmptyRaw;
    using Grid16 = Gfx12Fp8EmptyRaw;

    __device__ static __forceinline__ RawHdr prefetch_hdr(const uint8_t* __restrict__ /*tp*/, uint32_t /*rl*/) {
        return {};
    }
    __device__ static __forceinline__ typename Trait::TileHeader unpack_hdr(
        const uint8_t* __restrict__ tp,
        uint32_t rl,
        const RawHdr& /*raw_h*/,
        float /*w_scale*/) {
        return Trait::load_header(tp, rl);
    }
    __device__ static __forceinline__ Raw16 prefetch_16(
        const uint8_t* __restrict__ /*tp*/,
        uint32_t /*rl*/,
        uint32_t /*chunk16*/) {
        return {};
    }
    __device__ static __forceinline__ Grid16 prefetch_grid_16(
        const Raw16& /*raw_q*/,
        const typename Trait::TileHeader& /*hdr*/,
        uint32_t /*chunk16*/) {
        return {};
    }
    __device__ static __forceinline__ uint4 decode_16(
        const uint8_t* __restrict__ tp,
        uint32_t rl,
        const Raw16& /*raw_q*/,
        const Grid16& /*grid_q*/,
        const typename Trait::TileHeader& hdr,
        uint32_t chunk16,
        float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        float wf[16];
        Trait::decode_16_f32(tp, hdr, rl, chunk16, wf);
        uint32_t p0 = cvt_pk_fp8_f32_gfx12<false>(wf[0]  * w_scale, wf[1]  * w_scale, 0u);
        p0          = cvt_pk_fp8_f32_gfx12<true >(wf[2]  * w_scale, wf[3]  * w_scale, p0);
        uint32_t p1 = cvt_pk_fp8_f32_gfx12<false>(wf[4]  * w_scale, wf[5]  * w_scale, 0u);
        p1          = cvt_pk_fp8_f32_gfx12<true >(wf[6]  * w_scale, wf[7]  * w_scale, p1);
        uint32_t p2 = cvt_pk_fp8_f32_gfx12<false>(wf[8]  * w_scale, wf[9]  * w_scale, 0u);
        p2          = cvt_pk_fp8_f32_gfx12<true >(wf[10] * w_scale, wf[11] * w_scale, p2);
        uint32_t p3 = cvt_pk_fp8_f32_gfx12<false>(wf[12] * w_scale, wf[13] * w_scale, 0u);
        p3          = cvt_pk_fp8_f32_gfx12<true >(wf[14] * w_scale, wf[15] * w_scale, p3);
        return make_uint4(p0, p1, p2, p3);
#else
        (void)tp; (void)rl; (void)hdr; (void)chunk16; (void)w_scale;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
    __device__ static __forceinline__ uint4 decode_16_no_grid(
        const uint8_t* __restrict__ tp,
        uint32_t rl,
        const Raw16& raw_q,
        const typename Trait::TileHeader& hdr,
        uint32_t chunk16,
        float w_scale) {
        return decode_16(tp, rl, raw_q, Grid16{}, hdr, chunk16, w_scale);
    }
};

// Bank-conflict-free XOR swizzle on 8-byte (uint2) chunks inside a 32-byte LDS row:
//   4 consecutive rows span all 32 LDS banks; XORing chunk8 with ((row >> 2) & 3)
//   maps all 16 lanes in each half-wave to 16 distinct bank pairs (0-way bank conflicts).
__device__ __forceinline__ uint32_t gfx12_fp8_swiz8(uint32_t row, uint32_t c8) {
    return c8 ^ ((row >> 2u) & 3u);
}

__device__ __forceinline__ uint32_t wave_uniform_u32(uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
#else
    return v;
#endif
}

// ---------------------------------------------------------------------------
// 1. Single-Matrix RDNA 4 Native OCP FP8 WMMA Prefill GEMM (128x128x32 DB)
//    - 256 threads (4x2 waves, wave tile = 32 M x 64 N -> 64 acc VGPRs)
//    - 16 KiB XOR-swizzled double-buffered LDS + lds_barrier() + 2D L2 swizzle
//    - Software-pipelined global prefetch overlapped with v_wmma_f32_16x16x16_fp8_fp8
//    - Supports both FP32 and FP16 output, accumulate=true/false, and partial N/T tails
// ---------------------------------------------------------------------------
template <typename Trait, bool kOutF16, bool kAccumulate, bool kTiledAct = false>
__launch_bounds__(256, 2)
__global__ void k_gemm_prefill_gfx12_fp8_128x128(
    const uint8_t* __restrict__ W_planar,
    const uint8_t* __restrict__ x_fp8,
    const float*   __restrict__ sx_tok,
    void*          __restrict__ Y_out,
    uint32_t T,
    uint32_t N,
    uint32_t K,
    uint32_t padded_rows,
    float w_scale,
    float inv_w_scale,
    bool silu_gate_mul = false) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    using Codec = Gfx12Fp8Codec<Trait>;
    // WP 1D.3: Physical tile-size-driven 2D L2/MALL CTA swizzle (zero QuantId branching):
    //   - Large 16 KiB weight tiles (16 bpw) prioritize weight lockstep reuse across pid_n
    //     (kGroupM = 1) so concurrent WGs hit 4 MiB L2 instead of thrashing the 64 MiB MALL.
    //   - <= 8 KiB weight tiles (FP8 & compressed quants) use kGroupM = 8 for x_fp8 + W balance.
    constexpr uint32_t kGroupM = (Trait::kTileBytes >= 16384u) ? 1u : 8u;
    const uint32_t grid_m = (N + 127u) >> 7u;
    const uint32_t grid_n = (T + 127u) >> 7u;
    const uint32_t linear_bid       = blockIdx.y * grid_m + blockIdx.x;
    const uint32_t num_pid_in_group = kGroupM * grid_n;
    const uint32_t group_id         = linear_bid / num_pid_in_group;
    const uint32_t first_pid_m      = group_id * kGroupM;
    const uint32_t group_size_m     = (first_pid_m + kGroupM <= grid_m) ? kGroupM : (grid_m - first_pid_m);
    const uint32_t rem              = linear_bid - group_id * num_pid_in_group;
    const uint32_t pid_m            = first_pid_m + (rem % group_size_m);
    const uint32_t pid_n            = rem / group_size_m;

    const uint32_t n_block = pid_m << 7u;
    const uint32_t t_block = pid_n << 7u;
    const uint32_t k_tiles = (K + 255u) >> 8u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t w_m  = wid >> 1u; // 0..3 -> 32 rows each
    const uint32_t w_n  = wid & 1u;  // 0..1 -> 64 tokens each
    const uint32_t half = lane >> 4u;
    const uint32_t r16  = lane & 15u;

    __shared__ uint2 smem_w[2][128][4];
    __shared__ uint2 smem_x[2][128][4];

    Float8 acc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = wmma_zero_acc();
        }
    }

    const uint32_t w_r       = tid >> 1u; // 0..127
    const uint32_t w_seg     = tid & 1u;  // 0..1 (16 weights/thread)
    const uint32_t w_row_abs = n_block + w_r;
    // w_r spans 16 aligned rows per wave and padded_rows is a multiple of 32 -> wave-uniform!
    const uint32_t w_rt      = (pid_m << 2u) + wave_uniform_u32(wid >> 1u);
    const bool     w_valid   = ((w_rt << 5u) < padded_rows);
    const uint32_t w_rl      = w_row_abs & 31u;
    const uint8_t* w_base    = w_valid
                                   ? (W_planar + static_cast<size_t>(w_rt) * k_tiles * Trait::kTileBytes)
                                   : nullptr;

    const uint32_t total_sb   = K >> 5u;
    const uint32_t t_g_load   = t_block + w_r;
    const uint8_t* x_row_ptr  = nullptr;
    const uint8_t* x_blk_base = nullptr;
    if constexpr (kTiledAct) {
        x_blk_base = x_fp8 + static_cast<size_t>(pid_n) * total_sb * 4096ull;
        (void)t_g_load;
    } else {
        x_row_ptr = (t_g_load < T) ? (x_fp8 + static_cast<size_t>(t_g_load) * K) : nullptr;
    }

    const uint32_t ws0 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 0u);
    const uint32_t ws1 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 1u);

    const uint32_t row0  = w_m * 32u + r16;
    const uint32_t row1  = row0 + 16u;
    const uint32_t wr_c0 = gfx12_fp8_swiz8(row0, half);
    const uint32_t wr_c1 = gfx12_fp8_swiz8(row0, 2u + half);

    // Prologue: step 0
    const uint8_t* tp = w_base;
    typename Trait::TileHeader hdr{};
    {
        uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
        if (w_valid) {
            const auto raw_h  = Codec::prefetch_hdr(tp, w_rl);
            hdr               = Codec::unpack_hdr(tp, w_rl, raw_h, w_scale);
            const auto raw_q  = Codec::prefetch_16(tp, w_rl, w_seg);
            w_fp8             = Codec::decode_16_no_grid(tp, w_rl, raw_q, hdr, w_seg, w_scale);
        }
        smem_w[0][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
        smem_w[0][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);

        uint4 xv;
        if constexpr (kTiledAct) {
            xv = reinterpret_cast<const uint4*>(x_blk_base)[tid];
        } else {
            xv = (x_row_ptr != nullptr)
                     ? *reinterpret_cast<const uint4*>(x_row_ptr + w_seg * 16u)
                     : make_uint4(0u, 0u, 0u, 0u);
        }
        smem_x[0][w_r][ws0] = make_uint2(xv.x, xv.y);
        smem_x[0][w_r][ws1] = make_uint2(xv.z, xv.w);
    }
    lds_barrier();

    const bool     full_wg  = (t_block + 128u <= T) && (n_block + 128u <= padded_rows);
    const uint32_t wave_t0  = wave_uniform_u32(t_block + w_n * 64u);
    const bool     act_n0   = (wave_t0 < T);
    const bool     act_n1   = (wave_t0 + 16u < T);
    const bool     act_n2   = (wave_t0 + 32u < T);
    const bool     act_n3   = (wave_t0 + 48u < T);

    auto run_step = [&]<uint32_t kCur, bool kAlwaysNext, bool kAlwaysSameKt, bool kFullWg>(uint32_t sb_cur) __attribute__((always_inline)) {
        constexpr uint32_t kNxt   = kCur ^ 1u;
        const uint32_t nxt_sb_abs = sb_cur + 1u;
        const bool     has_next   = kAlwaysNext ? true : (nxt_sb_abs < total_sb);
        const uint32_t n_sb       = nxt_sb_abs & 7u;
        const bool     new_kt     = kAlwaysSameKt ? false : (n_sb == 0u);

        // 1. Issue global prefetches for next K-step BEFORE WMMA
        typename Codec::RawHdr next_hdr{};
        typename Codec::Raw16  next_raw{};
        uint4 next_xv = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (kFullWg || w_valid) {
                if constexpr (!kAlwaysSameKt) {
                    if (new_kt) {
                        tp       = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                        next_hdr = Codec::prefetch_hdr(tp, w_rl);
                    }
                }
                next_raw = Codec::prefetch_16(tp, w_rl, n_sb * 2u + w_seg);
            }
            if constexpr (kTiledAct) {
                const uint8_t* x_tile = x_blk_base + static_cast<size_t>(nxt_sb_abs) * 4096ull;
                next_xv = reinterpret_cast<const uint4*>(x_tile)[tid];
            } else if constexpr (kFullWg) {
                next_xv = *reinterpret_cast<const uint4*>(x_row_ptr + nxt_sb_abs * 32u + w_seg * 16u);
            } else if (x_row_ptr != nullptr) {
                next_xv = *reinterpret_cast<const uint4*>(x_row_ptr + nxt_sb_abs * 32u + w_seg * 16u);
            }
        }

        // 2. Execute 2 K-steps (up to 16 FP8 WMMAs/wave) on current LDS buffer.
        //    kFullWg == true eliminates all inner accumulator PHI nodes & register copies!
        //    CAT3-R3-HIGH-1: Keep 128x128 GEMM free of mid-WMMA prefetch_grid_16 so k=1 WMMAs
        //    never stall on s_wait_loadcnt(next_raw) while next_xv is still live!
        if constexpr (kFullWg) {
            // Stream B fragments 2-at-a-time with sched_barrier between k=0 and k=1 so VGPR count
            // stays <= 128 -> unlocks 3 WGs/CU (192 WGs/wave on RX 9070 XT, fitting all 144 WGs of
            // 50/50 mixed-quant QKVG in 1 single wave with 0% tail waste!).
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
                const uint2    a0u = smem_w[kCur][row0][wc];
                const uint2    a1u = smem_w[kCur][row1][wc];
                const Int32x2  a0  = {static_cast<int32_t>(a0u.x), static_cast<int32_t>(a0u.y)};
                const Int32x2  a1  = {static_cast<int32_t>(a1u.x), static_cast<int32_t>(a1u.y)};
                const uint2    b0u = smem_x[kCur][w_n * 64u +  0u + r16][wc];
                const uint2    b1u = smem_x[kCur][w_n * 64u + 16u + r16][wc];
                const Int32x2  b0  = {static_cast<int32_t>(b0u.x), static_cast<int32_t>(b0u.y)};
                const Int32x2  b1  = {static_cast<int32_t>(b1u.x), static_cast<int32_t>(b1u.y)};
                acc[0][0] = wmma_f32_16x16x16_fp8_fp8(a0, b0, acc[0][0]);
                acc[1][0] = wmma_f32_16x16x16_fp8_fp8(a1, b0, acc[1][0]);
                acc[0][1] = wmma_f32_16x16x16_fp8_fp8(a0, b1, acc[0][1]);
                acc[1][1] = wmma_f32_16x16x16_fp8_fp8(a1, b1, acc[1][1]);
                __builtin_amdgcn_sched_barrier(0);
                const uint2    b2u = smem_x[kCur][w_n * 64u + 32u + r16][wc];
                const uint2    b3u = smem_x[kCur][w_n * 64u + 48u + r16][wc];
                const Int32x2  b2  = {static_cast<int32_t>(b2u.x), static_cast<int32_t>(b2u.y)};
                const Int32x2  b3  = {static_cast<int32_t>(b3u.x), static_cast<int32_t>(b3u.y)};
                acc[0][2] = wmma_f32_16x16x16_fp8_fp8(a0, b2, acc[0][2]);
                acc[1][2] = wmma_f32_16x16x16_fp8_fp8(a1, b2, acc[1][2]);
                acc[0][3] = wmma_f32_16x16x16_fp8_fp8(a0, b3, acc[0][3]);
                acc[1][3] = wmma_f32_16x16x16_fp8_fp8(a1, b3, acc[1][3]);
                __builtin_amdgcn_sched_barrier(0);
            }
        } else if (act_n0) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
                const uint2    a0u = smem_w[kCur][row0][wc];
                const uint2    a1u = smem_w[kCur][row1][wc];
                const Int32x2  a0  = {static_cast<int32_t>(a0u.x), static_cast<int32_t>(a0u.y)};
                const Int32x2  a1  = {static_cast<int32_t>(a1u.x), static_cast<int32_t>(a1u.y)};
                const uint2   b0u = smem_x[kCur][w_n * 64u + r16][wc];
                const Int32x2 b0  = {static_cast<int32_t>(b0u.x), static_cast<int32_t>(b0u.y)};
                acc[0][0] = wmma_f32_16x16x16_fp8_fp8(a0, b0, acc[0][0]);
                acc[1][0] = wmma_f32_16x16x16_fp8_fp8(a1, b0, acc[1][0]);
                if (act_n1) {
                    const uint2   b1u = smem_x[kCur][w_n * 64u + 16u + r16][wc];
                    const Int32x2 b1  = {static_cast<int32_t>(b1u.x), static_cast<int32_t>(b1u.y)};
                    acc[0][1] = wmma_f32_16x16x16_fp8_fp8(a0, b1, acc[0][1]);
                    acc[1][1] = wmma_f32_16x16x16_fp8_fp8(a1, b1, acc[1][1]);
                }
                if (act_n2) {
                    const uint2   b2u = smem_x[kCur][w_n * 64u + 32u + r16][wc];
                    const Int32x2 b2  = {static_cast<int32_t>(b2u.x), static_cast<int32_t>(b2u.y)};
                    acc[0][2] = wmma_f32_16x16x16_fp8_fp8(a0, b2, acc[0][2]);
                    acc[1][2] = wmma_f32_16x16x16_fp8_fp8(a1, b2, acc[1][2]);
                }
                if (act_n3) {
                    const uint2   b3u = smem_x[kCur][w_n * 64u + 48u + r16][wc];
                    const Int32x2 b3  = {static_cast<int32_t>(b3u.x), static_cast<int32_t>(b3u.y)};
                    acc[0][3] = wmma_f32_16x16x16_fp8_fp8(a0, b3, acc[0][3]);
                    acc[1][3] = wmma_f32_16x16x16_fp8_fp8(a1, b3, acc[1][3]);
                }
            }
        }

        // 3. Store prefetched X first (frees next_xv 4 VGPRs before decode_16!), then decode weights to FP8
        if (has_next) {
            smem_x[kNxt][w_r][ws0] = make_uint2(next_xv.x, next_xv.y);
            smem_x[kNxt][w_r][ws1] = make_uint2(next_xv.z, next_xv.w);
            uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
            if (kFullWg || w_valid) {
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

    if (full_wg) {
        for (uint32_t sb_abs = 0u; sb_abs < total_sb; sb_abs += 2u) {
            run_step.template operator()<0u, true, true, true>(sb_abs);
            run_step.template operator()<1u, false, false, true>(sb_abs + 1u);
        }
    } else {
        for (uint32_t sb_abs = 0u; sb_abs < total_sb; sb_abs += 2u) {
            run_step.template operator()<0u, true, true, false>(sb_abs);
            run_step.template operator()<1u, false, false, false>(sb_abs + 1u);
        }
    }

    // Epilogue: single rescale per output element across the entire K dimension (128-bit vectorized stores)
    const uint32_t row_off = half << 3u;
    const uint32_t n0      = n_block + w_m * 32u + row_off;
    const uint32_t n1      = n0 + 16u;
    const bool     vec16_f16 = ((N & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(Y_out) & 15u) == 0u);
    const bool     vec16_f32 = ((N & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(Y_out) & 15u) == 0u);

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t t_g = t_block + w_n * 64u + ni * 16u + r16;
        if (t_g < T) {
            const float scale = sx_tok[t_g] * inv_w_scale;
            const size_t y_base = static_cast<size_t>(t_g) * N;
            if constexpr (kOutF16) {
                auto* y16 = static_cast<uint16_t*>(Y_out);
                if (!kAccumulate && vec16_f16 && (n1 + 8u <= N)) {
                    if (silu_gate_mul) {
                        auto store_silu_f16x8 = [&](uint32_t col, const Float8& a) __attribute__((always_inline)) {
                            const uint4 g_raw = *reinterpret_cast<const uint4*>(y16 + y_base + col);
                            uint16_t g16[8];
                            __builtin_memcpy(g16, &g_raw, 16u);
                            uint16_t o16[8];
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                o16[e] = f32_to_u16_f16(silu_fast_f32(u16_f16_to_f32(g16[e])) * (a[e] * scale));
                            }
                            uint4 v{};
                            __builtin_memcpy(&v, o16, 16u);
                            *reinterpret_cast<uint4*>(y16 + y_base + col) = v;
                        };
                        store_silu_f16x8(n0, acc[0][ni]);
                        store_silu_f16x8(n1, acc[1][ni]);
                    } else {
                        auto store_f16x8 = [&](uint32_t col, const Float8& a) __attribute__((always_inline)) {
                            const uint32_t w0 = static_cast<uint32_t>(f32_to_u16_f16(a[0] * scale)) |
                                                (static_cast<uint32_t>(f32_to_u16_f16(a[1] * scale)) << 16u);
                            const uint32_t w1 = static_cast<uint32_t>(f32_to_u16_f16(a[2] * scale)) |
                                                (static_cast<uint32_t>(f32_to_u16_f16(a[3] * scale)) << 16u);
                            const uint32_t w2 = static_cast<uint32_t>(f32_to_u16_f16(a[4] * scale)) |
                                                (static_cast<uint32_t>(f32_to_u16_f16(a[5] * scale)) << 16u);
                            const uint32_t w3 = static_cast<uint32_t>(f32_to_u16_f16(a[6] * scale)) |
                                                (static_cast<uint32_t>(f32_to_u16_f16(a[7] * scale)) << 16u);
                            *reinterpret_cast<uint4*>(y16 + y_base + col) = make_uint4(w0, w1, w2, w3);
                        };
                        store_f16x8(n0, acc[0][ni]);
                        store_f16x8(n1, acc[1][ni]);
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (n0 + e < N) {
                            float v = acc[0][ni][e] * scale;
                            if constexpr (kAccumulate) {
                                v += u16_f16_to_f32(y16[y_base + n0 + e]);
                            } else if (silu_gate_mul) {
                                v = silu_fast_f32(u16_f16_to_f32(y16[y_base + n0 + e])) * v;
                            }
                            y16[y_base + n0 + e] = f32_to_u16_f16(v);
                        }
                        if (n1 + e < N) {
                            float v = acc[1][ni][e] * scale;
                            if constexpr (kAccumulate) {
                                v += u16_f16_to_f32(y16[y_base + n1 + e]);
                            } else if (silu_gate_mul) {
                                v = silu_fast_f32(u16_f16_to_f32(y16[y_base + n1 + e])) * v;
                            }
                            y16[y_base + n1 + e] = f32_to_u16_f16(v);
                        }
                    }
                }
            } else {
                (void)silu_gate_mul;
                auto* y32 = static_cast<float*>(Y_out);
                if (!kAccumulate && vec16_f32 && (n1 + 8u <= N)) {
                    auto store_f32x8 = [&](uint32_t col, const Float8& a) __attribute__((always_inline)) {
                        *reinterpret_cast<float4*>(y32 + y_base + col) =
                            make_float4(a[0] * scale, a[1] * scale, a[2] * scale, a[3] * scale);
                        *reinterpret_cast<float4*>(y32 + y_base + col + 4u) =
                            make_float4(a[4] * scale, a[5] * scale, a[6] * scale, a[7] * scale);
                    };
                    store_f32x8(n0, acc[0][ni]);
                    store_f32x8(n1, acc[1][ni]);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (n0 + e < N) {
                            const float v = acc[0][ni][e] * scale;
                            if constexpr (kAccumulate) {
                                y32[y_base + n0 + e] += v;
                            } else {
                                y32[y_base + n0 + e] = v;
                            }
                        }
                        if (n1 + e < N) {
                            const float v = acc[1][ni][e] * scale;
                            if constexpr (kAccumulate) {
                                y32[y_base + n1 + e] += v;
                            } else {
                                y32[y_base + n1 + e] = v;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)W_planar; (void)x_fp8; (void)sx_tok; (void)Y_out;
    (void)T; (void)N; (void)K; (void)padded_rows; (void)w_scale; (void)inv_w_scale; (void)silu_gate_mul;
#endif
}

// ---------------------------------------------------------------------------
// 2. Fused SwiGLU RDNA 4 Native OCP FP8 WMMA Prefill Kernel (64x128x32 DB)
//    - BM=64 channels x BN=128 tokens -> 128x weight reuse & 4x X-fragment reuse
//    - 256 threads (2 M-waves x 4 N-waves, wave = 32x32, acc_g[2][2] + acc_u[2][2] = 64 VGPRs)
//    - Threads 0..127 load W_gate, threads 128..255 load W_up (0 warp divergence, 1 hdr/thread)
//    - 16 KiB XOR-swizzled double-buffered LDS + lds_barrier() + 2D L2 swizzle
//    - Computes silu_f32(gate) * up directly in registers -> 0 intermediate DRAM traffic!
// ---------------------------------------------------------------------------
template <typename Trait, bool kTiledAct = false>
__launch_bounds__(256, 2)
__global__ void k_swiglu_prefill_gfx12_fp8_64x128(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const uint8_t* __restrict__ x_fp8,
    const float*   __restrict__ sx_tok,
    uint16_t*      __restrict__ Y_f16,
    uint32_t T,
    uint32_t N,
    uint32_t K,
    uint32_t padded_rows,
    float wg_scale,
    float inv_wg_scale,
    float wu_scale,
    float inv_wu_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    using Codec = Gfx12Fp8Codec<Trait>;
    constexpr uint32_t kGroupM = (Trait::kTileBytes >= 16384u) ? 1u : 8u;
    const uint32_t grid_m = (N + 63u) >> 6u;
    const uint32_t grid_n = (T + 127u) >> 7u;
    const uint32_t linear_bid       = blockIdx.y * grid_m + blockIdx.x;
    const uint32_t num_pid_in_group = kGroupM * grid_n;
    const uint32_t group_id         = linear_bid / num_pid_in_group;
    const uint32_t first_pid_m      = group_id * kGroupM;
    const uint32_t group_size_m     = (first_pid_m + kGroupM <= grid_m) ? kGroupM : (grid_m - first_pid_m);
    const uint32_t rem              = linear_bid - group_id * num_pid_in_group;
    const uint32_t pid_m            = first_pid_m + (rem % group_size_m);
    const uint32_t pid_n            = rem / group_size_m;

    const uint32_t n_block = pid_m << 6u;
    const uint32_t t_block = pid_n << 7u;
    const uint32_t k_tiles = (K + 255u) >> 8u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t w_m  = wid >> 2u; // 0..1 -> 32 rows each
    const uint32_t w_n  = wid & 3u;  // 0..3 -> 32 tokens each
    const uint32_t half = lane >> 4u;
    const uint32_t r16  = lane & 15u;

    __shared__ uint2 smem_wg[2][64][4];
    __shared__ uint2 smem_wu[2][64][4];
    __shared__ uint2 smem_x[2][128][4];

    Float8 acc_g[2][2];
    Float8 acc_u[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc_g[mi][ni] = wmma_zero_acc();
            acc_u[mi][ni] = wmma_zero_acc();
        }
    }

    const bool     is_up     = (wave_uniform_u32(wid) >= 4u);
    const uint32_t w_tid     = tid & 127u;
    const uint32_t w_r       = w_tid >> 1u; // 0..63
    const uint32_t w_seg     = w_tid & 1u;  // 0..1
    const uint32_t w_row_abs = n_block + w_r;
    const uint32_t w_rt      = (pid_m << 1u) + wave_uniform_u32((wid & 3u) >> 1u);
    const bool     w_valid   = ((w_rt << 5u) < padded_rows);
    const uint32_t w_rl      = w_row_abs & 31u;
    const uint8_t* w_src     = is_up ? W_up : W_gate;
    const float    w_scale   = is_up ? wu_scale : wg_scale;
    const uint8_t* w_base    = w_valid
                                   ? (w_src + static_cast<size_t>(w_rt) * k_tiles * Trait::kTileBytes)
                                   : nullptr;

    const uint32_t ws0 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 0u);
    const uint32_t ws1 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 1u);

    const uint32_t total_sb   = K >> 5u;
    const uint32_t x_r        = tid >> 1u; // 0..127
    const uint32_t x_seg      = tid & 1u;  // 0..1
    const uint32_t xs0        = gfx12_fp8_swiz8(x_r, x_seg * 2u + 0u);
    const uint32_t xs1        = gfx12_fp8_swiz8(x_r, x_seg * 2u + 1u);
    const uint32_t t_g_load   = t_block + x_r;
    const uint8_t* x_row_ptr  = nullptr;
    const uint8_t* x_blk_base = nullptr;
    if constexpr (kTiledAct) {
        x_blk_base = x_fp8 + static_cast<size_t>(pid_n) * total_sb * 4096ull;
        (void)t_g_load;
    } else {
        x_row_ptr = (t_g_load < T) ? (x_fp8 + static_cast<size_t>(t_g_load) * K) : nullptr;
    }

    const uint32_t row0  = w_m * 32u + r16;
    const uint32_t row1  = row0 + 16u;
    const uint32_t tok0  = w_n * 32u + r16;
    const uint32_t tok1  = tok0 + 16u;
    const uint32_t wr_c0 = gfx12_fp8_swiz8(row0, half);
    const uint32_t wr_c1 = gfx12_fp8_swiz8(row0, 2u + half);

    // Prologue: step 0
    const uint8_t* tp = w_base;
    typename Trait::TileHeader hdr{};
    {
        uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
        if (w_valid) {
            const auto raw_h  = Codec::prefetch_hdr(tp, w_rl);
            hdr               = Codec::unpack_hdr(tp, w_rl, raw_h, w_scale);
            const auto raw_q  = Codec::prefetch_16(tp, w_rl, w_seg);
            const auto grid_q = Codec::prefetch_grid_16(raw_q, hdr, w_seg);
            w_fp8             = Codec::decode_16(tp, w_rl, raw_q, grid_q, hdr, w_seg, w_scale);
        }
        if (is_up) {
            smem_wu[0][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
            smem_wu[0][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
        } else {
            smem_wg[0][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
            smem_wg[0][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
        }
        uint4 xv;
        if constexpr (kTiledAct) {
            xv = reinterpret_cast<const uint4*>(x_blk_base)[tid];
        } else {
            xv = (x_row_ptr != nullptr)
                     ? *reinterpret_cast<const uint4*>(x_row_ptr + x_seg * 16u)
                     : make_uint4(0u, 0u, 0u, 0u);
        }
        smem_x[0][x_r][xs0] = make_uint2(xv.x, xv.y);
        smem_x[0][x_r][xs1] = make_uint2(xv.z, xv.w);
    }
    lds_barrier();

    const bool     full_wg  = (t_block + 128u <= T) && (n_block + 64u <= padded_rows);
    const uint32_t wave_t0  = wave_uniform_u32(t_block + w_n * 32u);
    const bool     act_t0   = (wave_t0 < T);
    const bool     act_t1   = (wave_t0 + 16u < T);

    auto run_step = [&]<uint32_t kCur, bool kAlwaysNext, bool kAlwaysSameKt, bool kFullWg>(uint32_t sb_cur) __attribute__((always_inline)) {
        constexpr uint32_t kNxt   = kCur ^ 1u;
        const uint32_t nxt_sb_abs = sb_cur + 1u;
        const bool     has_next   = kAlwaysNext ? true : (nxt_sb_abs < total_sb);
        const uint32_t n_sb       = nxt_sb_abs & 7u;
        const bool     new_kt     = kAlwaysSameKt ? false : (n_sb == 0u);

        typename Codec::RawHdr next_hdr{};
        typename Codec::Raw16  next_raw{};
        uint4 next_xv = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (kFullWg || w_valid) {
                if constexpr (!kAlwaysSameKt) {
                    if (new_kt) {
                        tp       = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                        next_hdr = Codec::prefetch_hdr(tp, w_rl);
                    }
                }
                next_raw = Codec::prefetch_16(tp, w_rl, n_sb * 2u + w_seg);
            }
            if constexpr (kTiledAct) {
                const uint8_t* x_tile = x_blk_base + static_cast<size_t>(nxt_sb_abs) * 4096ull;
                next_xv = reinterpret_cast<const uint4*>(x_tile)[tid];
            } else if constexpr (kFullWg) {
                next_xv = *reinterpret_cast<const uint4*>(x_row_ptr + nxt_sb_abs * 32u + x_seg * 16u);
            } else if (x_row_ptr != nullptr) {
                next_xv = *reinterpret_cast<const uint4*>(x_row_ptr + nxt_sb_abs * 32u + x_seg * 16u);
            }
        }

        // Execute 2 K-steps (up to 16 FP8 WMMAs/wave: 8 gate + 8 up).
        // kFullWg == true eliminates all inner accumulator PHI nodes & register copies!
        // CAT3-R2-HIGH-1: Between k=0 and k=1 WMMAs, issue dependent __constant__ codebook gathers!
        typename Codec::Grid16 next_grid{};
        if constexpr (kFullWg) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
                const uint2    g0u = smem_wg[kCur][row0][wc];
                const uint2    g1u = smem_wg[kCur][row1][wc];
                const uint2    u0u = smem_wu[kCur][row0][wc];
                const uint2    u1u = smem_wu[kCur][row1][wc];
                const uint2    b0u = smem_x[kCur][tok0][wc];
                const Int32x2  ag0 = {static_cast<int32_t>(g0u.x), static_cast<int32_t>(g0u.y)};
                const Int32x2  ag1 = {static_cast<int32_t>(g1u.x), static_cast<int32_t>(g1u.y)};
                const Int32x2  au0 = {static_cast<int32_t>(u0u.x), static_cast<int32_t>(u0u.y)};
                const Int32x2  au1 = {static_cast<int32_t>(u1u.x), static_cast<int32_t>(u1u.y)};
                const Int32x2  b0  = {static_cast<int32_t>(b0u.x), static_cast<int32_t>(b0u.y)};
                acc_g[0][0] = wmma_f32_16x16x16_fp8_fp8(ag0, b0, acc_g[0][0]);
                acc_g[1][0] = wmma_f32_16x16x16_fp8_fp8(ag1, b0, acc_g[1][0]);
                acc_u[0][0] = wmma_f32_16x16x16_fp8_fp8(au0, b0, acc_u[0][0]);
                acc_u[1][0] = wmma_f32_16x16x16_fp8_fp8(au1, b0, acc_u[1][0]);
                __builtin_amdgcn_sched_barrier(0);
                const uint2    b1u = smem_x[kCur][tok1][wc];
                const Int32x2  b1  = {static_cast<int32_t>(b1u.x), static_cast<int32_t>(b1u.y)};
                acc_g[0][1] = wmma_f32_16x16x16_fp8_fp8(ag0, b1, acc_g[0][1]);
                acc_g[1][1] = wmma_f32_16x16x16_fp8_fp8(ag1, b1, acc_g[1][1]);
                acc_u[0][1] = wmma_f32_16x16x16_fp8_fp8(au0, b1, acc_u[0][1]);
                acc_u[1][1] = wmma_f32_16x16x16_fp8_fp8(au1, b1, acc_u[1][1]);
                if (k == 0 && has_next) {
                    // Store next_xv early into smem_x[kNxt] before grid prefetch / k=1 WMMAs
                    // to free 4 VGPRs and keep codebook SwiGLU kernels <= 128 VGPRs (2 WGs/WGP!).
                    smem_x[kNxt][x_r][xs0] = make_uint2(next_xv.x, next_xv.y);
                    smem_x[kNxt][x_r][xs1] = make_uint2(next_xv.z, next_xv.w);
                    if constexpr (Codec::kHasGridPrefetch) {
                        if constexpr (!kAlwaysSameKt) {
                            if (new_kt) {
                                hdr = Codec::unpack_hdr(tp, w_rl, next_hdr, w_scale);
                            }
                        }
                        next_grid = Codec::prefetch_grid_16(next_raw, hdr, n_sb * 2u + w_seg);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        } else if (act_t0) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
                const uint2    g0u = smem_wg[kCur][row0][wc];
                const uint2    g1u = smem_wg[kCur][row1][wc];
                const uint2    u0u = smem_wu[kCur][row0][wc];
                const uint2    u1u = smem_wu[kCur][row1][wc];
                const uint2    b0u = smem_x[kCur][tok0][wc];
                const Int32x2  ag0 = {static_cast<int32_t>(g0u.x), static_cast<int32_t>(g0u.y)};
                const Int32x2  ag1 = {static_cast<int32_t>(g1u.x), static_cast<int32_t>(g1u.y)};
                const Int32x2  au0 = {static_cast<int32_t>(u0u.x), static_cast<int32_t>(u0u.y)};
                const Int32x2  au1 = {static_cast<int32_t>(u1u.x), static_cast<int32_t>(u1u.y)};
                const Int32x2  b0  = {static_cast<int32_t>(b0u.x), static_cast<int32_t>(b0u.y)};
                acc_g[0][0] = wmma_f32_16x16x16_fp8_fp8(ag0, b0, acc_g[0][0]);
                acc_g[1][0] = wmma_f32_16x16x16_fp8_fp8(ag1, b0, acc_g[1][0]);
                acc_u[0][0] = wmma_f32_16x16x16_fp8_fp8(au0, b0, acc_u[0][0]);
                acc_u[1][0] = wmma_f32_16x16x16_fp8_fp8(au1, b0, acc_u[1][0]);
                if (act_t1) {
                    const uint2   b1u = smem_x[kCur][tok1][wc];
                    const Int32x2 b1  = {static_cast<int32_t>(b1u.x), static_cast<int32_t>(b1u.y)};
                    acc_g[0][1] = wmma_f32_16x16x16_fp8_fp8(ag0, b1, acc_g[0][1]);
                    acc_g[1][1] = wmma_f32_16x16x16_fp8_fp8(ag1, b1, acc_g[1][1]);
                    acc_u[0][1] = wmma_f32_16x16x16_fp8_fp8(au0, b1, acc_u[0][1]);
                    acc_u[1][1] = wmma_f32_16x16x16_fp8_fp8(au1, b1, acc_u[1][1]);
                }
                if (k == 0 && has_next) {
                    smem_x[kNxt][x_r][xs0] = make_uint2(next_xv.x, next_xv.y);
                    smem_x[kNxt][x_r][xs1] = make_uint2(next_xv.z, next_xv.w);
                    if constexpr (Codec::kHasGridPrefetch) {
                        if (w_valid) {
                            if constexpr (!kAlwaysSameKt) {
                                if (new_kt) {
                                    hdr = Codec::unpack_hdr(tp, w_rl, next_hdr, w_scale);
                                }
                            }
                            next_grid = Codec::prefetch_grid_16(next_raw, hdr, n_sb * 2u + w_seg);
                        }
                    }
                }
            }
        } else {
            if (has_next) {
                smem_x[kNxt][x_r][xs0] = make_uint2(next_xv.x, next_xv.y);
                smem_x[kNxt][x_r][xs1] = make_uint2(next_xv.z, next_xv.w);
                if constexpr (Codec::kHasGridPrefetch) {
                    if (w_valid) {
                        if constexpr (!kAlwaysSameKt) {
                            if (new_kt) {
                                hdr = Codec::unpack_hdr(tp, w_rl, next_hdr, w_scale);
                            }
                        }
                        next_grid = Codec::prefetch_grid_16(next_raw, hdr, n_sb * 2u + w_seg);
                    }
                }
            }
        }

        if (has_next) {
            uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
            if (kFullWg || w_valid) {
                if constexpr (!Codec::kHasGridPrefetch && !kAlwaysSameKt) {
                    if (new_kt) {
                        hdr = Codec::unpack_hdr(tp, w_rl, next_hdr, w_scale);
                    }
                }
                w_fp8 = Codec::decode_16(tp, w_rl, next_raw, next_grid, hdr, n_sb * 2u + w_seg, w_scale);
            }
            if (is_up) {
                smem_wu[kNxt][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
                smem_wu[kNxt][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
            } else {
                smem_wg[kNxt][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
                smem_wg[kNxt][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);
            }
        }

        lds_barrier();
    };

    if (full_wg) {
        for (uint32_t sb_abs = 0u; sb_abs < total_sb; sb_abs += 2u) {
            run_step.template operator()<0u, true, true, true>(sb_abs);
            run_step.template operator()<1u, false, false, true>(sb_abs + 1u);
        }
    } else {
        for (uint32_t sb_abs = 0u; sb_abs < total_sb; sb_abs += 2u) {
            run_step.template operator()<0u, true, true, false>(sb_abs);
            run_step.template operator()<1u, false, false, false>(sb_abs + 1u);
        }
    }

    // Epilogue: fused SiLU(gate) * up -> FP16 (128-bit vectorized stores)
    const uint32_t row_off   = half << 3u;
    const uint32_t n0        = n_block + w_m * 32u + row_off;
    const uint32_t n1        = n0 + 16u;
    const bool     vec16_f16 = ((N & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(Y_f16) & 15u) == 0u);

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t t_g = t_block + w_n * 32u + ni * 16u + r16;
        if (t_g < T) {
            const float sx = sx_tok[t_g];
            const float sg = sx * inv_wg_scale;
            const float su = sx * inv_wu_scale;
            const size_t y_base = static_cast<size_t>(t_g) * N;
            if (vec16_f16 && (n1 + 8u <= N)) {
                auto store_sw8 = [&](uint32_t col, const Float8& ag, const Float8& au) __attribute__((always_inline)) {
                    uint16_t h[8];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = f32_to_u16_f16(silu_f32(ag[e] * sg) * (au[e] * su));
                    }
                    uint4 v{};
                    __builtin_memcpy(&v, h, 16u);
                    *reinterpret_cast<uint4*>(Y_f16 + y_base + col) = v;
                };
                store_sw8(n0, acc_g[0][ni], acc_u[0][ni]);
                store_sw8(n1, acc_g[1][ni], acc_u[1][ni]);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (n0 + e < N) {
                        const float g = acc_g[0][ni][e] * sg;
                        const float u = acc_u[0][ni][e] * su;
                        Y_f16[y_base + n0 + e] = f32_to_u16_f16(silu_f32(g) * u);
                    }
                    if (n1 + e < N) {
                        const float g = acc_g[1][ni][e] * sg;
                        const float u = acc_u[1][ni][e] * su;
                        Y_f16[y_base + n1 + e] = f32_to_u16_f16(silu_f32(g) * u);
                    }
                }
            }
        }
    }
#else
    (void)W_gate; (void)W_up; (void)x_fp8; (void)sx_tok; (void)Y_f16;
    (void)T; (void)N; (void)K; (void)padded_rows;
    (void)wg_scale; (void)inv_wg_scale; (void)wu_scale; (void)inv_wu_scale;
#endif
}

// ---------------------------------------------------------------------------
// 3. Fused Q+K+V(+Gate) RDNA 4 Native OCP FP8 WMMA Prefill Kernel (128x128x32 DB)
//    - Single launch sharing one x_fp8 + sx_tok quantize pass across up to 4 matrices
//    - Uses identical 128x128 double-buffered XOR-swizzled FP8 engine
// ---------------------------------------------------------------------------
template <typename Trait, bool kTiledAct = false>
__launch_bounds__(256, 2)
__global__ void k_qkvg_prefill_gfx12_fp8_128x128(
    detail::QkvgLaunchPack pack,
    const uint8_t* __restrict__ x_fp8,
    const float*   __restrict__ sx_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
    using Codec = Gfx12Fp8Codec<Trait>;
    const uint32_t grid_m = pack.total_pref128_tiles;
    const uint32_t grid_n = (pack.T + 127u) >> 7u;
    uint32_t linear_bid = blockIdx.y * grid_m + blockIdx.x;
    uint32_t split_mode = 0u; // 0 = full-K -> Y_f16, 1 = [0, mid_kt) -> straggler_buf, 2 = [mid_kt, k_tiles) -> Y_f16
    uint32_t strag_idx  = 0u;
    if (pack.fp8_straggler_buf != nullptr) {
        const uint32_t bid     = blockIdx.x;
        const uint32_t n_total = grid_m * grid_n;
        if (bid >= pack.fp8_split_base_tile) {
            if (bid < n_total) {
                split_mode = 1u;
                strag_idx  = bid - pack.fp8_split_base_tile;
                linear_bid = bid;
            } else {
                split_mode = 2u;
                strag_idx  = bid - n_total;
                linear_bid = pack.fp8_split_base_tile + strag_idx;
            }
        }
    }
    split_mode = wave_uniform_u32(split_mode);
    strag_idx  = wave_uniform_u32(strag_idx);
    linear_bid = wave_uniform_u32(linear_bid);
    constexpr uint32_t kGroupM = 8u; // Must match k_qkvg_fp8_straggler_add_f16!
    const uint32_t num_pid_in_group = kGroupM * grid_n;
    const uint32_t group_id         = linear_bid / num_pid_in_group;
    const uint32_t first_pid_m      = group_id * kGroupM;
    const uint32_t group_size_m     = (first_pid_m + kGroupM <= grid_m) ? kGroupM : (grid_m - first_pid_m);
    const uint32_t rem              = linear_bid - group_id * num_pid_in_group;
    const uint32_t pid_m            = first_pid_m + (rem % group_size_m);
    const uint32_t pid_n            = rem / group_size_m;

    uint32_t mat_id = 0u;
    for (uint32_t m = 1u; m < pack.n_mats; ++m) {
        if (pid_m >= pack.mats[m].tile128_offset) {
            mat_id = m;
        }
    }
    const auto& mat           = pack.mats[mat_id];
    const uint32_t local_blk  = pid_m - mat.tile128_offset;
    const uint32_t n_block    = local_blk << 7u;
    const uint32_t t_block    = pid_n << 7u;
    const uint32_t T          = pack.T;
    const uint32_t N          = mat.rows;
    const uint32_t K          = pack.K;
    const uint32_t k_tiles    = pack.n_col_tiles;
    const uint32_t padded_row = mat.row_tiles * kTileRows;
    const auto*    W_planar   = static_cast<const uint8_t*>(mat.data);
    auto*          Y_f16      = static_cast<uint16_t*>(mat.y_out);
    const float    w_scale    = (Trait::kQuantId == QuantId::FP8 || mat.fp8_w_scale <= 0.0f) ? 1.0f : mat.fp8_w_scale;
    const float    inv_w_s    = 1.0f / w_scale;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t w_m  = wid >> 1u;
    const uint32_t w_n  = wid & 1u;
    const uint32_t half = lane >> 4u;
    const uint32_t r16  = lane & 15u;

    __shared__ uint2 smem_w[2][128][4];
    __shared__ uint2 smem_x[2][128][4];

    Float8 acc[2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = wmma_zero_acc();
        }
    }

    const uint32_t w_r       = tid >> 1u;
    const uint32_t w_seg     = tid & 1u;
    const uint32_t w_row_abs = n_block + w_r;
    const uint32_t w_rt      = (local_blk << 2u) + wave_uniform_u32(wid >> 1u);
    const bool     w_valid   = ((w_rt << 5u) < padded_row);
    const uint32_t w_rl      = w_row_abs & 31u;
    const uint8_t* w_base    = w_valid
                                   ? (W_planar + static_cast<size_t>(w_rt) * k_tiles * Trait::kTileBytes)
                                   : nullptr;

    const uint32_t total_sb   = K >> 5u;
    const uint32_t t_g_load   = t_block + w_r;
    const uint8_t* x_row_ptr  = nullptr;
    const uint8_t* x_blk_base = nullptr;
    if constexpr (kTiledAct) {
        x_blk_base = x_fp8 + static_cast<size_t>(pid_n) * total_sb * 4096ull;
        (void)t_g_load;
    } else {
        x_row_ptr = (t_g_load < T) ? (x_fp8 + static_cast<size_t>(t_g_load) * K) : nullptr;
    }

    const uint32_t ws0 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 0u);
    const uint32_t ws1 = gfx12_fp8_swiz8(w_r, w_seg * 2u + 1u);

    const uint32_t row0  = w_m * 32u + r16;
    const uint32_t row1  = row0 + 16u;
    const uint32_t wr_c0 = gfx12_fp8_swiz8(row0, half);
    const uint32_t wr_c1 = gfx12_fp8_swiz8(row0, 2u + half);

    const uint32_t mid_kt   = wave_uniform_u32(k_tiles >> 1u);
    const uint32_t kt_start = wave_uniform_u32((split_mode == 2u) ? mid_kt : 0u);
    const uint32_t sb_start = wave_uniform_u32(kt_start << 3u);
    const uint32_t sb_end   = wave_uniform_u32((split_mode == 1u) ? (mid_kt << 3u) : total_sb);

    const uint8_t* tp = w_valid
                            ? (w_base + static_cast<size_t>(kt_start) * Trait::kTileBytes)
                            : nullptr;
    typename Trait::TileHeader hdr{};
    {
        uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
        if (w_valid) {
            const auto raw_h  = Codec::prefetch_hdr(tp, w_rl);
            hdr               = Codec::unpack_hdr(tp, w_rl, raw_h, w_scale);
            const auto raw_q  = Codec::prefetch_16(tp, w_rl, w_seg);
            w_fp8             = Codec::decode_16_no_grid(tp, w_rl, raw_q, hdr, w_seg, w_scale);
        }
        smem_w[0][w_r][ws0] = make_uint2(w_fp8.x, w_fp8.y);
        smem_w[0][w_r][ws1] = make_uint2(w_fp8.z, w_fp8.w);

        uint4 xv;
        if constexpr (kTiledAct) {
            const uint8_t* x_tile0 = x_blk_base + static_cast<size_t>(sb_start) * 4096ull;
            xv = reinterpret_cast<const uint4*>(x_tile0)[tid];
        } else {
            xv = (x_row_ptr != nullptr)
                     ? *reinterpret_cast<const uint4*>(x_row_ptr + sb_start * 32u + w_seg * 16u)
                     : make_uint4(0u, 0u, 0u, 0u);
        }
        smem_x[0][w_r][ws0] = make_uint2(xv.x, xv.y);
        smem_x[0][w_r][ws1] = make_uint2(xv.z, xv.w);
    }
    lds_barrier();

    const bool     full_wg  = (t_block + 128u <= T) && (n_block + 128u <= padded_row);
    const uint32_t wave_t0  = wave_uniform_u32(t_block + w_n * 64u);
    const bool     act_n0   = (wave_t0 < T);
    const bool     act_n1   = (wave_t0 + 16u < T);
    const bool     act_n2   = (wave_t0 + 32u < T);
    const bool     act_n3   = (wave_t0 + 48u < T);

    auto run_step = [&]<uint32_t kCur, bool kAlwaysNext, bool kAlwaysSameKt, bool kFullWg>(uint32_t sb_cur) __attribute__((always_inline)) {
        constexpr uint32_t kNxt   = kCur ^ 1u;
        const uint32_t nxt_sb_abs = sb_cur + 1u;
        const bool     has_next   = kAlwaysNext ? true : (nxt_sb_abs < sb_end);
        const uint32_t n_sb       = nxt_sb_abs & 7u;
        const bool     new_kt     = kAlwaysSameKt ? false : (n_sb == 0u);

        typename Codec::RawHdr next_hdr{};
        typename Codec::Raw16  next_raw{};
        uint4 next_xv = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            if (kFullWg || w_valid) {
                if constexpr (!kAlwaysSameKt) {
                    if (new_kt) {
                        tp       = w_base + static_cast<size_t>(nxt_sb_abs >> 3u) * Trait::kTileBytes;
                        next_hdr = Codec::prefetch_hdr(tp, w_rl);
                    }
                }
                next_raw = Codec::prefetch_16(tp, w_rl, n_sb * 2u + w_seg);
            }
            if constexpr (kTiledAct) {
                const uint8_t* x_tile = x_blk_base + static_cast<size_t>(nxt_sb_abs) * 4096ull;
                next_xv = reinterpret_cast<const uint4*>(x_tile)[tid];
            } else if constexpr (kFullWg) {
                next_xv = *reinterpret_cast<const uint4*>(x_row_ptr + nxt_sb_abs * 32u + w_seg * 16u);
            } else if (x_row_ptr != nullptr) {
                next_xv = *reinterpret_cast<const uint4*>(x_row_ptr + nxt_sb_abs * 32u + w_seg * 16u);
            }
        }

        // CAT3-R3-HIGH-1: Keep 128x128 QKVG free of mid-WMMA prefetch_grid_16 so k=1 WMMAs
        // never stall on s_wait_loadcnt(next_raw) while next_xv is still live!
        if constexpr (kFullWg) {
            // Stream B fragments 2-at-a-time with sched_barrier between k=0 and k=1 so VGPR count
            // stays <= 128 -> unlocks 3 WGs/CU (192 WGs/wave on RX 9070 XT, fitting all 144 WGs of
            // 50/50 mixed-quant QKVG in 1 single wave with 0% tail waste!).
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
                const uint2    a0u = smem_w[kCur][row0][wc];
                const uint2    a1u = smem_w[kCur][row1][wc];
                const Int32x2  a0  = {static_cast<int32_t>(a0u.x), static_cast<int32_t>(a0u.y)};
                const Int32x2  a1  = {static_cast<int32_t>(a1u.x), static_cast<int32_t>(a1u.y)};
                const uint2    b0u = smem_x[kCur][w_n * 64u +  0u + r16][wc];
                const uint2    b1u = smem_x[kCur][w_n * 64u + 16u + r16][wc];
                const Int32x2  b0  = {static_cast<int32_t>(b0u.x), static_cast<int32_t>(b0u.y)};
                const Int32x2  b1  = {static_cast<int32_t>(b1u.x), static_cast<int32_t>(b1u.y)};
                acc[0][0] = wmma_f32_16x16x16_fp8_fp8(a0, b0, acc[0][0]);
                acc[1][0] = wmma_f32_16x16x16_fp8_fp8(a1, b0, acc[1][0]);
                acc[0][1] = wmma_f32_16x16x16_fp8_fp8(a0, b1, acc[0][1]);
                acc[1][1] = wmma_f32_16x16x16_fp8_fp8(a1, b1, acc[1][1]);
                __builtin_amdgcn_sched_barrier(0);
                const uint2    b2u = smem_x[kCur][w_n * 64u + 32u + r16][wc];
                const uint2    b3u = smem_x[kCur][w_n * 64u + 48u + r16][wc];
                const Int32x2  b2  = {static_cast<int32_t>(b2u.x), static_cast<int32_t>(b2u.y)};
                const Int32x2  b3  = {static_cast<int32_t>(b3u.x), static_cast<int32_t>(b3u.y)};
                acc[0][2] = wmma_f32_16x16x16_fp8_fp8(a0, b2, acc[0][2]);
                acc[1][2] = wmma_f32_16x16x16_fp8_fp8(a1, b2, acc[1][2]);
                acc[0][3] = wmma_f32_16x16x16_fp8_fp8(a0, b3, acc[0][3]);
                acc[1][3] = wmma_f32_16x16x16_fp8_fp8(a1, b3, acc[1][3]);
                __builtin_amdgcn_sched_barrier(0);
            }
        } else if (act_n0) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t wc  = (k == 0) ? wr_c0 : wr_c1;
                const uint2    a0u = smem_w[kCur][row0][wc];
                const uint2    a1u = smem_w[kCur][row1][wc];
                const Int32x2  a0  = {static_cast<int32_t>(a0u.x), static_cast<int32_t>(a0u.y)};
                const Int32x2  a1  = {static_cast<int32_t>(a1u.x), static_cast<int32_t>(a1u.y)};
                const uint2   b0u = smem_x[kCur][w_n * 64u + r16][wc];
                const Int32x2 b0  = {static_cast<int32_t>(b0u.x), static_cast<int32_t>(b0u.y)};
                acc[0][0] = wmma_f32_16x16x16_fp8_fp8(a0, b0, acc[0][0]);
                acc[1][0] = wmma_f32_16x16x16_fp8_fp8(a1, b0, acc[1][0]);
                if (act_n1) {
                    const uint2   b1u = smem_x[kCur][w_n * 64u + 16u + r16][wc];
                    const Int32x2 b1  = {static_cast<int32_t>(b1u.x), static_cast<int32_t>(b1u.y)};
                    acc[0][1] = wmma_f32_16x16x16_fp8_fp8(a0, b1, acc[0][1]);
                    acc[1][1] = wmma_f32_16x16x16_fp8_fp8(a1, b1, acc[1][1]);
                }
                if (act_n2) {
                    const uint2   b2u = smem_x[kCur][w_n * 64u + 32u + r16][wc];
                    const Int32x2 b2  = {static_cast<int32_t>(b2u.x), static_cast<int32_t>(b2u.y)};
                    acc[0][2] = wmma_f32_16x16x16_fp8_fp8(a0, b2, acc[0][2]);
                    acc[1][2] = wmma_f32_16x16x16_fp8_fp8(a1, b2, acc[1][2]);
                }
                if (act_n3) {
                    const uint2   b3u = smem_x[kCur][w_n * 64u + 48u + r16][wc];
                    const Int32x2 b3  = {static_cast<int32_t>(b3u.x), static_cast<int32_t>(b3u.y)};
                    acc[0][3] = wmma_f32_16x16x16_fp8_fp8(a0, b3, acc[0][3]);
                    acc[1][3] = wmma_f32_16x16x16_fp8_fp8(a1, b3, acc[1][3]);
                }
            }
        }

        if (has_next) {
            smem_x[kNxt][w_r][ws0] = make_uint2(next_xv.x, next_xv.y);
            smem_x[kNxt][w_r][ws1] = make_uint2(next_xv.z, next_xv.w);
            uint4 w_fp8 = make_uint4(0u, 0u, 0u, 0u);
            if (kFullWg || w_valid) {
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

    if (full_wg) {
        for (uint32_t sb_abs = sb_start; sb_abs < sb_end; sb_abs += 2u) {
            run_step.template operator()<0u, true, true, true>(sb_abs);
            run_step.template operator()<1u, false, false, true>(sb_abs + 1u);
        }
    } else {
        for (uint32_t sb_abs = sb_start; sb_abs < sb_end; sb_abs += 2u) {
            run_step.template operator()<0u, true, true, false>(sb_abs);
            run_step.template operator()<1u, false, false, false>(sb_abs + 1u);
        }
    }

    const uint32_t row_off   = half << 3u;
    const uint32_t n0_local  = w_m * 32u + row_off;
    const uint32_t n1_local  = n0_local + 16u;
    const uint32_t n0        = n_block + n0_local;
    const uint32_t n1        = n0 + 16u;
    const bool     vec16_f16 = ((N & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(Y_f16) & 15u) == 0u);

    if (split_mode == 1u) {
        uint16_t* dst_strag = pack.fp8_straggler_buf + static_cast<size_t>(strag_idx) * 16384u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t t_local = w_n * 64u + ni * 16u + r16;
            const uint32_t t_g     = t_block + t_local;
            if (t_g < T) {
                const float  scale  = sx_tok[t_g] * inv_w_s;
                const size_t s_base = static_cast<size_t>(t_local) * 128u;
                auto store_s8 = [&](uint32_t col, const Float8& a) __attribute__((always_inline)) {
                    const uint32_t w0 = static_cast<uint32_t>(f32_to_u16_f16(a[0] * scale)) |
                                        (static_cast<uint32_t>(f32_to_u16_f16(a[1] * scale)) << 16u);
                    const uint32_t w1 = static_cast<uint32_t>(f32_to_u16_f16(a[2] * scale)) |
                                        (static_cast<uint32_t>(f32_to_u16_f16(a[3] * scale)) << 16u);
                    const uint32_t w2 = static_cast<uint32_t>(f32_to_u16_f16(a[4] * scale)) |
                                        (static_cast<uint32_t>(f32_to_u16_f16(a[5] * scale)) << 16u);
                    const uint32_t w3 = static_cast<uint32_t>(f32_to_u16_f16(a[6] * scale)) |
                                        (static_cast<uint32_t>(f32_to_u16_f16(a[7] * scale)) << 16u);
                    *reinterpret_cast<uint4*>(dst_strag + s_base + col) = make_uint4(w0, w1, w2, w3);
                };
                store_s8(n0_local, acc[0][ni]);
                store_s8(n1_local, acc[1][ni]);
            }
        }
    } else {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t t_g = t_block + w_n * 64u + ni * 16u + r16;
            if (t_g < T) {
                const float scale = sx_tok[t_g] * inv_w_s;
                const size_t y_base = static_cast<size_t>(t_g) * N;
                if (vec16_f16 && (n1 + 8u <= N)) {
                    auto store_f16x8 = [&](uint32_t col, const Float8& a) __attribute__((always_inline)) {
                        const uint32_t w0 = static_cast<uint32_t>(f32_to_u16_f16(a[0] * scale)) |
                                            (static_cast<uint32_t>(f32_to_u16_f16(a[1] * scale)) << 16u);
                        const uint32_t w1 = static_cast<uint32_t>(f32_to_u16_f16(a[2] * scale)) |
                                            (static_cast<uint32_t>(f32_to_u16_f16(a[3] * scale)) << 16u);
                        const uint32_t w2 = static_cast<uint32_t>(f32_to_u16_f16(a[4] * scale)) |
                                            (static_cast<uint32_t>(f32_to_u16_f16(a[5] * scale)) << 16u);
                        const uint32_t w3 = static_cast<uint32_t>(f32_to_u16_f16(a[6] * scale)) |
                                            (static_cast<uint32_t>(f32_to_u16_f16(a[7] * scale)) << 16u);
                        *reinterpret_cast<uint4*>(Y_f16 + y_base + col) = make_uint4(w0, w1, w2, w3);
                    };
                    store_f16x8(n0, acc[0][ni]);
                    store_f16x8(n1, acc[1][ni]);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (n0 + e < N) {
                            Y_f16[y_base + n0 + e] = f32_to_u16_f16(acc[0][ni][e] * scale);
                        }
                        if (n1 + e < N) {
                            Y_f16[y_base + n1 + e] = f32_to_u16_f16(acc[1][ni][e] * scale);
                        }
                    }
                }
            }
        }
    }
#else
    (void)pack; (void)x_fp8; (void)sx_tok;
#endif
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Host-side launchers registered into QuantKernelOps for has_gfx12_fp8_v<Trait>
// ---------------------------------------------------------------------------
template <typename Trait>
inline core::Status launch_gemm_f32_gfx12_fp8_impl(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const uint8_t* x_fp8,
    const float* sx_tok,
    float* y_f32,
    uint32_t T,
    bool accumulate) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const float w_scale = (Trait::kQuantId == QuantId::FP8 || W.fp8_w_scale <= 0.0f) ? 1.0f : W.fp8_w_scale;
    const float inv_ws  = 1.0f / w_scale;
    const dim3  grid((W.rows + 127u) / 128u, (T + 127u) / 128u);
    const dim3  block(256u);
    const bool  tiled   = is_gfx12_tiled_act_enabled() && ((W.cols & 255u) == 0u);
    if (tiled) {
        if (accumulate) {
            hipLaunchKernelGGL(
                (k_gemm_prefill_gfx12_fp8_128x128<Trait, false, true, true>),
                grid, block, 0, stream.native_handle(),
                static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, static_cast<void*>(y_f32),
                T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws, false);
        } else {
            hipLaunchKernelGGL(
                (k_gemm_prefill_gfx12_fp8_128x128<Trait, false, false, true>),
                grid, block, 0, stream.native_handle(),
                static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, static_cast<void*>(y_f32),
                T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws, false);
        }
    } else if (accumulate) {
        hipLaunchKernelGGL(
            (k_gemm_prefill_gfx12_fp8_128x128<Trait, false, true, false>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, static_cast<void*>(y_f32),
            T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws, false);
    } else {
        hipLaunchKernelGGL(
            (k_gemm_prefill_gfx12_fp8_128x128<Trait, false, false, false>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, static_cast<void*>(y_f32),
            T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws, false);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_gemm_prefill_gfx12_fp8_128x128(f32)", stream.device_id());
    }
    return core::Status::Ok();
}

template <typename Trait>
inline core::Status launch_gemm_f16_gfx12_fp8_impl(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const uint8_t* x_fp8,
    const float* sx_tok,
    void* y_f16,
    uint32_t T,
    bool accumulate,
    bool silu_gate_mul) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const float w_scale = (Trait::kQuantId == QuantId::FP8 || W.fp8_w_scale <= 0.0f) ? 1.0f : W.fp8_w_scale;
    const float inv_ws  = 1.0f / w_scale;
    const dim3  grid((W.rows + 127u) / 128u, (T + 127u) / 128u);
    const dim3  block(256u);
    const bool  tiled   = is_gfx12_tiled_act_enabled() && ((W.cols & 255u) == 0u);
    if (tiled) {
        if (accumulate) {
            hipLaunchKernelGGL(
                (k_gemm_prefill_gfx12_fp8_128x128<Trait, true, true, true>),
                grid, block, 0, stream.native_handle(),
                static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, y_f16,
                T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws, false);
        } else {
            hipLaunchKernelGGL(
                (k_gemm_prefill_gfx12_fp8_128x128<Trait, true, false, true>),
                grid, block, 0, stream.native_handle(),
                static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, y_f16,
                T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws, silu_gate_mul);
        }
    } else if (accumulate) {
        hipLaunchKernelGGL(
            (k_gemm_prefill_gfx12_fp8_128x128<Trait, true, true, false>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, y_f16,
            T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws, false);
    } else {
        hipLaunchKernelGGL(
            (k_gemm_prefill_gfx12_fp8_128x128<Trait, true, false, false>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W.data), x_fp8, sx_tok, y_f16,
            T, W.rows, W.cols, W.padded_rows, w_scale, inv_ws, silu_gate_mul);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_gemm_prefill_gfx12_fp8_128x128(f16)", stream.device_id());
    }
    return core::Status::Ok();
}

template <typename Trait>
inline core::Status launch_swiglu_f16_gfx12_fp8_impl(
    const runtime::HipStream& stream,
    const WeightTensor& W_gate,
    const WeightTensor& W_up,
    const uint8_t* x_fp8,
    const float* sx_tok,
    void* y_f16,
    uint32_t T) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const float wg_s   = (Trait::kQuantId == QuantId::FP8 || W_gate.fp8_w_scale <= 0.0f) ? 1.0f : W_gate.fp8_w_scale;
    const float wu_s   = (Trait::kQuantId == QuantId::FP8 || W_up.fp8_w_scale <= 0.0f) ? 1.0f : W_up.fp8_w_scale;
    const dim3  grid((W_gate.rows + 63u) / 64u, (T + 127u) / 128u);
    const dim3  block(256u);
    if (is_gfx12_tiled_act_enabled() && ((W_gate.cols & 255u) == 0u)) {
        hipLaunchKernelGGL(
            (k_swiglu_prefill_gfx12_fp8_64x128<Trait, true>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W_gate.data),
            static_cast<const uint8_t*>(W_up.data),
            x_fp8, sx_tok, static_cast<uint16_t*>(y_f16),
            T, W_gate.rows, W_gate.cols, W_gate.padded_rows,
            wg_s, 1.0f / wg_s, wu_s, 1.0f / wu_s);
    } else {
        hipLaunchKernelGGL(
            (k_swiglu_prefill_gfx12_fp8_64x128<Trait, false>),
            grid, block, 0, stream.native_handle(),
            static_cast<const uint8_t*>(W_gate.data),
            static_cast<const uint8_t*>(W_up.data),
            x_fp8, sx_tok, static_cast<uint16_t*>(y_f16),
            T, W_gate.rows, W_gate.cols, W_gate.padded_rows,
            wg_s, 1.0f / wg_s, wu_s, 1.0f / wu_s);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_swiglu_prefill_gfx12_fp8_64x128", stream.device_id());
    }
    return core::Status::Ok();
}

template <typename Trait>
inline core::Status launch_qkvg_f16_gfx12_fp8_impl(
    const runtime::HipStream& stream,
    const detail::QkvgLaunchPack& pack,
    const uint8_t* x_fp8,
    const float* sx_tok) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const uint32_t grid_y    = (pack.T + 127u) / 128u;
    const uint32_t n_total   = pack.total_pref128_tiles * grid_y;
    const bool     use_strag =
        (pack.fp8_straggler_buf != nullptr) &&
        (pack.fp8_split_base_tile < n_total) &&
        (pack.n_col_tiles >= 2u);
    detail::QkvgLaunchPack launch_pack = pack;
    if (!use_strag) {
        launch_pack.fp8_straggler_buf   = nullptr;
        launch_pack.fp8_split_base_tile = 0u;
    }
    const dim3 grid = use_strag
                          ? dim3(n_total + (n_total - pack.fp8_split_base_tile), 1u)
                          : dim3(pack.total_pref128_tiles, grid_y);
    if (is_gfx12_tiled_act_enabled() && ((pack.K & 255u) == 0u)) {
        hipLaunchKernelGGL(
            (k_qkvg_prefill_gfx12_fp8_128x128<Trait, true>),
            grid, dim3(256u), 0, stream.native_handle(),
            launch_pack, x_fp8, sx_tok);
    } else {
        hipLaunchKernelGGL(
            (k_qkvg_prefill_gfx12_fp8_128x128<Trait, false>),
            grid, dim3(256u), 0, stream.native_handle(),
            launch_pack, x_fp8, sx_tok);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return runtime::hip_error_status(err, "k_qkvg_prefill_gfx12_fp8_128x128", stream.device_id());
    }
    if (use_strag) {
        return detail::launch_qkvg_fp8_straggler_add_f16(stream, launch_pack);
    }
    return core::Status::Ok();
}

} // namespace valinor::engine::kernels::device
