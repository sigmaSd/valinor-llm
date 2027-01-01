#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ6K {
    static constexpr QuantId  kQuantId      = QuantId::Q6_K;
    static constexpr uint32_t kHeaderBytes  = 640u;
    static constexpr uint32_t kQlOffset     = 640u;
    static constexpr uint32_t kQhOffset     = 640u + 4096u;
    static constexpr uint32_t kPayloadBytes     = 6144u;
    static constexpr uint32_t kTileBytes        = 6784u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float d;
        uint4 scales_u4; // 16 x int8_t scales[0..15]
    };

    struct Chunk32 {
        uint4 ql;
        uint2 qh;
        float ds0;
        float ds1;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d         = reinterpret_cast<const float*>(tile_ptr)[lane];
        h.scales_u4 = reinterpret_cast<const uint4*>(tile_ptr + 128u)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d         = load_f32_nt_dev(reinterpret_cast<const float*>(tile_ptr) + lane);
        h.scales_u4 = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr + 128u) + lane);
        return h;
    }

    __device__ static __forceinline__ float get_subblock_scale(
        const TileHeader& h,
        uint32_t sb16) {
        const uint32_t word_idx = sb16 >> 2u;
        const uint32_t byte_idx = sb16 & 3u;
        uint32_t w = h.scales_u4.x;
        if (word_idx == 1u) {
            w = h.scales_u4.y;
        } else if (word_idx == 2u) {
            w = h.scales_u4.z;
        } else if (word_idx == 3u) {
            w = h.scales_u4.w;
        }
        const int8_t sc = static_cast<int8_t>((w >> (byte_idx * 8u)) & 0xFFu);
        return h.d * static_cast<float>(sc);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t pair) {
        Chunk32 c{};
        const auto* ql_slab = reinterpret_cast<const uint4*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint2*>(tile_ptr + kQhOffset);
        c.ql  = ql_slab[pair * 32u + lane];
        c.qh  = qh_slab[pair * 32u + lane];
        c.ds0 = get_subblock_scale(h, pair * 2u);
        c.ds1 = get_subblock_scale(h, pair * 2u + 1u);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t pair) {
        Chunk32 c{};
        const auto* ql_slab = reinterpret_cast<const uint4*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint2*>(tile_ptr + kQhOffset);
        c.ql  = load_u4_nt_dev(ql_slab + pair * 32u + lane);
        c.qh  = load_u2_nt_dev(qh_slab + pair * 32u + lane);
        c.ds0 = get_subblock_scale(h, pair * 2u);
        c.ds1 = get_subblock_scale(h, pair * 2u + 1u);
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t ql0 = (half_idx == 0u) ? c.ql.x : c.ql.z;
        const uint32_t ql1 = (half_idx == 0u) ? c.ql.y : c.ql.w;
        const uint32_t qhw = (half_idx == 0u) ? c.qh.x : c.qh.y;
        const float    ds  = (half_idx == 0u) ? c.ds0 : c.ds1;
        decode_u32_6bit_8_f16(ql0, qhw, ds, out);
        decode_u32_6bit_8_f16(ql1, qhw >> 16u, ds, out + 8u);
    }

    struct Raw16 {
        uint2    ql{};
        uint32_t qhw{};
    };

    __device__ static __forceinline__ Raw16 prefetch_raw_16(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t pair     = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = (pair * 32u + lane) * 2u + half_idx;
        const auto* ql_u2       = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_u32      = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        return Raw16{ql_u2[idx], qh_u32[idx]};
    }

    __device__ static __forceinline__ void decode_raw_16_f16(
        const Raw16& raw,
        const TileHeader& h,
        uint32_t chunk16,
        _Float16 out[16]) {
        const float ds = get_subblock_scale(h, chunk16);
        decode_u32_6bit_8_f16(raw.ql.x, raw.qhw, ds, out);
        decode_u32_6bit_8_f16(raw.ql.y, raw.qhw >> 16u, ds, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t pair     = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* ql_u2  = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint2    ql  = ql_u2[(pair * 32u + lane) * 2u + half_idx];
        const uint32_t qhw = qh_u32[(pair * 32u + lane) * 2u + half_idx];
        const float    ds  = get_subblock_scale(h, chunk16);
        decode_u32_6bit_8_f16(ql.x, qhw, ds, out);
        decode_u32_6bit_8_f16(ql.y, qhw >> 16u, ds, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t pair     = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* ql_u2  = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint2    ql  = ql_u2[(pair * 32u + lane) * 2u + half_idx];
        const uint32_t qhw = qh_u32[(pair * 32u + lane) * 2u + half_idx];
        const float    ds  = get_subblock_scale(h, chunk16);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const int32_t q0 = static_cast<int32_t>(((ql.x >> (4u * i)) & 0x0Fu) |
                                                    (((qhw >> (2u * i)) & 3u) << 4u)) - 32;
            const int32_t q1 = static_cast<int32_t>(((ql.y >> (4u * i)) & 0x0Fu) |
                                                    (((qhw >> (2u * (i + 8u))) & 3u) << 4u)) - 32;
            out[i]      = static_cast<float>(q0) * ds;
            out[i + 8u] = static_cast<float>(q1) * ds;
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* ql_slab = reinterpret_cast<const uint4*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint2*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t pair = 0; pair < 8u; ++pair) {
            const uint4 ql = ql_slab[pair * 32u + lane];
            const uint2 qh = qh_slab[pair * 32u + lane];

            // First 16-elem sub-block
            {
                const float ds = get_subblock_scale(h, pair * 2u);
                float sum_qx = 0.0f;
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + pair * 32u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + pair * 32u + 8u, xv1);
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const int32_t q0 = static_cast<int32_t>(((ql.x >> (4u * i)) & 0x0Fu) |
                                                            (((qh.x >> (2u * i)) & 3u) << 4u)) - 32;
                    const int32_t q1 = static_cast<int32_t>(((ql.y >> (4u * i)) & 0x0Fu) |
                                                            (((qh.x >> (2u * (i + 8u))) & 3u) << 4u)) - 32;
                    sum_qx = fmaf(static_cast<float>(q0), xv0[i], sum_qx);
                    sum_qx = fmaf(static_cast<float>(q1), xv1[i], sum_qx);
                }
                acc = fmaf(ds, sum_qx, acc);
            }

            // Second 16-elem sub-block
            {
                const float ds = get_subblock_scale(h, pair * 2u + 1u);
                float sum_qx = 0.0f;
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + pair * 32u + 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + pair * 32u + 24u, xv1);
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const int32_t q0 = static_cast<int32_t>(((ql.z >> (4u * i)) & 0x0Fu) |
                                                            (((qh.y >> (2u * i)) & 3u) << 4u)) - 32;
                    const int32_t q1 = static_cast<int32_t>(((ql.w >> (4u * i)) & 0x0Fu) |
                                                            (((qh.y >> (2u * (i + 8u))) & 3u) << 4u)) - 32;
                    sum_qx = fmaf(static_cast<float>(q0), xv0[i], sum_qx);
                    sum_qx = fmaf(static_cast<float>(q1), xv1[i], sum_qx);
                }
                acc = fmaf(ds, sum_qx, acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined native OCP FP8 E4M3FN prefill WMMA interface (CAT3-R3-HIGH-1)
    // Keep RawHdrFp8 = float (1 VGPR instead of 5) and load scales_u4 on new_kt (1/8 iters) in
    // unpack_hdr_fp8_ptr so k_swiglu_prefill_gfx12_fp8_64x128 fits cleanly <= 128 VGPRs (2 WGs/WGP)!
    using RawHdrFp8 = float;
    struct Raw16Fp8 {
        uint2    ql;
        uint32_t qhw;
    };

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const float*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8_ptr(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        RawHdrFp8 raw_d,
        float w_scale) {
        TileHeader h{};
        h.d         = raw_d * w_scale;
        h.scales_u4 = reinterpret_cast<const uint4*>(tile_ptr + 128u)[lane];
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t pair     = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = (pair * 32u + lane) * 2u + half_idx;
        Raw16Fp8 r{};
        r.ql  = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset)[idx];
        r.qhw = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx];
        return r;
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const float ds = get_subblock_scale(h, chunk16);
        const uint2 lo = decode_u32_6bit_8_fp8_gfx12(raw.ql.x, raw.qhw, ds);
        __builtin_amdgcn_sched_barrier(0);
        const uint2 hi = decode_u32_6bit_8_fp8_gfx12(raw.ql.y, raw.qhw >> 16u, ds);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
