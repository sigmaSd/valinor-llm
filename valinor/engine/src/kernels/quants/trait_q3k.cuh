#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ3K {
    static constexpr QuantId  kQuantId          = QuantId::Q3_K;
    static constexpr uint32_t kHeaderBytes      = 512u;
    static constexpr uint32_t kQlOffset         = 512u;
    static constexpr uint32_t kQhOffset         = 512u + 2048u;
    static constexpr uint32_t kPayloadBytes     = 3072u;
    static constexpr uint32_t kTileBytes        = 3584u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        float    d;
        uint32_t s0, s1, s2, s3; // 16 x uint8_t unbiased 6-bit scales (4B aligned -> 20B total, unlocks shared-X SwiGLU!)
    };

    struct Chunk32 {
        uint2    ql;
        uint32_t qh;
        float    ds0;
        float    ds1;
    };

    struct RawChunkNt {
        uint2    ql;
        uint32_t qh;
    };

    __device__ static __forceinline__ TileHeader unpack_header(const uint4& raw) {
        TileHeader h{};
        h.d = u16_f16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        const uint32_t w0 = raw.y;
        const uint32_t w1 = raw.z;
        const uint32_t w2 = raw.w;
        h.s0 = (w0 & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4u);
        h.s1 = (w1 & 0x0F0F0F0Fu) | (((w2 >> 2u) & 0x03030303u) << 4u);
        h.s2 = ((w0 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 4u) & 0x03030303u) << 4u);
        h.s3 = ((w1 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 6u) & 0x03030303u) << 4u);
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(reinterpret_cast<const uint4*>(tile_ptr)[lane]);
    }

    __device__ static __forceinline__ uint4 load_raw_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr) + lane);
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return unpack_header(load_raw_header_nt(tile_ptr, lane));
    }

    __device__ static __forceinline__ float get_sb16_scale(
        const TileHeader& h,
        uint32_t sb16) {
        const uint32_t word_idx = sb16 >> 2u;
        const uint32_t byte_idx = sb16 & 3u;
        uint32_t w = h.s0;
        if (word_idx == 1u) {
            w = h.s1;
        } else if (word_idx == 2u) {
            w = h.s2;
        } else if (word_idx == 3u) {
            w = h.s3;
        }
        const int32_t sc = static_cast<int32_t>((w >> (byte_idx * 8u)) & 0x3Fu) - 32;
        return h.d * static_cast<float>(sc);
    }

    __device__ static __forceinline__ float2 get_sb_scales_pair(
        const TileHeader& h,
        uint32_t sb) {
        // Explicit 2-level bit-select prevents AMDGPU LLVM from lowering {s0..s3}[sb>>1] to private scratch.
        const uint32_t w01 = ((sb & 2u) != 0u) ? h.s1 : h.s0;
        const uint32_t w23 = ((sb & 2u) != 0u) ? h.s3 : h.s2;
        const uint32_t w   = ((sb & 4u) != 0u) ? w23  : w01;
        const uint32_t p16 = w >> ((sb & 1u) * 16u);
        return make_float2(
            h.d * static_cast<float>(static_cast<int32_t>(p16 & 0x3Fu) - 32),
            h.d * static_cast<float>(static_cast<int32_t>((p16 >> 8u) & 0x3Fu) - 32));
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* ql_slab = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const float2 ds     = get_sb_scales_pair(h, sb);
        c.ql  = ql_slab[sb * 32u + lane];
        c.qh  = qh_slab[sb * 32u + lane];
        c.ds0 = ds.x;
        c.ds1 = ds.y;
        return c;
    }

    __device__ static __forceinline__ RawChunkNt load_raw_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t sb) {
        const auto* ql_slab = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        return RawChunkNt{
            load_u2_nt_dev(ql_slab + sb * 32u + lane),
            load_u32_nt_dev(qh_slab + sb * 32u + lane)};
    }

    __device__ static __forceinline__ Chunk32 make_chunk32(
        const RawChunkNt& raw,
        const TileHeader& h,
        uint32_t sb) {
        Chunk32 c{};
        const float2 ds = get_sb_scales_pair(h, sb);
        c.ql  = raw.ql;
        c.qh  = raw.qh;
        c.ds0 = ds.x;
        c.ds1 = ds.y;
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        return make_chunk32(load_raw_chunk32_nt(tile_ptr, lane, sb), h, sb);
    }

    __device__ static __forceinline__ void decode_16_q3_f16(
        uint32_t ql_w,
        uint32_t qh_16,
        float ds,
        _Float16 out[16]) {
        decode_u16_3bit_8_f16(ql_w & 0xFFFFu, qh_16 & 0xFFu, ds, out);
        decode_u16_3bit_8_f16(ql_w >> 16u, (qh_16 >> 8u) & 0xFFu, ds, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t ql_w  = (half_idx == 0u) ? c.ql.x : c.ql.y;
        const uint32_t qh_16 = c.qh >> (half_idx * 16u);
        const float    ds    = (half_idx == 0u) ? c.ds0 : c.ds1;
        decode_16_q3_f16(ql_w, qh_16, ds, out);
    }

    struct Raw16 {
        uint32_t ql_w{};
        uint32_t qh_w{};
    };

    __device__ static __forceinline__ Raw16 prefetch_raw_16(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        const auto* ql_u32      = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset);
        const auto* qh_u32      = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        return Raw16{ql_u32[idx * 2u + half_idx], qh_u32[idx]};
    }

    __device__ static __forceinline__ void decode_raw_16_f16(
        const Raw16& raw,
        const TileHeader& h,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t qh_16 = raw.qh_w >> ((chunk16 & 1u) * 16u);
        const float    ds    = get_sb16_scale(h, chunk16);
        decode_16_q3_f16(raw.ql_w, qh_16, ds, out);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* ql_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset);
        const auto* qh_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint32_t ql_w  = ql_u32[(sb * 32u + lane) * 2u + half_idx];
        const uint32_t qh_16 = qh_u32[sb * 32u + lane] >> (half_idx * 16u);
        const float    ds    = get_sb16_scale(h, chunk16);
        decode_16_q3_f16(ql_w, qh_16, ds, out);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* ql_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset);
        const auto* qh_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        const uint32_t ql_w  = ql_u32[(sb * 32u + lane) * 2u + half_idx];
        const uint32_t qh_16 = qh_u32[sb * 32u + lane] >> (half_idx * 16u);
        const float    ds    = get_sb16_scale(h, chunk16);
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint32_t lo = (ql_w >> (2u * i)) & 3u;
            const uint32_t hi = ((qh_16 >> i) & 1u) << 2u;
            const int32_t  q3 = static_cast<int32_t>(lo | hi) - 4;
            out[i] = static_cast<float>(q3) * ds;
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* ql_slab = reinterpret_cast<const uint2*>(tile_ptr + kQlOffset);
        const auto* qh_slab = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            const uint2    ql = ql_slab[sb * 32u + lane];
            const uint32_t qh = qh_slab[sb * 32u + lane];
            const uint32_t ql_w[2] = {ql.x, ql.y};
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const float    ds    = get_sb16_scale(h, sb * 2u + half);
                const uint32_t w     = ql_w[half];
                const uint32_t hm16  = qh >> (half * 16u);
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + 8u, xv1);
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const int32_t q0 = static_cast<int32_t>(((w >> (2u * i)) & 3u) |
                                                            (((hm16 >> i) & 1u) << 2u)) - 4;
                    const int32_t q1 = static_cast<int32_t>(((w >> (2u * (i + 8u))) & 3u) |
                                                            (((hm16 >> (i + 8u)) & 1u) << 2u)) - 4;
                    sum_qx = fmaf(static_cast<float>(q0), xv0[i], sum_qx);
                    sum_qx = fmaf(static_cast<float>(q1), xv1[i], sum_qx);
                }
                acc = fmaf(ds, sum_qx, acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint4;
    using Raw16Fp8  = uint2;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const uint4*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float w_scale) {
        TileHeader h = unpack_header(raw);
        h.d *= w_scale;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const uint32_t idx      = sb * 32u + lane;
        const uint32_t ql_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQlOffset)[idx * 2u + half_idx];
        const uint32_t qh_w     = reinterpret_cast<const uint32_t*>(tile_ptr + kQhOffset)[idx];
        return make_uint2(ql_w, qh_w);
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const uint32_t qh_16 = raw.y >> ((chunk16 & 1u) * 16u);
        const float    ds    = get_sb16_scale(h, chunk16);
        _Float16 h16[16];
        decode_16_q3_f16(raw.x, qh_16, ds, h16);
        return pack_f16_16_to_fp8_gfx12(h16);
#else
        (void)raw; (void)h; (void)chunk16;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
