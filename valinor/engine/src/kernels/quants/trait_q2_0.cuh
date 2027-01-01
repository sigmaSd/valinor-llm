#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ2_0 {
    static constexpr QuantId  kQuantId          = QuantId::Q2_0;
    static constexpr uint32_t kHeaderBytes      = 256u;
    static constexpr uint32_t kPayloadBytes     = 2048u;
    static constexpr uint32_t kTileBytes        = 2304u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        uint2 d_f16_u2; // 4 x uint16_t f16 scales for the 4 x 64-elem blocks
    };

    struct Chunk32 {
        uint2 qs; // qs.x = cols 0..15, qs.y = cols 16..31 (2 bits each)
        float d;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d_f16_u2 = reinterpret_cast<const uint2*>(tile_ptr)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d_f16_u2 = load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr) + lane);
        return h;
    }

    __device__ static __forceinline__ float get_b64_scale(
        const TileHeader& h,
        uint32_t b64) {
        const uint32_t w    = (b64 < 2u) ? h.d_f16_u2.x : h.d_f16_u2.y;
        const uint16_t bits = static_cast<uint16_t>(((b64 & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u));
        return u16_f16_to_f32(bits);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        c.qs = payload[sb * 32u + lane];
        c.d  = get_b64_scale(h, sb >> 1u);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        c.qs = load_u2_nt_dev(payload + sb * 32u + lane);
        c.d  = get_b64_scale(h, sb >> 1u);
        return c;
    }

    __device__ static __forceinline__ void decode_u32_16_f16(
        uint32_t w,
        float d,
        _Float16 out[16]) {
        decode_u16_2bit_m1_8_f16(w & 0xFFFFu, d, out);
        decode_u16_2bit_m1_8_f16(w >> 16u, d, out + 8u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        decode_u32_16_f16((half_idx == 0u) ? c.qs.x : c.qs.y, c.d, out);
    }

    struct Raw16 {
        uint32_t w{};
    };

    __device__ static __forceinline__ Raw16 prefetch_raw_16(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kHeaderBytes);
        return Raw16{payload_u32[(sb * 32u + lane) * 2u + half_idx]};
    }

    __device__ static __forceinline__ void decode_raw_16_f16(
        const Raw16& raw,
        const TileHeader& h,
        uint32_t chunk16,
        _Float16 out[16]) {
        decode_u32_16_f16(raw.w, get_b64_scale(h, chunk16 >> 2u), out);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kHeaderBytes);
        const uint32_t w        = payload_u32[(sb * 32u + lane) * 2u + half_idx];
        decode_u32_16_f16(w, get_b64_scale(h, sb >> 1u), out);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u32 = reinterpret_cast<const uint32_t*>(tile_ptr + kHeaderBytes);
        const uint32_t w        = payload_u32[(sb * 32u + lane) * 2u + half_idx];
        const float    d        = get_b64_scale(h, sb >> 1u);
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            const int32_t q = static_cast<int32_t>((w >> (2u * i)) & 3u) - 1;
            out[i] = static_cast<float>(q) * d;
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* payload = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            if (k_tile_base + sb * 32u >= K) {
                break;
            }
            const float d  = get_b64_scale(h, sb >> 1u);
            const uint2 qs = payload[sb * 32u + lane];
            const uint32_t words[2] = {qs.x, qs.y};
            float sum_qx = 0.0f;
            float sum_x  = 0.0f;
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t w = words[half];
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + 8u, xv1);
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float q0 = static_cast<float>((w >> (2u * i)) & 3u);
                    const float q1 = static_cast<float>((w >> (2u * (i + 8u))) & 3u);
                    sum_qx = fmaf(q0, xv0[i], sum_qx);
                    sum_x += xv0[i];
                    sum_qx = fmaf(q1, xv1[i], sum_qx);
                    sum_x += xv1[i];
                }
            }
            acc = fmaf(d, sum_qx - sum_x, acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint2;
    using Raw16Fp8  = uint32_t;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const uint2*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float) {
        TileHeader h{};
        h.d_f16_u2 = raw;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        return reinterpret_cast<const uint32_t*>(tile_ptr + kHeaderBytes)[(sb * 32u + lane) * 2u + half_idx];
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const float d = get_b64_scale(h, chunk16 >> 2u) * w_scale;
        _Float16 h16[16];
        decode_u32_16_f16(raw, d, h16);
        return pack_f16_16_to_fp8_gfx12(h16);
#else
        (void)raw; (void)h; (void)chunk16; (void)w_scale;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
