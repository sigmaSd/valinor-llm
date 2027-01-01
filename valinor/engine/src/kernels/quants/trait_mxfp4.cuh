#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitMXFP4 {
    static constexpr QuantId  kQuantId          = QuantId::MXFP4;
    static constexpr uint32_t kHeaderBytes      = 256u;
    static constexpr uint32_t kPayloadBytes     = 4096u;
    static constexpr uint32_t kTileBytes        = 4352u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        uint2 e_u2; // 8 x uint8_t E8M0 exponents for the 8 x 32-elem sub-blocks
    };

    struct Chunk32 {
        uint4    qs;
        _Float16 d_half_x8; // 8 * 2^(e - 128) in exact binary16 for e in [101..140]
    };

    __device__ static __forceinline__ float e8m0_to_f32_half_dev(uint8_t e) {
        const uint32_t bits = (e == 255u)
                                  ? 0u
                                  : ((e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23u));
        float out = 0.0f;
        __builtin_memcpy(&out, &bits, sizeof(out));
        return out;
    }

    __device__ static __forceinline__ _Float16 e8m0_to_f16_half_x8_dev(uint8_t e) {
        const uint32_t eu = static_cast<uint32_t>(e);
        uint16_t b16 = 0u;
        if (eu >= 111u && eu <= 140u) {
            b16 = static_cast<uint16_t>((eu - 110u) << 10u);
        } else if (eu >= 101u && eu < 111u) {
            b16 = static_cast<uint16_t>(1u << (eu - 101u));
        } else if (eu > 140u && eu < 255u) {
            b16 = 0x7BFFu; // clamp to max finite FP16
        }
        _Float16 out{};
        __builtin_memcpy(&out, &b16, 2u);
        return out;
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.e_u2 = reinterpret_cast<const uint2*>(tile_ptr)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.e_u2 = load_u2_nt_dev(reinterpret_cast<const uint2*>(tile_ptr) + lane);
        return h;
    }

    __device__ static __forceinline__ uint8_t get_sb_exp(
        const TileHeader& h,
        uint32_t sb) {
        const uint32_t w = (sb < 4u) ? h.e_u2.x : h.e_u2.y;
        return static_cast<uint8_t>((w >> ((sb & 3u) * 8u)) & 0xFFu);
    }

    __device__ static __forceinline__ float get_sb_scale_half(
        const TileHeader& h,
        uint32_t sb) {
        return e8m0_to_f32_half_dev(get_sb_exp(h, sb));
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs        = payload[sb * 32u + lane];
        c.d_half_x8 = e8m0_to_f16_half_x8_dev(get_sb_exp(h, sb));
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs        = load_u4_nt_dev(payload + sb * 32u + lane);
        c.d_half_x8 = e8m0_to_f16_half_x8_dev(get_sb_exp(h, sb));
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0 = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1 = (half_idx == 0u) ? c.qs.y : c.qs.w;
        decode_fp4_e2m1_u32_8_f16<true>(w0, c.d_half_x8, out);
        decode_fp4_e2m1_u32_8_f16<true>(w1, c.d_half_x8, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2    q        = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        const _Float16 dh_x8    = e8m0_to_f16_half_x8_dev(get_sb_exp(h, sb));
        decode_fp4_e2m1_u32_8_f16<true>(q.x, dh_x8, out);
        decode_fp4_e2m1_u32_8_f16<true>(q.y, dh_x8, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2    q        = payload_u2[(sb * 32u + lane) * 2u + half_idx];
        const float    d_half   = get_sb_scale_half(h, sb);
        const _Float16 kOne     = static_cast<_Float16>(1.0f);
        _Float16 q0[8], q1[8];
        decode_fp4_e2m1_u32_8_f16<false>(q.x, kOne, q0);
        decode_fp4_e2m1_u32_8_f16<false>(q.y, kOne, q1);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            out[i]      = static_cast<float>(q0[i]) * d_half;
            out[i + 8u] = static_cast<float>(q1[i]) * d_half;
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header_nt(tile_ptr, lane);
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        const _Float16 kOne = static_cast<_Float16>(1.0f);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            if (k_tile_base + sb * 32u >= K) {
                break;
            }
            const uint4 qs     = load_u4_nt_dev(payload + sb * 32u + lane);
            const float d_half = get_sb_scale_half(h, sb);
            const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                _Float16 qh[8];
                decode_fp4_e2m1_u32_8_f16<false>(words[w], kOne, qh);
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + w * 8u, xv);
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    sum_qx = fmaf(static_cast<float>(qh[i]), xv[i], sum_qx);
                }
            }
            acc = fmaf(d_half, sum_qx, acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint2;
    using Raw16Fp8  = uint2;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const uint2*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float) {
        TileHeader h{};
        h.e_u2 = raw;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t sb       = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        return payload_u2[(sb * 32u + lane) * 2u + half_idx];
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const float dh = get_sb_scale_half(h, chunk16 >> 1u) * w_scale;
        const uint2 lo = decode_fp4_e2m1_u32_8_fp8_gfx12(raw.x, dh);
        const uint2 hi = decode_fp4_e2m1_u32_8_fp8_gfx12(raw.y, dh);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
#else
        (void)raw; (void)h; (void)chunk16; (void)w_scale;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
