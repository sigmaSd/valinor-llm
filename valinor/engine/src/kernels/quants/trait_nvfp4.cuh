#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitNVFP4 {
    static constexpr QuantId  kQuantId          = QuantId::NVFP4;
    static constexpr uint32_t kHeaderBytes      = 512u;
    static constexpr uint32_t kPayloadBytes     = 4096u;
    static constexpr uint32_t kTileBytes        = 4608u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        uint4 d_u4; // 16 x uint8_t UE4M3 scales (one per 16-elem sub-block)
    };

    struct Chunk32 {
        uint4    qs;
        _Float16 d0_half;
        _Float16 d1_half;
    };

    // Bit-exact branchless UE4M3 -> halved binary16 (every UE4M3/2 in [2^-10..224] is exact normal FP16!).
    __device__ static __forceinline__ _Float16 ue4m3_to_f16_half_dev(uint8_t bits) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
        const uint32_t u    = static_cast<uint32_t>(bits) & 0x7Fu;
        const uint32_t sub  = __builtin_amdgcn_perm(0x1F1E1D1Cu, 0x1A181400u, u << 8u) & 0xFFFFu;
        const uint32_t norm = ((u << 7u) + 0x1C00u) & 0xFFFFu;
        const uint16_t b16  = static_cast<uint16_t>((u == 0x7Fu) ? 0u : ((u < 8u) ? sub : norm));
        _Float16 out{};
        __builtin_memcpy(&out, &b16, 2u);
        return out;
#else
        return static_cast<_Float16>(ue4m3_to_f32_half_dev(bits));
#endif
    }

    __device__ static __forceinline__ float ue4m3_to_f32_half_dev(uint8_t bits) {
        const uint32_t u = static_cast<uint32_t>(bits) & 0x7Fu;
        if (u == 0u || u == 0x7Fu) {
            return 0.0f;
        }
        const uint32_t exp = (u >> 3u) & 0x0Fu;
        const uint32_t man = u & 0x07u;
        if (exp == 0u) {
            return static_cast<float>(man) * (1.0f / 1024.0f);
        }
        const uint32_t f32_bits = ((exp + 119u) << 23u) | (man << 20u);
        float out = 0.0f;
        __builtin_memcpy(&out, &f32_bits, sizeof(out));
        return out;
    }

    // Register-only OCP E2M1 (doubled) LUT via v_perm_b32 — ZERO LDS, ZERO scratch spill!
    __device__ static __forceinline__ float fp4_e2m1_doubled_dev(uint32_t nibble) {
        const uint32_t idx = nibble & 7u;
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx) & 0xFFu;
#else
        static constexpr uint8_t kMag[8] = {0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u};
        const uint32_t mag = kMag[idx];
#endif
        const int32_t sv = ((nibble & 8u) != 0u) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
        return static_cast<float>(sv);
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d_u4 = reinterpret_cast<const uint4*>(tile_ptr)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d_u4 = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr) + lane);
        return h;
    }

    __device__ static __forceinline__ uint8_t get_sb16_scale_byte(
        const TileHeader& h,
        uint32_t sb16) {
        const uint32_t word_idx = sb16 >> 2u;
        const uint32_t byte_idx = sb16 & 3u;
        uint32_t w = h.d_u4.x;
        if (word_idx == 1u) {
            w = h.d_u4.y;
        } else if (word_idx == 2u) {
            w = h.d_u4.z;
        } else if (word_idx == 3u) {
            w = h.d_u4.w;
        }
        return static_cast<uint8_t>((w >> (byte_idx * 8u)) & 0xFFu);
    }

    __device__ static __forceinline__ float get_sb16_scale_half(
        const TileHeader& h,
        uint32_t sb16) {
        return static_cast<float>(ue4m3_to_f16_half_dev(get_sb16_scale_byte(h, sb16)));
    }

    __device__ static __forceinline__ _Float16 get_sb16_scale_f16_half(
        const TileHeader& h,
        uint32_t sb16) {
        return ue4m3_to_f16_half_dev(get_sb16_scale_byte(h, sb16));
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t pair) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs      = payload[pair * 32u + lane];
        c.d0_half = get_sb16_scale_f16_half(h, pair * 2u);
        c.d1_half = get_sb16_scale_f16_half(h, pair * 2u + 1u);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t pair) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs      = load_u4_nt_dev(payload + pair * 32u + lane);
        c.d0_half = get_sb16_scale_f16_half(h, pair * 2u);
        c.d1_half = get_sb16_scale_f16_half(h, pair * 2u + 1u);
        return c;
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0     = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1     = (half_idx == 0u) ? c.qs.y : c.qs.w;
        const _Float16 d_half = (half_idx == 0u) ? c.d0_half : c.d1_half;
        decode_fp4_e2m1_u32_8_f16<false>(w0, d_half, out);
        decode_fp4_e2m1_u32_8_f16<false>(w1, d_half, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const uint32_t pair     = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        const uint2    q        = payload_u2[(pair * 32u + lane) * 2u + half_idx];
        const _Float16 d_half   = get_sb16_scale_f16_half(h, chunk16);
        decode_fp4_e2m1_u32_8_f16<false>(q.x, d_half, out);
        decode_fp4_e2m1_u32_8_f16<false>(q.y, d_half, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        _Float16 h16[16];
        decode_16_f16(tile_ptr, h, lane, chunk16, h16);
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            out[i] = static_cast<float>(h16[i]);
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
        float acc = 0.0f;
        const _Float16 kOne = static_cast<_Float16>(1.0f);
        #pragma unroll 1
        for (uint32_t pair = 0; pair < 8u; ++pair) {
            if (k_tile_base + pair * 32u >= K) {
                break;
            }
            const uint4 qs = load_u4_nt_dev(payload + pair * 32u + lane);
            // Sub-block 0 (elems 0..15)
            {
                const float d_half = get_sb16_scale_half(h, pair * 2u);
                _Float16 q0[8], q1[8];
                decode_fp4_e2m1_u32_8_f16<false>(qs.x, kOne, q0);
                decode_fp4_e2m1_u32_8_f16<false>(qs.y, kOne, q1);
                float xv0[8], xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + pair * 32u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + pair * 32u + 8u, xv1);
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    sum_qx = fmaf(static_cast<float>(q0[i]), xv0[i], sum_qx);
                    sum_qx = fmaf(static_cast<float>(q1[i]), xv1[i], sum_qx);
                }
                acc = fmaf(d_half, sum_qx, acc);
            }
            // Sub-block 1 (elems 16..31)
            {
                const float d_half = get_sb16_scale_half(h, pair * 2u + 1u);
                _Float16 q0[8], q1[8];
                decode_fp4_e2m1_u32_8_f16<false>(qs.z, kOne, q0);
                decode_fp4_e2m1_u32_8_f16<false>(qs.w, kOne, q1);
                float xv0[8], xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + pair * 32u + 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + pair * 32u + 24u, xv1);
                float sum_qx = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    sum_qx = fmaf(static_cast<float>(q0[i]), xv0[i], sum_qx);
                    sum_qx = fmaf(static_cast<float>(q1[i]), xv1[i], sum_qx);
                }
                acc = fmaf(d_half, sum_qx, acc);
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
        float) {
        TileHeader h{};
        h.d_u4 = raw;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const uint32_t pair     = chunk16 >> 1u;
        const uint32_t half_idx = chunk16 & 1u;
        const auto* payload_u2  = reinterpret_cast<const uint2*>(tile_ptr + kHeaderBytes);
        return payload_u2[(pair * 32u + lane) * 2u + half_idx];
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const float dh = get_sb16_scale_half(h, chunk16) * w_scale;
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
