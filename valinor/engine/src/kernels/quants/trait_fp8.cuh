#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitFP8 {
    static constexpr QuantId  kQuantId          = QuantId::FP8;
    static constexpr uint32_t kHeaderBytes      = 0u;
    static constexpr uint32_t kPayloadBytes     = 8192u;
    static constexpr uint32_t kTileBytes        = 8192u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        uint32_t unused;
    };

    struct Chunk32 {
        const uint4* slab;
        uint32_t     lane;
        uint32_t     sb;
        bool         use_nt;
    };

    // 100% branchless, bit-exact dual-lane OCP FP8 E4M3FN -> packed Half2 bits for RDNA3 (gfx11) and host fallback.
    // Input `a` has two 7-bit unsigned magnitudes in bits [6:0] and [22:16]; `s` has signs in bits [15] and [31].
    // Every finite OCP E4M3FN value (incl. all subnormals 1/512..7/512) is 100% exact in IEEE-754 binary16, and
    // 0x7F/0xFF map bit-exactly to signed qNaN 0x7E00/0xFE00 (exhaustively verified across all 65,536 pairs!).
    __device__ static __forceinline__ uint32_t fp8_pair_to_h2_bits_valu(uint32_t a, uint32_t s) {
        const uint32_t norm = (a << 7u) + 0x20002000u;
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t sub = __builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, (a & 0x00070007u) << 8u);
#else
        static constexpr uint8_t kSubHi[8] = {0x00u, 0x18u, 0x1Cu, 0x1Eu, 0x20u, 0x21u, 0x22u, 0x23u};
        const uint32_t sub =
            (static_cast<uint32_t>(kSubHi[a & 7u]) << 8u) |
            (static_cast<uint32_t>(kSubHi[(a >> 16u) & 7u]) << 24u);
#endif
        const uint32_t nz     = ((a & 0x00780078u) + 0x00780078u) & 0x00800080u;
        const uint32_t m_norm = (nz << 8u) - (nz >> 7u);
        const uint32_t is_nan = (a + 0x00010001u) & 0x00800080u;
        const uint32_t nan_m  = (is_nan << 8u) - (is_nan >> 7u);
        const uint32_t mag    = ((norm & m_norm) | (sub & ~m_norm)) ^ (nan_m & 0x21802180u);
        return mag | s;
    }

    // Exact branchless OCP FP8 E4M3FN VALU decode for scalar callers and host fallback.
    __device__ static __forceinline__ float fp8_e4m3fn_to_f32_valu(uint8_t bits) {
        const uint32_t a    = static_cast<uint32_t>(bits & 0x7Fu);
        const uint32_t s    = static_cast<uint32_t>(bits & 0x80u) << 8u;
        const uint16_t h16  = static_cast<uint16_t>(fp8_pair_to_h2_bits_valu(a, s));
        return u16_f16_to_f32(h16);
    }

    // Decode 4 packed OCP FP8 E4M3FN bytes in one uint32_t to 4 FP32 values:
    //   - RDNA4 (gfx12): native hardware v_cvt_pk_f32_fp8 (2 instructions for 4 weights!)
    //   - RDNA3 (gfx11): branchless dual-lane Half2 bitwise decode + exact FP16->FP32 (zero spills!)
    __device__ static __forceinline__ void decode_u32_4_f32(uint32_t pack, float out4[4]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        if constexpr (__builtin_amdgcn_is_invocable(__builtin_amdgcn_cvt_pk_f32_fp8)) {
            const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(pack, false);
            const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(pack, true);
            out4[0] = lo[0];
            out4[1] = lo[1];
            out4[2] = hi[0];
            out4[3] = hi[1];
            return;
        }
#endif
        const Half2 h02 = bits_to_half2(fp8_pair_to_h2_bits_valu(pack & 0x007F007Fu, (pack & 0x00800080u) << 8u));
        const Half2 h13 = bits_to_half2(fp8_pair_to_h2_bits_valu((pack >> 8u) & 0x007F007Fu, pack & 0x80008000u));
        out4[0] = static_cast<float>(h02[0]);
        out4[1] = static_cast<float>(h13[0]);
        out4[2] = static_cast<float>(h02[1]);
        out4[3] = static_cast<float>(h13[1]);
    }

    __device__ static __forceinline__ void decode_u4_16_f16(const uint4& raw, _Float16 out[16]) {
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
            float f4[4];
            decode_u32_4_f32(words[w], f4);
            out[w * 4u + 0u] = static_cast<_Float16>(f4[0]);
            out[w * 4u + 1u] = static_cast<_Float16>(f4[1]);
            out[w * 4u + 2u] = static_cast<_Float16>(f4[2]);
            out[w * 4u + 3u] = static_cast<_Float16>(f4[3]);
#else
            const uint32_t p   = words[w];
            const Half2    h02 = bits_to_half2(fp8_pair_to_h2_bits_valu(p & 0x007F007Fu, (p & 0x00800080u) << 8u));
            const Half2    h13 = bits_to_half2(fp8_pair_to_h2_bits_valu((p >> 8u) & 0x007F007Fu, p & 0x80008000u));
            out[w * 4u + 0u] = h02[0];
            out[w * 4u + 1u] = h13[0];
            out[w * 4u + 2u] = h02[1];
            out[w * 4u + 3u] = h13[1];
#endif
        }
    }

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__,
        uint32_t) {
        return TileHeader{0u};
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__,
        uint32_t) {
        return TileHeader{0u};
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t sb) {
        return Chunk32{reinterpret_cast<const uint4*>(tile_ptr), lane, sb, false};
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t sb) {
        return Chunk32{reinterpret_cast<const uint4*>(tile_ptr), lane, sb, true};
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t c16 = c.sb * 2u + half_idx;
        const uint4    raw = c.use_nt ? load_u4_nt_dev(c.slab + c16 * 32u + c.lane) : c.slab[c16 * 32u + c.lane];
        decode_u4_16_f16(raw, out);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        const uint4 raw  = slab[chunk16 * 32u + lane];
        decode_u4_16_f16(raw, out);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        const uint4 raw  = slab[chunk16 * 32u + lane];
        decode_u32_4_f32(raw.x, out + 0u);
        decode_u32_4_f32(raw.y, out + 4u);
        decode_u32_4_f32(raw.z, out + 8u);
        decode_u32_4_f32(raw.w, out + 12u);
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t c16 = 0; c16 < 16u; ++c16) {
            if (k_tile_base + c16 * 16u >= K) {
                break;
            }
            const uint4 raw = slab[c16 * 32u + lane];
            float xv0[8];
            float xv1[8];
            load_x8_f32(x_f16, K, k_tile_base + c16 * 16u, xv0);
            load_x8_f32(x_f16, K, k_tile_base + c16 * 16u + 8u, xv1);
            float f0[4];
            float f1[4];
            float f2[4];
            float f3[4];
            decode_u32_4_f32(raw.x, f0);
            decode_u32_4_f32(raw.y, f1);
            decode_u32_4_f32(raw.z, f2);
            decode_u32_4_f32(raw.w, f3);
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                acc = fmaf(f0[i], xv0[i], acc);
                acc = fmaf(f1[i], xv0[i + 4u], acc);
                acc = fmaf(f2[i], xv1[i], acc);
                acc = fmaf(f3[i], xv1[i + 4u], acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) zero-dequant native OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint32_t;
    using Raw16Fp8  = uint4;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__,
        uint32_t) {
        return 0u;
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8&,
        float) {
        return TileHeader{0u};
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        return slab[chunk16 * 32u + lane];
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader&,
        uint32_t,
        float) {
        return raw; // Already native OCP FP8 E4M3FN — zero ALU ops!
    }
};

} // namespace valinor::engine::kernels::device
