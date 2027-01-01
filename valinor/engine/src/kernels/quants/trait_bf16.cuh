#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitBF16 {
    static constexpr QuantId  kQuantId          = QuantId::BF16;
    static constexpr uint32_t kHeaderBytes      = 0u;
    static constexpr uint32_t kPayloadBytes     = 16384u;
    static constexpr uint32_t kTileBytes        = 16384u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        uint32_t unused;
    };

    using U32x4 = uint32_t __attribute__((ext_vector_type(4)));

    struct Chunk32 {
        const uint4* slab;
        uint32_t     lane;
        uint32_t     sb;
        bool         use_nt;
    };

    __device__ static __forceinline__ uint4 load_u4_nt(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__)
        const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *p;
#endif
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

    __device__ static __forceinline__ void decode_u4_bf16_f16(
        const uint4& raw,
        _Float16* out) {
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            const float f0 = __uint_as_float((words[w] & 0xFFFFu) << 16u);
            const float f1 = __uint_as_float(words[w] & 0xFFFF0000u);
            out[2u * w]      = static_cast<_Float16>(f0);
            out[2u * w + 1u] = static_cast<_Float16>(f1);
        }
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t c8 = c.sb * 4u + half_idx * 2u;
        const uint4 raw0 = c.use_nt ? load_u4_nt(c.slab + c8 * 32u + c.lane) : c.slab[c8 * 32u + c.lane];
        const uint4 raw1 = c.use_nt ? load_u4_nt(c.slab + (c8 + 1u) * 32u + c.lane) : c.slab[(c8 + 1u) * 32u + c.lane];
        decode_u4_bf16_f16(raw0, out);
        decode_u4_bf16_f16(raw1, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        const uint4 raw0 = slab[(chunk16 * 2u) * 32u + lane];
        const uint4 raw1 = slab[(chunk16 * 2u + 1u) * 32u + lane];
        decode_u4_bf16_f16(raw0, out);
        decode_u4_bf16_f16(raw1, out + 8u);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader&,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const auto* slab = reinterpret_cast<const uint4*>(tile_ptr);
        const uint4 raw0 = slab[(chunk16 * 2u) * 32u + lane];
        const uint4 raw1 = slab[(chunk16 * 2u + 1u) * 32u + lane];
        const uint32_t w0[4] = {raw0.x, raw0.y, raw0.z, raw0.w};
        const uint32_t w1[4] = {raw1.x, raw1.y, raw1.z, raw1.w};
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            out[2u * i]           = __uint_as_float((w0[i] & 0xFFFFu) << 16u);
            out[2u * i + 1u]      = __uint_as_float(w0[i] & 0xFFFF0000u);
            out[8u + 2u * i]      = __uint_as_float((w1[i] & 0xFFFFu) << 16u);
            out[8u + 2u * i + 1u] = __uint_as_float(w1[i] & 0xFFFF0000u);
        }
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
        for (uint32_t c8 = 0; c8 < 32u; ++c8) {
            if (k_tile_base + c8 * 8u >= K) {
                break;
            }
            const uint4 raw = slab[c8 * 32u + lane];
            float xv[8];
            load_x8_f32(x_f16, K, k_tile_base + c8 * 8u, xv);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                const float f0 = __uint_as_float((words[w] & 0xFFFFu) << 16u);
                const float f1 = __uint_as_float(words[w] & 0xFFFF0000u);
                acc = fmaf(f0, xv[2u * w], acc);
                acc = fmaf(f1, xv[2u * w + 1u], acc);
            }
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint32_t;
    struct Raw16Fp8 {
        uint4 r0;
        uint4 r1;
    };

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
        return Raw16Fp8{
            slab[(chunk16 * 2u) * 32u + lane],
            slab[(chunk16 * 2u + 1u) * 32u + lane],
        };
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader&,
        uint32_t,
        float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        auto pack4 = [&](uint32_t w0, uint32_t w1) __attribute__((always_inline)) -> uint32_t {
            // Mask low 16 bits on high BF16 lanes so arbitrary low-lane bit patterns
            // can never leak into the high BF16 mantissa (exact IEEE BF16 -> FP32).
            const float f0 = __uint_as_float(w0 << 16u) * w_scale;
            const float f1 = __uint_as_float(w0 & 0xFFFF0000u) * w_scale;
            const float f2 = __uint_as_float(w1 << 16u) * w_scale;
            const float f3 = __uint_as_float(w1 & 0xFFFF0000u) * w_scale;
            uint32_t out = cvt_pk_fp8_f32_gfx12<false>(f0, f1, w0);
            out          = cvt_pk_fp8_f32_gfx12<true>(f2, f3, out);
            return out;
        };
        return make_uint4(
            pack4(raw.r0.x, raw.r0.y),
            pack4(raw.r0.z, raw.r0.w),
            pack4(raw.r1.x, raw.r1.y),
            pack4(raw.r1.z, raw.r1.w));
#else
        (void)raw;
        (void)w_scale;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
