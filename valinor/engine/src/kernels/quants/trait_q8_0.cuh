#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ8_0 {
    static constexpr QuantId  kQuantId          = QuantId::Q8_0;
    static constexpr uint32_t kHeaderBytes      = 512u;
    static constexpr uint32_t kPayloadBytes     = 8192u;
    static constexpr uint32_t kTileBytes        = 8704u;
    static constexpr bool     kSupportsGfx12Fp8 = true;

    struct TileHeader {
        uint4 d_f16_u4; // 8 x uint16_t binary16 scales for the 8 sub-blocks
    };

    struct Chunk32 {
        uint4 q0; // First 16 x int8_t
        uint4 q1; // Second 16 x int8_t
        float d;
    };

    __device__ static __forceinline__ TileHeader load_header(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d_f16_u4 = reinterpret_cast<const uint4*>(tile_ptr)[lane];
        return h;
    }

    __device__ static __forceinline__ TileHeader load_header_nt(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        TileHeader h{};
        h.d_f16_u4 = load_u4_nt_dev(reinterpret_cast<const uint4*>(tile_ptr) + lane);
        return h;
    }

    __device__ static __forceinline__ float get_sb_scale(
        const TileHeader& h,
        uint32_t sb) {
        uint32_t w = h.d_f16_u4.x;
        const uint32_t wi = sb >> 1u;
        if (wi == 1u) {
            w = h.d_f16_u4.y;
        } else if (wi == 2u) {
            w = h.d_f16_u4.z;
        } else if (wi == 3u) {
            w = h.d_f16_u4.w;
        }
        const uint16_t bits = static_cast<uint16_t>((sb & 1u) == 0u ? (w & 0xFFFFu) : (w >> 16u));
        return u16_f16_to_f32(bits);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.q0 = payload[(sb * 2u) * 32u + lane];
        c.q1 = payload[(sb * 2u + 1u) * 32u + lane];
        c.d  = get_sb_scale(h, sb);
        return c;
    }

    __device__ static __forceinline__ Chunk32 load_chunk32_nt(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.q0 = load_u4_nt_dev(payload + (sb * 2u) * 32u + lane);
        c.q1 = load_u4_nt_dev(payload + (sb * 2u + 1u) * 32u + lane);
        c.d  = get_sb_scale(h, sb);
        return c;
    }

    __device__ static __forceinline__ void decode_u4_int8_f16(
        const uint4& raw,
        float d,
        _Float16 out[16]) {
        decode_u32_int8_4_f16(raw.x, d, out + 0u);
        decode_u32_int8_4_f16(raw.y, d, out + 4u);
        decode_u32_int8_4_f16(raw.z, d, out + 8u);
        decode_u32_int8_4_f16(raw.w, d, out + 12u);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        decode_u4_int8_f16((half_idx == 0u) ? c.q0 : c.q1, c.d, out);
    }

    struct Raw16 {
        uint4 raw{};
    };

    __device__ static __forceinline__ Raw16 prefetch_raw_16(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        return Raw16{payload[chunk16 * 32u + lane]};
    }

    __device__ static __forceinline__ void decode_raw_16_f16(
        const Raw16& raw,
        const TileHeader& h,
        uint32_t chunk16,
        _Float16 out[16]) {
        decode_u4_int8_f16(raw.raw, get_sb_scale(h, chunk16 >> 1u), out);
    }

    __device__ static __forceinline__ void decode_16_f16(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        _Float16 out[16]) {
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        const uint4 raw = payload[chunk16 * 32u + lane];
        const float d   = get_sb_scale(h, chunk16 >> 1u);
        decode_u4_int8_f16(raw, d, out);
    }

    __device__ static __forceinline__ void decode_16_f32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t chunk16,
        float out[16]) {
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        const uint4 raw = payload[chunk16 * 32u + lane];
        const float d   = get_sb_scale(h, chunk16 >> 1u);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            const uint32_t p = words[w];
            #pragma unroll
            for (uint32_t b = 0; b < 4u; ++b) {
                const int8_t q = static_cast<int8_t>((p >> (8u * b)) & 0xFFu);
                out[w * 4u + b] = static_cast<float>(q) * d;
            }
        }
    }

    __device__ static __forceinline__ float dot_tile_t1(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        const _Float16* __restrict__ x_f16,
        uint32_t K,
        uint32_t k_tile_base) {
        const TileHeader h = load_header(tile_ptr, lane);
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            if (k_tile_base + sb * 32u >= K) {
                break;
            }
            const float d = get_sb_scale(h, sb);
            float sum_qx = 0.0f;
            #pragma unroll
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint4 raw = payload[(sb * 2u + half) * 32u + lane];
                const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                float xv0[8];
                float xv1[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u, xv0);
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + half * 16u + 8u, xv1);
                #pragma unroll
                for (uint32_t b = 0; b < 4u; ++b) {
                    sum_qx = fmaf(static_cast<float>(static_cast<int8_t>((words[0] >> (8u * b)) & 0xFFu)), xv0[b], sum_qx);
                    sum_qx = fmaf(static_cast<float>(static_cast<int8_t>((words[1] >> (8u * b)) & 0xFFu)), xv0[b + 4u], sum_qx);
                    sum_qx = fmaf(static_cast<float>(static_cast<int8_t>((words[2] >> (8u * b)) & 0xFFu)), xv1[b], sum_qx);
                    sum_qx = fmaf(static_cast<float>(static_cast<int8_t>((words[3] >> (8u * b)) & 0xFFu)), xv1[b + 4u], sum_qx);
                }
            }
            acc = fmaf(d, sum_qx, acc);
        }
        return acc;
    }

    // RDNA 4 (gfx12) software-pipelined OCP FP8 E4M3FN prefill WMMA interface
    using RawHdrFp8 = uint4;
    using Raw16Fp8  = uint4;

    __device__ static __forceinline__ RawHdrFp8 prefetch_raw_hdr_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane) {
        return reinterpret_cast<const uint4*>(tile_ptr)[lane];
    }

    __device__ static __forceinline__ TileHeader unpack_hdr_fp8(
        const RawHdrFp8& raw,
        float) {
        TileHeader h{};
        h.d_f16_u4 = raw;
        return h;
    }

    __device__ static __forceinline__ Raw16Fp8 prefetch_raw_16_fp8(
        const uint8_t* __restrict__ tile_ptr,
        uint32_t lane,
        uint32_t chunk16) {
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        return payload[chunk16 * 32u + lane];
    }

    __device__ static __forceinline__ uint4 decode_raw_16_fp8(
        const Raw16Fp8& raw,
        const TileHeader& h,
        uint32_t chunk16,
        float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        const float ds = get_sb_scale(h, chunk16 >> 1u) * w_scale;
        auto pack4 = [&](uint32_t p) __attribute__((always_inline)) -> uint32_t {
            const float f0 = static_cast<float>(static_cast<int8_t>(p & 0xFFu)) * ds;
            const float f1 = static_cast<float>(static_cast<int8_t>((p >> 8u) & 0xFFu)) * ds;
            const float f2 = static_cast<float>(static_cast<int8_t>((p >> 16u) & 0xFFu)) * ds;
            const float f3 = static_cast<float>(static_cast<int8_t>((p >> 24u) & 0xFFu)) * ds;
            uint32_t out = 0u;
            out = cvt_pk_fp8_f32_gfx12<false>(f0, f1, out);
            out = cvt_pk_fp8_f32_gfx12<true>(f2, f3, out);
            return out;
        };
        return make_uint4(pack4(raw.x), pack4(raw.y), pack4(raw.z), pack4(raw.w));
#else
        (void)raw; (void)h; (void)chunk16; (void)w_scale;
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    }
};

} // namespace valinor::engine::kernels::device
