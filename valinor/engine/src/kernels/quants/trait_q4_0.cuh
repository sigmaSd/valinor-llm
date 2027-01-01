#pragma once

#include "kernels/wmma_adapter.cuh"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>

namespace valinor::engine::kernels::device {

struct TraitQ4_0 {
    static constexpr QuantId  kQuantId      = QuantId::Q4_0;
    static constexpr uint32_t kHeaderBytes  = 512u;
    static constexpr uint32_t kPayloadBytes = 4096u;
    static constexpr uint32_t kTileBytes    = 4608u;

    struct TileHeader {
        uint4 d_f16_u4; // 8 x uint16_t binary16 scales for the 8 x 32-elem blocks
    };

    struct Chunk32 {
        uint4 qs;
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
        const uint16_t bits = static_cast<uint16_t>(((sb & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u));
        return u16_f16_to_f32(bits);
    }

    __device__ static __forceinline__ Chunk32 load_chunk32(
        const uint8_t* __restrict__ tile_ptr,
        const TileHeader& h,
        uint32_t lane,
        uint32_t sb) {
        Chunk32 c{};
        const auto* payload = reinterpret_cast<const uint4*>(tile_ptr + kHeaderBytes);
        c.qs = payload[sb * 32u + lane];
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
        c.qs = load_u4_nt_dev(payload + sb * 32u + lane);
        c.d  = get_sb_scale(h, sb);
        return c;
    }

    __device__ static __forceinline__ void decode_u32_8_f16(
        uint32_t w,
        float d,
        _Float16* out8) {
        decode_u32_4bit_8_f16(w, d, -8.0f * d, out8);
    }

    __device__ static __forceinline__ void decode_half16_f16(
        const Chunk32& c,
        uint32_t half_idx,
        _Float16 out[16]) {
        const uint32_t w0 = (half_idx == 0u) ? c.qs.x : c.qs.z;
        const uint32_t w1 = (half_idx == 0u) ? c.qs.y : c.qs.w;
        decode_u32_8_f16(w0, c.d, out);
        decode_u32_8_f16(w1, c.d, out + 8u);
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
        const float    d        = get_sb_scale(h, sb);
        decode_u32_8_f16(q.x, d, out);
        decode_u32_8_f16(q.y, d, out + 8u);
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
        const float    d        = get_sb_scale(h, sb);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            out[i]      = static_cast<float>(static_cast<int32_t>((q.x >> (4u * i)) & 0x0Fu) - 8) * d;
            out[i + 8u] = static_cast<float>(static_cast<int32_t>((q.y >> (4u * i)) & 0x0Fu) - 8) * d;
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
            const uint4 qs = payload[sb * 32u + lane];
            const float d  = get_sb_scale(h, sb);
            const uint32_t words[4] = {qs.x, qs.y, qs.z, qs.w};
            float sum_qx = 0.0f;
            float sum_x  = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                float xv[8];
                load_x8_f32(x_f16, K, k_tile_base + sb * 32u + w * 8u, xv);
                const uint32_t pack = words[w];
                #pragma unroll
                for (uint32_t i = 0; i < 8u; ++i) {
                    const float qf = static_cast<float>((pack >> (4u * i)) & 0x0Fu);
                    sum_qx = fmaf(qf, xv[i], sum_qx);
                    sum_x += xv[i];
                }
            }
            acc = fmaf(d, fmaf(-8.0f, sum_x, sum_qx), acc);
        }
        return acc;
    }
};

} // namespace valinor::engine::kernels::device
