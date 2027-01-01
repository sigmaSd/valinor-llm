#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "kernels/quants/iq_tables.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace valinor::engine::kernels {

namespace {

[[nodiscard]] inline uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

[[nodiscard]] inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void write_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

// Public GGUF Q4_K / Q5_K 6-bit scale & min unpacking (8 sub-blocks of 32 elems).
inline void unpack_k4_scales_mins(
    const uint8_t scales[12],
    uint8_t out_sc[8],
    uint8_t out_m[8]) noexcept {
    for (int j = 0; j < 4; ++j) {
        out_sc[j] = static_cast<uint8_t>(scales[j] & 63u);
        out_m[j]  = static_cast<uint8_t>(scales[j + 4] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        out_sc[j] = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        out_m[j]  = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

void dequant_q4k_block(const uint8_t* blk, float* dst) noexcept {
    const float d    = f16_to_f32(read_le16(blk));
    const float dmin = f16_to_f32(read_le16(blk + 2));
    uint8_t sc[8];
    uint8_t m[8];
    unpack_k4_scales_mins(blk + 4, sc, m);
    const uint8_t* qs = blk + 16;

    for (int g = 0; g < 4; ++g) {
        const float d1 = d * static_cast<float>(sc[2 * g]);
        const float m1 = dmin * static_cast<float>(m[2 * g]);
        const float d2 = d * static_cast<float>(sc[2 * g + 1]);
        const float m2 = dmin * static_cast<float>(m[2 * g + 1]);
        const uint8_t* qg = qs + 32 * g;
        float* out_lo = dst + 64 * g;
        float* out_hi = out_lo + 32;
        for (int l = 0; l < 32; ++l) {
            out_lo[l] = std::fma(d1, static_cast<float>(qg[l] & 0x0Fu), -m1);
            out_hi[l] = std::fma(d2, static_cast<float>(qg[l] >> 4), -m2);
        }
    }
}

void dequant_q5k_block(const uint8_t* blk, float* dst) noexcept {
    const float d    = f16_to_f32(read_le16(blk));
    const float dmin = f16_to_f32(read_le16(blk + 2));
    uint8_t sc[8];
    uint8_t m[8];
    unpack_k4_scales_mins(blk + 4, sc, m);
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;

    for (int g = 0; g < 4; ++g) {
        const float d1 = d * static_cast<float>(sc[2 * g]);
        const float m1 = dmin * static_cast<float>(m[2 * g]);
        const float d2 = d * static_cast<float>(sc[2 * g + 1]);
        const float m2 = dmin * static_cast<float>(m[2 * g + 1]);
        const uint8_t bit_lo = static_cast<uint8_t>(1u << (2 * g));
        const uint8_t bit_hi = static_cast<uint8_t>(1u << (2 * g + 1));
        const uint8_t* qg = qs + 32 * g;
        float* out_lo = dst + 64 * g;
        float* out_hi = out_lo + 32;
        for (int l = 0; l < 32; ++l) {
            const uint32_t q1 = (qg[l] & 0x0Fu) + ((qh[l] & bit_lo) ? 16u : 0u);
            const uint32_t q2 = (qg[l] >> 4) + ((qh[l] & bit_hi) ? 16u : 0u);
            out_lo[l] = std::fma(d1, static_cast<float>(q1), -m1);
            out_hi[l] = std::fma(d2, static_cast<float>(q2), -m2);
        }
    }
}

void dequant_q6k_block(const uint8_t* blk, float* dst) noexcept {
    const uint8_t* ql     = blk;
    const uint8_t* qh     = blk + 128;
    const auto*    scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float    d      = f16_to_f32(read_le16(blk + 208));

    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql_p = ql + 64 * h;
        const uint8_t* qh_p = qh + 32 * h;
        const int8_t*  sc_p = scales + 8 * h;
        float*         out  = dst + 128 * h;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql_p[l] & 0x0Fu) | (((qh_p[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql_p[l + 32] & 0x0Fu) | (((qh_p[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3u) << 4)) - 32;
            out[l + 0]  = d * static_cast<float>(sc_p[is + 0]) * static_cast<float>(q1);
            out[l + 32] = d * static_cast<float>(sc_p[is + 2]) * static_cast<float>(q2);
            out[l + 64] = d * static_cast<float>(sc_p[is + 4]) * static_cast<float>(q3);
            out[l + 96] = d * static_cast<float>(sc_p[is + 6]) * static_cast<float>(q4);
        }
    }
}

// Doubled OCP E2M1 FP4 LUT shared by MXFP4 and NVFP4.
// Exact E2M1 = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6};
// paired with half-scale (e8m0_to_f32_half / ue4m3_to_f32_half) for exact FP32 reconstruction.
inline constexpr int8_t kFp4E2M1Doubled[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// Public GGUF Q3_K 12-byte packed 6-bit scale unpacking (16 signed scales in [-32, 31]).
inline void unpack_q3k_scales(const uint8_t scales[12], int8_t out_sc[16]) noexcept {
    const uint32_t w0 = read_le32(scales + 0u);
    const uint32_t w1 = read_le32(scales + 4u);
    const uint32_t w2 = read_le32(scales + 8u);
    const uint32_t words[4] = {
        (w0 & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4u),
        (w1 & 0x0F0F0F0Fu) | (((w2 >> 2u) & 0x03030303u) << 4u),
        ((w0 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 4u) & 0x03030303u) << 4u),
        ((w1 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 6u) & 0x03030303u) << 4u),
    };
    for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t u6 = (words[i >> 2u] >> ((i & 3u) * 8u)) & 0x3Fu;
        out_sc[i] = static_cast<int8_t>(static_cast<int32_t>(u6) - 32);
    }
}

void dequant_q2k_block(const uint8_t* blk, float* dst) noexcept {
    const uint8_t* scales = blk;
    const uint8_t* qs     = blk + 16u;
    const float    d      = f16_to_f32(read_le16(blk + 80u));
    const float    dmin   = f16_to_f32(read_le16(blk + 82u));

    for (uint32_t h = 0; h < 2u; ++h) {
        const uint8_t* q_half = qs + 32u * h;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t sb    = h * 4u + g;
            const uint32_t shift = g * 2u;
            const float    ds0   = d * static_cast<float>(scales[2u * sb] & 0x0Fu);
            const float    dm0   = dmin * static_cast<float>(scales[2u * sb] >> 4u);
            const float    ds1   = d * static_cast<float>(scales[2u * sb + 1u] & 0x0Fu);
            const float    dm1   = dmin * static_cast<float>(scales[2u * sb + 1u] >> 4u);
            float*         out   = dst + sb * 32u;
            for (uint32_t l = 0; l < 16u; ++l) {
                const uint32_t q0 = (q_half[l] >> shift) & 3u;
                const uint32_t q1 = (q_half[16u + l] >> shift) & 3u;
                out[l]       = std::fma(ds0, static_cast<float>(q0), -dm0);
                out[16u + l] = std::fma(ds1, static_cast<float>(q1), -dm1);
            }
        }
    }
}

void dequant_q3k_block(const uint8_t* blk, float* dst) noexcept {
    const uint8_t* hmask = blk;
    const uint8_t* qs    = blk + 32u;
    int8_t         sc[16];
    unpack_q3k_scales(blk + 96u, sc);
    const float    d     = f16_to_f32(read_le16(blk + 108u));

    for (uint32_t h = 0; h < 2u; ++h) {
        const uint8_t* q_half = qs + 32u * h;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t sb    = h * 4u + g;
            const uint32_t shift = g * 2u;
            const uint8_t  hbit  = static_cast<uint8_t>(1u << sb);
            const float    ds0   = d * static_cast<float>(sc[2u * sb]);
            const float    ds1   = d * static_cast<float>(sc[2u * sb + 1u]);
            float*         out   = dst + sb * 32u;
            for (uint32_t l = 0; l < 16u; ++l) {
                const uint32_t lo0 = (q_half[l] >> shift) & 3u;
                const uint32_t hi0 = (hmask[l] & hbit) ? 4u : 0u;
                const int32_t  q0  = static_cast<int32_t>(lo0 | hi0) - 4;
                out[l]             = ds0 * static_cast<float>(q0);

                const uint32_t lo1 = (q_half[16u + l] >> shift) & 3u;
                const uint32_t hi1 = (hmask[16u + l] & hbit) ? 4u : 0u;
                const int32_t  q1  = static_cast<int32_t>(lo1 | hi1) - 4;
                out[16u + l]       = ds1 * static_cast<float>(q1);
            }
        }
    }
}

void dequant_q2_0_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk));
    const uint8_t* qs = blk + 2u;
    for (uint32_t j = 0; j < 64u; ++j) {
        const uint32_t q = (qs[j >> 2u] >> (2u * (j & 3u))) & 3u;
        dst[j] = d * static_cast<float>(static_cast<int32_t>(q) - 1);
    }
}

void dequant_q4_0_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk));
    const uint8_t* qs = blk + 2u;
    for (uint32_t l = 0; l < 16u; ++l) {
        const int32_t q0 = static_cast<int32_t>(qs[l] & 0x0Fu) - 8;
        const int32_t q1 = static_cast<int32_t>(qs[l] >> 4u) - 8;
        dst[l]       = d * static_cast<float>(q0);
        dst[16u + l] = d * static_cast<float>(q1);
    }
}

void dequant_q5_0_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk));
    const uint32_t qh = read_le32(blk + 2u);
    const uint8_t* qs = blk + 6u;
    for (uint32_t l = 0; l < 16u; ++l) {
        const uint32_t q0 = (qs[l] & 0x0Fu) | (((qh >> l) & 1u) << 4u);
        const uint32_t q1 = (qs[l] >> 4u) | (((qh >> (16u + l)) & 1u) << 4u);
        dst[l]       = d * static_cast<float>(static_cast<int32_t>(q0) - 16);
        dst[16u + l] = d * static_cast<float>(static_cast<int32_t>(q1) - 16);
    }
}

void dequant_mxfp4_block(const uint8_t* blk, float* dst) noexcept {
    const float    d_half = e8m0_to_f32_half(blk[0]);
    const uint8_t* qs     = blk + 1u;
    for (uint32_t l = 0; l < 16u; ++l) {
        dst[l]       = d_half * static_cast<float>(kFp4E2M1Doubled[qs[l] & 0x0Fu]);
        dst[16u + l] = d_half * static_cast<float>(kFp4E2M1Doubled[qs[l] >> 4u]);
    }
}

void dequant_nvfp4_block(const uint8_t* blk, float* dst) noexcept {
    const uint8_t* d  = blk;
    const uint8_t* qs = blk + 4u;
    for (uint32_t s = 0; s < 4u; ++s) {
        const float    d_half = ue4m3_to_f32_half(d[s]);
        const uint8_t* qs_s   = qs + s * 8u;
        float*         out    = dst + s * 16u;
        for (uint32_t l = 0; l < 8u; ++l) {
            out[l]      = d_half * static_cast<float>(kFp4E2M1Doubled[qs_s[l] & 0x0Fu]);
            out[8u + l] = d_half * static_cast<float>(kFp4E2M1Doubled[qs_s[l] >> 4u]);
        }
    }
}

// Helper to repack 16 split-half GGUF nibble bytes (low -> 0..15, high -> 16..31)
// into 16 linear-K nibble bytes (dst[i] = q[2*i] | (q[2*i+1] << 4)).
inline void pack_split32_nibbles_linear(const uint8_t* qs_split, uint8_t* dst_linear) noexcept {
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint8_t lo0 = static_cast<uint8_t>(qs_split[2u * i] & 0x0Fu);
        const uint8_t lo1 = static_cast<uint8_t>(qs_split[2u * i + 1u] & 0x0Fu);
        dst_linear[i] = static_cast<uint8_t>(lo0 | (lo1 << 4u));

        const uint8_t hi0 = static_cast<uint8_t>(qs_split[2u * i] >> 4u);
        const uint8_t hi1 = static_cast<uint8_t>(qs_split[2u * i + 1u] >> 4u);
        dst_linear[8u + i] = static_cast<uint8_t>(hi0 | (hi1 << 4u));
    }
}

void repack_row_into_tile_q2k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header slab (640B): 32 x 4B [d_f16, dmin_f16] (128B) + 32 x 16B scales[16] (512B)
    std::memcpy(tile + lane * 4u, blk + 80u, 4u);
    std::memcpy(tile + 128u + lane * 16u, blk, 16u);

    // Payload slab (2048B @ offset 640): 8 sub-blocks of 32 cols x 32 lanes x 8B (uint2: 32 x 2-bit linear-K)
    const uint8_t* qs      = blk + 16u;
    uint8_t*       payload = tile + 640u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t h      = sb >> 2u;
        const uint32_t g      = sb & 3u;
        const uint32_t shift  = g * 2u;
        const uint8_t* q_half = qs + 32u * h;
        uint32_t       w0     = 0u;
        uint32_t       w1     = 0u;
        for (uint32_t l = 0; l < 16u; ++l) {
            w0 |= ((static_cast<uint32_t>(q_half[l] >> shift) & 3u) << (2u * l));
            w1 |= ((static_cast<uint32_t>(q_half[16u + l] >> shift) & 3u) << (2u * l));
        }
        uint8_t* dst = payload + (sb * 32u + lane) * 8u;
        write_le32(dst + 0u, w0);
        write_le32(dst + 4u, w1);
    }
}

void repack_row_into_tile_q3k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header slab (512B): 16B per lane [d_f16 (2B), 0 (2B), scales[12] (12B)]
    uint8_t* hdr = tile + lane * 16u;
    hdr[0] = blk[108u];
    hdr[1] = blk[109u];
    hdr[2] = 0u;
    hdr[3] = 0u;
    std::memcpy(hdr + 4u, blk + 96u, 12u);

    // Payload slab (3072B @ offset 512):
    //   ql_slab[8][32] x 8B (2048B @ offset 512)
    //   qh_slab[8][32] x 4B (1024B @ offset 2560)
    const uint8_t* hmask   = blk;
    const uint8_t* qs      = blk + 32u;
    uint8_t*       ql_slab = tile + 512u;
    uint8_t*       qh_slab = tile + 512u + 2048u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t h      = sb >> 2u;
        const uint32_t g      = sb & 3u;
        const uint32_t shift  = g * 2u;
        const uint8_t* q_half = qs + 32u * h;
        uint32_t       w0     = 0u;
        uint32_t       w1     = 0u;
        uint32_t       hm     = 0u;
        for (uint32_t l = 0; l < 16u; ++l) {
            w0 |= ((static_cast<uint32_t>(q_half[l] >> shift) & 3u) << (2u * l));
            w1 |= ((static_cast<uint32_t>(q_half[16u + l] >> shift) & 3u) << (2u * l));
            hm |= (((static_cast<uint32_t>(hmask[l]) >> sb) & 1u) << l);
            hm |= (((static_cast<uint32_t>(hmask[16u + l]) >> sb) & 1u) << (16u + l));
        }
        uint8_t* dst_ql = ql_slab + (sb * 32u + lane) * 8u;
        write_le32(dst_ql + 0u, w0);
        write_le32(dst_ql + 4u, w1);
        write_le32(qh_slab + (sb * 32u + lane) * 4u, hm);
    }
}

void repack_row_into_tile_q2_0(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (256B): 4 x uint16 d_f16 (8B per lane)
    // Payload slab (2048B @ offset 256): 8 sub-blocks of 32 cols x 32 lanes x 8B (linear-K 2-bit)
    uint8_t* hdr     = tile + lane * 8u;
    uint8_t* payload = tile + 256u;
    for (uint32_t b64 = 0; b64 < 4u; ++b64) {
        const uint32_t k_blk = col_start + b64 * 64u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 64u) * 18u;
            hdr[2u * b64]      = blk[0];
            hdr[2u * b64 + 1u] = blk[1];
            std::memcpy(payload + ((2u * b64) * 32u + lane) * 8u, blk + 2u, 8u);
            std::memcpy(payload + ((2u * b64 + 1u) * 32u + lane) * 8u, blk + 10u, 8u);
        }
    }
}

void repack_row_into_tile_q4_0(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (512B): 8 x uint16 d_f16 (16B per lane)
    // Payload slab (4096B @ offset 512): 8 sub-blocks x 32 lanes x 16B (linear-K nibbles)
    uint8_t* hdr     = tile + lane * 16u;
    uint8_t* payload = tile + 512u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 18u;
            hdr[2u * sb]      = blk[0];
            hdr[2u * sb + 1u] = blk[1];
            pack_split32_nibbles_linear(blk + 2u, payload + (sb * 32u + lane) * 16u);
        }
    }
}

void repack_row_into_tile_q5_0(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (512B): 8 x uint16 d_f16 (16B per lane)
    // Payload slab (5120B @ offset 512): qs[8][32] x 16B (4096B) + qh[8][32] x 4B (1024B)
    uint8_t* hdr     = tile + lane * 16u;
    uint8_t* qs_slab = tile + 512u;
    uint8_t* qh_slab = tile + 512u + 4096u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 22u;
            hdr[2u * sb]      = blk[0];
            hdr[2u * sb + 1u] = blk[1];
            std::memcpy(qh_slab + (sb * 32u + lane) * 4u, blk + 2u, 4u);
            pack_split32_nibbles_linear(blk + 6u, qs_slab + (sb * 32u + lane) * 16u);
        }
    }
}

void repack_row_into_tile_mxfp4(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (256B): 8 x uint8 e8m0 (8B per lane)
    // Payload slab (4096B @ offset 256): 8 sub-blocks x 32 lanes x 16B (linear-K E2M1 nibbles)
    uint8_t* hdr     = tile + lane * 8u;
    uint8_t* payload = tile + 256u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 17u;
            hdr[sb] = blk[0];
            pack_split32_nibbles_linear(blk + 1u, payload + (sb * 32u + lane) * 16u);
        }
    }
}

void repack_row_into_tile_nvfp4(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (512B): 16 x uint8 ue4m3 scales (16B per lane)
    // Payload slab (4096B @ offset 512): 8 pairs of 16-elem sub-blocks x 32 lanes x 16B (linear-K nibbles)
    uint8_t* hdr     = tile + lane * 16u;
    uint8_t* payload = tile + 512u;
    for (uint32_t b64 = 0; b64 < 4u; ++b64) {
        const uint32_t k_blk = col_start + b64 * 64u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 64u) * 36u;
            std::memcpy(hdr + b64 * 4u, blk, 4u);
            for (uint32_t p = 0; p < 2u; ++p) {
                const uint32_t pair = b64 * 2u + p;
                uint8_t* dst = payload + (pair * 32u + lane) * 16u;
                for (uint32_t half = 0; half < 2u; ++half) {
                    const uint8_t* qs_s  = blk + 4u + (p * 2u + half) * 8u;
                    uint8_t*       dst_s = dst + half * 8u;
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const uint8_t lo0 = static_cast<uint8_t>(qs_s[2u * i] & 0x0Fu);
                        const uint8_t lo1 = static_cast<uint8_t>(qs_s[2u * i + 1u] & 0x0Fu);
                        dst_s[i] = static_cast<uint8_t>(lo0 | (lo1 << 4u));

                        const uint8_t hi0 = static_cast<uint8_t>(qs_s[2u * i] >> 4u);
                        const uint8_t hi1 = static_cast<uint8_t>(qs_s[2u * i + 1u] >> 4u);
                        dst_s[4u + i] = static_cast<uint8_t>(hi0 | (hi1 << 4u));
                    }
                }
            }
        }
    }
}

void repack_row_into_tile_fp8(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (0B). Payload slab (8192B): 16 chunks x 32 lanes x 16B (16 x FP8 E4M3FN bytes)
    for (uint32_t c = 0; c < 16u; ++c) {
        uint8_t* dst = tile + (c * 32u + lane) * 16u;
        const uint32_t k0 = col_start + c * 16u;
        if (k0 + 16u <= cols) {
            std::memcpy(dst, row_src + k0, 16u);
        } else if (k0 < cols) {
            std::memcpy(dst, row_src + k0, cols - k0);
        }
    }
}

void dequant_q8_0_block(const uint8_t* blk, float* dst) noexcept {
    const float d = f16_to_f32(read_le16(blk));
    const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
    for (int i = 0; i < 32; ++i) {
        dst[i] = d * static_cast<float>(qs[i]);
    }
}

// Repack one row's 256-col tile contribution into a canonical 32x256 tile buffer.
void repack_row_into_tile_q4k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header slab (512B): 16B per lane [d_f16, dmin_f16, scales[12]]
    std::memcpy(tile + lane * 16u, blk, 16u);

    // Payload slab (4096B @ offset 512): 8 sub-blocks x 32 lanes x 16B (linear-K packed nibbles)
    const uint8_t* qs = blk + 16;
    uint8_t* payload = tile + 512u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t g     = sb >> 1u;
        const bool     is_hi = (sb & 1u) != 0;
        const uint8_t* qg    = qs + 32u * g;
        uint8_t*       dst   = payload + (sb * 32u + lane) * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint8_t q0 = is_hi ? static_cast<uint8_t>(qg[2u * i] >> 4)
                                     : static_cast<uint8_t>(qg[2u * i] & 0x0Fu);
            const uint8_t q1 = is_hi ? static_cast<uint8_t>(qg[2u * i + 1u] >> 4)
                                     : static_cast<uint8_t>(qg[2u * i + 1u] & 0x0Fu);
            dst[i] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

void repack_row_into_tile_q5k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header slab (512B): 16B per lane [d_f16, dmin_f16, scales[12]]
    std::memcpy(tile + lane * 16u, blk, 16u);

    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    uint8_t* qs_slab  = tile + 512u;
    uint8_t* qh_slab  = tile + 512u + 4096u;

    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t g     = sb >> 1u;
        const bool     is_hi = (sb & 1u) != 0;
        const uint8_t* qg    = qs + 32u * g;
        uint8_t*       dst_q = qs_slab + (sb * 32u + lane) * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint8_t q0 = is_hi ? static_cast<uint8_t>(qg[2u * i] >> 4)
                                     : static_cast<uint8_t>(qg[2u * i] & 0x0Fu);
            const uint8_t q1 = is_hi ? static_cast<uint8_t>(qg[2u * i + 1u] >> 4)
                                     : static_cast<uint8_t>(qg[2u * i + 1u] & 0x0Fu);
            dst_q[i] = static_cast<uint8_t>(q0 | (q1 << 4));
        }

        // Pack 32 high-bits for sub-block `sb` into one uint32_t bitmask.
        uint32_t mask = 0;
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t bit = (static_cast<uint32_t>(qh[l]) >> sb) & 1u;
            mask |= (bit << l);
        }
        write_le32(qh_slab + (sb * 32u + lane) * 4u, mask);
    }
}

void repack_row_into_tile_q6k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    const uint8_t* ql     = blk;
    const uint8_t* qh     = blk + 128;
    const uint8_t* scales = blk + 192;
    const float    d      = f16_to_f32(read_le16(blk + 208));

    // Header slab (640B): 32 x float d (128B) + 32 x 16B int8 scales (512B)
    write_le32(tile + lane * 4u, std::bit_cast<uint32_t>(d));
    std::memcpy(tile + 128u + lane * 16u, scales, 16u);

    // Extract all 256 unsigned 6-bit quants in linear-K order
    std::array<uint8_t, 256> u6{};
    for (uint32_t h = 0; h < 2u; ++h) {
        const uint8_t* ql_p = ql + 64u * h;
        const uint8_t* qh_p = qh + 32u * h;
        const uint32_t base = 128u * h;
        for (uint32_t l = 0; l < 32u; ++l) {
            u6[base + l + 0u]  = static_cast<uint8_t>((ql_p[l] & 0x0Fu) | (((qh_p[l] >> 0) & 3u) << 4));
            u6[base + l + 32u] = static_cast<uint8_t>((ql_p[l + 32u] & 0x0Fu) | (((qh_p[l] >> 2) & 3u) << 4));
            u6[base + l + 64u] = static_cast<uint8_t>((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3u) << 4));
            u6[base + l + 96u] = static_cast<uint8_t>((ql_p[l + 32u] >> 4) | (((qh_p[l] >> 6) & 3u) << 4));
        }
    }

    // Payload slab (6144B @ offset 640):
    //   ql_slab[8][32] x 16B (4096B @ offset 640)
    //   qh_slab[8][32] x 8B  (2048B @ offset 4736)
    uint8_t* ql_slab = tile + 640u;
    uint8_t* qh_slab = tile + 640u + 4096u;
    for (uint32_t pair = 0; pair < 8u; ++pair) {
        const uint32_t k0 = pair * 32u;
        uint8_t* dst_ql = ql_slab + (pair * 32u + lane) * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint8_t lo0 = static_cast<uint8_t>(u6[k0 + 2u * i] & 0x0Fu);
            const uint8_t lo1 = static_cast<uint8_t>(u6[k0 + 2u * i + 1u] & 0x0Fu);
            dst_ql[i] = static_cast<uint8_t>(lo0 | (lo1 << 4));
        }
        uint32_t w0 = 0;
        uint32_t w1 = 0;
        for (uint32_t i = 0; i < 16u; ++i) {
            w0 |= (static_cast<uint32_t>((u6[k0 + i] >> 4) & 3u) << (2u * i));
            w1 |= (static_cast<uint32_t>((u6[k0 + 16u + i] >> 4) & 3u) << (2u * i));
        }
        uint8_t* dst_qh = qh_slab + (pair * 32u + lane) * 8u;
        write_le32(dst_qh + 0u, w0);
        write_le32(dst_qh + 4u, w1);
    }
}

void repack_row_into_tile_q8_0(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (512B): 8 x uint16 d_f16 (16B per lane)
    // Payload slab (8192B @ offset 512): 16 chunks x 32 lanes x 16B int8
    uint8_t* hdr_dst = tile + lane * 16u;
    uint8_t* payload = tile + 512u;

    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 34u;
            hdr_dst[2u * sb]      = blk[0];
            hdr_dst[2u * sb + 1u] = blk[1];
            std::memcpy(payload + ((2u * sb) * 32u + lane) * 16u, blk + 2u, 16u);
            std::memcpy(payload + ((2u * sb + 1u) * 32u + lane) * 16u, blk + 18u, 16u);
        } else {
            hdr_dst[2u * sb]      = 0;
            hdr_dst[2u * sb + 1u] = 0;
            std::memset(payload + ((2u * sb) * 32u + lane) * 16u, 0, 16u);
            std::memset(payload + ((2u * sb + 1u) * 32u + lane) * 16u, 0, 16u);
        }
    }
}

void repack_row_into_tile_16bit(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (0B). Payload slab (16384B): 32 chunks x 32 lanes x 16B (8 x 16-bit elems)
    for (uint32_t c = 0; c < 32u; ++c) {
        uint8_t* dst = tile + (c * 32u + lane) * 16u;
        const uint32_t k0 = col_start + c * 8u;
        if (k0 + 8u <= cols) {
            std::memcpy(dst, row_src + k0 * 2u, 16u);
        } else {
            std::memset(dst, 0, 16u);
            if (k0 < cols) {
                const uint32_t rem = cols - k0;
                std::memcpy(dst, row_src + k0 * 2u, rem * 2u);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// WP 1B.1B — Clean-Room IQ* Reference Dequantizers & 32x256 Tile Repackers
// ---------------------------------------------------------------------------
inline void unpack_u6_16(const uint8_t scales[12], uint8_t out_sc[16]) noexcept {
    const uint32_t w0 = read_le32(scales + 0u);
    const uint32_t w1 = read_le32(scales + 4u);
    const uint32_t w2 = read_le32(scales + 8u);
    const uint32_t words[4] = {
        (w0 & 0x0F0F0F0Fu) | ((w2 & 0x03030303u) << 4u),
        (w1 & 0x0F0F0F0Fu) | (((w2 >> 2u) & 0x03030303u) << 4u),
        ((w0 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 4u) & 0x03030303u) << 4u),
        ((w1 >> 4u) & 0x0F0F0F0Fu) | (((w2 >> 6u) & 0x03030303u) << 4u),
    };
    for (uint32_t i = 0; i < 16u; ++i) {
        out_sc[i] = static_cast<uint8_t>((words[i >> 2u] >> ((i & 3u) * 8u)) & 0x3Fu);
    }
}

void dequant_iq2_xxs_block(const uint8_t* blk, float* dst) noexcept {
    const float d = f16_to_f32(read_le16(blk));
    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const uint32_t aux0 = read_le32(blk + 2u + ib32 * 8u);
        const uint32_t aux1 = read_le32(blk + 6u + ib32 * 8u);
        const float    db   = d * (0.5f + static_cast<float>(aux1 >> 28u)) * 0.25f;
        for (uint32_t l = 0; l < 4u; ++l) {
            const uint64_t g     = iq_tables::kGridIq2Xxs[(aux0 >> (8u * l)) & 0xFFu];
            const uint8_t  signs = iq_tables::ksigns_iq2xs((aux1 >> (7u * l)) & 0x7Fu);
            float*         out   = dst + ib32 * 32u + l * 8u;
            for (uint32_t j = 0; j < 8u; ++j) {
                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                out[j] = db * mag * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

void dequant_iq2_xs_block(const uint8_t* blk, float* dst) noexcept {
    const float    d      = f16_to_f32(read_le16(blk));
    const uint8_t* qs     = blk + 2u;
    const uint8_t* scales = blk + 66u;
    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4u)) * 0.25f;
        for (uint32_t l = 0; l < 4u; ++l) {
            const float    db    = (l < 2u) ? db0 : db1;
            const uint16_t word  = read_le16(qs + ib32 * 8u + l * 2u);
            const uint64_t g     = iq_tables::kGridIq2Xs[word & 511u];
            const uint8_t  signs = iq_tables::ksigns_iq2xs(word >> 9u);
            float*         out   = dst + ib32 * 32u + l * 8u;
            for (uint32_t j = 0; j < 8u; ++j) {
                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                out[j] = db * mag * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

void dequant_iq2_s_block(const uint8_t* blk, float* dst) noexcept {
    const float    d          = f16_to_f32(read_le16(blk));
    const uint8_t* qs_lo      = blk + 2u;
    const uint8_t* signs_base = blk + 34u;
    const uint8_t* qh         = blk + 66u;
    const uint8_t* scales     = blk + 74u;
    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4u)) * 0.25f;
        for (uint32_t l = 0; l < 4u; ++l) {
            const float    db  = (l < 2u) ? db0 : db1;
            const uint32_t idx = static_cast<uint32_t>(qs_lo[ib32 * 4u + l]) |
                                 (((static_cast<uint32_t>(qh[ib32]) >> (2u * l)) & 3u) << 8u);
            const uint64_t g   = iq_tables::kGridIq2S[idx];
            const uint8_t  s   = signs_base[ib32 * 4u + l];
            float*         out = dst + ib32 * 32u + l * 8u;
            for (uint32_t j = 0; j < 8u; ++j) {
                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                out[j] = db * mag * ((s & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

void dequant_iq2_m_block(const uint8_t* blk, float* dst) noexcept {
    const float    d          = f16_to_f32(read_le16(blk));
    const uint8_t* qs_lo      = blk + 2u;
    const uint8_t* signs_base = blk + 34u;
    const uint8_t* qh         = blk + 66u;
    uint8_t        sc6[16];
    unpack_u6_16(blk + 74u, sc6);
    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(sc6[2u * ib32])) * 0.125f;
        const float db1 = d * (0.5f + static_cast<float>(sc6[2u * ib32 + 1u])) * 0.125f;
        for (uint32_t l = 0; l < 4u; ++l) {
            const float    db  = (l < 2u) ? db0 : db1;
            const uint32_t idx = static_cast<uint32_t>(qs_lo[ib32 * 4u + l]) |
                                 (((static_cast<uint32_t>(qh[ib32]) >> (2u * l)) & 3u) << 8u);
            const uint64_t g   = iq_tables::kGridIq2S[idx];
            const uint8_t  s   = signs_base[ib32 * 4u + l];
            float*         out = dst + ib32 * 32u + l * 8u;
            for (uint32_t j = 0; j < 8u; ++j) {
                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                out[j] = db * mag * ((s & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

void dequant_iq3_xxs_block(const uint8_t* blk, float* dst) noexcept {
    const float    d        = f16_to_f32(read_le16(blk));
    const uint8_t* qs       = blk + 2u;
    const uint8_t* aux_base = blk + 66u;
    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const uint32_t aux32 = read_le32(aux_base + ib32 * 4u);
        const float    db    = d * (0.5f + static_cast<float>(aux32 >> 28u)) * 0.5f;
        for (uint32_t l = 0; l < 4u; ++l) {
            const uint32_t g1    = iq_tables::kGridIq3Xxs[qs[ib32 * 8u + 2u * l]];
            const uint32_t g2    = iq_tables::kGridIq3Xxs[qs[ib32 * 8u + 2u * l + 1u]];
            const uint8_t  signs = iq_tables::ksigns_iq2xs((aux32 >> (7u * l)) & 0x7Fu);
            float*         out   = dst + ib32 * 32u + l * 8u;
            for (uint32_t j = 0; j < 4u; ++j) {
                out[j]      = db * static_cast<float>((g1 >> (8u * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
                out[j + 4u] = db * static_cast<float>((g2 >> (8u * j)) & 0xFFu) * ((signs & (1u << (j + 4u))) ? -1.0f : 1.0f);
            }
        }
    }
}

void dequant_iq3_s_block(const uint8_t* blk, float* dst) noexcept {
    const float    d      = f16_to_f32(read_le16(blk));
    const uint8_t* qs     = blk + 2u;
    const uint8_t* qh     = blk + 66u;
    const uint8_t* signs  = blk + 74u;
    const uint8_t* scales = blk + 106u;
    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const uint32_t sc4  = ((ib32 & 1u) == 0u) ? (scales[ib32 >> 1u] & 0x0Fu) : (scales[ib32 >> 1u] >> 4u);
        const float    db   = d * static_cast<float>(1u + 2u * sc4);
        const uint32_t qh_b = qh[ib32];
        for (uint32_t l = 0; l < 4u; ++l) {
            const uint32_t idx1 = static_cast<uint32_t>(qs[ib32 * 8u + 2u * l]) |
                                  (((qh_b >> (2u * l)) & 1u) << 8u);
            const uint32_t idx2 = static_cast<uint32_t>(qs[ib32 * 8u + 2u * l + 1u]) |
                                  (((qh_b >> (2u * l + 1u)) & 1u) << 8u);
            const uint32_t g1   = iq_tables::kGridIq3S[idx1];
            const uint32_t g2   = iq_tables::kGridIq3S[idx2];
            const uint8_t  s    = signs[ib32 * 4u + l];
            float*         out  = dst + ib32 * 32u + l * 8u;
            for (uint32_t j = 0; j < 4u; ++j) {
                out[j]      = db * static_cast<float>((g1 >> (8u * j)) & 0xFFu) * ((s & (1u << j)) ? -1.0f : 1.0f);
                out[j + 4u] = db * static_cast<float>((g2 >> (8u * j)) & 0xFFu) * ((s & (1u << (j + 4u))) ? -1.0f : 1.0f);
            }
        }
    }
}

void dequant_iq3_k_block(const uint8_t* blk, float* dst) noexcept {
    const float    d        = f16_to_f32(read_le16(blk + 0u));
    const uint16_t extra    = read_le16(blk + 2u);
    const uint16_t scales_h = read_le16(blk + 4u);
    const uint8_t* scales_l = blk + 6u;
    const uint8_t* qs       = blk + 14u;
    const uint8_t* qh       = blk + 78u;
    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const uint8_t* qs_ptr  = qs + 32u * (ib32 >> 2u);
        const uint32_t shift_l = 2u * (ib32 & 3u);
        const uint32_t shift_h = ib32;
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint32_t ib   = 2u * ib32 + h;
            const uint32_t mag  = (scales_l[ib32] >> (4u * h)) & 0x0Fu;
            const int32_t  sign = ((scales_h >> ib) & 1u) ? -1 : 1;
            const float    dl   = d * static_cast<float>(static_cast<int32_t>(2u * mag + 1u) * sign);
            const int8_t*  lut  = ((extra >> ib) & 1u) ? (iq_tables::kValuesIq3Nl + 8) : iq_tables::kValuesIq3Nl;
            for (uint32_t j = 16u * h; j < 16u * h + 16u; ++j) {
                const uint32_t q = ((qs_ptr[j] >> shift_l) & 3u) | (((qh[j] >> shift_h) & 1u) << 2u);
                dst[ib32 * 32u + j] = dl * static_cast<float>(lut[q]);
            }
        }
    }
}

void dequant_iq3_ks_block(const uint8_t* blk, float* dst) noexcept {
    const float    d      = f16_to_f32(read_le16(blk + 0u));
    const uint16_t extra  = read_le16(blk + 2u);
    const uint8_t* scales = blk + 4u;
    const uint8_t* qs     = blk + 8u;
    const uint8_t* qh     = blk + 72u;
    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const uint8_t* qs_ptr  = qs + 32u * (ib32 >> 2u);
        const uint32_t shift_l = 2u * (ib32 & 3u);
        const uint32_t shift_h = ib32;
        const int32_t  ls      = static_cast<int32_t>(((scales[ib32 & 3u] >> (4u * (ib32 >> 2u))) & 0x0Fu) |
                                                      (((extra >> ib32) & 1u) << 4u)) - 16;
        const float    dl      = d * static_cast<float>(ls);
        const int8_t*  lut     = ((extra >> (8u + ib32)) & 1u) ? (iq_tables::kValuesIq3Nl + 8) : iq_tables::kValuesIq3Nl;
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint32_t q = ((qs_ptr[j] >> shift_l) & 3u) | (((qh[j] >> shift_h) & 1u) << 2u);
            dst[ib32 * 32u + j] = dl * static_cast<float>(lut[q]);
        }
    }
}

void dequant_iq4_nl_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk));
    const uint8_t* qs = blk + 2u;
    for (uint32_t j = 0; j < 16u; ++j) {
        dst[j]       = d * static_cast<float>(iq_tables::kValuesIq4Nl[qs[j] & 0x0Fu]);
        dst[j + 16u] = d * static_cast<float>(iq_tables::kValuesIq4Nl[qs[j] >> 4u]);
    }
}

void dequant_iq4_xs_block(const uint8_t* blk, float* dst) noexcept {
    const float    d        = f16_to_f32(read_le16(blk));
    const uint16_t scales_h = read_le16(blk + 2u);
    const uint8_t* scales_l = blk + 4u;
    const uint8_t* qs       = blk + 8u;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const uint32_t ls = ((scales_l[ib >> 1u] >> (4u * (ib & 1u))) & 0x0Fu) |
                            (((scales_h >> (2u * ib)) & 3u) << 4u);
        const float dl = d * static_cast<float>(static_cast<int32_t>(ls) - 32);
        for (uint32_t j = 0; j < 16u; ++j) {
            dst[ib * 32u + j]       = dl * static_cast<float>(iq_tables::kValuesIq4Nl[qs[ib * 16u + j] & 0x0Fu]);
            dst[ib * 32u + j + 16u] = dl * static_cast<float>(iq_tables::kValuesIq4Nl[qs[ib * 16u + j] >> 4u]);
        }
    }
}

void dequant_iq4_k_block(const uint8_t* blk, float* dst) noexcept {
    const float    d        = f16_to_f32(read_le16(blk));
    const uint16_t extra    = read_le16(blk + 2u);
    const uint8_t* scales_h = blk + 4u;
    const uint8_t* scales_l = blk + 8u;
    const uint8_t* qs       = blk + 16u;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const uint32_t sh   = scales_h[ib >> 1u] >> (4u * (ib & 1u));
        const int32_t  ls1  = static_cast<int32_t>((scales_l[ib] & 0x0Fu) | ((sh << 4u) & 0x30u)) - 32;
        const int32_t  ls2  = static_cast<int32_t>((scales_l[ib] >> 4u) | ((sh << 2u) & 0x30u)) - 32;
        const float    dl1  = d * static_cast<float>(ls1);
        const float    dl2  = d * static_cast<float>(ls2);
        const int8_t*  lut1 = ((extra >> (2u * ib)) & 1u) ? (iq_tables::kValuesIq4K + 16) : iq_tables::kValuesIq4K;
        const int8_t*  lut2 = ((extra >> (2u * ib + 1u)) & 1u) ? (iq_tables::kValuesIq4K + 16) : iq_tables::kValuesIq4K;
        for (uint32_t j = 0; j < 16u; ++j) {
            dst[ib * 32u + j]       = dl1 * static_cast<float>(lut1[qs[ib * 16u + j] & 0x0Fu]);
            dst[ib * 32u + j + 16u] = dl2 * static_cast<float>(lut2[qs[ib * 16u + j] >> 4u]);
        }
    }
}

void dequant_iq4_ks_block(const uint8_t* blk, float* dst) noexcept {
    const float    d      = std::bit_cast<float>(read_le32(blk));
    const uint8_t* scales = blk + 4u;
    const uint8_t* qs     = blk + 12u;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const uint8_t sb  = scales[ib];
        const int8_t* lut = (sb & 1u) ? (iq_tables::kValuesIq4K + 16) : iq_tables::kValuesIq4K;
        const int32_t ls  = static_cast<int32_t>(sb & 254u) - 127;
        const float   dl  = d * static_cast<float>(ls);
        for (uint32_t j = 0; j < 16u; ++j) {
            dst[ib * 32u + j]       = dl * static_cast<float>(lut[qs[ib * 16u + j] & 0x0Fu]);
            dst[ib * 32u + j + 16u] = dl * static_cast<float>(lut[qs[ib * 16u + j] >> 4u]);
        }
    }
}

void dequant_iq5_k_block(const uint8_t* blk, float* dst) noexcept {
    const float    d        = f16_to_f32(read_le16(blk));
    const uint16_t extra    = read_le16(blk + 2u);
    const uint8_t* scales_h = blk + 4u;
    const uint8_t* scales_l = blk + 8u;
    const uint8_t* qs       = blk + 16u;
    const uint8_t* qh       = blk + 144u;
    for (uint32_t ib64 = 0; ib64 < 4u; ++ib64) {
        const uint32_t sh   = scales_h[ib64];
        const int32_t  ls1  = static_cast<int32_t>((scales_l[2u * ib64] & 0x0Fu) | ((sh << 4u) & 0x30u)) - 32;
        const int32_t  ls2  = static_cast<int32_t>((scales_l[2u * ib64] >> 4u) | ((sh << 2u) & 0x30u)) - 32;
        const int32_t  ls3  = static_cast<int32_t>((scales_l[2u * ib64 + 1u] & 0x0Fu) | ((sh >> 0u) & 0x30u)) - 32;
        const int32_t  ls4  = static_cast<int32_t>((scales_l[2u * ib64 + 1u] >> 4u) | ((sh >> 2u) & 0x30u)) - 32;
        const float    dl1  = d * static_cast<float>(ls1);
        const float    dl2  = d * static_cast<float>(ls2);
        const float    dl3  = d * static_cast<float>(ls3);
        const float    dl4  = d * static_cast<float>(ls4);
        const int8_t*  lut1 = ((extra >> (4u * ib64 + 0u)) & 1u) ? (iq_tables::kValuesIq5Nl + 32) : iq_tables::kValuesIq5Nl;
        const int8_t*  lut2 = ((extra >> (4u * ib64 + 1u)) & 1u) ? (iq_tables::kValuesIq5Nl + 32) : iq_tables::kValuesIq5Nl;
        const int8_t*  lut3 = ((extra >> (4u * ib64 + 2u)) & 1u) ? (iq_tables::kValuesIq5Nl + 32) : iq_tables::kValuesIq5Nl;
        const int8_t*  lut4 = ((extra >> (4u * ib64 + 3u)) & 1u) ? (iq_tables::kValuesIq5Nl + 32) : iq_tables::kValuesIq5Nl;
        const uint32_t shift  = 2u * ib64;
        const uint8_t* qs_ptr = qs + 32u * ib64;
        float*         out    = dst + 64u * ib64;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t q1 = (qs_ptr[j] & 0x0Fu) | (((qh[j] >> shift) & 1u) << 4u);
            const uint32_t q2 = (qs_ptr[j + 16u] & 0x0Fu) | (((qh[j + 16u] >> shift) & 1u) << 4u);
            const uint32_t q3 = (qs_ptr[j] >> 4u) | (((qh[j] >> shift) & 2u) << 3u);
            const uint32_t q4 = (qs_ptr[j + 16u] >> 4u) | (((qh[j + 16u] >> shift) & 2u) << 3u);
            out[j + 0u]  = dl1 * static_cast<float>(lut1[q1]);
            out[j + 16u] = dl2 * static_cast<float>(lut2[q2]);
            out[j + 32u] = dl3 * static_cast<float>(lut3[q3]);
            out[j + 48u] = dl4 * static_cast<float>(lut4[q4]);
        }
    }
}

void dequant_iq6_k_block(const uint8_t* blk, float* dst) noexcept {
    const float    d      = f16_to_f32(read_le16(blk));
    const uint16_t extra  = read_le16(blk + 2u);
    const auto*    scales = reinterpret_cast<const int8_t*>(blk + 4u);
    const uint8_t* qs     = blk + 20u;
    const uint8_t* qh     = blk + 148u;
    for (uint32_t ib64 = 0; ib64 < 4u; ++ib64) {
        const float    dl1    = d * static_cast<float>(scales[4u * ib64 + 0u]);
        const float    dl2    = d * static_cast<float>(scales[4u * ib64 + 1u]);
        const float    dl3    = d * static_cast<float>(scales[4u * ib64 + 2u]);
        const float    dl4    = d * static_cast<float>(scales[4u * ib64 + 3u]);
        const int8_t*  lut1   = ((extra >> (4u * ib64 + 0u)) & 1u) ? (iq_tables::kValuesIq6Nl + 64) : iq_tables::kValuesIq6Nl;
        const int8_t*  lut2   = ((extra >> (4u * ib64 + 1u)) & 1u) ? (iq_tables::kValuesIq6Nl + 64) : iq_tables::kValuesIq6Nl;
        const int8_t*  lut3   = ((extra >> (4u * ib64 + 2u)) & 1u) ? (iq_tables::kValuesIq6Nl + 64) : iq_tables::kValuesIq6Nl;
        const int8_t*  lut4   = ((extra >> (4u * ib64 + 3u)) & 1u) ? (iq_tables::kValuesIq6Nl + 64) : iq_tables::kValuesIq6Nl;
        const uint8_t* qh_ptr = qh + 32u * (ib64 >> 1u);
        const uint32_t shift  = 4u * (ib64 & 1u);
        const uint8_t* qs_ptr = qs + 32u * ib64;
        float*         out    = dst + 64u * ib64;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t q1 = (qs_ptr[j] & 0x0Fu) | (((qh_ptr[j] >> shift) & 0x03u) << 4u);
            const uint32_t q2 = (qs_ptr[j + 16u] & 0x0Fu) | (((qh_ptr[j + 16u] >> shift) & 0x03u) << 4u);
            const uint32_t q3 = (qs_ptr[j] >> 4u) | (((qh_ptr[j] >> shift) & 0x0Cu) << 2u);
            const uint32_t q4 = (qs_ptr[j + 16u] >> 4u) | (((qh_ptr[j + 16u] >> shift) & 0x0Cu) << 2u);
            out[j + 0u]  = dl1 * static_cast<float>(lut1[q1]);
            out[j + 16u] = dl2 * static_cast<float>(lut2[q2]);
            out[j + 32u] = dl3 * static_cast<float>(lut3[q3]);
            out[j + 48u] = dl4 * static_cast<float>(lut4[q4]);
        }
    }
}

void repack_row_into_tile_iq2_xxs(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (128B): 32 x float d
    // Payload (2048B @ 128): 8 sub-blocks x 32 lanes x 8B [aux0, aux1]
    const float d = f16_to_f32(read_le16(blk));
    write_le32(tile + lane * 4u, std::bit_cast<uint32_t>(d));
    uint8_t* payload = tile + 128u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        std::memcpy(payload + (sb * 32u + lane) * 8u, blk + 2u + sb * 8u, 8u);
    }
}

void repack_row_into_tile_iq2_xs(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (384B): 32 x float d (128B) + 32 x 8B scales (256B)
    // Payload (2048B @ 384): 8 sub-blocks x 32 lanes x 8B (4 x uint16 qs)
    const float d = f16_to_f32(read_le16(blk));
    write_le32(tile + lane * 4u, std::bit_cast<uint32_t>(d));
    std::memcpy(tile + 128u + lane * 8u, blk + 66u, 8u);
    uint8_t* payload = tile + 384u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        std::memcpy(payload + (sb * 32u + lane) * 8u, blk + 2u + sb * 8u, 8u);
    }
}

void repack_row_into_tile_iq2_s(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (384B): 32 x float d (128B) + 32 x 8B scales (256B)
    // Payload (2304B @ 384): qs_lo[8][32]x4B (1024B) + signs[8][32]x4B (1024B) + qh[8][32]x1B (256B)
    const float d = f16_to_f32(read_le16(blk));
    write_le32(tile + lane * 4u, std::bit_cast<uint32_t>(d));
    std::memcpy(tile + 128u + lane * 8u, blk + 74u, 8u);
    uint8_t* qs_lo_slab = tile + 384u;
    uint8_t* signs_slab = tile + 384u + 1024u;
    uint8_t* qh_slab    = tile + 384u + 2048u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        std::memcpy(qs_lo_slab + (sb * 32u + lane) * 4u, blk + 2u + sb * 4u, 4u);
        std::memcpy(signs_slab + (sb * 32u + lane) * 4u, blk + 34u + sb * 4u, 4u);
        qh_slab[sb * 32u + lane] = blk[66u + sb];
    }
}

void repack_row_into_tile_iq2_m(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (512B): 32 x 16B [d_f16 (2B), 0 (2B), scales[12] (12B)]
    // Payload (2304B @ 512): qs_lo[8][32]x4B (1024B) + signs[8][32]x4B (1024B) + qh[8][32]x1B (256B)
    uint8_t* hdr = tile + lane * 16u;
    hdr[0] = blk[0];
    hdr[1] = blk[1];
    hdr[2] = 0u;
    hdr[3] = 0u;
    std::memcpy(hdr + 4u, blk + 74u, 12u);
    uint8_t* qs_lo_slab = tile + 512u;
    uint8_t* signs_slab = tile + 512u + 1024u;
    uint8_t* qh_slab    = tile + 512u + 2048u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        std::memcpy(qs_lo_slab + (sb * 32u + lane) * 4u, blk + 2u + sb * 4u, 4u);
        std::memcpy(signs_slab + (sb * 32u + lane) * 4u, blk + 34u + sb * 4u, 4u);
        qh_slab[sb * 32u + lane] = blk[66u + sb];
    }
}

void repack_row_into_tile_iq3_xxs(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (128B): 32 x float d
    // Payload (3072B @ 128): qs[8][32]x8B (2048B) + aux32[8][32]x4B (1024B)
    const float d = f16_to_f32(read_le16(blk));
    write_le32(tile + lane * 4u, std::bit_cast<uint32_t>(d));
    uint8_t* qs_slab  = tile + 128u;
    uint8_t* aux_slab = tile + 128u + 2048u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        std::memcpy(qs_slab + (sb * 32u + lane) * 8u, blk + 2u + sb * 8u, 8u);
        std::memcpy(aux_slab + (sb * 32u + lane) * 4u, blk + 66u + sb * 4u, 4u);
    }
}

void repack_row_into_tile_iq3_s(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (512B): 32 x 16B [float d (4B), scales[4] (4B), qh[8] (8B)] — single 128-bit load per tile!
    // Payload (3072B @ 512): qs[8][32]x8B (2048B) + signs[8][32]x4B (1024B)
    const float d = f16_to_f32(read_le16(blk));
    uint8_t* hdr = tile + lane * 16u;
    write_le32(hdr, std::bit_cast<uint32_t>(d));
    std::memcpy(hdr + 4u, blk + 106u, 4u);
    std::memcpy(hdr + 8u, blk + 66u, 8u);
    uint8_t* qs_slab    = tile + 512u;
    uint8_t* signs_slab = tile + 512u + 2048u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        std::memcpy(qs_slab + (sb * 32u + lane) * 8u, blk + 2u + sb * 8u, 8u);
        std::memcpy(signs_slab + (sb * 32u + lane) * 4u, blk + 74u + sb * 4u, 4u);
    }
}

// Helper to pack 2-bit qs[64] + 1-bit qh[32] (shared by IQ3_K and IQ3_KS/IQ3_XS) into
// linear-K ql_slab[8][32]x8B (2048B) + qh_slab[8][32]x4B (1024B).
inline void pack_iq3k_payload_linear(
    const uint8_t* qs,
    const uint8_t* qh,
    uint8_t* ql_slab,
    uint8_t* qh_slab,
    uint32_t lane) noexcept {
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint8_t* qs_ptr  = qs + 32u * (sb >> 2u);
        const uint32_t shift_l = 2u * (sb & 3u);
        uint32_t       w0      = 0u;
        uint32_t       w1      = 0u;
        uint32_t       hm      = 0u;
        for (uint32_t l = 0; l < 16u; ++l) {
            w0 |= ((static_cast<uint32_t>(qs_ptr[l] >> shift_l) & 3u) << (2u * l));
            w1 |= ((static_cast<uint32_t>(qs_ptr[16u + l] >> shift_l) & 3u) << (2u * l));
            hm |= (((static_cast<uint32_t>(qh[l]) >> sb) & 1u) << l);
            hm |= (((static_cast<uint32_t>(qh[16u + l]) >> sb) & 1u) << (16u + l));
        }
        uint8_t* dst_ql = ql_slab + (sb * 32u + lane) * 8u;
        write_le32(dst_ql + 0u, w0);
        write_le32(dst_ql + 4u, w1);
        write_le32(qh_slab + (sb * 32u + lane) * 4u, hm);
    }
}

void repack_row_into_tile_iq3_k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (512B): 32 x 16B [d_f16 (2B), extra (2B), scales_h (2B), pad (2B), scales_l[8] (8B)]
    // Payload (3072B @ 512): ql_slab[8][32]x8B (2048B) + qh_slab[8][32]x4B (1024B)
    uint8_t* hdr = tile + lane * 16u;
    std::memcpy(hdr + 0u, blk + 0u, 6u);
    hdr[6] = 0u;
    hdr[7] = 0u;
    std::memcpy(hdr + 8u, blk + 6u, 8u);
    pack_iq3k_payload_linear(blk + 14u, blk + 78u, tile + 512u, tile + 512u + 2048u, lane);
}

void repack_row_into_tile_iq3_ks(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (256B): 32 x 8B [d_f16 (2B), extra (2B), scales[4] (4B)]
    // Payload (3072B @ 256): ql_slab[8][32]x8B (2048B) + qh_slab[8][32]x4B (1024B)
    std::memcpy(tile + lane * 8u, blk, 8u);
    pack_iq3k_payload_linear(blk + 8u, blk + 72u, tile + 256u, tile + 256u + 2048u, lane);
}

void repack_row_into_tile_iq4_nl(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Identical layout to Q4_0: Header (512B = 8 x f16 d), Payload (4096B @ 512 = linear-K nibbles)
    repack_row_into_tile_q4_0(row_src, col_start, cols, tile, lane);
}

void repack_row_into_tile_iq4_xs(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (256B): 32 x 8B [d_f16 (2B), scales_h (2B), scales_l[4] (4B)]
    // Payload (4096B @ 256): 8 sub-blocks x 32 lanes x 16B (linear-K nibbles)
    std::memcpy(tile + lane * 8u, blk, 8u);
    uint8_t* payload = tile + 256u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        pack_split32_nibbles_linear(blk + 8u + sb * 16u, payload + (sb * 32u + lane) * 16u);
    }
}

void repack_row_into_tile_iq4_k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (512B): 32 x 16B [d_f16 (2B), extra (2B), scales_h[4] (4B), scales_l[8] (8B)]
    // Payload (4096B @ 512): 8 sub-blocks x 32 lanes x 16B (linear-K nibbles)
    std::memcpy(tile + lane * 16u, blk, 16u);
    uint8_t* payload = tile + 512u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        pack_split32_nibbles_linear(blk + 16u + sb * 16u, payload + (sb * 32u + lane) * 16u);
    }
}

void repack_row_into_tile_iq4_ks(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (512B): 32 x 16B [d_f32 (4B), scales[8] (8B), pad (4B)] -> 256B-aligned tiles!
    // Payload (4096B @ 512): 8 sub-blocks x 32 lanes x 16B (linear-K nibbles)
    uint8_t* hdr = tile + lane * 16u;
    std::memcpy(hdr, blk, 12u);
    std::memset(hdr + 12u, 0, 4u);
    uint8_t* payload = tile + 512u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        pack_split32_nibbles_linear(blk + 12u + sb * 16u, payload + (sb * 32u + lane) * 16u);
    }
}

void repack_row_into_tile_iq5_k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (512B): 32 x 16B [d_f16 (2B), extra (2B), scales_h[4] (4B), scales_l[8] (8B)]
    // Payload (5120B @ 512): qs_slab[8][32]x16B (4096B) + qh_slab[8][32]x4B (1024B)
    std::memcpy(tile + lane * 16u, blk, 16u);
    const uint8_t* qs      = blk + 16u;
    const uint8_t* qh      = blk + 144u;
    uint8_t*       qs_slab = tile + 512u;
    uint8_t*       qh_slab = tile + 512u + 4096u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t ib64   = sb >> 1u;
        const bool     is_hi  = (sb & 1u) != 0u;
        const uint8_t* qs_ptr = qs + 32u * ib64;
        uint8_t*       dst_q  = qs_slab + (sb * 32u + lane) * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint8_t q0 = is_hi ? static_cast<uint8_t>(qs_ptr[2u * i] >> 4u)
                                     : static_cast<uint8_t>(qs_ptr[2u * i] & 0x0Fu);
            const uint8_t q1 = is_hi ? static_cast<uint8_t>(qs_ptr[2u * i + 1u] >> 4u)
                                     : static_cast<uint8_t>(qs_ptr[2u * i + 1u] & 0x0Fu);
            dst_q[i] = static_cast<uint8_t>(q0 | (q1 << 4u));
        }
        uint32_t mask = 0u;
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t bit = (static_cast<uint32_t>(qh[l]) >> sb) & 1u;
            mask |= (bit << l);
        }
        write_le32(qh_slab + (sb * 32u + lane) * 4u, mask);
    }
}

void repack_row_into_tile_iq6_k(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (640B): 32 x 4B [d_f16 (2B), extra (2B)] (128B) + 32 x 16B int8 scales (512B)
    // Payload (6144B @ 640): ql_slab[8][32]x16B (4096B) + qh_slab[8][32]x8B (2048B)
    std::memcpy(tile + lane * 4u, blk + 0u, 4u);
    std::memcpy(tile + 128u + lane * 16u, blk + 4u, 16u);
    const uint8_t* qs      = blk + 20u;
    const uint8_t* qh      = blk + 148u;
    uint8_t*       ql_slab = tile + 640u;
    uint8_t*       qh_slab = tile + 640u + 4096u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t ib64   = sb >> 1u;
        const bool     is_hi  = (sb & 1u) != 0u;
        const uint8_t* qs_ptr = qs + 32u * ib64;
        const uint8_t* qh_ptr = qh + 32u * (ib64 >> 1u);
        const uint32_t qh_sh  = 4u * (ib64 & 1u) + (is_hi ? 2u : 0u);
        uint8_t*       dst_ql = ql_slab + (sb * 32u + lane) * 16u;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint8_t lo0 = is_hi ? static_cast<uint8_t>(qs_ptr[2u * i] >> 4u)
                                      : static_cast<uint8_t>(qs_ptr[2u * i] & 0x0Fu);
            const uint8_t lo1 = is_hi ? static_cast<uint8_t>(qs_ptr[2u * i + 1u] >> 4u)
                                      : static_cast<uint8_t>(qs_ptr[2u * i + 1u] & 0x0Fu);
            dst_ql[i] = static_cast<uint8_t>(lo0 | (lo1 << 4u));
        }
        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        for (uint32_t i = 0; i < 16u; ++i) {
            w0 |= ((static_cast<uint32_t>(qh_ptr[i] >> qh_sh) & 3u) << (2u * i));
            w1 |= ((static_cast<uint32_t>(qh_ptr[16u + i] >> qh_sh) & 3u) << (2u * i));
        }
        uint8_t* dst_qh = qh_slab + (sb * 32u + lane) * 8u;
        write_le32(dst_qh + 0u, w0);
        write_le32(dst_qh + 4u, w1);
    }
}

// ---------------------------------------------------------------------------
// M1C Expansion — Clean-Room Q4_1, Q5_1, IQ1_S, IQ1_M Reference & Repackers
// ---------------------------------------------------------------------------
void dequant_q4_1_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk + 0u));
    const float    m  = f16_to_f32(read_le16(blk + 2u));
    const uint8_t* qs = blk + 4u;
    for (uint32_t j = 0; j < 16u; ++j) {
        dst[j]       = std::fma(static_cast<float>(qs[j] & 0x0Fu), d, m);
        dst[16u + j] = std::fma(static_cast<float>(qs[j] >> 4u), d, m);
    }
}

void dequant_q5_1_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk + 0u));
    const float    m  = f16_to_f32(read_le16(blk + 2u));
    const uint32_t qh = read_le32(blk + 4u);
    const uint8_t* qs = blk + 8u;
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t q0 = (qs[j] & 0x0Fu) | (((qh >> j) & 1u) << 4u);
        const uint32_t q1 = (qs[j] >> 4u) | (((qh >> (16u + j)) & 1u) << 4u);
        dst[j]       = std::fma(static_cast<float>(q0), d, m);
        dst[16u + j] = std::fma(static_cast<float>(q1), d, m);
    }
}

void dequant_iq1_s_block(const uint8_t* blk, float* dst) noexcept {
    const float    d  = f16_to_f32(read_le16(blk + 0u));
    const uint8_t* qs = blk + 2u;
    const uint8_t* qh = blk + 34u;
    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const uint16_t qhv   = read_le16(qh + ib * 2u);
        const float    dl    = d * static_cast<float>(2u * ((qhv >> 12u) & 7u) + 1u);
        const float    delta = (qhv & 0x8000u) ? -iq_tables::kIq1SDelta : iq_tables::kIq1SDelta;
        for (uint32_t l = 0; l < 4u; ++l) {
            const uint32_t idx    = static_cast<uint32_t>(qs[ib * 4u + l]) |
                                    (((static_cast<uint32_t>(qhv) >> (3u * l)) & 7u) << 8u);
            const uint16_t packed = iq_tables::kGridIq1SPacked[idx];
            float*         out    = dst + ib * 32u + l * 8u;
            for (uint32_t j = 0; j < 8u; ++j) {
                const int32_t gj = static_cast<int32_t>((packed >> (2u * j)) & 3u) - 1;
                out[j] = dl * (static_cast<float>(gj) + delta);
            }
        }
    }
}

void dequant_iq1_m_block(const uint8_t* blk, float* dst) noexcept {
    const uint8_t* qs = blk + 0u;
    const uint8_t* qh = blk + 32u;
    const uint16_t sc[4] = {
        read_le16(blk + 48u),
        read_le16(blk + 50u),
        read_le16(blk + 52u),
        read_le16(blk + 54u),
    };
    const uint16_t d_bits = static_cast<uint16_t>(
        (sc[0] >> 12u) | ((sc[1] >> 8u) & 0x00F0u) | ((sc[2] >> 4u) & 0x0F00u) | (sc[3] & 0xF000u));
    const float d = f16_to_f32(d_bits);

    for (uint32_t ib = 0; ib < 8u; ++ib) {
        const uint32_t sh  = 6u * (ib & 1u);
        const uint16_t scw = sc[ib >> 1u];
        const float    dl1 = d * static_cast<float>(2u * ((scw >> (sh + 0u)) & 7u) + 1u);
        const float    dl2 = d * static_cast<float>(2u * ((scw >> (sh + 3u)) & 7u) + 1u);
        const uint8_t* qsb = qs + ib * 4u;
        const uint16_t qhv = read_le16(qh + ib * 2u);
        for (uint32_t l = 0; l < 4u; ++l) {
            const uint32_t nib    = (static_cast<uint32_t>(qhv) >> (4u * l)) & 0x0Fu;
            const uint32_t idx    = static_cast<uint32_t>(qsb[l]) | ((nib & 7u) << 8u);
            const float    delta  = (nib & 8u) ? -iq_tables::kIq1SDelta : iq_tables::kIq1SDelta;
            const float    dl     = (l < 2u) ? dl1 : dl2;
            const uint16_t packed = iq_tables::kGridIq1SPacked[idx];
            float*         out    = dst + ib * 32u + l * 8u;
            for (uint32_t j = 0; j < 8u; ++j) {
                const int32_t gj = static_cast<int32_t>((packed >> (2u * j)) & 3u) - 1;
                out[j] = dl * (static_cast<float>(gj) + delta);
            }
        }
    }
}

void repack_row_into_tile_q4_1(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (1024B): dm03[32] x 16B (512B @ 0) + dm47[32] x 16B (512B @ 512), each 4B = {f16 d, f16 m}
    // Payload slab (4096B @ 1024): 8 sub-blocks x 32 lanes x 16B (linear-K nibbles)
    uint8_t* dm03_hdr = tile + lane * 16u;
    uint8_t* dm47_hdr = tile + 512u + lane * 16u;
    uint8_t* payload  = tile + 1024u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 20u;
            uint8_t* dm_dst = (sb < 4u) ? (dm03_hdr + sb * 4u) : (dm47_hdr + (sb - 4u) * 4u);
            std::memcpy(dm_dst, blk, 4u);
            pack_split32_nibbles_linear(blk + 4u, payload + (sb * 32u + lane) * 16u);
        }
    }
}

void repack_row_into_tile_q5_1(
    const uint8_t* row_src,
    uint32_t col_start,
    uint32_t cols,
    uint8_t* tile,
    uint32_t lane) noexcept {
    // Header slab (1024B): dm03[32] x 16B (512B @ 0) + dm47[32] x 16B (512B @ 512), each 4B = {f16 d, f16 m}
    // Payload slab (5120B @ 1024): qs[8][32] x 16B (4096B @ 1024) + qh[8][32] x 4B (1024B @ 5120)
    uint8_t* dm03_hdr = tile + lane * 16u;
    uint8_t* dm47_hdr = tile + 512u + lane * 16u;
    uint8_t* qs_slab  = tile + 1024u;
    uint8_t* qh_slab  = tile + 1024u + 4096u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        const uint32_t k_blk = col_start + sb * 32u;
        if (k_blk < cols) {
            const uint8_t* blk = row_src + (k_blk / 32u) * 24u;
            uint8_t* dm_dst = (sb < 4u) ? (dm03_hdr + sb * 4u) : (dm47_hdr + (sb - 4u) * 4u);
            std::memcpy(dm_dst, blk, 4u);
            std::memcpy(qh_slab + (sb * 32u + lane) * 4u, blk + 4u, 4u);
            pack_split32_nibbles_linear(blk + 8u, qs_slab + (sb * 32u + lane) * 16u);
        }
    }
}

void repack_row_into_tile_iq1_s(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (128B): 32 x float d
    // Payload (1536B @ 128): qs[8][32] x 4B (1024B @ 128) + qh[8][32] x 2B (512B @ 1152)
    const float d = f16_to_f32(read_le16(blk));
    write_le32(tile + lane * 4u, std::bit_cast<uint32_t>(d));
    uint8_t* qs_slab = tile + 128u;
    uint8_t* qh_slab = tile + 128u + 1024u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        std::memcpy(qs_slab + (sb * 32u + lane) * 4u, blk + 2u + sb * 4u, 4u);
        std::memcpy(qh_slab + (sb * 32u + lane) * 2u, blk + 34u + sb * 2u, 2u);
    }
}

void repack_row_into_tile_iq1_m(const uint8_t* blk, uint8_t* tile, uint32_t lane) noexcept {
    // Header (384B): 32 x float d (128B @ 0) + 32 x 8B scales (256B @ 128)
    // Payload (1536B @ 384): qs[8][32] x 4B (1024B @ 384) + qh[8][32] x 2B (512B @ 1408)
    const uint16_t sc0    = read_le16(blk + 48u);
    const uint16_t sc1    = read_le16(blk + 50u);
    const uint16_t sc2    = read_le16(blk + 52u);
    const uint16_t sc3    = read_le16(blk + 54u);
    const uint16_t d_bits = static_cast<uint16_t>(
        (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
    const float d = f16_to_f32(d_bits);
    write_le32(tile + lane * 4u, std::bit_cast<uint32_t>(d));
    std::memcpy(tile + 128u + lane * 8u, blk + 48u, 8u);
    uint8_t* qs_slab = tile + 384u;
    uint8_t* qh_slab = tile + 384u + 1024u;
    for (uint32_t sb = 0; sb < 8u; ++sb) {
        std::memcpy(qs_slab + (sb * 32u + lane) * 4u, blk + sb * 4u, 4u);
        std::memcpy(qh_slab + (sb * 32u + lane) * 2u, blk + 32u + sb * 2u, 2u);
    }
}

} // namespace

float f16_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp  = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal binary16 -> normalize to binary32
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

uint16_t f32_to_f16(float value) noexcept {
    const uint32_t f    = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    const uint32_t exp  = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0) {
            // NaN (preserve quiet payload)
            return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (unbiased < -24) {
        return sign; // Underflow -> signed zero
    }
    if (unbiased < -14) {
        // Subnormal binary16 with round-to-nearest-even
        const uint32_t full_mant = 0x00800000u | mant;
        const uint32_t shift     = static_cast<uint32_t>(-14 - unbiased) + 13u;
        const uint32_t rounded   = full_mant >> shift;
        const uint32_t rem_mask  = (1u << shift) - 1u;
        const uint32_t half_way  = 1u << (shift - 1u);
        const uint32_t rem       = full_mant & rem_mask;
        uint32_t res = rounded;
        if (rem > half_way || (rem == half_way && (rounded & 1u) != 0)) {
            ++res;
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(res));
    }

    // Normal binary16 with round-to-nearest-even
    const uint32_t h_exp  = static_cast<uint32_t>(unbiased + 15);
    const uint32_t h_mant = mant >> 13;
    const uint32_t rem    = mant & 0x1FFFu;
    uint32_t res = (h_exp << 10) | h_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0)) {
        ++res;
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(res));
}

float bf16_to_f32(uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

uint16_t f32_to_bf16(float value) noexcept {
    const uint32_t f = std::bit_cast<uint32_t>(value);
    if ((f & 0x7FFFFFFFu) > 0x7F800000u) {
        // Quiet NaN
        return static_cast<uint16_t>((f >> 16) | 0x0040u);
    }
    // Round-to-nearest-even
    const uint32_t rounding_bias = 0x00007FFFu + ((f >> 16) & 1u);
    return static_cast<uint16_t>((f + rounding_bias) >> 16);
}

float e8m0_to_f32_half(uint8_t e) noexcept {
    if (e == 255u) {
        return 0.0f; // OCP MX v1.0 E8M0 0xFF is NaN sentinel -> safe zero
    }
    const uint32_t bits = (e < 2u)
                              ? (0x00200000u << e)
                              : (static_cast<uint32_t>(e - 1u) << 23u);
    return std::bit_cast<float>(bits);
}

float ue4m3_to_f32_half(uint8_t bits) noexcept {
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
    return std::bit_cast<float>(f32_bits);
}

core::Status dequantize_gguf_row_f32(
    QuantId quant,
    std::span<const uint8_t> src_row_bytes,
    uint32_t cols,
    std::span<float> dst_f32) {
    if (!is_implemented_quant(quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "dequantize_gguf_row_f32: quant is not implemented");
    }
    if (cols == 0) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_gguf_row_f32: cols must be > 0");
    }
    const uint64_t expected_bytes = raw_gguf_row_bytes(quant, cols);
    if (expected_bytes == 0) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_gguf_row_f32: cols is not divisible by quant block size");
    }
    if (src_row_bytes.size() < expected_bytes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_gguf_row_f32: source row buffer too small");
    }
    if (dst_f32.size() < cols) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_gguf_row_f32: destination float buffer too small");
    }

    const uint8_t* src = src_row_bytes.data();
    float*         dst = dst_f32.data();

    switch (quant) {
        case QuantId::Q4_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q4k_block(src + static_cast<size_t>(b) * 144u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q5_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q5k_block(src + static_cast<size_t>(b) * 176u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q6_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q6k_block(src + static_cast<size_t>(b) * 210u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q8_0: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q8_0_block(src + static_cast<size_t>(b) * 34u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::BF16: {
            for (uint32_t c = 0; c < cols; ++c) {
                dst[c] = bf16_to_f32(read_le16(src + static_cast<size_t>(c) * 2u));
            }
            return core::Status::Ok();
        }
        case QuantId::F16: {
            for (uint32_t c = 0; c < cols; ++c) {
                dst[c] = f16_to_f32(read_le16(src + static_cast<size_t>(c) * 2u));
            }
            return core::Status::Ok();
        }
        case QuantId::Q2_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q2k_block(src + static_cast<size_t>(b) * 84u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q3_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q3k_block(src + static_cast<size_t>(b) * 110u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q2_0: {
            const uint32_t n_blocks = cols / 64u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q2_0_block(src + static_cast<size_t>(b) * 18u, dst + static_cast<size_t>(b) * 64u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q4_0: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q4_0_block(src + static_cast<size_t>(b) * 18u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q5_0: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q5_0_block(src + static_cast<size_t>(b) * 22u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::MXFP4: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_mxfp4_block(src + static_cast<size_t>(b) * 17u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::NVFP4: {
            const uint32_t n_blocks = cols / 64u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_nvfp4_block(src + static_cast<size_t>(b) * 36u, dst + static_cast<size_t>(b) * 64u);
            }
            return core::Status::Ok();
        }
        case QuantId::FP8: {
            for (uint32_t c = 0; c < cols; ++c) {
                dst[c] = fp8_e4m3_to_f32(src[c]);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ2_XXS: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq2_xxs_block(src + static_cast<size_t>(b) * 66u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ2_XS: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq2_xs_block(src + static_cast<size_t>(b) * 74u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ2_S: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq2_s_block(src + static_cast<size_t>(b) * 82u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ2_M: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq2_m_block(src + static_cast<size_t>(b) * 86u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ3_XXS: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq3_xxs_block(src + static_cast<size_t>(b) * 98u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ3_S: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq3_s_block(src + static_cast<size_t>(b) * 110u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ3_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq3_k_block(src + static_cast<size_t>(b) * 110u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ3_KS:
        case QuantId::IQ3_XS: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq3_ks_block(src + static_cast<size_t>(b) * 104u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ4_NL: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq4_nl_block(src + static_cast<size_t>(b) * 18u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ4_XS: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq4_xs_block(src + static_cast<size_t>(b) * 136u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ4_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq4_k_block(src + static_cast<size_t>(b) * 144u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ4_KS: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq4_ks_block(src + static_cast<size_t>(b) * 140u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ5_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq5_k_block(src + static_cast<size_t>(b) * 176u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ6_K: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq6_k_block(src + static_cast<size_t>(b) * 212u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q4_1: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q4_1_block(src + static_cast<size_t>(b) * 20u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::Q5_1: {
            const uint32_t n_blocks = cols / 32u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_q5_1_block(src + static_cast<size_t>(b) * 24u, dst + static_cast<size_t>(b) * 32u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ1_S: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq1_s_block(src + static_cast<size_t>(b) * 50u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        case QuantId::IQ1_M: {
            const uint32_t n_blocks = cols / 256u;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                dequant_iq1_m_block(src + static_cast<size_t>(b) * 56u, dst + static_cast<size_t>(b) * 256u);
            }
            return core::Status::Ok();
        }
        default:
            return core::Status::Error(
                core::ErrorCode::UnsupportedFormat,
                "dequantize_gguf_row_f32: unsupported quant");
    }
}

core::Status repack_gguf_rows_to_tile32x256(
    QuantId quant,
    std::span<const uint8_t> src_raw_bytes,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    std::span<uint8_t> dst_bytes) {
    if (!is_implemented_quant(quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "repack_gguf_rows_to_tile32x256: quant is not implemented");
    }
    if (row_start > row_end || cols == 0) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_to_tile32x256: invalid row slice or zero cols");
    }
    const uint64_t row_bytes = raw_gguf_row_bytes(quant, cols);
    if (row_bytes == 0) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_to_tile32x256: cols is not divisible by quant block size");
    }
    const uint32_t slice_rows = row_end - row_start;
    if (slice_rows == 0) {
        return core::Status::Ok();
    }
    if (src_raw_bytes.size() < static_cast<uint64_t>(row_end) * row_bytes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_to_tile32x256: source buffer too small for row_end");
    }

    const uint64_t out_bytes = repacked_matrix_bytes(quant, slice_rows, cols);
    if (dst_bytes.size() < out_bytes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_to_tile32x256: destination buffer too small");
    }

    // Zero-initialize output so padded tail rows and tail cols are exact 0.0.
    std::memset(dst_bytes.data(), 0, static_cast<size_t>(out_bytes));

    const uint32_t n_row_tiles = static_cast<uint32_t>(align_up_32(slice_rows) / kTileRows);
    const uint32_t n_col_tiles = static_cast<uint32_t>(align_up_256(cols) / kTileCols);
    const uint32_t tile_bytes  = repacked_tile_bytes(quant);

    auto repack_range = [&](uint32_t rt_begin, uint32_t rt_end) noexcept {
        for (uint32_t rt = rt_begin; rt < rt_end; ++rt) {
            const uint32_t local_row_base = rt * kTileRows;
            const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, slice_rows - local_row_base);

            for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
                uint8_t* tile = dst_bytes.data() +
                                (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                const uint32_t col_start = ct * kTileCols;

                for (uint32_t lane = 0; lane < valid_lanes; ++lane) {
                    const uint32_t src_row = row_start + local_row_base + lane;
                    const uint8_t* row_ptr = src_raw_bytes.data() + static_cast<size_t>(src_row) * row_bytes;

                    switch (quant) {
                        case QuantId::Q4_K:
                            repack_row_into_tile_q4k(row_ptr + static_cast<size_t>(ct) * 144u, tile, lane);
                            break;
                        case QuantId::Q5_K:
                            repack_row_into_tile_q5k(row_ptr + static_cast<size_t>(ct) * 176u, tile, lane);
                            break;
                        case QuantId::Q6_K:
                            repack_row_into_tile_q6k(row_ptr + static_cast<size_t>(ct) * 210u, tile, lane);
                            break;
                        case QuantId::Q8_0:
                            repack_row_into_tile_q8_0(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::BF16:
                        case QuantId::F16:
                            repack_row_into_tile_16bit(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::Q2_K:
                            repack_row_into_tile_q2k(row_ptr + static_cast<size_t>(ct) * 84u, tile, lane);
                            break;
                        case QuantId::Q3_K:
                            repack_row_into_tile_q3k(row_ptr + static_cast<size_t>(ct) * 110u, tile, lane);
                            break;
                        case QuantId::Q2_0:
                            repack_row_into_tile_q2_0(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::Q4_0:
                            repack_row_into_tile_q4_0(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::Q5_0:
                            repack_row_into_tile_q5_0(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::MXFP4:
                            repack_row_into_tile_mxfp4(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::NVFP4:
                            repack_row_into_tile_nvfp4(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::FP8:
                            repack_row_into_tile_fp8(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::IQ2_XXS:
                            repack_row_into_tile_iq2_xxs(row_ptr + static_cast<size_t>(ct) * 66u, tile, lane);
                            break;
                        case QuantId::IQ2_XS:
                            repack_row_into_tile_iq2_xs(row_ptr + static_cast<size_t>(ct) * 74u, tile, lane);
                            break;
                        case QuantId::IQ2_S:
                            repack_row_into_tile_iq2_s(row_ptr + static_cast<size_t>(ct) * 82u, tile, lane);
                            break;
                        case QuantId::IQ2_M:
                            repack_row_into_tile_iq2_m(row_ptr + static_cast<size_t>(ct) * 86u, tile, lane);
                            break;
                        case QuantId::IQ3_XXS:
                            repack_row_into_tile_iq3_xxs(row_ptr + static_cast<size_t>(ct) * 98u, tile, lane);
                            break;
                        case QuantId::IQ3_S:
                            repack_row_into_tile_iq3_s(row_ptr + static_cast<size_t>(ct) * 110u, tile, lane);
                            break;
                        case QuantId::IQ3_K:
                            repack_row_into_tile_iq3_k(row_ptr + static_cast<size_t>(ct) * 110u, tile, lane);
                            break;
                        case QuantId::IQ3_KS:
                        case QuantId::IQ3_XS:
                            repack_row_into_tile_iq3_ks(row_ptr + static_cast<size_t>(ct) * 104u, tile, lane);
                            break;
                        case QuantId::IQ4_NL:
                            repack_row_into_tile_iq4_nl(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::IQ4_XS:
                            repack_row_into_tile_iq4_xs(row_ptr + static_cast<size_t>(ct) * 136u, tile, lane);
                            break;
                        case QuantId::IQ4_K:
                            repack_row_into_tile_iq4_k(row_ptr + static_cast<size_t>(ct) * 144u, tile, lane);
                            break;
                        case QuantId::IQ4_KS:
                            repack_row_into_tile_iq4_ks(row_ptr + static_cast<size_t>(ct) * 140u, tile, lane);
                            break;
                        case QuantId::IQ5_K:
                            repack_row_into_tile_iq5_k(row_ptr + static_cast<size_t>(ct) * 176u, tile, lane);
                            break;
                        case QuantId::IQ6_K:
                            repack_row_into_tile_iq6_k(row_ptr + static_cast<size_t>(ct) * 212u, tile, lane);
                            break;
                        case QuantId::Q4_1:
                            repack_row_into_tile_q4_1(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::Q5_1:
                            repack_row_into_tile_q5_1(row_ptr, col_start, cols, tile, lane);
                            break;
                        case QuantId::IQ1_S:
                            repack_row_into_tile_iq1_s(row_ptr + static_cast<size_t>(ct) * 50u, tile, lane);
                            break;
                        case QuantId::IQ1_M:
                            repack_row_into_tile_iq1_m(row_ptr + static_cast<size_t>(ct) * 56u, tile, lane);
                            break;
                        default:
                            break;
                    }
                }
            }
        }
    };

    const uint32_t hw_threads = std::max<uint32_t>(1u, std::min<uint32_t>(16u, std::thread::hardware_concurrency()));
    if (n_row_tiles >= 64u && hw_threads > 1u) {
        const uint32_t n_workers = std::min<uint32_t>(hw_threads, n_row_tiles / 16u);
        std::vector<std::thread> workers;
        workers.reserve(n_workers - 1u);
        for (uint32_t w = 1u; w < n_workers; ++w) {
            const uint32_t b = (w * n_row_tiles) / n_workers;
            const uint32_t e = ((w + 1u) * n_row_tiles) / n_workers;
            workers.emplace_back([&, b, e]() { repack_range(b, e); });
        }
        repack_range(0u, n_row_tiles / n_workers);
        for (auto& th : workers) {
            th.join();
        }
    } else {
        repack_range(0u, n_row_tiles);
    }

    return core::Status::Ok();
}

core::Status dequantize_tile32x256_row_f32(
    QuantId quant,
    std::span<const uint8_t> repacked_bytes,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_index,
    std::span<float> dst_f32) {
    if (!is_implemented_quant(quant)) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "dequantize_tile32x256_row_f32: quant is not implemented");
    }
    if (rows == 0 || cols == 0 || row_index >= rows) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_tile32x256_row_f32: invalid shape or row_index out of bounds");
    }
    const uint64_t expected_bytes = repacked_matrix_bytes(quant, rows, cols);
    if (repacked_bytes.size() < expected_bytes || dst_f32.size() < cols) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "dequantize_tile32x256_row_f32: buffer too small");
    }

    const uint32_t n_col_tiles = static_cast<uint32_t>(align_up_256(cols) / kTileCols);
    const uint32_t tile_bytes  = repacked_tile_bytes(quant);
    const uint32_t rt          = row_index / kTileRows;
    const uint32_t lane        = row_index % kTileRows;

    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        const uint8_t* tile = repacked_bytes.data() +
                              (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
        const uint32_t col_start = ct * kTileCols;

        switch (quant) {
            case QuantId::Q4_K: {
                const uint8_t* hdr = tile + lane * 16u;
                const float d    = f16_to_f32(read_le16(hdr));
                const float dmin = f16_to_f32(read_le16(hdr + 2));
                uint8_t sc[8];
                uint8_t m[8];
                unpack_k4_scales_mins(hdr + 4, sc, m);
                const uint8_t* payload = tile + 512u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    ds  = d * static_cast<float>(sc[sb]);
                    const float    dm  = dmin * static_cast<float>(m[sb]);
                    const uint8_t* src = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = std::fma(ds, static_cast<float>(src[i] & 0x0Fu), -dm);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = std::fma(ds, static_cast<float>(src[i] >> 4), -dm);
                        }
                    }
                }
                break;
            }
            case QuantId::Q5_K: {
                const uint8_t* hdr = tile + lane * 16u;
                const float d    = f16_to_f32(read_le16(hdr));
                const float dmin = f16_to_f32(read_le16(hdr + 2));
                uint8_t sc[8];
                uint8_t m[8];
                unpack_k4_scales_mins(hdr + 4, sc, m);
                const uint8_t* qs_slab = tile + 512u;
                const uint8_t* qh_slab = tile + 512u + 4096u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    ds      = d * static_cast<float>(sc[sb]);
                    const float    dm      = dmin * static_cast<float>(m[sb]);
                    const uint8_t* src_q   = qs_slab + (sb * 32u + lane) * 16u;
                    const uint32_t qh_mask = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t l0 = 2u * i;
                        const uint32_t l1 = l0 + 1u;
                        const uint32_t q0 = (src_q[i] & 0x0Fu) | (((qh_mask >> l0) & 1u) << 4);
                        const uint32_t q1 = (src_q[i] >> 4) | (((qh_mask >> l1) & 1u) << 4);
                        const uint32_t k0 = col_start + sb * 32u + l0;
                        if (k0 < cols) {
                            dst_f32[k0] = std::fma(ds, static_cast<float>(q0), -dm);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = std::fma(ds, static_cast<float>(q1), -dm);
                        }
                    }
                }
                break;
            }
            case QuantId::Q6_K: {
                const float    d       = std::bit_cast<float>(read_le32(tile + lane * 4u));
                const auto*    scales  = reinterpret_cast<const int8_t*>(tile + 128u + lane * 16u);
                const uint8_t* ql_slab = tile + 640u;
                const uint8_t* qh_slab = tile + 640u + 4096u;
                for (uint32_t pair = 0; pair < 8u; ++pair) {
                    const uint8_t* ql_p = ql_slab + (pair * 32u + lane) * 16u;
                    const uint32_t qh0  = read_le32(qh_slab + (pair * 32u + lane) * 8u);
                    const uint32_t qh1  = read_le32(qh_slab + (pair * 32u + lane) * 8u + 4u);
                    const float    ds0  = d * static_cast<float>(scales[2u * pair]);
                    const float    ds1  = d * static_cast<float>(scales[2u * pair + 1u]);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint8_t ql_b = ql_p[i / 2u];
                        const uint32_t lo0 = ((i & 1u) == 0) ? (ql_b & 0x0Fu) : (ql_b >> 4);
                        const uint32_t hi0 = (qh0 >> (2u * i)) & 3u;
                        const int32_t  q0  = static_cast<int32_t>(lo0 | (hi0 << 4)) - 32;
                        const uint32_t k0  = col_start + pair * 32u + i;
                        if (k0 < cols) {
                            dst_f32[k0] = ds0 * static_cast<float>(q0);
                        }

                        const uint8_t ql_b1 = ql_p[8u + i / 2u];
                        const uint32_t lo1  = ((i & 1u) == 0) ? (ql_b1 & 0x0Fu) : (ql_b1 >> 4);
                        const uint32_t hi1  = (qh1 >> (2u * i)) & 3u;
                        const int32_t  q1   = static_cast<int32_t>(lo1 | (hi1 << 4)) - 32;
                        const uint32_t k1   = col_start + pair * 32u + 16u + i;
                        if (k1 < cols) {
                            dst_f32[k1] = ds1 * static_cast<float>(q1);
                        }
                    }
                }
                break;
            }
            case QuantId::Q8_0: {
                const uint8_t* hdr     = tile + lane * 16u;
                const uint8_t* payload = tile + 512u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float d = f16_to_f32(read_le16(hdr + 2u * sb));
                    for (uint32_t half = 0; half < 2u; ++half) {
                        const auto* qs = reinterpret_cast<const int8_t*>(
                            payload + ((2u * sb + half) * 32u + lane) * 16u);
                        for (uint32_t i = 0; i < 16u; ++i) {
                            const uint32_t k = col_start + sb * 32u + half * 16u + i;
                            if (k < cols) {
                                dst_f32[k] = d * static_cast<float>(qs[i]);
                            }
                        }
                    }
                }
                break;
            }
            case QuantId::BF16:
            case QuantId::F16: {
                for (uint32_t c = 0; c < 32u; ++c) {
                    const uint8_t* src = tile + (c * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t k = col_start + c * 8u + i;
                        if (k < cols) {
                            const uint16_t bits = read_le16(src + 2u * i);
                            dst_f32[k] = (quant == QuantId::BF16) ? bf16_to_f32(bits) : f16_to_f32(bits);
                        }
                    }
                }
                break;
            }
            case QuantId::Q2_K: {
                const float    d       = f16_to_f32(read_le16(tile + lane * 4u));
                const float    dmin    = f16_to_f32(read_le16(tile + lane * 4u + 2u));
                const uint8_t* scales  = tile + 128u + lane * 16u;
                const uint8_t* payload = tile + 640u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    ds0 = d * static_cast<float>(scales[2u * sb] & 0x0Fu);
                    const float    dm0 = dmin * static_cast<float>(scales[2u * sb] >> 4u);
                    const float    ds1 = d * static_cast<float>(scales[2u * sb + 1u] & 0x0Fu);
                    const float    dm1 = dmin * static_cast<float>(scales[2u * sb + 1u] >> 4u);
                    const uint8_t* src = payload + (sb * 32u + lane) * 8u;
                    const uint32_t w0  = read_le32(src + 0u);
                    const uint32_t w1  = read_le32(src + 4u);
                    for (uint32_t l = 0; l < 16u; ++l) {
                        const uint32_t k0 = col_start + sb * 32u + l;
                        if (k0 < cols) {
                            dst_f32[k0] = std::fma(ds0, static_cast<float>((w0 >> (2u * l)) & 3u), -dm0);
                        }
                        const uint32_t k1 = col_start + sb * 32u + 16u + l;
                        if (k1 < cols) {
                            dst_f32[k1] = std::fma(ds1, static_cast<float>((w1 >> (2u * l)) & 3u), -dm1);
                        }
                    }
                }
                break;
            }
            case QuantId::Q3_K: {
                const uint8_t* hdr     = tile + lane * 16u;
                const float    d       = f16_to_f32(read_le16(hdr));
                int8_t         sc[16];
                unpack_q3k_scales(hdr + 4u, sc);
                const uint8_t* ql_slab = tile + 512u;
                const uint8_t* qh_slab = tile + 512u + 2048u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    ds0 = d * static_cast<float>(sc[2u * sb]);
                    const float    ds1 = d * static_cast<float>(sc[2u * sb + 1u]);
                    const uint8_t* src = ql_slab + (sb * 32u + lane) * 8u;
                    const uint32_t w0  = read_le32(src + 0u);
                    const uint32_t w1  = read_le32(src + 4u);
                    const uint32_t hm  = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    for (uint32_t l = 0; l < 16u; ++l) {
                        const uint32_t k0 = col_start + sb * 32u + l;
                        if (k0 < cols) {
                            const uint32_t lo = (w0 >> (2u * l)) & 3u;
                            const uint32_t hi = ((hm >> l) & 1u) << 2u;
                            dst_f32[k0] = ds0 * static_cast<float>(static_cast<int32_t>(lo | hi) - 4);
                        }
                        const uint32_t k1 = col_start + sb * 32u + 16u + l;
                        if (k1 < cols) {
                            const uint32_t lo = (w1 >> (2u * l)) & 3u;
                            const uint32_t hi = ((hm >> (16u + l)) & 1u) << 2u;
                            dst_f32[k1] = ds1 * static_cast<float>(static_cast<int32_t>(lo | hi) - 4);
                        }
                    }
                }
                break;
            }
            case QuantId::Q2_0: {
                const uint8_t* hdr     = tile + lane * 8u;
                const uint8_t* payload = tile + 256u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    d   = f16_to_f32(read_le16(hdr + 2u * (sb >> 1u)));
                    const uint8_t* src = payload + (sb * 32u + lane) * 8u;
                    const uint32_t w0  = read_le32(src + 0u);
                    const uint32_t w1  = read_le32(src + 4u);
                    for (uint32_t l = 0; l < 16u; ++l) {
                        const uint32_t k0 = col_start + sb * 32u + l;
                        if (k0 < cols) {
                            const int32_t q = static_cast<int32_t>((w0 >> (2u * l)) & 3u) - 1;
                            dst_f32[k0] = d * static_cast<float>(q);
                        }
                        const uint32_t k1 = col_start + sb * 32u + 16u + l;
                        if (k1 < cols) {
                            const int32_t q = static_cast<int32_t>((w1 >> (2u * l)) & 3u) - 1;
                            dst_f32[k1] = d * static_cast<float>(q);
                        }
                    }
                }
                break;
            }
            case QuantId::Q4_0: {
                const uint8_t* hdr     = tile + lane * 16u;
                const uint8_t* payload = tile + 512u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    d   = f16_to_f32(read_le16(hdr + 2u * sb));
                    const uint8_t* src = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = d * static_cast<float>(static_cast<int32_t>(src[i] & 0x0Fu) - 8);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = d * static_cast<float>(static_cast<int32_t>(src[i] >> 4u) - 8);
                        }
                    }
                }
                break;
            }
            case QuantId::Q5_0: {
                const uint8_t* hdr     = tile + lane * 16u;
                const uint8_t* qs_slab = tile + 512u;
                const uint8_t* qh_slab = tile + 512u + 4096u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    d   = f16_to_f32(read_le16(hdr + 2u * sb));
                    const uint8_t* src = qs_slab + (sb * 32u + lane) * 16u;
                    const uint32_t hm  = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t l0 = 2u * i;
                        const uint32_t l1 = l0 + 1u;
                        const uint32_t k0 = col_start + sb * 32u + l0;
                        if (k0 < cols) {
                            const uint32_t q0 = (src[i] & 0x0Fu) | (((hm >> l0) & 1u) << 4u);
                            dst_f32[k0] = d * static_cast<float>(static_cast<int32_t>(q0) - 16);
                        }
                        if (k0 + 1u < cols) {
                            const uint32_t q1 = (src[i] >> 4u) | (((hm >> l1) & 1u) << 4u);
                            dst_f32[k0 + 1u] = d * static_cast<float>(static_cast<int32_t>(q1) - 16);
                        }
                    }
                }
                break;
            }
            case QuantId::MXFP4: {
                const uint8_t* hdr     = tile + lane * 8u;
                const uint8_t* payload = tile + 256u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    d_half = e8m0_to_f32_half(hdr[sb]);
                    const uint8_t* src    = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = d_half * static_cast<float>(kFp4E2M1Doubled[src[i] & 0x0Fu]);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = d_half * static_cast<float>(kFp4E2M1Doubled[src[i] >> 4u]);
                        }
                    }
                }
                break;
            }
            case QuantId::NVFP4: {
                const uint8_t* hdr     = tile + lane * 16u;
                const uint8_t* payload = tile + 512u;
                for (uint32_t pair = 0; pair < 8u; ++pair) {
                    const float    d0  = ue4m3_to_f32_half(hdr[2u * pair]);
                    const float    d1  = ue4m3_to_f32_half(hdr[2u * pair + 1u]);
                    const uint8_t* src = payload + (pair * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t k0 = col_start + pair * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = d0 * static_cast<float>(kFp4E2M1Doubled[src[i] & 0x0Fu]);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = d0 * static_cast<float>(kFp4E2M1Doubled[src[i] >> 4u]);
                        }
                        const uint32_t k1 = col_start + pair * 32u + 16u + 2u * i;
                        if (k1 < cols) {
                            dst_f32[k1] = d1 * static_cast<float>(kFp4E2M1Doubled[src[8u + i] & 0x0Fu]);
                        }
                        if (k1 + 1u < cols) {
                            dst_f32[k1 + 1u] = d1 * static_cast<float>(kFp4E2M1Doubled[src[8u + i] >> 4u]);
                        }
                    }
                }
                break;
            }
            case QuantId::FP8: {
                for (uint32_t c = 0; c < 16u; ++c) {
                    const uint8_t* src = tile + (c * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k = col_start + c * 16u + i;
                        if (k < cols) {
                            dst_f32[k] = fp8_e4m3_to_f32(src[i]);
                        }
                    }
                }
                break;
            }
            case QuantId::IQ2_XXS: {
                const float    d       = std::bit_cast<float>(read_le32(tile + lane * 4u));
                const uint8_t* payload = tile + 128u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint8_t* src  = payload + (sb * 32u + lane) * 8u;
                    const uint32_t aux0 = read_le32(src + 0u);
                    const uint32_t aux1 = read_le32(src + 4u);
                    const float    db   = d * (0.5f + static_cast<float>(aux1 >> 28u)) * 0.25f;
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const uint64_t g     = iq_tables::kGridIq2Xxs[(aux0 >> (8u * l)) & 0xFFu];
                        const uint8_t  signs = iq_tables::ksigns_iq2xs((aux1 >> (7u * l)) & 0x7Fu);
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const uint32_t k = col_start + sb * 32u + l * 8u + j;
                            if (k < cols) {
                                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                                dst_f32[k] = db * mag * ((signs & (1u << j)) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case QuantId::IQ2_XS: {
                const float    d       = std::bit_cast<float>(read_le32(tile + lane * 4u));
                const uint8_t* scales  = tile + 128u + lane * 8u;
                const uint8_t* payload = tile + 384u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    db0 = d * (0.5f + static_cast<float>(scales[sb] & 0x0Fu)) * 0.25f;
                    const float    db1 = d * (0.5f + static_cast<float>(scales[sb] >> 4u)) * 0.25f;
                    const uint8_t* src = payload + (sb * 32u + lane) * 8u;
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const float    db    = (l < 2u) ? db0 : db1;
                        const uint16_t word  = read_le16(src + l * 2u);
                        const uint64_t g     = iq_tables::kGridIq2Xs[word & 511u];
                        const uint8_t  signs = iq_tables::ksigns_iq2xs(word >> 9u);
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const uint32_t k = col_start + sb * 32u + l * 8u + j;
                            if (k < cols) {
                                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                                dst_f32[k] = db * mag * ((signs & (1u << j)) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case QuantId::IQ2_S: {
                const float    d          = std::bit_cast<float>(read_le32(tile + lane * 4u));
                const uint8_t* scales     = tile + 128u + lane * 8u;
                const uint8_t* qs_lo_slab = tile + 384u;
                const uint8_t* signs_slab = tile + 384u + 1024u;
                const uint8_t* qh_slab    = tile + 384u + 2048u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    db0 = d * (0.5f + static_cast<float>(scales[sb] & 0x0Fu)) * 0.25f;
                    const float    db1 = d * (0.5f + static_cast<float>(scales[sb] >> 4u)) * 0.25f;
                    const uint8_t* ql  = qs_lo_slab + (sb * 32u + lane) * 4u;
                    const uint8_t* sg  = signs_slab + (sb * 32u + lane) * 4u;
                    const uint8_t  qhb = qh_slab[sb * 32u + lane];
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const float    db  = (l < 2u) ? db0 : db1;
                        const uint32_t idx = static_cast<uint32_t>(ql[l]) |
                                             (((static_cast<uint32_t>(qhb) >> (2u * l)) & 3u) << 8u);
                        const uint64_t g   = iq_tables::kGridIq2S[idx];
                        const uint8_t  s   = sg[l];
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const uint32_t k = col_start + sb * 32u + l * 8u + j;
                            if (k < cols) {
                                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                                dst_f32[k] = db * mag * ((s & (1u << j)) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case QuantId::IQ2_M: {
                const uint8_t* hdr = tile + lane * 16u;
                const float    d   = f16_to_f32(read_le16(hdr));
                uint8_t        sc6[16];
                unpack_u6_16(hdr + 4u, sc6);
                const uint8_t* qs_lo_slab = tile + 512u;
                const uint8_t* signs_slab = tile + 512u + 1024u;
                const uint8_t* qh_slab    = tile + 512u + 2048u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    db0 = d * (0.5f + static_cast<float>(sc6[2u * sb])) * 0.125f;
                    const float    db1 = d * (0.5f + static_cast<float>(sc6[2u * sb + 1u])) * 0.125f;
                    const uint8_t* ql  = qs_lo_slab + (sb * 32u + lane) * 4u;
                    const uint8_t* sg  = signs_slab + (sb * 32u + lane) * 4u;
                    const uint8_t  qhb = qh_slab[sb * 32u + lane];
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const float    db  = (l < 2u) ? db0 : db1;
                        const uint32_t idx = static_cast<uint32_t>(ql[l]) |
                                             (((static_cast<uint32_t>(qhb) >> (2u * l)) & 3u) << 8u);
                        const uint64_t g   = iq_tables::kGridIq2S[idx];
                        const uint8_t  s   = sg[l];
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const uint32_t k = col_start + sb * 32u + l * 8u + j;
                            if (k < cols) {
                                const float mag = static_cast<float>((g >> (8u * j)) & 0xFFu);
                                dst_f32[k] = db * mag * ((s & (1u << j)) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case QuantId::IQ3_XXS: {
                const float    d        = std::bit_cast<float>(read_le32(tile + lane * 4u));
                const uint8_t* qs_slab  = tile + 128u;
                const uint8_t* aux_slab = tile + 128u + 2048u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint8_t* qs    = qs_slab + (sb * 32u + lane) * 8u;
                    const uint32_t aux32 = read_le32(aux_slab + (sb * 32u + lane) * 4u);
                    const float    db    = d * (0.5f + static_cast<float>(aux32 >> 28u)) * 0.5f;
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const uint32_t g1    = iq_tables::kGridIq3Xxs[qs[2u * l]];
                        const uint32_t g2    = iq_tables::kGridIq3Xxs[qs[2u * l + 1u]];
                        const uint8_t  signs = iq_tables::ksigns_iq2xs((aux32 >> (7u * l)) & 0x7Fu);
                        for (uint32_t j = 0; j < 4u; ++j) {
                            const uint32_t k0 = col_start + sb * 32u + l * 8u + j;
                            if (k0 < cols) {
                                dst_f32[k0] = db * static_cast<float>((g1 >> (8u * j)) & 0xFFu) *
                                              ((signs & (1u << j)) ? -1.0f : 1.0f);
                            }
                            const uint32_t k1 = k0 + 4u;
                            if (k1 < cols) {
                                dst_f32[k1] = db * static_cast<float>((g2 >> (8u * j)) & 0xFFu) *
                                              ((signs & (1u << (j + 4u))) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case QuantId::IQ3_S: {
                const uint8_t* hdr        = tile + lane * 16u;
                const float    d          = std::bit_cast<float>(read_le32(hdr));
                const uint8_t* scales     = hdr + 4u;
                const uint8_t* qh         = hdr + 8u;
                const uint8_t* qs_slab    = tile + 512u;
                const uint8_t* signs_slab = tile + 512u + 2048u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint32_t sc4  = ((sb & 1u) == 0u) ? (scales[sb >> 1u] & 0x0Fu) : (scales[sb >> 1u] >> 4u);
                    const float    db   = d * static_cast<float>(1u + 2u * sc4);
                    const uint8_t* qs   = qs_slab + (sb * 32u + lane) * 8u;
                    const uint8_t* sg   = signs_slab + (sb * 32u + lane) * 4u;
                    const uint32_t qh_b = qh[sb];
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const uint32_t idx1 = static_cast<uint32_t>(qs[2u * l]) |
                                              (((qh_b >> (2u * l)) & 1u) << 8u);
                        const uint32_t idx2 = static_cast<uint32_t>(qs[2u * l + 1u]) |
                                              (((qh_b >> (2u * l + 1u)) & 1u) << 8u);
                        const uint32_t g1   = iq_tables::kGridIq3S[idx1];
                        const uint32_t g2   = iq_tables::kGridIq3S[idx2];
                        const uint8_t  s    = sg[l];
                        for (uint32_t j = 0; j < 4u; ++j) {
                            const uint32_t k0 = col_start + sb * 32u + l * 8u + j;
                            if (k0 < cols) {
                                dst_f32[k0] = db * static_cast<float>((g1 >> (8u * j)) & 0xFFu) *
                                              ((s & (1u << j)) ? -1.0f : 1.0f);
                            }
                            const uint32_t k1 = k0 + 4u;
                            if (k1 < cols) {
                                dst_f32[k1] = db * static_cast<float>((g2 >> (8u * j)) & 0xFFu) *
                                              ((s & (1u << (j + 4u))) ? -1.0f : 1.0f);
                            }
                        }
                    }
                }
                break;
            }
            case QuantId::IQ3_K: {
                const uint8_t* hdr      = tile + lane * 16u;
                const float    d        = f16_to_f32(read_le16(hdr + 0u));
                const uint16_t extra    = read_le16(hdr + 2u);
                const uint16_t scales_h = read_le16(hdr + 4u);
                const uint8_t* scales_l = hdr + 8u;
                const uint8_t* ql_slab  = tile + 512u;
                const uint8_t* qh_slab  = tile + 512u + 2048u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint8_t* src = ql_slab + (sb * 32u + lane) * 8u;
                    const uint32_t w0  = read_le32(src + 0u);
                    const uint32_t w1  = read_le32(src + 4u);
                    const uint32_t hm  = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    const uint32_t ib0 = 2u * sb;
                    const uint32_t ib1 = 2u * sb + 1u;
                    const float    dl0 = d * static_cast<float>(
                                                 static_cast<int32_t>(2u * (scales_l[sb] & 0x0Fu) + 1u) *
                                                 (((scales_h >> ib0) & 1u) ? -1 : 1));
                    const float    dl1 = d * static_cast<float>(
                                                 static_cast<int32_t>(2u * (scales_l[sb] >> 4u) + 1u) *
                                                 (((scales_h >> ib1) & 1u) ? -1 : 1));
                    const int8_t*  lut0 = ((extra >> ib0) & 1u) ? (iq_tables::kValuesIq3Nl + 8) : iq_tables::kValuesIq3Nl;
                    const int8_t*  lut1 = ((extra >> ib1) & 1u) ? (iq_tables::kValuesIq3Nl + 8) : iq_tables::kValuesIq3Nl;
                    for (uint32_t l = 0; l < 16u; ++l) {
                        const uint32_t k0 = col_start + sb * 32u + l;
                        if (k0 < cols) {
                            const uint32_t q0 = ((w0 >> (2u * l)) & 3u) | (((hm >> l) & 1u) << 2u);
                            dst_f32[k0] = dl0 * static_cast<float>(lut0[q0]);
                        }
                        const uint32_t k1 = k0 + 16u;
                        if (k1 < cols) {
                            const uint32_t q1 = ((w1 >> (2u * l)) & 3u) | (((hm >> (16u + l)) & 1u) << 2u);
                            dst_f32[k1] = dl1 * static_cast<float>(lut1[q1]);
                        }
                    }
                }
                break;
            }
            case QuantId::IQ3_KS:
            case QuantId::IQ3_XS: {
                const uint8_t* hdr     = tile + lane * 8u;
                const float    d       = f16_to_f32(read_le16(hdr + 0u));
                const uint16_t extra   = read_le16(hdr + 2u);
                const uint8_t* scales  = hdr + 4u;
                const uint8_t* ql_slab = tile + 256u;
                const uint8_t* qh_slab = tile + 256u + 2048u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const int32_t  ls  = static_cast<int32_t>(((scales[sb & 3u] >> (4u * (sb >> 2u))) & 0x0Fu) |
                                                              (((extra >> sb) & 1u) << 4u)) - 16;
                    const float    dl  = d * static_cast<float>(ls);
                    const int8_t*  lut = ((extra >> (8u + sb)) & 1u) ? (iq_tables::kValuesIq3Nl + 8) : iq_tables::kValuesIq3Nl;
                    const uint8_t* src = ql_slab + (sb * 32u + lane) * 8u;
                    const uint32_t w0  = read_le32(src + 0u);
                    const uint32_t w1  = read_le32(src + 4u);
                    const uint32_t hm  = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    for (uint32_t l = 0; l < 16u; ++l) {
                        const uint32_t k0 = col_start + sb * 32u + l;
                        if (k0 < cols) {
                            const uint32_t q0 = ((w0 >> (2u * l)) & 3u) | (((hm >> l) & 1u) << 2u);
                            dst_f32[k0] = dl * static_cast<float>(lut[q0]);
                        }
                        const uint32_t k1 = k0 + 16u;
                        if (k1 < cols) {
                            const uint32_t q1 = ((w1 >> (2u * l)) & 3u) | (((hm >> (16u + l)) & 1u) << 2u);
                            dst_f32[k1] = dl * static_cast<float>(lut[q1]);
                        }
                    }
                }
                break;
            }
            case QuantId::IQ4_NL: {
                const uint8_t* hdr     = tile + lane * 16u;
                const uint8_t* payload = tile + 512u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    d   = f16_to_f32(read_le16(hdr + 2u * sb));
                    const uint8_t* src = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = d * static_cast<float>(iq_tables::kValuesIq4Nl[src[i] & 0x0Fu]);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = d * static_cast<float>(iq_tables::kValuesIq4Nl[src[i] >> 4u]);
                        }
                    }
                }
                break;
            }
            case QuantId::IQ4_XS: {
                const uint8_t* hdr      = tile + lane * 8u;
                const float    d        = f16_to_f32(read_le16(hdr));
                const uint16_t scales_h = read_le16(hdr + 2u);
                const uint8_t* scales_l = hdr + 4u;
                const uint8_t* payload  = tile + 256u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint32_t ls  = ((scales_l[sb >> 1u] >> (4u * (sb & 1u))) & 0x0Fu) |
                                         (((scales_h >> (2u * sb)) & 3u) << 4u);
                    const float    dl  = d * static_cast<float>(static_cast<int32_t>(ls) - 32);
                    const uint8_t* src = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = dl * static_cast<float>(iq_tables::kValuesIq4Nl[src[i] & 0x0Fu]);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = dl * static_cast<float>(iq_tables::kValuesIq4Nl[src[i] >> 4u]);
                        }
                    }
                }
                break;
            }
            case QuantId::IQ4_K: {
                const uint8_t* hdr      = tile + lane * 16u;
                const float    d        = f16_to_f32(read_le16(hdr));
                const uint16_t extra    = read_le16(hdr + 2u);
                const uint8_t* scales_h = hdr + 4u;
                const uint8_t* scales_l = hdr + 8u;
                const uint8_t* payload  = tile + 512u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint32_t sh   = scales_h[sb >> 1u] >> (4u * (sb & 1u));
                    const int32_t  ls1  = static_cast<int32_t>((scales_l[sb] & 0x0Fu) | ((sh << 4u) & 0x30u)) - 32;
                    const int32_t  ls2  = static_cast<int32_t>((scales_l[sb] >> 4u) | ((sh << 2u) & 0x30u)) - 32;
                    const float    dl1  = d * static_cast<float>(ls1);
                    const float    dl2  = d * static_cast<float>(ls2);
                    const int8_t*  lut1 = ((extra >> (2u * sb)) & 1u) ? (iq_tables::kValuesIq4K + 16) : iq_tables::kValuesIq4K;
                    const int8_t*  lut2 = ((extra >> (2u * sb + 1u)) & 1u) ? (iq_tables::kValuesIq4K + 16) : iq_tables::kValuesIq4K;
                    const uint8_t* src  = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = dl1 * static_cast<float>(lut1[src[i] & 0x0Fu]);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = dl1 * static_cast<float>(lut1[src[i] >> 4u]);
                        }
                        const uint32_t k1 = col_start + sb * 32u + 16u + 2u * i;
                        if (k1 < cols) {
                            dst_f32[k1] = dl2 * static_cast<float>(lut2[src[8u + i] & 0x0Fu]);
                        }
                        if (k1 + 1u < cols) {
                            dst_f32[k1 + 1u] = dl2 * static_cast<float>(lut2[src[8u + i] >> 4u]);
                        }
                    }
                }
                break;
            }
            case QuantId::IQ4_KS: {
                const uint8_t* hdr     = tile + lane * 16u;
                const float    d       = std::bit_cast<float>(read_le32(hdr));
                const uint8_t* scales  = hdr + 4u;
                const uint8_t* payload = tile + 512u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint8_t  scb = scales[sb];
                    const int8_t*  lut = (scb & 1u) ? (iq_tables::kValuesIq4K + 16) : iq_tables::kValuesIq4K;
                    const int32_t  ls  = static_cast<int32_t>(scb & 254u) - 127;
                    const float    dl  = d * static_cast<float>(ls);
                    const uint8_t* src = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = dl * static_cast<float>(lut[src[i] & 0x0Fu]);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = dl * static_cast<float>(lut[src[i] >> 4u]);
                        }
                    }
                }
                break;
            }
            case QuantId::IQ5_K: {
                const uint8_t* hdr      = tile + lane * 16u;
                const float    d        = f16_to_f32(read_le16(hdr));
                const uint16_t extra    = read_le16(hdr + 2u);
                const uint8_t* scales_h = hdr + 4u;
                const uint8_t* scales_l = hdr + 8u;
                const uint8_t* qs_slab  = tile + 512u;
                const uint8_t* qh_slab  = tile + 512u + 4096u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint32_t sh      = scales_h[sb >> 1u] >> (4u * (sb & 1u));
                    const int32_t  ls1     = static_cast<int32_t>((scales_l[sb] & 0x0Fu) | ((sh << 4u) & 0x30u)) - 32;
                    const int32_t  ls2     = static_cast<int32_t>((scales_l[sb] >> 4u) | ((sh << 2u) & 0x30u)) - 32;
                    const float    dl1     = d * static_cast<float>(ls1);
                    const float    dl2     = d * static_cast<float>(ls2);
                    const int8_t*  lut1    = ((extra >> (2u * sb)) & 1u) ? (iq_tables::kValuesIq5Nl + 32) : iq_tables::kValuesIq5Nl;
                    const int8_t*  lut2    = ((extra >> (2u * sb + 1u)) & 1u) ? (iq_tables::kValuesIq5Nl + 32) : iq_tables::kValuesIq5Nl;
                    const uint8_t* src_q   = qs_slab + (sb * 32u + lane) * 16u;
                    const uint32_t qh_mask = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t l0 = 2u * i;
                        const uint32_t l1 = l0 + 1u;
                        const uint32_t q0 = (src_q[i] & 0x0Fu) | (((qh_mask >> l0) & 1u) << 4u);
                        const uint32_t q1 = (src_q[i] >> 4u) | (((qh_mask >> l1) & 1u) << 4u);
                        const uint32_t k0 = col_start + sb * 32u + l0;
                        if (k0 < cols) {
                            dst_f32[k0] = dl1 * static_cast<float>(lut1[q0]);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = dl1 * static_cast<float>(lut1[q1]);
                        }
                        const uint32_t h0 = 16u + l0;
                        const uint32_t h1 = h0 + 1u;
                        const uint32_t q2 = (src_q[8u + i] & 0x0Fu) | (((qh_mask >> h0) & 1u) << 4u);
                        const uint32_t q3 = (src_q[8u + i] >> 4u) | (((qh_mask >> h1) & 1u) << 4u);
                        const uint32_t k1 = col_start + sb * 32u + h0;
                        if (k1 < cols) {
                            dst_f32[k1] = dl2 * static_cast<float>(lut2[q2]);
                        }
                        if (k1 + 1u < cols) {
                            dst_f32[k1 + 1u] = dl2 * static_cast<float>(lut2[q3]);
                        }
                    }
                }
                break;
            }
            case QuantId::IQ6_K: {
                const uint8_t* hdr     = tile + lane * 4u;
                const float    d       = f16_to_f32(read_le16(hdr));
                const uint16_t extra   = read_le16(hdr + 2u);
                const auto*    scales  = reinterpret_cast<const int8_t*>(tile + 128u + lane * 16u);
                const uint8_t* ql_slab = tile + 640u;
                const uint8_t* qh_slab = tile + 640u + 4096u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const float    dl1  = d * static_cast<float>(scales[2u * sb]);
                    const float    dl2  = d * static_cast<float>(scales[2u * sb + 1u]);
                    const int8_t*  lut1 = ((extra >> (2u * sb)) & 1u) ? (iq_tables::kValuesIq6Nl + 64) : iq_tables::kValuesIq6Nl;
                    const int8_t*  lut2 = ((extra >> (2u * sb + 1u)) & 1u) ? (iq_tables::kValuesIq6Nl + 64) : iq_tables::kValuesIq6Nl;
                    const uint8_t* ql_p = ql_slab + (sb * 32u + lane) * 16u;
                    const uint32_t qh0  = read_le32(qh_slab + (sb * 32u + lane) * 8u);
                    const uint32_t qh1  = read_le32(qh_slab + (sb * 32u + lane) * 8u + 4u);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint8_t  b0 = ql_p[i >> 1u];
                        const uint32_t lo0 = ((i & 1u) == 0u) ? (b0 & 0x0Fu) : (b0 >> 4u);
                        const uint32_t hi0 = (qh0 >> (2u * i)) & 3u;
                        const uint32_t k0  = col_start + sb * 32u + i;
                        if (k0 < cols) {
                            dst_f32[k0] = dl1 * static_cast<float>(lut1[lo0 | (hi0 << 4u)]);
                        }
                        const uint8_t  b1 = ql_p[8u + (i >> 1u)];
                        const uint32_t lo1 = ((i & 1u) == 0u) ? (b1 & 0x0Fu) : (b1 >> 4u);
                        const uint32_t hi1 = (qh1 >> (2u * i)) & 3u;
                        const uint32_t k1  = k0 + 16u;
                        if (k1 < cols) {
                            dst_f32[k1] = dl2 * static_cast<float>(lut2[lo1 | (hi1 << 4u)]);
                        }
                    }
                }
                break;
            }
            case QuantId::Q4_1: {
                const uint8_t* dm03_hdr = tile + lane * 16u;
                const uint8_t* dm47_hdr = tile + 512u + lane * 16u;
                const uint8_t* payload  = tile + 1024u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint8_t* dm  = (sb < 4u) ? (dm03_hdr + sb * 4u) : (dm47_hdr + (sb - 4u) * 4u);
                    const float    d   = f16_to_f32(read_le16(dm + 0u));
                    const float    m   = f16_to_f32(read_le16(dm + 2u));
                    const uint8_t* src = payload + (sb * 32u + lane) * 16u;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t k0 = col_start + sb * 32u + 2u * i;
                        if (k0 < cols) {
                            dst_f32[k0] = std::fma(static_cast<float>(src[i] & 0x0Fu), d, m);
                        }
                        if (k0 + 1u < cols) {
                            dst_f32[k0 + 1u] = std::fma(static_cast<float>(src[i] >> 4u), d, m);
                        }
                    }
                }
                break;
            }
            case QuantId::Q5_1: {
                const uint8_t* dm03_hdr = tile + lane * 16u;
                const uint8_t* dm47_hdr = tile + 512u + lane * 16u;
                const uint8_t* qs_slab  = tile + 1024u;
                const uint8_t* qh_slab  = tile + 1024u + 4096u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint8_t* dm  = (sb < 4u) ? (dm03_hdr + sb * 4u) : (dm47_hdr + (sb - 4u) * 4u);
                    const float    d   = f16_to_f32(read_le16(dm + 0u));
                    const float    m   = f16_to_f32(read_le16(dm + 2u));
                    const uint8_t* src = qs_slab + (sb * 32u + lane) * 16u;
                    const uint32_t hm  = read_le32(qh_slab + (sb * 32u + lane) * 4u);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const uint32_t l0 = 2u * i;
                        const uint32_t l1 = l0 + 1u;
                        const uint32_t k0 = col_start + sb * 32u + l0;
                        if (k0 < cols) {
                            const uint32_t q0 = (src[i] & 0x0Fu) | (((hm >> l0) & 1u) << 4u);
                            dst_f32[k0] = std::fma(static_cast<float>(q0), d, m);
                        }
                        if (k0 + 1u < cols) {
                            const uint32_t q1 = (src[i] >> 4u) | (((hm >> l1) & 1u) << 4u);
                            dst_f32[k0 + 1u] = std::fma(static_cast<float>(q1), d, m);
                        }
                    }
                }
                break;
            }
            case QuantId::IQ1_S: {
                const float    d       = std::bit_cast<float>(read_le32(tile + lane * 4u));
                const uint8_t* qs_slab = tile + 128u;
                const uint8_t* qh_slab = tile + 128u + 1024u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint8_t* qsb   = qs_slab + (sb * 32u + lane) * 4u;
                    const uint16_t qhv   = read_le16(qh_slab + (sb * 32u + lane) * 2u);
                    const float    dl    = d * static_cast<float>(2u * ((qhv >> 12u) & 7u) + 1u);
                    const float    delta = (qhv & 0x8000u) ? -iq_tables::kIq1SDelta : iq_tables::kIq1SDelta;
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const uint32_t idx    = static_cast<uint32_t>(qsb[l]) |
                                                (((static_cast<uint32_t>(qhv) >> (3u * l)) & 7u) << 8u);
                        const uint16_t packed = iq_tables::kGridIq1SPacked[idx];
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const uint32_t k = col_start + sb * 32u + l * 8u + j;
                            if (k < cols) {
                                const int32_t gj = static_cast<int32_t>((packed >> (2u * j)) & 3u) - 1;
                                dst_f32[k] = dl * (static_cast<float>(gj) + delta);
                            }
                        }
                    }
                }
                break;
            }
            case QuantId::IQ1_M: {
                const float    d       = std::bit_cast<float>(read_le32(tile + lane * 4u));
                const uint8_t* sc_ptr  = tile + 128u + lane * 8u;
                const uint16_t sc[4]   = {
                    read_le16(sc_ptr + 0u),
                    read_le16(sc_ptr + 2u),
                    read_le16(sc_ptr + 4u),
                    read_le16(sc_ptr + 6u),
                };
                const uint8_t* qs_slab = tile + 384u;
                const uint8_t* qh_slab = tile + 384u + 1024u;
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint32_t sh  = 6u * (sb & 1u);
                    const uint16_t scw = sc[sb >> 1u];
                    const float    dl1 = d * static_cast<float>(2u * ((scw >> (sh + 0u)) & 7u) + 1u);
                    const float    dl2 = d * static_cast<float>(2u * ((scw >> (sh + 3u)) & 7u) + 1u);
                    const uint8_t* qsb = qs_slab + (sb * 32u + lane) * 4u;
                    const uint16_t qhv = read_le16(qh_slab + (sb * 32u + lane) * 2u);
                    for (uint32_t l = 0; l < 4u; ++l) {
                        const uint32_t nib    = (static_cast<uint32_t>(qhv) >> (4u * l)) & 0x0Fu;
                        const uint32_t idx    = static_cast<uint32_t>(qsb[l]) | ((nib & 7u) << 8u);
                        const float    delta  = (nib & 8u) ? -iq_tables::kIq1SDelta : iq_tables::kIq1SDelta;
                        const float    dl     = (l < 2u) ? dl1 : dl2;
                        const uint16_t packed = iq_tables::kGridIq1SPacked[idx];
                        for (uint32_t j = 0; j < 8u; ++j) {
                            const uint32_t k = col_start + sb * 32u + l * 8u + j;
                            if (k < cols) {
                                const int32_t gj = static_cast<int32_t>((packed >> (2u * j)) & 3u) - 1;
                                dst_f32[k] = dl * (static_cast<float>(gj) + delta);
                            }
                        }
                    }
                }
                break;
            }
            default:
                return core::Status::Error(
                    core::ErrorCode::UnsupportedFormat,
                    "dequantize_tile32x256_row_f32: unsupported quant");
        }
    }

    return core::Status::Ok();
}

float compute_tile32x256_fp8_w_scale(
    QuantId quant,
    std::span<const uint8_t> repacked_bytes,
    uint32_t rows,
    uint32_t cols) noexcept {
    if (quant == QuantId::FP8 || rows == 0u || cols == 0u) {
        return 1.0f;
    }
    const uint64_t expected = repacked_matrix_bytes(quant, rows, cols);
    if (expected == 0u || repacked_bytes.size() < expected) {
        return 1.0f;
    }
    const uint32_t tile_bytes  = repacked_tile_bytes(quant);
    const uint32_t n_row_tiles = static_cast<uint32_t>(align_up_32(rows) / kTileRows);
    const uint32_t n_col_tiles = static_cast<uint32_t>(align_up_256(cols) / kTileCols);

    float max_abs = 0.0f;
    switch (quant) {
        case QuantId::Q4_K:
        case QuantId::Q5_K: {
            const float q_max = (quant == QuantId::Q5_K) ? 31.0f : 15.0f;
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr = tile + static_cast<size_t>(lane) * 16u;
                        const float d    = f16_to_f32(read_le16(hdr));
                        const float dmin = f16_to_f32(read_le16(hdr + 2u));
                        uint8_t sc[8];
                        uint8_t m[8];
                        unpack_k4_scales_mins(hdr + 4u, sc, m);
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const float v0   = -dmin * static_cast<float>(m[sb]);
                            const float vmax = std::fma(d * static_cast<float>(sc[sb]), q_max, v0);
                            max_abs = std::max(max_abs, std::max(std::fabs(v0), std::fabs(vmax)));
                        }
                    }
                }
            }
            break;
        }
        case QuantId::Q6_K: {
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const float  d      = std::fabs(std::bit_cast<float>(read_le32(tile + lane * 4u)));
                        const auto*  scales = reinterpret_cast<const int8_t*>(tile + 128u + lane * 16u);
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const float sc = std::fabs(static_cast<float>(scales[i]));
                            max_abs = std::max(max_abs, d * sc * 32.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::Q8_0:
        case QuantId::Q4_0:
        case QuantId::Q5_0:
        case QuantId::IQ4_NL: {
            const float q_max = (quant == QuantId::Q8_0) ? 128.0f
                              : (quant == QuantId::Q4_0) ? 8.0f
                              : (quant == QuantId::Q5_0) ? 16.0f
                                                         : 127.0f;
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr = tile + static_cast<size_t>(lane) * 16u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const float d = std::fabs(f16_to_f32(read_le16(hdr + sb * 2u)));
                            max_abs = std::max(max_abs, d * q_max);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::BF16:
        case QuantId::F16: {
            const bool is_bf16 = (quant == QuantId::BF16);
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    const uint32_t col_start = ct * kTileCols;
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        const uint32_t k_base = col_start + c * 8u;
                        if (k_base >= cols) {
                            break;
                        }
                        const uint32_t lim = std::min<uint32_t>(8u, cols - k_base);
                        for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                            const uint8_t* src = tile + (c * 32u + lane) * 16u;
                            for (uint32_t i = 0u; i < lim; ++i) {
                                const uint16_t bits = read_le16(src + 2u * i);
                                const float    v    = std::fabs(is_bf16 ? bf16_to_f32(bits) : f16_to_f32(bits));
                                if (std::isfinite(v)) {
                                    max_abs = std::max(max_abs, v);
                                }
                            }
                        }
                    }
                }
            }
            break;
        }
        case QuantId::Q2_K: {
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const float    d      = f16_to_f32(read_le16(tile + lane * 4u));
                        const float    dmin   = f16_to_f32(read_le16(tile + lane * 4u + 2u));
                        const uint8_t* scales = tile + 128u + lane * 16u;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const float ds = d * static_cast<float>(scales[i] & 0x0Fu);
                            const float v0 = -dmin * static_cast<float>(scales[i] >> 4u);
                            const float v3 = std::fma(ds, 3.0f, v0);
                            max_abs = std::max(max_abs, std::max(std::fabs(v0), std::fabs(v3)));
                        }
                    }
                }
            }
            break;
        }
        case QuantId::Q3_K: {
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr = tile + lane * 16u;
                        const float    d   = std::fabs(f16_to_f32(read_le16(hdr)));
                        int8_t         sc[16];
                        unpack_q3k_scales(hdr + 4u, sc);
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            max_abs = std::max(max_abs, d * std::fabs(static_cast<float>(sc[i])) * 4.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::Q2_0: {
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr = tile + lane * 8u;
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const float d = std::fabs(f16_to_f32(read_le16(hdr + 2u * i)));
                            max_abs = std::max(max_abs, d * 2.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::Q4_1:
        case QuantId::Q5_1: {
            const float q_max = (quant == QuantId::Q5_1) ? 31.0f : 15.0f;
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* dm03 = tile + lane * 16u;
                        const uint8_t* dm47 = tile + 512u + lane * 16u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const uint8_t* dm   = (sb < 4u) ? (dm03 + sb * 4u) : (dm47 + (sb - 4u) * 4u);
                            const float    d    = f16_to_f32(read_le16(dm + 0u));
                            const float    m    = f16_to_f32(read_le16(dm + 2u));
                            const float    vmax = std::fma(q_max, d, m);
                            max_abs = std::max(max_abs, std::max(std::fabs(m), std::fabs(vmax)));
                        }
                    }
                }
            }
            break;
        }
        case QuantId::MXFP4: {
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr = tile + static_cast<size_t>(lane) * 8u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const float dh = e8m0_to_f32_half(hdr[sb]);
                            max_abs = std::max(max_abs, dh * 12.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::NVFP4: {
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr = tile + static_cast<size_t>(lane) * 16u;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const float dh = ue4m3_to_f32_half(hdr[i]);
                            max_abs = std::max(max_abs, dh * 12.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::IQ2_XXS: {
            // Max byte magnitude in kGridIq2Xxs is 43.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    const uint8_t* payload = tile + 128u;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const float d = std::fabs(std::bit_cast<float>(read_le32(tile + lane * 4u)));
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const uint32_t aux1 = read_le32(payload + (sb * 32u + lane) * 8u + 4u);
                            const float    db   = d * (0.5f + static_cast<float>(aux1 >> 28u)) * 0.25f;
                            max_abs = std::max(max_abs, db * 43.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::IQ2_XS:
        case QuantId::IQ2_S: {
            // Max byte magnitude in kGridIq2Xs / kGridIq2S is 43.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const float    d      = std::fabs(std::bit_cast<float>(read_le32(tile + lane * 4u)));
                        const uint8_t* scales = tile + 128u + lane * 8u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const float s_max = static_cast<float>(std::max<uint32_t>(scales[sb] & 0x0Fu, scales[sb] >> 4u));
                            const float db    = d * (0.5f + s_max) * 0.25f;
                            max_abs = std::max(max_abs, db * 43.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::IQ2_M: {
            // Max byte magnitude in kGridIq2S is 43.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr = tile + lane * 16u;
                        const float    d   = std::fabs(f16_to_f32(read_le16(hdr)));
                        uint8_t        sc6[16];
                        unpack_u6_16(hdr + 4u, sc6);
                        uint8_t max_sc = 0u;
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            max_sc = std::max(max_sc, sc6[i]);
                        }
                        const float db = d * (0.5f + static_cast<float>(max_sc)) * 0.125f;
                        max_abs = std::max(max_abs, db * 43.0f);
                    }
                }
            }
            break;
        }
        case QuantId::IQ3_XXS: {
            // Max byte magnitude in kGridIq3Xxs is 62.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    const uint8_t* aux_slab = tile + 128u + 2048u;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const float d = std::fabs(std::bit_cast<float>(read_le32(tile + lane * 4u)));
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const uint32_t aux32 = read_le32(aux_slab + (sb * 32u + lane) * 4u);
                            const float    db    = d * (0.5f + static_cast<float>(aux32 >> 28u)) * 0.5f;
                            max_abs = std::max(max_abs, db * 62.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::IQ3_S: {
            // Max byte magnitude in kGridIq3S is 15.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr    = tile + lane * 16u;
                        const float    d      = std::fabs(std::bit_cast<float>(read_le32(hdr)));
                        const uint8_t* scales = hdr + 4u;
                        uint32_t       max_sc = 0u;
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            max_sc = std::max(max_sc, std::max<uint32_t>(scales[i] & 0x0Fu, scales[i] >> 4u));
                        }
                        max_abs = std::max(max_abs, d * static_cast<float>(1u + 2u * max_sc) * 15.0f);
                    }
                }
            }
            break;
        }
        case QuantId::IQ3_K: {
            // Max |kValuesIq3Nl| is 63.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr      = tile + lane * 16u;
                        const float    d        = std::fabs(f16_to_f32(read_le16(hdr)));
                        const uint8_t* scales_l = hdr + 8u;
                        uint32_t       max_sc   = 0u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            max_sc = std::max(max_sc, std::max<uint32_t>(scales_l[sb] & 0x0Fu, scales_l[sb] >> 4u));
                        }
                        max_abs = std::max(max_abs, d * static_cast<float>(2u * max_sc + 1u) * 63.0f);
                    }
                }
            }
            break;
        }
        case QuantId::IQ3_KS:
        case QuantId::IQ3_XS: {
            // Max |kValuesIq3Nl| is 63.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr    = tile + lane * 8u;
                        const float    d      = std::fabs(f16_to_f32(read_le16(hdr)));
                        const uint16_t extra  = read_le16(hdr + 2u);
                        const uint8_t* scales = hdr + 4u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const int32_t ls = static_cast<int32_t>(
                                ((scales[sb & 3u] >> (4u * (sb >> 2u))) & 0x0Fu) |
                                (((extra >> sb) & 1u) << 4u)) - 16;
                            max_abs = std::max(max_abs, d * std::fabs(static_cast<float>(ls)) * 63.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::IQ4_XS: {
            // Max |kValuesIq4Nl| is 127.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr      = tile + lane * 8u;
                        const float    d        = std::fabs(f16_to_f32(read_le16(hdr)));
                        const uint16_t scales_h = read_le16(hdr + 2u);
                        const uint8_t* scales_l = hdr + 4u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const uint32_t ls = ((scales_l[sb >> 1u] >> (4u * (sb & 1u))) & 0x0Fu) |
                                                (((scales_h >> (2u * sb)) & 3u) << 4u);
                            const float    dl = d * std::fabs(static_cast<float>(static_cast<int32_t>(ls) - 32));
                            max_abs = std::max(max_abs, dl * 127.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::IQ4_K:
        case QuantId::IQ5_K: {
            // Max |kValuesIq4K| is 127, max |kValuesIq5Nl| is 126.
            const float lut_max = (quant == QuantId::IQ5_K) ? 126.0f : 127.0f;
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr      = tile + lane * 16u;
                        const float    d        = std::fabs(f16_to_f32(read_le16(hdr)));
                        const uint8_t* scales_h = hdr + 4u;
                        const uint8_t* scales_l = hdr + 8u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const uint32_t sh  = scales_h[sb >> 1u] >> (4u * (sb & 1u));
                            const int32_t  ls1 = static_cast<int32_t>((scales_l[sb] & 0x0Fu) | ((sh << 4u) & 0x30u)) - 32;
                            const int32_t  ls2 = static_cast<int32_t>((scales_l[sb] >> 4u) | ((sh << 2u) & 0x30u)) - 32;
                            const float    m_l = std::max(std::fabs(static_cast<float>(ls1)),
                                                          std::fabs(static_cast<float>(ls2)));
                            max_abs = std::max(max_abs, d * m_l * lut_max);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::IQ4_KS: {
            // Max |kValuesIq4K| is 127.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const uint8_t* hdr    = tile + lane * 16u;
                        const float    d      = std::fabs(std::bit_cast<float>(read_le32(hdr)));
                        const uint8_t* scales = hdr + 4u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const int32_t ls = static_cast<int32_t>(scales[sb] & 254u) - 127;
                            max_abs = std::max(max_abs, d * std::fabs(static_cast<float>(ls)) * 127.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::IQ6_K: {
            // Max |kValuesIq6Nl| is 127.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const float d      = std::fabs(f16_to_f32(read_le16(tile + lane * 4u)));
                        const auto* scales = reinterpret_cast<const int8_t*>(tile + 128u + lane * 16u);
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            max_abs = std::max(max_abs, d * std::fabs(static_cast<float>(scales[i])) * 127.0f);
                        }
                    }
                }
            }
            break;
        }
        case QuantId::IQ1_S: {
            // gj in {-1, 0, +1}, delta in {-0.125, +0.125} -> max |gj + delta| = 1.125f.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile    =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    const uint8_t* qh_slab = tile + 128u + 1024u;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const float d = std::fabs(std::bit_cast<float>(read_le32(tile + lane * 4u)));
                        uint32_t max_sc = 0u;
                        for (uint32_t sb = 0u; sb < 8u; ++sb) {
                            const uint16_t qhv = read_le16(qh_slab + (sb * 32u + lane) * 2u);
                            max_sc = std::max<uint32_t>(max_sc, (static_cast<uint32_t>(qhv) >> 12u) & 7u);
                        }
                        max_abs = std::max(max_abs, d * static_cast<float>(2u * max_sc + 1u) * 1.125f);
                    }
                }
            }
            break;
        }
        case QuantId::IQ1_M: {
            // gj in {-1, 0, +1}, delta in {-0.125, +0.125} -> max |gj + delta| = 1.125f.
            for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
                const uint32_t valid_lanes = std::min<uint32_t>(kTileRows, rows - rt * kTileRows);
                for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
                    const uint8_t* tile =
                        repacked_bytes.data() +
                        (static_cast<size_t>(rt) * n_col_tiles + ct) * tile_bytes;
                    for (uint32_t lane = 0u; lane < valid_lanes; ++lane) {
                        const float    d      = std::fabs(std::bit_cast<float>(read_le32(tile + lane * 4u)));
                        const uint8_t* sc_ptr = tile + 128u + lane * 8u;
                        uint32_t max_sc = 0u;
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint16_t scw = read_le16(sc_ptr + i * 2u);
                            max_sc = std::max<uint32_t>(max_sc, (scw >> 0u) & 7u);
                            max_sc = std::max<uint32_t>(max_sc, (scw >> 3u) & 7u);
                            max_sc = std::max<uint32_t>(max_sc, (scw >> 6u) & 7u);
                            max_sc = std::max<uint32_t>(max_sc, (scw >> 9u) & 7u);
                        }
                        max_abs = std::max(max_abs, d * static_cast<float>(2u * max_sc + 1u) * 1.125f);
                    }
                }
            }
            break;
        }
        default:
            return 1.0f;
    }

    if (!(max_abs > 1e-30f) || !std::isfinite(max_abs)) {
        return 1.0f;
    }
    // Exact power-of-two scaling (zero IEEE-754 mantissa rounding loss) targeting 240.0f (0x77,
    // exact in OCP FP8 E4M3FN with strict headroom below 448.0f / 0x7F NaN across FP16 rounding).
    int exp = 0;
    (void)std::frexp(240.0f / max_abs, &exp);
    const int clamped_exp = std::clamp(exp - 1, -12, 14);
    return std::ldexp(1.0f, clamped_exp);
}

core::Status repack_gguf_rows_compact(
    QuantId quant,
    std::span<const uint8_t> src_raw_bytes,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    std::span<uint8_t> dst_bytes,
    float* out_fp8_w_scale) {
    if (row_end < row_start || cols == 0u || !is_valid_quant_id(quant)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_compact: invalid quant or matrix dimensions");
    }
    const uint32_t rows = row_end - row_start;
    if (rows == 0u) {
        if (out_fp8_w_scale != nullptr) {
            *out_fp8_w_scale = 1.0f;
        }
        return core::Status::Ok();
    }
    const uint64_t full_bytes    = repacked_matrix_bytes(quant, rows, cols);
    const uint64_t compact_bytes = repacked_compact_matrix_bytes(quant, rows, cols);
    if (compact_bytes == 0u || dst_bytes.size() < compact_bytes) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "repack_gguf_rows_compact: destination buffer too small");
    }
    if (compact_bytes == full_bytes) {
        if (auto st = repack_gguf_rows_to_tile32x256(
                quant, src_raw_bytes, row_start, row_end, cols, dst_bytes); !st.ok()) {
            return st;
        }
        if (out_fp8_w_scale != nullptr) {
            *out_fp8_w_scale = compute_tile32x256_fp8_w_scale(quant, dst_bytes, rows, cols);
        }
        return core::Status::Ok();
    }

    const uint64_t full_rt_bytes    = repacked_matrix_bytes(quant, kTileRows, cols);
    const uint64_t compact_rt_bytes = repacked_row_tile_bytes(quant, cols);
    const uint32_t n_row_tiles      = static_cast<uint32_t>(align_up_32(rows) / kTileRows);
    std::vector<uint8_t> rt_tmp(static_cast<size_t>(full_rt_bytes), 0u);
    float min_w_scale = std::numeric_limits<float>::infinity();

    for (uint32_t rt = 0u; rt < n_row_tiles; ++rt) {
        const uint32_t r0 = row_start + rt * kTileRows;
        const uint32_t r1 = std::min(row_end, r0 + kTileRows);
        if (auto st = repack_gguf_rows_to_tile32x256(
                quant, src_raw_bytes, r0, r1, cols, rt_tmp); !st.ok()) {
            return st;
        }
        if (out_fp8_w_scale != nullptr) {
            const float s = compute_tile32x256_fp8_w_scale(quant, rt_tmp, r1 - r0, cols);
            if (std::isfinite(s) && s > 0.0f) {
                min_w_scale = std::min(min_w_scale, s);
            }
        }
        std::memcpy(
            dst_bytes.data() + static_cast<size_t>(rt) * static_cast<size_t>(compact_rt_bytes),
            rt_tmp.data(),
            static_cast<size_t>(compact_rt_bytes));
    }
    if (out_fp8_w_scale != nullptr) {
        *out_fp8_w_scale = (std::isfinite(min_w_scale) && min_w_scale > 0.0f) ? min_w_scale : 1.0f;
    }
    return core::Status::Ok();
}

} // namespace valinor::engine::kernels
