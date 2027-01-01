#pragma once

#include "valinor/core/gguf.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace valinor::engine::kernels {

// Canonical 128B-aligned RDNA VRAM tile geometry (ADR-0008).
inline constexpr uint32_t kTileRows      = 32;
inline constexpr uint32_t kTileCols      = 256;
inline constexpr uint32_t kTileSlabAlign = 128;

// All 33 active Tier-A quantization types (ADR-0008).
// Milestone 1 active compiled set: {Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16}.
enum class QuantId : uint8_t {
    Q4_K    = 0,
    Q5_K    = 1,
    Q6_K    = 2,
    Q8_0    = 3,
    BF16    = 4,
    F16     = 5,
    // Remaining active Tier-A formats (M1B+)
    Q2_K    = 6,
    Q3_K    = 7,
    Q2_0    = 8,
    Q4_0    = 9,
    Q5_0    = 10,
    MXFP4   = 11,
    NVFP4   = 12,
    FP8     = 13,
    IQ2_XXS = 14,
    IQ2_XS  = 15,
    IQ2_S   = 16,
    IQ2_M   = 17,
    IQ3_XXS = 18,
    IQ3_XS  = 19,
    IQ3_S   = 20,
    IQ3_K   = 21,
    IQ3_KS  = 22,
    IQ4_NL  = 23,
    IQ4_XS  = 24,
    IQ4_K   = 25,
    IQ4_KS  = 26,
    IQ5_K   = 27,
    IQ6_K   = 28,
    // M1C expansion (Q4_1, Q5_1, IQ1_S, IQ1_M -> 33 active Tier-A quants)
    Q4_1    = 29,
    Q5_1    = 30,
    IQ1_S   = 31,
    IQ1_M   = 32,
    Unknown = 255,
};

inline constexpr uint32_t kNumActiveTierAQuants = 33;

inline constexpr std::array<QuantId, 6> kM1ActiveQuants = {
    QuantId::Q4_K,
    QuantId::Q5_K,
    QuantId::Q6_K,
    QuantId::Q8_0,
    QuantId::BF16,
    QuantId::F16,
};

// All 33 implemented Tier-A QuantTrait<Q> plugins (M1 6 + WP 1B.1A 8 + WP 1B.1B 15 IQ + M1C 4).
inline constexpr std::array<QuantId, kNumActiveTierAQuants> kImplementedQuants = {
    QuantId::Q4_K,    QuantId::Q5_K,    QuantId::Q6_K,    QuantId::Q8_0,
    QuantId::BF16,    QuantId::F16,     QuantId::Q2_K,    QuantId::Q3_K,
    QuantId::Q2_0,    QuantId::Q4_0,    QuantId::Q5_0,    QuantId::MXFP4,
    QuantId::NVFP4,   QuantId::FP8,     QuantId::IQ2_XXS, QuantId::IQ2_XS,
    QuantId::IQ2_S,   QuantId::IQ2_M,   QuantId::IQ3_XXS, QuantId::IQ3_XS,
    QuantId::IQ3_S,   QuantId::IQ3_K,   QuantId::IQ3_KS,  QuantId::IQ4_NL,
    QuantId::IQ4_XS,  QuantId::IQ4_K,   QuantId::IQ4_KS,  QuantId::IQ5_K,
    QuantId::IQ6_K,   QuantId::Q4_1,    QuantId::Q5_1,    QuantId::IQ1_S,
    QuantId::IQ1_M,
};

inline constexpr std::array<QuantId, kNumActiveTierAQuants> kAllTierAQuantIds = {
    QuantId::Q4_K,    QuantId::Q5_K,    QuantId::Q6_K,    QuantId::Q8_0,
    QuantId::BF16,    QuantId::F16,     QuantId::Q2_K,    QuantId::Q3_K,
    QuantId::Q2_0,    QuantId::Q4_0,    QuantId::Q5_0,    QuantId::MXFP4,
    QuantId::NVFP4,   QuantId::FP8,     QuantId::IQ2_XXS, QuantId::IQ2_XS,
    QuantId::IQ2_S,   QuantId::IQ2_M,   QuantId::IQ3_XXS, QuantId::IQ3_XS,
    QuantId::IQ3_S,   QuantId::IQ3_K,   QuantId::IQ3_KS,  QuantId::IQ4_NL,
    QuantId::IQ4_XS,  QuantId::IQ4_K,   QuantId::IQ4_KS,  QuantId::IQ5_K,
    QuantId::IQ6_K,   QuantId::Q4_1,    QuantId::Q5_1,    QuantId::IQ1_S,
    QuantId::IQ1_M,
};

enum class WeightLayout : uint8_t {
    RawGguf                   = 0,
    RdnaTile32x256            = 1,
    RdnaTile32x256CompactTail = 2,
};

struct RepackedTileGeometry {
    uint32_t header_bytes  = 0; // Always a multiple of 128 B
    uint32_t payload_bytes = 0; // Always a multiple of 128 B
    uint32_t tile_bytes    = 0; // header_bytes + payload_bytes (multiple of 128 B)
};

// Pure-C++ alignment helpers (Zone 1)
[[nodiscard]] constexpr uint64_t align_up_32(uint64_t value) noexcept {
    return (value + 31ull) & ~31ull;
}

[[nodiscard]] constexpr uint64_t align_up_128(uint64_t value) noexcept {
    return (value + 127ull) & ~127ull;
}

[[nodiscard]] constexpr uint64_t align_up_256(uint64_t value) noexcept {
    return (value + 255ull) & ~255ull;
}

// QuantId <-> GgufQuantType & metadata helpers (Zone 1)
[[nodiscard]] QuantId             quant_id_from_gguf(core::GgufQuantType type) noexcept;
[[nodiscard]] core::GgufQuantType quant_id_to_gguf(QuantId quant) noexcept;
[[nodiscard]] std::string_view    quant_id_name(QuantId quant) noexcept;
[[nodiscard]] QuantId             parse_quant_id(std::string_view name) noexcept;
[[nodiscard]] bool                is_valid_quant_id(QuantId quant) noexcept;
[[nodiscard]] bool                is_m1_active_quant(QuantId quant) noexcept;
[[nodiscard]] bool                is_implemented_quant(QuantId quant) noexcept;
[[nodiscard]] std::string_view    weight_layout_name(WeightLayout layout) noexcept;

// Canonical 32x256 repacked tile geometry & raw GGUF row geometry (Zone 1)
[[nodiscard]] RepackedTileGeometry repacked_tile_geometry(QuantId quant) noexcept;
[[nodiscard]] uint32_t             repacked_tile_bytes(QuantId quant) noexcept;
[[nodiscard]] uint64_t             repacked_matrix_bytes(QuantId quant, uint32_t rows, uint32_t cols) noexcept;
// Trait-driven compact tail geometry (purely driven by QK <= 64 & subblock-linear payload layout):
// Full 256-col tiles stay unchanged; final partial tile trims unused tail subblocks (128B-aligned).
// Identical to repacked_matrix_bytes whenever cols % 256 == 0 or QK == 256.
[[nodiscard]] bool                 quant_supports_compact_tail(QuantId quant) noexcept;
[[nodiscard]] uint32_t             repacked_tail_tile_bytes(QuantId quant, uint32_t cols) noexcept;
[[nodiscard]] uint64_t             repacked_row_tile_bytes(QuantId quant, uint32_t cols) noexcept;
[[nodiscard]] uint64_t             repacked_compact_matrix_bytes(QuantId quant, uint32_t rows, uint32_t cols) noexcept;
[[nodiscard]] uint32_t             gguf_quant_block_size(QuantId quant) noexcept;
[[nodiscard]] uint32_t             gguf_quant_block_bytes(QuantId quant) noexcept;
[[nodiscard]] uint64_t             raw_gguf_row_bytes(QuantId quant, uint32_t cols) noexcept;

// WeightTensor descriptor carrying per-matrix QuantId and tile envelope geometry (ADR-0004, ADR-0008).
struct WeightTensor {
    const void*  data                 = nullptr;
    uint32_t     rows                 = 0; // Logical output rows N
    uint32_t     cols                 = 0; // Logical input columns K
    uint32_t     padded_rows          = 0; // align_up_32(rows)
    uint32_t     padded_cols          = 0; // align_up_256(cols)
    QuantId      quant                = QuantId::Unknown;
    WeightLayout layout               = WeightLayout::RdnaTile32x256;
    uint32_t     tile_byte_stride     = 0; // Bytes per full 32x256 tile
    uint32_t     row_tile_byte_stride = 0; // Bytes per 32-row tile strip (n_col_tiles*tile_stride or compact tail)
    uint32_t     header_bytes         = 0; // 128B-aligned header slab per tile
    uint32_t     payload_bytes        = 0; // 128B-aligned payload slab per tile
    float        fp8_w_scale          = 1.0f; // Exact power-of-2 pre-scale mapping weights cleanly into FP8 E4M3FN [-240, 240]

    [[nodiscard]] static WeightTensor make_repacked(
        const void* device_ptr,
        uint32_t rows,
        uint32_t cols,
        QuantId quant) noexcept;

    [[nodiscard]] static WeightTensor make_repacked_compact(
        const void* device_ptr,
        uint32_t rows,
        uint32_t cols,
        QuantId quant) noexcept;

    [[nodiscard]] uint32_t tile_rows_count() const noexcept {
        return padded_rows / kTileRows;
    }

    [[nodiscard]] uint32_t tile_cols_count() const noexcept {
        return padded_cols / kTileCols;
    }

    [[nodiscard]] uint32_t effective_row_tile_stride() const noexcept {
        return (row_tile_byte_stride > 0u)
                   ? row_tile_byte_stride
                   : (tile_cols_count() * tile_byte_stride);
    }

    [[nodiscard]] uint64_t total_bytes() const noexcept {
        return static_cast<uint64_t>(tile_rows_count()) *
               static_cast<uint64_t>(effective_row_tile_stride());
    }

    [[nodiscard]] bool valid() const noexcept;
};

} // namespace valinor::engine::kernels
