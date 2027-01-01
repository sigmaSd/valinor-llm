#include "valinor/engine/kernels/weight_tensor.hpp"

#include <algorithm>
#include <cctype>
#include <string>

namespace valinor::engine::kernels {

namespace {

struct QuantDescriptor {
    QuantId             id;
    core::GgufQuantType gguf;
    std::string_view    name;
    uint32_t            block_size;
    uint32_t            block_bytes;
    RepackedTileGeometry tile_geom;
    bool                m1_active;
    bool                implemented;
};

constexpr QuantDescriptor kQuantTable[kNumActiveTierAQuants] = {
    // M1 Active 6 quants (exact 128B-aligned 32x256 tile geometry)
    {QuantId::Q4_K,    core::GgufQuantType::Q4_K,    "Q4_K",    256, 144, {512,  4096,  4608},  true,  true},
    {QuantId::Q5_K,    core::GgufQuantType::Q5_K,    "Q5_K",    256, 176, {512,  5120,  5632},  true,  true},
    {QuantId::Q6_K,    core::GgufQuantType::Q6_K,    "Q6_K",    256, 210, {640,  6144,  6784},  true,  true},
    {QuantId::Q8_0,    core::GgufQuantType::Q8_0,    "Q8_0",    32,  34,  {512,  8192,  8704},  true,  true},
    {QuantId::BF16,    core::GgufQuantType::BF16,    "BF16",    1,   2,   {0,    16384, 16384}, true,  true},
    {QuantId::F16,     core::GgufQuantType::F16,     "F16",     1,   2,   {0,    16384, 16384}, true,  true},
    // WP 1B.1A 8 Standard / FP / K Tier-A plugins (exact 128B-aligned 32x256 tile geometry)
    {QuantId::Q2_K,    core::GgufQuantType::Q2_K,    "Q2_K",    256, 84,  {640,  2048,  2688},  false, true},
    {QuantId::Q3_K,    core::GgufQuantType::Q3_K,    "Q3_K",    256, 110, {512,  3072,  3584},  false, true},
    {QuantId::Q2_0,    core::GgufQuantType::Q2_0,    "Q2_0",    64,  18,  {256,  2048,  2304},  false, true},
    {QuantId::Q4_0,    core::GgufQuantType::Q4_0,    "Q4_0",    32,  18,  {512,  4096,  4608},  false, true},
    {QuantId::Q5_0,    core::GgufQuantType::Q5_0,    "Q5_0",    32,  22,  {512,  5120,  5632},  false, true},
    {QuantId::MXFP4,   core::GgufQuantType::MXFP4,   "MXFP4",   32,  17,  {256,  4096,  4352},  false, true},
    {QuantId::NVFP4,   core::GgufQuantType::NVFP4,   "NVFP4",   64,  36,  {512,  4096,  4608},  false, true},
    {QuantId::FP8,     core::GgufQuantType::FP8,     "FP8",     1,   1,   {0,    8192,  8192},  false, true},
    // WP 1B.1B 15 Active Tier-A IQ* plugins (exact 128B-aligned 32x256 tile geometry)
    {QuantId::IQ2_XXS, core::GgufQuantType::IQ2_XXS, "IQ2_XXS", 256, 66,  {128,  2048,  2176},  false, true},
    {QuantId::IQ2_XS,  core::GgufQuantType::IQ2_XS,  "IQ2_XS",  256, 74,  {384,  2048,  2432},  false, true},
    {QuantId::IQ2_S,   core::GgufQuantType::IQ2_S,   "IQ2_S",   256, 82,  {384,  2304,  2688},  false, true},
    {QuantId::IQ2_M,   core::GgufQuantType::IQ2_M,   "IQ2_M",   256, 86,  {512,  2304,  2816},  false, true},
    {QuantId::IQ3_XXS, core::GgufQuantType::IQ3_XXS, "IQ3_XXS", 256, 98,  {128,  3072,  3200},  false, true},
    {QuantId::IQ3_XS,  core::GgufQuantType::IQ3_XS,  "IQ3_XS",  256, 104, {256,  3072,  3328},  false, true},
    {QuantId::IQ3_S,   core::GgufQuantType::IQ3_S,   "IQ3_S",   256, 110, {512,  3072,  3584},  false, true},
    {QuantId::IQ3_K,   core::GgufQuantType::IQ3_K,   "IQ3_K",   256, 110, {512,  3072,  3584},  false, true},
    {QuantId::IQ3_KS,  core::GgufQuantType::IQ3_KS,  "IQ3_KS",  256, 104, {256,  3072,  3328},  false, true},
    {QuantId::IQ4_NL,  core::GgufQuantType::IQ4_NL,  "IQ4_NL",  32,  18,  {512,  4096,  4608},  false, true},
    {QuantId::IQ4_XS,  core::GgufQuantType::IQ4_XS,  "IQ4_XS",  256, 136, {256,  4096,  4352},  false, true},
    {QuantId::IQ4_K,   core::GgufQuantType::IQ4_K,   "IQ4_K",   256, 144, {512,  4096,  4608},  false, true},
    {QuantId::IQ4_KS,  core::GgufQuantType::IQ4_KS,  "IQ4_KS",  256, 140, {512,  4096,  4608},  false, true},
    {QuantId::IQ5_K,   core::GgufQuantType::IQ5_K,   "IQ5_K",   256, 176, {512,  5120,  5632},  false, true},
    {QuantId::IQ6_K,   core::GgufQuantType::IQ6_K,   "IQ6_K",   256, 212, {640,  6144,  6784},  false, true},
    // M1C 4 Active Tier-A plugins (Q4_1, Q5_1, IQ1_S, IQ1_M -> 33 total)
    {QuantId::Q4_1,    core::GgufQuantType::Q4_1,    "Q4_1",    32,  20,  {1024, 4096,  5120},  false, true},
    {QuantId::Q5_1,    core::GgufQuantType::Q5_1,    "Q5_1",    32,  24,  {1024, 5120,  6144},  false, true},
    {QuantId::IQ1_S,   core::GgufQuantType::IQ1_S,   "IQ1_S",   256, 50,  {128,  1536,  1664},  false, true},
    {QuantId::IQ1_M,   core::GgufQuantType::IQ1_M,   "IQ1_M",   256, 56,  {384,  1536,  1920},  false, true},
};

consteval bool verify_table_invariants() noexcept {
    for (uint32_t i = 0; i < kNumActiveTierAQuants; ++i) {
        const auto& e = kQuantTable[i];
        if (static_cast<uint32_t>(e.id) != i) {
            return false;
        }
        if ((e.tile_geom.header_bytes % kTileSlabAlign) != 0) {
            return false;
        }
        if ((e.tile_geom.payload_bytes % kTileSlabAlign) != 0) {
            return false;
        }
        if (e.tile_geom.tile_bytes != e.tile_geom.header_bytes + e.tile_geom.payload_bytes) {
            return false;
        }
    }
    return true;
}

static_assert(verify_table_invariants(), "QuantTable entries must have 128B-aligned slabs and contiguous IDs");

const QuantDescriptor* find_descriptor(QuantId quant) noexcept {
    const auto idx = static_cast<uint32_t>(quant);
    if (idx >= kNumActiveTierAQuants) {
        return nullptr;
    }
    return &kQuantTable[idx];
}

} // namespace

QuantId quant_id_from_gguf(core::GgufQuantType type) noexcept {
    for (const auto& entry : kQuantTable) {
        if (entry.gguf == type) {
            return entry.id;
        }
    }
    return QuantId::Unknown;
}

core::GgufQuantType quant_id_to_gguf(QuantId quant) noexcept {
    const auto* desc = find_descriptor(quant);
    return desc != nullptr ? desc->gguf : core::GgufQuantType::Unknown;
}

std::string_view quant_id_name(QuantId quant) noexcept {
    const auto* desc = find_descriptor(quant);
    return desc != nullptr ? desc->name : "UNKNOWN";
}

QuantId parse_quant_id(std::string_view name) noexcept {
    std::string upper;
    upper.reserve(name.size());
    for (char c : name) {
        upper.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
    for (const auto& entry : kQuantTable) {
        if (entry.name == upper) {
            return entry.id;
        }
    }
    return QuantId::Unknown;
}

bool is_valid_quant_id(QuantId quant) noexcept {
    return find_descriptor(quant) != nullptr;
}

bool is_m1_active_quant(QuantId quant) noexcept {
    const auto* desc = find_descriptor(quant);
    return desc != nullptr && desc->m1_active;
}

bool is_implemented_quant(QuantId quant) noexcept {
    const auto* desc = find_descriptor(quant);
    return desc != nullptr && desc->implemented;
}

std::string_view weight_layout_name(WeightLayout layout) noexcept {
    switch (layout) {
        case WeightLayout::RawGguf:                   return "RawGguf";
        case WeightLayout::RdnaTile32x256:            return "RdnaTile32x256";
        case WeightLayout::RdnaTile32x256CompactTail: return "RdnaTile32x256CompactTail";
    }
    return "Unknown";
}

RepackedTileGeometry repacked_tile_geometry(QuantId quant) noexcept {
    const auto* desc = find_descriptor(quant);
    return desc != nullptr ? desc->tile_geom : RepackedTileGeometry{};
}

uint32_t repacked_tile_bytes(QuantId quant) noexcept {
    return repacked_tile_geometry(quant).tile_bytes;
}

uint64_t repacked_matrix_bytes(QuantId quant, uint32_t rows, uint32_t cols) noexcept {
    if (rows == 0 || cols == 0) {
        return 0;
    }
    const uint32_t tile_bytes = repacked_tile_bytes(quant);
    if (tile_bytes == 0) {
        return 0;
    }
    const uint64_t n_row_tiles = align_up_32(rows) / kTileRows;
    const uint64_t n_col_tiles = align_up_256(cols) / kTileCols;
    return n_row_tiles * n_col_tiles * static_cast<uint64_t>(tile_bytes);
}

bool quant_supports_compact_tail(QuantId quant) noexcept {
    const auto* desc = find_descriptor(quant);
    if (desc == nullptr || desc->block_size > 64u) {
        return false;
    }
    // Q5_0 / Q5_1 store a separate trailing qh slab after all 8 qs subblocks;
    // all other QK <= 64 quants are strictly subblock-linear across sb = 0..7.
    return (quant != QuantId::Q5_0) && (quant != QuantId::Q5_1);
}

uint32_t repacked_tail_tile_bytes(QuantId quant, uint32_t cols) noexcept {
    const auto geom = repacked_tile_geometry(quant);
    if (geom.tile_bytes == 0u || cols == 0u) {
        return 0u;
    }
    const uint32_t rem = cols % kTileCols;
    if (rem == 0u) {
        return 0u;
    }
    if (!quant_supports_compact_tail(quant)) {
        return geom.tile_bytes;
    }
    const uint32_t rem_sb = (rem + 31u) / 32u; // 1..7 subblocks of 32 columns
    const uint64_t tail_payload = align_up_128(
        (static_cast<uint64_t>(geom.payload_bytes) * rem_sb) / 8ull);
    return static_cast<uint32_t>(std::min<uint64_t>(
        geom.tile_bytes, static_cast<uint64_t>(geom.header_bytes) + tail_payload));
}

uint64_t repacked_row_tile_bytes(QuantId quant, uint32_t cols) noexcept {
    const uint32_t tile_bytes = repacked_tile_bytes(quant);
    if (tile_bytes == 0u || cols == 0u) {
        return 0u;
    }
    const uint64_t n_full = static_cast<uint64_t>(cols / kTileCols);
    return n_full * static_cast<uint64_t>(tile_bytes) +
           static_cast<uint64_t>(repacked_tail_tile_bytes(quant, cols));
}

uint64_t repacked_compact_matrix_bytes(QuantId quant, uint32_t rows, uint32_t cols) noexcept {
    if (rows == 0u || cols == 0u) {
        return 0u;
    }
    const uint64_t n_row_tiles = align_up_32(rows) / kTileRows;
    return n_row_tiles * repacked_row_tile_bytes(quant, cols);
}

uint32_t gguf_quant_block_size(QuantId quant) noexcept {
    const auto* desc = find_descriptor(quant);
    return desc != nullptr ? desc->block_size : 0;
}

uint32_t gguf_quant_block_bytes(QuantId quant) noexcept {
    const auto* desc = find_descriptor(quant);
    return desc != nullptr ? desc->block_bytes : 0;
}

uint64_t raw_gguf_row_bytes(QuantId quant, uint32_t cols) noexcept {
    const auto* desc = find_descriptor(quant);
    if (desc == nullptr || cols == 0 || (cols % desc->block_size) != 0) {
        return 0;
    }
    return (static_cast<uint64_t>(cols) / desc->block_size) * desc->block_bytes;
}

WeightTensor WeightTensor::make_repacked(
    const void* device_ptr,
    uint32_t rows,
    uint32_t cols,
    QuantId quant) noexcept {
    WeightTensor w{};
    w.data   = device_ptr;
    w.rows   = rows;
    w.cols   = cols;
    w.quant  = quant;
    w.layout = WeightLayout::RdnaTile32x256;
    const auto geom = repacked_tile_geometry(quant);
    if (rows > 0 && cols > 0 && geom.tile_bytes > 0) {
        w.padded_rows          = static_cast<uint32_t>(align_up_32(rows));
        w.padded_cols          = static_cast<uint32_t>(align_up_256(cols));
        w.tile_byte_stride     = geom.tile_bytes;
        w.row_tile_byte_stride = (w.padded_cols / kTileCols) * geom.tile_bytes;
        w.header_bytes         = geom.header_bytes;
        w.payload_bytes        = geom.payload_bytes;
    }
    return w;
}

WeightTensor WeightTensor::make_repacked_compact(
    const void* device_ptr,
    uint32_t rows,
    uint32_t cols,
    QuantId quant) noexcept {
    WeightTensor w = make_repacked(device_ptr, rows, cols, quant);
    if (rows > 0 && cols > 0 && w.tile_byte_stride > 0u) {
        const uint32_t compact_stride = static_cast<uint32_t>(repacked_row_tile_bytes(quant, cols));
        if (compact_stride > 0u && compact_stride < w.row_tile_byte_stride) {
            w.layout               = WeightLayout::RdnaTile32x256CompactTail;
            w.row_tile_byte_stride = compact_stride;
        }
    }
    return w;
}

bool WeightTensor::valid() const noexcept {
    if (data == nullptr || rows == 0 || cols == 0) {
        return false;
    }
    if (!is_valid_quant_id(quant) ||
        (layout != WeightLayout::RdnaTile32x256 && layout != WeightLayout::RdnaTile32x256CompactTail)) {
        return false;
    }
    const auto geom = repacked_tile_geometry(quant);
    const uint32_t expected_row_stride =
        (layout == WeightLayout::RdnaTile32x256CompactTail)
            ? static_cast<uint32_t>(repacked_row_tile_bytes(quant, cols))
            : static_cast<uint32_t>((align_up_256(cols) / kTileCols) * geom.tile_bytes);
    return padded_rows == align_up_32(rows) &&
           padded_cols == align_up_256(cols) &&
           tile_byte_stride == geom.tile_bytes &&
           (row_tile_byte_stride == 0u || row_tile_byte_stride == expected_row_stride) &&
           header_bytes == geom.header_bytes &&
           payload_bytes == geom.payload_bytes;
}

} // namespace valinor::engine::kernels
