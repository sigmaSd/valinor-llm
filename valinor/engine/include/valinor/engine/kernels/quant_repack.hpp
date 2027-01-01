#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"

#include <cstdint>
#include <span>

namespace valinor::engine::kernels {

// Exact IEEE-754 binary16, bfloat16, OCP E8M0 half-scale, and NVFP4 UE4M3 half-scale
// conversions (Zone 1 pure C++20).
[[nodiscard]] float    f16_to_f32(uint16_t bits) noexcept;
[[nodiscard]] uint16_t f32_to_f16(float value) noexcept;
[[nodiscard]] float    bf16_to_f32(uint16_t bits) noexcept;
[[nodiscard]] uint16_t f32_to_bf16(float value) noexcept;
[[nodiscard]] float    e8m0_to_f32_half(uint8_t e) noexcept;
[[nodiscard]] float    ue4m3_to_f32_half(uint8_t bits) noexcept;

// Clean-room exact reference dequantizer for one raw GGUF row across all 33 active Tier-A quants.
[[nodiscard]] core::Status dequantize_gguf_row_f32(
    QuantId quant,
    std::span<const uint8_t> src_row_bytes,
    uint32_t cols,
    std::span<float> dst_f32);

// Streamed load-time repacker (ADR-0004, ADR-0008):
// Repacks logical rows [row_start, row_end) from a raw GGUF matrix buffer into the
// canonical 128B-aligned 32x256 RdnaTile32x256 VRAM layout.
// - Supports arbitrary TP row slicing [row_start, row_end) with zero peak VRAM bloat.
// - Zero-pads partial boundary tiles cleanly when (row_end - row_start) % 32 != 0
//   or cols % 256 != 0.
[[nodiscard]] core::Status repack_gguf_rows_to_tile32x256(
    QuantId quant,
    std::span<const uint8_t> src_raw_bytes,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    std::span<uint8_t> dst_bytes);

// Compact-tail repacker for MoE experts (100% trait-driven via quant_supports_compact_tail):
// Delegates directly to repack_gguf_rows_to_tile32x256 when cols % 256 == 0 or QK == 256;
// otherwise trims trailing zero-padded tail subblocks to save ~1.0-1.2 GiB VRAM on Cascade-3.
// Optionally outputs exact power-of-two FP8 weight pre-scale in one pass.
[[nodiscard]] core::Status repack_gguf_rows_compact(
    QuantId quant,
    std::span<const uint8_t> src_raw_bytes,
    uint32_t row_start,
    uint32_t row_end,
    uint32_t cols,
    std::span<uint8_t> dst_bytes,
    float* out_fp8_w_scale = nullptr);

// Clean-room reference dequantizer reading one logical row back from RdnaTile32x256
// (used for Zone 1 round-trip verification and debugging).
[[nodiscard]] core::Status dequantize_tile32x256_row_f32(
    QuantId quant,
    std::span<const uint8_t> repacked_bytes,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_index,
    std::span<float> dst_f32);

// Scans only the compact tile headers of a repacked RdnaTile32x256 matrix to compute an exact
// power-of-two scale factor mapping all weights cleanly inside OCP FP8 E4M3FN [-240, +240]
// with zero saturation overflow and zero subnormal underflow (Zone 1 pure C++20).
[[nodiscard]] float compute_tile32x256_fp8_w_scale(
    QuantId quant,
    std::span<const uint8_t> repacked_bytes,
    uint32_t rows,
    uint32_t cols) noexcept;

} // namespace valinor::engine::kernels
