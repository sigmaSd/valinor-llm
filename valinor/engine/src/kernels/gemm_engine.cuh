#pragma once

#include "gfx12_fp8_prefill.cuh"
#include "quant_registry.hpp"
#include "wmma_adapter.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>

namespace valinor::engine::kernels::device {

namespace detail_launch {

inline bool is_device_gfx12_cached(int dev_id) noexcept {
    if (dev_id < 0 || dev_id >= 64) {
        return false;
    }
    static std::atomic<uint8_t> g_arch[64]{};
    const uint8_t v = g_arch[dev_id].load(std::memory_order_acquire);
    if (v != 0u) {
        return v == 2u;
    }
    hipDeviceProp_t prop{};
    bool is_g12 = false;
    if (hipGetDeviceProperties(&prop, dev_id) == hipSuccess) {
        is_g12 = (std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
    }
    g_arch[dev_id].store(is_g12 ? 2u : 1u, std::memory_order_release);
    return is_g12;
}

inline uint32_t device_wgp_count_cached(int dev_id) noexcept {
    if (dev_id < 0 || dev_id >= 64) {
        return 0u;
    }
    static std::atomic<uint32_t> g_wgps[64]{};
    const uint32_t cached = g_wgps[dev_id].load(std::memory_order_acquire);
    if (cached != 0u) {
        return cached;
    }
    hipDeviceProp_t prop{};
    uint32_t wgps = 0u;
    if (hipGetDeviceProperties(&prop, dev_id) == hipSuccess && prop.multiProcessorCount > 0) {
        wgps = static_cast<uint32_t>(prop.multiProcessorCount);
    }
    if (wgps > 0u) {
        g_wgps[dev_id].store(wgps, std::memory_order_release);
    }
    return wgps;
}

inline core::Status check_hip_launch(const char* name) {
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        return core::Status::Ok();
    }
    std::string msg(name);
    msg += ": ";
    msg += hipGetErrorName(err);
    return core::Status::Error(core::ErrorCode::InternalError, std::move(msg));
}

} // namespace detail_launch

// ---------------------------------------------------------------------------
// Store Helpers (FP32 / FP16, optional accumulate)
// ---------------------------------------------------------------------------
template <typename OutT>
__device__ __forceinline__ void store_elem(
    OutT* dst,
    size_t idx,
    float val,
    bool accumulate,
    bool silu_gate_mul = false);

template <>
__device__ __forceinline__ void store_elem<float>(
    float* dst,
    size_t idx,
    float val,
    bool accumulate,
    bool /*silu_gate_mul*/) {
    if (accumulate) {
        dst[idx] += val;
    } else {
        dst[idx] = val;
    }
}

template <>
__device__ __forceinline__ void store_elem<uint16_t>(
    uint16_t* dst,
    size_t idx,
    float val,
    bool accumulate,
    bool silu_gate_mul) {
    if (silu_gate_mul) {
        if (accumulate) {
            const float r = (val > 0.0f) ? (val * val) : 0.0f;
            dst[idx] = f32_to_u16_f16(r);
        } else {
            const float g = u16_f16_to_f32(dst[idx]);
            dst[idx] = f32_to_u16_f16(silu_fast_f32(g) * val);
        }
    } else if (accumulate) {
        dst[idx] = f32_to_u16_f16(val + u16_f16_to_f32(dst[idx]));
    } else {
        dst[idx] = f32_to_u16_f16(val);
    }
}

// Helper: pack 32 lanes of FP16 into 4 x uint4 (128-bit coalesced) and store to peer BAR1 (+ optional local FP16).
__device__ __forceinline__ void epilogue_store_row32_peer_f16(
    float* __restrict__ y_out,
    uint16_t* __restrict__ peer_dst_f16,
    bool local_also_f16,
    bool full_vec,
    uint32_t N,
    uint32_t t,
    uint32_t row,
    uint32_t lane,
    float v) {
    const uint16_t h16 = f32_to_u16_f16(v);
    if (full_vec) {
        const size_t off = static_cast<size_t>(t) * N + row;
        if (!local_also_f16) {
            y_out[off] = v;
        }
        const uint32_t u0 = static_cast<uint32_t>(h16);
        const uint32_t p0 = u0 | (__shfl_down(u0, 1) << 16u);
        const uint32_t p1 = __shfl_down(p0, 2);
        const uint32_t p2 = __shfl_down(p0, 4);
        const uint32_t p3 = __shfl_down(p0, 6);
        if ((lane & 7u) == 0u) {
            const uint4 pack4 = make_uint4(p0, p1, p2, p3);
            *reinterpret_cast<uint4*>(peer_dst_f16 + off) = pack4;
            if (local_also_f16) {
                *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(y_out) + off) = pack4;
            }
        }
    } else if (row < N) {
        const size_t off = static_cast<size_t>(t) * N + row;
        peer_dst_f16[off] = h16;
        if (local_also_f16) {
            reinterpret_cast<uint16_t*>(y_out)[off] = h16;
        } else {
            y_out[off] = v;
        }
    }
}

__device__ __forceinline__ void epilogue_flush_and_signal_peer(
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id,
    bool sync_all_waves) {
    if (peer_signal_dev == nullptr || local_done_counter == nullptr || step_params_dev == nullptr) {
        return;
    }
    __threadfence_system();
    if (sync_all_waves) {
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        const uint32_t total_wgs = gridDim.x * gridDim.y;
        const uint32_t done = __hip_atomic_fetch_add(
            local_done_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == total_wgs) {
            __hip_atomic_store(local_done_counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const uint64_t target = (step_params_dev->step_seq << 12u) | static_cast<uint64_t>(phase_id);
            __hip_atomic_store(peer_signal_dev, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

// Helper: quantize one 32-element subblock held across 16 lanes (v0 = cols 0..15, v1 = cols 16..31)
// in bit-exact parity with k_q8_quant_and_push_peer and stage into LDS smem_q / smem_sc.
template <uint32_t kStrideQ = 32u, uint32_t kStrideSc = 4u>
__device__ __forceinline__ void epilogue_quantize_q8_subblock32_lds(
    float v0,
    float v1,
    uint32_t col,
    uint32_t lt,
    uint32_t sb_idx,
    uint32_t smem_q[128][kStrideQ],
    uint16_t smem_sc[128][kStrideSc]) {
    const float x0 = isfinite(v0) ? v0 : 0.0f;
    const float x1 = isfinite(v1) ? v1 : 0.0f;
    float m = fmaxf(fabsf(x0), fabsf(x1));
    m = fmaxf(m, __shfl_xor(m, 8));
    m = fmaxf(m, __shfl_xor(m, 4));
    m = fmaxf(m, __shfl_xor(m, 2));
    m = fmaxf(m, __shfl_xor(m, 1));
    const float    raw_s = fminf(m * (1.0f / 127.0f), 65504.0f);
    const uint16_t su    = f32_to_u16_f16(raw_s);
    const float    sf    = u16_f16_to_f32(su);
    const float    inv_s = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    const uint32_t q0    = static_cast<uint32_t>(static_cast<uint8_t>(
        static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(x0 * inv_s), -127.0f), 127.0f)))));
    const uint32_t q1    = static_cast<uint32_t>(static_cast<uint8_t>(
        static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(x1 * inv_s), -127.0f), 127.0f)))));
    const uint32_t p0    = q0 | (__shfl_down(q0, 1) << 8u) | (__shfl_down(q0, 2) << 16u) | (__shfl_down(q0, 3) << 24u);
    const uint32_t p1    = q1 | (__shfl_down(q1, 1) << 8u) | (__shfl_down(q1, 2) << 16u) | (__shfl_down(q1, 3) << 24u);
    if ((col & 3u) == 0u) {
        const uint32_t base = (sb_idx << 3u) + (col >> 2u);
        smem_q[lt][base]      = p0;
        smem_q[lt][base + 4u] = p1;
    }
    if (col == 0u) {
        smem_sc[lt][sb_idx] = su;
    }
}

// ---------------------------------------------------------------------------
// Core Reusable Device Bodies (shared by Single GEMM & Fused QKVG!)
// ---------------------------------------------------------------------------

// T = 1 Wave32 decode body (4 waves = 128 threads cooperate across K-tiles for 32 rows).
template <typename Trait, typename OutT, bool kPeerPushF16 = false>
__device__ __forceinline__ void run_gemm_decode_t1_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    float* __restrict__ partials,
    uint32_t N,
    uint32_t K,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    uint32_t split_idx,
    uint32_t split_k,
    bool accumulate,
    float lds_red[4][32],
    bool silu_gate_mul = false,
    uint16_t* __restrict__ peer_dst_f16 = nullptr,
    uint32_t* __restrict__ local_done_counter = nullptr,
    uint64_t* __restrict__ peer_signal_dev = nullptr,
    const runtime::StepParams* __restrict__ step_params_dev = nullptr,
    uint32_t phase_id = 0u,
    bool local_also_f16 = false,
    const uint32_t* __restrict__ lds_lut = nullptr) {
    (void)lds_lut;
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;

    const uint32_t kt_begin = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end   = ((split_idx + 1u) * n_col_tiles) / split_k;

    const uint8_t* row_tile_base =
        w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;

    float acc = 0.0f;
    for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 4u) {
        const uint8_t* tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
        if constexpr (requires(const uint8_t* p, uint32_t l, const _Float16* x, uint32_t k, uint32_t kb, const uint32_t* lut) {
                          Trait::dot_tile_t1_lds(p, l, x, k, kb, lut);
                      }) {
            acc += Trait::dot_tile_t1_lds(tile_ptr, lane, x_f16, K, kt * kTileCols, lds_lut);
        } else {
            acc += Trait::dot_tile_t1(tile_ptr, lane, x_f16, K, kt * kTileCols);
        }
    }

    if constexpr (requires(const uint8_t* p, uint32_t l, const _Float16* x, uint32_t k, uint32_t kb, const uint32_t* lut) {
                      Trait::dot_tile_t1_lds(p, l, x, k, kb, lut);
                  }) {
        lds_barrier();
    }
    lds_red[wave_id][lane] = acc;
    __syncthreads();

    if (wave_id == 0u) {
        const float sum = (lds_red[0][lane] + lds_red[1][lane]) +
                          (lds_red[2][lane] + lds_red[3][lane]);
        const uint32_t row = row_tile * kTileRows + lane;
        if constexpr (kPeerPushF16 && std::is_same_v<OutT, float>) {
            const bool full_vec =
                (row_tile * kTileRows + kTileRows <= N) &&
                ((N & 7u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(peer_dst_f16) & 15u) == 0u) &&
                (!local_also_f16 || ((reinterpret_cast<uintptr_t>(y_out) & 15u) == 0u));
            epilogue_store_row32_peer_f16(
                y_out, peer_dst_f16, local_also_f16, full_vec, N, 0u, row, lane, sum);
            epilogue_flush_and_signal_peer(
                local_done_counter, peer_signal_dev, step_params_dev, phase_id, /*sync_all_waves=*/false);
        } else {
            if (row < N) {
                if (split_k > 1u) {
                    partials[static_cast<size_t>(split_idx) * N + row] = sum;
                } else {
                    store_elem<OutT>(y_out, row, sum, accumulate, silu_gate_mul);
                }
            }
        }
    }
}

template <typename Trait>
concept HasRawPrefetch16 = requires(
    const uint8_t* p, const typename Trait::TileHeader& h, uint32_t l, uint32_t c, _Float16 out[16]) {
    typename Trait::Raw16;
    Trait::decode_raw_16_f16(Trait::prefetch_raw_16(p, l, c), h, c, out);
};

template <typename Trait>
concept HasNonTemporalDecode = requires(
    const uint8_t* p, const typename Trait::TileHeader& h, uint32_t l, uint32_t sb) {
    { Trait::load_header_nt(p, l) } -> std::same_as<typename Trait::TileHeader>;
    { Trait::load_chunk32_nt(p, h, l, sb) } -> std::same_as<typename Trait::Chunk32>;
};

template <typename Trait>
concept HasRawChunkPrefetchNT = HasNonTemporalDecode<Trait> && requires(
    const uint8_t* p, const typename Trait::TileHeader& h, uint32_t l, uint32_t sb) {
    { Trait::unpack_header(Trait::load_raw_header_nt(p, l)) } -> std::same_as<typename Trait::TileHeader>;
    { Trait::make_chunk32(Trait::load_raw_chunk32_nt(p, l, sb), h, sb) } -> std::same_as<typename Trait::Chunk32>;
};

template <typename Trait>
concept HasLdsLut = requires(
    uint32_t* lds_lut,
    const uint32_t* clds_lut,
    uint32_t tid,
    uint32_t n_threads,
    const typename Trait::Chunk32& c,
    uint32_t half_idx,
    _Float16 out[16]) {
    { Trait::kLutBytes } -> std::convertible_to<uint32_t>;
    Trait::load_lut_lds(lds_lut, tid, n_threads);
    Trait::decode_half16_f16_lds(c, half_idx, clds_lut, out);
};

template <typename Trait>
struct TraitLdsLutWords {
    static constexpr uint32_t value = 1u;
};

template <HasLdsLut Trait>
struct TraitLdsLutWords<Trait> {
    static constexpr uint32_t value = Trait::kLutBytes / 4u;
};

template <typename Trait>
struct TraitRaw16OrEmpty {
    struct type {};
};

template <HasRawPrefetch16 Trait>
struct TraitRaw16OrEmpty<Trait> {
    using type = typename Trait::Raw16;
};

template <typename Trait>
concept Prefer4wSwigluGfx11 = requires {
    requires Trait::kPrefer4wSwigluGfx11;
};

template <typename Trait>
concept Prefer2wSwigluGfx11 = requires {
    requires Trait::kPrefer2wSwigluGfx11;
};

template <typename Trait>
concept LdsLutGfx11Only = requires {
    requires Trait::kLdsLutGfx11Only;
};

template <typename Trait>
concept NoLdsLutSwiglu = requires {
    requires Trait::kNoLdsLutSwiglu;
};

// On RDNA 3 (gfx11), large (> 256 B) LDS LUT gathers contend with 32x ds_bpermute_b32 WMMA B-transposes
// on the single LDS pipe (+40..59 us bank-conflict stall under random weights); reading 1..8 KiB __constant__
// codebooks directly from RDNA 3's 32 KiB L0 Vector Cache eliminates LDS stalls & coop init completely while
// keeping compact <= 256 B LDS LUTs (IQ5_K, IQ6_K, Q3_K) in LDS and leaving RDNA 4 (gfx12) 100% unchanged!
template <typename Trait>
constexpr bool kUseLdsLutDecode =
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    HasLdsLut<Trait> && (TraitLdsLutWords<Trait>::value <= 64u);
#else
    HasLdsLut<Trait> && !LdsLutGfx11Only<Trait>;
#endif

template <typename Trait>
constexpr bool kUseLdsLutSwiglu = kUseLdsLutDecode<Trait> && !NoLdsLutSwiglu<Trait>;

template <typename Trait>
struct TraitDecodeLdsLutWords {
    static constexpr uint32_t value = 1u;
};

template <HasLdsLut Trait>
struct TraitDecodeLdsLutWords<Trait> {
    static constexpr uint32_t value = kUseLdsLutDecode<Trait> ? (Trait::kLutBytes / 4u) : 1u;
};

template <typename Trait>
struct TraitSwigluLdsLutWords {
    static constexpr uint32_t value = 1u;
};

template <HasLdsLut Trait>
struct TraitSwigluLdsLutWords<Trait> {
    static constexpr uint32_t value = kUseLdsLutSwiglu<Trait> ? (Trait::kLutBytes / 4u) : 1u;
};

template <typename Trait, bool kAlignedK, bool kAllowLdsLut = true>
__device__ __forceinline__ void wmma_accum_chunk32_decode(
    const typename Trait::Chunk32& c,
    const _Float16* __restrict__ x_row,
    uint32_t K,
    uint32_t k_sb,
    bool fast_k16,
    uint32_t lane,
    const uint32_t* __restrict__ lds_lut,
    Float8& acc_top,
    Float8& acc_bot) {
    (void)lds_lut;
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        WmmaFragAB a_frag;
        if constexpr (kAlignedK) {
            a_frag = wmma_load_a_row_aligned(x_row, k_sb + h * 16u, lane);
        } else {
            a_frag = wmma_load_a_row(x_row, K, k_sb + h * 16u, lane, fast_k16);
        }
        _Float16 w16[16];
        if constexpr (kAllowLdsLut && kUseLdsLutDecode<Trait>) {
            Trait::decode_half16_f16_lds(c, h, lds_lut, w16);
        } else {
            Trait::decode_half16_f16(c, h, w16);
        }
        WmmaFragAB b_top{};
        WmmaFragAB b_bot{};
        wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
        acc_top = wmma_f32_16x16x16_f16(a_frag, b_top, acc_top);
        acc_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, acc_bot);
    }
}

// T = 2..16 Register-Direct Wave32 WMMA decode body (kWaves = 2/4/6/8/12, 32 rows/WG, ZERO LDS for weights!):
//   - Stays <= 96 VGPRs on gfx1100 (16 waves/SIMD = max occupancy!)
//   - Optional 128-bit non-temporal weight loads (kUseNT) prevent single-use weights from evicting X/KV in L2/MALL!
//   - Workgroup-local lds_barrier() avoids global cache flush across wave reduction.
template <typename Trait, typename OutT, bool kAlignedK = false, uint32_t kWaves = 4u, bool kUseNT = false, bool kPrefetchSB = false, bool kPeerPushF16 = false, bool kCompactRedLds = false>
__device__ __forceinline__ void run_gemm_decode_wmma_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    float* __restrict__ partials,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    uint32_t split_idx,
    uint32_t split_k,
    bool accumulate,
    float (*lds_red)[16][32],
    bool silu_gate_mul = false,
    uint16_t* __restrict__ peer_dst_f16 = nullptr,
    uint32_t* __restrict__ local_done_counter = nullptr,
    uint64_t* __restrict__ peer_signal_dev = nullptr,
    const runtime::StepParams* __restrict__ step_params_dev = nullptr,
    uint32_t phase_id = 0u,
    bool local_also_f16 = false,
    const uint32_t* __restrict__ lds_lut = nullptr) {
    static_assert(kWaves >= 2u && kWaves <= 12u, "run_gemm_decode_wmma_body supports kWaves in [2..12]");
    (void)lds_lut;
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;

    const uint32_t kt_begin = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end   = ((split_idx + 1u) * n_col_tiles) / split_k;

    const uint8_t* row_tile_base =
        w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;

    const uint32_t  t_lane    = lane & 15u;
    const uint32_t  t_clamped = (t_lane < T) ? t_lane : 0u;
    const _Float16* x_row     = x_f16 + static_cast<size_t>(t_clamped) * K;
    const bool      fast_k16  = ((K & 15u) == 0u);

    Float8 acc_top = wmma_zero_acc();
    Float8 acc_bot = wmma_zero_acc();

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    // RDNA 3 (gfx11, 8-VGPR Half16 WMMA fragments): holding raw next-subblock buffers live across WMMA
    // stays <= 96 VGPRs (32 waves/WGP!) on dense >=4-bit non-LUT traits (!HasLdsLut && kPayloadBytes >= 4096),
    // while sub-4-bit / LUT traits keep higher wave occupancy on the non-prefetched loop.
    // RDNA 4 (gfx12, 4-VGPR Half8) pipelines all HasRawChunkPrefetchNT traits cleanly.
    constexpr bool kUseRawPrefetchSB =
        kPrefetchSB && kUseNT && HasRawChunkPrefetchNT<Trait> &&
        !HasLdsLut<Trait> && (Trait::kPayloadBytes >= 4096u);
#else
    constexpr bool kUseRawPrefetchSB = kPrefetchSB && kUseNT && HasRawChunkPrefetchNT<Trait>;
#endif
    if constexpr (kUseRawPrefetchSB) {
        // 1-subblock software prefetch + balanced subblock remainder: overlaps next subblock's
        // 512B DRAM load across h=0 and h=1 WMMAs with 0% K-tile remainder wave imbalance!
        // For kWaves > 2, restrict the main 8-subblock loop to guaranteed-complete 256-col tiles
        // (kt < K/256) so ZERO inner-loop K-tail branches exist for ANY K (Muse 4096/12288 AND
        // Cascade-3 2688/3712/1856), while the balanced remainder loop handles all tail subblocks.
        const uint32_t full_k_tiles = K >> 8u;
        const uint32_t safe_end     = (kt_end < full_k_tiles) ? kt_end : full_k_tiles;
        const uint32_t n_safe_kt    = (safe_end > kt_begin) ? (safe_end - kt_begin) : 0u;
        const uint32_t full_kt_end  =
            (kWaves > 2u) ? (kt_begin + (n_safe_kt - (n_safe_kt % kWaves))) : kt_end;
        #pragma unroll 1
        for (uint32_t kt = kt_begin + wave_id; kt < full_kt_end; kt += kWaves) {
            const uint32_t k_tile = kt * kTileCols;
            if constexpr (kWaves <= 2u) {
                if (k_tile >= K) {
                    break;
                }
            }
            const uint32_t sb_lim =
                (kWaves <= 2u && (k_tile + kTileCols > K)) ? ((K - k_tile + 31u) >> 5u) : 8u;
            const uint8_t* tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
            const auto raw_hdr = Trait::load_raw_header_nt(tile_ptr, lane);
            auto       cur_qs  = Trait::load_raw_chunk32_nt(tile_ptr, lane, 0u);
            const typename Trait::TileHeader hdr = Trait::unpack_header(raw_hdr);

            #pragma unroll 1
            for (uint32_t sb = 0u; sb < sb_lim; ++sb) {
                const uint32_t k_sb = k_tile + sb * 32u;
                const typename Trait::Chunk32 c = Trait::make_chunk32(cur_qs, hdr, sb);
                if (sb + 1u < sb_lim) {
                    cur_qs = Trait::load_raw_chunk32_nt(tile_ptr, lane, sb + 1u);
                }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
                if constexpr (!kUseLdsLutDecode<Trait>) {
                    __builtin_amdgcn_sched_barrier(0);
                }
#endif
                wmma_accum_chunk32_decode<Trait, kAlignedK>(
                    c, x_row, K, k_sb, fast_k16, lane, lds_lut, acc_top, acc_bot);
            }
        }
        if constexpr (kWaves > 2u) {
            const uint32_t max_valid_sb = (K + 31u) >> 5u;
            const uint32_t end_sb       = (kt_end * 8u < max_valid_sb) ? (kt_end * 8u) : max_valid_sb;
            const uint32_t full_sb_end  = full_kt_end * 8u;
            const uint32_t total_rem_sb = (end_sb > full_sb_end) ? (end_sb - full_sb_end) : 0u;
            if (total_rem_sb > 0u) {
                const uint32_t rsb_begin    = (wave_id * total_rem_sb) / kWaves;
                const uint32_t rsb_end      = ((wave_id + 1u) * total_rem_sb) / kWaves;
                uint32_t       cur_kt       = ~0u;
                const uint8_t* tile_ptr     = nullptr;
                typename Trait::TileHeader hdr{};
                #pragma unroll 1
                for (uint32_t rsb = rsb_begin; rsb < rsb_end; ++rsb) {
                    const uint32_t kt   = full_kt_end + (rsb >> 3u);
                    const uint32_t sb   = rsb & 7u;
                    const uint32_t k_sb = kt * kTileCols + sb * 32u;
                    if (kt != cur_kt) {
                        cur_kt   = kt;
                        tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
                        hdr      = Trait::load_header_nt(tile_ptr, lane);
                    }
                    const typename Trait::Chunk32 c = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb);
                    wmma_accum_chunk32_decode<Trait, kAlignedK>(
                        c, x_row, K, k_sb, fast_k16, lane, lds_lut, acc_top, acc_bot);
                }
            }
        }
    } else {
        const uint32_t full_k_tiles = K >> 8u;
        const uint32_t safe_end     = (kt_end < full_k_tiles) ? kt_end : full_k_tiles;
        const uint32_t n_safe_kt    = (safe_end > kt_begin) ? (safe_end - kt_begin) : 0u;
        const uint32_t full_kt_end  =
            (kWaves > 2u) ? (kt_begin + (n_safe_kt - (n_safe_kt % kWaves))) : kt_end;
        #pragma unroll 1
        for (uint32_t kt = kt_begin + wave_id; kt < full_kt_end; kt += kWaves) {
            const uint32_t k_tile = kt * kTileCols;
            if constexpr (kWaves <= 2u) {
                if (k_tile >= K) {
                    break;
                }
            }
            const uint32_t sb_lim =
                (kWaves <= 2u && (k_tile + kTileCols > K)) ? ((K - k_tile + 31u) >> 5u) : 8u;
            const uint8_t* tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
            typename Trait::TileHeader hdr;
            if constexpr (kUseNT && HasNonTemporalDecode<Trait>) {
                hdr = Trait::load_header_nt(tile_ptr, lane);
            } else {
                hdr = Trait::load_header(tile_ptr, lane);
            }

            #pragma unroll 1
            for (uint32_t sb = 0u; sb < sb_lim; ++sb) {
                const uint32_t k_sb = k_tile + sb * 32u;
                typename Trait::Chunk32 c;
                if constexpr (kUseNT && HasNonTemporalDecode<Trait>) {
                    c = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb);
                } else {
                    c = Trait::load_chunk32(tile_ptr, hdr, lane, sb);
                }
                wmma_accum_chunk32_decode<Trait, kAlignedK>(
                    c, x_row, K, k_sb, fast_k16, lane, lds_lut, acc_top, acc_bot);
            }
        }
        // Balance any remainder K-tiles (plus partial final tile when K % 256 != 0) across ALL
        // kWaves at subblock granularity; omitted at kWaves == 2u to halve I-cache on 2w LM head.
        if constexpr (kWaves > 2u) {
            const uint32_t max_valid_sb = (K + 31u) >> 5u;
            const uint32_t end_sb       = (kt_end * 8u < max_valid_sb) ? (kt_end * 8u) : max_valid_sb;
            const uint32_t full_sb_end  = full_kt_end * 8u;
            const uint32_t total_rem_sb = (end_sb > full_sb_end) ? (end_sb - full_sb_end) : 0u;
            if (total_rem_sb > 0u) {
                const uint32_t rsb_begin    = (wave_id * total_rem_sb) / kWaves;
                const uint32_t rsb_end      = ((wave_id + 1u) * total_rem_sb) / kWaves;
                uint32_t       cur_kt       = ~0u;
                const uint8_t* tile_ptr     = nullptr;
                typename Trait::TileHeader hdr{};
                #pragma unroll 1
                for (uint32_t rsb = rsb_begin; rsb < rsb_end; ++rsb) {
                    const uint32_t kt   = full_kt_end + (rsb >> 3u);
                    const uint32_t sb   = rsb & 7u;
                    const uint32_t k_sb = kt * kTileCols + sb * 32u;
                    if (kt != cur_kt) {
                        cur_kt   = kt;
                        tile_ptr = row_tile_base + static_cast<size_t>(kt) * Trait::kTileBytes;
                        if constexpr (kUseNT && HasNonTemporalDecode<Trait>) {
                            hdr = Trait::load_header_nt(tile_ptr, lane);
                        } else {
                            hdr = Trait::load_header(tile_ptr, lane);
                        }
                    }
                    typename Trait::Chunk32 c;
                    if constexpr (kUseNT && HasNonTemporalDecode<Trait>) {
                        c = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb);
                    } else {
                        c = Trait::load_chunk32(tile_ptr, hdr, lane, sb);
                    }
                    wmma_accum_chunk32_decode<Trait, kAlignedK>(
                        c, x_row, K, k_sb, fast_k16, lane, lds_lut, acc_top, acc_bot);
                }
            }
        }
    }

    if constexpr (kUseLdsLutDecode<Trait>) {
        lds_barrier();
    }
    const uint32_t col = wmma_out_col(lane);
    if constexpr (kCompactRedLds && (kWaves == 8u)) {
        // 2-phase 8->4 wave reduction in 8 KiB LDS (fits 8 WGs/WGP = 336 WGs/wave on 42-WGP gfx1100,
        // eliminating 168+40 2nd-wave tails on W_down/W_o rt=208 across both 1x and 2x TP=2!).
        if (wave_id < 4u) {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t t    = wmma_out_row(lane, i);
                const uint32_t swiz = (t & 1u) << 4u;
                lds_red[wave_id][t][col ^ swiz]         = acc_top[i];
                lds_red[wave_id][t][(col + 16u) ^ swiz] = acc_bot[i];
            }
        }
        lds_barrier();
        if (wave_id >= 4u) {
            const uint32_t slot = wave_id - 4u;
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t t    = wmma_out_row(lane, i);
                const uint32_t swiz = (t & 1u) << 4u;
                lds_red[slot][t][col ^ swiz]         += acc_top[i];
                lds_red[slot][t][(col + 16u) ^ swiz] += acc_bot[i];
            }
        }
        lds_barrier();
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t t    = wmma_out_row(lane, i);
            const uint32_t swiz = (t & 1u) << 4u;
            lds_red[wave_id][t][col ^ swiz]         = acc_top[i];
            lds_red[wave_id][t][(col + 16u) ^ swiz] = acc_bot[i];
        }
        lds_barrier();
    }

    // All kWaves cooperate on contiguous 32-row coalesced stores (128B/64B cachelines, bank-conflict-free LDS!)
    const uint32_t row = row_tile * kTileRows + lane;
    if constexpr (kPeerPushF16 && std::is_same_v<OutT, float>) {
        const bool full_vec =
            (row_tile * kTileRows + kTileRows <= N) &&
            ((N & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(peer_dst_f16) & 15u) == 0u) &&
            (!local_also_f16 || ((reinterpret_cast<uintptr_t>(y_out) & 15u) == 0u));
        for (uint32_t t = wave_id; t < T; t += kWaves) {
            const uint32_t src_col = lane ^ ((t & 1u) << 4u);
            float v = 0.0f;
            if constexpr (kCompactRedLds && (kWaves == 8u)) {
                v = (lds_red[0][t][src_col] + lds_red[1][t][src_col]) +
                    (lds_red[2][t][src_col] + lds_red[3][t][src_col]);
            } else if constexpr (kWaves == 8u) {
                const float s0 = (lds_red[0][t][src_col] + lds_red[1][t][src_col]) +
                                 (lds_red[2][t][src_col] + lds_red[3][t][src_col]);
                const float s1 = (lds_red[4][t][src_col] + lds_red[5][t][src_col]) +
                                 (lds_red[6][t][src_col] + lds_red[7][t][src_col]);
                v = s0 + s1;
            } else {
                #pragma unroll
                for (uint32_t w = 0u; w < kWaves; ++w) {
                    v += lds_red[w][t][src_col];
                }
            }
            epilogue_store_row32_peer_f16(
                y_out, peer_dst_f16, local_also_f16, full_vec, N, t, row, lane, v);
        }
        epilogue_flush_and_signal_peer(
            local_done_counter, peer_signal_dev, step_params_dev, phase_id, /*sync_all_waves=*/true);
    } else if (row < N) {
        for (uint32_t t = wave_id; t < T; t += kWaves) {
            const uint32_t src_col = lane ^ ((t & 1u) << 4u);
            float v = 0.0f;
            if constexpr (kCompactRedLds && (kWaves == 8u)) {
                v = (lds_red[0][t][src_col] + lds_red[1][t][src_col]) +
                    (lds_red[2][t][src_col] + lds_red[3][t][src_col]);
            } else if constexpr (kWaves == 8u) {
                const float s0 = (lds_red[0][t][src_col] + lds_red[1][t][src_col]) +
                                 (lds_red[2][t][src_col] + lds_red[3][t][src_col]);
                const float s1 = (lds_red[4][t][src_col] + lds_red[5][t][src_col]) +
                                 (lds_red[6][t][src_col] + lds_red[7][t][src_col]);
                v = s0 + s1;
            } else {
                #pragma unroll
                for (uint32_t w = 0u; w < kWaves; ++w) {
                    v += lds_red[w][t][src_col];
                }
            }
            if (split_k > 1u) {
                partials[(static_cast<size_t>(split_idx) * T + t) * N + row] = v;
            } else {
                store_elem<OutT>(y_out, static_cast<size_t>(t) * N + row, v, accumulate, silu_gate_mul);
            }
        }
    }
}

// T = 2..16 Subblock-Strided 8-Wave Register-Direct WMMA decode body (256 threads, 16 KiB LDS):
//   - Each of the 8 waves owns exactly 1 of the 8 subblocks (sb = wave_id) across every K-tile:
//     0% remainder imbalance for ALL n_col_tiles, 1 compact loop (73-82 VGPRs -> max 32 waves/CU!),
//     contiguous 1-tile DRAM bursts, NT header+payload streaming to keep X hot in L0/L2, and
//     bank-conflict-free XOR-swizzled LDS reduction with balanced binary tree summation.
template <typename Trait, typename OutT, bool kAlignedK = true, bool kUseNT = true, bool kCompactRedLds = false>
__device__ __forceinline__ void run_gemm_decode_wmma_8w_subblk_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    float (*lds_red)[16][32],
    const uint32_t* __restrict__ lds_lut = nullptr,
    bool accumulate = false,
    bool silu_gate_mul = false) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5u)));
#else
    const uint32_t wave_id = threadIdx.x >> 5u;
#endif
    const uint32_t  lane      = threadIdx.x & 31u;
    const uint8_t*  tile_ptr  = w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;
    const uint32_t  t_lane    = lane & 15u;
    const uint32_t  t_clamped = (t_lane < T) ? t_lane : 0u;
    const _Float16* x_sb      = x_f16 + static_cast<size_t>(t_clamped) * K + wave_id * 32u;
    const bool      fast_k16  = ((K & 15u) == 0u);

    Float8 acc_top = wmma_zero_acc();
    Float8 acc_bot = wmma_zero_acc();

#if defined(__GFX12__)
    // RDNA 4 (gfx12, 4-VGPR Half8 frags): software-pipeline K-tile kt+1 raw weight + header
    // prefetch behind kt's decode+WMMA (ZERO data dependency avoids s_wait_loadcnt before WMMA!).
    // All 8 waves read the exact same tile header: for sub-4-bit traits (kPayloadBytes < 4096),
    // codebook LUTs live in LDS (zero L0 contention), so L0-cached load_header collapses 8x NT
    // header traffic down to 1x (saving 40-58% DRAM traffic on IQ2_XXS/IQ3_S/IQ1_M)!
    constexpr bool kCacheSharedHeaderGfx12 = (Trait::kPayloadBytes < 4096u);
    if constexpr (kUseNT && HasRawChunkPrefetchNT<Trait>) {
        if (n_col_tiles > 0u) {
            if constexpr (kCacheSharedHeaderGfx12) {
                auto hdr_cur = Trait::load_header(tile_ptr, lane);
                auto raw_c   = Trait::load_raw_chunk32_nt(tile_ptr, lane, wave_id);
                #pragma unroll 1
                for (uint32_t kt = 0u; kt < n_col_tiles; ++kt) {
                    const auto c_cur = Trait::make_chunk32(raw_c, hdr_cur, wave_id);
                    const uint8_t* next_tile_ptr = tile_ptr + Trait::kTileBytes;
                    if (kt + 1u < n_col_tiles) {
                        raw_c   = Trait::load_raw_chunk32_nt(next_tile_ptr, lane, wave_id);
                        hdr_cur = Trait::load_header(next_tile_ptr, lane);
                    }
                    wmma_accum_chunk32_decode<Trait, kAlignedK>(
                        c_cur, x_sb, K, 0u, fast_k16, lane, lds_lut, acc_top, acc_bot);
                    tile_ptr = next_tile_ptr;
                    x_sb    += kTileCols;
                }
            } else {
                auto raw_h = Trait::load_raw_header_nt(tile_ptr, lane);
                auto raw_c = Trait::load_raw_chunk32_nt(tile_ptr, lane, wave_id);
                #pragma unroll 1
                for (uint32_t kt = 0u; kt < n_col_tiles; ++kt) {
                    const auto hdr_cur = Trait::unpack_header(raw_h);
                    const auto c_cur   = Trait::make_chunk32(raw_c, hdr_cur, wave_id);
                    const uint8_t* next_tile_ptr = tile_ptr + Trait::kTileBytes;
                    if (kt + 1u < n_col_tiles) {
                        raw_h = Trait::load_raw_header_nt(next_tile_ptr, lane);
                        raw_c = Trait::load_raw_chunk32_nt(next_tile_ptr, lane, wave_id);
                    }
                    wmma_accum_chunk32_decode<Trait, kAlignedK>(
                        c_cur, x_sb, K, 0u, fast_k16, lane, lds_lut, acc_top, acc_bot);
                    tile_ptr = next_tile_ptr;
                    x_sb    += kTileCols;
                }
            }
        }
    } else {
        typename Trait::Chunk32 c_cur{};
        if (n_col_tiles > 0u) {
            if constexpr (kUseNT && HasNonTemporalDecode<Trait>) {
                const auto hdr0 = kCacheSharedHeaderGfx12 ? Trait::load_header(tile_ptr, lane) : Trait::load_header_nt(tile_ptr, lane);
                c_cur           = Trait::load_chunk32_nt(tile_ptr, hdr0, lane, wave_id);
            } else {
                const auto hdr0 = Trait::load_header(tile_ptr, lane);
                c_cur           = Trait::load_chunk32(tile_ptr, hdr0, lane, wave_id);
            }
        }
        #pragma unroll 1
        for (uint32_t kt = 0u; kt < n_col_tiles; ++kt) {
            const uint8_t* next_tile_ptr = tile_ptr + Trait::kTileBytes;
            typename Trait::Chunk32 c_nxt{};
            if (kt + 1u < n_col_tiles) {
                if constexpr (kUseNT && HasNonTemporalDecode<Trait>) {
                    const auto hdr_n = kCacheSharedHeaderGfx12 ? Trait::load_header(next_tile_ptr, lane) : Trait::load_header_nt(next_tile_ptr, lane);
                    c_nxt            = Trait::load_chunk32_nt(next_tile_ptr, hdr_n, lane, wave_id);
                } else {
                    const auto hdr_n = Trait::load_header(next_tile_ptr, lane);
                    c_nxt            = Trait::load_chunk32(next_tile_ptr, hdr_n, lane, wave_id);
                }
            }
            wmma_accum_chunk32_decode<Trait, kAlignedK>(
                c_cur, x_sb, K, 0u, fast_k16, lane, lds_lut, acc_top, acc_bot);
            c_cur    = c_nxt;
            tile_ptr = next_tile_ptr;
            x_sb    += kTileCols;
        }
    }
#else
    // RDNA 3 (gfx11, 8-VGPR Half16 frags): keep live VGPRs <= 96 (32 waves/WGP!) by holding only 1 tile!
    // All 8 waves in the workgroup read the exact same tile header (`tile_ptr[0..kHeaderBytes)`):
    //   - Dense >= 4-bit traits (`kPayloadBytes >= 4096`, e.g. Q4_K..Q8_0, IQ4_*): ALWAYS keep
    //     `load_header_nt` so streaming 512 B weight headers never pollute RDNA 3's 32 KiB L0 vector
    //     cache and evict the hot FP16 activation vector `x_f16` (CAT3-R3-HIGH-2 / CAT5-R3-H1)!
    //   - Sub-4-bit large-header traits (`kPayloadBytes < 4096`, `kHeaderBytes >= 512`, e.g. IQ3_S/IQ1_M):
    //     cache the shared header in L0 (unless a >2 KiB L0 codebook LUT would be evicted without header
    //     dominating payload) so 8 waves share 1x header fetch instead of 8x NT fetches!
    constexpr bool kUsesLargeL0Lut =
        HasLdsLut<Trait> && !kUseLdsLutDecode<Trait> && (TraitLdsLutWords<Trait>::value > 512u);
    constexpr bool kCacheSharedHeader =
        (Trait::kPayloadBytes < 4096u) && (Trait::kHeaderBytes >= 512u) &&
        (!kUsesLargeL0Lut || (Trait::kHeaderBytes * 5u > Trait::kPayloadBytes));
    #pragma unroll 1
    for (uint32_t kt = 0u; kt < n_col_tiles; ++kt) {
        typename Trait::TileHeader hdr;
        typename Trait::Chunk32    c;
        if constexpr (kUseNT && HasNonTemporalDecode<Trait>) {
            hdr = kCacheSharedHeader ? Trait::load_header(tile_ptr, lane) : Trait::load_header_nt(tile_ptr, lane);
            c   = Trait::load_chunk32_nt(tile_ptr, hdr, lane, wave_id);
        } else {
            hdr = Trait::load_header(tile_ptr, lane);
            c   = Trait::load_chunk32(tile_ptr, hdr, lane, wave_id);
        }
        wmma_accum_chunk32_decode<Trait, kAlignedK>(
            c, x_sb, K, 0u, fast_k16, lane, lds_lut, acc_top, acc_bot);
        tile_ptr += Trait::kTileBytes;
        x_sb     += kTileCols;
    }
#endif

    if constexpr (kUseLdsLutDecode<Trait>) {
        lds_barrier();
    }
    const uint32_t col = wmma_out_col(lane);
    if constexpr (kCompactRedLds) {
        // 2-phase 8->4 wave reduction in 8 KiB LDS (fits 5 WGs/WGP = 160 WGs/wave -> 1 wave at rt=144!).
        if (wave_id < 4u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t t    = wmma_out_row(lane, i);
                const uint32_t swiz = (t & 1u) << 4u;
                lds_red[wave_id][t][col ^ swiz]         = acc_top[i];
                lds_red[wave_id][t][(col + 16u) ^ swiz] = acc_bot[i];
            }
        }
        lds_barrier();
        if (wave_id >= 4u) {
            const uint32_t slot = wave_id - 4u;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t t    = wmma_out_row(lane, i);
                const uint32_t swiz = (t & 1u) << 4u;
                lds_red[slot][t][col ^ swiz]         += acc_top[i];
                lds_red[slot][t][(col + 16u) ^ swiz] += acc_bot[i];
            }
        }
        lds_barrier();
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t t    = wmma_out_row(lane, i);
            const uint32_t swiz = (t & 1u) << 4u;
            lds_red[wave_id][t][col ^ swiz]         = acc_top[i];
            lds_red[wave_id][t][(col + 16u) ^ swiz] = acc_bot[i];
        }
        lds_barrier();
    }

    const uint32_t row = row_tile * kTileRows + lane;
    if (row < N) {
        const uint32_t src_col = lane ^ ((wave_id & 1u) << 4u);
        if (wave_id < T) {
            float sum = 0.0f;
            if constexpr (kCompactRedLds) {
                sum = (lds_red[0][wave_id][src_col] + lds_red[1][wave_id][src_col]) +
                      (lds_red[2][wave_id][src_col] + lds_red[3][wave_id][src_col]);
            } else {
                const float s0 = (lds_red[0][wave_id][src_col] + lds_red[1][wave_id][src_col]) +
                                 (lds_red[2][wave_id][src_col] + lds_red[3][wave_id][src_col]);
                const float s1 = (lds_red[4][wave_id][src_col] + lds_red[5][wave_id][src_col]) +
                                 (lds_red[6][wave_id][src_col] + lds_red[7][wave_id][src_col]);
                sum = s0 + s1;
            }
            store_elem<OutT>(y_out, static_cast<size_t>(wave_id) * N + row, sum, accumulate, silu_gate_mul);
        }
        const uint32_t t1 = wave_id + 8u;
        if (t1 < T) {
            float sum = 0.0f;
            if constexpr (kCompactRedLds) {
                sum = (lds_red[0][t1][src_col] + lds_red[1][t1][src_col]) +
                      (lds_red[2][t1][src_col] + lds_red[3][t1][src_col]);
            } else {
                const float s0 = (lds_red[0][t1][src_col] + lds_red[1][t1][src_col]) +
                                 (lds_red[2][t1][src_col] + lds_red[3][t1][src_col]);
                const float s1 = (lds_red[4][t1][src_col] + lds_red[5][t1][src_col]) +
                                 (lds_red[6][t1][src_col] + lds_red[7][t1][src_col]);
                sum = s0 + s1;
            }
            store_elem<OutT>(y_out, static_cast<size_t>(t1) * N + row, sum, accumulate, silu_gate_mul);
        }
    }
}

// 4-wave (128t, 8 KiB LDS) subblock-strided decode GEMM body for gfx12 mixed-quant/TP=2 QKVG (rt <= 160):
//   - 8 KiB LDS union fits 8 WGs/WGP = 256 WGs/wave -> all rt=144 WGs finish in ONE wave (vs 2 waves on 8w)!
//   - Each wave processes 2 subblocks (wave_id*2, wave_id*2+1) of every K-tile -> 0% K-tile remainder imbalance
//     and 2x fewer header loads than 8w_subblk!
template <typename Trait, typename OutT, bool kAlignedK = true, bool kUseNT = true>
__device__ __forceinline__ void run_gemm_decode_wmma_4w_subblk_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t row_tile,
    float (*lds_red)[16][32],
    const uint32_t* __restrict__ lds_lut = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5u)));
#else
    const uint32_t wave_id = threadIdx.x >> 5u;
#endif
    const uint32_t  lane      = threadIdx.x & 31u;
    const uint8_t*  tile_ptr  = w_data + static_cast<size_t>(row_tile) * static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;
    const uint32_t  t_lane    = lane & 15u;
    const uint32_t  t_clamped = (t_lane < T) ? t_lane : 0u;
    const uint32_t  sb0       = wave_id * 2u;
    const uint32_t  sb1       = sb0 + 1u;
    const _Float16* x_sb      = x_f16 + static_cast<size_t>(t_clamped) * K + sb0 * 32u;
    const bool      fast_k16  = ((K & 15u) == 0u);

    Float8 acc_top = wmma_zero_acc();
    Float8 acc_bot = wmma_zero_acc();

#if defined(__GFX12__)
    if constexpr (kUseNT && HasRawChunkPrefetchNT<Trait>) {
        if (n_col_tiles > 0u) {
            constexpr bool kCacheHdr4w = (Trait::kHeaderBytes >= 256u) && (Trait::kPayloadBytes < 4096u);
            auto raw_h  = kCacheHdr4w ? Trait::load_header(tile_ptr, lane) : Trait::unpack_header(Trait::load_raw_header_nt(tile_ptr, lane));
            auto raw_c0 = Trait::load_raw_chunk32_nt(tile_ptr, lane, sb0);
            auto raw_c1 = Trait::load_raw_chunk32_nt(tile_ptr, lane, sb1);
            #pragma unroll 1
            for (uint32_t kt = 0u; kt < n_col_tiles; ++kt) {
                const auto c0 = Trait::make_chunk32(raw_c0, raw_h, sb0);
                const auto c1 = Trait::make_chunk32(raw_c1, raw_h, sb1);
                const uint8_t* next_tile_ptr = tile_ptr + Trait::kTileBytes;
                if (kt + 1u < n_col_tiles) {
                    raw_h  = kCacheHdr4w ? Trait::load_header(next_tile_ptr, lane) : Trait::unpack_header(Trait::load_raw_header_nt(next_tile_ptr, lane));
                    raw_c0 = Trait::load_raw_chunk32_nt(next_tile_ptr, lane, sb0);
                    raw_c1 = Trait::load_raw_chunk32_nt(next_tile_ptr, lane, sb1);
                    __builtin_amdgcn_sched_barrier(0);
                }
                wmma_accum_chunk32_decode<Trait, kAlignedK>(
                    c0, x_sb, K, 0u, fast_k16, lane, lds_lut, acc_top, acc_bot);
                wmma_accum_chunk32_decode<Trait, kAlignedK>(
                    c1, x_sb, K, 32u, fast_k16, lane, lds_lut, acc_top, acc_bot);
                tile_ptr = next_tile_ptr;
                x_sb    += kTileCols;
            }
        }
    } else
#endif
    {
        #pragma unroll 1
        for (uint32_t kt = 0u; kt < n_col_tiles; ++kt) {
            typename Trait::TileHeader hdr;
            typename Trait::Chunk32    c0;
            typename Trait::Chunk32    c1;
            if constexpr (kUseNT && HasNonTemporalDecode<Trait>) {
                hdr = Trait::load_header_nt(tile_ptr, lane);
                c0  = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb0);
                c1  = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb1);
            } else {
                hdr = Trait::load_header(tile_ptr, lane);
                c0  = Trait::load_chunk32(tile_ptr, hdr, lane, sb0);
                c1  = Trait::load_chunk32(tile_ptr, hdr, lane, sb1);
            }
            wmma_accum_chunk32_decode<Trait, kAlignedK>(
                c0, x_sb, K, 0u, fast_k16, lane, lds_lut, acc_top, acc_bot);
            wmma_accum_chunk32_decode<Trait, kAlignedK>(
                c1, x_sb, K, 32u, fast_k16, lane, lds_lut, acc_top, acc_bot);
            tile_ptr += Trait::kTileBytes;
            x_sb     += kTileCols;
        }
    }

    if constexpr (kUseLdsLutDecode<Trait>) {
        lds_barrier();
    }
    const uint32_t col = wmma_out_col(lane);
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t t    = wmma_out_row(lane, i);
        const uint32_t swiz = (t & 1u) << 4u;
        lds_red[wave_id][t][col ^ swiz]         = acc_top[i];
        lds_red[wave_id][t][(col + 16u) ^ swiz] = acc_bot[i];
    }
    lds_barrier();

    const uint32_t row = row_tile * kTileRows + lane;
    if (row < N) {
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t t = wave_id + step * 4u;
            if (t < T) {
                const uint32_t src_col = lane ^ ((t & 1u) << 4u);
                const float sum = (lds_red[0][t][src_col] + lds_red[1][t][src_col]) +
                                  (lds_red[2][t][src_col] + lds_red[3][t][src_col]);
                store_elem<OutT>(y_out, static_cast<size_t>(t) * N + row, sum, false, false);
            }
        }
    }
}

// Helper to cooperatively load a BM x 32 FP16 tile of X into lds_x[BM][40] with 128 threads.
template <uint32_t BM>
__device__ __forceinline__ void coop_load_x_tile_32(
    const _Float16* __restrict__ x_f16,
    uint32_t T,
    uint32_t K,
    uint32_t t_base,
    uint32_t k_base,
    _Float16 lds_x[BM][40]) {
    // 128 threads load BM * 32 elements.
    // For BM == 64: 16 elems/thread (2 threads per row).
    // For BM == 32:  8 elems/thread (4 threads per row).
    if constexpr (BM == 64u) {
        const uint32_t tx = threadIdx.x >> 1u;
        const uint32_t kx = (threadIdx.x & 1u) * 16u;
        const uint32_t gt = t_base + tx;
        const uint32_t gk = k_base + kx;
        if (gt < T && gk + 16u <= K && ((K & 7u) == 0u)) {
            const _Float16* src = x_f16 + static_cast<size_t>(gt) * K + gk;
            const uint4 v0 = *reinterpret_cast<const uint4*>(src);
            const uint4 v1 = *reinterpret_cast<const uint4*>(src + 8u);
            *reinterpret_cast<uint4*>(&lds_x[tx][kx])      = v0;
            *reinterpret_cast<uint4*>(&lds_x[tx][kx + 8u]) = v1;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < 16u; ++i) {
                lds_x[tx][kx + i] = (gt < T && gk + i < K)
                                        ? x_f16[static_cast<size_t>(gt) * K + gk + i]
                                        : static_cast<_Float16>(0.0f);
            }
        }
    } else {
        static_assert(BM == 32u, "coop_load_x_tile_32 supports BM == 32 or BM == 64");
        const uint32_t tx = threadIdx.x >> 2u;
        const uint32_t kx = (threadIdx.x & 3u) * 8u;
        const uint32_t gt = t_base + tx;
        const uint32_t gk = k_base + kx;
        if (gt < T && gk + 8u <= K && ((K & 7u) == 0u)) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(gt) * K + gk);
            *reinterpret_cast<uint4*>(&lds_x[tx][kx]) = v0;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                lds_x[tx][kx + i] = (gt < T && gk + i < K)
                                        ? x_f16[static_cast<size_t>(gt) * K + gk + i]
                                        : static_cast<_Float16>(0.0f);
            }
        }
    }
}

// Helper to cooperatively decode a 64 x 32 weight tile into lds_w[64][40] with 128 threads (4 waves).
template <typename Trait>
__device__ __forceinline__ void coop_decode_w_tile_64x32(
    const uint8_t* __restrict__ dec_tile_ptr,
    const typename Trait::TileHeader& hdr,
    bool valid_dec_rt,
    uint32_t sb,
    uint32_t wave_id,
    uint32_t lane,
    _Float16 lds_w[64][40]) {
    const uint32_t dec_half = wave_id & 1u;
    const uint32_t lds_row  = (wave_id >> 1u) * 32u + lane;
    const uint32_t lds_col  = dec_half * 16u;
    if (valid_dec_rt) {
        _Float16 w16[16];
        Trait::decode_16_f16(dec_tile_ptr, hdr, lane, sb * 2u + dec_half, w16);
        uint4 v0{};
        uint4 v1{};
        __builtin_memcpy(&v0, w16, 16u);
        __builtin_memcpy(&v1, w16 + 8u, 16u);
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col])      = v0;
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col + 8u]) = v1;
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col])      = z;
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col + 8u]) = z;
    }
}

// T >= 17 Tiled LDS + Wave32 WMMA prefill body (BM=64, BN=64, BK=32, 4 waves = 128 threads).
template <typename Trait, typename OutT, bool kPeerPushF16 = false>
__device__ __forceinline__ void run_gemm_prefill_wmma_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t pref_n_tile,
    uint32_t pref_m_tile,
    bool accumulate,
    _Float16 lds_x[64][40],
    _Float16 lds_w[64][40],
    bool silu_gate_mul = false,
    uint16_t (*smem_f16)[64] = nullptr,
    uint16_t* __restrict__ peer_dst_f16 = nullptr,
    uint32_t* __restrict__ local_done_counter = nullptr,
    uint64_t* __restrict__ peer_signal_dev = nullptr,
    const runtime::StepParams* __restrict__ step_params_dev = nullptr,
    uint32_t phase_id = 0u,
    bool local_also_f16 = false) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_m  = wave_id >> 1u; // 0: tokens 0..31, 1: tokens 32..63
    const uint32_t wave_n  = wave_id & 1u;  // 0: rows   0..31, 1: rows   32..63

    const uint32_t t_base = pref_m_tile * 64u;
    const uint32_t r_base = pref_n_tile * 64u;

    const uint32_t dec_rt       = pref_n_tile * 2u + (wave_id >> 1u);
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);

    Float8 acc00 = wmma_zero_acc();
    Float8 acc01 = wmma_zero_acc();
    Float8 acc10 = wmma_zero_acc();
    Float8 acc11 = wmma_zero_acc();

    for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
        const uint8_t* dec_tile_ptr =
            valid_dec_rt
                ? (w_data + (static_cast<size_t>(dec_rt) * n_col_tiles + ct) * Trait::kTileBytes)
                : nullptr;
        typename Trait::TileHeader hdr{};
        if (valid_dec_rt) {
            hdr = Trait::load_header(dec_tile_ptr, lane);
        }

        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            coop_load_x_tile_32<64u>(x_f16, T, K, t_base, ct * kTileCols + sb * 32u, lds_x);
            coop_decode_w_tile_64x32<Trait>(dec_tile_ptr, hdr, valid_dec_rt, sb, wave_id, lane, lds_w);
            __syncthreads();

            #pragma unroll
            for (uint32_t ks = 0; ks < 2u; ++ks) {
                const uint32_t k_off = ks * 16u;
                const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 40u, lane);
                const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][k_off], 40u, lane);
                const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[wave_n * 32u][k_off], 40u, lane);
                acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 40u, lane);
                acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
            }
            __syncthreads();
        }
    }

    const uint32_t col   = wmma_out_col(lane);
    if constexpr (kPeerPushF16 && std::is_same_v<OutT, float>) {
        (void)accumulate;
        const uint32_t lc0 = wave_n * 32u + col;
        const uint32_t lc1 = lc0 + 16u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t rm  = wmma_out_row(lane, i);
            const uint32_t lt0 = wave_m * 32u + rm;
            const uint32_t lt1 = lt0 + 16u;
            smem_f16[lt0][lc0] = f32_to_u16_f16(acc00[i]);
            smem_f16[lt0][lc1] = f32_to_u16_f16(acc01[i]);
            smem_f16[lt1][lc0] = f32_to_u16_f16(acc10[i]);
            smem_f16[lt1][lc1] = f32_to_u16_f16(acc11[i]);
            if (!local_also_f16) {
                const uint32_t gt0  = t_base + lt0;
                const uint32_t gt1  = t_base + lt1;
                const uint32_t row0 = r_base + lc0;
                const uint32_t row1 = r_base + lc1;
                if (gt0 < T) {
                    y_out[static_cast<size_t>(gt0) * N + row0] = acc00[i];
                    y_out[static_cast<size_t>(gt0) * N + row1] = acc01[i];
                }
                if (gt1 < T) {
                    y_out[static_cast<size_t>(gt1) * N + row0] = acc10[i];
                    y_out[static_cast<size_t>(gt1) * N + row1] = acc11[i];
                }
            }
        }
        lds_barrier();

        const uint32_t out_row    = threadIdx.x >> 3u; // 0..15
        const uint32_t out_col_u4 = threadIdx.x & 7u;  // 0..7 (8 * 8 = 64 FP16 = 128B burst)
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t lt = out_row + p * 16u;
            const uint32_t gt = t_base + lt;
            if (gt < T) {
                const uint4  hv     = reinterpret_cast<const uint4*>(&smem_f16[lt][0])[out_col_u4];
                const size_t off_u4 = (static_cast<size_t>(gt) * N + r_base) >> 3u;
                reinterpret_cast<uint4*>(peer_dst_f16)[off_u4 + out_col_u4] = hv;
                if (local_also_f16) {
                    reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(y_out))[off_u4 + out_col_u4] = hv;
                }
            }
        }
        epilogue_flush_and_signal_peer(
            local_done_counter, peer_signal_dev, step_params_dev, phase_id, /*sync_all_waves=*/true);
    } else {
        (void)smem_f16;
        (void)peer_dst_f16;
        (void)local_done_counter;
        (void)peer_signal_dev;
        (void)step_params_dev;
        (void)phase_id;
        (void)local_also_f16;
        const uint32_t row0  = r_base + wave_n * 32u + col;
        const uint32_t row1  = row0 + 16u;
        const uint32_t t0_b  = t_base + wave_m * 32u;
        const uint32_t t1_b  = t0_b + 16u;

        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t rm = wmma_out_row(lane, i);
            const uint32_t gt0 = t0_b + rm;
            const uint32_t gt1 = t1_b + rm;
            if (gt0 < T) {
                if (row0 < N) {
                    store_elem<OutT>(y_out, static_cast<size_t>(gt0) * N + row0, acc00[i], accumulate, silu_gate_mul);
                }
                if (row1 < N) {
                    store_elem<OutT>(y_out, static_cast<size_t>(gt0) * N + row1, acc01[i], accumulate, silu_gate_mul);
                }
            }
            if (gt1 < T) {
                if (row0 < N) {
                    store_elem<OutT>(y_out, static_cast<size_t>(gt1) * N + row0, acc10[i], accumulate, silu_gate_mul);
                }
                if (row1 < N) {
                    store_elem<OutT>(y_out, static_cast<size_t>(gt1) * N + row1, acc11[i], accumulate, silu_gate_mul);
                }
            }
        }
    }
}

// Helper to cooperatively load a 128 x 32 FP16 tile of X into lds_x[128][40] with 256 threads (8 waves).
__device__ __forceinline__ void coop_load_x_tile_128x32(
    const _Float16* __restrict__ x_f16,
    uint32_t T,
    uint32_t K,
    uint32_t t_base,
    uint32_t k_base,
    _Float16 lds_x[128][40]) {
    // 256 threads load 128 * 32 = 4096 FP16 -> 16 FP16/thread (2 threads per row, 2 x uint4).
    const uint32_t tx = threadIdx.x >> 1u;
    const uint32_t kx = (threadIdx.x & 1u) * 16u;
    const uint32_t gt = t_base + tx;
    const uint32_t gk = k_base + kx;
    if (gt < T && gk + 16u <= K && ((K & 7u) == 0u)) {
        const _Float16* src = x_f16 + static_cast<size_t>(gt) * K + gk;
        const uint4 v0 = *reinterpret_cast<const uint4*>(src);
        const uint4 v1 = *reinterpret_cast<const uint4*>(src + 8u);
        *reinterpret_cast<uint4*>(&lds_x[tx][kx])      = v0;
        *reinterpret_cast<uint4*>(&lds_x[tx][kx + 8u]) = v1;
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            lds_x[tx][kx + i] = (gt < T && gk + i < K)
                                    ? x_f16[static_cast<size_t>(gt) * K + gk + i]
                                    : static_cast<_Float16>(0.0f);
        }
    }
}

// Helper to cooperatively load a 128 x 64 FP16 tile of X into lds_x[128][72] with 256 threads (8 waves).
// Uses 8 contiguous lanes per row (8 x uint4 = 128B coalesced cache-line burst!) across 4 row passes!
__device__ __forceinline__ void coop_load_x_tile_128x64(
    const _Float16* __restrict__ x_f16,
    uint32_t T,
    uint32_t K,
    uint32_t t_base,
    uint32_t k_base,
    _Float16 lds_x[128][72]) {
    const uint32_t row_g = threadIdx.x >> 3u;       // 0..31
    const uint32_t col_x = (threadIdx.x & 7u) * 8u; // 0, 8, 16, 24, 32, 40, 48, 56 (16B = uint4)
    const uint32_t gk    = k_base + col_x;
    if (t_base + 128u <= T && k_base + 64u <= K && ((K & 7u) == 0u)) {
        const _Float16* base_p = x_f16 + static_cast<size_t>(t_base + row_g) * K + gk;
        const size_t    str32  = static_cast<size_t>(32u) * K;
        const uint4     v0     = *reinterpret_cast<const uint4*>(base_p);
        const uint4     v1     = *reinterpret_cast<const uint4*>(base_p + str32);
        *reinterpret_cast<uint4*>(&lds_x[row_g][col_x])       = v0;
        *reinterpret_cast<uint4*>(&lds_x[row_g + 32u][col_x]) = v1;
        const uint4     v2     = *reinterpret_cast<const uint4*>(base_p + str32 * 2u);
        const uint4     v3     = *reinterpret_cast<const uint4*>(base_p + str32 * 3u);
        *reinterpret_cast<uint4*>(&lds_x[row_g + 64u][col_x]) = v2;
        *reinterpret_cast<uint4*>(&lds_x[row_g + 96u][col_x]) = v3;
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t tx = row_g + p * 32u;
            const uint32_t gt = t_base + tx;
            if (gt < T && gk + 8u <= K && ((K & 7u) == 0u)) {
                *reinterpret_cast<uint4*>(&lds_x[tx][col_x]) =
                    *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(gt) * K + gk);
            } else {
                *reinterpret_cast<uint4*>(&lds_x[tx][col_x]) = z;
                if (gt < T && gk < K) {
                    const uint32_t lim = (K - gk < 8u) ? (K - gk) : 8u;
                    const _Float16* src = x_f16 + static_cast<size_t>(gt) * K + gk;
                    for (uint32_t i = 0; i < lim; ++i) {
                        lds_x[tx][col_x + i] = src[i];
                    }
                }
            }
        }
    }
}

// Helper to cooperatively decode a 64 x 64 weight tile into lds_w[64][72] with 256 threads (8 waves).
// Maps 2 adjacent lanes to the 2 halves of each 32-col subblock so all 32 lanes read ONE contiguous 256B burst!
template <typename Trait>
__device__ __forceinline__ void coop_decode_w_tile_64x64(
    const uint8_t* __restrict__ dec_tile_ptr,
    const typename Trait::TileHeader& hdr,
    bool valid_dec_rt,
    uint32_t sb2,
    uint32_t wave_id,
    uint32_t lane,
    _Float16 lds_w[64][72]) {
    // wave_id >> 2 selects row tile 0..1 (32 rows each);
    // (wave_id >> 1) & 1 selects subblock 0..1 (32 cols each);
    // wave_id & 1 selects half of the 32 rows (rows 0..15 vs 16..31);
    // lane >> 1 selects row within the 16-row half; lane & 1 selects chunk16 half (0..15 vs 16..31).
    const uint32_t rt_idx   = wave_id >> 2u;
    const uint32_t sb_off   = (wave_id >> 1u) & 1u;
    const uint32_t tile_row = (wave_id & 1u) * 16u + (lane >> 1u);
    const uint32_t col_half = lane & 1u;
    const uint32_t lds_row  = rt_idx * 32u + tile_row;
    const uint32_t lds_col  = sb_off * 32u + col_half * 16u;
    if (valid_dec_rt) {
        _Float16 w16[16];
        Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, (sb2 * 2u + sb_off) * 2u + col_half, w16);
        uint4 v0{};
        uint4 v1{};
        __builtin_memcpy(&v0, w16, 16u);
        __builtin_memcpy(&v1, w16 + 8u, 16u);
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col])      = v0;
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col + 8u]) = v1;
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col])      = z;
        *reinterpret_cast<uint4*>(&lds_w[lds_row][lds_col + 8u]) = z;
    }
}

// High-throughput T > 64 Tiled LDS + Wave32 WMMA prefill body (BM=128, BN=64, BK=64, 8 waves = 256 threads).
// Halves Q4_K dequants/FLOP & barriers vs BM=64, BK=32 while keeping identical 32 acc VGPRs/wave!
template <typename Trait, typename OutT, bool kPeerPushQ8 = false>
__device__ __forceinline__ void run_gemm_prefill_wmma_128_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t pref_n_tile,
    uint32_t pref_m_tile,
    bool accumulate,
    _Float16 lds_x[128][72],
    _Float16 lds_w[64][72],
    bool silu_gate_mul = false,
    uint32_t (*smem_q)[16] = nullptr,
    uint16_t (*smem_sc)[2] = nullptr,
    int8_t* __restrict__ local_dst_q = nullptr,
    uint16_t* __restrict__ local_dst_scales = nullptr,
    int8_t* __restrict__ peer_dst_q = nullptr,
    uint16_t* __restrict__ peer_dst_scales = nullptr,
    uint32_t* __restrict__ local_done_counter = nullptr,
    uint64_t* __restrict__ peer_signal_dev = nullptr,
    const runtime::StepParams* __restrict__ step_params_dev = nullptr,
    uint32_t phase_id = 0u) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_m  = wave_id >> 1u; // 0..3: tokens 0..31, 32..63, 64..95, 96..127
    const uint32_t wave_n  = wave_id & 1u;  // 0..1: rows   0..31, 32..63

    const uint32_t t_base = pref_m_tile * 128u;
    const uint32_t r_base = pref_n_tile * 64u;

    const uint32_t dec_rt       = pref_n_tile * 2u + (wave_id >> 2u);
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);
    const uint32_t dec_tile_row = (wave_id & 1u) * 16u + (lane >> 1u);

    const bool wave_has_m0 = (t_base + wave_m * 32u < T);
    const bool wave_has_m1 = (t_base + wave_m * 32u + 16u < T);

    Float8 acc00 = wmma_zero_acc();
    Float8 acc01 = wmma_zero_acc();
    Float8 acc10 = wmma_zero_acc();
    Float8 acc11 = wmma_zero_acc();

    for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
        const uint8_t* dec_tile_ptr =
            valid_dec_rt
                ? (w_data + (static_cast<size_t>(dec_rt) * n_col_tiles + ct) * Trait::kTileBytes)
                : nullptr;
        typename Trait::TileHeader hdr{};
        if (valid_dec_rt) {
            hdr = Trait::load_header(dec_tile_ptr, dec_tile_row);
        }

        #pragma unroll 1
        for (uint32_t sb2 = 0; sb2 < 4u; ++sb2) {
            coop_load_x_tile_128x64(x_f16, T, K, t_base, ct * kTileCols + sb2 * 64u, lds_x);
            coop_decode_w_tile_64x64<Trait>(dec_tile_ptr, hdr, valid_dec_rt, sb2, wave_id, lane, lds_w);
            __syncthreads();

            if (wave_has_m0) {
                if (wave_has_m1) {
                    #pragma unroll
                    for (uint32_t ks = 0; ks < 4u; ++ks) {
                        const uint32_t k_off = ks * 16u;
                        const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 72u, lane);
                        const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][k_off], 72u, lane);
                        const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[wave_n * 32u][k_off], 72u, lane);
                        const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 72u, lane);
                        acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                        acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                        acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                        acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t ks = 0; ks < 4u; ++ks) {
                        const uint32_t k_off = ks * 16u;
                        const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 72u, lane);
                        const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[wave_n * 32u][k_off], 72u, lane);
                        acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                        const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 72u, lane);
                        acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                    }
                }
            }
            __syncthreads();
        }
    }

    const uint32_t col = wmma_out_col(lane);
    if constexpr (kPeerPushQ8) {
        (void)y_out;
        (void)accumulate;
        #pragma unroll 1
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t rm  = wmma_out_row(lane, i);
            const uint32_t lt0 = wave_m * 32u + rm;
            const uint32_t lt1 = lt0 + 16u;
            epilogue_quantize_q8_subblock32_lds<16u, 2u>(acc00[i], acc01[i], col, lt0, wave_n, smem_q, smem_sc);
            epilogue_quantize_q8_subblock32_lds<16u, 2u>(acc10[i], acc11[i], col, lt1, wave_n, smem_q, smem_sc);
        }
        lds_barrier();

        const uint32_t out_row_t  = threadIdx.x >> 2u; // 0..63
        const uint32_t out_col_u4 = threadIdx.x & 3u;  // 0..3 (4 * 16 = 64 INT8 = 64B)
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t lt = out_row_t + p * 64u;
            const uint32_t gt = t_base + lt;
            if (gt < T) {
                const uint4  qv    = reinterpret_cast<const uint4*>(&smem_q[lt][0])[out_col_u4];
                const size_t q_off = (static_cast<size_t>(gt) * N + r_base) >> 4u;
                reinterpret_cast<uint4*>(local_dst_q)[q_off + out_col_u4] = qv;
                reinterpret_cast<uint4*>(peer_dst_q)[q_off + out_col_u4]  = qv;
            }
        }
        if (threadIdx.x < 128u) {
            const uint32_t gt = t_base + threadIdx.x;
            if (gt < T) {
                const uint32_t sv     = *reinterpret_cast<const uint32_t*>(&smem_sc[threadIdx.x][0]);
                const size_t   sc_off = (static_cast<size_t>(gt) * N + r_base) >> 6u;
                reinterpret_cast<uint32_t*>(local_dst_scales)[sc_off] = sv;
                reinterpret_cast<uint32_t*>(peer_dst_scales)[sc_off]  = sv;
            }
        }
        epilogue_flush_and_signal_peer(
            local_done_counter, peer_signal_dev, step_params_dev, phase_id, /*sync_all_waves=*/true);
    } else {
        (void)smem_q;
        (void)smem_sc;
        (void)local_dst_q;
        (void)local_dst_scales;
        (void)peer_dst_q;
        (void)peer_dst_scales;
        (void)local_done_counter;
        (void)peer_signal_dev;
        (void)step_params_dev;
        (void)phase_id;
        const uint32_t row0  = r_base + wave_n * 32u + col;
        const uint32_t row1  = row0 + 16u;
        const uint32_t t0_b  = t_base + wave_m * 32u;
        const uint32_t t1_b  = t0_b + 16u;

        auto emit_out = [&](size_t idx, float acc) {
            store_elem<OutT>(y_out, idx, acc, accumulate, silu_gate_mul);
        };

        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t rm  = wmma_out_row(lane, i);
            const uint32_t gt0 = t0_b + rm;
            const uint32_t gt1 = t1_b + rm;
            if (gt0 < T) {
                if (row0 < N) {
                    emit_out(static_cast<size_t>(gt0) * N + row0, acc00[i]);
                }
                if (row1 < N) {
                    emit_out(static_cast<size_t>(gt0) * N + row1, acc01[i]);
                }
            }
            if (gt1 < T) {
                if (row0 < N) {
                    emit_out(static_cast<size_t>(gt1) * N + row0, acc10[i]);
                }
                if (row1 < N) {
                    emit_out(static_cast<size_t>(gt1) * N + row1, acc11[i]);
                }
            }
        }
    }
}

template <typename Trait, typename OutT>
__launch_bounds__(256)
__global__ void k_gemm_prefill_wmma_128(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    bool accumulate,
    bool silu_gate_mul = false) {
    __shared__ _Float16 lds_x[128][72];
    __shared__ _Float16 lds_w[64][72];
    run_gemm_prefill_wmma_128_body<Trait, OutT>(
        w_data, x_f16, y_out, N, K, T, n_row_tiles, n_col_tiles,
        blockIdx.x, blockIdx.y, accumulate, lds_x, lds_w, silu_gate_mul);
}

// Fused T in [65..128] Prefill GEMM (BM=128, BN=64) + symmetric per-32 Q8 quantize + BAR1 push + signal!
template <typename Trait>
__launch_bounds__(256)
__global__ void k_gemm_prefill_wmma_128_peer_q8(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    int8_t* __restrict__ local_dst_q,
    uint16_t* __restrict__ local_dst_scales,
    int8_t* __restrict__ peer_dst_q,
    uint16_t* __restrict__ peer_dst_scales,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    union SharedUnion {
        struct {
            _Float16 x[128][72];
            _Float16 w[64][72];
        } gemm;
        struct {
            alignas(16) uint32_t q[128][16];
            alignas(4)  uint16_t sc[128][2];
        } q8;
    };
    __shared__ SharedUnion smem;
    run_gemm_prefill_wmma_128_body<Trait, float, true>(
        w_data, x_f16, nullptr, N, K, T, n_row_tiles, n_col_tiles,
        blockIdx.x, blockIdx.y, false, smem.gemm.x, smem.gemm.w, false,
        smem.q8.q, smem.q8.sc, local_dst_q, local_dst_scales, peer_dst_q, peer_dst_scales,
        local_done_counter, peer_signal_dev, step_params_dev, phase_id);
}

// High-throughput T > 128, N >= 128 Prefill GEMM body (BM=128, BN=128, BK=32, 8 waves = 256 threads, ONLY 20 KiB LDS!):
//   - Halves global X traffic (128-row reuse per X load) and cuts LDS reads/WMMA by 25% (1.5 vs 2.0)!
//   - 100% coalesced 4-lane/row X loads (64B/row) and 2-lane/row W loads (256B contiguous burst/wave)!
template <typename Trait, typename OutT, bool kPeerPushQ8 = false>
__device__ __forceinline__ void run_gemm_prefill_wmma_128x128_body(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t pref_n_tile,
    uint32_t pref_m_tile,
    bool accumulate,
    _Float16 lds_x[128][40],
    _Float16 lds_w[128][40],
    uint32_t split_mid_ct = 0u,
    bool silu_gate_mul = false,
    uint32_t (*smem_q)[32] = nullptr,
    uint16_t (*smem_sc)[4] = nullptr,
    int8_t* __restrict__ local_dst_q = nullptr,
    uint16_t* __restrict__ local_dst_scales = nullptr,
    int8_t* __restrict__ peer_dst_q = nullptr,
    uint16_t* __restrict__ peer_dst_scales = nullptr,
    uint32_t* __restrict__ local_done_counter = nullptr,
    uint64_t* __restrict__ peer_signal_dev = nullptr,
    const runtime::StepParams* __restrict__ step_params_dev = nullptr,
    uint32_t phase_id = 0u,
    uint32_t ct_lo_override = 0u,
    uint32_t ct_hi_override = 0u,
    uint16_t* __restrict__ strag_tile_out = nullptr) {
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_m  = wave_id >> 1u; // 0..3: tokens 0..31, 32..63, 64..95, 96..127
    const uint32_t wave_n  = wave_id & 1u;  // 0..1: rows   0..63, 64..127

    const uint32_t t_base = pref_m_tile * 128u;
    const uint32_t r_base = pref_n_tile * 128u;

    const uint32_t rt_idx       = wave_id >> 1u; // 0..3: 4 row tiles = 128 output rows
    const uint32_t dec_rt       = pref_n_tile * 4u + rt_idx;
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);
    const uint32_t tile_row     = (wave_id & 1u) * 16u + (lane >> 1u);
    const uint32_t col_half     = lane & 1u;
    const uint32_t lds_w_row    = rt_idx * 32u + tile_row;
    const uint32_t lds_w_col    = col_half * 16u;

    const uint32_t x_row_g = threadIdx.x >> 2u;       // 0..63
    const uint32_t x_col   = (threadIdx.x & 3u) * 8u; // 0, 8, 16, 24

    const bool full_m    = (t_base + 128u <= T) && ((K & 7u) == 0u);
    const bool fast_k32  = (T > 0u) && ((K & 31u) == 0u) && (n_col_tiles > 0u);
    const bool wave_has_m0 = (t_base + wave_m * 32u < T);

    const bool     in_kernel_split = std::is_same_v<OutT, float> && (split_mid_ct > 0u) && (split_mid_ct < n_col_tiles);
    const uint32_t n_passes        = in_kernel_split ? 2u : 1u;

    #pragma unroll 1
    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        const uint32_t pass_ct_lo = in_kernel_split ? ((pass == 0u) ? 0u : split_mid_ct) : ct_lo_override;
        const uint32_t pass_ct_hi = in_kernel_split
                                        ? ((pass == 0u) ? split_mid_ct : n_col_tiles)
                                        : ((ct_hi_override > 0u) ? ct_hi_override : n_col_tiles);
        const bool     pass_accum = accumulate || (pass > 0u);

        Float8 acc00 = wmma_zero_acc();
        Float8 acc01 = wmma_zero_acc();
        Float8 acc02 = wmma_zero_acc();
        Float8 acc03 = wmma_zero_acc();
        Float8 acc10 = wmma_zero_acc();
        Float8 acc11 = wmma_zero_acc();
        Float8 acc12 = wmma_zero_acc();
        Float8 acc13 = wmma_zero_acc();

        if (fast_k32 && pass_ct_lo < pass_ct_hi && pass_ct_lo * kTileCols < K) {
            constexpr bool kHasRawPrefetch = HasRawPrefetch16<Trait>;
            const uint32_t  t_row0    = (t_base + x_row_g < T) ? (t_base + x_row_g) : (T - 1u);
            const uint32_t  t_row1    = (t_base + x_row_g + 64u < T) ? (t_base + x_row_g + 64u) : (T - 1u);
            const _Float16* x_base0   = x_f16 + static_cast<size_t>(t_row0) * K + x_col;
            const _Float16* x_base1   = x_f16 + static_cast<size_t>(t_row1) * K + x_col;
            const uint32_t  k_end_lim = (pass_ct_hi * kTileCols < K) ? (pass_ct_hi * kTileCols) : K;
            uint4 xv0 = *reinterpret_cast<const uint4*>(x_base0 + pass_ct_lo * kTileCols);
            uint4 xv1 = *reinterpret_cast<const uint4*>(x_base1 + pass_ct_lo * kTileCols);

            const uint8_t* dec_tile_ptr =
                valid_dec_rt
                    ? (w_data + (static_cast<size_t>(dec_rt) * n_col_tiles + pass_ct_lo) * Trait::kTileBytes)
                    : nullptr;
            typename Trait::TileHeader hdr{};
            typename TraitRaw16OrEmpty<Trait>::type raw_w{};
            uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_dec_rt) {
                hdr = Trait::load_header(dec_tile_ptr, tile_row);
                if constexpr (kHasRawPrefetch) {
                    raw_w = Trait::prefetch_raw_16(dec_tile_ptr, tile_row, col_half);
                } else {
                    _Float16 w16[16];
                    Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, col_half, w16);
                    __builtin_memcpy(&wv0, w16, 16u);
                    __builtin_memcpy(&wv1, w16 + 8u, 16u);
                }
            }

            for (uint32_t ct = pass_ct_lo; ct < pass_ct_hi; ++ct) {
                const uint32_t ct_k0 = ct * kTileCols;
                if (ct_k0 >= k_end_lim) {
                    break;
                }
                const uint32_t sb_lim = (ct_k0 + kTileCols <= k_end_lim) ? 8u : ((k_end_lim - ct_k0) >> 5u);
                #pragma unroll 1
                for (uint32_t sb = 0u; sb < sb_lim; ++sb) {
                    *reinterpret_cast<uint4*>(&lds_x[x_row_g][x_col])       = xv0;
                    *reinterpret_cast<uint4*>(&lds_x[x_row_g + 64u][x_col]) = xv1;
                    if constexpr (kHasRawPrefetch) {
                        if (valid_dec_rt) {
                            _Float16 w16[16];
                            Trait::decode_raw_16_f16(raw_w, hdr, sb * 2u + col_half, w16);
                            uint4 tv0{};
                            uint4 tv1{};
                            __builtin_memcpy(&tv0, w16, 16u);
                            __builtin_memcpy(&tv1, w16 + 8u, 16u);
                            *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = tv0;
                            *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = tv1;
                        } else {
                            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                            *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = z;
                            *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = z;
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = wv0;
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = wv1;
                    }
                    lds_barrier();

                    // Software-prefetch NEXT X tile AND NEXT raw W payload + header BEFORE all 16 WMMAs:
                    // only 2 VGPRs for raw_w (vs 8 VGPRs for decoded wv0/wv1!) -> hits <= 120 VGPRs (3 WGs/CU)!
                    const uint32_t k_next = ct * kTileCols + (sb + 1u) * 32u;
                    if (k_next < k_end_lim) {
                        xv0 = *reinterpret_cast<const uint4*>(x_base0 + k_next);
                        xv1 = *reinterpret_cast<const uint4*>(x_base1 + k_next);
                    }
                    if constexpr (kHasRawPrefetch) {
                        if (valid_dec_rt && k_next < k_end_lim) {
                            const uint32_t next_sb = (sb + 1u) & 7u;
                            if (next_sb == 0u) {
                                dec_tile_ptr += Trait::kTileBytes;
                                hdr = Trait::load_header(dec_tile_ptr, tile_row);
                            }
                            raw_w = Trait::prefetch_raw_16(dec_tile_ptr, tile_row, next_sb * 2u + col_half);
                        }
                    }

                    // First 8 WMMAs (ks = 0) with ping-pong B fragment double-buffering (hides LDS latency!)
                    if (wave_has_m0) {
                        const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][0u], 40u, lane);
                        const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][0u], 40u, lane);
                        WmmaFragAB       b0 = wmma_load_frag_lds(&lds_w[wave_n * 64u + 0u][0u], 40u, lane);
                        WmmaFragAB       b1 = wmma_load_frag_lds(&lds_w[wave_n * 64u + 16u][0u], 40u, lane);
                        acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                        acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                        b0    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 32u][0u], 40u, lane);
                        acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                        acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
                        b1    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 48u][0u], 40u, lane);
                        acc02 = wmma_f32_16x16x16_f16(a0, b0, acc02);
                        acc12 = wmma_f32_16x16x16_f16(a1, b0, acc12);
                        acc03 = wmma_f32_16x16x16_f16(a0, b1, acc03);
                        acc13 = wmma_f32_16x16x16_f16(a1, b1, acc13);
                    }

                    // Decode NEXT W chunk interleaved between ks=0 and ks=1 WMMAs for non-raw-prefetch traits
                    if constexpr (!kHasRawPrefetch) {
                        if (valid_dec_rt && k_next < k_end_lim) {
                            const uint32_t next_sb = (sb + 1u) & 7u;
                            if (next_sb == 0u) {
                                dec_tile_ptr += Trait::kTileBytes;
                                hdr = Trait::load_header(dec_tile_ptr, tile_row);
                            }
                            _Float16 w16[16];
                            Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, next_sb * 2u + col_half, w16);
                            __builtin_memcpy(&wv0, w16, 16u);
                            __builtin_memcpy(&wv1, w16 + 8u, 16u);
                        }
                    }

                    // Second 8 WMMAs (ks = 1) with ping-pong B fragment double-buffering
                    if (wave_has_m0) {
                        const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][16u], 40u, lane);
                        const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][16u], 40u, lane);
                        WmmaFragAB       b0 = wmma_load_frag_lds(&lds_w[wave_n * 64u + 0u][16u], 40u, lane);
                        WmmaFragAB       b1 = wmma_load_frag_lds(&lds_w[wave_n * 64u + 16u][16u], 40u, lane);
                        acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                        acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                        b0    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 32u][16u], 40u, lane);
                        acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                        acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
                        b1    = wmma_load_frag_lds(&lds_w[wave_n * 64u + 48u][16u], 40u, lane);
                        acc02 = wmma_f32_16x16x16_f16(a0, b0, acc02);
                        acc12 = wmma_f32_16x16x16_f16(a1, b0, acc12);
                        acc03 = wmma_f32_16x16x16_f16(a0, b1, acc03);
                        acc13 = wmma_f32_16x16x16_f16(a1, b1, acc13);
                    }
                    lds_barrier();
                }
            }
        } else {
            for (uint32_t ct = pass_ct_lo; ct < pass_ct_hi; ++ct) {
                const uint8_t* dec_tile_ptr =
                    valid_dec_rt
                        ? (w_data + (static_cast<size_t>(dec_rt) * n_col_tiles + ct) * Trait::kTileBytes)
                        : nullptr;
                typename Trait::TileHeader hdr{};
                if (valid_dec_rt) {
                    hdr = Trait::load_header(dec_tile_ptr, tile_row);
                }

                #pragma unroll 1
                for (uint32_t sb = 0; sb < 8u; ++sb) {
                    const uint32_t k_base = ct * kTileCols + sb * 32u;
                    const uint32_t gk     = k_base + x_col;
                    if (full_m && k_base + 32u <= K) {
                        const _Float16* base_p = x_f16 + static_cast<size_t>(t_base + x_row_g) * K + gk;
                        const uint4     v0     = *reinterpret_cast<const uint4*>(base_p);
                        const uint4     v1     = *reinterpret_cast<const uint4*>(base_p + static_cast<size_t>(64u) * K);
                        *reinterpret_cast<uint4*>(&lds_x[x_row_g][x_col])       = v0;
                        *reinterpret_cast<uint4*>(&lds_x[x_row_g + 64u][x_col]) = v1;
                    } else {
                        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                        #pragma unroll
                        for (uint32_t p = 0u; p < 2u; ++p) {
                            const uint32_t tx = x_row_g + p * 64u;
                            const uint32_t gt = t_base + tx;
                            if (gt < T && gk + 8u <= K && ((K & 7u) == 0u)) {
                                *reinterpret_cast<uint4*>(&lds_x[tx][x_col]) =
                                    *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(gt) * K + gk);
                            } else {
                                *reinterpret_cast<uint4*>(&lds_x[tx][x_col]) = z;
                                if (gt < T && gk < K) {
                                    const uint32_t lim = (K - gk < 8u) ? (K - gk) : 8u;
                                    const _Float16* src = x_f16 + static_cast<size_t>(gt) * K + gk;
                                    for (uint32_t i = 0; i < lim; ++i) {
                                        lds_x[tx][x_col + i] = src[i];
                                    }
                                }
                            }
                        }
                    }

                    if (valid_dec_rt) {
                        _Float16 w16[16];
                        Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, sb * 2u + col_half, w16);
                        uint4 v0{};
                        uint4 v1{};
                        __builtin_memcpy(&v0, w16, 16u);
                        __builtin_memcpy(&v1, w16 + 8u, 16u);
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = v0;
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = v1;
                    } else {
                        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = z;
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = z;
                    }
                    lds_barrier();

                    const bool wave_has_m0 = (t_base + wave_m * 32u < T);
                    const bool wave_has_m1 = (t_base + wave_m * 32u + 16u < T);
                    if (wave_has_m0) {
                        if (wave_has_m1) {
                            #pragma unroll
                            for (uint32_t ks = 0; ks < 2u; ++ks) {
                                const uint32_t   k_off = ks * 16u;
                                const WmmaFragAB a0    = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 40u, lane);
                                const WmmaFragAB a1    = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][k_off], 40u, lane);
                                WmmaFragAB       b     = wmma_load_frag_lds(&lds_w[wave_n * 64u + 0u][k_off], 40u, lane);
                                acc00 = wmma_f32_16x16x16_f16(a0, b, acc00);
                                acc10 = wmma_f32_16x16x16_f16(a1, b, acc10);
                                b = wmma_load_frag_lds(&lds_w[wave_n * 64u + 16u][k_off], 40u, lane);
                                acc01 = wmma_f32_16x16x16_f16(a0, b, acc01);
                                acc11 = wmma_f32_16x16x16_f16(a1, b, acc11);
                                b = wmma_load_frag_lds(&lds_w[wave_n * 64u + 32u][k_off], 40u, lane);
                                acc02 = wmma_f32_16x16x16_f16(a0, b, acc02);
                                acc12 = wmma_f32_16x16x16_f16(a1, b, acc12);
                                b = wmma_load_frag_lds(&lds_w[wave_n * 64u + 48u][k_off], 40u, lane);
                                acc03 = wmma_f32_16x16x16_f16(a0, b, acc03);
                                acc13 = wmma_f32_16x16x16_f16(a1, b, acc13);
                            }
                        } else {
                            #pragma unroll
                            for (uint32_t ks = 0; ks < 2u; ++ks) {
                                const uint32_t   k_off = ks * 16u;
                                const WmmaFragAB a0    = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 40u, lane);
                                WmmaFragAB       b     = wmma_load_frag_lds(&lds_w[wave_n * 64u + 0u][k_off], 40u, lane);
                                acc00 = wmma_f32_16x16x16_f16(a0, b, acc00);
                                b = wmma_load_frag_lds(&lds_w[wave_n * 64u + 16u][k_off], 40u, lane);
                                acc01 = wmma_f32_16x16x16_f16(a0, b, acc01);
                                b = wmma_load_frag_lds(&lds_w[wave_n * 64u + 32u][k_off], 40u, lane);
                                acc02 = wmma_f32_16x16x16_f16(a0, b, acc02);
                                b = wmma_load_frag_lds(&lds_w[wave_n * 64u + 48u][k_off], 40u, lane);
                                acc03 = wmma_f32_16x16x16_f16(a0, b, acc03);
                            }
                        }
                    }
                    lds_barrier();
                }
            }
        }

        const uint32_t col = wmma_out_col(lane);
        if constexpr (kPeerPushQ8) {
            (void)y_out;
            (void)pass_accum;
            const uint32_t sb_base = wave_n * 2u;
            #pragma unroll 1
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t rm  = wmma_out_row(lane, i);
                const uint32_t lt0 = wave_m * 32u + rm;
                const uint32_t lt1 = lt0 + 16u;
                epilogue_quantize_q8_subblock32_lds(acc00[i], acc01[i], col, lt0, sb_base, smem_q, smem_sc);
                epilogue_quantize_q8_subblock32_lds(acc02[i], acc03[i], col, lt0, sb_base + 1u, smem_q, smem_sc);
                epilogue_quantize_q8_subblock32_lds(acc10[i], acc11[i], col, lt1, sb_base, smem_q, smem_sc);
                epilogue_quantize_q8_subblock32_lds(acc12[i], acc13[i], col, lt1, sb_base + 1u, smem_q, smem_sc);
            }
            lds_barrier();

            const uint32_t out_row_t  = threadIdx.x >> 3u;
            const uint32_t out_col_u4 = threadIdx.x & 7u;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t lt = out_row_t + p * 32u;
                const uint32_t gt = t_base + lt;
                if (gt < T) {
                    const uint4  qv    = reinterpret_cast<const uint4*>(&smem_q[lt][0])[out_col_u4];
                    const size_t q_off = (static_cast<size_t>(gt) * N + r_base) >> 4u;
                    reinterpret_cast<uint4*>(local_dst_q)[q_off + out_col_u4] = qv;
                    reinterpret_cast<uint4*>(peer_dst_q)[q_off + out_col_u4]  = qv;
                }
            }
            if (threadIdx.x < 128u) {
                const uint32_t gt = t_base + threadIdx.x;
                if (gt < T) {
                    const uint2  sv     = *reinterpret_cast<const uint2*>(&smem_sc[threadIdx.x][0]);
                    const size_t sc_off = (static_cast<size_t>(gt) * N + r_base) >> 7u;
                    reinterpret_cast<uint2*>(local_dst_scales)[sc_off] = sv;
                    reinterpret_cast<uint2*>(peer_dst_scales)[sc_off]  = sv;
                }
            }
            epilogue_flush_and_signal_peer(
                local_done_counter, peer_signal_dev, step_params_dev, phase_id, /*sync_all_waves=*/true);
        } else {
            (void)smem_q;
            (void)smem_sc;
            (void)local_dst_q;
            (void)local_dst_scales;
            (void)peer_dst_q;
            (void)peer_dst_scales;
            (void)local_done_counter;
            (void)peer_signal_dev;
            (void)step_params_dev;
            (void)phase_id;
            if constexpr (std::is_same_v<OutT, uint16_t>) {
                if (strag_tile_out != nullptr) {
                    const uint32_t c0 = wave_n * 64u + col;
                    const uint32_t c1 = c0 + 16u;
                    const uint32_t c2 = c0 + 32u;
                    const uint32_t c3 = c0 + 48u;
                    const uint32_t l0 = wave_m * 32u;
                    const uint32_t l1 = l0 + 16u;
                    #pragma unroll 1
                    for (uint32_t i = 0; i < 8u; ++i) {
                        const uint32_t rm = wmma_out_row(lane, i);
                        const size_t   b0 = static_cast<size_t>(l0 + rm) * 128u;
                        const size_t   b1 = static_cast<size_t>(l1 + rm) * 128u;
                        strag_tile_out[b0 + c0] = f32_to_u16_f16(acc00[i]);
                        strag_tile_out[b0 + c1] = f32_to_u16_f16(acc01[i]);
                        strag_tile_out[b0 + c2] = f32_to_u16_f16(acc02[i]);
                        strag_tile_out[b0 + c3] = f32_to_u16_f16(acc03[i]);
                        strag_tile_out[b1 + c0] = f32_to_u16_f16(acc10[i]);
                        strag_tile_out[b1 + c1] = f32_to_u16_f16(acc11[i]);
                        strag_tile_out[b1 + c2] = f32_to_u16_f16(acc12[i]);
                        strag_tile_out[b1 + c3] = f32_to_u16_f16(acc13[i]);
                    }
                    continue;
                }
            } else {
                (void)strag_tile_out;
            }
            const uint32_t row0 = r_base + wave_n * 64u + col;
            const uint32_t row1 = row0 + 16u;
            const uint32_t row2 = row0 + 32u;
            const uint32_t row3 = row0 + 48u;
            const uint32_t t0_b = t_base + wave_m * 32u;
            const uint32_t t1_b = t0_b + 16u;

            auto emit_out = [&](size_t idx, float acc) {
                store_elem<OutT>(y_out, idx, acc, pass_accum, silu_gate_mul);
            };

            #pragma unroll 1
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t rm  = wmma_out_row(lane, i);
                const uint32_t gt0 = t0_b + rm;
                const uint32_t gt1 = t1_b + rm;
                if (gt0 < T) {
                    const size_t base0 = static_cast<size_t>(gt0) * N;
                    if (row0 < N) emit_out(base0 + row0, acc00[i]);
                    if (row1 < N) emit_out(base0 + row1, acc01[i]);
                    if (row2 < N) emit_out(base0 + row2, acc02[i]);
                    if (row3 < N) emit_out(base0 + row3, acc03[i]);
                }
                if (gt1 < T) {
                    const size_t base1 = static_cast<size_t>(gt1) * N;
                    if (row0 < N) emit_out(base1 + row0, acc10[i]);
                    if (row1 < N) emit_out(base1 + row1, acc11[i]);
                    if (row2 < N) emit_out(base1 + row2, acc12[i]);
                    if (row3 < N) emit_out(base1 + row3, acc13[i]);
                }
            }
        }
    }
}

template <typename Trait, typename OutT>
__launch_bounds__(256)
__global__ void k_gemm_prefill_wmma_128x128(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    bool accumulate,
    uint32_t split_mid_ct = 0u,
    bool silu_gate_mul = false) {
    __shared__ _Float16 lds_x[128][40];
    __shared__ _Float16 lds_w[128][40];
    // 2D L2-cache block swizzling: execute 8-wide N-tile strips across all M-tiles so the active
    // weight working set (~3.8 MiB) stays 100% resident in L2 across all M-tiles!
    constexpr uint32_t kSwizN = 8u;
    const uint32_t lin     = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t grp_sz  = kSwizN * gridDim.y;
    const uint32_t grp_id  = lin / grp_sz;
    const uint32_t rem     = lin - grp_id * grp_sz;
    const uint32_t x_start = grp_id * kSwizN;
    const uint32_t grp_w   = (x_start + kSwizN <= gridDim.x) ? kSwizN : (gridDim.x - x_start);
    const uint32_t swiz_y  = rem / grp_w;
    const uint32_t swiz_x  = x_start + (rem - swiz_y * grp_w);
    run_gemm_prefill_wmma_128x128_body<Trait, OutT>(
        w_data, x_f16, y_out, N, K, T, n_row_tiles, n_col_tiles,
        swiz_x, swiz_y, accumulate, lds_x, lds_w, split_mid_ct, silu_gate_mul);
}

// Fused Prefill GEMM + symmetric per-32 Q8 quantize + 128-bit BAR1 P2P peer push (+ optional signal, 0 extra LDS bytes!).
template <typename Trait>
__launch_bounds__(256)
__global__ void k_gemm_prefill_wmma_128x128_peer_q8(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    int8_t* __restrict__ local_dst_q,
    uint16_t* __restrict__ local_dst_scales,
    int8_t* __restrict__ peer_dst_q,
    uint16_t* __restrict__ peer_dst_scales,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id) {
    union SharedUnion {
        struct {
            _Float16 x[128][40];
            _Float16 w[128][40];
        } gemm;
        struct {
            alignas(16) uint32_t q[128][32];
            alignas(8)  uint16_t sc[128][4];
        } q8;
    };
    __shared__ SharedUnion smem;
    constexpr uint32_t kSwizN = 8u;
    const uint32_t lin     = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t grp_sz  = kSwizN * gridDim.y;
    const uint32_t grp_id  = lin / grp_sz;
    const uint32_t rem     = lin - grp_id * grp_sz;
    const uint32_t x_start = grp_id * kSwizN;
    const uint32_t grp_w   = (x_start + kSwizN <= gridDim.x) ? kSwizN : (gridDim.x - x_start);
    const uint32_t swiz_y  = rem / grp_w;
    const uint32_t swiz_x  = x_start + (rem - swiz_y * grp_w);
    run_gemm_prefill_wmma_128x128_body<Trait, float, true>(
        w_data, x_f16, nullptr, N, K, T, n_row_tiles, n_col_tiles,
        swiz_x, swiz_y, false, smem.gemm.x, smem.gemm.w, 0u, false,
        smem.q8.q, smem.q8.sc, local_dst_q, local_dst_scales, peer_dst_q, peer_dst_scales,
        local_done_counter, peer_signal_dev, step_params_dev, phase_id);
}

// Single-Launch Fused SwiGLU Prefill WMMA (BM=128, BN=64 gate + 64 up = 128 output cols/WG, 20 KiB LDS, 3 WGs/CU!):
//   - Shares lds_x & a0/a1 registers across BOTH W_gate and W_up (2x fewer X global & LDS loads!)
//   - Computes silu_f32(acc_gate) * acc_up directly in registers -> ELIMINATES 163.6 MB/layer intermediate GDDR6 round-trip!
template <typename Trait, bool kFastK256Only = false>
__device__ __forceinline__ void run_swiglu_prefill_wmma_128x64_body(
    const uint8_t* __restrict__ wg_data,
    const uint8_t* __restrict__ wu_data,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    _Float16 lds_x[128][40],
    _Float16 lds_w[128][40]) {
    constexpr uint32_t kSwizN = 8u;
    const uint32_t lin     = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t grp_sz  = kSwizN * gridDim.y;
    const uint32_t grp_id  = lin / grp_sz;
    const uint32_t rem     = lin - grp_id * grp_sz;
    const uint32_t x_start = grp_id * kSwizN;
    const uint32_t grp_w   = (x_start + kSwizN <= gridDim.x) ? kSwizN : (gridDim.x - x_start);
    const uint32_t pref_m  = rem / grp_w;
    const uint32_t pref_n  = x_start + (rem - pref_m * grp_w);

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_m  = wave_id >> 1u; // 0..3: tokens 0..31, 32..63, 64..95, 96..127
    const uint32_t wave_n  = wave_id & 1u;  // 0..1: hidden cols 0..31, 32..63 (both gate & up)

    const uint32_t t_base = pref_m * 128u;
    const uint32_t r_base = pref_n * 64u;

    const bool     is_up_loader = (wave_id >= 4u);
    const uint32_t w_rt_local   = (wave_id >> 1u) & 1u; // 0..1: 2 row tiles = 64 hidden rows
    const uint32_t dec_rt       = pref_n * 2u + w_rt_local;
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);
    const uint8_t* my_w_data    = is_up_loader ? wu_data : wg_data;
    const uint32_t tile_row     = (wave_id & 1u) * 16u + (lane >> 1u);
    const uint32_t col_half     = lane & 1u;
    const uint32_t lds_w_row    = (is_up_loader ? 64u : 0u) + w_rt_local * 32u + tile_row;
    const uint32_t lds_w_col    = col_half * 16u;

    const uint32_t x_row_g = threadIdx.x >> 2u;       // 0..63
    const uint32_t x_col   = (threadIdx.x & 3u) * 8u; // 0, 8, 16, 24

    const bool full_m      = kFastK256Only || ((t_base + 128u <= T) && ((K & 7u) == 0u));
    const bool fast_k256   = kFastK256Only || ((T > 0u) && ((K & 255u) == 0u) && (n_col_tiles > 0u));
    const bool wave_has_m0 = (t_base + wave_m * 32u < T);

    Float8 acc_g00 = wmma_zero_acc();
    Float8 acc_g01 = wmma_zero_acc();
    Float8 acc_u00 = wmma_zero_acc();
    Float8 acc_u01 = wmma_zero_acc();
    Float8 acc_g10 = wmma_zero_acc();
    Float8 acc_g11 = wmma_zero_acc();
    Float8 acc_u10 = wmma_zero_acc();
    Float8 acc_u11 = wmma_zero_acc();

    if (fast_k256) {
        constexpr bool kHasRawPrefetch = HasRawPrefetch16<Trait>;
        const uint32_t  t_row0    = (t_base + x_row_g < T) ? (t_base + x_row_g) : (T - 1u);
        const uint32_t  t_row1    = (t_base + x_row_g + 64u < T) ? (t_base + x_row_g + 64u) : (T - 1u);
        const _Float16* x_base0   = x_f16 + static_cast<size_t>(t_row0) * K + x_col;
        const _Float16* x_base1   = x_f16 + static_cast<size_t>(t_row1) * K + x_col;
        const uint32_t  k_end_lim = n_col_tiles * kTileCols;
        uint4 xv0 = *reinterpret_cast<const uint4*>(x_base0);
        uint4 xv1 = *reinterpret_cast<const uint4*>(x_base1);

        const uint8_t* dec_tile_ptr =
            valid_dec_rt
                ? (my_w_data + static_cast<size_t>(dec_rt) * n_col_tiles * Trait::kTileBytes)
                : nullptr;
        typename Trait::TileHeader hdr{};
        typename TraitRaw16OrEmpty<Trait>::type raw_w{};
        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_dec_rt) {
            hdr = Trait::load_header(dec_tile_ptr, tile_row);
            if constexpr (kHasRawPrefetch) {
                raw_w = Trait::prefetch_raw_16(dec_tile_ptr, tile_row, col_half);
            } else {
                _Float16 w16[16];
                Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, col_half, w16);
                __builtin_memcpy(&wv0, w16, 16u);
                __builtin_memcpy(&wv1, w16 + 8u, 16u);
            }
        }

        for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
            #pragma unroll 1
            for (uint32_t sb = 0u; sb < 8u; ++sb) {
                *reinterpret_cast<uint4*>(&lds_x[x_row_g][x_col])       = xv0;
                *reinterpret_cast<uint4*>(&lds_x[x_row_g + 64u][x_col]) = xv1;
                if constexpr (kHasRawPrefetch) {
                    if (valid_dec_rt) {
                        _Float16 w16[16];
                        Trait::decode_raw_16_f16(raw_w, hdr, sb * 2u + col_half, w16);
                        uint4 tv0{};
                        uint4 tv1{};
                        __builtin_memcpy(&tv0, w16, 16u);
                        __builtin_memcpy(&tv1, w16 + 8u, 16u);
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = tv0;
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = tv1;
                    } else {
                        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = z;
                        *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = z;
                    }
                } else {
                    *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = wv0;
                    *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = wv1;
                }
                lds_barrier();

                // Prefetch NEXT X + raw W (ONLY 2 VGPRs vs 8!) BEFORE all 16 WMMAs:
                // overlaps 100% of global load latency across all 16 WMMAs AND fits <= 120 VGPRs (3 WGs/CU, 0 spills)!
                const uint32_t k_next = ct * kTileCols + (sb + 1u) * 32u;
                if (k_next < k_end_lim) {
                    xv0 = *reinterpret_cast<const uint4*>(x_base0 + k_next);
                    xv1 = *reinterpret_cast<const uint4*>(x_base1 + k_next);
                }
                if constexpr (kHasRawPrefetch) {
                    if (valid_dec_rt && k_next < k_end_lim) {
                        const uint32_t next_sb = (sb + 1u) & 7u;
                        if (next_sb == 0u) {
                            dec_tile_ptr += Trait::kTileBytes;
                            hdr = Trait::load_header(dec_tile_ptr, tile_row);
                        }
                        raw_w = Trait::prefetch_raw_16(dec_tile_ptr, tile_row, next_sb * 2u + col_half);
                    }
                }

                if (wave_has_m0) {
                    const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][0u], 40u, lane);
                    const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][0u], 40u, lane);
                    WmmaFragAB       b  = wmma_load_frag_lds(&lds_w[wave_n * 32u + 0u][0u], 40u, lane);
                    acc_g00 = wmma_f32_16x16x16_f16(a0, b, acc_g00);
                    acc_g10 = wmma_f32_16x16x16_f16(a1, b, acc_g10);
                    b       = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][0u], 40u, lane);
                    acc_g01 = wmma_f32_16x16x16_f16(a0, b, acc_g01);
                    acc_g11 = wmma_f32_16x16x16_f16(a1, b, acc_g11);
                    b       = wmma_load_frag_lds(&lds_w[64u + wave_n * 32u + 0u][0u], 40u, lane);
                    acc_u00 = wmma_f32_16x16x16_f16(a0, b, acc_u00);
                    acc_u10 = wmma_f32_16x16x16_f16(a1, b, acc_u10);
                    b       = wmma_load_frag_lds(&lds_w[64u + wave_n * 32u + 16u][0u], 40u, lane);
                    acc_u01 = wmma_f32_16x16x16_f16(a0, b, acc_u01);
                    acc_u11 = wmma_f32_16x16x16_f16(a1, b, acc_u11);
                }

                if constexpr (!kHasRawPrefetch) {
                    if (valid_dec_rt && k_next < k_end_lim) {
                        const uint32_t next_sb = (sb + 1u) & 7u;
                        if (next_sb == 0u) {
                            dec_tile_ptr += Trait::kTileBytes;
                            hdr = Trait::load_header(dec_tile_ptr, tile_row);
                        }
                        _Float16 w16[16];
                        Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, next_sb * 2u + col_half, w16);
                        __builtin_memcpy(&wv0, w16, 16u);
                        __builtin_memcpy(&wv1, w16 + 8u, 16u);
                    }
                }

                if (wave_has_m0) {
                    const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][16u], 40u, lane);
                    const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][16u], 40u, lane);
                    WmmaFragAB       b  = wmma_load_frag_lds(&lds_w[wave_n * 32u + 0u][16u], 40u, lane);
                    acc_g00 = wmma_f32_16x16x16_f16(a0, b, acc_g00);
                    acc_g10 = wmma_f32_16x16x16_f16(a1, b, acc_g10);
                    b       = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][16u], 40u, lane);
                    acc_g01 = wmma_f32_16x16x16_f16(a0, b, acc_g01);
                    acc_g11 = wmma_f32_16x16x16_f16(a1, b, acc_g11);
                    b       = wmma_load_frag_lds(&lds_w[64u + wave_n * 32u + 0u][16u], 40u, lane);
                    acc_u00 = wmma_f32_16x16x16_f16(a0, b, acc_u00);
                    acc_u10 = wmma_f32_16x16x16_f16(a1, b, acc_u10);
                    b       = wmma_load_frag_lds(&lds_w[64u + wave_n * 32u + 16u][16u], 40u, lane);
                    acc_u01 = wmma_f32_16x16x16_f16(a0, b, acc_u01);
                    acc_u11 = wmma_f32_16x16x16_f16(a1, b, acc_u11);
                }
                lds_barrier();
            }
        }
    } else if constexpr (!kFastK256Only) {
        for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
            const uint8_t* dec_tile_ptr =
                valid_dec_rt
                    ? (my_w_data + (static_cast<size_t>(dec_rt) * n_col_tiles + ct) * Trait::kTileBytes)
                    : nullptr;
            typename Trait::TileHeader hdr{};
            if (valid_dec_rt) {
                hdr = Trait::load_header(dec_tile_ptr, tile_row);
            }

            #pragma unroll 1
            for (uint32_t sb = 0u; sb < 8u; ++sb) {
                const uint32_t k_base = ct * kTileCols + sb * 32u;
                const uint32_t gk     = k_base + x_col;
                if (full_m && k_base + 32u <= K) {
                    const _Float16* base_p = x_f16 + static_cast<size_t>(t_base + x_row_g) * K + gk;
                    const uint4     v0     = *reinterpret_cast<const uint4*>(base_p);
                    const uint4     v1     = *reinterpret_cast<const uint4*>(base_p + static_cast<size_t>(64u) * K);
                    *reinterpret_cast<uint4*>(&lds_x[x_row_g][x_col])       = v0;
                    *reinterpret_cast<uint4*>(&lds_x[x_row_g + 64u][x_col]) = v1;
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    #pragma unroll
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t tx = x_row_g + p * 64u;
                        const uint32_t gt = t_base + tx;
                        if (gt < T && gk + 8u <= K && ((K & 7u) == 0u)) {
                            *reinterpret_cast<uint4*>(&lds_x[tx][x_col]) =
                                *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(gt) * K + gk);
                        } else {
                            *reinterpret_cast<uint4*>(&lds_x[tx][x_col]) = z;
                            if (gt < T && gk < K) {
                                const uint32_t lim = (K - gk < 8u) ? (K - gk) : 8u;
                                const _Float16* src = x_f16 + static_cast<size_t>(gt) * K + gk;
                                for (uint32_t i = 0; i < lim; ++i) {
                                    lds_x[tx][x_col + i] = src[i];
                                }
                            }
                        }
                    }
                }

                if (valid_dec_rt) {
                    _Float16 w16[16];
                    Trait::decode_16_f16(dec_tile_ptr, hdr, tile_row, sb * 2u + col_half, w16);
                    uint4 v0{};
                    uint4 v1{};
                    __builtin_memcpy(&v0, w16, 16u);
                    __builtin_memcpy(&v1, w16 + 8u, 16u);
                    *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = v0;
                    *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = v1;
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col])      = z;
                    *reinterpret_cast<uint4*>(&lds_w[lds_w_row][lds_w_col + 8u]) = z;
                }
                lds_barrier();

                const bool wave_has_m0 = (t_base + wave_m * 32u < T);
                const bool wave_has_m1 = (t_base + wave_m * 32u + 16u < T);
                if (wave_has_m0) {
                    if (wave_has_m1) {
                        #pragma unroll
                        for (uint32_t ks = 0u; ks < 2u; ++ks) {
                            const uint32_t   k_off = ks * 16u;
                            const WmmaFragAB a0    = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 40u, lane);
                            const WmmaFragAB a1    = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][k_off], 40u, lane);
                            WmmaFragAB       b     = wmma_load_frag_lds(&lds_w[wave_n * 32u + 0u][k_off], 40u, lane);
                            acc_g00 = wmma_f32_16x16x16_f16(a0, b, acc_g00);
                            acc_g10 = wmma_f32_16x16x16_f16(a1, b, acc_g10);
                            b = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 40u, lane);
                            acc_g01 = wmma_f32_16x16x16_f16(a0, b, acc_g01);
                            acc_g11 = wmma_f32_16x16x16_f16(a1, b, acc_g11);
                            b = wmma_load_frag_lds(&lds_w[64u + wave_n * 32u + 0u][k_off], 40u, lane);
                            acc_u00 = wmma_f32_16x16x16_f16(a0, b, acc_u00);
                            acc_u10 = wmma_f32_16x16x16_f16(a1, b, acc_u10);
                            b = wmma_load_frag_lds(&lds_w[64u + wave_n * 32u + 16u][k_off], 40u, lane);
                            acc_u01 = wmma_f32_16x16x16_f16(a0, b, acc_u01);
                            acc_u11 = wmma_f32_16x16x16_f16(a1, b, acc_u11);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t ks = 0u; ks < 2u; ++ks) {
                            const uint32_t   k_off = ks * 16u;
                            const WmmaFragAB a0    = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 40u, lane);
                            WmmaFragAB       b     = wmma_load_frag_lds(&lds_w[wave_n * 32u + 0u][k_off], 40u, lane);
                            acc_g00 = wmma_f32_16x16x16_f16(a0, b, acc_g00);
                            b = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 40u, lane);
                            acc_g01 = wmma_f32_16x16x16_f16(a0, b, acc_g01);
                            b = wmma_load_frag_lds(&lds_w[64u + wave_n * 32u + 0u][k_off], 40u, lane);
                            acc_u00 = wmma_f32_16x16x16_f16(a0, b, acc_u00);
                            b = wmma_load_frag_lds(&lds_w[64u + wave_n * 32u + 16u][k_off], 40u, lane);
                            acc_u01 = wmma_f32_16x16x16_f16(a0, b, acc_u01);
                        }
                    }
                }
                lds_barrier();
            }
        }
    }

    const uint32_t col  = wmma_out_col(lane);
    const uint32_t row0 = r_base + wave_n * 32u + col;
    const uint32_t row1 = row0 + 16u;
    const uint32_t t0_b = t_base + wave_m * 32u;
    const uint32_t t1_b = t0_b + 16u;

    #pragma unroll 1
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t rm  = wmma_out_row(lane, i);
        const uint32_t gt0 = t0_b + rm;
        const uint32_t gt1 = t1_b + rm;
        if (gt0 < T) {
            const size_t base0 = static_cast<size_t>(gt0) * N;
            if (row0 < N) y_out[base0 + row0] = f32_to_u16_f16(silu_f32(acc_g00[i]) * acc_u00[i]);
            if (row1 < N) y_out[base0 + row1] = f32_to_u16_f16(silu_f32(acc_g01[i]) * acc_u01[i]);
        }
        if (gt1 < T) {
            const size_t base1 = static_cast<size_t>(gt1) * N;
            if (row0 < N) y_out[base1 + row0] = f32_to_u16_f16(silu_f32(acc_g10[i]) * acc_u10[i]);
            if (row1 < N) y_out[base1 + row1] = f32_to_u16_f16(silu_f32(acc_g11[i]) * acc_u11[i]);
        }
    }
}

template <typename Trait>
__launch_bounds__(256)
__global__ void k_swiglu_prefill_wmma_128x64(
    const uint8_t* __restrict__ wg_data,
    const uint8_t* __restrict__ wu_data,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles) {
    __shared__ _Float16 lds_x[128][40];
    __shared__ _Float16 lds_w[128][40];
    run_swiglu_prefill_wmma_128x64_body<Trait>(
        wg_data, wu_data, x_f16, y_out, N, K, T, n_row_tiles, n_col_tiles, lds_x, lds_w);
}

template <typename Trait>
#if defined(__GFX12__)
__attribute__((amdgpu_waves_per_eu(12)))
#endif
__launch_bounds__(256)
__global__ void k_swiglu_prefill_wmma_128x64_hiocc(
    const uint8_t* __restrict__ wg_data,
    const uint8_t* __restrict__ wu_data,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles) {
    __shared__ _Float16 lds_x[128][40];
    __shared__ _Float16 lds_w[128][40];
    run_swiglu_prefill_wmma_128x64_body<Trait, true>(
        wg_data, wu_data, x_f16, y_out, N, K, T, n_row_tiles, n_col_tiles, lds_x, lds_w);
}

// ---------------------------------------------------------------------------
// Global Kernels — Single GEMM
// ---------------------------------------------------------------------------
template <typename Trait, typename OutT>
__launch_bounds__(128)
__global__ void k_gemm_decode_t1(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    float* __restrict__ partials,
    uint32_t N,
    uint32_t K,
    uint32_t n_col_tiles,
    uint32_t split_k,
    bool accumulate,
    bool silu_gate_mul = false) {
    union DecodeT1Shared {
        float red[4][32];
        alignas(16) uint32_t lut[TraitLdsLutWords<Trait>::value];
    };
    __shared__ DecodeT1Shared smem;
    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (HasLdsLut<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, 128u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }
    run_gemm_decode_t1_body<Trait, OutT>(
        w_data, x_f16, y_out, partials, N, K, n_col_tiles,
        blockIdx.x, blockIdx.y, split_k, accumulate, smem.red, silu_gate_mul,
        nullptr, nullptr, nullptr, nullptr, 0u, false, lds_lut_ptr);
}

template <typename Trait, typename OutT, bool kAlignedK = false, uint32_t kWaves = 4u, bool kUseNT = false, bool kPrefetchSB = false>
__launch_bounds__(kWaves * 32u)
__global__ void k_gemm_decode_wmma(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    float* __restrict__ partials,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t split_k,
    bool accumulate,
    bool silu_gate_mul = false) {
    constexpr bool     kCompactRedLds = (kWaves == 8u);
    constexpr uint32_t kRedSlots      = kCompactRedLds ? 4u : kWaves;
    union DecodeShared {
        float red[kRedSlots][16][32];
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
    };
    __shared__ DecodeShared smem;
    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, kWaves * 32u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }
    run_gemm_decode_wmma_body<Trait, OutT, kAlignedK, kWaves, kUseNT, kPrefetchSB, false, kCompactRedLds>(
        w_data, x_f16, y_out, partials, N, K, T, n_col_tiles,
        blockIdx.x, blockIdx.y, split_k, accumulate, smem.red, silu_gate_mul,
        nullptr, nullptr, nullptr, nullptr, 0u, false, lds_lut_ptr);
}

template <typename Trait, typename OutT, bool kUseNT = true>
__launch_bounds__(256)
__global__ void k_gemm_decode_wmma_8w_subblk(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    bool accumulate,
    bool silu_gate_mul = false) {
    union DecodeShared {
        float red[8][16][32];
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
    };
    __shared__ DecodeShared smem;
    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, 256u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }
    run_gemm_decode_wmma_8w_subblk_body<Trait, OutT, true, kUseNT>(
        w_data, x_f16, y_out, N, K, T, n_col_tiles, blockIdx.x,
        smem.red, lds_lut_ptr, accumulate, silu_gate_mul);
}

template <typename Trait>
__launch_bounds__(128)
__global__ void k_gemm_decode_t1_peer_f16(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    float* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t n_col_tiles,
    uint16_t* __restrict__ peer_dst_f16,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id,
    bool local_also_f16) {
    union DecodeT1Shared {
        float red[4][32];
        alignas(16) uint32_t lut[TraitLdsLutWords<Trait>::value];
    };
    __shared__ DecodeT1Shared smem;
    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (HasLdsLut<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, 128u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }
    run_gemm_decode_t1_body<Trait, float, true>(
        w_data, x_f16, y_out, nullptr, N, K, n_col_tiles,
        blockIdx.x, 0u, 1u, false, smem.red, false,
        peer_dst_f16, local_done_counter, peer_signal_dev, step_params_dev, phase_id, local_also_f16, lds_lut_ptr);
}

template <typename Trait, bool kAlignedK = false, uint32_t kWaves = 4u, bool kUseNT = false, bool kPrefetchSB = false>
__launch_bounds__(kWaves * 32u)
__global__ void k_gemm_decode_wmma_peer_f16(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    float* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint16_t* __restrict__ peer_dst_f16,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id,
    bool local_also_f16) {
    constexpr bool     kCompactRedLds = (kWaves == 8u);
    constexpr uint32_t kRedSlots      = kCompactRedLds ? 4u : kWaves;
    union DecodeShared {
        float red[kRedSlots][16][32];
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
    };
    __shared__ DecodeShared smem;
    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, kWaves * 32u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }
    run_gemm_decode_wmma_body<Trait, float, kAlignedK, kWaves, kUseNT, kPrefetchSB, true, kCompactRedLds>(
        w_data, x_f16, y_out, nullptr, N, K, T, n_col_tiles,
        blockIdx.x, 0u, 1u, false, smem.red, false,
        peer_dst_f16, local_done_counter, peer_signal_dev, step_params_dev, phase_id, local_also_f16, lds_lut_ptr);
}

template <typename Trait, typename OutT>
__launch_bounds__(128)
__global__ void k_gemm_prefill_wmma(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    bool accumulate,
    bool silu_gate_mul = false) {
    __shared__ _Float16 lds_x[64][40];
    __shared__ _Float16 lds_w[64][40];
    run_gemm_prefill_wmma_body<Trait, OutT>(
        w_data, x_f16, y_out, N, K, T, n_row_tiles, n_col_tiles,
        blockIdx.x, blockIdx.y, accumulate, lds_x, lds_w, silu_gate_mul);
}

// Fused T in [17..64] Prefill GEMM (BM=64, BN=64) + coalesced 128-bit BAR1 FP16 peer push + atomic signal (0 extra LDS!).
template <typename Trait>
__launch_bounds__(128)
__global__ void k_gemm_prefill_wmma_peer_f16(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    float* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint16_t* __restrict__ peer_dst_f16,
    uint32_t* __restrict__ local_done_counter,
    uint64_t* __restrict__ peer_signal_dev,
    const runtime::StepParams* __restrict__ step_params_dev,
    uint32_t phase_id,
    bool local_also_f16) {
    union SharedUnion {
        struct {
            _Float16 x[64][40];
            _Float16 w[64][40];
        } gemm;
        alignas(16) uint16_t f16[64][64];
    };
    __shared__ SharedUnion smem;
    run_gemm_prefill_wmma_body<Trait, float, true>(
        w_data, x_f16, y_out, N, K, T, n_row_tiles, n_col_tiles,
        blockIdx.x, blockIdx.y, false, smem.gemm.x, smem.gemm.w, false,
        smem.f16, peer_dst_f16, local_done_counter, peer_signal_dev, step_params_dev, phase_id, local_also_f16);
}

// ---------------------------------------------------------------------------
// Global Kernels — Homogeneous Single-Launch Fused SwiGLU
// ---------------------------------------------------------------------------
template <typename Trait>
__launch_bounds__(128)
__global__ void k_swiglu_decode_t1(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    float* __restrict__ partials_gate,
    float* __restrict__ partials_up,
    uint32_t N,
    uint32_t K,
    uint32_t n_col_tiles,
    uint32_t split_k) {
    union SwigluT1Shared {
        struct {
            float g[4][32];
            float u[4][32];
        } red;
        alignas(16) uint32_t lut[TraitLdsLutWords<Trait>::value];
    };
    __shared__ SwigluT1Shared smem;
    if constexpr (HasLdsLut<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, 128u);
        lds_barrier();
    }

    const uint32_t wave_id   = threadIdx.x >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_tile  = blockIdx.x;
    const uint32_t split_idx = blockIdx.y;

    const uint32_t kt_begin = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end   = ((split_idx + 1u) * n_col_tiles) / split_k;

    const size_t rt_off = static_cast<size_t>(row_tile) * n_col_tiles * Trait::kTileBytes;
    const uint8_t* gate_base = w_gate + rt_off;
    const uint8_t* up_base   = w_up + rt_off;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    #pragma unroll 1
    for (uint32_t kt = kt_begin + wave_id; kt < kt_end; kt += 4u) {
        const size_t t_off = static_cast<size_t>(kt) * Trait::kTileBytes;
        const uint32_t k0  = kt * kTileCols;
        if constexpr (requires(const uint8_t* p, uint32_t l, const _Float16* x, uint32_t k, uint32_t kb, const uint32_t* lut) {
                          Trait::dot_tile_t1_lds(p, l, x, k, kb, lut);
                      }) {
            acc_g += Trait::dot_tile_t1_lds(gate_base + t_off, lane, x_f16, K, k0, smem.lut);
            acc_u += Trait::dot_tile_t1_lds(up_base + t_off, lane, x_f16, K, k0, smem.lut);
        } else {
            acc_g += Trait::dot_tile_t1(gate_base + t_off, lane, x_f16, K, k0);
            acc_u += Trait::dot_tile_t1(up_base + t_off, lane, x_f16, K, k0);
        }
    }

    if constexpr (HasLdsLut<Trait>) {
        lds_barrier();
    }
    smem.red.g[wave_id][lane] = acc_g;
    smem.red.u[wave_id][lane] = acc_u;
    __syncthreads();

    if (wave_id == 0u) {
        const float sum_g = (smem.red.g[0][lane] + smem.red.g[1][lane]) + (smem.red.g[2][lane] + smem.red.g[3][lane]);
        const float sum_u = (smem.red.u[0][lane] + smem.red.u[1][lane]) + (smem.red.u[2][lane] + smem.red.u[3][lane]);
        const uint32_t row = row_tile * kTileRows + lane;
        if (row < N) {
            if (split_k > 1u) {
                const size_t idx = static_cast<size_t>(split_idx) * N + row;
                partials_gate[idx] = sum_g;
                partials_up[idx]   = sum_u;
            } else {
                y_f16[row] = f32_to_u16_f16(silu_f32(sum_g) * sum_u);
            }
        }
    }
}

// Wave-split fused SwiGLU decode WMMA:
//   - Waves 0..1 compute W_gate (kt += 2), Waves 2..3 compute W_up (kt += 2)
//   - Software-prefetches next subblock 128-bit RawChunk32 + next tile RawHeader BEFORE WMMA!
//   - #pragma unroll 1 on sb keeps code < 500 asm lines (100% L0 I-cache hit!)
template <typename Trait, bool kAlignedK = false, uint32_t kWavesHalf = 2u>
__launch_bounds__(kWavesHalf * 64u)
__global__ void k_swiglu_decode_wmma(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    float* __restrict__ partials_gate,
    float* __restrict__ partials_up,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    uint32_t split_k) {
    static_assert(kWavesHalf >= 2u && kWavesHalf <= 4u, "k_swiglu_decode_wmma supports kWavesHalf in [2..4]");
    constexpr uint32_t kTotWaves = kWavesHalf * 2u;
    union SwigluDecodeShared {
        float red[kTotWaves][16][32]; // slots 0..kWavesHalf-1 = gate, kWavesHalf..2*kWavesHalf-1 = up
        alignas(16) uint32_t lut[TraitSwigluLdsLutWords<Trait>::value];
    };
    __shared__ SwigluDecodeShared smem;
    if constexpr (kUseLdsLutSwiglu<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, kTotWaves * 32u);
        lds_barrier();
    }

    const uint32_t wave_id   = threadIdx.x >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_tile  = blockIdx.x;
    const uint32_t split_idx = blockIdx.y;

    const bool     is_up     = (wave_id >= kWavesHalf);
    const uint32_t sub_w     = is_up ? (wave_id - kWavesHalf) : wave_id;
    const uint32_t kt_begin  = (split_idx * n_col_tiles) / split_k;
    const uint32_t kt_end    = ((split_idx + 1u) * n_col_tiles) / split_k;

    const size_t   rt_off    = static_cast<size_t>(row_tile) * n_col_tiles * Trait::kTileBytes;
    const uint8_t* w_base    = (is_up ? w_up : w_gate) + rt_off;
    const uint32_t  t_lane    = lane & 15u;
    const uint32_t  t_clamped = (t_lane < T) ? t_lane : 0u;
    const _Float16* x_row     = x_f16 + static_cast<size_t>(t_clamped) * K;
    const bool      fast_k16  = ((K & 15u) == 0u);

    Float8 acc_top = wmma_zero_acc();
    Float8 acc_bot = wmma_zero_acc();

    const uint32_t full_k_tiles = K >> 8u;
    const uint32_t safe_end     = (kt_end < full_k_tiles) ? kt_end : full_k_tiles;
    const uint32_t n_safe_kt    = (safe_end > kt_begin) ? (safe_end - kt_begin) : 0u;
    const uint32_t full_kt_end  =
        (kWavesHalf > 2u) ? (kt_begin + (n_safe_kt - (n_safe_kt % kWavesHalf))) : kt_end;

    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (kUseLdsLutSwiglu<Trait>) {
        lds_lut_ptr = smem.lut;
    }

    #pragma unroll 1
    for (uint32_t kt = kt_begin + sub_w; kt < full_kt_end; kt += kWavesHalf) {
        const uint32_t k_tile = kt * kTileCols;
        if constexpr (kWavesHalf <= 2u) {
            if (k_tile >= K) {
                break;
            }
        }
        const uint32_t sb_lim =
            (kWavesHalf <= 2u && (k_tile + kTileCols > K)) ? ((K - k_tile + 31u) >> 5u) : 8u;
        const uint8_t* tile_ptr = w_base + static_cast<size_t>(kt) * Trait::kTileBytes;
        typename Trait::TileHeader hdr;
        if constexpr (HasNonTemporalDecode<Trait>) {
            hdr = Trait::load_header_nt(tile_ptr, lane);
        } else {
            hdr = Trait::load_header(tile_ptr, lane);
        }
        #pragma unroll 1
        for (uint32_t sb = 0u; sb < sb_lim; ++sb) {
            const uint32_t k_sb = k_tile + sb * 32u;
            typename Trait::Chunk32 c;
            if constexpr (HasNonTemporalDecode<Trait>) {
                c = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb);
            } else {
                c = Trait::load_chunk32(tile_ptr, hdr, lane, sb);
            }
            wmma_accum_chunk32_decode<Trait, kAlignedK, kUseLdsLutSwiglu<Trait>>(
                c, x_row, K, k_sb, fast_k16, lane, lds_lut_ptr, acc_top, acc_bot);
        }
    }
    if constexpr (kWavesHalf > 2u) {
        const uint32_t max_valid_sb = (K + 31u) >> 5u;
        const uint32_t end_sb       = (kt_end * 8u < max_valid_sb) ? (kt_end * 8u) : max_valid_sb;
        const uint32_t full_sb_end  = full_kt_end * 8u;
        const uint32_t total_rem_sb = (end_sb > full_sb_end) ? (end_sb - full_sb_end) : 0u;
        if (total_rem_sb > 0u) {
            const uint32_t rsb_begin    = (sub_w * total_rem_sb) / kWavesHalf;
            const uint32_t rsb_end      = ((sub_w + 1u) * total_rem_sb) / kWavesHalf;
            uint32_t       cur_kt       = ~0u;
            const uint8_t* tile_ptr     = nullptr;
            typename Trait::TileHeader hdr{};
            #pragma unroll 1
            for (uint32_t rsb = rsb_begin; rsb < rsb_end; ++rsb) {
                const uint32_t kt   = full_kt_end + (rsb >> 3u);
                const uint32_t sb   = rsb & 7u;
                const uint32_t k_sb = kt * kTileCols + sb * 32u;
                if (kt != cur_kt) {
                    cur_kt   = kt;
                    tile_ptr = w_base + static_cast<size_t>(kt) * Trait::kTileBytes;
                    if constexpr (HasNonTemporalDecode<Trait>) {
                        hdr = Trait::load_header_nt(tile_ptr, lane);
                    } else {
                        hdr = Trait::load_header(tile_ptr, lane);
                    }
                }
                typename Trait::Chunk32 c;
                if constexpr (HasNonTemporalDecode<Trait>) {
                    c = Trait::load_chunk32_nt(tile_ptr, hdr, lane, sb);
                } else {
                    c = Trait::load_chunk32(tile_ptr, hdr, lane, sb);
                }
                wmma_accum_chunk32_decode<Trait, kAlignedK, kUseLdsLutSwiglu<Trait>>(
                    c, x_row, K, k_sb, fast_k16, lane, lds_lut_ptr, acc_top, acc_bot);
            }
        }
    }

    if constexpr (kUseLdsLutSwiglu<Trait>) {
        lds_barrier();
    }
    const uint32_t col = wmma_out_col(lane);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t t = wmma_out_row(lane, i);
        smem.red[wave_id][t][col]       = acc_top[i];
        smem.red[wave_id][t][col + 16u] = acc_bot[i];
    }
    lds_barrier();

    // All kTotWaves cooperate on contiguous 32-row coalesced stores with compact hardware SiLU!
    const uint32_t row = row_tile * kTileRows + lane;
    if (row < N) {
        for (uint32_t t = wave_id; t < T; t += kTotWaves) {
            float vg = 0.0f;
            float vu = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < kWavesHalf; ++w) {
                vg += smem.red[w][t][lane];
                vu += smem.red[kWavesHalf + w][t][lane];
            }
            if (split_k > 1u) {
                const size_t idx = (static_cast<size_t>(split_idx) * T + t) * N + row;
                partials_gate[idx] = vg;
                partials_up[idx]   = vu;
            } else {
                y_f16[static_cast<size_t>(t) * N + row] = f32_to_u16_f16(silu_fast_f32(vg) * vu);
            }
        }
    }
}

// RDNA 4 (gfx12) Shared-X Register-Direct Wave32 WMMA SwiGLU decode kernel (4 waves = 128 threads, 16 KiB LDS):
//   - Each wave loads `a_frag` (X) ONCE and computes BOTH W_gate and W_up tiles concurrently
//     (2x memory-level parallelism on GDDR6 + 2x fewer X loads + 1 shared LDS LUT load!).
//   - 16 KiB LDS keeps gfx12 occupancy at 4 WGs/CU (128-VGPR ILP budget -> 614 GB/s cold on RX 9070 XT!).
template <typename Trait, uint32_t kWaves = 4u>
__launch_bounds__(kWaves * 32u)
__global__ void k_swiglu_decode_wmma_shared_x(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles) {
    static_assert(kWaves >= 2u && kWaves <= 4u, "k_swiglu_decode_wmma_shared_x supports kWaves in [2..4]");
    union SharedXDecodeLds {
        struct {
            float g[kWaves][16][32];
            float u[kWaves][16][32];
        } red;
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
    };
    __shared__ SharedXDecodeLds smem;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, kWaves * 32u);
        lds_barrier();
    }

    const uint32_t wave_id   = threadIdx.x >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row_tile  = blockIdx.x;
    const size_t   rt_off    = static_cast<size_t>(row_tile) * n_col_tiles * Trait::kTileBytes;
    const uint8_t* wg_base   = w_gate + rt_off;
    const uint8_t* wu_base   = w_up   + rt_off;
    const uint32_t t_lane    = lane & 15u;
    const uint32_t t_clamped = (t_lane < T) ? t_lane : 0u;
    const _Float16* x_row    = x_f16 + static_cast<size_t>(t_clamped) * K;

    Float8 g_top = wmma_zero_acc();
    Float8 g_bot = wmma_zero_acc();
    Float8 u_top = wmma_zero_acc();
    Float8 u_bot = wmma_zero_acc();

    const uint32_t rem_kt      = n_col_tiles % kWaves;
    const uint32_t full_kt_end = n_col_tiles - rem_kt;

    #pragma unroll 1
    for (uint32_t kt = wave_id; kt < full_kt_end; kt += kWaves) {
        const uint8_t* gp = wg_base + static_cast<size_t>(kt) * Trait::kTileBytes;
        const uint8_t* up = wu_base + static_cast<size_t>(kt) * Trait::kTileBytes;
        typename Trait::TileHeader hg;
        typename Trait::TileHeader hu;
        if constexpr (HasNonTemporalDecode<Trait>) {
            hg = Trait::load_header_nt(gp, lane);
            hu = Trait::load_header_nt(up, lane);
        } else {
            hg = Trait::load_header(gp, lane);
            hu = Trait::load_header(up, lane);
        }
        const uint32_t k_tile = kt * kTileCols;

        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            typename Trait::Chunk32 cg;
            typename Trait::Chunk32 cu;
            if constexpr (HasNonTemporalDecode<Trait>) {
                cg = Trait::load_chunk32_nt(gp, hg, lane, sb);
                cu = Trait::load_chunk32_nt(up, hu, lane, sb);
            } else {
                cg = Trait::load_chunk32(gp, hg, lane, sb);
                cu = Trait::load_chunk32(up, hu, lane, sb);
            }
            const uint32_t k_sb = k_tile + sb * 32u;
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const WmmaFragAB a_frag = wmma_load_a_row_aligned(x_row, k_sb + h * 16u, lane);
                _Float16 w16[16];
                WmmaFragAB b_top{};
                WmmaFragAB b_bot{};

                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(cg, h, smem.lut, w16);
                } else {
                    Trait::decode_half16_f16(cg, h, w16);
                }
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                g_top = wmma_f32_16x16x16_f16(a_frag, b_top, g_top);
                g_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, g_bot);

                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(cu, h, smem.lut, w16);
                } else {
                    Trait::decode_half16_f16(cu, h, w16);
                }
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                u_top = wmma_f32_16x16x16_f16(a_frag, b_top, u_top);
                u_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, u_bot);
            }
        }
    }
    if (rem_kt > 0u) {
        const uint32_t total_rem_sb = rem_kt * 8u;
        const uint32_t rsb_begin    = (wave_id * total_rem_sb) / kWaves;
        const uint32_t rsb_end      = ((wave_id + 1u) * total_rem_sb) / kWaves;
        uint32_t       cur_kt       = ~0u;
        const uint8_t* gp           = nullptr;
        const uint8_t* up           = nullptr;
        typename Trait::TileHeader hg{};
        typename Trait::TileHeader hu{};
        #pragma unroll 1
        for (uint32_t rsb = rsb_begin; rsb < rsb_end; ++rsb) {
            const uint32_t kt = full_kt_end + (rsb >> 3u);
            const uint32_t sb = rsb & 7u;
            if (kt != cur_kt) {
                cur_kt = kt;
                gp     = wg_base + static_cast<size_t>(kt) * Trait::kTileBytes;
                up     = wu_base + static_cast<size_t>(kt) * Trait::kTileBytes;
                if constexpr (HasNonTemporalDecode<Trait>) {
                    hg = Trait::load_header_nt(gp, lane);
                    hu = Trait::load_header_nt(up, lane);
                } else {
                    hg = Trait::load_header(gp, lane);
                    hu = Trait::load_header(up, lane);
                }
            }
            typename Trait::Chunk32 cg;
            typename Trait::Chunk32 cu;
            if constexpr (HasNonTemporalDecode<Trait>) {
                cg = Trait::load_chunk32_nt(gp, hg, lane, sb);
                cu = Trait::load_chunk32_nt(up, hu, lane, sb);
            } else {
                cg = Trait::load_chunk32(gp, hg, lane, sb);
                cu = Trait::load_chunk32(up, hu, lane, sb);
            }
            const uint32_t k_sb = kt * kTileCols + sb * 32u;
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const WmmaFragAB a_frag = wmma_load_a_row_aligned(x_row, k_sb + h * 16u, lane);
                _Float16 w16[16];
                WmmaFragAB b_top{};
                WmmaFragAB b_bot{};

                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(cg, h, smem.lut, w16);
                } else {
                    Trait::decode_half16_f16(cg, h, w16);
                }
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                g_top = wmma_f32_16x16x16_f16(a_frag, b_top, g_top);
                g_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, g_bot);

                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(cu, h, smem.lut, w16);
                } else {
                    Trait::decode_half16_f16(cu, h, w16);
                }
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                u_top = wmma_f32_16x16x16_f16(a_frag, b_top, u_top);
                u_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, u_bot);
            }
        }
    }

    if constexpr (kUseLdsLutDecode<Trait>) {
        lds_barrier();
    }
    const uint32_t col = wmma_out_col(lane);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t t = wmma_out_row(lane, i);
        smem.red.g[wave_id][t][col]       = g_top[i];
        smem.red.g[wave_id][t][col + 16u] = g_bot[i];
        smem.red.u[wave_id][t][col]       = u_top[i];
        smem.red.u[wave_id][t][col + 16u] = u_bot[i];
    }
    lds_barrier();

    const uint32_t row = row_tile * kTileRows + lane;
    if (row < N) {
        for (uint32_t t = wave_id; t < T; t += kWaves) {
            float vg = 0.0f;
            float vu = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < kWaves; ++w) {
                vg += smem.red.g[w][t][lane];
                vu += smem.red.u[w][t][lane];
            }
            y_f16[static_cast<size_t>(t) * N + row] = f32_to_u16_f16(silu_fast_f32(vg) * vu);
        }
    }
}

// Dual-row-tile (64 rows/WG) shared-X + shared-LDS-LUT decode kernel with subblock-balanced remainder
// K-tiles and sequential 8 KiB LDS reduction! At kWaves=4 (128t, 8 KiB LDS -> 5-6 WGs/CU = 320-384
// WGs/wave on gfx12), all 312 WGs of mixed-quant SwiGLU (N=19968) fit in ONE single wave at 20-24
// waves/CU (zero wave-2 tail!), halve X & LDS-LUT loads, and hit 0% K-tile imbalance!
template <typename Trait, typename OutT, uint32_t kWaves = 4u>
__launch_bounds__(kWaves * 32u)
__global__ void k_gemm_decode_wmma_2rt(
    const uint8_t* __restrict__ w_data,
    const _Float16* __restrict__ x_f16,
    OutT* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_col_tiles,
    bool accumulate,
    bool silu_gate_mul) {
    static_assert(kWaves >= 2u && kWaves <= 4u, "k_gemm_decode_wmma_2rt supports kWaves in [2..4]");
    union DualRtDecodeLds {
        float red[kWaves][16][32]; // 8 KiB at kWaves=4 (sequentially reused for rt0 then rt1)
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX12__)
        // 12 KiB cap sets gfx12 max occupancy to 5 WGs/CU (320 WGs/wave >= 312 WGs, 0% wave-2 tail)
        // while keeping LLVM's VGPR scheduling target at 152 VGPRs (10 waves/SIMD) for full ILP!
        // On gfx11 (42 WGPs, 64 KiB LDS/WGP), stay at 8 KiB so 312 WGs fit with zero 210+102 wave-2 tail!
        uint32_t occ_cap_12k[3072];
#endif
    };
    __shared__ DualRtDecodeLds smem;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, kWaves * 32u);
        lds_barrier();
    }

    const uint32_t wave_id   = threadIdx.x >> 5u;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t rt0       = blockIdx.x * 2u;
    const uint32_t rt1       = rt0 + 1u;
    const size_t   rt_stride = static_cast<size_t>(n_col_tiles) * Trait::kTileBytes;
    const uint8_t* w0_base   = w_data + static_cast<size_t>(rt0) * rt_stride;
    const uint8_t* w1_base   = w0_base + rt_stride;
    const uint32_t t_lane    = lane & 15u;
    const uint32_t t_clamped = (t_lane < T) ? t_lane : 0u;
    const _Float16* x_row    = x_f16 + static_cast<size_t>(t_clamped) * K;

    Float8 r0_top = wmma_zero_acc();
    Float8 r0_bot = wmma_zero_acc();
    Float8 r1_top = wmma_zero_acc();
    Float8 r1_bot = wmma_zero_acc();

    const uint32_t rem_kt      = n_col_tiles % kWaves;
    const uint32_t full_kt_end = n_col_tiles - rem_kt;

    #pragma unroll 1
    for (uint32_t kt = wave_id; kt < full_kt_end; kt += kWaves) {
        const uint8_t* p0 = w0_base + static_cast<size_t>(kt) * Trait::kTileBytes;
        const uint8_t* p1 = w1_base + static_cast<size_t>(kt) * Trait::kTileBytes;
        typename Trait::TileHeader h0;
        typename Trait::TileHeader h1;
        if constexpr (HasNonTemporalDecode<Trait>) {
            h0 = Trait::load_header_nt(p0, lane);
            h1 = Trait::load_header_nt(p1, lane);
        } else {
            h0 = Trait::load_header(p0, lane);
            h1 = Trait::load_header(p1, lane);
        }
        const uint32_t k_tile = kt * kTileCols;

        #pragma unroll 1
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
            typename Trait::Chunk32 c0;
            typename Trait::Chunk32 c1;
            if constexpr (HasNonTemporalDecode<Trait>) {
                c0 = Trait::load_chunk32_nt(p0, h0, lane, sb);
                c1 = Trait::load_chunk32_nt(p1, h1, lane, sb);
            } else {
                c0 = Trait::load_chunk32(p0, h0, lane, sb);
                c1 = Trait::load_chunk32(p1, h1, lane, sb);
            }
            const uint32_t k_sb = k_tile + sb * 32u;
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const WmmaFragAB a_frag = wmma_load_a_row_aligned(x_row, k_sb + h * 16u, lane);
                _Float16 w16[16];
                WmmaFragAB b_top{};
                WmmaFragAB b_bot{};

                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(c0, h, smem.lut, w16);
                } else {
                    Trait::decode_half16_f16(c0, h, w16);
                }
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                r0_top = wmma_f32_16x16x16_f16(a_frag, b_top, r0_top);
                r0_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, r0_bot);

                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(c1, h, smem.lut, w16);
                } else {
                    Trait::decode_half16_f16(c1, h, w16);
                }
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                r1_top = wmma_f32_16x16x16_f16(a_frag, b_top, r1_top);
                r1_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, r1_bot);
            }
        }
    }
    if (rem_kt > 0u) {
        const uint32_t total_rem_sb = rem_kt * 8u;
        const uint32_t rsb_begin    = (wave_id * total_rem_sb) / kWaves;
        const uint32_t rsb_end      = ((wave_id + 1u) * total_rem_sb) / kWaves;
        uint32_t       cur_kt       = ~0u;
        const uint8_t* p0           = nullptr;
        const uint8_t* p1           = nullptr;
        typename Trait::TileHeader h0{};
        typename Trait::TileHeader h1{};
        #pragma unroll 1
        for (uint32_t rsb = rsb_begin; rsb < rsb_end; ++rsb) {
            const uint32_t kt = full_kt_end + (rsb >> 3u);
            const uint32_t sb = rsb & 7u;
            if (kt != cur_kt) {
                cur_kt = kt;
                p0     = w0_base + static_cast<size_t>(kt) * Trait::kTileBytes;
                p1     = w1_base + static_cast<size_t>(kt) * Trait::kTileBytes;
                if constexpr (HasNonTemporalDecode<Trait>) {
                    h0 = Trait::load_header_nt(p0, lane);
                    h1 = Trait::load_header_nt(p1, lane);
                } else {
                    h0 = Trait::load_header(p0, lane);
                    h1 = Trait::load_header(p1, lane);
                }
            }
            typename Trait::Chunk32 c0;
            typename Trait::Chunk32 c1;
            if constexpr (HasNonTemporalDecode<Trait>) {
                c0 = Trait::load_chunk32_nt(p0, h0, lane, sb);
                c1 = Trait::load_chunk32_nt(p1, h1, lane, sb);
            } else {
                c0 = Trait::load_chunk32(p0, h0, lane, sb);
                c1 = Trait::load_chunk32(p1, h1, lane, sb);
            }
            const uint32_t k_sb = kt * kTileCols + sb * 32u;
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const WmmaFragAB a_frag = wmma_load_a_row_aligned(x_row, k_sb + h * 16u, lane);
                _Float16 w16[16];
                WmmaFragAB b_top{};
                WmmaFragAB b_bot{};

                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(c0, h, smem.lut, w16);
                } else {
                    Trait::decode_half16_f16(c0, h, w16);
                }
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                r0_top = wmma_f32_16x16x16_f16(a_frag, b_top, r0_top);
                r0_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, r0_bot);

                if constexpr (kUseLdsLutDecode<Trait>) {
                    Trait::decode_half16_f16_lds(c1, h, smem.lut, w16);
                } else {
                    Trait::decode_half16_f16(c1, h, w16);
                }
                wmma_build_b_pair_from_reg(w16, lane, b_top, b_bot);
                r1_top = wmma_f32_16x16x16_f16(a_frag, b_top, r1_top);
                r1_bot = wmma_f32_16x16x16_f16(a_frag, b_bot, r1_bot);
            }
        }
    }

    if constexpr (kUseLdsLutDecode<Trait>) {
        lds_barrier();
    }
    const uint32_t col = wmma_out_col(lane);
    // Sequential 8 KiB LDS reduction: Phase 1 reduces rt0 into registers, Phase 2 reuses smem.red
    // for rt1, then Phase 3 overlaps BOTH global output read-modify-writes with ZERO barrier stalls!
    constexpr uint32_t kMaxTPw = (16u + kWaves - 1u) / kWaves;
    float v0_reg[kMaxTPw];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t t = wmma_out_row(lane, i);
        smem.red[wave_id][t][col]       = r0_top[i];
        smem.red[wave_id][t][col + 16u] = r0_bot[i];
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t k = 0u; k < kMaxTPw; ++k) {
        const uint32_t t = wave_id + k * kWaves;
        float v0 = 0.0f;
        if (t < T) {
            #pragma unroll
            for (uint32_t w = 0u; w < kWaves; ++w) {
                v0 += smem.red[w][t][lane];
            }
        }
        v0_reg[k] = v0;
    }
    lds_barrier();

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t t = wmma_out_row(lane, i);
        smem.red[wave_id][t][col]       = r1_top[i];
        smem.red[wave_id][t][col + 16u] = r1_bot[i];
    }
    lds_barrier();

    float v1_reg[kMaxTPw];
    #pragma unroll
    for (uint32_t k = 0u; k < kMaxTPw; ++k) {
        const uint32_t t = wave_id + k * kWaves;
        float v1 = 0.0f;
        if (t < T) {
            #pragma unroll
            for (uint32_t w = 0u; w < kWaves; ++w) {
                v1 += smem.red[w][t][lane];
            }
        }
        v1_reg[k] = v1;
    }

    const uint32_t row0 = rt0 * kTileRows + lane;
    const uint32_t row1 = rt1 * kTileRows + lane;
    // Hoist mode check outside the unrolled token loop so epilogue emits lean straight-line stores
    // (cuts I-cache footprint by ~40% on mixed-quant SwiGLU Pass 1 & Pass 2!).
    if (!accumulate && !silu_gate_mul) {
        #pragma unroll
        for (uint32_t k = 0u; k < kMaxTPw; ++k) {
            const uint32_t t = wave_id + k * kWaves;
            if (t < T) {
                const size_t t_off = static_cast<size_t>(t) * N;
                if (row0 < N) store_elem<OutT>(y_out, t_off + row0, v0_reg[k], false, false);
                if (row1 < N) store_elem<OutT>(y_out, t_off + row1, v1_reg[k], false, false);
            }
        }
    } else if (!accumulate && silu_gate_mul) {
        #pragma unroll
        for (uint32_t k = 0u; k < kMaxTPw; ++k) {
            const uint32_t t = wave_id + k * kWaves;
            if (t < T) {
                const size_t t_off = static_cast<size_t>(t) * N;
                if (row0 < N) store_elem<OutT>(y_out, t_off + row0, v0_reg[k], false, true);
                if (row1 < N) store_elem<OutT>(y_out, t_off + row1, v1_reg[k], false, true);
            }
        }
    } else {
        #pragma unroll
        for (uint32_t k = 0u; k < kMaxTPw; ++k) {
            const uint32_t t = wave_id + k * kWaves;
            if (t < T) {
                const size_t t_off = static_cast<size_t>(t) * N;
                if (row0 < N) store_elem<OutT>(y_out, t_off + row0, v0_reg[k], accumulate, silu_gate_mul);
                if (row1 < N) store_elem<OutT>(y_out, t_off + row1, v1_reg[k], accumulate, silu_gate_mul);
            }
        }
    }
}

// Prefill fused homogeneous SwiGLU (BM=64, BN=64, BK=32, 4 waves = 128 threads, 10 KiB LDS, 64 acc VGPRs).
// Halves W_gate + W_up reads & Q4_K dequants vs BM=32!
template <typename Trait>
__launch_bounds__(128)
__global__ void k_swiglu_prefill_wmma(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles) {
    __shared__ _Float16 lds_x[64][40];
    __shared__ _Float16 lds_w[64][40];

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave_m  = wave_id >> 1u; // 0: tokens 0..31, 1: tokens 32..63
    const uint32_t wave_n  = wave_id & 1u;  // 0: rows   0..31, 1: rows   32..63

    const uint32_t t_base = blockIdx.y * 64u;
    const uint32_t r_base = blockIdx.x * 64u;

    const uint32_t dec_rt       = blockIdx.x * 2u + (wave_id >> 1u);
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);

    Float8 acc_g00 = wmma_zero_acc();
    Float8 acc_g01 = wmma_zero_acc();
    Float8 acc_g10 = wmma_zero_acc();
    Float8 acc_g11 = wmma_zero_acc();
    Float8 acc_u00 = wmma_zero_acc();
    Float8 acc_u01 = wmma_zero_acc();
    Float8 acc_u10 = wmma_zero_acc();
    Float8 acc_u11 = wmma_zero_acc();

    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        const size_t tile_off = (static_cast<size_t>(dec_rt) * n_col_tiles + ct) * Trait::kTileBytes;
        const uint8_t* g_ptr = valid_dec_rt ? (w_gate + tile_off) : nullptr;
        const uint8_t* u_ptr = valid_dec_rt ? (w_up + tile_off) : nullptr;
        typename Trait::TileHeader hg{};
        typename Trait::TileHeader hu{};
        if (valid_dec_rt) {
            hg = Trait::load_header(g_ptr, lane);
            hu = Trait::load_header(u_ptr, lane);
        }

        #pragma unroll 1
        for (uint32_t sb = 0; sb < 8u; ++sb) {
            // Load 64x32 X tile once, reuse for BOTH gate and up!
            coop_load_x_tile_32<64u>(x_f16, T, K, t_base, ct * kTileCols + sb * 32u, lds_x);
            coop_decode_w_tile_64x32<Trait>(g_ptr, hg, valid_dec_rt, sb, wave_id, lane, lds_w);
            __syncthreads();

            #pragma unroll
            for (uint32_t ks = 0; ks < 2u; ++ks) {
                const uint32_t k_off = ks * 16u;
                const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 40u, lane);
                const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][k_off], 40u, lane);
                const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[wave_n * 32u][k_off], 40u, lane);
                acc_g00 = wmma_f32_16x16x16_f16(a0, b0, acc_g00);
                acc_g10 = wmma_f32_16x16x16_f16(a1, b0, acc_g10);
                const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 40u, lane);
                acc_g01 = wmma_f32_16x16x16_f16(a0, b1, acc_g01);
                acc_g11 = wmma_f32_16x16x16_f16(a1, b1, acc_g11);
            }
            __syncthreads();

            coop_decode_w_tile_64x32<Trait>(u_ptr, hu, valid_dec_rt, sb, wave_id, lane, lds_w);
            __syncthreads();

            #pragma unroll
            for (uint32_t ks = 0; ks < 2u; ++ks) {
                const uint32_t k_off = ks * 16u;
                const WmmaFragAB a0 = wmma_load_frag_lds(&lds_x[wave_m * 32u][k_off], 40u, lane);
                const WmmaFragAB a1 = wmma_load_frag_lds(&lds_x[wave_m * 32u + 16u][k_off], 40u, lane);
                const WmmaFragAB b0 = wmma_load_frag_lds(&lds_w[wave_n * 32u][k_off], 40u, lane);
                acc_u00 = wmma_f32_16x16x16_f16(a0, b0, acc_u00);
                acc_u10 = wmma_f32_16x16x16_f16(a1, b0, acc_u10);
                const WmmaFragAB b1 = wmma_load_frag_lds(&lds_w[wave_n * 32u + 16u][k_off], 40u, lane);
                acc_u01 = wmma_f32_16x16x16_f16(a0, b1, acc_u01);
                acc_u11 = wmma_f32_16x16x16_f16(a1, b1, acc_u11);
            }
            __syncthreads();
        }
    }

    const uint32_t col  = wmma_out_col(lane);
    const uint32_t row0 = r_base + wave_n * 32u + col;
    const uint32_t row1 = row0 + 16u;
    const uint32_t t0_b = t_base + wave_m * 32u;
    const uint32_t t1_b = t0_b + 16u;

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t rm  = wmma_out_row(lane, i);
        const uint32_t gt0 = t0_b + rm;
        const uint32_t gt1 = t1_b + rm;
        if (gt0 < T) {
            if (row0 < N) {
                y_f16[static_cast<size_t>(gt0) * N + row0] = f32_to_u16_f16(silu_f32(acc_g00[i]) * acc_u00[i]);
            }
            if (row1 < N) {
                y_f16[static_cast<size_t>(gt0) * N + row1] = f32_to_u16_f16(silu_f32(acc_g01[i]) * acc_u01[i]);
            }
        }
        if (gt1 < T) {
            if (row0 < N) {
                y_f16[static_cast<size_t>(gt1) * N + row0] = f32_to_u16_f16(silu_f32(acc_g10[i]) * acc_u10[i]);
            }
            if (row1 < N) {
                y_f16[static_cast<size_t>(gt1) * N + row1] = f32_to_u16_f16(silu_f32(acc_g11[i]) * acc_u11[i]);
            }
        }
    }
}

// High-throughput T > 64 wave-split fused SwiGLU (BM=64, BN=64, BK=64, 8 waves = 256 threads):
//   - Waves 0..3 compute W_gate[64x64] (ONLY 4 Float8 = 32 acc VGPRs!), Waves 4..7 compute W_up[64x64]!
//   - Drops VGPRs from 148 -> ~104 (2 WGs/CU = 16 waves/CU, 2x occupancy!), BN=64 halves X global reads,
//     BK=64 halves barriers (4 iters/tile, 16 WMMAs/barrier!), and single uint4 load_chunk32 decodes 32 weights!
template <typename Trait>
__launch_bounds__(256)
__global__ void k_swiglu_prefill_wmma_128(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const _Float16* __restrict__ x_f16,
    uint16_t* __restrict__ y_f16,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles) {
    union SwigluLds64 {
        struct {
            _Float16 lds_x[64][72];
            _Float16 lds_wg[64][72];
            _Float16 lds_wu[64][72];
        } main;
        float lds_up_out[64][64];
    };
    __shared__ SwigluLds64 smem;

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const bool     is_up   = (wave_id >= 4u);
    const uint32_t sub_w   = wave_id & 3u;
    const uint32_t wave_m  = sub_w >> 1u; // 0: tokens 0..31, 1: tokens 32..63
    const uint32_t wave_n  = sub_w & 1u;  // 0: rows   0..31, 1: rows   32..63

    const uint32_t t_base  = blockIdx.y * 64u;
    const uint32_t r_base  = blockIdx.x * 64u;

    const uint32_t dec_rt       = blockIdx.x * 2u + wave_m; // 2 row tiles = 64 rows
    const bool     valid_dec_rt = (dec_rt < n_row_tiles);
    const uint8_t* my_w_mat     = is_up ? w_up : w_gate;
    auto&          my_lds_w     = is_up ? smem.main.lds_wu : smem.main.lds_wg;

    Float8 acc00 = wmma_zero_acc();
    Float8 acc01 = wmma_zero_acc();
    Float8 acc10 = wmma_zero_acc();
    Float8 acc11 = wmma_zero_acc();

    for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
        const size_t   tile_off = (static_cast<size_t>(dec_rt) * n_col_tiles + ct) * Trait::kTileBytes;
        const uint8_t* w_ptr    = valid_dec_rt ? (my_w_mat + tile_off) : nullptr;
        typename Trait::TileHeader hdr{};
        if (valid_dec_rt) {
            hdr = Trait::load_header(w_ptr, lane);
        }

        #pragma unroll 1
        for (uint32_t sb2 = 0; sb2 < 4u; ++sb2) {
            // 256 threads load 64x64 X tile -> 16 FP16/thread (4 threads/row, 2 x uint4)
            const uint32_t tx = threadIdx.x >> 2u;
            const uint32_t kx = (threadIdx.x & 3u) * 16u;
            const uint32_t gt = t_base + tx;
            const uint32_t gk = ct * kTileCols + sb2 * 64u + kx;
            if (gt < T && gk + 16u <= K && ((K & 7u) == 0u)) {
                const _Float16* src = x_f16 + static_cast<size_t>(gt) * K + gk;
                *reinterpret_cast<uint4*>(&smem.main.lds_x[tx][kx])      = *reinterpret_cast<const uint4*>(src);
                *reinterpret_cast<uint4*>(&smem.main.lds_x[tx][kx + 8u]) = *reinterpret_cast<const uint4*>(src + 8u);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.main.lds_x[tx][kx])      = z;
                *reinterpret_cast<uint4*>(&smem.main.lds_x[tx][kx + 8u]) = z;
                if (gt < T && gk < K) {
                    const uint32_t lim = (K - gk < 16u) ? (K - gk) : 16u;
                    const _Float16* src = x_f16 + static_cast<size_t>(gt) * K + gk;
                    for (uint32_t i = 0; i < lim; ++i) {
                        smem.main.lds_x[tx][kx + i] = src[i];
                    }
                }
            }

            // Waves 0..3 decode W_gate[64][64], Waves 4..7 decode W_up[64][64] (single 128b load_chunk32!)
            const uint32_t lds_row = wave_m * 32u + lane;
            const uint32_t lds_col = wave_n * 32u;
            if (valid_dec_rt) {
                const typename Trait::Chunk32 c = Trait::load_chunk32(w_ptr, hdr, lane, sb2 * 2u + wave_n);
                #pragma unroll
                for (uint32_t h = 0; h < 2u; ++h) {
                    _Float16 w16[16];
                    Trait::decode_half16_f16(c, h, w16);
                    uint4 v0{}, v1{};
                    __builtin_memcpy(&v0, w16, 16u);
                    __builtin_memcpy(&v1, w16 + 8u, 16u);
                    *reinterpret_cast<uint4*>(&my_lds_w[lds_row][lds_col + h * 16u])      = v0;
                    *reinterpret_cast<uint4*>(&my_lds_w[lds_row][lds_col + h * 16u + 8u]) = v1;
                }
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&my_lds_w[lds_row][lds_col + 0u])  = z;
                *reinterpret_cast<uint4*>(&my_lds_w[lds_row][lds_col + 8u])  = z;
                *reinterpret_cast<uint4*>(&my_lds_w[lds_row][lds_col + 16u]) = z;
                *reinterpret_cast<uint4*>(&my_lds_w[lds_row][lds_col + 24u]) = z;
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t ks = 0; ks < 4u; ++ks) {
                const uint32_t k_off = ks * 16u;
                const WmmaFragAB a0 = wmma_load_frag_lds(&smem.main.lds_x[wave_m * 32u][k_off], 72u, lane);
                const WmmaFragAB a1 = wmma_load_frag_lds(&smem.main.lds_x[wave_m * 32u + 16u][k_off], 72u, lane);
                const WmmaFragAB b0 = wmma_load_frag_lds(&my_lds_w[wave_n * 32u][k_off], 72u, lane);
                acc00 = wmma_f32_16x16x16_f16(a0, b0, acc00);
                acc10 = wmma_f32_16x16x16_f16(a1, b0, acc10);
                const WmmaFragAB b1 = wmma_load_frag_lds(&my_lds_w[wave_n * 32u + 16u][k_off], 72u, lane);
                acc01 = wmma_f32_16x16x16_f16(a0, b1, acc01);
                acc11 = wmma_f32_16x16x16_f16(a1, b1, acc11);
            }
            __syncthreads();
        }
    }

    const uint32_t col   = wmma_out_col(lane);
    const uint32_t lm0_b = wave_m * 32u;
    const uint32_t lm1_b = lm0_b + 16u;
    const uint32_t lc0   = wave_n * 32u + col;
    const uint32_t lc1   = lc0 + 16u;

    if (is_up) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t rm = wmma_out_row(lane, i);
            smem.lds_up_out[lm0_b + rm][lc0] = acc00[i];
            smem.lds_up_out[lm0_b + rm][lc1] = acc01[i];
            smem.lds_up_out[lm1_b + rm][lc0] = acc10[i];
            smem.lds_up_out[lm1_b + rm][lc1] = acc11[i];
        }
    }
    __syncthreads();

    if (!is_up) {
        const uint32_t row0 = r_base + lc0;
        const uint32_t row1 = r_base + lc1;
        const uint32_t t0_b = t_base + lm0_b;
        const uint32_t t1_b = t_base + lm1_b;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t rm  = wmma_out_row(lane, i);
            const uint32_t gt0 = t0_b + rm;
            const uint32_t gt1 = t1_b + rm;
            if (gt0 < T) {
                if (row0 < N) {
                    y_f16[static_cast<size_t>(gt0) * N + row0] =
                        f32_to_u16_f16(silu_f32(acc00[i]) * smem.lds_up_out[lm0_b + rm][lc0]);
                }
                if (row1 < N) {
                    y_f16[static_cast<size_t>(gt0) * N + row1] =
                        f32_to_u16_f16(silu_f32(acc01[i]) * smem.lds_up_out[lm0_b + rm][lc1]);
                }
            }
            if (gt1 < T) {
                if (row0 < N) {
                    y_f16[static_cast<size_t>(gt1) * N + row0] =
                        f32_to_u16_f16(silu_f32(acc10[i]) * smem.lds_up_out[lm1_b + rm][lc0]);
                }
                if (row1 < N) {
                    y_f16[static_cast<size_t>(gt1) * N + row1] =
                        f32_to_u16_f16(silu_f32(acc11[i]) * smem.lds_up_out[lm1_b + rm][lc1]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Global Kernels — Homogeneous Single-Launch Fused Q+K+V(+gate)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t select_qkvg_mat(
    const detail::QkvgLaunchPack& pack,
    uint32_t wg_tile) {
    uint32_t mat_id = 0u;
    for (uint32_t m = 1u; m < pack.n_mats; ++m) {
        if (wg_tile >= pack.mats[m].tile_offset) {
            mat_id = m;
        }
    }
    return mat_id;
}

template <typename Trait>
__launch_bounds__(128)
__global__ void k_qkvg_decode_t1(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    union DecodeT1Shared {
        float red[4][32];
        alignas(16) uint32_t lut[TraitLdsLutWords<Trait>::value];
    };
    __shared__ DecodeT1Shared smem;
    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (HasLdsLut<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, 128u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    run_gemm_decode_t1_body<Trait, uint16_t>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.partials,
        mat.rows,
        pack.K,
        pack.n_col_tiles,
        local_tile,
        blockIdx.y,
        pack.split_k,
        false,
        smem.red,
        false,
        nullptr, nullptr, nullptr, nullptr, 0u, false, lds_lut_ptr);
}

template <typename Trait, bool kAlignedK = false, uint32_t kWaves = 4u, bool kUseNT = false, bool kPrefetchSB = false>
__launch_bounds__(kWaves * 32u)
__global__ void k_qkvg_decode_wmma(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    union DecodeShared {
        float red[kWaves][16][32];
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
    };
    __shared__ DecodeShared smem;
    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, kWaves * 32u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    run_gemm_decode_wmma_body<Trait, uint16_t, kAlignedK, kWaves, kUseNT, kPrefetchSB>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.partials,
        mat.rows,
        pack.K,
        pack.T,
        pack.n_col_tiles,
        local_tile,
        blockIdx.y,
        pack.split_k,
        false,
        smem.red,
        false,
        nullptr, nullptr, nullptr, nullptr, 0u, false, lds_lut_ptr);
}

template <typename Trait, bool kUseNT = true>
__launch_bounds__(256)
__global__ void k_qkvg_decode_wmma_8w_subblk(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    // 8 KiB LDS 2-phase 8->4 wave reduction fits 5 WGs/WGP (160 WGs/wave on gfx12, 210 WGs/wave on gfx11!)
    // so rt=144 TP=2 / mixed-quant QKVG runs in ONE single wave on BOTH RDNA 4 and RDNA 3!
    constexpr bool     kCompactRedLds = true;
    constexpr uint32_t kRedSlots      = 4u;
    union DecodeShared {
        float red[kRedSlots][16][32];
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
    };
    __shared__ DecodeShared smem;
    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, 256u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    run_gemm_decode_wmma_8w_subblk_body<Trait, uint16_t, true, kUseNT, kCompactRedLds>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.rows,
        pack.K,
        pack.T,
        pack.n_col_tiles,
        local_tile,
        smem.red,
        lds_lut_ptr);
}

template <typename Trait, bool kUseNT = true>
__launch_bounds__(128)
__global__ void k_qkvg_decode_wmma_4w_subblk(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    union DecodeShared {
        float red[4][16][32];
        alignas(16) uint32_t lut[TraitDecodeLdsLutWords<Trait>::value];
    };
    __shared__ DecodeShared smem;
    const uint32_t* lds_lut_ptr = nullptr;
    if constexpr (kUseLdsLutDecode<Trait>) {
        Trait::load_lut_lds(smem.lut, threadIdx.x, 128u);
        lds_barrier();
        lds_lut_ptr = smem.lut;
    }
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    run_gemm_decode_wmma_4w_subblk_body<Trait, uint16_t, true, kUseNT>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.rows,
        pack.K,
        pack.T,
        pack.n_col_tiles,
        local_tile,
        smem.red,
        lds_lut_ptr);
}

template <typename Trait>
__launch_bounds__(128)
__global__ void k_qkvg_prefill_wmma(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ _Float16 lds_x[64][40];
    __shared__ _Float16 lds_w[64][40];
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    run_gemm_prefill_wmma_body<Trait, uint16_t>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.rows,
        pack.K,
        pack.T,
        mat.row_tiles,
        pack.n_col_tiles,
        local_tile,
        blockIdx.y,
        false,
        lds_x,
        lds_w);
}

template <typename Trait>
__launch_bounds__(256)
__global__ void k_qkvg_prefill_wmma_128(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ _Float16 lds_x[128][72];
    __shared__ _Float16 lds_w[64][72];
    const uint32_t mat_id     = select_qkvg_mat(pack, blockIdx.x);
    const auto&    mat        = pack.mats[mat_id];
    const uint32_t local_tile = blockIdx.x - mat.tile_offset;
    run_gemm_prefill_wmma_128_body<Trait, uint16_t>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.rows,
        pack.K,
        pack.T,
        mat.row_tiles,
        pack.n_col_tiles,
        local_tile,
        blockIdx.y,
        false,
        lds_x,
        lds_w);
}

template <typename Trait>
__launch_bounds__(256)
__global__ void k_qkvg_prefill_wmma_128x128(
    detail::QkvgLaunchPack pack,
    const _Float16* __restrict__ x_f16) {
    __shared__ _Float16 lds_x[128][40];
    __shared__ _Float16 lds_w[128][40];
    const uint32_t grid_m      = pack.total_pref_tiles >> 1u;
    const uint32_t grid_n      = (pack.T + 127u) >> 7u;
    const uint32_t total_tiles = grid_m * grid_n;
    uint32_t       lin         = blockIdx.y * gridDim.x + blockIdx.x;
    uint32_t       ct_lo       = 0u;
    uint32_t       ct_hi       = pack.n_col_tiles;
    uint16_t*      strag_out   = nullptr;
    if (pack.fp8_straggler_buf != nullptr && lin >= pack.fp8_split_base_tile) {
        const uint32_t ways      = (pack.fp8_straggler_ways > 1u) ? pack.fp8_straggler_ways : 2u;
        const uint32_t n_strag   = total_tiles - pack.fp8_split_base_tile;
        const uint32_t off       = lin - pack.fp8_split_base_tile;
        const uint32_t strag_idx = off % n_strag;
        const uint32_t split_id  = off / n_strag;
        lin                      = pack.fp8_split_base_tile + strag_idx;
        ct_lo                    = (pack.n_col_tiles * split_id) / ways;
        ct_hi                    = (pack.n_col_tiles * (split_id + 1u)) / ways;
        if (split_id > 0u) {
            strag_out = pack.fp8_straggler_buf +
                        static_cast<size_t>(strag_idx * (ways - 1u) + (split_id - 1u)) * 16384u;
        }
    }
    constexpr uint32_t kSwizN = 8u;
    const uint32_t grp_sz  = kSwizN * grid_n;
    const uint32_t grp_id  = lin / grp_sz;
    const uint32_t rem     = lin - grp_id * grp_sz;
    const uint32_t x_start = grp_id * kSwizN;
    const uint32_t grp_w   = (x_start + kSwizN <= grid_m) ? kSwizN : (grid_m - x_start);
    const uint32_t swiz_y  = rem / grp_w;
    const uint32_t swiz_x  = x_start + (rem - swiz_y * grp_w);
    const uint32_t tile64      = swiz_x << 1u;
    const uint32_t mat_id      = select_qkvg_mat(pack, tile64);
    const auto&    mat         = pack.mats[mat_id];
    const uint32_t local_tile  = (tile64 - mat.tile_offset) >> 1u;
    run_gemm_prefill_wmma_128x128_body<Trait, uint16_t>(
        static_cast<const uint8_t*>(mat.data),
        x_f16,
        static_cast<uint16_t*>(mat.y_out),
        mat.rows,
        pack.K,
        pack.T,
        mat.row_tiles,
        pack.n_col_tiles,
        local_tile,
        swiz_y,
        false,
        lds_x,
        lds_w,
        0u,
        false,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u,
        ct_lo,
        ct_hi,
        strag_out);
}

// ---------------------------------------------------------------------------
// Global Kernel — Repacked Embedding Lookup directly into FP32 Residual Stream
// ---------------------------------------------------------------------------
template <typename Trait>
__launch_bounds__(32)
__global__ void k_embed_lookup(
    const uint8_t* __restrict__ w_embd,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out_f32,
    uint32_t vocab_size,
    uint32_t K,
    uint32_t n_col_tiles,
    float scale) {
    const uint32_t ct   = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane >= 16u) {
        return;
    }

    const int32_t tok = token_ids[t];
    float vals[16];
    if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size) {
        const uint32_t rt   = static_cast<uint32_t>(tok) >> 5u;
        const uint32_t r_in = static_cast<uint32_t>(tok) & 31u;
        const uint8_t* tile_ptr =
            w_embd + (static_cast<size_t>(rt) * n_col_tiles + ct) * Trait::kTileBytes;
        const typename Trait::TileHeader hdr = Trait::load_header(tile_ptr, r_in);
        Trait::decode_16_f32(tile_ptr, hdr, r_in, lane, vals);
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < 16u; ++i) {
            vals[i] = 0.0f;
        }
    }

    const uint32_t k0 = ct * kTileCols + lane * 16u;
    float* dst = out_f32 + static_cast<size_t>(t) * K;
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) {
        if (k0 + i < K) {
            dst[k0 + i] = vals[i] * scale;
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Quant Host Launchers & Registry Instantiation Helper
// ---------------------------------------------------------------------------
template <typename Trait, typename OutT>
core::Status launch_trait_gemm(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    OutT* y_out,
    uint32_t T,
    float* scratch_partials,
    uint32_t split_k,
    bool accumulate,
    bool silu_gate_mul = false) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* w_ptr = static_cast<const uint8_t*>(W.data);
    const auto* x_ptr = static_cast<const _Float16*>(x_f16);
    const uint32_t n_row_tiles = W.tile_rows_count();
    const uint32_t n_col_tiles = W.tile_cols_count();

    // Unified T = 1..16 Register-Direct Wave32 WMMA decode path:
    //   - Guarantees bit-exact row-0 parity between T=1 (no-draft) and T=2..16 (DFlash2 verify)
    //     across every dense projection (same decode_half16_f16, WMMA, split-K, and reduction order).
    //   - Unlocks NT streaming, 1-sb prefetch, LDS-LUT, and tuned 2w/4w/8w dispatch at T=1!
    if (T <= 16u) {
        const bool aligned_k256 = ((W.cols & 255u) == 0u);
        const bool aligned_k32  =
            ((W.cols & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u);
        const bool is_gfx12     = detail_launch::is_device_gfx12_cached(stream.device_id());
        if constexpr (HasNonTemporalDecode<Trait>) {
            if (aligned_k32) {
                if (split_k == 1u && n_row_tiles >= 1024u) {
                    if (is_gfx12) {
                        // RDNA 4 (gfx12, 64 CUs): 4w cached (128 threads, 8 KiB LDS) hits 602 GB/s
                        // on cold 202k-vocab LM head (+11 GB/s over 2w)!
                        hipLaunchKernelGGL(
                            (k_gemm_decode_wmma<Trait, OutT, true, 4u, false, false>),
                            dim3(n_row_tiles, split_k),
                            dim3(128u),
                            0,
                            stream.native_handle(),
                            w_ptr, x_ptr, y_out, scratch_partials,
                            W.rows, W.cols, T, n_col_tiles, split_k, accumulate, silu_gate_mul);
                        return detail_launch::check_hip_launch("k_gemm_decode_wmma_4w_g12");
                    }
                    // Large-N LM head (131k-202k vocab): 2w (64 threads, 4 KiB LDS) + normal cacheable loads
                    // lets RDNA3 L2/Infinity Cache coalesce partial lines!
                    hipLaunchKernelGGL(
                        (k_gemm_decode_wmma<Trait, OutT, true, 2u, false, false>),
                        dim3(n_row_tiles, split_k),
                        dim3(64u),
                        0,
                        stream.native_handle(),
                        w_ptr, x_ptr, y_out, scratch_partials,
                        W.rows, W.cols, T, n_col_tiles, split_k, accumulate, silu_gate_mul);
                    return detail_launch::check_hip_launch("k_gemm_decode_wmma_2w");
                }
                if (split_k > 1u && n_col_tiles <= split_k * 2u) {
                    // 2-tile-per-split small-N (DFlash2 conv_proj/selector):
                    // 2w (64 threads, 2 KiB LDS) + NT keeps X in L2 with 0% wave tail!
                    hipLaunchKernelGGL(
                        (k_gemm_decode_wmma<Trait, OutT, true, 2u, true, false>),
                        dim3(n_row_tiles, split_k),
                        dim3(64u),
                        0,
                        stream.native_handle(),
                        w_ptr, x_ptr, y_out, scratch_partials,
                        W.rows, W.cols, T, n_col_tiles, split_k, accumulate, silu_gate_mul);
                    return detail_launch::check_hip_launch("k_gemm_decode_wmma_2w_nt");
                }
                // Structural payload-density predicates (zero brittle byte-proxy cutoffs):
                //   - Wide uncompressed 16-bit tiles (kPayloadBytes >= 16384: BF16/F16) saturate GDDR6 at 4w_nt on gfx12.
                //   - On 32-WGP gfx12 (RX 9070 XT), 4w_nt runs 8 WGs/WGP = 256 WGs/wave -> all rt=208 WGs finish
                //     in 1 single wave (vs 8w_nt's 128 + 80 two-wave tail waste, CAT3-R2-BLOCKER-1!), while 84-CU
                //     gfx11 uses 8w_subblk when n_col_tiles % 8 != 0 (0% rem_kt imbalance, wave-uniform sb=wave_id,
                //     73-82 VGPRs -> max occupancy!) and 8w_nt when n_col_tiles % 8 == 0!
                constexpr bool kWideUncompressedTile = (Trait::kPayloadBytes >= 16384u);
                const uint32_t max_8w_rt  =
                    is_gfx12 ? (kWideUncompressedTile ? 0u : 128u) : 256u;
                // On RDNA 3 (gfx11), short-K non-multiple-of-8 matrices (e.g. Square ct=26) avoid
                // rem_kt wave divergence via 8w_subblk, while long-K W_down (ct=39/78) stays on
                // 8w_nt (1x NT header load per K-tile instead of 8x across 78 K-tiles, CAT3-R3-HIGH-2!).
                if (aligned_k256 && !is_gfx12 && split_k == 1u && n_row_tiles <= max_8w_rt &&
                    n_col_tiles >= 16u && n_col_tiles <= 32u &&
                    ((n_col_tiles & 7u) != 0u)) {
                    hipLaunchKernelGGL(
                        (k_gemm_decode_wmma_8w_subblk<Trait, OutT, true>),
                        dim3(n_row_tiles, 1u),
                        dim3(256u),
                        0,
                        stream.native_handle(),
                        w_ptr, x_ptr, y_out,
                        W.rows, W.cols, T, n_col_tiles, accumulate, silu_gate_mul);
                    return detail_launch::check_hip_launch("k_gemm_decode_wmma_8w_subblk");
                }
                // Large-N LDS-LUT traits (rt >= 256, even, e.g. mixed-quant SwiGLU 2-pass rt=624):
                //   - gfx12 (4-VGPR Half8 frags): dual-row-tile 4w (128t) halves X & LDS-LUT loads cleanly!
                //   - gfx11 (8-VGPR Half16 frags): 8w_nt (256t, 90-99 VGPRs vs 153 VGPRs in 2rt) doubles wave
                //     occupancy (32 waves/WGP!) and doubles cooperative LDS-LUT init bandwidth!
                constexpr bool kFitsDualRt4w =
                    HasLdsLut<Trait> && !LdsLutGfx11Only<Trait> &&
                    ((sizeof(typename Trait::TileHeader) + sizeof(typename Trait::Chunk32)) <= 48u) &&
                    (TraitLdsLutWords<Trait>::value * 4u <= 8192u);
                if constexpr (kFitsDualRt4w) {
                    if (aligned_k256 && is_gfx12 && split_k == 1u && ((n_row_tiles & 1u) == 0u) &&
                        n_row_tiles >= 256u && n_col_tiles >= 16u) {
                        hipLaunchKernelGGL(
                            (k_gemm_decode_wmma_2rt<Trait, OutT, 4u>),
                            dim3(n_row_tiles >> 1u, 1u),
                            dim3(128u),
                            0,
                            stream.native_handle(),
                            w_ptr, x_ptr, y_out,
                            W.rows, W.cols, T, n_col_tiles, accumulate, silu_gate_mul);
                        return detail_launch::check_hip_launch("k_gemm_decode_wmma_2rt_4w");
                    }
                }
                // LDS-LUT traits:
                //   - Wide-LUT (> 8 KiB: IQ2_S/IQ2_M): 8w_nt shares the exact same 16 KiB LDS union on both gfx11 & gfx12!
                //   - All LDS-LUT traits on gfx11 (rt >= 128, ct >= 16): 8w_nt (256t, 90-99 VGPRs -> 32 waves/WGP!)
                //     doubles cooperative LUT init speed and matches fused SwiGLU 8-wave occupancy!
                constexpr bool kWideLdsLut =
                    HasLdsLut<Trait> && !LdsLutGfx11Only<Trait> && (TraitLdsLutWords<Trait>::value * 4u > 8192u);
                if constexpr (HasLdsLut<Trait>) {
                    if ((kWideLdsLut || !is_gfx12) && split_k == 1u && n_row_tiles >= 128u && n_col_tiles >= 16u) {
                        hipLaunchKernelGGL(
                            (k_gemm_decode_wmma<Trait, OutT, true, 8u, true, false>),
                            dim3(n_row_tiles, split_k),
                            dim3(256u),
                            0,
                            stream.native_handle(),
                            w_ptr, x_ptr, y_out, scratch_partials,
                            W.rows, W.cols, T, n_col_tiles, split_k, accumulate, silu_gate_mul);
                        return detail_launch::check_hip_launch("k_gemm_decode_wmma_8w_nt_lut");
                    }
                }
                const uint32_t min_8w_ct = (n_row_tiles <= 128u) ? 8u : 16u;
                if (split_k == 1u && n_row_tiles <= max_8w_rt && n_col_tiles >= min_8w_ct) {
                    // Wide/medium-K matrices (W_down 1x ct=78 & TP2 ct=39, W_o 1x ct=16, shared_up/down ct=11..15):
                    // On RDNA 3: 8w (256t, 8 KiB compact LDS -> 336 WGs/wave) + 1-sb prefetch saturates GDDR6!
                    // On RDNA 4 (64 CUs): rt > 128 runs 4w_nt (8 KiB LDS -> 8 WGs/WGP), small rt <= 128 keeps 8w_nt!
                    hipLaunchKernelGGL(
                        (k_gemm_decode_wmma<Trait, OutT, true, 8u, true, true>),
                        dim3(n_row_tiles, split_k),
                        dim3(256u),
                        0,
                        stream.native_handle(),
                        w_ptr, x_ptr, y_out, scratch_partials,
                        W.rows, W.cols, T, n_col_tiles, split_k, accumulate, silu_gate_mul);
                    return detail_launch::check_hip_launch("k_gemm_decode_wmma_8w_nt");
                }
            }
            if (aligned_k32) {
                hipLaunchKernelGGL(
                    (k_gemm_decode_wmma<Trait, OutT, true, 4u, true, true>),
                    dim3(n_row_tiles, split_k),
                    dim3(128u),
                    0,
                    stream.native_handle(),
                    w_ptr, x_ptr, y_out, scratch_partials,
                    W.rows, W.cols, T, n_col_tiles, split_k, accumulate, silu_gate_mul);
            } else {
                hipLaunchKernelGGL(
                    (k_gemm_decode_wmma<Trait, OutT, false, 4u, true>),
                    dim3(n_row_tiles, split_k),
                    dim3(128u),
                    0,
                    stream.native_handle(),
                    w_ptr, x_ptr, y_out, scratch_partials,
                    W.rows, W.cols, T, n_col_tiles, split_k, accumulate, silu_gate_mul);
            }
            return detail_launch::check_hip_launch("k_gemm_decode_wmma");
        }
        if (aligned_k32) {
            hipLaunchKernelGGL(
                (k_gemm_decode_wmma<Trait, OutT, true, 4u, false>),
                dim3(n_row_tiles, split_k),
                dim3(128u),
                0,
                stream.native_handle(),
                w_ptr, x_ptr, y_out, scratch_partials,
                W.rows, W.cols, T, n_col_tiles, split_k, accumulate, silu_gate_mul);
        } else {
            hipLaunchKernelGGL(
                (k_gemm_decode_wmma<Trait, OutT, false, 4u, false>),
                dim3(n_row_tiles, split_k),
                dim3(128u),
                0,
                stream.native_handle(),
                w_ptr, x_ptr, y_out, scratch_partials,
                W.rows, W.cols, T, n_col_tiles, split_k, accumulate, silu_gate_mul);
        }
        return detail_launch::check_hip_launch("k_gemm_decode_wmma");
    }
    if (T > 64u) {
        const uint32_t grid_y = (T + 127u) / 128u;
        // Use pipelined BM=128, BN=128 whenever WGs saturate CUs (T > 256, or T > 128 with N >= 4096);
        // clamped X row loads eliminate partial-tile tail stragglers across all non-multiple-of-128 T!
        if (W.rows >= 128u && (T > 256u || (T > 128u && W.rows >= 4096u))) {
            // Single-launch Infinity-Cache-resident 2-half K-accumulation for wide-K FP32 row-parallel
            // projections (W_o, W_down): matches TP=2 accumulation order bit-identically with 0 GDDR6 round-trip!
            const uint32_t split_mid_ct =
                (std::is_same_v<OutT, float> && (n_col_tiles >= 16u) && ((n_col_tiles & 1u) == 0u))
                    ? (n_col_tiles >> 1u)
                    : 0u;
            const uint32_t grid_x128 = (W.rows + 127u) / 128u;
            hipLaunchKernelGGL(
                (k_gemm_prefill_wmma_128x128<Trait, OutT>),
                dim3(grid_x128, grid_y),
                dim3(256u),
                0,
                stream.native_handle(),
                w_ptr, x_ptr, y_out,
                W.rows, W.cols, T, n_row_tiles, n_col_tiles, accumulate, split_mid_ct, silu_gate_mul);
            return detail_launch::check_hip_launch("k_gemm_prefill_wmma_128x128");
        }
        const uint32_t grid_x = (W.rows + 63u) / 64u;
        hipLaunchKernelGGL(
            (k_gemm_prefill_wmma_128<Trait, OutT>),
            dim3(grid_x, grid_y),
            dim3(256u),
            0,
            stream.native_handle(),
            w_ptr, x_ptr, y_out,
            W.rows, W.cols, T, n_row_tiles, n_col_tiles, accumulate, silu_gate_mul);
        return detail_launch::check_hip_launch("k_gemm_prefill_wmma_128");
    }
    const uint32_t grid_x = (W.rows + 63u) / 64u;
    const uint32_t grid_y = (T + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_gemm_prefill_wmma<Trait, OutT>),
        dim3(grid_x, grid_y),
        dim3(128u),
        0,
        stream.native_handle(),
        w_ptr, x_ptr, y_out,
        W.rows, W.cols, T, n_row_tiles, n_col_tiles, accumulate, silu_gate_mul);
    return detail_launch::check_hip_launch("k_gemm_prefill_wmma");
}

template <typename Trait>
core::Status launch_trait_gemm_f32(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    float* y_f32,
    uint32_t T,
    float* scratch_partials,
    uint32_t split_k,
    bool accumulate) {
    return launch_trait_gemm<Trait, float>(
        stream, W, x_f16, y_f32, T, scratch_partials, split_k, accumulate, false);
}

template <typename Trait>
core::Status launch_trait_gemm_f16(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    void* y_f16,
    uint32_t T,
    float* scratch_partials,
    uint32_t split_k,
    bool accumulate,
    bool silu_gate_mul) {
    return launch_trait_gemm<Trait, uint16_t>(
        stream, W, x_f16, static_cast<uint16_t*>(y_f16), T, scratch_partials, split_k, accumulate, silu_gate_mul);
}

template <typename Trait>
core::Status launch_trait_swiglu_f16(
    const runtime::HipStream& stream,
    const WeightTensor& W_gate,
    const WeightTensor& W_up,
    const void* x_f16,
    void* y_f16,
    uint32_t T,
    float* scratch_partials,
    uint32_t split_k) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* wg_ptr = static_cast<const uint8_t*>(W_gate.data);
    const auto* wu_ptr = static_cast<const uint8_t*>(W_up.data);
    const auto* x_ptr  = static_cast<const _Float16*>(x_f16);
    auto*       y_ptr  = static_cast<uint16_t*>(y_f16);
    const uint32_t n_row_tiles = W_gate.tile_rows_count();
    const uint32_t n_col_tiles = W_gate.tile_cols_count();

    float* p_gate = scratch_partials;
    float* p_up   = nullptr;
    if (split_k > 1u) {
        const size_t one_bytes = static_cast<size_t>(align_up_256(
            static_cast<uint64_t>(split_k) * T * W_gate.rows * sizeof(float)));
        p_up = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch_partials) + one_bytes);
    }

    if (T <= 16u) {
        const bool aligned_k256 = ((W_gate.cols & 255u) == 0u);
        const bool aligned_k32  =
            ((W_gate.cols & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u);
        if (aligned_k32) {
            const bool is_gfx12 = detail_launch::is_device_gfx12_cached(stream.device_id());
            if (split_k == 1u && n_col_tiles >= 8u) {
                // Equal-citizenship RDNA 3 + RDNA 4 fused SwiGLU decode:
                //   - gfx12 (4-VGPR Half8 frags): compact-state traits run shared-X 4w NT (128t, 16 KiB LDS),
                //     wider-state traits run subblock-balanced 4w/half (256t, 16 KiB LDS).
                //   - gfx11 (8-VGPR Half16 frags): LDS-LUT, sub-4-bit, & small-N (rt <= 128) traits run
                //     subblock-balanced 4w/half (256t, 0% rem_kt imbalance!), while large-N >= 4-bit
                //     register-direct traits run lean 2w/half (128t, 8 KiB LDS -> 95.5% VRAM BW on Q4_K).
                constexpr bool kFitsSharedXRegs =
                    (sizeof(typename Trait::TileHeader) + sizeof(typename Trait::Chunk32)) <= 48u;
                constexpr bool kUse4wSwigluGfx11 =
                    (HasLdsLut<Trait> || Prefer4wSwigluGfx11<Trait> || (Trait::kPayloadBytes < 4096u)) &&
                    !Prefer2wSwigluGfx11<Trait>;
                if constexpr (kFitsSharedXRegs) {
                    if (aligned_k256 && is_gfx12) {
                        hipLaunchKernelGGL(
                            (k_swiglu_decode_wmma_shared_x<Trait, 4u>),
                            dim3(n_row_tiles, 1u),
                            dim3(128u),
                            0,
                            stream.native_handle(),
                            wg_ptr, wu_ptr, x_ptr, y_ptr,
                            W_gate.rows, W_gate.cols, T, n_col_tiles);
                        return detail_launch::check_hip_launch("k_swiglu_decode_wmma_shared_x_4w");
                    }
                }
                if (is_gfx12 || kUse4wSwigluGfx11 || (n_row_tiles <= 128u)) {
                    hipLaunchKernelGGL(
                        (k_swiglu_decode_wmma<Trait, true, 4u>),
                        dim3(n_row_tiles, split_k),
                        dim3(256u),
                        0,
                        stream.native_handle(),
                        wg_ptr, wu_ptr, x_ptr, y_ptr, p_gate, p_up,
                        W_gate.rows, W_gate.cols, T, n_col_tiles, split_k);
                    return detail_launch::check_hip_launch("k_swiglu_decode_wmma_4w");
                }
            }
            hipLaunchKernelGGL(
                (k_swiglu_decode_wmma<Trait, true, 2u>),
                dim3(n_row_tiles, split_k),
                dim3(128u),
                0,
                stream.native_handle(),
                wg_ptr, wu_ptr, x_ptr, y_ptr, p_gate, p_up,
                W_gate.rows, W_gate.cols, T, n_col_tiles, split_k);
        } else {
            hipLaunchKernelGGL(
                (k_swiglu_decode_wmma<Trait, false, 2u>),
                dim3(n_row_tiles, split_k),
                dim3(128u),
                0,
                stream.native_handle(),
                wg_ptr, wu_ptr, x_ptr, y_ptr, p_gate, p_up,
                W_gate.rows, W_gate.cols, T, n_col_tiles, split_k);
        }
        return detail_launch::check_hip_launch("k_swiglu_decode_wmma");
    }
    if (T > 64u) {
        const uint32_t grid_y = (T + 127u) / 128u;
        if (W_gate.rows >= 64u) {
            // Single-launch fused SwiGLU (BM=128, BN=64 gate + 64 up = 128 cols/WG, 20 KiB LDS, 3 WGs/CU):
            // 2x fewer X loads & eliminates intermediate 81.8 MB/layer gate GDDR6 write+read round-trip!
            const uint32_t grid_x64 = (W_gate.rows + 63u) / 64u;
            const bool aligned_hiocc =
                ((W_gate.cols & 255u) == 0u) && (n_col_tiles > 0u);
            if constexpr (HasRawPrefetch16<Trait>) {
                if (aligned_hiocc) {
                    hipLaunchKernelGGL(
                        (k_swiglu_prefill_wmma_128x64_hiocc<Trait>),
                        dim3(grid_x64, grid_y),
                        dim3(256u),
                        0,
                        stream.native_handle(),
                        wg_ptr, wu_ptr, x_ptr, y_ptr,
                        W_gate.rows, W_gate.cols, T, n_row_tiles, n_col_tiles);
                    return detail_launch::check_hip_launch("k_swiglu_prefill_wmma_128x64_hiocc");
                }
            }
            hipLaunchKernelGGL(
                (k_swiglu_prefill_wmma_128x64<Trait>),
                dim3(grid_x64, grid_y),
                dim3(256u),
                0,
                stream.native_handle(),
                wg_ptr, wu_ptr, x_ptr, y_ptr,
                W_gate.rows, W_gate.cols, T, n_row_tiles, n_col_tiles);
            return detail_launch::check_hip_launch("k_swiglu_prefill_wmma_128x64");
        }
        const uint32_t grid_x = (W_gate.rows + 63u) / 64u;
        hipLaunchKernelGGL(
            (k_gemm_prefill_wmma_128<Trait, uint16_t>),
            dim3(grid_x, grid_y),
            dim3(256u),
            0,
            stream.native_handle(),
            wg_ptr, x_ptr, y_ptr,
            W_gate.rows, W_gate.cols, T, n_row_tiles, n_col_tiles, false, false);
        if (auto st = detail_launch::check_hip_launch("k_swiglu_prefill_gate_128"); !st.ok()) {
            return st;
        }
        hipLaunchKernelGGL(
            (k_gemm_prefill_wmma_128<Trait, uint16_t>),
            dim3(grid_x, grid_y),
            dim3(256u),
            0,
            stream.native_handle(),
            wu_ptr, x_ptr, y_ptr,
            W_gate.rows, W_gate.cols, T, n_row_tiles, n_col_tiles, false, true);
        return detail_launch::check_hip_launch("k_swiglu_prefill_up_silu_128");
    }
    const uint32_t grid_x = (W_gate.rows + 63u) / 64u;
    const uint32_t grid_y = (T + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_swiglu_prefill_wmma<Trait>),
        dim3(grid_x, grid_y),
        dim3(128u),
        0,
        stream.native_handle(),
        wg_ptr, wu_ptr, x_ptr, y_ptr,
        W_gate.rows, W_gate.cols, T, n_row_tiles, n_col_tiles);
    return detail_launch::check_hip_launch("k_swiglu_prefill_wmma");
}

template <typename Trait>
core::Status launch_trait_qkvg_f16(
    const runtime::HipStream& stream,
    const detail::QkvgLaunchPack& pack,
    const void* x_f16) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* x_ptr = static_cast<const _Float16*>(x_f16);
    if (pack.T <= 16u) {
        const bool aligned_k256 = ((pack.K & 255u) == 0u);
        const bool aligned_k32  =
            ((pack.K & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u);
        const bool is_gfx12     = detail_launch::is_device_gfx12_cached(stream.device_id());
        if constexpr (HasNonTemporalDecode<Trait>) {
            // Small-N / split-group QKVG (rt <= 160, e.g. mixed-quant QKVG rt=144 & TP=2 QKVG rt=144):
            //   - RDNA 4 (gfx12) >=4-bit non-LDS-LUT traits (Q4_K/Q5_K/etc., kPayloadBytes >= 4096):
            //     4w_subblk (128t, 8 KiB LDS -> 256 WGs/wave -> 1 wave at rt=144, 0% rem_kt!).
            //   - All other rt <= 160 traits (gfx12 sub-4-bit/LDS-LUT and all gfx11 rt <= 160):
            //     compact 8 KiB 2-phase 8w_subblk (256t, 8 KiB LDS -> 1 wave at rt=144 on both gfx12
            //     and gfx11, 2x cooperative LDS-LUT init bandwidth, 0% rem_kt imbalance!).
            constexpr uint32_t kMaxQkvgSubblkRt = 160u;
            constexpr bool kGfx12UsesLdsLut = HasLdsLut<Trait> && !LdsLutGfx11Only<Trait>;
            if constexpr (!kGfx12UsesLdsLut && (Trait::kPayloadBytes >= 4096u)) {
                if (is_gfx12 && aligned_k256 && pack.split_k == 1u && pack.total_row_tiles <= kMaxQkvgSubblkRt && pack.n_col_tiles >= 16u) {
                    hipLaunchKernelGGL(
                        (k_qkvg_decode_wmma_4w_subblk<Trait, true>),
                        dim3(pack.total_row_tiles, 1u),
                        dim3(128u),
                        0,
                        stream.native_handle(),
                        pack, x_ptr);
                    return detail_launch::check_hip_launch("k_qkvg_decode_wmma_4w_subblk");
                }
            }
            if (aligned_k256 && pack.split_k == 1u && pack.total_row_tiles <= kMaxQkvgSubblkRt && pack.n_col_tiles >= 16u) {
                hipLaunchKernelGGL(
                    (k_qkvg_decode_wmma_8w_subblk<Trait, true>),
                    dim3(pack.total_row_tiles, 1u),
                    dim3(256u),
                    0,
                    stream.native_handle(),
                    pack, x_ptr);
                return detail_launch::check_hip_launch("k_qkvg_decode_wmma_8w_subblk");
            }
            // On RDNA 3 (gfx11, 42 WGPs, 64 KiB LDS):
            //   - Dense >=4-bit 1x QKVG (160 < rt <= 320, e.g. Muse-Glimmer 1x rt=272/288):
            //     1-wave 4w_nt + 1-sb prefetch (128t, 8 KiB LDS -> 336 WGs/wave, 1x NT header/K-tile,
            //     95 VGPRs <= 96 -> max occupancy; beats both 4w_subblk's 4x NT header tax [CAT3-R4-HIGH-1]
            //     and 6w_nt's 210+78 two-wave tail!).
            //   - Sub-4-bit 1x QKVG (160 < rt <= 320): 6w_nt (192t, 1x NT header/K-tile) keeps Gate B <= +8%!
            if constexpr (Trait::kPayloadBytes >= 4096u) {
                if (!is_gfx12 && aligned_k32 && pack.split_k == 1u &&
                    pack.total_row_tiles <= 320u && pack.n_col_tiles >= 8u) {
                    hipLaunchKernelGGL(
                        (k_qkvg_decode_wmma<Trait, true, 4u, true, true>),
                        dim3(pack.total_row_tiles, pack.split_k),
                        dim3(128u),
                        0,
                        stream.native_handle(),
                        pack, x_ptr);
                    return detail_launch::check_hip_launch("k_qkvg_decode_wmma_4w_nt_pref");
                }
            }
            if (!is_gfx12 && aligned_k32 && pack.split_k == 1u && pack.total_row_tiles <= 320u && pack.n_col_tiles >= 16u) {
                hipLaunchKernelGGL(
                    (k_qkvg_decode_wmma<Trait, true, 6u, true>),
                    dim3(pack.total_row_tiles, pack.split_k),
                    dim3(192u),
                    0,
                    stream.native_handle(),
                    pack, x_ptr);
                return detail_launch::check_hip_launch("k_qkvg_decode_wmma_6w_nt");
            }
            if (aligned_k32) {
                if (is_gfx12) {
                    hipLaunchKernelGGL(
                        (k_qkvg_decode_wmma<Trait, true, 4u, true, true>),
                        dim3(pack.total_row_tiles, pack.split_k),
                        dim3(128u),
                        0,
                        stream.native_handle(),
                        pack, x_ptr);
                } else {
                    // RDNA 3 (gfx11): keep 4w_nt QKVG (rt=288 on 1x) non-prefetched (<= 96 VGPRs, 32 waves/WGP!).
                    hipLaunchKernelGGL(
                        (k_qkvg_decode_wmma<Trait, true, 4u, true, false>),
                        dim3(pack.total_row_tiles, pack.split_k),
                        dim3(128u),
                        0,
                        stream.native_handle(),
                        pack, x_ptr);
                }
            } else {
                hipLaunchKernelGGL(
                    (k_qkvg_decode_wmma<Trait, false, 4u, true>),
                    dim3(pack.total_row_tiles, pack.split_k),
                    dim3(128u),
                    0,
                    stream.native_handle(),
                    pack, x_ptr);
            }
            return detail_launch::check_hip_launch("k_qkvg_decode_wmma");
        }
        if (aligned_k32) {
            hipLaunchKernelGGL(
                (k_qkvg_decode_wmma<Trait, true, 4u, false>),
                dim3(pack.total_row_tiles, pack.split_k),
                dim3(128u),
                0,
                stream.native_handle(),
                pack, x_ptr);
        } else {
            hipLaunchKernelGGL(
                (k_qkvg_decode_wmma<Trait, false, 4u, false>),
                dim3(pack.total_row_tiles, pack.split_k),
                dim3(128u),
                0,
                stream.native_handle(),
                pack, x_ptr);
        }
        return detail_launch::check_hip_launch("k_qkvg_decode_wmma");
    }
    if (pack.T > 64u) {
        const uint32_t grid_y = (pack.T + 127u) / 128u;
        if (pack.T > 128u && pack.total_pref_tiles >= 2u && ((pack.total_pref_tiles & 1u) == 0u)) {
            bool all_even_128 = true;
            for (uint32_t m = 0u; m < pack.n_mats; ++m) {
                const uint32_t pt = (pack.mats[m].rows + 63u) / 64u;
                if (((pack.mats[m].tile_offset & 1u) != 0u) || ((pt & 1u) != 0u)) {
                    all_even_128 = false;
                    break;
                }
            }
            if (all_even_128) {
                const uint32_t grid_m      = pack.total_pref_tiles >> 1u;
                const uint32_t total_tiles = grid_m * grid_y;
                if (pack.fp8_straggler_buf != nullptr && pack.fp8_split_base_tile < total_tiles) {
                    const uint32_t ways      = (pack.fp8_straggler_ways > 1u) ? pack.fp8_straggler_ways : 2u;
                    const uint32_t n_strag   = total_tiles - pack.fp8_split_base_tile;
                    const uint32_t total_wgs = total_tiles + n_strag * (ways - 1u);
                    hipLaunchKernelGGL(
                        (k_qkvg_prefill_wmma_128x128<Trait>),
                        dim3(total_wgs, 1u),
                        dim3(256u),
                        0,
                        stream.native_handle(),
                        pack, x_ptr);
                    if (auto st = detail_launch::check_hip_launch("k_qkvg_prefill_wmma_128x128_split"); !st.ok()) {
                        return st;
                    }
                    return detail::launch_qkvg_fp8_straggler_add_f16(stream, pack);
                }
                hipLaunchKernelGGL(
                    (k_qkvg_prefill_wmma_128x128<Trait>),
                    dim3(grid_m, grid_y),
                    dim3(256u),
                    0,
                    stream.native_handle(),
                    pack, x_ptr);
                return detail_launch::check_hip_launch("k_qkvg_prefill_wmma_128x128");
            }
        }
        hipLaunchKernelGGL(
            (k_qkvg_prefill_wmma_128<Trait>),
            dim3(pack.total_pref_tiles, grid_y),
            dim3(256u),
            0,
            stream.native_handle(),
            pack, x_ptr);
        return detail_launch::check_hip_launch("k_qkvg_prefill_wmma_128");
    }
    const uint32_t grid_y = (pack.T + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_qkvg_prefill_wmma<Trait>),
        dim3(pack.total_pref_tiles, grid_y),
        dim3(128u),
        0,
        stream.native_handle(),
        pack, x_ptr);
    return detail_launch::check_hip_launch("k_qkvg_prefill_wmma");
}

template <typename Trait>
core::Status launch_trait_embed_lookup(
    const runtime::HipStream& stream,
    const WeightTensor& W_embd,
    const int32_t* token_ids_dev,
    uint32_t T,
    float* out_f32,
    float scale) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        (k_embed_lookup<Trait>),
        dim3(W_embd.tile_cols_count(), T),
        dim3(32u),
        0,
        stream.native_handle(),
        static_cast<const uint8_t*>(W_embd.data),
        token_ids_dev,
        out_f32,
        W_embd.rows,
        W_embd.cols,
        W_embd.tile_cols_count(),
        scale);
    return detail_launch::check_hip_launch("k_embed_lookup");
}

template <typename Trait>
core::Status launch_trait_gemm_f32_peer_f16(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    float* y_f32,
    uint32_t T,
    const GemmPeerPushF16& peer) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* w_ptr          = static_cast<const uint8_t*>(W.data);
    const auto* x_ptr          = static_cast<const _Float16*>(x_f16);
    auto*       peer_f16       = static_cast<uint16_t*>(peer.peer_dst_f16);
    const uint32_t n_row_tiles = W.tile_rows_count();
    const uint32_t n_col_tiles = W.tile_cols_count();

    if (T > 16u) {
        const uint32_t grid_x = (W.rows + 63u) / 64u;
        const uint32_t grid_y = (T + 63u) / 64u;
        hipLaunchKernelGGL(
            (k_gemm_prefill_wmma_peer_f16<Trait>),
            dim3(grid_x, grid_y),
            dim3(128u),
            0,
            stream.native_handle(),
            w_ptr, x_ptr, y_f32, W.rows, W.cols, T, n_row_tiles, n_col_tiles,
            peer_f16, peer.local_done_counter, peer.peer_signal_dev,
            peer.step_params_dev, peer.phase_id, peer.local_also_f16);
        return detail_launch::check_hip_launch("k_gemm_prefill_wmma_peer_f16");
    }

    const bool aligned_k32 =
        ((W.cols & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u);
    if constexpr (HasNonTemporalDecode<Trait>) {
        if (aligned_k32 && n_row_tiles <= 256u && n_col_tiles >= 7u) {
            hipLaunchKernelGGL(
                (k_gemm_decode_wmma_peer_f16<Trait, true, 8u, true, true>),
                dim3(n_row_tiles, 1u),
                dim3(256u),
                0,
                stream.native_handle(),
                w_ptr, x_ptr, y_f32, W.rows, W.cols, T, n_col_tiles,
                peer_f16, peer.local_done_counter, peer.peer_signal_dev,
                peer.step_params_dev, peer.phase_id, peer.local_also_f16);
            return detail_launch::check_hip_launch("k_gemm_decode_wmma_peer_f16_8w");
        }
        if (aligned_k32) {
            hipLaunchKernelGGL(
                (k_gemm_decode_wmma_peer_f16<Trait, true, 4u, true>),
                dim3(n_row_tiles, 1u),
                dim3(128u),
                0,
                stream.native_handle(),
                w_ptr, x_ptr, y_f32, W.rows, W.cols, T, n_col_tiles,
                peer_f16, peer.local_done_counter, peer.peer_signal_dev,
                peer.step_params_dev, peer.phase_id, peer.local_also_f16);
        } else {
            hipLaunchKernelGGL(
                (k_gemm_decode_wmma_peer_f16<Trait, false, 4u, true>),
                dim3(n_row_tiles, 1u),
                dim3(128u),
                0,
                stream.native_handle(),
                w_ptr, x_ptr, y_f32, W.rows, W.cols, T, n_col_tiles,
                peer_f16, peer.local_done_counter, peer.peer_signal_dev,
                peer.step_params_dev, peer.phase_id, peer.local_also_f16);
        }
        return detail_launch::check_hip_launch("k_gemm_decode_wmma_peer_f16");
    }
    if (aligned_k32) {
        hipLaunchKernelGGL(
            (k_gemm_decode_wmma_peer_f16<Trait, true, 4u, false>),
            dim3(n_row_tiles, 1u),
            dim3(128u),
            0,
            stream.native_handle(),
            w_ptr, x_ptr, y_f32, W.rows, W.cols, T, n_col_tiles,
            peer_f16, peer.local_done_counter, peer.peer_signal_dev,
            peer.step_params_dev, peer.phase_id, peer.local_also_f16);
    } else {
        hipLaunchKernelGGL(
            (k_gemm_decode_wmma_peer_f16<Trait, false, 4u, false>),
            dim3(n_row_tiles, 1u),
            dim3(128u),
            0,
            stream.native_handle(),
            w_ptr, x_ptr, y_f32, W.rows, W.cols, T, n_col_tiles,
            peer_f16, peer.local_done_counter, peer.peer_signal_dev,
            peer.step_params_dev, peer.phase_id, peer.local_also_f16);
    }
    return detail_launch::check_hip_launch("k_gemm_decode_wmma_peer_f16");
}

template <typename Trait>
core::Status launch_trait_gemm_f32_peer_q8(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    uint32_t T,
    const GemmPeerPushQ8& peer) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    const auto* w_ptr          = static_cast<const uint8_t*>(W.data);
    const auto* x_ptr          = static_cast<const _Float16*>(x_f16);
    const uint32_t n_row_tiles = W.tile_rows_count();
    const uint32_t n_col_tiles = W.tile_cols_count();
    const uint32_t grid_y      = (T + 127u) / 128u;

    if (can_fuse_gemm_peer_push_q8(W.rows, W.cols, T, false)) {
        const uint32_t grid_x128 = (W.rows + 127u) / 128u;
        hipLaunchKernelGGL(
            (k_gemm_prefill_wmma_128x128_peer_q8<Trait>),
            dim3(grid_x128, grid_y),
            dim3(256u),
            0,
            stream.native_handle(),
            w_ptr, x_ptr,
            peer.local_dst_q, peer.local_dst_scales,
            peer.peer_dst_q, peer.peer_dst_scales,
            W.rows, W.cols, T, n_row_tiles, n_col_tiles,
            peer.local_done_counter, peer.peer_signal_dev,
            peer.step_params_dev, peer.phase_id);
        return detail_launch::check_hip_launch("k_gemm_prefill_wmma_128x128_peer_q8");
    }

    const uint32_t grid_x64 = (W.rows + 63u) / 64u;
    hipLaunchKernelGGL(
        (k_gemm_prefill_wmma_128_peer_q8<Trait>),
        dim3(grid_x64, grid_y),
        dim3(256u),
        0,
        stream.native_handle(),
        w_ptr, x_ptr,
        peer.local_dst_q, peer.local_dst_scales,
        peer.peer_dst_q, peer.peer_dst_scales,
        W.rows, W.cols, T, n_row_tiles, n_col_tiles,
        peer.local_done_counter, peer.peer_signal_dev,
        peer.step_params_dev, peer.phase_id);
    return detail_launch::check_hip_launch("k_gemm_prefill_wmma_128_peer_q8");
}

template <typename Trait>
__launch_bounds__(32)
__global__ void k_quant_tu_preload_nop() {}

template <typename Trait>
core::Status launch_trait_preload_module(const runtime::HipStream& stream) {
    auto guard = runtime::HipDeviceGuard::make(stream.device_id());
    if (!guard.ok()) {
        return guard.status();
    }
    hipLaunchKernelGGL(
        (k_quant_tu_preload_nop<Trait>),
        dim3(1u, 1u, 1u),
        dim3(32u, 1u, 1u),
        0,
        stream.native_handle());
    return detail_launch::check_hip_launch("k_quant_tu_preload_nop");
}

} // namespace valinor::engine::kernels::device

#include "moe_engine.cuh"

namespace valinor::engine::kernels::device {

template <typename Trait>
const detail::QuantKernelOps* make_trait_ops() noexcept {
    static const detail::QuantKernelOps kOps = []() {
        detail::QuantKernelOps ops{};
        ops.quant             = Trait::kQuantId;
        ops.gemm_f32          = &launch_trait_gemm_f32<Trait>;
        ops.gemm_f16          = &launch_trait_gemm_f16<Trait>;
        ops.swiglu_f16        = &launch_trait_swiglu_f16<Trait>;
        ops.qkvg_f16          = &launch_trait_qkvg_f16<Trait>;
        ops.embed_lookup      = &launch_trait_embed_lookup<Trait>;
        ops.gemm_f32_peer_f16 = &launch_trait_gemm_f32_peer_f16<Trait>;
        ops.gemm_f32_peer_q8  = &launch_trait_gemm_f32_peer_q8<Trait>;
        ops.preload_module    = &launch_trait_preload_module<Trait>;
        ops.gemm_f32_gfx12_fp8   = &launch_gemm_f32_gfx12_fp8_impl<Trait>;
        ops.gemm_f16_gfx12_fp8   = &launch_gemm_f16_gfx12_fp8_impl<Trait>;
        ops.swiglu_f16_gfx12_fp8 = &launch_swiglu_f16_gfx12_fp8_impl<Trait>;
        ops.qkvg_f16_gfx12_fp8   = &launch_qkvg_f16_gfx12_fp8_impl<Trait>;
        ops.moe_up_relu2_f16           = &launch_trait_moe_up_relu2_f16<Trait>;
        ops.moe_down_f32               = &launch_trait_moe_down_f32<Trait>;
        ops.moe_up_relu2_f16_gfx12_fp8 = &launch_trait_moe_up_relu2_f16_gfx12_fp8<Trait>;
        ops.moe_down_f32_gfx12_fp8     = &launch_trait_moe_down_f32_gfx12_fp8<Trait>;
        return ops;
    }();
    return &kOps;
}

} // namespace valinor::engine::kernels::device
