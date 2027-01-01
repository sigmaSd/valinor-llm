#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "quant_registry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
#include <hip/hip_runtime.h>
#endif

namespace valinor::engine::kernels {

namespace {

constexpr uint32_t kMaxAutoSplitK     = 16;
constexpr uint32_t kMaxOverrideSplitK = 32;
constexpr uint32_t kMinKTilesPerSplit = 4;

uint64_t align_up_256_size(uint64_t bytes) noexcept {
    return align_up_256(bytes);
}

std::atomic<bool> g_gfx12_native_wmma_enabled{false};
std::atomic<bool> g_gfx12_tiled_act_enabled{false};

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
bool is_device_gfx12(int dev_id) noexcept {
    if (dev_id < 0 || dev_id >= 64) {
        return false;
    }
    // 0 = unknown, 1 = non-gfx12, 2 = gfx12
    static std::atomic<uint8_t> g_cache[64]{};
    const uint8_t cached = g_cache[dev_id].load(std::memory_order_acquire);
    if (cached != 0u) {
        return cached == 2u;
    }
    hipDeviceProp_t prop{};
    bool is_g12 = false;
    if (hipGetDeviceProperties(&prop, dev_id) == hipSuccess) {
        is_g12 = (std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
    }
    g_cache[dev_id].store(is_g12 ? 2u : 1u, std::memory_order_release);
    return is_g12;
}

uint32_t get_device_cu_count(int dev_id) noexcept {
    if (dev_id < 0 || dev_id >= 64) {
        return 0u;
    }
    static std::atomic<uint32_t> g_cu[64]{};
    const uint32_t cached = g_cu[dev_id].load(std::memory_order_acquire);
    if (cached != 0u) {
        return cached;
    }
    hipDeviceProp_t prop{};
    uint32_t cus = 0u;
    if (hipGetDeviceProperties(&prop, dev_id) == hipSuccess && prop.multiProcessorCount > 0) {
        cus = static_cast<uint32_t>(prop.multiProcessorCount);
    }
    g_cu[dev_id].store(cus, std::memory_order_release);
    return cus;
}

void maybe_enable_qkvg_fp8_straggler_split(
    detail::QkvgLaunchPack& pack,
    uint32_t cap_per_wave,
    uint32_t max_ways,
    void* strag_scratch,
    size_t strag_scratch_bytes) noexcept {
    if (strag_scratch == nullptr || cap_per_wave < 8u || pack.n_col_tiles < 8u || max_ways < 2u) {
        return;
    }
    const uint32_t grid_n      = (pack.T + 127u) >> 7u;
    const uint32_t total_tiles = pack.total_pref128_tiles * grid_n;
    const uint32_t rem         = total_tiles % cap_per_wave;
    if (rem == 0u || rem > (cap_per_wave >> 1u)) {
        return;
    }
    uint32_t ways = std::min(max_ways, std::min(cap_per_wave / rem, pack.n_col_tiles / 4u));
    while (ways >= 2u) {
        const size_t needed =
            static_cast<size_t>(rem) * static_cast<size_t>(ways - 1u) * 128u * 128u * sizeof(uint16_t);
        if (needed <= strag_scratch_bytes) {
            pack.fp8_straggler_buf   = static_cast<uint16_t*>(strag_scratch);
            pack.fp8_split_base_tile = total_tiles - rem;
            pack.fp8_straggler_ways  = ways;
            return;
        }
        --ways;
    }
}

void maybe_enable_qkvg_fp16_straggler_split(
    detail::QkvgLaunchPack& pack,
    uint32_t cu_count,
    void* strag_scratch,
    size_t strag_scratch_bytes) noexcept {
    if (pack.T <= 128u || pack.split_k != 1u || pack.total_pref_tiles < 2u ||
        ((pack.total_pref_tiles & 1u) != 0u)) {
        return;
    }
    for (uint32_t m = 0u; m < pack.n_mats; ++m) {
        const uint32_t pt = (pack.mats[m].rows + 63u) / 64u;
        if (((pack.mats[m].tile_offset & 1u) != 0u) || ((pt & 1u) != 0u)) {
            return;
        }
    }
    // k_qkvg_prefill_wmma_128x128 uses 20 KiB LDS -> 3 WGs per 64 KiB WGP (= 1.5 WGs/CU on RDNA 3).
    const uint32_t cap_per_wave = (cu_count >= 2u) ? ((cu_count >> 1u) * 3u) : cu_count;
    maybe_enable_qkvg_fp8_straggler_split(pack, cap_per_wave, 4u, strag_scratch, strag_scratch_bytes);
}

core::Status prepare_gfx12_act_fp8(
    const runtime::HipStream& stream,
    const void* x_f16,
    uint32_t T,
    uint32_t K,
    void* scratch,
    uint8_t*& out_x_fp8,
    float*& out_sx_tok) {
    auto* base       = static_cast<uint8_t*>(scratch);
    const size_t x_b = gfx12_act_fp8_sx_offset(T, K);
    out_x_fp8        = base;
    out_sx_tok       = reinterpret_cast<float*>(base + x_b);
    return detail::launch_quantize_act_fp8_tok(
        stream, x_f16, out_x_fp8, out_sx_tok, T, K, is_gfx12_tiled_act_enabled() && ((K & 255u) == 0u));
}
#endif

#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
core::Status validate_single_gemm_args(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    const void* y_out,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    uint32_t split_k_override,
    uint32_t& out_split_k) {
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm: invalid HipStream");
    }
    if (!W.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm: invalid WeightTensor");
    }
    if (x_f16 == nullptr || y_out == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm: null activation/output pointer");
    }
    if (T == 0) {
        out_split_k = 1;
        return core::Status::Ok();
    }
    out_split_k = select_gemm_split_k(W.rows, W.cols, T, split_k_override);
    const size_t req = gemm_required_scratch_bytes(W.rows, W.cols, T, split_k_override);
    if (req > 0 && (scratch == nullptr || scratch_bytes < req)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm: insufficient split-K scratch buffer");
    }
    return core::Status::Ok();
}
#endif

} // namespace

namespace detail {

const QuantKernelOps* find_quant_ops(QuantId quant) noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    switch (quant) {
#if defined(VALINOR_QUANT_ENABLE_Q4_K) && VALINOR_QUANT_ENABLE_Q4_K
        case QuantId::Q4_K: return get_quant_ops_q4k();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_K) && VALINOR_QUANT_ENABLE_Q5_K
        case QuantId::Q5_K: return get_quant_ops_q5k();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q6_K) && VALINOR_QUANT_ENABLE_Q6_K
        case QuantId::Q6_K: return get_quant_ops_q6k();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q8_0) && VALINOR_QUANT_ENABLE_Q8_0
        case QuantId::Q8_0: return get_quant_ops_q8_0();
#endif
#if defined(VALINOR_QUANT_ENABLE_BF16) && VALINOR_QUANT_ENABLE_BF16
        case QuantId::BF16: return get_quant_ops_bf16();
#endif
#if defined(VALINOR_QUANT_ENABLE_F16) && VALINOR_QUANT_ENABLE_F16
        case QuantId::F16:   return get_quant_ops_f16();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_K) && VALINOR_QUANT_ENABLE_Q2_K
        case QuantId::Q2_K:  return get_quant_ops_q2k();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q3_K) && VALINOR_QUANT_ENABLE_Q3_K
        case QuantId::Q3_K:  return get_quant_ops_q3k();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q2_0) && VALINOR_QUANT_ENABLE_Q2_0
        case QuantId::Q2_0:  return get_quant_ops_q2_0();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_0) && VALINOR_QUANT_ENABLE_Q4_0
        case QuantId::Q4_0:  return get_quant_ops_q4_0();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_0) && VALINOR_QUANT_ENABLE_Q5_0
        case QuantId::Q5_0:  return get_quant_ops_q5_0();
#endif
#if defined(VALINOR_QUANT_ENABLE_MXFP4) && VALINOR_QUANT_ENABLE_MXFP4
        case QuantId::MXFP4: return get_quant_ops_mxfp4();
#endif
#if defined(VALINOR_QUANT_ENABLE_NVFP4) && VALINOR_QUANT_ENABLE_NVFP4
        case QuantId::NVFP4: return get_quant_ops_nvfp4();
#endif
#if defined(VALINOR_QUANT_ENABLE_FP8) && VALINOR_QUANT_ENABLE_FP8
        case QuantId::FP8:     return get_quant_ops_fp8();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XXS) && VALINOR_QUANT_ENABLE_IQ2_XXS
        case QuantId::IQ2_XXS: return get_quant_ops_iq2_xxs();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_XS) && VALINOR_QUANT_ENABLE_IQ2_XS
        case QuantId::IQ2_XS:  return get_quant_ops_iq2_xs();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_S) && VALINOR_QUANT_ENABLE_IQ2_S
        case QuantId::IQ2_S:   return get_quant_ops_iq2_s();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ2_M) && VALINOR_QUANT_ENABLE_IQ2_M
        case QuantId::IQ2_M:   return get_quant_ops_iq2_m();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XXS) && VALINOR_QUANT_ENABLE_IQ3_XXS
        case QuantId::IQ3_XXS: return get_quant_ops_iq3_xxs();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_XS) && VALINOR_QUANT_ENABLE_IQ3_XS
        case QuantId::IQ3_XS:  return get_quant_ops_iq3_xs();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_S) && VALINOR_QUANT_ENABLE_IQ3_S
        case QuantId::IQ3_S:   return get_quant_ops_iq3_s();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_K) && VALINOR_QUANT_ENABLE_IQ3_K
        case QuantId::IQ3_K:   return get_quant_ops_iq3_k();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ3_KS) && VALINOR_QUANT_ENABLE_IQ3_KS
        case QuantId::IQ3_KS:  return get_quant_ops_iq3_ks();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_NL) && VALINOR_QUANT_ENABLE_IQ4_NL
        case QuantId::IQ4_NL:  return get_quant_ops_iq4_nl();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_XS) && VALINOR_QUANT_ENABLE_IQ4_XS
        case QuantId::IQ4_XS:  return get_quant_ops_iq4_xs();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_K) && VALINOR_QUANT_ENABLE_IQ4_K
        case QuantId::IQ4_K:   return get_quant_ops_iq4_k();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ4_KS) && VALINOR_QUANT_ENABLE_IQ4_KS
        case QuantId::IQ4_KS:  return get_quant_ops_iq4_ks();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ5_K) && VALINOR_QUANT_ENABLE_IQ5_K
        case QuantId::IQ5_K:   return get_quant_ops_iq5_k();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ6_K) && VALINOR_QUANT_ENABLE_IQ6_K
        case QuantId::IQ6_K:   return get_quant_ops_iq6_k();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q4_1) && VALINOR_QUANT_ENABLE_Q4_1
        case QuantId::Q4_1:    return get_quant_ops_q4_1();
#endif
#if defined(VALINOR_QUANT_ENABLE_Q5_1) && VALINOR_QUANT_ENABLE_Q5_1
        case QuantId::Q5_1:    return get_quant_ops_q5_1();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_S) && VALINOR_QUANT_ENABLE_IQ1_S
        case QuantId::IQ1_S:   return get_quant_ops_iq1_s();
#endif
#if defined(VALINOR_QUANT_ENABLE_IQ1_M) && VALINOR_QUANT_ENABLE_IQ1_M
        case QuantId::IQ1_M:   return get_quant_ops_iq1_m();
#endif
        default:             return nullptr;
    }
#else
    (void)quant;
    return nullptr;
#endif
}

} // namespace detail

bool is_quant_compiled(QuantId quant) noexcept {
    return detail::find_quant_ops(quant) != nullptr;
}

uint32_t select_gemm_split_k(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override) noexcept {
    if (N == 0 || K == 0 || T == 0 || T > 16u) {
        return 1u;
    }
    const uint32_t n_col_tiles = static_cast<uint32_t>(align_up_256(K) / kTileCols);
    if (n_col_tiles <= 1u) {
        return 1u;
    }

    if (split_k_override > 0u) {
        return std::min(split_k_override, std::min(n_col_tiles, kMaxOverrideSplitK));
    }

    const uint32_t n_row_tiles = static_cast<uint32_t>(align_up_32(N) / kTileRows);
    const uint32_t target_wgs  = (n_row_tiles <= 32u) ? 256u : 128u;
    const uint32_t min_k_tiles = (n_row_tiles <= 32u && n_col_tiles >= 16u) ? 2u : kMinKTilesPerSplit;
    // For medium-N matrices (e.g. DFlash2 BF16 conv_proj rt=52, N=1664, and Cascade-3
    // Mamba2 W_out / Attn W_o / shared_down rt=84, ct=8..15), split_k=1 avoids split-K
    // reduce launch/scratch overhead, unlocks fused peer_f16 on TP=2, and keeps T=1
    // numerically bit-exact with T=2..16 speculative verification!
    if (n_row_tiles > 32u && n_row_tiles < target_wgs && n_col_tiles >= 8u) {
        return 1u;
    }
    if (n_row_tiles >= target_wgs || n_col_tiles < (kMinKTilesPerSplit * 2u)) {
        return 1u;
    }

    const uint32_t desired = (target_wgs + n_row_tiles - 1u) / n_row_tiles;
    const uint32_t max_k   = std::min(n_col_tiles / min_k_tiles, kMaxAutoSplitK);
    uint32_t       best_k  = std::max<uint32_t>(1u, std::min(desired, max_k));
    // For tiny-N matrices (e.g. DFlash2 conv_proj [832,6656] / selector [512,6656]), prefer an exact
    // 2-tile-per-split divisor (split_k = n_col_tiles / 2 <= kMaxAutoSplitK) so 2-wave WGs have 0% tail!
    if (min_k_tiles == 2u && (n_col_tiles & 1u) == 0u) {
        const uint32_t half_k = n_col_tiles >> 1u;
        if (half_k >= best_k && half_k <= kMaxAutoSplitK) {
            best_k = half_k;
        }
    }
    return best_k;
}

size_t gemm_required_scratch_bytes(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override) noexcept {
    if (N == 0 || K == 0 || T == 0) {
        return 0;
    }
    const uint32_t split_k = select_gemm_split_k(N, K, T, split_k_override);
    if (split_k <= 1u) {
        return 0;
    }
    const uint64_t bytes =
        static_cast<uint64_t>(split_k) * static_cast<uint64_t>(T) * static_cast<uint64_t>(N) * sizeof(float);
    return static_cast<size_t>(align_up_256_size(bytes));
}

size_t gemm_swiglu_required_scratch_bytes(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override) noexcept {
    const size_t one_mat = gemm_required_scratch_bytes(N, K, T, split_k_override);
    return one_mat * 2u;
}

size_t gemm_multi_required_scratch_bytes(
    std::span<const uint32_t> rows_list,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override) noexcept {
    if (K == 0 || T == 0 || rows_list.empty() || rows_list.size() > kMaxMultiGemmMats) {
        return 0;
    }
    uint32_t total_n = 0u;
    for (uint32_t n : rows_list) {
        total_n += n;
    }
    if (total_n == 0u) {
        return 0;
    }
    const uint32_t split_k = select_gemm_split_k(total_n, K, T, split_k_override);
    if (split_k <= 1u) {
        return 0;
    }
    size_t total_bytes = 0u;
    for (uint32_t n : rows_list) {
        if (n == 0u) {
            continue;
        }
        const uint64_t b =
            static_cast<uint64_t>(split_k) * static_cast<uint64_t>(T) * static_cast<uint64_t>(n) * sizeof(float);
        total_bytes += static_cast<size_t>(align_up_256_size(b));
    }
    return total_bytes;
}

size_t gemm_qkvg_required_scratch_bytes(
    uint32_t N_q,
    uint32_t N_k,
    uint32_t N_v,
    uint32_t N_gate,
    uint32_t K,
    uint32_t T,
    uint32_t split_k_override) noexcept {
    const uint32_t rows[4] = {N_q, N_k, N_v, N_gate};
    return gemm_multi_required_scratch_bytes(rows, K, T, split_k_override);
}

core::Status gemm_f16_in_f32_out(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    float* y_f32,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    bool accumulate,
    uint32_t split_k_override,
    bool allow_gfx12_fp8) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint32_t split_k = 1u;
    if (auto st = validate_single_gemm_args(
            stream, W, x_f16, y_f32, T, scratch, scratch_bytes, split_k_override, split_k);
        !st.ok()) {
        return st;
    }
    if (T == 0) {
        return core::Status::Ok();
    }
    const auto* ops = detail::find_quant_ops(W.quant);
    if (ops == nullptr || ops->gemm_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "gemm_f16_in_f32_out: quant not compiled");
    }
    if (allow_gfx12_fp8 && split_k == 1u && scratch != nullptr && ops->gemm_f32_gfx12_fp8 != nullptr &&
        can_use_gfx12_native_prefill(
            W.quant, W.rows, W.cols, T, scratch_bytes,
            is_gfx12_native_wmma_enabled(), is_device_gfx12(stream.device_id()))) {
        uint8_t* x_fp8  = nullptr;
        float*   sx_tok = nullptr;
        if (auto st = prepare_gfx12_act_fp8(stream, x_f16, T, W.cols, scratch, x_fp8, sx_tok); !st.ok()) {
            return st;
        }
        return ops->gemm_f32_gfx12_fp8(stream, W, x_fp8, sx_tok, y_f32, T, accumulate);
    }
    float* partials = (split_k > 1u) ? static_cast<float*>(scratch) : nullptr;
    if (auto st = ops->gemm_f32(stream, W, x_f16, y_f32, T, partials, split_k, accumulate); !st.ok()) {
        return st;
    }
    if (split_k > 1u) {
        return detail::launch_splitk_reduce_f32(stream, partials, y_f32, T, W.rows, split_k, accumulate);
    }
    return core::Status::Ok();
#else
    (void)stream; (void)W; (void)x_f16; (void)y_f32; (void)T;
    (void)scratch; (void)scratch_bytes; (void)accumulate; (void)split_k_override; (void)allow_gfx12_fp8;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "gemm_f16_in_f32_out requires VALINOR_ENABLE_HIP=ON");
#endif
}

bool can_fuse_gemm_peer_push_f16(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    bool accumulate,
    uint32_t split_k_override) noexcept {
    if (accumulate || N == 0u || K == 0u || T == 0u || T > 16u) {
        return false;
    }
    return select_gemm_split_k(N, K, T, split_k_override) == 1u;
}

bool can_fuse_gemm_prefill_peer_push_f16(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    bool accumulate) noexcept {
    if (accumulate || K == 0u || N < 64u || (N & 63u) != 0u) {
        return false;
    }
    return (T > 16u) && (T <= 64u);
}

bool can_fuse_gemm_peer_push_q8(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    bool accumulate) noexcept {
    if (accumulate || K == 0u || N < 128u || (N & 127u) != 0u) {
        return false;
    }
    return (T > 256u) || (T > 128u && N >= 4096u);
}

bool can_fuse_gemm_prefill_128_peer_push_q8(
    uint32_t N,
    uint32_t K,
    uint32_t T,
    bool accumulate) noexcept {
    if (accumulate || K == 0u || N < 64u || (N & 63u) != 0u) {
        return false;
    }
    return (T > 64u) && (T <= 128u);
}

size_t gfx12_act_fp8_sx_offset(uint32_t T, uint32_t K) noexcept {
    if (T == 0u || K == 0u) {
        return 0u;
    }
    const uint64_t t_pad = static_cast<uint64_t>(gfx12_act_fp8_padded_tokens(T));
    return static_cast<size_t>(align_up_256_size(t_pad * K));
}

size_t gfx12_act_fp8_required_bytes(uint32_t T, uint32_t K) noexcept {
    if (T == 0u || K == 0u) {
        return 0u;
    }
    const uint64_t t_pad    = static_cast<uint64_t>(gfx12_act_fp8_padded_tokens(T));
    const uint64_t x_bytes  = align_up_256_size(t_pad * K);
    const uint64_t sx_bytes = align_up_256_size(static_cast<uint64_t>(T) * sizeof(float));
    return static_cast<size_t>(x_bytes + sx_bytes);
}

bool is_gfx12_device(int device_id) noexcept {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    return is_device_gfx12(device_id);
#else
    (void)device_id;
    return false;
#endif
}

bool is_gfx12_native_prefill_quant(QuantId quant) noexcept {
    // Universal RDNA 4 (gfx12) OCP FP8 WMMA prefill across ALL active Tier-A quants
    // (native pipelined codecs for Q4_K/Q8_0/MXFP4/FP8 + universal Gfx12Fp8Codec for all others).
    return is_implemented_quant(quant);
}

bool can_use_gfx12_native_prefill(
    QuantId quant,
    uint32_t N,
    uint32_t K,
    uint32_t T,
    size_t scratch_bytes,
    bool enabled,
    bool is_gfx12_device) noexcept {
    if (!enabled || !is_gfx12_device || T < kGfx12NativeWmmaMinTokens || N == 0u || K < 64u ||
        (K & 63u) != 0u || !is_gfx12_native_prefill_quant(quant)) {
        return false;
    }
    return scratch_bytes >= gfx12_act_fp8_required_bytes(T, K);
}

void set_gfx12_native_wmma_enabled(bool enabled) noexcept {
    g_gfx12_native_wmma_enabled.store(enabled, std::memory_order_release);
}

bool is_gfx12_native_wmma_enabled() noexcept {
    return g_gfx12_native_wmma_enabled.load(std::memory_order_acquire);
}

void set_gfx12_tiled_act_enabled(bool enabled) noexcept {
    g_gfx12_tiled_act_enabled.store(enabled, std::memory_order_release);
}

bool is_gfx12_tiled_act_enabled() noexcept {
    return g_gfx12_tiled_act_enabled.load(std::memory_order_acquire);
}

core::Status gemm_f16_in_f32_out_peer_push_f16(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    float* y_f32,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    const GemmPeerPushF16& peer,
    bool accumulate,
    uint32_t split_k_override) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint32_t split_k = 1u;
    if (auto st = validate_single_gemm_args(
            stream, W, x_f16, y_f32, T, scratch, scratch_bytes, split_k_override, split_k);
        !st.ok()) {
        return st;
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (peer.peer_dst_f16 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_peer_push_f16: null peer_dst_f16");
    }
    const bool wants_signal = (peer.peer_signal_dev != nullptr);
    if (wants_signal && (peer.local_done_counter == nullptr || peer.step_params_dev == nullptr)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "gemm_peer_push_f16: signal requires local_done_counter and step_params_dev");
    }
    const auto* ops = detail::find_quant_ops(W.quant);
    if (ops == nullptr || ops->gemm_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "gemm_peer_push_f16: quant not compiled");
    }

    const bool f16_ptrs_aligned =
        ((reinterpret_cast<uintptr_t>(peer.peer_dst_f16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u);
    if ((can_fuse_gemm_peer_push_f16(W.rows, W.cols, T, accumulate, split_k_override) ||
         (peer.local_also_f16 && f16_ptrs_aligned &&
          can_fuse_gemm_prefill_peer_push_f16(W.rows, W.cols, T, accumulate))) &&
        ops->gemm_f32_peer_f16 != nullptr) {
        return ops->gemm_f32_peer_f16(stream, W, x_f16, y_f32, T, peer);
    }

    if (peer.local_also_f16) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "gemm_peer_push_f16: local_also_f16 requires fusible shape (T <= 16, split_k == 1, !accumulate)");
    }
    if (auto st = gemm_f16_in_f32_out(
            stream, W, x_f16, y_f32, T, scratch, scratch_bytes, accumulate, split_k_override); !st.ok()) {
        return st;
    }
    const uint64_t elems = static_cast<uint64_t>(T) * W.rows;
    if (wants_signal) {
        return launch_push_peer_and_signal_f32_to_f16(
            stream, y_f32, peer.peer_dst_f16, elems,
            peer.local_done_counter, peer.peer_signal_dev, peer.step_params_dev, peer.phase_id);
    }
    return launch_push_peer_f32_to_f16(stream, y_f32, peer.peer_dst_f16, elems);
#else
    (void)stream; (void)W; (void)x_f16; (void)y_f32; (void)T;
    (void)scratch; (void)scratch_bytes; (void)peer; (void)accumulate; (void)split_k_override;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "gemm_peer_push_f16 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status gemm_f16_in_f32_out_peer_push_q8(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    float* y_f32,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    const GemmPeerPushQ8& peer,
    bool accumulate,
    uint32_t split_k_override) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_peer_push_q8: invalid HipStream");
    }
    if (!W.valid() || x_f16 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_peer_push_q8: invalid W or x_f16");
    }
    if (T == 0u) {
        return core::Status::Ok();
    }
    if (peer.local_dst_q == nullptr || peer.local_dst_scales == nullptr ||
        peer.peer_dst_q == nullptr || peer.peer_dst_scales == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_peer_push_q8: null Q8 destination pointer");
    }
    const bool wants_signal = (peer.peer_signal_dev != nullptr);
    if (wants_signal && (peer.local_done_counter == nullptr || peer.step_params_dev == nullptr)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "gemm_peer_push_q8: signal requires local_done_counter and step_params_dev");
    }
    const auto* ops = detail::find_quant_ops(W.quant);
    if (ops == nullptr || ops->gemm_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "gemm_peer_push_q8: quant not compiled");
    }

    const bool ptrs_aligned =
        ((reinterpret_cast<uintptr_t>(peer.local_dst_q) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(peer.peer_dst_q) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(peer.local_dst_scales) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(peer.peer_dst_scales) & 7u) == 0u);
    if (ptrs_aligned &&
        (can_fuse_gemm_peer_push_q8(W.rows, W.cols, T, accumulate) ||
         can_fuse_gemm_prefill_128_peer_push_q8(W.rows, W.cols, T, accumulate)) &&
        ops->gemm_f32_peer_q8 != nullptr) {
        return ops->gemm_f32_peer_q8(stream, W, x_f16, T, peer);
    }

    if (y_f32 == nullptr) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "gemm_peer_push_q8: fallback path requires non-null y_f32 scratch");
    }
    if (auto st = gemm_f16_in_f32_out(
            stream, W, x_f16, y_f32, T, scratch, scratch_bytes, accumulate, split_k_override); !st.ok()) {
        return st;
    }
    PushPeerQ8Params qp{};
    qp.src_f32          = y_f32;
    qp.local_dst_q      = peer.local_dst_q;
    qp.local_dst_scales = peer.local_dst_scales;
    qp.peer_dst_q       = peer.peer_dst_q;
    qp.peer_dst_scales  = peer.peer_dst_scales;
    qp.count            = static_cast<uint64_t>(T) * W.rows;
    if (auto st = launch_push_peer_q8(stream, qp); !st.ok()) {
        return st;
    }
    if (wants_signal) {
        return launch_signal_peer_u64(stream, peer.peer_signal_dev, peer.step_params_dev, peer.phase_id);
    }
    return core::Status::Ok();
#else
    (void)stream; (void)W; (void)x_f16; (void)y_f32; (void)T;
    (void)scratch; (void)scratch_bytes; (void)peer; (void)accumulate; (void)split_k_override;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "gemm_peer_push_q8 requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status gemm_f16_in_f16_out(
    const runtime::HipStream& stream,
    const WeightTensor& W,
    const void* x_f16,
    void* y_f16,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    bool accumulate,
    uint32_t split_k_override,
    bool allow_gfx12_fp8,
    bool relu2_epilogue) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint32_t split_k = 1u;
    if (auto st = validate_single_gemm_args(
            stream, W, x_f16, y_f16, T, scratch, scratch_bytes, split_k_override, split_k);
        !st.ok()) {
        return st;
    }
    if (T == 0) {
        return core::Status::Ok();
    }
    if (relu2_epilogue && (accumulate || T > 16u || split_k > 1u)) {
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "gemm_f16_in_f16_out: relu2_epilogue requires !accumulate, T <= 16, and split_k == 1");
    }
    const auto* ops = detail::find_quant_ops(W.quant);
    if (ops == nullptr || ops->gemm_f16 == nullptr) {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "gemm_f16_in_f16_out: quant not compiled");
    }
    if (!relu2_epilogue && allow_gfx12_fp8 && split_k == 1u && scratch != nullptr && ops->gemm_f16_gfx12_fp8 != nullptr &&
        can_use_gfx12_native_prefill(
            W.quant, W.rows, W.cols, T, scratch_bytes,
            is_gfx12_native_wmma_enabled(), is_device_gfx12(stream.device_id()))) {
        uint8_t* x_fp8  = nullptr;
        float*   sx_tok = nullptr;
        if (auto st = prepare_gfx12_act_fp8(stream, x_f16, T, W.cols, scratch, x_fp8, sx_tok); !st.ok()) {
            return st;
        }
        return ops->gemm_f16_gfx12_fp8(stream, W, x_fp8, sx_tok, y_f16, T, accumulate, false);
    }
    float* partials = (split_k > 1u) ? static_cast<float*>(scratch) : nullptr;
    // Encoding: (accumulate=true, silu_gate_mul=true) selects fused ReLU^2 epilogue in store_elem<uint16_t>
    // with zero extra kernel template instantiations across all 33 QuantTrait<Q> types!
    const bool eff_acc  = relu2_epilogue ? true : accumulate;
    const bool eff_silu = relu2_epilogue;
    if (auto st = ops->gemm_f16(stream, W, x_f16, y_f16, T, partials, split_k, eff_acc, eff_silu); !st.ok()) {
        return st;
    }
    if (split_k > 1u) {
        return detail::launch_splitk_reduce_f16(stream, partials, y_f16, T, W.rows, split_k, accumulate);
    }
    return core::Status::Ok();
#else
    (void)stream; (void)W; (void)x_f16; (void)y_f16; (void)T;
    (void)scratch; (void)scratch_bytes; (void)accumulate; (void)split_k_override;
    (void)allow_gfx12_fp8; (void)relu2_epilogue;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "gemm_f16_in_f16_out requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status gemm_swiglu_f16_in_f16_out(
    const runtime::HipStream& stream,
    const WeightTensor& W_gate,
    const WeightTensor& W_up,
    const void* x_f16,
    void* y_f16,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    uint32_t split_k_override,
    const uint8_t* x_fp8_prequant,
    const float* sx_tok_prequant) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const bool has_prequant = (x_fp8_prequant != nullptr || sx_tok_prequant != nullptr);
    if (has_prequant && (x_fp8_prequant == nullptr || sx_tok_prequant == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_swiglu: prequant requires both x_fp8 and sx_tok");
    }
    if (!stream.valid() || !W_gate.valid() || !W_up.valid() || (!has_prequant && x_f16 == nullptr) || y_f16 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_swiglu: invalid arguments");
    }
    if (W_gate.rows != W_up.rows || W_gate.cols != W_up.cols) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_swiglu: W_gate and W_up shapes mismatch");
    }
    if (T == 0) {
        return core::Status::Ok();
    }
    if (!is_quant_compiled(W_gate.quant) || !is_quant_compiled(W_up.quant)) {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "gemm_swiglu: quant not compiled");
    }

    const uint32_t split_k = select_gemm_split_k(W_gate.rows, W_gate.cols, T, split_k_override);
    const size_t   req     = gemm_swiglu_required_scratch_bytes(W_gate.rows, W_gate.cols, T, split_k_override);
    if (req > 0 && (scratch == nullptr || scratch_bytes < req)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_swiglu: insufficient scratch buffer");
    }

    float* partials = (split_k > 1u) ? static_cast<float*>(scratch) : nullptr;
    core::Status st = core::Status::Ok();
    if (W_gate.quant == W_up.quant) {
        const auto* ops = detail::find_quant_ops(W_gate.quant);
        if (split_k == 1u && ops->swiglu_f16_gfx12_fp8 != nullptr) {
            const size_t fp8_req = gfx12_act_fp8_required_bytes(T, W_gate.cols);
            if (has_prequant &&
                can_use_gfx12_native_prefill(
                    W_gate.quant, W_gate.rows, W_gate.cols, T, fp8_req,
                    is_gfx12_native_wmma_enabled(), is_device_gfx12(stream.device_id()))) {
                return ops->swiglu_f16_gfx12_fp8(stream, W_gate, W_up, x_fp8_prequant, sx_tok_prequant, y_f16, T);
            }
            if (x_f16 != nullptr && scratch != nullptr &&
                can_use_gfx12_native_prefill(
                    W_gate.quant, W_gate.rows, W_gate.cols, T, scratch_bytes,
                    is_gfx12_native_wmma_enabled(), is_device_gfx12(stream.device_id()))) {
                uint8_t* x_fp8  = nullptr;
                float*   sx_tok = nullptr;
                if (auto qst = prepare_gfx12_act_fp8(stream, x_f16, T, W_gate.cols, scratch, x_fp8, sx_tok); !qst.ok()) {
                    return qst;
                }
                return ops->swiglu_f16_gfx12_fp8(stream, W_gate, W_up, x_fp8, sx_tok, y_f16, T);
            }
        }
        if (x_f16 == nullptr) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_swiglu: null x_f16 on non-FP8 fallback path");
        }
        st = ops->swiglu_f16(stream, W_gate, W_up, x_f16, y_f16, T, partials, split_k);
    } else {
        // Zero-extra-VRAM specialized 2-pass mixed-quant SwiGLU (eliminates bloated 33-way switch megakernel):
        //   Pass 1: lean W_gate kernel writes FP16 gate directly into y_f16.
        //   Pass 2: lean W_up kernel with silu_gate_mul=true reads gate from y_f16, computes
        //           silu_fast_f32(gate) * up in FP32, and writes final FP16 back to y_f16!
        // On RDNA 4 (gfx12) prefill, both passes share ONE x_fp8 activation quantization (or fused m_turn x_fp8).
        const auto* ops_g = detail::find_quant_ops(W_gate.quant);
        const auto* ops_u = detail::find_quant_ops(W_up.quant);
        if (ops_g == nullptr || ops_u == nullptr || ops_g->gemm_f16 == nullptr || ops_u->gemm_f16 == nullptr) {
            return core::Status::Error(core::ErrorCode::UnsupportedFormat, "gemm_swiglu: mixed quant not compiled");
        }
        if (split_k == 1u && ops_g->gemm_f16_gfx12_fp8 != nullptr && ops_u->gemm_f16_gfx12_fp8 != nullptr) {
            const bool   g12_en  = is_gfx12_native_wmma_enabled();
            const bool   g12_dev = is_device_gfx12(stream.device_id());
            const size_t fp8_req = gfx12_act_fp8_required_bytes(T, W_gate.cols);
            if (has_prequant &&
                can_use_gfx12_native_prefill(W_gate.quant, W_gate.rows, W_gate.cols, T, fp8_req, g12_en, g12_dev) &&
                can_use_gfx12_native_prefill(W_up.quant, W_up.rows, W_up.cols, T, fp8_req, g12_en, g12_dev)) {
                if (auto gst = ops_g->gemm_f16_gfx12_fp8(
                        stream, W_gate, x_fp8_prequant, sx_tok_prequant, y_f16, T, false, false); !gst.ok()) {
                    return gst;
                }
                return ops_u->gemm_f16_gfx12_fp8(
                    stream, W_up, x_fp8_prequant, sx_tok_prequant, y_f16, T, false, true);
            }
            if (x_f16 != nullptr && scratch != nullptr &&
                can_use_gfx12_native_prefill(W_gate.quant, W_gate.rows, W_gate.cols, T, scratch_bytes, g12_en, g12_dev) &&
                can_use_gfx12_native_prefill(W_up.quant, W_up.rows, W_up.cols, T, scratch_bytes, g12_en, g12_dev)) {
                uint8_t* x_fp8  = nullptr;
                float*   sx_tok = nullptr;
                if (auto qst = prepare_gfx12_act_fp8(stream, x_f16, T, W_gate.cols, scratch, x_fp8, sx_tok); !qst.ok()) {
                    return qst;
                }
                if (auto gst = ops_g->gemm_f16_gfx12_fp8(
                        stream, W_gate, x_fp8, sx_tok, y_f16, T, false, false); !gst.ok()) {
                    return gst;
                }
                return ops_u->gemm_f16_gfx12_fp8(
                    stream, W_up, x_fp8, sx_tok, y_f16, T, false, true);
            }
        }
        if (x_f16 == nullptr) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_swiglu: null x_f16 on mixed-quant fallback path");
        }
        if (split_k > 1u) {
            const size_t one_mat_bytes = gemm_required_scratch_bytes(W_gate.rows, W_gate.cols, T, split_k_override);
            float*       p_gate        = partials;
            float*       p_up          = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(partials) + one_mat_bytes);
            if (auto gst = ops_g->gemm_f16(stream, W_gate, x_f16, y_f16, T, p_gate, split_k, false, false); !gst.ok()) {
                return gst;
            }
            st = ops_u->gemm_f16(stream, W_up, x_f16, y_f16, T, p_up, split_k, false, false);
        } else {
            if (auto gst = ops_g->gemm_f16(stream, W_gate, x_f16, y_f16, T, nullptr, 1u, false, false); !gst.ok()) {
                return gst;
            }
            st = ops_u->gemm_f16(stream, W_up, x_f16, y_f16, T, nullptr, 1u, false, true);
        }
    }
    if (!st.ok()) {
        return st;
    }
    if (split_k > 1u) {
        const size_t one_mat_bytes = gemm_required_scratch_bytes(W_gate.rows, W_gate.cols, T, split_k_override);
        const auto*  partials_gate = partials;
        const auto*  partials_up   = reinterpret_cast<const float*>(
            reinterpret_cast<const uint8_t*>(partials) + one_mat_bytes);
        return detail::launch_splitk_reduce_swiglu_f16(
            stream, partials_gate, partials_up, y_f16, T, W_gate.rows, split_k);
    }
    return core::Status::Ok();
#else
    (void)stream; (void)W_gate; (void)W_up; (void)x_f16; (void)y_f16;
    (void)T; (void)scratch; (void)scratch_bytes; (void)split_k_override;
    (void)x_fp8_prequant; (void)sx_tok_prequant;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "gemm_swiglu requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status gemm_multi_f16_in_f16_out(
    const runtime::HipStream& stream,
    std::span<const WeightTensor* const> weights,
    const void* x_f16,
    std::span<void* const> outs,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    uint32_t split_k_override,
    const uint8_t* x_fp8_prequant,
    const float* sx_tok_prequant) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const uint32_t n_mats = static_cast<uint32_t>(weights.size());
    const bool has_prequant = (x_fp8_prequant != nullptr || sx_tok_prequant != nullptr);
    if (has_prequant && (x_fp8_prequant == nullptr || sx_tok_prequant == nullptr)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_multi: prequant requires both x_fp8 and sx_tok");
    }
    if (!stream.valid() || (!has_prequant && x_f16 == nullptr) || n_mats == 0u ||
        n_mats > detail::kMaxQkvgMats || outs.size() != weights.size()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_multi: invalid arguments");
    }
    if (weights[0] == nullptr || !weights[0]->valid() || outs[0] == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_multi: invalid matrix 0");
    }
    const uint32_t K = weights[0]->cols;
    uint32_t rows_arr[detail::kMaxQkvgMats]{};
    bool     all_same_quant = true;
    uint32_t total_n        = 0u;
    for (uint32_t m = 0u; m < n_mats; ++m) {
        if (weights[m] == nullptr || !weights[m]->valid() || outs[m] == nullptr) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_multi: null/invalid weight or output");
        }
        if (weights[m]->cols != K) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_multi: K dimension mismatch");
        }
        if (!is_quant_compiled(weights[m]->quant)) {
            return core::Status::Error(core::ErrorCode::UnsupportedFormat, "gemm_multi: quant not compiled");
        }
        if (weights[m]->quant != weights[0]->quant) {
            all_same_quant = false;
        }
        rows_arr[m] = weights[m]->rows;
        total_n    += weights[m]->rows;
    }
    if (T == 0u) {
        return core::Status::Ok();
    }

    const uint32_t split_k = select_gemm_split_k(total_n, K, T, split_k_override);
    const size_t   req     = gemm_multi_required_scratch_bytes(
        std::span<const uint32_t>(rows_arr, n_mats), K, T, split_k_override);
    if (req > 0u && (scratch == nullptr || scratch_bytes < req)) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_multi: insufficient scratch buffer");
    }

    detail::QkvgLaunchPack pack{};
    pack.n_mats      = n_mats;
    pack.K           = K;
    pack.n_col_tiles = static_cast<uint32_t>(align_up_256(K) / kTileCols);
    pack.T           = T;
    pack.split_k     = split_k;

    auto* scratch_cursor = static_cast<uint8_t*>(scratch);
    uint32_t dec_tile_off     = 0u;
    uint32_t pref_tile_off    = 0u;
    uint32_t pref128_tile_off = 0u;
    for (uint32_t m = 0u; m < n_mats; ++m) {
        auto& d          = pack.mats[m];
        d.data           = weights[m]->data;
        d.y_out          = outs[m];
        d.rows           = weights[m]->rows;
        d.row_tiles      = weights[m]->tile_rows_count();
        d.tile_stride    = weights[m]->tile_byte_stride;
        d.fp8_w_scale    = weights[m]->fp8_w_scale;
        d.quant          = weights[m]->quant;
        d.tile128_offset = pref128_tile_off;
        pref128_tile_off += (d.rows + 127u) / 128u;
        if (T <= 16u) {
            d.tile_offset = dec_tile_off;
            dec_tile_off += d.row_tiles;
        } else {
            const uint32_t pref_tiles = (d.rows + 63u) / 64u;
            d.tile_offset = pref_tile_off;
            pref_tile_off += pref_tiles;
        }
        if (split_k > 1u) {
            d.partials = reinterpret_cast<float*>(scratch_cursor);
            const uint64_t b =
                static_cast<uint64_t>(split_k) * static_cast<uint64_t>(T) * static_cast<uint64_t>(d.rows) * sizeof(float);
            scratch_cursor += static_cast<size_t>(align_up_256_size(b));
        }
    }
    pack.total_row_tiles     = dec_tile_off;
    pack.total_pref_tiles    = pref_tile_off;
    pack.total_pref128_tiles = pref128_tile_off;

    core::Status st = core::Status::Ok();
    if (all_same_quant) {
        const auto* ops = detail::find_quant_ops(weights[0]->quant);
        if (split_k == 1u && ops->qkvg_f16_gfx12_fp8 != nullptr) {
            const size_t fp8_req = gfx12_act_fp8_required_bytes(T, K);
            if (has_prequant &&
                can_use_gfx12_native_prefill(
                    weights[0]->quant, total_n, K, T, fp8_req,
                    is_gfx12_native_wmma_enabled(), is_device_gfx12(stream.device_id()))) {
                return ops->qkvg_f16_gfx12_fp8(stream, pack, x_fp8_prequant, sx_tok_prequant);
            }
            if (x_f16 != nullptr && scratch != nullptr &&
                can_use_gfx12_native_prefill(
                    weights[0]->quant, total_n, K, T, scratch_bytes,
                    is_gfx12_native_wmma_enabled(), is_device_gfx12(stream.device_id()))) {
                uint8_t* x_fp8  = nullptr;
                float*   sx_tok = nullptr;
                if (auto qst = prepare_gfx12_act_fp8(stream, x_f16, T, K, scratch, x_fp8, sx_tok); !qst.ok()) {
                    return qst;
                }
                return ops->qkvg_f16_gfx12_fp8(stream, pack, x_fp8, sx_tok);
            }
        }
        if (x_f16 == nullptr) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_multi: null x_f16 on non-FP8 fallback path");
        }
        if (split_k == 1u && T > 128u && !is_device_gfx12(stream.device_id())) {
            maybe_enable_qkvg_fp16_straggler_split(pack, get_device_cu_count(stream.device_id()), scratch, scratch_bytes);
        }
        st = ops->qkvg_f16(stream, pack, x_f16);
    } else {
        // Grouped specialized per-quant dispatch for mixed-quant QKVG (eliminates 33-way switch megakernel):
        //   1. Partition the matrices into compact same-quant groups (preserving first-seen order).
        //   2. On RDNA 4 (gfx12) prefill, share ONE x_fp8 activation quantization (or fused m_turn x_fp8)
        //      across every group, dispatching single-matrix groups to gemm_f16_gfx12_fp8 and multi-matrix
        //      groups to qkvg_f16_gfx12_fp8.
        //   3. On decode / non-FP8 paths, compute per-group split-K clamped to available scratch_bytes so
        //      small K/V projections saturate CUs while preserving full compatibility with scratch == nullptr.
        struct QuantGroup {
            QuantId  quant = QuantId::Unknown;
            uint32_t indices[detail::kMaxQkvgMats]{};
            uint32_t count   = 0u;
            uint32_t total_n = 0u;
        };
        QuantGroup groups[detail::kMaxQkvgMats]{};
        uint32_t   n_groups = 0u;
        for (uint32_t m = 0u; m < n_mats; ++m) {
            const QuantId mq = weights[m]->quant;
            uint32_t gi = n_groups;
            for (uint32_t g = 0u; g < n_groups; ++g) {
                if (groups[g].quant == mq) {
                    gi = g;
                    break;
                }
            }
            if (gi == n_groups) {
                groups[gi].quant = mq;
                ++n_groups;
            }
            groups[gi].indices[groups[gi].count++] = m;
            groups[gi].total_n += weights[m]->rows;
        }

        const bool   g12_en  = is_gfx12_native_wmma_enabled();
        const bool   g12_dev = is_device_gfx12(stream.device_id());
        const size_t fp8_req = gfx12_act_fp8_required_bytes(T, K);
        bool all_fp8_eligible = (split_k == 1u) && g12_en && g12_dev &&
                                (T >= kGfx12NativeWmmaMinTokens) &&
                                (K >= 64u) && ((K & 63u) == 0u) &&
                                (has_prequant || (x_f16 != nullptr && scratch != nullptr && scratch_bytes >= fp8_req));
        if (all_fp8_eligible) {
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const auto* ops = detail::find_quant_ops(groups[g].quant);
                if (!is_gfx12_native_prefill_quant(groups[g].quant) ||
                    ops == nullptr || ops->gemm_f16_gfx12_fp8 == nullptr || ops->qkvg_f16_gfx12_fp8 == nullptr) {
                    all_fp8_eligible = false;
                    break;
                }
            }
        }
        if (all_fp8_eligible) {
            const uint8_t* x_fp8  = x_fp8_prequant;
            const float*   sx_tok = sx_tok_prequant;
            if (!has_prequant) {
                uint8_t* x_fp8_mut  = nullptr;
                float*   sx_tok_mut = nullptr;
                if (auto qst = prepare_gfx12_act_fp8(stream, x_f16, T, K, scratch, x_fp8_mut, sx_tok_mut); !qst.ok()) {
                    return qst;
                }
                x_fp8  = x_fp8_mut;
                sx_tok = sx_tok_mut;
            }
            const uint32_t cu_count = get_device_cu_count(stream.device_id());
            void*          strag_ptr   = nullptr;
            size_t         strag_bytes = 0u;
            if (has_prequant) {
                strag_ptr   = scratch;
                strag_bytes = scratch_bytes;
            } else if (scratch != nullptr) {
                const size_t used = static_cast<size_t>(align_up_256_size(fp8_req));
                if (scratch_bytes > used) {
                    strag_ptr   = static_cast<uint8_t*>(scratch) + used;
                    strag_bytes = scratch_bytes - used;
                }
            }
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const auto& grp = groups[g];
                const auto* ops = detail::find_quant_ops(grp.quant);
                detail::QkvgLaunchPack sub{};
                sub.n_mats      = grp.count;
                sub.K           = K;
                sub.n_col_tiles = pack.n_col_tiles;
                sub.T           = T;
                sub.split_k     = 1u;
                uint32_t p64_off  = 0u;
                uint32_t p128_off = 0u;
                for (uint32_t j = 0u; j < grp.count; ++j) {
                    const uint32_t m = grp.indices[j];
                    auto& d          = sub.mats[j];
                    d                = pack.mats[m];
                    d.tile_offset    = p64_off;
                    d.tile128_offset = p128_off;
                    d.partials       = nullptr;
                    p64_off         += (d.rows + 63u) / 64u;
                    p128_off        += (d.rows + 127u) / 128u;
                }
                sub.total_pref_tiles    = p64_off;
                sub.total_pref128_tiles = p128_off;
                maybe_enable_qkvg_fp8_straggler_split(sub, cu_count, 2u, strag_ptr, strag_bytes);
                if (grp.count == 1u && sub.fp8_straggler_buf == nullptr) {
                    const uint32_t m = grp.indices[0];
                    if (auto gst = ops->gemm_f16_gfx12_fp8(
                            stream, *weights[m], x_fp8, sx_tok, outs[m], T, false, false); !gst.ok()) {
                        return gst;
                    }
                } else {
                    if (auto gst = ops->qkvg_f16_gfx12_fp8(stream, sub, x_fp8, sx_tok); !gst.ok()) {
                        return gst;
                    }
                }
            }
            return core::Status::Ok();
        }

        if (x_f16 == nullptr) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "gemm_multi: null x_f16 on mixed-quant fallback path");
        }
        auto sub_group_scratch_bytes = [&](const QuantGroup& grp, uint32_t sk) noexcept -> size_t {
            if (sk <= 1u) {
                return 0u;
            }
            uint64_t total = 0u;
            for (uint32_t j = 0u; j < grp.count; ++j) {
                const uint32_t m = grp.indices[j];
                const uint64_t b =
                    static_cast<uint64_t>(sk) * static_cast<uint64_t>(T) *
                    static_cast<uint64_t>(weights[m]->rows) * sizeof(float);
                total += align_up_256_size(b);
            }
            return static_cast<size_t>(total);
        };
        for (uint32_t g = 0u; g < n_groups; ++g) {
            const auto& grp = groups[g];
            const auto* ops = detail::find_quant_ops(grp.quant);
            if (ops == nullptr || ops->gemm_f16 == nullptr || ops->qkvg_f16 == nullptr) {
                return core::Status::Error(core::ErrorCode::UnsupportedFormat, "gemm_multi: mixed quant not compiled");
            }
            uint32_t sub_sk = select_gemm_split_k(grp.total_n, K, T, split_k_override);
            if (scratch == nullptr) {
                sub_sk = 1u;
            } else {
                while (sub_sk > 1u && sub_group_scratch_bytes(grp, sub_sk) > scratch_bytes) {
                    --sub_sk;
                }
            }
            if (grp.count == 1u) {
                const uint32_t m            = grp.indices[0];
                float*         sub_partials = (sub_sk > 1u) ? static_cast<float*>(scratch) : nullptr;
                if (auto gst = ops->gemm_f16(
                        stream, *weights[m], x_f16, outs[m], T, sub_partials, sub_sk, false, false); !gst.ok()) {
                    return gst;
                }
                if (sub_sk > 1u) {
                    if (auto rst = detail::launch_splitk_reduce_f16(
                            stream, sub_partials, outs[m], T, weights[m]->rows, sub_sk, false); !rst.ok()) {
                        return rst;
                    }
                }
            } else {
                detail::QkvgLaunchPack sub{};
                sub.n_mats      = grp.count;
                sub.K           = K;
                sub.n_col_tiles = pack.n_col_tiles;
                sub.T           = T;
                sub.split_k     = sub_sk;
                auto*    sub_cur   = static_cast<uint8_t*>(scratch);
                uint32_t dec_off   = 0u;
                uint32_t pref_off  = 0u;
                uint32_t p128_off  = 0u;
                for (uint32_t j = 0u; j < grp.count; ++j) {
                    const uint32_t m = grp.indices[j];
                    auto& d          = sub.mats[j];
                    d                = pack.mats[m];
                    d.tile128_offset = p128_off;
                    p128_off        += (d.rows + 127u) / 128u;
                    if (T <= 16u) {
                        d.tile_offset = dec_off;
                        dec_off      += d.row_tiles;
                    } else {
                        d.tile_offset = pref_off;
                        pref_off     += (d.rows + 63u) / 64u;
                    }
                    if (sub_sk > 1u) {
                        d.partials = reinterpret_cast<float*>(sub_cur);
                        const uint64_t b =
                            static_cast<uint64_t>(sub_sk) * static_cast<uint64_t>(T) *
                            static_cast<uint64_t>(d.rows) * sizeof(float);
                        sub_cur += static_cast<size_t>(align_up_256_size(b));
                    } else {
                        d.partials = nullptr;
                    }
                }
                sub.total_row_tiles     = dec_off;
                sub.total_pref_tiles    = pref_off;
                sub.total_pref128_tiles = p128_off;
                if (sub_sk == 1u && T > 128u && !g12_dev) {
                    maybe_enable_qkvg_fp16_straggler_split(
                        sub, get_device_cu_count(stream.device_id()), scratch, scratch_bytes);
                }
                if (auto gst = ops->qkvg_f16(stream, sub, x_f16); !gst.ok()) {
                    return gst;
                }
                if (sub_sk > 1u) {
                    if (auto rst = detail::launch_splitk_reduce_qkvg_f16(stream, sub); !rst.ok()) {
                        return rst;
                    }
                }
            }
        }
        return core::Status::Ok();
    }
    if (!st.ok()) {
        return st;
    }
    if (split_k > 1u) {
        return detail::launch_splitk_reduce_qkvg_f16(stream, pack);
    }
    return core::Status::Ok();
#else
    (void)stream; (void)weights; (void)x_f16; (void)outs;
    (void)T; (void)scratch; (void)scratch_bytes; (void)split_k_override;
    (void)x_fp8_prequant; (void)sx_tok_prequant;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "gemm_multi requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status gemm_qkvg_f16_in_f16_out(
    const runtime::HipStream& stream,
    const WeightTensor& W_q,
    const WeightTensor& W_k,
    const WeightTensor& W_v,
    const WeightTensor* W_gate_opt,
    const void* x_f16,
    void* y_q,
    void* y_k,
    void* y_v,
    void* y_gate_opt,
    uint32_t T,
    void* scratch,
    size_t scratch_bytes,
    uint32_t split_k_override,
    const uint8_t* x_fp8_prequant,
    const float* sx_tok_prequant) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    const bool has_gate = (W_gate_opt != nullptr);
    const WeightTensor* weights[4] = {&W_q, &W_k, &W_v, W_gate_opt};
    void*               outs[4]    = {y_q, y_k, y_v, y_gate_opt};
    const size_t        n_mats     = has_gate ? 4u : 3u;
    return gemm_multi_f16_in_f16_out(
        stream,
        std::span<const WeightTensor* const>(weights, n_mats),
        x_f16,
        std::span<void* const>(outs, n_mats),
        T,
        scratch,
        scratch_bytes,
        split_k_override,
        x_fp8_prequant,
        sx_tok_prequant);
#else
    (void)stream; (void)W_q; (void)W_k; (void)W_v; (void)W_gate_opt;
    (void)x_f16; (void)y_q; (void)y_k; (void)y_v; (void)y_gate_opt;
    (void)T; (void)scratch; (void)scratch_bytes; (void)split_k_override;
    (void)x_fp8_prequant; (void)sx_tok_prequant;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "gemm_qkvg requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status embed_lookup_repacked(
    const runtime::HipStream& stream,
    const WeightTensor& W_embd,
    const int32_t* token_ids_dev,
    uint32_t T,
    float* out_f32,
    float scale) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid() || !W_embd.valid() || token_ids_dev == nullptr || out_f32 == nullptr) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "embed_lookup_repacked: invalid arguments");
    }
    if (T == 0) {
        return core::Status::Ok();
    }
    const auto* ops = detail::find_quant_ops(W_embd.quant);
    if (ops == nullptr || ops->embed_lookup == nullptr) {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "embed_lookup_repacked: quant not compiled");
    }
    return ops->embed_lookup(stream, W_embd, token_ids_dev, T, out_f32, scale);
#else
    (void)stream; (void)W_embd; (void)token_ids_dev; (void)T; (void)out_f32; (void)scale;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "embed_lookup_repacked requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status preload_quant_module(
    const runtime::HipStream& stream,
    QuantId quant) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "preload_quant_module: invalid HipStream");
    }
    const auto* ops = detail::find_quant_ops(quant);
    if (ops == nullptr || ops->preload_module == nullptr) {
        return core::Status::Ok();
    }
    return ops->preload_module(stream);
#else
    (void)stream; (void)quant;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "preload_quant_module requires VALINOR_ENABLE_HIP=ON");
#endif
}

core::Status preload_splitk_reduce_module(const runtime::HipStream& stream) {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    if (!stream.valid()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "preload_splitk_reduce_module: invalid HipStream");
    }
    return detail::hip_preload_splitk_reduce_module(stream);
#else
    (void)stream;
    return core::Status::Error(core::ErrorCode::UnsupportedHardware, "preload_splitk_reduce_module requires VALINOR_ENABLE_HIP=ON");
#endif
}

} // namespace valinor::engine::kernels
