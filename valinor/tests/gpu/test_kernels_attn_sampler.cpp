#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/reference_cpu.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/engine/runtime/tp_world.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

using valinor::core::ErrorCode;
using valinor::core::Status;
using namespace valinor::engine::kernels;
using namespace valinor::engine::runtime;

namespace {

int pick_gpu_device() {
    auto devs = query_hip_device_info();
    REQUIRE_MESSAGE(devs.ok(), devs.status().to_string());
    auto chosen = select_preferred_hip_device(devs.value());
    REQUIRE_MESSAGE(chosen.ok(), chosen.status().to_string());
    return chosen.value();
}

uint32_t next_rng(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

float rand_f32(uint32_t& rng, float scale = 1.0f) noexcept {
    return (static_cast<int32_t>(next_rng(rng) % 2001u) - 1000) * 0.001f * scale;
}

std::vector<int32_t> make_shuffled_block_table(uint32_t n_blocks, uint32_t seed) {
    std::vector<int32_t> bt(n_blocks);
    std::iota(bt.begin(), bt.end(), 0);
    uint32_t rng = seed ? seed : 1u;
    for (uint32_t i = n_blocks; i > 1u; --i) {
        const uint32_t j = next_rng(rng) % i;
        std::swap(bt[i - 1u], bt[j]);
    }
    return bt;
}

float max_abs_diff_f32(std::span<const float> a, std::span<const float> b) noexcept {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

float max_abs_diff_f16(std::span<const uint16_t> a, std::span<const uint16_t> b) noexcept {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = f16_to_f32(a[i]);
        const float fb = f16_to_f32(b[i]);
        if (std::isnan(fa) || std::isnan(fb)) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(fa - fb));
    }
    return m;
}

template <typename T>
HipDeviceBuffer upload_vec(int dev_id, const std::vector<T>& host) {
    const size_t bytes = std::max<size_t>(host.size() * sizeof(T), 64u);
    auto buf = HipDeviceBuffer::allocate(bytes, dev_id);
    REQUIRE_MESSAGE(buf.ok(), buf.status().to_string());
    if (!host.empty()) {
        REQUIRE(buf.value().copy_from_host(host.data(), host.size() * sizeof(T)).ok());
    }
    return std::move(buf.value());
}

template <typename T>
std::vector<T> download_vec(const HipDeviceBuffer& buf, size_t count) {
    std::vector<T> out(count);
    if (count > 0u) {
        REQUIRE(buf.copy_to_host(out.data(), count * sizeof(T)).ok());
    }
    return out;
}

// Helper: populate paged KV pools on host using exact CPU quantizer and upload to GPU
struct PagedKvFixture {
    std::vector<int32_t> block_table;
    std::vector<uint8_t> h_k_pool;
    std::vector<uint8_t> h_v_pool;
    std::vector<float>   h_k_raw; // [n_kv, n_head_kv, head_dim] unquantized FP32
    std::vector<float>   h_v_raw;
    HipDeviceBuffer      d_bt;
    HipDeviceBuffer      d_k_pool;
    HipDeviceBuffer      d_v_pool;
};

PagedKvFixture build_paged_kv_fixture(
    int dev_id,
    uint32_t n_kv,
    uint32_t n_head_kv,
    uint32_t head_dim,
    KvDtype k_dtype,
    KvDtype v_dtype,
    uint32_t seed,
    uint32_t swa_ring_blocks = 0u) {
    PagedKvFixture fx{};
    const uint32_t logical_blocks = std::max<uint32_t>(1u, (n_kv + kKvBlockSize - 1u) / kKvBlockSize);
    const uint32_t n_phys_blocks  = (swa_ring_blocks > 0u) ? swa_ring_blocks : logical_blocks;
    fx.block_table = make_shuffled_block_table(n_phys_blocks, seed ^ 0xA5A5u);

    const uint64_t k_blk_bytes = kv_block_bytes(k_dtype, n_head_kv, head_dim);
    const uint64_t v_blk_bytes = kv_block_bytes(v_dtype, n_head_kv, head_dim);
    fx.h_k_pool.assign(static_cast<size_t>(k_blk_bytes * n_phys_blocks), 0u);
    fx.h_v_pool.assign(static_cast<size_t>(v_blk_bytes * n_phys_blocks), 0u);
    fx.h_k_raw.resize(static_cast<size_t>(n_kv) * n_head_kv * head_dim);
    fx.h_v_raw.resize(static_cast<size_t>(n_kv) * n_head_kv * head_dim);

    uint32_t rng = seed ? seed : 1u;
    std::vector<float> tmp(head_dim);
    for (uint32_t pos = 0u; pos < n_kv; ++pos) {
        const uint32_t l_blk  = pos / kKvBlockSize;
        const uint32_t tok_in = pos % kKvBlockSize;
        const uint32_t bt_idx = (swa_ring_blocks > 0u) ? (l_blk % swa_ring_blocks) : l_blk;
        const uint32_t p_blk  = static_cast<uint32_t>(fx.block_table[bt_idx]);
        for (uint32_t h = 0u; h < n_head_kv; ++h) {
            const size_t off = (static_cast<size_t>(pos) * n_head_kv + h) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const float kv = rand_f32(rng, 1.5f);
                fx.h_k_raw[off + d] = kv;
                tmp[d] = kv;
            }
            REQUIRE(kv_quantize_vec_cpu(k_dtype, n_head_kv, head_dim, p_blk, h, tok_in, tmp, fx.h_k_pool).ok());

            for (uint32_t d = 0u; d < head_dim; ++d) {
                const float vv = rand_f32(rng, 1.5f);
                fx.h_v_raw[off + d] = vv;
                tmp[d] = vv;
            }
            REQUIRE(kv_quantize_vec_cpu(v_dtype, n_head_kv, head_dim, p_blk, h, tok_in, tmp, fx.h_v_pool).ok());
        }
    }

    fx.d_bt     = upload_vec(dev_id, fx.block_table);
    fx.d_k_pool = upload_vec(dev_id, fx.h_k_pool);
    fx.d_v_pool = upload_vec(dev_id, fx.h_v_pool);
    return fx;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. k_m_turn + launch_rmsnorm_f32_to_f16 + launch_logit_scale_softcap
// ---------------------------------------------------------------------------
TEST_CASE("GPU: k_m_turn (all modes, StepParams dynamic capture_taps, H=6656) & logit_scale_softcap") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t kH = 6656u; // Muse-Glimmer-1.5-30B hidden dimension
    uint32_t rng = 0x11223344u;

    std::vector<float> h_post_w(kH), h_pre_w(kH);
    for (uint32_t i = 0; i < kH; ++i) {
        h_post_w[i] = 0.75f + rand_f32(rng, 0.5f);
        h_pre_w[i]  = 0.85f + rand_f32(rng, 0.5f);
    }
    auto d_post_w = upload_vec(dev_id, h_post_w);
    auto d_pre_w  = upload_vec(dev_id, h_pre_w);

    auto sp_res = StepParamsBuffer::create(dev_id, true);
    REQUIRE(sp_res.ok());
    StepParamsBuffer& sp = sp_res.value();

    for (uint32_t T : {1u, 16u, 129u}) {
        const size_t elems = static_cast<size_t>(T) * kH;
        std::vector<float> h_res_init(elems), h_delta(elems);
        for (size_t i = 0; i < elems; ++i) {
            h_res_init[i] = rand_f32(rng, 2.0f);
            h_delta[i]    = rand_f32(rng, 1.5f);
        }
        auto d_delta = upload_vec(dev_id, h_delta);

        // Mode A: Full fused (post_norm + residual add + dynamic StepParams capture_taps=1 + pre_norm -> f16)
        {
            auto d_res   = upload_vec(dev_id, h_res_init);
            auto d_tap16 = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
            auto d_tap32 = HipDeviceBuffer::allocate(elems * sizeof(float), dev_id).value();
            auto d_out16 = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();

            sp.host_ptr()->capture_taps = 1u;
            REQUIRE(sp.upload_async(stream).ok());

            MTurnParams p{};
            p.residual_f32    = d_res.as<float>();
            p.delta_f32       = d_delta.as<float>();
            p.post_norm_w_f32 = d_post_w.as<float>();
            p.tap_out_f16     = d_tap16.data();
            p.tap_out_f32     = d_tap32.as<float>();
            p.pre_norm_w_f32  = d_pre_w.as<float>();
            p.norm_out_f16    = d_out16.data();
            p.step_params_dev = sp.device_ptr();
            p.T               = T;
            p.H               = kH;
            p.rms_eps         = 1e-6f;
            REQUIRE(launch_m_turn(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            std::vector<float>    ref_res = h_res_init;
            std::vector<uint16_t> ref_tap16(elems), ref_out16(elems);
            std::vector<float>    ref_tap32(elems);
            cpu_reference_m_turn(ref_res, h_delta, h_post_w, ref_tap16, ref_tap32, h_pre_w, ref_out16, T, kH, 1e-6f, true);

            auto gpu_res   = download_vec<float>(d_res, elems);
            auto gpu_tap16 = download_vec<uint16_t>(d_tap16, elems);
            auto gpu_tap32 = download_vec<float>(d_tap32, elems);
            auto gpu_out16 = download_vec<uint16_t>(d_out16, elems);

            CHECK(max_abs_diff_f32(gpu_res, ref_res) < 1e-4f);
            CHECK(max_abs_diff_f32(gpu_tap32, ref_tap32) < 1e-4f);
            CHECK(max_abs_diff_f16(gpu_tap16, ref_tap16) < 4e-3f);
            CHECK(max_abs_diff_f16(gpu_out16, ref_out16) < 4e-3f);
        }

        // Mode B: StepParams capture_taps=0 MUST leave tap buffers completely untouched!
        if (T == 16u) {
            auto d_res = upload_vec(dev_id, h_res_init);
            std::vector<float> sentinel_tap(elems, -77.5f);
            auto d_tap32 = upload_vec(dev_id, sentinel_tap);
            auto d_out16 = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();

            sp.host_ptr()->capture_taps = 0u;
            REQUIRE(sp.upload_async(stream).ok());

            MTurnParams p{};
            p.residual_f32    = d_res.as<float>();
            p.delta_f32       = d_delta.as<float>();
            p.post_norm_w_f32 = nullptr; // Direct residual add without post_norm
            p.tap_out_f32     = d_tap32.as<float>();
            p.pre_norm_w_f32  = d_pre_w.as<float>();
            p.norm_out_f16    = d_out16.data();
            p.step_params_dev = sp.device_ptr();
            p.T               = T;
            p.H               = kH;
            p.rms_eps         = 1e-6f;
            REQUIRE(launch_m_turn(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            auto gpu_tap32 = download_vec<float>(d_tap32, elems);
            CHECK(std::memcmp(gpu_tap32.data(), sentinel_tap.data(), elems * sizeof(float)) == 0);

            std::vector<float>    ref_res = h_res_init;
            std::vector<uint16_t> ref_out16(elems);
            cpu_reference_m_turn(ref_res, h_delta, {}, {}, {}, h_pre_w, ref_out16, T, kH, 1e-6f, false);
            CHECK(max_abs_diff_f32(download_vec<float>(d_res, elems), ref_res) < 1e-5f);
            CHECK(max_abs_diff_f16(download_vec<uint16_t>(d_out16, elems), ref_out16) < 4e-3f);
        }
    }

    // Convenience wrapper launch_rmsnorm_f32_to_f16 (delta == nullptr)
    {
        constexpr uint32_t T = 7u;
        const size_t elems   = static_cast<size_t>(T) * kH;
        std::vector<float> h_x(elems);
        for (float& v : h_x) v = rand_f32(rng, 2.0f);
        auto d_x   = upload_vec(dev_id, h_x);
        auto d_out = HipDeviceBuffer::allocate(elems * sizeof(uint16_t), dev_id).value();
        REQUIRE(launch_rmsnorm_f32_to_f16(stream, d_x.as<float>(), d_pre_w.as<float>(), d_out.data(), T, kH, 1e-6f).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<uint16_t> ref_out(elems);
        std::vector<float>    x_copy = h_x;
        cpu_reference_m_turn(x_copy, {}, {}, {}, {}, h_pre_w, ref_out, T, kH, 1e-6f, false);
        CHECK(max_abs_diff_f16(download_vec<uint16_t>(d_out, elems), ref_out) < 4e-3f);
    }

    // launch_logit_scale_softcap (with & without softcap)
    {
        constexpr uint32_t T = 16u;
        constexpr uint32_t V = 4096u;
        std::vector<float> h_logits(T * V);
        for (float& v : h_logits) v = rand_f32(rng, 40.0f);
        auto d_logits = upload_vec(dev_id, h_logits);
        REQUIRE(launch_logit_scale_softcap(stream, d_logits.as<float>(), T, V, 0.75f, 30.0f).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref = h_logits;
        cpu_reference_logit_scale_softcap(ref, 0.75f, 30.0f);
        CHECK(max_abs_diff_f32(download_vec<float>(d_logits, T * V), ref) < 1e-4f);
    }
}

// ---------------------------------------------------------------------------
// 2. k_qkv_prep: NeoX & Interleaved RoPE, Per-Head QK-RMSNorm & All-6 KV Dtypes
// ---------------------------------------------------------------------------
TEST_CASE("GPU: k_qkv_prep across NeoX/Interleaved RoPE, QK-RMSNorm, DFS positions, and all 6 KV dtypes") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t T     = 6u;
    constexpr uint32_t nHQ   = 8u;
    constexpr uint32_t nHKV  = 2u;
    constexpr uint32_t D     = 128u;
    constexpr uint32_t nBlks = 4u;
    uint32_t rng = 0x22334455u;

    std::vector<uint16_t> h_q(T * nHQ * D), h_k(T * nHKV * D), h_v(T * nHKV * D);
    std::vector<float>    h_qnw(D), h_knw(D);
    for (auto& x : h_q) x = f32_to_f16(rand_f32(rng, 2.0f));
    for (auto& x : h_k) x = f32_to_f16(rand_f32(rng, 2.0f));
    for (auto& x : h_v) x = f32_to_f16(rand_f32(rng, 2.0f));
    for (uint32_t d = 0; d < D; ++d) {
        h_qnw[d] = 0.8f + rand_f32(rng, 0.4f);
        h_knw[d] = 0.9f + rand_f32(rng, 0.4f);
    }

    // Shuffled block table + cross-block write slots + DFS non-monotonic RoPE positions + 1 skipped dummy slot
    const std::vector<int32_t> bt      = make_shuffled_block_table(nBlks, 0xCAFEu);
    const std::vector<int32_t> wslots  = {14, 15, 16, 17, 32, -1};
    const std::vector<int32_t> ropepos = {14, 15, 15, 16, 15, 0};

    auto d_q     = upload_vec(dev_id, h_q);
    auto d_k     = upload_vec(dev_id, h_k);
    auto d_v     = upload_vec(dev_id, h_v);
    auto d_qnw   = upload_vec(dev_id, h_qnw);
    auto d_knw   = upload_vec(dev_id, h_knw);
    auto d_bt    = upload_vec(dev_id, bt);
    auto d_wslot = upload_vec(dev_id, wslots);
    auto d_rpos  = upload_vec(dev_id, ropepos);

    for (RopeMode rmode : {RopeMode::NeoX, RopeMode::Interleaved}) {
        for (size_t i = 0; i < kAllKvDtypes.size(); ++i) {
            const KvDtype kt = kAllKvDtypes[i];
            const KvDtype vt = kAllKvDtypes[(i + 2u) % kAllKvDtypes.size()];
            const uint32_t rope_dim = (rmode == RopeMode::NeoX) ? D : 64u; // Test partial RoPE too!

            const size_t k_pool_bytes = static_cast<size_t>(kv_block_bytes(kt, nHKV, D) * nBlks);
            const size_t v_pool_bytes = static_cast<size_t>(kv_block_bytes(vt, nHKV, D) * nBlks);
            std::vector<uint8_t> ref_k_pool(k_pool_bytes, 0u);
            std::vector<uint8_t> ref_v_pool(v_pool_bytes, 0u);
            std::vector<uint16_t> ref_q_out(T * nHQ * D, 0u);

            REQUIRE(cpu_reference_qkv_prep(
                h_q, h_k, h_v, ref_q_out, ref_k_pool, ref_v_pool, h_qnw, h_knw, bt, wslots, ropepos,
                T, nHQ, nHKV, D, rope_dim, 0u, 0u, 1e-6f, 500000.0f, 1.0f, rmode, kt, vt).ok());

            auto d_q_out  = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(uint16_t), dev_id).value();
            auto d_k_pool = upload_vec(dev_id, std::vector<uint8_t>(k_pool_bytes, 0u));
            auto d_v_pool = upload_vec(dev_id, std::vector<uint8_t>(v_pool_bytes, 0u));

            QkvPrepParams p{};
            p.q_in_f16        = d_q.data();
            p.k_in_f16        = d_k.data();
            p.v_in_f16        = d_v.data();
            p.q_out_f16       = d_q_out.data();
            p.k_pool          = d_k_pool.data();
            p.v_pool          = d_v_pool.data();
            p.q_norm_w_f32    = d_qnw.as<float>();
            p.k_norm_w_f32    = d_knw.as<float>();
            p.block_table_dev = d_bt.as<int32_t>();
            p.write_slots_dev = d_wslot.as<int32_t>();
            p.positions_dev   = d_rpos.as<int32_t>();
            p.T               = T;
            p.n_head_q        = nHQ;
            p.n_head_kv       = nHKV;
            p.head_dim        = D;
            p.rope_dim        = rope_dim;
            p.rms_eps         = 1e-6f;
            p.freq_base       = 500000.0f;
            p.rope_mode       = rmode;
            p.k_dtype         = kt;
            p.v_dtype         = vt;

            REQUIRE(launch_qkv_prep(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            auto gpu_q_out  = download_vec<uint16_t>(d_q_out, T * nHQ * D);
            auto gpu_k_pool = download_vec<uint8_t>(d_k_pool, k_pool_bytes);
            auto gpu_v_pool = download_vec<uint8_t>(d_v_pool, v_pool_bytes);

            CHECK_MESSAGE(max_abs_diff_f16(gpu_q_out, ref_q_out) < 4e-3f,
                          "q_out mismatch for " << kv_dtype_name(kt));

            // Compare dequantized K & V at every written slot (handles 1-ULP rounding boundary between CPU/GPU exp/cos)
            std::vector<float> gk(D), rk(D), gv(D), rv(D);
            const float k_tol = (kt == KvDtype::F16) ? 4e-3f : ((kt == KvDtype::Q4) ? 0.35f : 0.15f);
            const float v_tol = 1e-5f; // V has no norm/RoPE -> bit-exact!
            for (uint32_t t = 0u; t < T; ++t) {
                if (wslots[t] < 0) continue;
                const uint32_t p_blk = static_cast<uint32_t>(bt[static_cast<uint32_t>(wslots[t]) / kKvBlockSize]);
                const uint32_t tok   = static_cast<uint32_t>(wslots[t]) % kKvBlockSize;
                for (uint32_t h = 0u; h < nHKV; ++h) {
                    REQUIRE(kv_dequantize_vec_cpu(kt, nHKV, D, p_blk, h, tok, gpu_k_pool, gk).ok());
                    REQUIRE(kv_dequantize_vec_cpu(kt, nHKV, D, p_blk, h, tok, ref_k_pool, rk).ok());
                    REQUIRE(kv_dequantize_vec_cpu(vt, nHKV, D, p_blk, h, tok, gpu_v_pool, gv).ok());
                    REQUIRE(kv_dequantize_vec_cpu(vt, nHKV, D, p_blk, h, tok, ref_v_pool, rv).ok());
                    CHECK_MESSAGE(max_abs_diff_f32(gk, rk) < k_tol, "K mismatch kt=" << kv_dtype_name(kt));
                    CHECK_MESSAGE(max_abs_diff_f32(gv, rv) <= v_tol, "V mismatch vt=" << kv_dtype_name(vt));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Paged Split-Scale FlashAttention — ALL 36 (K_T, V_T) Pairs (Decode & Prefill)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Paged FlashAttention ALL 36 (K_T, V_T) independent pairs (decode + prefill, shuffled blocks)") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t nHQ  = 8u;
    constexpr uint32_t nHKV = 2u;
    constexpr uint32_t D    = 128u;
    constexpr uint32_t nKV  = 65u; // Adversarial non-multiple-of-16 across 5 shuffled blocks

    uint32_t rng = 0x33445566u;
    std::vector<uint16_t> h_q_dec(4u * nHQ * D);
    std::vector<uint16_t> h_q_pre(21u * nHQ * D);
    for (auto& x : h_q_dec) x = f32_to_f16(rand_f32(rng, 1.0f));
    for (auto& x : h_q_pre) x = f32_to_f16(rand_f32(rng, 1.0f));
    auto d_q_dec = upload_vec(dev_id, h_q_dec);
    auto d_q_pre = upload_vec(dev_id, h_q_pre);
    auto d_out_dec = HipDeviceBuffer::allocate(4u * nHQ * D * sizeof(float), dev_id).value();
    auto d_out_pre = HipDeviceBuffer::allocate(21u * nHQ * D * sizeof(float), dev_id).value();

    uint32_t pairs_tested = 0u;
    for (KvDtype kt : kAllKvDtypes) {
        for (KvDtype vt : kAllKvDtypes) {
            auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, kt, vt, 0x9000u + pairs_tested);

            // A) Decode (T=4 at q_pos_base = 61..64)
            {
                PagedAttentionParams p{};
                p.q_f16           = d_q_dec.data();
                p.k_pool          = fx.d_k_pool.data();
                p.v_pool          = fx.d_v_pool.data();
                p.out_f32         = d_out_dec.as<float>();
                p.block_table_dev = fx.d_bt.as<int32_t>();
                p.T               = 4u;
                p.n_head_q        = nHQ;
                p.n_head_kv       = nHKV;
                p.head_dim        = D;
                p.n_kv            = nKV;
                p.q_pos_base      = nKV - 4u;
                p.causal          = true;
                p.k_dtype         = kt;
                p.v_dtype         = vt;

                REQUIRE(launch_paged_attention(stream, p).ok());
                REQUIRE(stream.synchronize().ok());

                std::vector<float> ref(4u * nHQ * D, 0.0f);
                REQUIRE(cpu_reference_paged_attention(
                    h_q_dec, fx.h_k_pool, fx.h_v_pool, {}, fx.block_table, {},
                    4u, nHQ, nHKV, D, nKV, nKV - 4u, 0u, 0u, 0.0f, true, kt, vt, ref).ok());

                const float err = max_abs_diff_f32(download_vec<float>(d_out_dec, 4u * nHQ * D), ref);
                CHECK_MESSAGE(err < 1e-3f,
                              "decode (" << kv_dtype_name(kt) << "," << kv_dtype_name(vt) << ") err=" << err);
            }

            // B) Prefill (T=21 at q_pos_base = 44..64)
            {
                PagedAttentionParams p{};
                p.q_f16           = d_q_pre.data();
                p.k_pool          = fx.d_k_pool.data();
                p.v_pool          = fx.d_v_pool.data();
                p.out_f32         = d_out_pre.as<float>();
                p.block_table_dev = fx.d_bt.as<int32_t>();
                p.T               = 21u;
                p.n_head_q        = nHQ;
                p.n_head_kv       = nHKV;
                p.head_dim        = D;
                p.n_kv            = nKV;
                p.q_pos_base      = nKV - 21u;
                p.causal          = true;
                p.k_dtype         = kt;
                p.v_dtype         = vt;

                REQUIRE(launch_paged_attention(stream, p).ok());
                REQUIRE(stream.synchronize().ok());

                std::vector<float> ref(21u * nHQ * D, 0.0f);
                REQUIRE(cpu_reference_paged_attention(
                    h_q_pre, fx.h_k_pool, fx.h_v_pool, {}, fx.block_table, {},
                    21u, nHQ, nHKV, D, nKV, nKV - 21u, 0u, 0u, 0.0f, true, kt, vt, ref).ok());

                const float err = max_abs_diff_f32(download_vec<float>(d_out_pre, 21u * nHQ * D), ref);
                CHECK_MESSAGE(err < 1e-3f,
                              "prefill (" << kv_dtype_name(kt) << "," << kv_dtype_name(vt) << ") err=" << err);
            }

            ++pairs_tested;
        }
    }
    CHECK(pairs_tested == 36u);
}

// ---------------------------------------------------------------------------
// 4. Paged FlashAttention Adversarial Matrix: n_kv, SWA Ring, GQA=16, Gate, Non-Causal, DFS Tree Mask
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Paged FlashAttention adversarial n_kv, Muse GQA=16, SWA ring, fused gate, non-causal, DFS tree mask") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    uint32_t rng = 0x44556677u;

    // A) Adversarial n_kv in {1, 15, 16, 17, 63, 64, 65, 1024, 3584} with Muse GQA=16 (32Q/2KV) + fused sigmoid gate!
    {
        constexpr uint32_t nHQ  = 32u;
        constexpr uint32_t nHKV = 2u;
        constexpr uint32_t D    = 128u;
        constexpr uint32_t kMaxKv = 3584u;

        auto fx = build_paged_kv_fixture(dev_id, kMaxKv, nHKV, D, KvDtype::Q8, KvDtype::Q4, 0xABCDu);
        std::vector<uint16_t> h_q(nHQ * D), h_gate(nHQ * D);
        for (auto& x : h_q)    x = f32_to_f16(rand_f32(rng, 1.0f));
        for (auto& x : h_gate) x = f32_to_f16(rand_f32(rng, 2.5f));

        auto d_q    = upload_vec(dev_id, h_q);
        auto d_gate = upload_vec(dev_id, h_gate);
        auto d_o32  = HipDeviceBuffer::allocate(nHQ * D * sizeof(float), dev_id).value();
        auto d_o16  = HipDeviceBuffer::allocate(nHQ * D * sizeof(uint16_t), dev_id).value();

        const size_t sc_bytes = paged_attention_required_scratch_bytes(1u, nHQ, D, kMaxKv);
        REQUIRE(sc_bytes > 0u);
        auto d_scratch = HipDeviceBuffer::allocate(sc_bytes, dev_id).value();

        for (uint32_t n_kv : {1u, 15u, 16u, 17u, 63u, 64u, 65u, 1024u, 3584u}) {
            PagedAttentionParams p{};
            p.q_f16           = d_q.data();
            p.k_pool          = fx.d_k_pool.data();
            p.v_pool          = fx.d_v_pool.data();
            p.gate_f16_opt    = d_gate.data();
            p.out_f16         = d_o16.data();
            p.out_f32         = d_o32.as<float>();
            p.block_table_dev = fx.d_bt.as<int32_t>();
            p.scratch         = d_scratch.data();
            p.scratch_bytes   = sc_bytes;
            p.T               = 1u;
            p.n_head_q        = nHQ;
            p.n_head_kv       = nHKV;
            p.head_dim        = D;
            p.n_kv            = n_kv;
            p.q_pos_base      = n_kv - 1u;
            p.causal          = true;
            p.k_dtype         = KvDtype::Q8;
            p.v_dtype         = KvDtype::Q4;

            REQUIRE(launch_paged_attention(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            std::vector<float> ref(nHQ * D, 0.0f);
            REQUIRE(cpu_reference_paged_attention(
                h_q, fx.h_k_pool, fx.h_v_pool, h_gate, fx.block_table, {},
                1u, nHQ, nHKV, D, n_kv, n_kv - 1u, 0u, 0u, 0.0f, true, KvDtype::Q8, KvDtype::Q4, ref).ok());

            const auto gpu_o32 = download_vec<float>(d_o32, nHQ * D);
            const auto gpu_o16 = download_vec<uint16_t>(d_o16, nHQ * D);
            CHECK_MESSAGE(max_abs_diff_f32(gpu_o32, ref) < 1e-3f, "Muse GQA=16 n_kv=" << n_kv);
            std::vector<uint16_t> ref16(nHQ * D);
            for (size_t i = 0; i < ref.size(); ++i) ref16[i] = f32_to_f16(ref[i]);
            CHECK_MESSAGE(max_abs_diff_f16(gpu_o16, ref16) < 4e-3f, "Muse GQA=16 f16 n_kv=" << n_kv);
        }

        // 10x back-to-back bit-determinism on split-KV long-context (n_kv = 3584)
        PagedAttentionParams det_p{};
        det_p.q_f16           = d_q.data();
        det_p.k_pool          = fx.d_k_pool.data();
        det_p.v_pool          = fx.d_v_pool.data();
        det_p.gate_f16_opt    = d_gate.data();
        det_p.out_f32         = d_o32.as<float>();
        det_p.block_table_dev = fx.d_bt.as<int32_t>();
        det_p.scratch         = d_scratch.data();
        det_p.scratch_bytes   = sc_bytes;
        det_p.T               = 1u;
        det_p.n_head_q        = nHQ;
        det_p.n_head_kv       = nHKV;
        det_p.head_dim        = D;
        det_p.n_kv            = kMaxKv;
        det_p.q_pos_base      = kMaxKv - 1u;
        det_p.causal          = true;
        det_p.k_dtype         = KvDtype::Q8;
        det_p.v_dtype         = KvDtype::Q4;

        REQUIRE(launch_paged_attention(stream, det_p).ok());
        REQUIRE(stream.synchronize().ok());
        const auto first_run = download_vec<float>(d_o32, nHQ * D);
        for (int iter = 0; iter < 10; ++iter) {
            REQUIRE(launch_paged_attention(stream, det_p).ok());
            REQUIRE(stream.synchronize().ok());
            const auto run_i = download_vec<float>(d_o32, nHQ * D);
            CHECK(std::memcmp(first_run.data(), run_i.data(), first_run.size() * sizeof(float)) == 0);
        }
    }

    // B) Wrapped SWA ring (swa_window = 64, swa_ring_blocks = 5, at pos = 200 -> n_kv = 201) + head_dim=256
    {
        constexpr uint32_t nHQ  = 4u;
        constexpr uint32_t nHKV = 2u;
        constexpr uint32_t D    = 256u;
        constexpr uint32_t nKV  = 201u;
        constexpr uint32_t swa  = 64u;
        constexpr uint32_t ring = 5u; // ceil(64/16) + 1 = 5 physical blocks

        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::Fp8, KvDtype::Q6, 0x51A0u, ring);
        std::vector<uint16_t> h_q(nHQ * D);
        for (auto& x : h_q) x = f32_to_f16(rand_f32(rng, 1.0f));
        auto d_q   = upload_vec(dev_id, h_q);
        auto d_out = HipDeviceBuffer::allocate(nHQ * D * sizeof(float), dev_id).value();

        PagedAttentionParams p{};
        p.q_f16           = d_q.data();
        p.k_pool          = fx.d_k_pool.data();
        p.v_pool          = fx.d_v_pool.data();
        p.out_f32         = d_out.as<float>();
        p.block_table_dev = fx.d_bt.as<int32_t>();
        p.T               = 1u;
        p.n_head_q        = nHQ;
        p.n_head_kv       = nHKV;
        p.head_dim        = D;
        p.n_kv            = nKV;
        p.q_pos_base      = 200u;
        p.swa_window      = swa;
        p.swa_ring_blocks = ring;
        p.causal          = true;
        p.k_dtype         = KvDtype::Fp8;
        p.v_dtype         = KvDtype::Q6;

        REQUIRE(launch_paged_attention(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref(nHQ * D, 0.0f);
        REQUIRE(cpu_reference_paged_attention(
            h_q, fx.h_k_pool, fx.h_v_pool, {}, fx.block_table, {},
            1u, nHQ, nHKV, D, nKV, 200u, swa, ring, 0.0f, true, KvDtype::Fp8, KvDtype::Q6, ref).ok());
        CHECK(max_abs_diff_f32(download_vec<float>(d_out, nHQ * D), ref) < 1e-3f);
    }

    // C) Non-causal attention (causal = false for DFlash2, 32Q/8KV, D=64, T=16 decode & T=25 prefill) + gated prefill
    {
        constexpr uint32_t nHQ  = 32u;
        constexpr uint32_t nHKV = 8u;
        constexpr uint32_t D    = 64u;
        constexpr uint32_t nKV  = 48u;
        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::F16, KvDtype::F16, 0xDF12u);

        for (uint32_t T : {16u, 25u}) {
            std::vector<uint16_t> h_q(T * nHQ * D), h_gate(T * nHQ * D);
            for (auto& x : h_q)    x = f32_to_f16(rand_f32(rng, 1.0f));
            for (auto& x : h_gate) x = f32_to_f16(rand_f32(rng, 2.0f));
            auto d_q    = upload_vec(dev_id, h_q);
            auto d_gate = upload_vec(dev_id, h_gate);
            auto d_out  = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();

            PagedAttentionParams p{};
            p.q_f16           = d_q.data();
            p.k_pool          = fx.d_k_pool.data();
            p.v_pool          = fx.d_v_pool.data();
            p.gate_f16_opt    = d_gate.data();
            p.out_f32         = d_out.as<float>();
            p.block_table_dev = fx.d_bt.as<int32_t>();
            p.T               = T;
            p.n_head_q        = nHQ;
            p.n_head_kv       = nHKV;
            p.head_dim        = D;
            p.n_kv            = nKV;
            p.q_pos_base      = 0u;
            p.causal          = false;
            p.k_dtype         = KvDtype::F16;
            p.v_dtype         = KvDtype::F16;

            REQUIRE(launch_paged_attention(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            std::vector<float> ref(T * nHQ * D, 0.0f);
            REQUIRE(cpu_reference_paged_attention(
                h_q, fx.h_k_pool, fx.h_v_pool, h_gate, fx.block_table, {},
                T, nHQ, nHKV, D, nKV, 0u, 0u, 0u, 0.0f, false, KvDtype::F16, KvDtype::F16, ref).ok());
            CHECK(max_abs_diff_f32(download_vec<float>(d_out, T * nHQ * D), ref) < 1e-3f);
        }
    }

    // D) DFS 15-node padded T=16 tree mask via StepParams (slot 15 is padded dummy with mask=0 -> zero NaN!)
    {
        constexpr uint32_t T        = 16u;
        constexpr uint32_t nHQ      = 8u;
        constexpr uint32_t nHKV     = 2u;
        constexpr uint32_t D        = 128u;
        constexpr uint32_t nPrefix  = 37u;
        constexpr uint32_t nKV      = nPrefix + T;

        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::Q6, KvDtype::Q5, 0xDF50u);
        std::vector<uint16_t> h_q(T * nHQ * D);
        for (auto& x : h_q) x = f32_to_f16(rand_f32(rng, 1.0f));
        auto d_q   = upload_vec(dev_id, h_q);
        auto d_out = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();

        // Build 15-node DFS tree parent array + ancestor bitmasks; node 15 is padded dummy (mask=0)
        const std::vector<int32_t> parents = {-1, 0, 1, 2, 3, 2, 5, 1, 7, 8, 0, 10, 11, 10, 13, -2};
        std::vector<uint32_t> tmask(T, 0u);
        for (uint32_t i = 0u; i < 15u; ++i) {
            int32_t cur = static_cast<int32_t>(i);
            while (cur >= 0) {
                tmask[i] |= (1u << static_cast<uint32_t>(cur));
                cur = parents[static_cast<size_t>(cur)];
            }
        }
        tmask[15] = 0u; // Padded dummy slot!
        auto d_tmask = upload_vec(dev_id, tmask);

        auto sp = StepParamsBuffer::create(dev_id, true).value();
        sp.host_ptr()->n_kv               = nKV;
        sp.host_ptr()->pos                = nPrefix;
        sp.host_ptr()->kv_block_table_dev = fx.d_bt.as<int32_t>();
        sp.host_ptr()->tree_mask_dev      = d_tmask.as<uint32_t>();
        REQUIRE(sp.upload_async(stream).ok());

        PagedAttentionParams p{};
        p.q_f16           = d_q.data();
        p.k_pool          = fx.d_k_pool.data();
        p.v_pool          = fx.d_v_pool.data();
        p.out_f32         = d_out.as<float>();
        p.step_params_dev = sp.device_ptr();
        p.T               = T;
        p.n_head_q        = nHQ;
        p.n_head_kv       = nHKV;
        p.head_dim        = D;
        p.causal          = true;
        p.k_dtype         = KvDtype::Q6;
        p.v_dtype         = KvDtype::Q5;

        REQUIRE(launch_paged_attention(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref(T * nHQ * D, 0.0f);
        REQUIRE(cpu_reference_paged_attention(
            h_q, fx.h_k_pool, fx.h_v_pool, {}, fx.block_table, tmask,
            T, nHQ, nHKV, D, nKV, nPrefix, 0u, 0u, 0.0f, true, KvDtype::Q6, KvDtype::Q5, ref).ok());

        const auto gpu_out = download_vec<float>(d_out, T * nHQ * D);
        CHECK(max_abs_diff_f32(gpu_out, ref) < 1e-3f);
    }
}

// ---------------------------------------------------------------------------
// 5. k_kv_compact_tail Across Block-Boundary Crossings (Bit-Exact!)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: k_kv_compact_tail crosses BLOCK_SIZE=16 boundaries bit-exactly for multiple (K_T, V_T) pairs") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t nHKV     = 4u;
    constexpr uint32_t D        = 128u;
    constexpr uint32_t baseSlot = 13u;
    constexpr uint32_t nKV      = baseSlot + 16u; // Spans logical blocks 0 (13..15) and 1 (16..28)
    const std::vector<int32_t> accepted_slots = {0, 4, 9, 14}; // 13->13, 17(blk1)->14(blk0), 22(blk1)->15(blk0), 27(blk1)->16(blk1)

    auto d_acc = upload_vec(dev_id, accepted_slots);

    const std::array<std::pair<KvDtype, KvDtype>, 4> pairs = {{
        {KvDtype::F16, KvDtype::F16},
        {KvDtype::Fp8, KvDtype::Q8},
        {KvDtype::Q6,  KvDtype::Q5},
        {KvDtype::Q4,  KvDtype::Q4},
    }};

    for (size_t i = 0; i < pairs.size(); ++i) {
        const KvDtype kt = pairs[i].first;
        const KvDtype vt = pairs[i].second;
        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, kt, vt, 0xC000u + static_cast<uint32_t>(i));

        // CPU reference compaction
        REQUIRE(cpu_reference_kv_compact_tail(
            fx.h_k_pool, fx.h_v_pool, fx.block_table, accepted_slots, baseSlot, nHKV, D, 0u, kt, vt).ok());

        // GPU single-launch compaction
        KvCompactTailParams p{};
        p.k_pool             = fx.d_k_pool.data();
        p.v_pool             = fx.d_v_pool.data();
        p.block_table_dev    = fx.d_bt.as<int32_t>();
        p.accepted_slots_dev = d_acc.as<int32_t>();
        p.base_slot          = baseSlot;
        p.accepted_count     = static_cast<uint32_t>(accepted_slots.size());
        p.n_head_kv          = nHKV;
        p.head_dim           = D;
        p.k_dtype            = kt;
        p.v_dtype            = vt;

        REQUIRE(launch_kv_compact_tail(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        const auto gpu_k = download_vec<uint8_t>(fx.d_k_pool, fx.h_k_pool.size());
        const auto gpu_v = download_vec<uint8_t>(fx.d_v_pool, fx.h_v_pool.size());
        CHECK(std::memcmp(gpu_k.data(), fx.h_k_pool.data(), fx.h_k_pool.size()) == 0);
        CHECK(std::memcmp(gpu_v.data(), fx.h_v_pool.data(), fx.h_v_pool.size()) == 0);
    }
}

// ---------------------------------------------------------------------------
// 6. k_tp_add_peer, k_apply_grammar_bitmask, k_tp_vtopk (V=202048, 1/2/4 Ranks) & k_gpu_dfs_reject_sample
// ---------------------------------------------------------------------------
TEST_CASE("GPU: tp_add_peer, grammar bitmask, split-row tp_vtopk (V=202048, 1/2/4 ranks), and CoherentMailbox DFS sampler") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    uint32_t rng = 0x778899AAu;

    // A) tp_add_peer: N=2 fast direct FP16 with post_norm + residual, AND N=4 pointer-table FP32
    {
        constexpr uint32_t T = 8u;
        constexpr uint32_t H = 2048u;
        std::vector<uint16_t> h0(T * H), h1(T * H);
        std::vector<float>    res(T * H), pw(H);
        for (size_t i = 0; i < T * H; ++i) {
            h0[i]  = f32_to_f16(rand_f32(rng, 2.0f));
            h1[i]  = f32_to_f16(rand_f32(rng, 2.0f));
            res[i] = rand_f32(rng, 3.0f);
        }
        for (float& w : pw) w = 0.8f + rand_f32(rng, 0.4f);

        auto d_h0  = upload_vec(dev_id, h0);
        auto d_h1  = upload_vec(dev_id, h1);
        auto d_res = upload_vec(dev_id, res);
        auto d_pw  = upload_vec(dev_id, pw);
        auto d_o16 = HipDeviceBuffer::allocate(T * H * sizeof(uint16_t), dev_id).value();

        TpAddPeerParams p{};
        p.local_partial_dev = d_h0.data();
        p.peer_partial_dev  = d_h1.data();
        p.post_norm_w_f32   = d_pw.as<float>();
        p.residual_f32      = d_res.as<float>();
        p.out_f16           = d_o16.data();
        p.world_size        = 2u;
        p.T                 = T;
        p.H                 = H;
        p.rms_eps           = 1e-6f;
        p.inputs_are_fp16   = true;
        REQUIRE(launch_tp_add_peer(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float>    ref_res = res;
        std::vector<uint16_t> ref_o16(T * H);
        const std::array<const uint16_t*, 2> ptrs = {h0.data(), h1.data()};
        cpu_reference_tp_add_peer({}, ptrs, pw, ref_res, {}, ref_o16, T, H, 1e-6f);
        CHECK(max_abs_diff_f32(download_vec<float>(d_res, T * H), ref_res) < 1e-4f);
        CHECK(max_abs_diff_f16(download_vec<uint16_t>(d_o16, T * H), ref_o16) < 4e-3f);

        // N=4 pointer table FP32 without post-norm
        std::array<std::vector<float>, 4> r_vecs;
        std::array<HipDeviceBuffer, 4>    r_bufs;
        std::vector<const void*>          h_ptrs(4u);
        std::array<const float*, 4>       ref_ptrs{};
        for (size_t r = 0; r < 4u; ++r) {
            r_vecs[r].resize(T * H);
            for (float& v : r_vecs[r]) v = rand_f32(rng, 1.5f);
            r_bufs[r]   = upload_vec(dev_id, r_vecs[r]);
            h_ptrs[r]   = r_bufs[r].data();
            ref_ptrs[r] = r_vecs[r].data();
        }
        auto d_ptrs = upload_vec(dev_id, h_ptrs);
        auto d_o32  = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id).value();

        TpAddPeerParams p4{};
        p4.peer_ptrs_dev   = d_ptrs.as<const void*>();
        p4.out_f32         = d_o32.as<float>();
        p4.world_size      = 4u;
        p4.T               = T;
        p4.H               = H;
        p4.inputs_are_fp16 = false;
        REQUIRE(launch_tp_add_peer(stream, p4).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref_o32(T * H, 0.0f);
        cpu_reference_tp_add_peer(ref_ptrs, {}, {}, {}, ref_o32, {}, T, H, 1e-6f);
        CHECK(max_abs_diff_f32(download_vec<float>(d_o32, T * H), ref_o32) < 1e-5f);
    }

    // B) Grammar bitmask (split-row offset + dynamic StepParams skip + degenerate all-zero mask)
    {
        constexpr uint32_t T          = 3u;
        constexpr uint32_t vocabTotal = 4096u;
        constexpr uint32_t vocabOff   = 2048u;
        constexpr uint32_t vocabLocal = 2048u;
        constexpr uint32_t words      = vocabTotal / 32u;

        std::vector<float> h_logits(T * vocabLocal);
        for (float& v : h_logits) v = rand_f32(rng, 8.0f);
        std::vector<uint32_t> h_mask(T * words, 0u);
        for (uint32_t w = 0u; w < words; ++w) {
            h_mask[0u * words + w] = 0x55AA33CCu; // Row 0: normal mask
            h_mask[1u * words + w] = 0x00000000u; // Row 1: degenerate all-zero mask -> preserved!
            h_mask[2u * words + w] = (w == 70u) ? 0x00000005u : 0u; // Row 2: sparse mask
        }

        auto d_logits = upload_vec(dev_id, h_logits);
        auto d_mask   = upload_vec(dev_id, h_mask);
        auto sp       = StepParamsBuffer::create(dev_id, true).value();

        // use_grammar_mask == 0 -> must not modify logits!
        sp.host_ptr()->use_grammar_mask = 0u;
        sp.host_ptr()->grammar_mask_dev = d_mask.as<uint32_t>();
        REQUIRE(sp.upload_async(stream).ok());

        GrammarBitmaskParams gp{};
        gp.logits_f32           = d_logits.as<float>();
        gp.step_params_dev      = sp.device_ptr();
        gp.T                    = T;
        gp.vocab_local          = vocabLocal;
        gp.vocab_offset         = vocabOff;
        gp.vocab_total          = vocabTotal;
        gp.bitmask_stride_words = words;
        REQUIRE(launch_apply_grammar_bitmask(stream, gp).ok());
        REQUIRE(stream.synchronize().ok());
        CHECK(std::memcmp(download_vec<float>(d_logits, T * vocabLocal).data(),
                          h_logits.data(), h_logits.size() * sizeof(float)) == 0);

        // use_grammar_mask == 1 -> matches CPU reference bit-for-bit!
        sp.host_ptr()->use_grammar_mask = 1u;
        REQUIRE(sp.upload_async(stream).ok());
        REQUIRE(launch_apply_grammar_bitmask(stream, gp).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref = h_logits;
        cpu_reference_apply_grammar_bitmask(ref, h_mask, T, vocabLocal, vocabOff, vocabTotal, words);
        const auto gpu = download_vec<float>(d_logits, T * vocabLocal);
        CHECK(std::memcmp(gpu.data(), ref.data(), ref.size() * sizeof(float)) == 0);
    }

    // C) Split-row tp_vtopk on V = 202048 (single-GPU + 2-rank & 4-rank merge + 10x bit-determinism)
    {
        constexpr uint32_t T = 4u;
        constexpr uint32_t V = 202048u; // Full Muse-Glimmer / Qwen4 vocab size!
        constexpr uint32_t K = 256u;

        std::vector<float> h_logits(static_cast<size_t>(T) * V);
        for (size_t i = 0; i < h_logits.size(); ++i) {
            h_logits[i] = rand_f32(rng, 10.0f);
        }
        // Inject exact ties across different rank shards to verify lowest-ID tie breaking!
        for (uint32_t t = 0u; t < T; ++t) {
            float* row = h_logits.data() + static_cast<size_t>(t) * V;
            row[17]      = 25.0f;
            row[50512]   = 25.0f;
            row[101024]  = 25.0f;
            row[199999]  = 25.0f;
            row[42]      = 26.5f + static_cast<float>(t);
            row[150000]  = -std::numeric_limits<float>::infinity();
        }

        // Exact CPU reference across full 202048 vocab
        std::vector<VTopKRow> cpu_ref(T);
        for (uint32_t t = 0u; t < T; ++t) {
            cpu_ref[t] = cpu_reference_vtopk_local_row(
                std::span<const float>(h_logits.data() + static_cast<size_t>(t) * V, V), 0u, K);
        }

        // C1) Single-GPU full V=202048 + 10x bit-determinism
        auto d_full = upload_vec(dev_id, h_logits);
        auto d_out1 = HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value();
        const size_t sc1 = vtopk_local_required_scratch_bytes(T, V);
        auto d_sc1  = HipDeviceBuffer::allocate(sc1, dev_id).value();

        VTopKLocalParams vp1{};
        vp1.logits_f32    = d_full.as<float>();
        vp1.out_rows_dev  = d_out1.as<VTopKRow>();
        vp1.scratch       = d_sc1.data();
        vp1.scratch_bytes = sc1;
        vp1.T             = T;
        vp1.vocab_local   = V;
        vp1.vocab_offset  = 0u;
        vp1.k             = K;
        REQUIRE(launch_tp_vtopk_local(stream, vp1).ok());
        REQUIRE(stream.synchronize().ok());

        const auto gpu1 = download_vec<VTopKRow>(d_out1, T);
        for (uint32_t t = 0u; t < T; ++t) {
            CHECK(gpu1[t].k == K);
            CHECK(gpu1[t].max_logit == cpu_ref[t].max_logit);
            CHECK(gpu1[t].lse == doctest::Approx(cpu_ref[t].lse).epsilon(1e-4f));
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(gpu1[t].ids[i] == cpu_ref[t].ids[i]);
                CHECK(gpu1[t].logits[i] == cpu_ref[t].logits[i]);
            }
        }

        // 10x back-to-back bit-determinism on V=202048
        for (int iter = 0; iter < 10; ++iter) {
            REQUIRE(launch_tp_vtopk_local(stream, vp1).ok());
            REQUIRE(stream.synchronize().ok());
            const auto run_i = download_vec<VTopKRow>(d_out1, T);
            CHECK(std::memcmp(gpu1.data(), run_i.data(), T * sizeof(VTopKRow)) == 0);
        }

        // C2) 2-rank & 4-rank split-row merge on V=202048
        for (uint32_t world : {2u, 4u}) {
            const uint32_t shard_v = V / world;
            REQUIRE(shard_v * world == V);
            std::vector<HipDeviceBuffer> shard_logits;
            std::vector<HipDeviceBuffer> shard_rows;
            std::vector<const VTopKRow*> row_ptrs(world);
            const size_t sc_shard = vtopk_local_required_scratch_bytes(T, shard_v);
            auto d_sc_shard = HipDeviceBuffer::allocate(std::max<size_t>(sc_shard, 256u), dev_id).value();

            for (uint32_t r = 0u; r < world; ++r) {
                std::vector<float> sbuf(static_cast<size_t>(T) * shard_v);
                for (uint32_t t = 0u; t < T; ++t) {
                    std::memcpy(
                        sbuf.data() + static_cast<size_t>(t) * shard_v,
                        h_logits.data() + static_cast<size_t>(t) * V + static_cast<size_t>(r) * shard_v,
                        shard_v * sizeof(float));
                }
                shard_logits.push_back(upload_vec(dev_id, sbuf));
                shard_rows.push_back(HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value());
                row_ptrs[r] = shard_rows.back().as<VTopKRow>();

                VTopKLocalParams lp{};
                lp.logits_f32    = shard_logits.back().as<float>();
                lp.out_rows_dev  = shard_rows.back().as<VTopKRow>();
                lp.scratch       = d_sc_shard.data();
                lp.scratch_bytes = sc_shard;
                lp.T             = T;
                lp.vocab_local   = shard_v;
                lp.vocab_offset  = r * shard_v;
                lp.k             = 128u;
                REQUIRE(launch_tp_vtopk_local(stream, lp).ok());
            }

            auto d_row_ptrs = upload_vec(dev_id, row_ptrs);
            auto d_merged   = HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value();
            VTopKMergeRanksParams mp{};
            mp.rank_rows_dev = d_row_ptrs.as<const VTopKRow*>();
            mp.out_rows_dev  = d_merged.as<VTopKRow>();
            mp.world_size    = world;
            mp.T             = T;
            mp.k             = 128u;
            REQUIRE(launch_tp_vtopk_merge_ranks(stream, mp).ok());
            REQUIRE(stream.synchronize().ok());

            const auto gpu_merged = download_vec<VTopKRow>(d_merged, T);
            for (uint32_t t = 0u; t < T; ++t) {
                CHECK(gpu_merged[t].k == 128u);
                CHECK(gpu_merged[t].max_logit == cpu_ref[t].max_logit);
                CHECK(gpu_merged[t].lse == doctest::Approx(cpu_ref[t].lse).epsilon(1e-4f));
                for (uint32_t i = 0u; i < 128u; ++i) {
                    CHECK(gpu_merged[t].ids[i] == cpu_ref[t].ids[i]);
                    CHECK(gpu_merged[t].logits[i] == cpu_ref[t].logits[i]);
                }
            }
        }
    }

    // D) On-GPU DFS Rejection + Gumbel-Max Sampler via CoherentMailbox (ZERO hipStreamSynchronize!)
    {
        constexpr uint32_t T = 6u;
        auto make_row = [](std::initializer_list<std::pair<int32_t, float>> items) {
            VTopKRow r{};
            r.k = static_cast<uint32_t>(items.size());
            double m = -1e30;
            uint32_t idx = 0u;
            for (auto [id, l] : items) {
                r.ids[idx]    = id;
                r.logits[idx] = l;
                m             = std::max(m, static_cast<double>(l));
                ++idx;
            }
            double s = 0.0;
            for (uint32_t i = 0u; i < r.k; ++i) s += std::exp(static_cast<double>(r.logits[i]) - m);
            r.max_logit = static_cast<float>(m);
            r.sum_exp   = static_cast<float>(s);
            r.lse       = static_cast<float>(m + std::log(s));
            return r;
        };

        // DFS tree: 0 -> 1(100) -> 2(200) -> 3(300); 0 -> 4(400) -> 5(500)
        std::vector<VTopKRow> h_rows(T);
        h_rows[0] = make_row({{100, 6.0f}, {400, 5.5f}, {700, 3.0f}, {800, 2.0f}, {900, 1.0f}});
        h_rows[1] = make_row({{200, 7.0f}, {201, 4.0f}, {202, 2.0f}});
        h_rows[2] = make_row({{300, 7.0f}, {301, 7.0f}, {302, 1.0f}}); // Exact tie: 300 < 301 wins!
        h_rows[3] = make_row({{999, 8.0f}, {998, 2.0f}});
        h_rows[4] = make_row({{500, 6.5f}, {501, 4.0f}});
        h_rows[5] = make_row({{888, 9.0f}, {887, 3.0f}});

        const std::vector<int32_t> h_dtoks   = {0, 100, 200, 300, 400, 500};
        const std::vector<int32_t> h_parents = {-1, 0, 1, 2, 0, 4};
        const std::vector<float>   h_dprobs  = {1.0f, 0.5f, 0.5f, 0.5f, 0.4f, 0.5f};
        const std::vector<int32_t> h_hist    = {100, 100, 700};

        auto d_rows    = upload_vec(dev_id, h_rows);
        auto d_dtoks   = upload_vec(dev_id, h_dtoks);
        auto d_parents = upload_vec(dev_id, h_parents);
        auto d_dprobs  = upload_vec(dev_id, h_dprobs);
        auto d_hist    = upload_vec(dev_id, h_hist);
        auto mb        = CoherentMailboxBuffer::create().value();
        mb.reset_seq(0u);

        auto verify_case = [&](uint64_t seq, float temp, int32_t top_k, float top_p, float min_p,
                               float rep_pen, float pres_pen, float freq_pen,
                               uint64_t seed, uint64_t counter, bool use_hist) {
            DfsSampleParams sp{};
            sp.vtopk_dev          = d_rows.as<VTopKRow>();
            sp.draft_tokens_dev   = d_dtoks.as<int32_t>();
            sp.tree_parent_dev    = d_parents.as<int32_t>();
            sp.draft_probs_dev    = d_dprobs.as<float>();
            sp.history_tokens_dev = use_hist ? d_hist.as<int32_t>() : nullptr;
            sp.mailbox_dev        = mb.device_ptr();
            sp.step_seq           = seq;
            sp.T                  = T;
            sp.n_nodes            = T;
            sp.history_len        = use_hist ? static_cast<uint32_t>(h_hist.size()) : 0u;
            sp.temperature        = temp;
            sp.top_k              = top_k;
            sp.top_p              = top_p;
            sp.min_p              = min_p;
            sp.repeat_penalty     = rep_pen;
            sp.presence_penalty   = pres_pen;
            sp.frequency_penalty  = freq_pen;
            sp.rng_seed           = seed;
            sp.rng_counter        = counter;

            REQUIRE(launch_gpu_dfs_reject_sample(stream, sp).ok());
            // ZERO hipStreamSynchronize! CoherentMailbox lock-free wait with non-blocking WDDM flush!
            REQUIRE(mb.wait_for_seq(seq, std::chrono::milliseconds(5000), &stream).ok());

            CpuDfsSampleConfig cfg{};
            cfg.step_seq          = seq;
            cfg.n_nodes           = T;
            cfg.temperature       = temp;
            cfg.top_k             = top_k;
            cfg.top_p             = top_p;
            cfg.min_p             = min_p;
            cfg.repeat_penalty    = rep_pen;
            cfg.presence_penalty  = pres_pen;
            cfg.frequency_penalty = freq_pen;
            cfg.rng_seed          = seed;
            cfg.rng_counter       = counter;
            const auto ref = cpu_reference_dfs_reject_sample(
                h_rows, h_dtoks, h_parents, h_dprobs,
                use_hist ? std::span<const int32_t>(h_hist) : std::span<const int32_t>{}, cfg);

            const CoherentMailbox* got = mb.host_ptr();
            CHECK(got->completed_seq == ref.completed_seq);
            CHECK(got->accepted_count == ref.accepted_count);
            CHECK(got->next_anchor_id == ref.next_anchor_id);
            for (uint32_t i = 0u; i < ref.accepted_count; ++i) {
                CHECK(got->accepted_tokens[i] == ref.accepted_tokens[i]);
                CHECK(got->accepted_slots[i] == ref.accepted_slots[i]);
            }
        };

        // 1. Greedy primary spine acceptance (with tie-breaking 300 < 301) -> slots [0,1,2,3], tokens [100,200,300,999]
        verify_case(1u, 0.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0ull, 0ull, false);
        CHECK(mb.host_ptr()->accepted_count == 4u);
        CHECK(mb.host_ptr()->accepted_tokens[3] == 999);

        // 2. Greedy side-branch acceptance via repeat/presence/frequency penalty on token 100 -> slots [0,4,5], tokens [400,500,888]
        verify_case(2u, 0.0f, 0, 1.0f, 0.0f, 1.8f, 0.4f, 0.2f, 0ull, 0ull, true);
        CHECK(mb.host_ptr()->accepted_count == 3u);
        CHECK(mb.host_ptr()->accepted_slots[1] == 4);
        CHECK(mb.host_ptr()->accepted_tokens[2] == 888);

        // 3. Stochastic exact-LSE (temp=1.0) across multiple Philox counters
        for (uint64_t ctr = 0u; ctr < 6u; ++ctr) {
            verify_case(3u + ctr, 1.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0xCAFEBABEull, ctr, false);
        }

        // 4. Stochastic with temperature + top_k + top_p + min_p + penalties across multiple Philox counters
        for (uint64_t ctr = 0u; ctr < 6u; ++ctr) {
            verify_case(10u + ctr, 0.85f, 4, 0.92f, 0.05f, 1.25f, 0.2f, 0.1f, 0x1337C0DEull, ctr, true);
        }

        // 5. Deterministic multi-branch tree (draft_probs == 1.0f and nullptr) GPU == CPU exact parity
        {
            const std::vector<float> h_det_probs(T, 1.0f);
            auto d_det_probs = upload_vec(dev_id, h_det_probs);
            for (bool pass_null : {false, true}) {
                for (uint64_t ctr = 0u; ctr < 8u; ++ctr) {
                    const uint64_t seq = (pass_null ? 30u : 20u) + ctr;
                    DfsSampleParams sp{};
                    sp.vtopk_dev          = d_rows.as<VTopKRow>();
                    sp.draft_tokens_dev   = d_dtoks.as<int32_t>();
                    sp.tree_parent_dev    = d_parents.as<int32_t>();
                    sp.draft_probs_dev    = pass_null ? nullptr : d_det_probs.as<float>();
                    sp.mailbox_dev        = mb.device_ptr();
                    sp.step_seq           = seq;
                    sp.T                  = T;
                    sp.n_nodes            = T;
                    sp.temperature        = pass_null ? 0.9f : 1.0f;
                    sp.top_k              = pass_null ? 4 : 0;
                    sp.top_p              = pass_null ? 0.95f : 1.0f;
                    sp.min_p              = pass_null ? 0.05f : 0.0f;
                    sp.rng_seed           = 0xBEEF2026ull;
                    sp.rng_counter        = ctr;

                    REQUIRE(launch_gpu_dfs_reject_sample(stream, sp).ok());
                    REQUIRE(mb.wait_for_seq(seq, std::chrono::milliseconds(5000), &stream).ok());

                    CpuDfsSampleConfig cfg{};
                    cfg.step_seq    = seq;
                    cfg.n_nodes     = T;
                    cfg.temperature = sp.temperature;
                    cfg.top_k       = sp.top_k;
                    cfg.top_p       = sp.top_p;
                    cfg.min_p       = sp.min_p;
                    cfg.rng_seed    = sp.rng_seed;
                    cfg.rng_counter = sp.rng_counter;
                    const auto ref = cpu_reference_dfs_reject_sample(
                        h_rows, h_dtoks, h_parents,
                        pass_null ? std::span<const float>{} : std::span<const float>(h_det_probs),
                        {}, cfg);

                    const CoherentMailbox* got = mb.host_ptr();
                    CHECK(got->completed_seq == ref.completed_seq);
                    CHECK(got->accepted_count == ref.accepted_count);
                    CHECK(got->next_anchor_id == ref.next_anchor_id);
                    for (uint32_t i = 0u; i < ref.accepted_count; ++i) {
                        CHECK(got->accepted_tokens[i] == ref.accepted_tokens[i]);
                        CHECK(got->accepted_slots[i] == ref.accepted_slots[i]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Full Fused Chain HIP Graph vs. --no-graphs Bit-Exact Equivalence (20x Mutated StepParams Replays)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: HIP Graph vs --no-graphs bit-exact equivalence (memcmp == 0) across 20x mutated StepParams replays") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t T         = 4u;
    constexpr uint32_t H         = 512u;
    constexpr uint32_t nHQ       = 4u;
    constexpr uint32_t nHKV      = 2u;
    constexpr uint32_t D         = 128u;
    constexpr uint32_t V         = 4096u;
    constexpr uint32_t kMaxBlks  = 16u;
    constexpr uint32_t kReplays  = 20u;

    uint32_t rng = 0x99AABBCCu;

    // Static inputs shared identically by Graph run and Direct (--no-graphs) run
    std::vector<float>    h_res0(T * H), h_delta(T * H), h_pw(H), h_prew(H), h_qnw(D), h_knw(D), h_logits0(T * V);
    std::vector<uint16_t> h_q(T * nHQ * D), h_k(T * nHKV * D), h_v(T * nHKV * D), h_gate(T * nHQ * D);
    for (float& v : h_res0)    v = rand_f32(rng, 1.5f);
    for (float& v : h_delta)   v = rand_f32(rng, 1.0f);
    for (float& v : h_pw)      v = 0.9f + rand_f32(rng, 0.2f);
    for (float& v : h_prew)    v = 0.9f + rand_f32(rng, 0.2f);
    for (float& v : h_qnw)     v = 1.0f + rand_f32(rng, 0.2f);
    for (float& v : h_knw)     v = 1.0f + rand_f32(rng, 0.2f);
    for (float& v : h_logits0) v = rand_f32(rng, 8.0f);
    for (auto& x : h_q)        x = f32_to_f16(rand_f32(rng, 1.0f));
    for (auto& x : h_k)        x = f32_to_f16(rand_f32(rng, 1.0f));
    for (auto& x : h_v)        x = f32_to_f16(rand_f32(rng, 1.0f));
    for (auto& x : h_gate)     x = f32_to_f16(rand_f32(rng, 1.5f));

    const std::vector<int32_t> bt      = make_shuffled_block_table(kMaxBlks, 0xFACEu);
    const std::vector<int32_t> parents = {-1, 0, 1, 0};
    const std::vector<int32_t> dtoks   = {0, 10, 20, 30};
    const std::vector<uint32_t> tmask  = {0b0001u, 0b0011u, 0b0111u, 0b1001u};
    std::vector<uint32_t> gmask(V / 32u, 0x55555555u);
    gmask[0] |= (1u << 10u) | (1u << 20u) | (1u << 30u);

    const size_t k_pool_bytes = static_cast<size_t>(kv_block_bytes(KvDtype::Q8, nHKV, D) * kMaxBlks);
    const size_t v_pool_bytes = static_cast<size_t>(kv_block_bytes(KvDtype::Q4, nHKV, D) * kMaxBlks);
    const size_t attn_sc_b    = paged_attention_required_scratch_bytes(T, nHQ, D, kMaxBlks * kKvBlockSize, 4u);

    auto run_sequence = [&](bool use_graphs) {
        struct StepSnapshot {
            std::vector<float>    res;
            std::vector<float>    tap;
            std::vector<float>    attn;
            std::vector<VTopKRow> vtopk;
            CoherentMailbox       mb;
        };

        auto d_res     = upload_vec(dev_id, h_res0);
        auto d_delta   = upload_vec(dev_id, h_delta);
        auto d_pw      = upload_vec(dev_id, h_pw);
        auto d_prew    = upload_vec(dev_id, h_prew);
        auto d_tap     = upload_vec(dev_id, std::vector<float>(T * H, 0.0f));
        auto d_norm16  = HipDeviceBuffer::allocate(T * H * sizeof(uint16_t), dev_id).value();
        auto d_q       = upload_vec(dev_id, h_q);
        auto d_k       = upload_vec(dev_id, h_k);
        auto d_v       = upload_vec(dev_id, h_v);
        auto d_q_rot   = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(uint16_t), dev_id).value();
        auto d_gate    = upload_vec(dev_id, h_gate);
        auto d_qnw     = upload_vec(dev_id, h_qnw);
        auto d_knw     = upload_vec(dev_id, h_knw);
        auto d_k_pool  = upload_vec(dev_id, std::vector<uint8_t>(k_pool_bytes, 0u));
        auto d_v_pool  = upload_vec(dev_id, std::vector<uint8_t>(v_pool_bytes, 0u));
        auto d_attn    = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();
        auto d_attn_sc = HipDeviceBuffer::allocate(attn_sc_b, dev_id).value();
        auto d_logits  = upload_vec(dev_id, h_logits0);
        auto d_vtopk   = HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value();
        auto d_bt      = upload_vec(dev_id, bt);
        auto d_parents = upload_vec(dev_id, parents);
        auto d_dtoks   = upload_vec(dev_id, dtoks);
        auto d_tmask   = upload_vec(dev_id, tmask);
        auto d_gmask   = upload_vec(dev_id, gmask);
        // Dynamic penalty history tokens (populated when step % 4 == 2 to prove static HIP graphs
        // captured with zero penalties honor dynamic repeat/presence/frequency penalties & history_len!)
        const std::vector<int32_t> h_pen_hist = {
            dtoks[0], dtoks[1], dtoks[2], dtoks[3],
            dtoks[0], dtoks[0], 0, 1
        };
        auto d_pen_hist = upload_vec(dev_id, h_pen_hist);

        auto sp = StepParamsBuffer::create(dev_id, true).value();
        auto mb = CoherentMailboxBuffer::create().value();
        mb.reset_seq(0u);

        GraphCache cache(use_graphs);
        const GraphKey key{1u, T, 0u};

        auto record_chain = [&](HipStream& s) -> Status {
            MTurnParams mp{};
            mp.residual_f32    = d_res.as<float>();
            mp.delta_f32       = d_delta.as<float>();
            mp.post_norm_w_f32 = d_pw.as<float>();
            mp.tap_out_f32     = d_tap.as<float>();
            mp.pre_norm_w_f32  = d_prew.as<float>();
            mp.norm_out_f16    = d_norm16.data();
            mp.step_params_dev = sp.device_ptr();
            mp.T               = T;
            mp.H               = H;
            if (auto st = launch_m_turn(s, mp); !st.ok()) return st;

            QkvPrepParams qp{};
            qp.q_in_f16        = d_q.data();
            qp.k_in_f16        = d_k.data();
            qp.v_in_f16        = d_v.data();
            qp.q_out_f16       = d_q_rot.data();
            qp.k_pool          = d_k_pool.data();
            qp.v_pool          = d_v_pool.data();
            qp.q_norm_w_f32    = d_qnw.as<float>();
            qp.k_norm_w_f32    = d_knw.as<float>();
            qp.step_params_dev = sp.device_ptr();
            qp.T               = T;
            qp.n_head_q        = nHQ;
            qp.n_head_kv       = nHKV;
            qp.head_dim        = D;
            qp.k_dtype         = KvDtype::Q8;
            qp.v_dtype         = KvDtype::Q4;
            if (auto st = launch_qkv_prep(s, qp); !st.ok()) return st;

            PagedAttentionParams ap{};
            ap.q_f16               = d_q_rot.data();
            ap.k_pool              = d_k_pool.data();
            ap.v_pool              = d_v_pool.data();
            ap.gate_f16_opt        = d_gate.data();
            ap.out_f32             = d_attn.as<float>();
            ap.step_params_dev     = sp.device_ptr();
            ap.scratch             = d_attn_sc.data();
            ap.scratch_bytes       = attn_sc_b;
            ap.T                   = T;
            ap.n_head_q            = nHQ;
            ap.n_head_kv           = nHKV;
            ap.head_dim            = D;
            ap.max_n_kv_hint       = kMaxBlks * kKvBlockSize;
            ap.num_splits_override = 4u;
            ap.causal              = true;
            ap.k_dtype             = KvDtype::Q8;
            ap.v_dtype             = KvDtype::Q4;
            if (auto st = launch_paged_attention(s, ap); !st.ok()) return st;

            GrammarBitmaskParams gmp{};
            gmp.logits_f32      = d_logits.as<float>();
            gmp.step_params_dev = sp.device_ptr();
            gmp.T               = T;
            gmp.vocab_local     = V;
            gmp.vocab_offset    = 0u;
            gmp.vocab_total     = V;
            if (auto st = launch_apply_grammar_bitmask(s, gmp); !st.ok()) return st;

            VTopKLocalParams vp{};
            vp.logits_f32   = d_logits.as<float>();
            vp.out_rows_dev = d_vtopk.as<VTopKRow>();
            vp.T            = T;
            vp.vocab_local  = V;
            vp.vocab_offset = 0u;
            vp.k            = 128u;
            if (auto st = launch_tp_vtopk_local(s, vp); !st.ok()) return st;

            DfsSampleParams dsp{};
            dsp.vtopk_dev       = d_vtopk.as<VTopKRow>();
            dsp.step_params_dev = sp.device_ptr();
            dsp.T               = T;
            dsp.n_nodes         = T;
            return launch_gpu_dfs_reject_sample(s, dsp);
        };

        std::vector<StepSnapshot> snaps;
        snaps.reserve(kReplays);

        for (uint32_t step = 0u; step < kReplays; ++step) {
            // Reset logits each step before grammar toggle test
            REQUIRE(d_logits.copy_from_host_async(h_logits0.data(), h_logits0.size() * sizeof(float), stream).ok());

            StepParams* hp         = sp.host_ptr();
            hp->step_seq           = step + 1ull;
            hp->pos                = step * T;
            hp->n_kv               = (step + 1u) * T;
            hp->n_tokens           = T;
            hp->capture_taps       = (step & 1u);
            hp->use_grammar_mask   = ((step % 3u) == 0u) ? 1u : 0u;
            hp->temperature        = ((step & 1u) == 0u) ? 0.0f : 0.8f;
            hp->top_k              = 32;
            hp->top_p              = 0.9f;
            hp->min_p              = 0.05f;
            const bool pen_on      = ((step % 4u) == 2u);
            hp->repeat_penalty     = pen_on ? 2.2f : 1.0f;
            hp->presence_penalty   = pen_on ? 3.0f : 0.0f;
            hp->frequency_penalty  = pen_on ? 1.5f : 0.0f;
            hp->history_len        = pen_on ? static_cast<uint32_t>(h_pen_hist.size()) : 0u;
            hp->rng_seed           = 0xABCDEF01ull;
            hp->rng_counter        = step;
            hp->draft_n_nodes      = T;
            hp->kv_block_table_dev = d_bt.as<int32_t>();
            hp->kv_write_slots_dev = nullptr;
            hp->active_tokens_dev  = d_dtoks.as<int32_t>();
            hp->tree_parent_dev    = d_parents.as<int32_t>();
            hp->tree_mask_dev      = d_tmask.as<uint32_t>();
            hp->grammar_mask_dev   = d_gmask.as<uint32_t>();
            hp->history_tokens_dev = pen_on ? d_pen_hist.as<int32_t>() : nullptr;
            hp->mailbox_dev        = mb.device_ptr();
            REQUIRE(sp.upload_async(stream).ok());

            REQUIRE(cache.execute_or_capture(key, stream, record_chain).ok());
            REQUIRE(mb.wait_for_seq(step + 1ull, std::chrono::milliseconds(5000), &stream).ok());
            REQUIRE(stream.synchronize().ok());

            StepSnapshot snap{};
            snap.res   = download_vec<float>(d_res, T * H);
            snap.tap   = download_vec<float>(d_tap, T * H);
            snap.attn  = download_vec<float>(d_attn, T * nHQ * D);
            snap.vtopk = download_vec<VTopKRow>(d_vtopk, T);
            snap.mb    = *mb.host_ptr();
            snaps.push_back(std::move(snap));
        }

        if (use_graphs) {
            CHECK(cache.stats().captures == 1u);
            CHECK(cache.stats().hits == kReplays - 1u);
        } else {
            CHECK(cache.stats().captures == 0u);
            CHECK(cache.stats().direct_launches == kReplays);
        }
        return snaps;
    };

    const auto graph_snaps  = run_sequence(/*use_graphs=*/true);
    const auto direct_snaps = run_sequence(/*use_graphs=*/false);
    REQUIRE(graph_snaps.size() == kReplays);
    REQUIRE(direct_snaps.size() == kReplays);

    for (uint32_t step = 0u; step < kReplays; ++step) {
        CHECK_MESSAGE(
            std::memcmp(graph_snaps[step].res.data(), direct_snaps[step].res.data(),
                        graph_snaps[step].res.size() * sizeof(float)) == 0,
            "res mismatch at replay " << step);
        CHECK_MESSAGE(
            std::memcmp(graph_snaps[step].tap.data(), direct_snaps[step].tap.data(),
                        graph_snaps[step].tap.size() * sizeof(float)) == 0,
            "tap mismatch at replay " << step);
        CHECK_MESSAGE(
            std::memcmp(graph_snaps[step].attn.data(), direct_snaps[step].attn.data(),
                        graph_snaps[step].attn.size() * sizeof(float)) == 0,
            "attn mismatch at replay " << step);
        CHECK_MESSAGE(
            std::memcmp(graph_snaps[step].vtopk.data(), direct_snaps[step].vtopk.data(),
                        graph_snaps[step].vtopk.size() * sizeof(VTopKRow)) == 0,
            "vtopk mismatch at replay " << step);
        CHECK_MESSAGE(
            std::memcmp(&graph_snaps[step].mb, &direct_snaps[step].mb, sizeof(CoherentMailbox)) == 0,
            "CoherentMailbox mismatch at replay " << step);
    }
}

// ---------------------------------------------------------------------------
// Regression M6: TP=2 FP16 peer-exchange symmetry in k_m_turn (bit-identical Rank 0 vs Rank 1)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: k_m_turn TP=2 FP16 peer exchange is bit-identical across Rank 0 and Rank 1 (M6)") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    // Test both fast LDS vectorized path (H=6656, H%4==0) and scalar fallback path (H=257)
    for (const uint32_t H : {6656u, 257u}) {
        const uint32_t T = 16u;
        const size_t   N = static_cast<size_t>(T) * H;

        uint32_t rng = 0x51A7BEEFu ^ H;
        std::vector<float>    h_res_init(N);
        std::vector<float>    h_d0(N);
        std::vector<float>    h_d1(N);
        std::vector<uint16_t> h_d0_f16(N);
        std::vector<uint16_t> h_d1_f16(N);
        std::vector<float>    h_post_w(H);
        std::vector<float>    h_pre_w(H);

        for (size_t i = 0; i < N; ++i) {
            // Deliberately non-FP16-representable FP32 values to expose any asymmetric rounding
            h_res_init[i] = rand_f32(rng, 4.0f) + 0.000137f;
            h_d0[i]       = rand_f32(rng, 5.0f) + 0.000319f;
            h_d1[i]       = rand_f32(rng, 5.0f) - 0.000271f;
            h_d0_f16[i]   = f32_to_f16(h_d0[i]);
            h_d1_f16[i]   = f32_to_f16(h_d1[i]);
        }
        for (uint32_t h = 0; h < H; ++h) {
            h_post_w[h] = 0.8f + 0.4f * (static_cast<float>(h % 17u) / 16.0f);
            h_pre_w[h]  = 0.9f + 0.2f * (static_cast<float>(h % 13u) / 12.0f);
        }

        auto d_res0   = upload_vec(dev_id, h_res_init);
        auto d_res1   = upload_vec(dev_id, h_res_init);
        auto d_d0     = upload_vec(dev_id, h_d0);
        auto d_d1     = upload_vec(dev_id, h_d1);
        auto d_d0_f16 = upload_vec(dev_id, h_d0_f16);
        auto d_d1_f16 = upload_vec(dev_id, h_d1_f16);
        auto d_post_w = upload_vec(dev_id, h_post_w);
        auto d_pre_w  = upload_vec(dev_id, h_pre_w);
        auto d_norm0  = HipDeviceBuffer::allocate(N * sizeof(uint16_t), dev_id).value();
        auto d_norm1  = HipDeviceBuffer::allocate(N * sizeof(uint16_t), dev_id).value();

        // Test both with post_norm_w_f32 (Muse path) and without post_norm_w_f32
        for (const bool with_post_norm : {true, false}) {
            REQUIRE(d_res0.copy_from_host(h_res_init.data(), N * sizeof(float)).ok());
            REQUIRE(d_res1.copy_from_host(h_res_init.data(), N * sizeof(float)).ok());

            MTurnParams p0{};
            p0.residual_f32     = d_res0.as<float>();
            p0.delta_f32        = d_d0.as<float>();
            p0.delta_peer_f16   = d_d1_f16.data();
            p0.post_norm_w_f32  = with_post_norm ? d_post_w.as<float>() : nullptr;
            p0.pre_norm_w_f32   = d_pre_w.as<float>();
            p0.norm_out_f16     = d_norm0.data();
            p0.T                = T;
            p0.H                = H;
            p0.rms_eps          = 1e-5f;
            p0.peer_first_order = false; // Rank 0: fp16(r0) + fp16(r1)

            MTurnParams p1      = p0;
            p1.residual_f32     = d_res1.as<float>();
            p1.delta_f32        = d_d1.as<float>();
            p1.delta_peer_f16   = d_d0_f16.data();
            p1.norm_out_f16     = d_norm1.data();
            p1.peer_first_order = true;  // Rank 1: fp16(r0) + fp16(r1)

            REQUIRE(launch_m_turn(stream, p0).ok());
            REQUIRE(launch_m_turn(stream, p1).ok());
            REQUIRE(stream.synchronize().ok());

            const auto out_res0  = download_vec<float>(d_res0, N);
            const auto out_res1  = download_vec<float>(d_res1, N);
            const auto out_norm0 = download_vec<uint16_t>(d_norm0, N);
            const auto out_norm1 = download_vec<uint16_t>(d_norm1, N);

            CHECK_MESSAGE(
                std::memcmp(out_res0.data(), out_res1.data(), N * sizeof(float)) == 0,
                "Rank 0 vs Rank 1 residual diverged for H=" << H << " post_norm=" << with_post_norm);
            CHECK_MESSAGE(
                std::memcmp(out_norm0.data(), out_norm1.data(), N * sizeof(uint16_t)) == 0,
                "Rank 0 vs Rank 1 norm_out_f16 diverged for H=" << H << " post_norm=" << with_post_norm);
        }
    }
}

TEST_CASE("GPU: k_kv_compact_tail_batched compacts multi-layer Full+SWA pools in one launch matching CPU reference") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t kNumLayers = 4u;
    constexpr uint32_t kHeadKv    = 2u;
    constexpr uint32_t kHeadDim   = 128u;
    constexpr uint32_t kBaseSlot  = 14u; // Spans BLOCK_SIZE=16 boundary!
    constexpr uint32_t kNKv       = kBaseSlot + 16u;
    constexpr uint32_t kSwaRing   = 2u;

    const std::vector<int32_t> accepted_slots = {0, 3, 5, 8, 12};
    auto d_acc = upload_vec(dev_id, accepted_slots);

    std::vector<PagedKvFixture>     fixtures;
    std::vector<KvCompactLayerDesc> h_descs(kNumLayers);
    fixtures.reserve(kNumLayers);

    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const bool is_swa = (l % 2u == 1u);
        fixtures.push_back(build_paged_kv_fixture(
            dev_id, kNKv, kHeadKv, kHeadDim, KvDtype::F16, KvDtype::F16, 0xD100u + l));
        auto& fx = fixtures.back();

        h_descs[l].k_pool          = fx.d_k_pool.data();
        h_descs[l].v_pool          = fx.d_v_pool.data();
        h_descs[l].block_table_dev = fx.d_bt.as<const int32_t>();
        h_descs[l].swa_ring_blocks = is_swa ? kSwaRing : 0u;

        REQUIRE(cpu_reference_kv_compact_tail(
                    fx.h_k_pool, fx.h_v_pool, fx.block_table,
                    accepted_slots, kBaseSlot, kHeadKv, kHeadDim,
                    is_swa ? kSwaRing : 0u, KvDtype::F16, KvDtype::F16)
                    .ok());
    }

    auto d_descs = upload_vec(dev_id, h_descs);

    KvCompactTailBatchedParams p{};
    p.layers_dev         = d_descs.as<const KvCompactLayerDesc>();
    p.accepted_slots_dev = d_acc.as<const int32_t>();
    p.n_layers           = kNumLayers;
    p.base_slot          = kBaseSlot;
    p.accepted_count     = static_cast<uint32_t>(accepted_slots.size());
    p.n_head_kv          = kHeadKv;
    p.head_dim           = kHeadDim;
    p.k_dtype            = KvDtype::F16;
    p.v_dtype            = KvDtype::F16;
    REQUIRE(launch_kv_compact_tail_batched(stream, p).ok());
    REQUIRE(stream.synchronize().ok());

    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const auto& fx    = fixtures[l];
        const auto  got_k = download_vec<uint8_t>(fx.d_k_pool, fx.h_k_pool.size());
        const auto  got_v = download_vec<uint8_t>(fx.d_v_pool, fx.h_v_pool.size());
        CHECK(std::memcmp(got_k.data(), fx.h_k_pool.data(), fx.h_k_pool.size()) == 0);
        CHECK(std::memcmp(got_v.data(), fx.h_v_pool.data(), fx.h_v_pool.size()) == 0);
    }

    // No-op & error branches
    KvCompactTailBatchedParams noop_p = p;
    noop_p.accepted_count = 0u;
    CHECK(launch_kv_compact_tail_batched(stream, noop_p).ok());
    KvCompactTailBatchedParams bad_p = p;
    bad_p.layers_dev = nullptr;
    CHECK_FALSE(launch_kv_compact_tail_batched(stream, bad_p).ok());
}

TEST_CASE("GPU: gated k_paged_fa2_prefill_wmma_128x32 is bit-exact deterministic across repeated launches (GFX11 TRANS hazard regression)") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t T    = 512u; // Exercises BM=128, BN=32 WMMA prefill kernel (4 T-tiles x 16 heads = 64 WGs)
    constexpr uint32_t nHQ  = 16u;
    constexpr uint32_t nHKV = 2u;
    constexpr uint32_t D    = 128u;
    constexpr uint32_t nKV  = T;

    uint32_t rng = 0xFA212832u;
    auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::F16, KvDtype::F16, 0xFA20u);

    const size_t n_elems = static_cast<size_t>(T) * nHQ * D;
    std::vector<uint16_t> h_q(n_elems);
    std::vector<uint16_t> h_gate(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        h_q[i]    = f32_to_f16(rand_f32(rng, 1.5f));
        // Realistic negative-skewed gate logits [-6.0, +2.0] that heavily exercise sigmoid(gate) in the epilogue
        h_gate[i] = f32_to_f16(-2.0f + rand_f32(rng, 4.0f));
    }

    auto d_q    = upload_vec(dev_id, h_q);
    auto d_gate = upload_vec(dev_id, h_gate);
    auto d_out  = HipDeviceBuffer::allocate(n_elems * sizeof(uint16_t), dev_id).value();

    PagedAttentionParams p{};
    p.q_f16           = d_q.data();
    p.k_pool          = fx.d_k_pool.data();
    p.v_pool          = fx.d_v_pool.data();
    p.gate_f16_opt    = d_gate.data();
    p.out_f16         = d_out.data();
    p.block_table_dev = fx.d_bt.as<int32_t>();
    p.T               = T;
    p.n_head_q        = nHQ;
    p.n_head_kv       = nHKV;
    p.head_dim        = D;
    p.n_kv            = nKV;
    p.q_pos_base      = 0u;
    p.causal          = true;
    p.k_dtype         = KvDtype::F16;
    p.v_dtype         = KvDtype::F16;

    REQUIRE(launch_paged_attention(stream, p).ok());
    REQUIRE(stream.synchronize().ok());
    const auto baseline = download_vec<uint16_t>(d_out, n_elems);

    // 16 back-to-back launches must be 100% bit-identical (catches GFX11 VALUTransUseHazard corruption)
    for (int iter = 0; iter < 16; ++iter) {
        REQUIRE(launch_paged_attention(stream, p).ok());
        REQUIRE(stream.synchronize().ok());
        const auto cur = download_vec<uint16_t>(d_out, n_elems);
        REQUIRE_MESSAGE(
            std::memcmp(cur.data(), baseline.data(), n_elems * sizeof(uint16_t)) == 0,
            "Gated FA2 128x32 non-deterministic on iteration " << iter);
    }

    // Spot-check numerical accuracy of the last 8 tokens (longest causal prefix = 512 KV tokens) against CPU reference
    constexpr uint32_t kSpotT = 8u;
    constexpr uint32_t kSpot0 = T - kSpotT;
    std::vector<uint16_t> spot_q(
        h_q.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kSpot0) * nHQ * D), h_q.end());
    std::vector<uint16_t> spot_g(
        h_gate.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kSpot0) * nHQ * D), h_gate.end());
    std::vector<float> ref_spot(static_cast<size_t>(kSpotT) * nHQ * D, 0.0f);
    REQUIRE(cpu_reference_paged_attention(
                spot_q, fx.h_k_pool, fx.h_v_pool, spot_g, fx.block_table, {},
                kSpotT, nHQ, nHKV, D, nKV, kSpot0, 0u, 0u, 0.0f, true, KvDtype::F16, KvDtype::F16, ref_spot)
                .ok());
    std::vector<uint16_t> ref_spot_f16(ref_spot.size());
    for (size_t i = 0; i < ref_spot.size(); ++i) {
        ref_spot_f16[i] = f32_to_f16(ref_spot[i]);
    }
    std::vector<uint16_t> got_spot(
        baseline.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kSpot0) * nHQ * D), baseline.end());
    CHECK(max_abs_diff_f16(got_spot, ref_spot_f16) < 8e-3f);
}

// ===========================================================================
// WP 1B.3 Batched Multi-Slot Kernels (B = 1..32, All 36 (K_T, V_T) Pairs, Zero-Spill)
// ===========================================================================
TEST_CASE("WP1B.3 GPU: k_qkv_prep_batched + k_paged_fa2_decode_batched across B={1,2,4,8,16,32} & all 36 (K_T, V_T) pairs") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    uint32_t rng = 0x1B30ABCDu;

    // A) Sweep B = {1, 2, 4, 8, 16, 32} with heterogeneous per-slot seq_lens, gated output,
    //    both Full (with split-KV) and SWA ring, testing k_qkv_prep_batched + k_paged_fa2_decode_batched end-to-end!
    for (const uint32_t B : {1u, 2u, 4u, 8u, 16u, 32u}) {
        CAPTURE(B);
        constexpr uint32_t nHQ  = 8u;
        constexpr uint32_t nHKV = 2u;
        constexpr uint32_t D    = 128u;
        constexpr uint32_t kMaxBlksPerSeq = 12u; // Up to 192 tokens per slot

        std::vector<uint32_t> seq_lens(B);
        uint32_t total_phys_blocks = 0u;
        uint32_t max_len = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            // Heterogeneous lengths spanning partial & multi-block boundaries
            seq_lens[b] = 17u + ((b * 23u) % 140u);
            max_len     = std::max(max_len, seq_lens[b]);
            total_phys_blocks += (seq_lens[b] + kKvBlockSize - 1u) / kKvBlockSize;
        }
        const std::vector<int32_t> shuffled = make_shuffled_block_table(total_phys_blocks, 0x5100u + B);
        std::vector<int32_t> packed_bt(static_cast<size_t>(B) * kMaxBlksPerSeq, -1);

        const uint64_t k_blk_bytes = kv_block_bytes(KvDtype::F16, nHKV, D);
        const uint64_t v_blk_bytes = kv_block_bytes(KvDtype::F16, nHKV, D);
        std::vector<uint8_t> h_k_pool(static_cast<size_t>(k_blk_bytes * total_phys_blocks), 0u);
        std::vector<uint8_t> h_v_pool(static_cast<size_t>(v_blk_bytes * total_phys_blocks), 0u);

        auto bsp_res = BatchStepParamsBuffer::create(dev_id, true);
        REQUIRE(bsp_res.ok());
        BatchStepParamsBuffer& bsp = bsp_res.value();
        BatchStepParams* hp = bsp.host_ptr();
        *hp = BatchStepParams{};
        hp->batch_size         = B;
        hp->max_blocks_per_seq = kMaxBlksPerSeq;
        hp->full_bt_stride     = kMaxBlksPerSeq;
        hp->max_seq_len        = max_len;

        std::vector<uint16_t> h_q_in(static_cast<size_t>(B) * nHQ * D);
        std::vector<uint16_t> h_k_in(static_cast<size_t>(B) * nHKV * D);
        std::vector<uint16_t> h_v_in(static_cast<size_t>(B) * nHKV * D);
        std::vector<uint16_t> h_gate(static_cast<size_t>(B) * nHQ * D);
        std::vector<float>    h_qn(D), h_kn(D);
        for (float& w : h_qn) w = 0.8f + rand_f32(rng, 0.3f);
        for (float& w : h_kn) w = 0.9f + rand_f32(rng, 0.3f);
        for (auto& x : h_q_in) x = f32_to_f16(rand_f32(rng, 1.0f));
        for (auto& x : h_k_in) x = f32_to_f16(rand_f32(rng, 1.0f));
        for (auto& x : h_v_in) x = f32_to_f16(rand_f32(rng, 1.0f));
        for (auto& x : h_gate) x = f32_to_f16(rand_f32(rng, 1.5f));

        // Populate prefix tokens [0..seq_lens[b]-2] in host KV pool, leaving last slot for k_qkv_prep_batched!
        uint32_t next_shuf = 0u;
        std::vector<float> tmp(D);
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t n_blks = (seq_lens[b] + kKvBlockSize - 1u) / kKvBlockSize;
            for (uint32_t lb = 0u; lb < n_blks; ++lb) {
                packed_bt[static_cast<size_t>(b) * kMaxBlksPerSeq + lb] = shuffled[next_shuf++];
            }
            for (uint32_t pos = 0u; pos + 1u < seq_lens[b]; ++pos) {
                const uint32_t p_blk = static_cast<uint32_t>(
                    packed_bt[static_cast<size_t>(b) * kMaxBlksPerSeq + (pos / kKvBlockSize)]);
                const uint32_t tok_in = pos % kKvBlockSize;
                for (uint32_t h = 0u; h < nHKV; ++h) {
                    for (uint32_t d = 0u; d < D; ++d) tmp[d] = rand_f32(rng, 1.2f);
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, nHKV, D, p_blk, h, tok_in, tmp, h_k_pool).ok());
                    for (uint32_t d = 0u; d < D; ++d) tmp[d] = rand_f32(rng, 1.2f);
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, nHKV, D, p_blk, h, tok_in, tmp, h_v_pool).ok());
                }
            }
            const uint32_t last_pos = seq_lens[b] - 1u;
            hp->positions[b]        = last_pos;
            hp->seq_lens[b]         = seq_lens[b];
            hp->full_write_pages[b] = packed_bt[static_cast<size_t>(b) * kMaxBlksPerSeq + (last_pos / kKvBlockSize)];
            hp->kv_write_offsets[b] = last_pos % kKvBlockSize;
            hp->full_bt_offsets[b]  = b * kMaxBlksPerSeq;
        }

        auto d_bt     = upload_vec(dev_id, packed_bt);
        auto d_k_pool = upload_vec(dev_id, h_k_pool);
        auto d_v_pool = upload_vec(dev_id, h_v_pool);
        auto d_q_in   = upload_vec(dev_id, h_q_in);
        auto d_k_in   = upload_vec(dev_id, h_k_in);
        auto d_v_in   = upload_vec(dev_id, h_v_in);
        auto d_gate   = upload_vec(dev_id, h_gate);
        auto d_qn     = upload_vec(dev_id, h_qn);
        auto d_kn     = upload_vec(dev_id, h_kn);
        auto d_q_out  = HipDeviceBuffer::allocate(h_q_in.size() * sizeof(uint16_t), dev_id).value();
        auto d_a_out  = HipDeviceBuffer::allocate(h_q_in.size() * sizeof(float), dev_id).value();

        const uint32_t n_splits = (B <= 4u) ? 2u : 1u;
        const size_t scratch_b  = paged_attention_batched_required_scratch_bytes(B, nHQ, D, max_len, n_splits);
        auto d_scratch = HipDeviceBuffer::allocate(std::max<size_t>(scratch_b, 256u), dev_id).value();

        hp->full_block_tables_dev = d_bt.as<int32_t>();
        hp->num_splits_full       = n_splits;
        REQUIRE(bsp.upload_async(stream).ok());

        QkvPrepBatchedParams qp{};
        qp.q_in_f16         = d_q_in.data();
        qp.k_in_f16         = d_k_in.data();
        qp.v_in_f16         = d_v_in.data();
        qp.q_out_f16        = d_q_out.data();
        qp.k_pool           = d_k_pool.data();
        qp.v_pool           = d_v_pool.data();
        qp.q_norm_w_f32     = d_qn.as<float>();
        qp.k_norm_w_f32     = d_kn.as<float>();
        qp.batch_params_dev = bsp.device_ptr();
        qp.B                = B;
        qp.n_head_q         = nHQ;
        qp.n_head_kv        = nHKV;
        qp.head_dim         = D;
        qp.rope_dim         = D;
        qp.is_swa           = false;
        qp.rope_mode        = RopeMode::NeoX;
        qp.k_dtype          = KvDtype::F16;
        qp.v_dtype          = KvDtype::F16;
        REQUIRE(launch_qkv_prep_batched(stream, qp).ok());

        PagedAttentionBatchedParams ap{};
        ap.q_f16               = d_q_out.data();
        ap.k_pool              = d_k_pool.data();
        ap.v_pool              = d_v_pool.data();
        ap.gate_f16_opt        = d_gate.data();
        ap.out_f32             = d_a_out.as<float>();
        ap.batch_params_dev    = bsp.device_ptr();
        ap.scratch             = d_scratch.data();
        ap.scratch_bytes       = scratch_b;
        ap.B                   = B;
        ap.n_head_q            = nHQ;
        ap.n_head_kv           = nHKV;
        ap.head_dim            = D;
        ap.max_n_kv_hint       = max_len;
        ap.num_splits_override = n_splits;
        ap.causal              = true;
        ap.k_dtype             = KvDtype::F16;
        ap.v_dtype             = KvDtype::F16;
        REQUIRE(launch_paged_attention_batched(stream, ap).ok());
        REQUIRE(stream.synchronize().ok());

        // Compare EVERY slot b in 0..B-1 against CPU reference!
        const auto gpu_q_out = download_vec<uint16_t>(d_q_out, h_q_in.size());
        const auto gpu_k_end = download_vec<uint8_t>(d_k_pool, h_k_pool.size());
        const auto gpu_v_end = download_vec<uint8_t>(d_v_pool, h_v_pool.size());
        const auto gpu_a_out = download_vec<float>(d_a_out, h_q_in.size());

        for (uint32_t b = 0u; b < B; ++b) {
            const size_t q_off = static_cast<size_t>(b) * nHQ * D;
            const size_t k_off = static_cast<size_t>(b) * nHKV * D;
            std::vector<uint16_t> q_row(h_q_in.begin() + static_cast<ptrdiff_t>(q_off),
                                        h_q_in.begin() + static_cast<ptrdiff_t>(q_off + nHQ * D));
            std::vector<uint16_t> k_row(h_k_in.begin() + static_cast<ptrdiff_t>(k_off),
                                        h_k_in.begin() + static_cast<ptrdiff_t>(k_off + nHKV * D));
            std::vector<uint16_t> v_row(h_v_in.begin() + static_cast<ptrdiff_t>(k_off),
                                        h_v_in.begin() + static_cast<ptrdiff_t>(k_off + nHKV * D));
            std::vector<uint16_t> g_row(h_gate.begin() + static_cast<ptrdiff_t>(q_off),
                                        h_gate.begin() + static_cast<ptrdiff_t>(q_off + nHQ * D));
            std::vector<uint16_t> ref_q_out(nHQ * D, 0u);
            std::vector<int32_t> bt_row(
                packed_bt.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(b) * kMaxBlksPerSeq),
                packed_bt.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(b + 1u) * kMaxBlksPerSeq));
            const int32_t wslot = static_cast<int32_t>(seq_lens[b] - 1u);

            REQUIRE(cpu_reference_qkv_prep(
                        q_row, k_row, v_row, ref_q_out, h_k_pool, h_v_pool,
                        h_qn, h_kn, bt_row,
                        std::span<const int32_t>(&wslot, 1u), {},
                        1u, nHQ, nHKV, D, D, seq_lens[b] - 1u, 0u,
                        1e-6f, 10000.0f, 1.0f, RopeMode::NeoX, KvDtype::F16, KvDtype::F16).ok());

            CHECK(max_abs_diff_f16(
                      std::span<const uint16_t>(gpu_q_out.data() + q_off, nHQ * D), ref_q_out) < 6e-3f);

            std::vector<float> ref_a(nHQ * D, 0.0f);
            REQUIRE(cpu_reference_paged_attention(
                        ref_q_out, h_k_pool, h_v_pool, g_row, bt_row, {},
                        1u, nHQ, nHKV, D, seq_lens[b], seq_lens[b] - 1u, 0u, 0u, 0.0f, true,
                        KvDtype::F16, KvDtype::F16, ref_a).ok());
            CHECK(max_abs_diff_f32(
                      std::span<const float>(gpu_a_out.data() + q_off, nHQ * D), ref_a) < 4e-3f);
        }
        CHECK(gpu_k_end.size() == h_k_pool.size());
        CHECK(gpu_v_end.size() == h_v_pool.size());
    }

    // B) Exhaustive ALL 36 (K_T, V_T) pairs on k_paged_fa2_decode_batched at B = 4 (with SWA ring!)
    {
        constexpr uint32_t B       = 4u;
        constexpr uint32_t nHQ     = 8u;
        constexpr uint32_t nHKV    = 2u;
        constexpr uint32_t D       = 128u;
        constexpr uint32_t kSwaWin = 48u;
        constexpr uint32_t kRing   = 5u;
        const std::array<uint32_t, B> lens = {19u, 45u, 73u, 110u};

        const std::array<KvDtype, 6> dtypes = {
            KvDtype::F16, KvDtype::Fp8, KvDtype::Q8, KvDtype::Q6, KvDtype::Q5, KvDtype::Q4
        };

        std::vector<uint16_t> h_q(B * nHQ * D);
        for (auto& x : h_q) x = f32_to_f16(rand_f32(rng, 1.0f));
        auto d_q   = upload_vec(dev_id, h_q);
        auto d_out = HipDeviceBuffer::allocate(B * nHQ * D * sizeof(float), dev_id).value();

        auto bsp_res = BatchStepParamsBuffer::create(dev_id, true);
        REQUIRE(bsp_res.ok());
        BatchStepParamsBuffer& bsp = bsp_res.value();

        for (KvDtype kt : dtypes) {
            for (KvDtype vt : dtypes) {
                CAPTURE(kv_dtype_name(kt));
                CAPTURE(kv_dtype_name(vt));

                const uint32_t total_phys = B * kRing;
                const auto shuf = make_shuffled_block_table(total_phys, 0x9900u + static_cast<uint32_t>(kt) * 17u + static_cast<uint32_t>(vt));
                const uint64_t k_bb = kv_block_bytes(kt, nHKV, D);
                const uint64_t v_bb = kv_block_bytes(vt, nHKV, D);
                std::vector<uint8_t> h_k(static_cast<size_t>(k_bb * total_phys), 0u);
                std::vector<uint8_t> h_v(static_cast<size_t>(v_bb * total_phys), 0u);

                std::vector<float> tmp(D);
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t start_p = (lens[b] > kSwaWin) ? (lens[b] - kSwaWin) : 0u;
                    for (uint32_t pos = start_p; pos < lens[b]; ++pos) {
                        const uint32_t p_blk = static_cast<uint32_t>(shuf[b * kRing + ((pos / kKvBlockSize) % kRing)]);
                        const uint32_t tok_in = pos % kKvBlockSize;
                        for (uint32_t h = 0u; h < nHKV; ++h) {
                            for (uint32_t d = 0u; d < D; ++d) tmp[d] = rand_f32(rng, 1.2f);
                            REQUIRE(kv_quantize_vec_cpu(kt, nHKV, D, p_blk, h, tok_in, tmp, h_k).ok());
                            for (uint32_t d = 0u; d < D; ++d) tmp[d] = rand_f32(rng, 1.2f);
                            REQUIRE(kv_quantize_vec_cpu(vt, nHKV, D, p_blk, h, tok_in, tmp, h_v).ok());
                        }
                    }
                }

                auto d_bt = upload_vec(dev_id, shuf);
                auto d_k  = upload_vec(dev_id, h_k);
                auto d_v  = upload_vec(dev_id, h_v);

                BatchStepParams* hp = bsp.host_ptr();
                *hp = BatchStepParams{};
                hp->batch_size           = B;
                hp->swa_ring_blocks      = kRing;
                hp->swa_window           = kSwaWin;
                hp->swa_bt_stride        = kRing;
                hp->swa_block_tables_dev = d_bt.as<int32_t>();
                hp->max_seq_len          = 110u;
                hp->num_splits_swa       = 1u;
                for (uint32_t b = 0u; b < B; ++b) {
                    hp->positions[b]      = lens[b] - 1u;
                    hp->seq_lens[b]       = lens[b];
                    hp->swa_bt_offsets[b] = b * kRing;
                }
                REQUIRE(bsp.upload_async(stream).ok());

                PagedAttentionBatchedParams p{};
                p.q_f16               = d_q.data();
                p.k_pool              = d_k.data();
                p.v_pool              = d_v.data();
                p.out_f32             = d_out.as<float>();
                p.batch_params_dev    = bsp.device_ptr();
                p.B                   = B;
                p.n_head_q            = nHQ;
                p.n_head_kv           = nHKV;
                p.head_dim            = D;
                p.swa_window          = kSwaWin;
                p.swa_ring_blocks     = kRing;
                p.max_n_kv_hint       = 110u;
                p.num_splits_override = 1u;
                p.causal              = true;
                p.k_dtype             = kt;
                p.v_dtype             = vt;
                REQUIRE(launch_paged_attention_batched(stream, p).ok());
                REQUIRE(stream.synchronize().ok());

                const auto gpu_out = download_vec<float>(d_out, B * nHQ * D);
                for (uint32_t b = 0u; b < B; ++b) {
                    std::vector<uint16_t> q_row(
                        h_q.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(b) * nHQ * D),
                        h_q.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(b + 1u) * nHQ * D));
                    std::vector<int32_t> bt_row(
                        shuf.begin() + static_cast<ptrdiff_t>(b * kRing),
                        shuf.begin() + static_cast<ptrdiff_t>((b + 1u) * kRing));
                    std::vector<float> ref(nHQ * D, 0.0f);
                    REQUIRE(cpu_reference_paged_attention(
                                q_row, h_k, h_v, {}, bt_row, {},
                                1u, nHQ, nHKV, D, lens[b], lens[b] - 1u, kSwaWin, kRing, 0.0f, true,
                                kt, vt, ref).ok());
                    CHECK(max_abs_diff_f32(
                              std::span<const float>(gpu_out.data() + static_cast<size_t>(b) * nHQ * D, nHQ * D),
                              ref) < 2e-3f);
                }
            }
        }
    }
}

TEST_CASE("WP1B.3 GPU: k_kv_copy_block_partial bit-exact mid-block CoW across all 6 KV dtypes") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t nHKV = 2u;
    constexpr uint32_t D    = 128u;
    const std::array<KvDtype, 6> dtypes = {
        KvDtype::F16, KvDtype::Fp8, KvDtype::Q8, KvDtype::Q6, KvDtype::Q5, KvDtype::Q4
    };

    uint32_t rng = 0xC0FC0Fu;
    for (KvDtype dt : dtypes) {
        CAPTURE(kv_dtype_name(dt));
        const uint64_t blk_b = kv_block_bytes(dt, nHKV, D);
        std::vector<uint8_t> h_k(static_cast<size_t>(blk_b * 2u), 0u);
        std::vector<uint8_t> h_v(static_cast<size_t>(blk_b * 2u), 0u);

        std::vector<float> tmp(D);
        for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
            for (uint32_t h = 0u; h < nHKV; ++h) {
                for (uint32_t d = 0u; d < D; ++d) tmp[d] = rand_f32(rng, 2.0f);
                REQUIRE(kv_quantize_vec_cpu(dt, nHKV, D, 0u, h, t, tmp, h_k).ok());
                for (uint32_t d = 0u; d < D; ++d) tmp[d] = rand_f32(rng, 2.0f);
                REQUIRE(kv_quantize_vec_cpu(dt, nHKV, D, 0u, h, t, tmp, h_v).ok());
            }
        }

        for (uint32_t valid : {1u, 7u, 15u, 16u}) {
            auto d_k = upload_vec(dev_id, h_k);
            auto d_v = upload_vec(dev_id, h_v);

            KvCopyBlockPartialParams p{};
            p.k_pool       = d_k.data();
            p.v_pool       = d_v.data();
            p.src_block    = 0u;
            p.dst_block    = 1u;
            p.valid_tokens = valid;
            p.n_head_kv    = nHKV;
            p.head_dim     = D;
            p.k_dtype      = dt;
            p.v_dtype      = dt;
            REQUIRE(launch_kv_copy_block_partial(stream, p).ok());
            REQUIRE(stream.synchronize().ok());

            const auto got_k = download_vec<uint8_t>(d_k, h_k.size());
            const auto got_v = download_vec<uint8_t>(d_v, h_v.size());

            // Dequantize [0..valid) in block 1 and verify bit-identical float output vs block 0!
            for (uint32_t t = 0u; t < valid; ++t) {
                for (uint32_t h = 0u; h < nHKV; ++h) {
                    std::vector<float> src_k(D), dst_k(D), src_v(D), dst_v(D);
                    REQUIRE(kv_dequantize_vec_cpu(dt, nHKV, D, 0u, h, t, got_k, src_k).ok());
                    REQUIRE(kv_dequantize_vec_cpu(dt, nHKV, D, 1u, h, t, got_k, dst_k).ok());
                    REQUIRE(kv_dequantize_vec_cpu(dt, nHKV, D, 0u, h, t, got_v, src_v).ok());
                    REQUIRE(kv_dequantize_vec_cpu(dt, nHKV, D, 1u, h, t, got_v, dst_v).ok());
                    CHECK(std::memcmp(src_k.data(), dst_k.data(), D * sizeof(float)) == 0);
                    CHECK(std::memcmp(src_v.data(), dst_v.data(), D * sizeof(float)) == 0);
                }
            }
        }
    }
}

TEST_CASE("WP1B.3 GPU: k_apply_grammar_bitmask_batched + k_gpu_batch_sample (B={1,4,8,16,32}) matches S=1 DFS sampler bit-exactly") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    constexpr uint32_t kV         = 4096u;
    constexpr uint32_t kMaskWords = (kV + 31u) / 32u;
    uint32_t rng = 0x5A11B300u;

    for (const uint32_t B : {1u, 4u, 8u, 16u, 32u}) {
        CAPTURE(B);
        std::vector<float> h_logits(static_cast<size_t>(B) * kV);
        for (float& x : h_logits) x = rand_f32(rng, 5.0f);

        std::vector<uint32_t> h_masks(static_cast<size_t>(B) * kMaskWords, 0xFFFFFFFFu);
        std::vector<int32_t>  h_hist;
        std::vector<BatchSlotSampleMeta> h_meta(B);

        for (uint32_t b = 0u; b < B; ++b) {
            auto& m = h_meta[b];
            if (b % 3u == 0u) {
                m.temperature = 0.0f; // Exact greedy
            } else if (b % 3u == 1u) {
                m.temperature       = 0.85f;
                m.top_k             = 32;
                m.top_p             = 0.90f;
                m.min_p             = 0.05f;
                m.repeat_penalty    = 1.15f;
                m.frequency_penalty = 0.1f;
                m.presence_penalty  = 0.2f;
                m.rng_seed          = 0x1000ULL + b;
                m.rng_counter       = 7ULL + b;
            } else {
                m.temperature      = 0.7f;
                m.top_k            = 16;
                m.use_grammar_mask = 1u;
                m.grammar_offset_u32 = b * kMaskWords;
                m.rng_seed         = 0x2000ULL + b;
                m.rng_counter      = 3ULL + b;
                // Allow only tokens [128..191] for grammar-constrained slots!
                std::fill(
                    h_masks.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(b) * kMaskWords),
                    h_masks.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(b + 1u) * kMaskWords),
                    0u);
                h_masks[static_cast<size_t>(b) * kMaskWords + 4u] = 0xFFFFFFFFu; // tokens 128..159
                h_masks[static_cast<size_t>(b) * kMaskWords + 5u] = 0xFFFFFFFFu; // tokens 160..191
            }
            m.history_offset = static_cast<uint32_t>(h_hist.size());
            m.history_len    = 4u;
            for (int k = 0; k < 4; ++k) {
                h_hist.push_back(static_cast<int32_t>((b * 17u + k * 5u) % kV));
            }
        }

        auto d_logits = upload_vec(dev_id, h_logits);
        auto d_masks  = upload_vec(dev_id, h_masks);
        auto d_meta   = upload_vec(dev_id, h_meta);
        auto d_hist   = upload_vec(dev_id, h_hist);
        auto d_vtopk  = HipDeviceBuffer::allocate(static_cast<size_t>(B) * sizeof(VTopKRow), dev_id).value();
        const size_t vt_scratch_b = vtopk_local_required_scratch_bytes(B, kV);
        auto d_vt_scr = HipDeviceBuffer::allocate(std::max<size_t>(vt_scratch_b, 256u), dev_id).value();

        auto bsp_res = BatchStepParamsBuffer::create(dev_id, true);
        REQUIRE(bsp_res.ok());
        BatchStepParamsBuffer& bsp = bsp_res.value();

        auto bmb_res = BatchDecodeMailboxBuffer::create();
        REQUIRE(bmb_res.ok());
        BatchDecodeMailboxBuffer& bmb = bmb_res.value();

        BatchStepParams* hp = bsp.host_ptr();
        *hp = BatchStepParams{};
        hp->step_seq           = 1u;
        hp->batch_size         = B;
        hp->sample_meta_dev    = d_meta.as<BatchSlotSampleMeta>();
        hp->history_tokens_dev = d_hist.as<int32_t>();
        hp->grammar_masks_dev  = d_masks.as<uint32_t>();
        hp->mailbox_dev        = bmb.device_ptr();
        REQUIRE(bsp.upload_async(stream).ok());

        GrammarBitmaskBatchedParams gp{};
        gp.logits_f32       = d_logits.as<float>();
        gp.batch_params_dev = bsp.device_ptr();
        gp.B                = B;
        gp.vocab_local      = kV;
        gp.vocab_offset     = 0u;
        gp.vocab_total      = kV;
        REQUIRE(launch_apply_grammar_bitmask_batched(stream, gp).ok());

        VTopKLocalParams vp{};
        vp.logits_f32    = d_logits.as<float>();
        vp.out_rows_dev  = d_vtopk.as<VTopKRow>();
        vp.scratch       = d_vt_scr.data();
        vp.scratch_bytes = vt_scratch_b;
        vp.T             = B;
        vp.vocab_local   = kV;
        vp.vocab_offset  = 0u;
        vp.k             = 128u;
        REQUIRE(launch_tp_vtopk_local(stream, vp).ok());

        BatchSampleParams sp{};
        sp.vtopk_dev        = d_vtopk.as<const VTopKRow>();
        sp.batch_params_dev = bsp.device_ptr();
        sp.B                = B;
        REQUIRE(launch_gpu_batch_sample(stream, sp).ok());
        REQUIRE(bmb.wait_for_seq(1u, std::chrono::milliseconds(5000), &stream).ok());
        REQUIRE(stream.synchronize().ok());

        // Compare EVERY slot b against S=1 launch_gpu_dfs_reject_sample bit-for-bit!
        auto s1_mb = CoherentMailboxBuffer::create().value();
        for (uint32_t b = 0u; b < B; ++b) {
            const auto& m = h_meta[b];
            const int32_t got_tok = bmb.host_ptr()->sampled_tokens[b];
            if (m.use_grammar_mask != 0u) {
                CHECK(got_tok >= 128);
                CHECK(got_tok <= 191);
            }

            DfsSampleParams dp{};
            dp.vtopk_dev          = d_vtopk.as<const VTopKRow>() + b;
            dp.history_tokens_dev = d_hist.as<const int32_t>() + m.history_offset;
            dp.mailbox_dev        = s1_mb.device_ptr();
            dp.step_seq           = static_cast<uint64_t>(b) + 1u;
            dp.T                  = 1u;
            dp.n_nodes            = 1u;
            dp.history_len        = m.history_len;
            dp.temperature        = m.temperature;
            dp.top_k              = m.top_k;
            dp.top_p              = m.top_p;
            dp.min_p              = m.min_p;
            dp.repeat_penalty     = m.repeat_penalty;
            dp.presence_penalty   = m.presence_penalty;
            dp.frequency_penalty  = m.frequency_penalty;
            dp.rng_seed           = m.rng_seed;
            dp.rng_counter        = m.rng_counter;
            REQUIRE(launch_gpu_dfs_reject_sample(stream, dp).ok());
            REQUIRE(s1_mb.wait_for_seq(dp.step_seq, std::chrono::milliseconds(5000), &stream).ok());
            CHECK_MESSAGE(
                got_tok == s1_mb.host_ptr()->accepted_tokens[0],
                "Batch sampler mismatch at B=" << B << " slot=" << b);
        }
    }
}

TEST_CASE("GPU: Pillar-2 decode regressions (32-tok dsplit FA2 D=128, VTopK T=16 top-2 seed & skip_lse, float4 logit_softcap)") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    uint32_t rng = 0x20261228u;

    // 1. k_paged_fa2_decode_wmma_dsplit (T=16, D=128, num_splits=1, n_kv=85: 2+ full interior pairs + odd tail + tree + gate)
    {
        constexpr uint32_t T       = 16u;
        constexpr uint32_t nHQ     = 8u;
        constexpr uint32_t nHKV    = 2u;
        constexpr uint32_t D       = 128u;
        constexpr uint32_t nPrefix = 69u; // 4 full interior blocks (2 pairs) + 1 boundary block + tree block = 85 KV!
        constexpr uint32_t nKV     = nPrefix + T;

        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::F16, KvDtype::F16, 0xD512u);
        std::vector<uint16_t> h_q(T * nHQ * D), h_gate(T * nHQ * D);
        for (size_t i = 0; i < T * nHQ * D; ++i) {
            h_q[i]    = f32_to_f16(rand_f32(rng, 1.0f));
            h_gate[i] = f32_to_f16(rand_f32(rng, 2.0f));
        }
        auto d_q    = upload_vec(dev_id, h_q);
        auto d_gate = upload_vec(dev_id, h_gate);
        auto d_out  = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();

        const std::vector<int32_t> parents = {-1, 0, 1, 2, 3, 2, 5, 1, 7, 8, 0, 10, 11, 10, 13, -2};
        std::vector<uint32_t> tmask(T, 0u);
        for (uint32_t i = 0u; i < 15u; ++i) {
            int32_t cur = static_cast<int32_t>(i);
            while (cur >= 0) {
                tmask[i] |= (1u << static_cast<uint32_t>(cur));
                cur = parents[static_cast<size_t>(cur)];
            }
        }
        tmask[15] = 0u;
        auto d_tmask = upload_vec(dev_id, tmask);

        auto sp = StepParamsBuffer::create(dev_id, true).value();
        sp.host_ptr()->n_kv               = nKV;
        sp.host_ptr()->pos                = nPrefix;
        sp.host_ptr()->draft_n_nodes      = 15u;
        sp.host_ptr()->kv_block_table_dev = fx.d_bt.as<int32_t>();
        sp.host_ptr()->tree_mask_dev      = d_tmask.as<uint32_t>();
        REQUIRE(sp.upload_async(stream).ok());

        PagedAttentionParams p{};
        p.q_f16           = d_q.data();
        p.k_pool          = fx.d_k_pool.data();
        p.v_pool          = fx.d_v_pool.data();
        p.gate_f16_opt    = d_gate.data();
        p.out_f32         = d_out.as<float>();
        p.step_params_dev = sp.device_ptr();
        p.T               = T;
        p.n_head_q        = nHQ;
        p.n_head_kv       = nHKV;
        p.head_dim        = D;
        p.n_kv            = nKV;
        p.q_pos_base      = nPrefix;
        p.causal          = true;
        p.k_dtype         = KvDtype::F16;
        p.v_dtype         = KvDtype::F16;
        REQUIRE(launch_paged_attention(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref(T * nHQ * D, 0.0f);
        REQUIRE(cpu_reference_paged_attention(
            h_q, fx.h_k_pool, fx.h_v_pool, h_gate, fx.block_table, tmask,
            T, nHQ, nHKV, D, nKV, nPrefix, 0u, 0u, 0.0f, true, KvDtype::F16, KvDtype::F16, ref).ok());
        CHECK(max_abs_diff_f32(download_vec<float>(d_out, T * nHQ * D), ref) < 2e-3f);
    }

    // 2. VTopK T=16 (16-block clamp) with k=256 (top-2/thread seed) & k=16 + skip_lse={false, true}
    {
        constexpr uint32_t T = 16u;
        constexpr uint32_t V = 65541u; // Non-multiple of 4 tail coverage + multi-block T>=8 clamp!
        std::vector<float> h_logits(static_cast<size_t>(T) * V);
        for (size_t i = 0; i < h_logits.size(); ++i) {
            h_logits[i] = rand_f32(rng, 12.0f);
        }
        for (uint32_t t = 0u; t < T; ++t) {
            float* row = h_logits.data() + static_cast<size_t>(t) * V;
            row[7]     = 22.0f;
            row[32768] = 22.0f;
            row[V - 1] = 24.0f + static_cast<float>(t) * 0.25f;
        }
        auto d_logits = upload_vec(dev_id, h_logits);
        auto d_out    = HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value();
        const size_t sc_b = vtopk_local_required_scratch_bytes(T, V);
        auto d_sc     = HipDeviceBuffer::allocate(sc_b, dev_id).value();

        for (uint32_t K : {16u, 256u}) {
            for (bool skip_lse : {false, true}) {
                CAPTURE(K);
                CAPTURE(skip_lse);
                VTopKLocalParams vp{};
                vp.logits_f32    = d_logits.as<float>();
                vp.out_rows_dev  = d_out.as<VTopKRow>();
                vp.scratch       = d_sc.data();
                vp.scratch_bytes = sc_b;
                vp.T             = T;
                vp.vocab_local   = V;
                vp.vocab_offset  = 0u;
                vp.k             = K;
                vp.skip_lse      = skip_lse;
                REQUIRE(launch_tp_vtopk_local(stream, vp).ok());
                REQUIRE(stream.synchronize().ok());

                const auto gpu = download_vec<VTopKRow>(d_out, T);
                for (uint32_t t = 0u; t < T; ++t) {
                    const auto ref = cpu_reference_vtopk_local_row(
                        std::span<const float>(h_logits.data() + static_cast<size_t>(t) * V, V), 0u, K);
                    CHECK(gpu[t].k == K);
                    CHECK(gpu[t].max_logit == ref.max_logit);
                    if (!skip_lse) {
                        CHECK(gpu[t].lse == doctest::Approx(ref.lse).epsilon(1e-4f));
                    }
                    for (uint32_t i = 0u; i < K; ++i) {
                        CHECK(gpu[t].ids[i] == ref.ids[i]);
                        CHECK(gpu[t].logits[i] == ref.logits[i]);
                    }
                }
            }
        }
    }

    // 3. Vectorized float4 k_logit_scale_softcap with fast_tanh_f32 across all regimes + tail
    //    AND fused logit_scale+softcap inside k_vtopk_block_pass parity check!
    {
        constexpr uint32_t T = 3u;
        constexpr uint32_t V = 1027u;
        std::vector<float> h_in(T * V);
        for (float& x : h_in) x = rand_f32(rng, 40.0f);
        // Pin exact boundary regimes for fast_tanh_f32 (|z| < 0.004, mid, |z| >= 9.5, +/-500)
        h_in[0] = 0.0f;
        h_in[1] = 0.001f * 40.0f;
        h_in[2] = -0.003f * 40.0f;
        h_in[3] = 0.004f * 40.0f;
        h_in[4] = 9.5f * 40.0f;
        h_in[5] = -9.5f * 40.0f;
        h_in[6] = 500.0f;
        h_in[7] = -500.0f;
        auto d_raw = upload_vec(dev_id, h_in);
        auto d_buf = upload_vec(dev_id, h_in);
        REQUIRE(launch_logit_scale_softcap(stream, d_buf.as<float>(), T, V, 0.75f, 30.0f).ok());
        REQUIRE(stream.synchronize().ok());
        std::vector<float> ref(T * V);
        for (size_t i = 0; i < h_in.size(); ++i) {
            ref[i] = 30.0f * std::tanh((h_in[i] * 0.75f) / 30.0f);
        }
        CHECK(max_abs_diff_f32(download_vec<float>(d_buf, T * V), ref) < 1e-5f);

        // Verify fused scale+softcap in launch_tp_vtopk_local matches standalone softcap + vtopk!
        auto d_out_fused = HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value();
        auto d_out_ref   = HipDeviceBuffer::allocate(T * sizeof(VTopKRow), dev_id).value();
        const size_t sc_b = std::max<size_t>(256u, vtopk_local_required_scratch_bytes(T, V));
        auto d_sc = HipDeviceBuffer::allocate(sc_b, dev_id).value();

        VTopKLocalParams vp_f{};
        vp_f.logits_f32    = d_raw.as<float>();
        vp_f.out_rows_dev  = d_out_fused.as<VTopKRow>();
        vp_f.scratch       = d_sc.data();
        vp_f.scratch_bytes = sc_b;
        vp_f.T             = T;
        vp_f.vocab_local   = V;
        vp_f.vocab_offset  = 0u;
        vp_f.k             = 64u;
        vp_f.logit_scale   = 0.75f;
        vp_f.softcap       = 30.0f;
        REQUIRE(launch_tp_vtopk_local(stream, vp_f).ok());

        VTopKLocalParams vp_r = vp_f;
        vp_r.logits_f32   = d_buf.as<float>();
        vp_r.out_rows_dev = d_out_ref.as<VTopKRow>();
        vp_r.logit_scale  = 1.0f;
        vp_r.softcap      = 0.0f;
        REQUIRE(launch_tp_vtopk_local(stream, vp_r).ok());
        REQUIRE(stream.synchronize().ok());

        const auto got_f = download_vec<VTopKRow>(d_out_fused, T);
        const auto got_r = download_vec<VTopKRow>(d_out_ref, T);
        for (uint32_t t = 0u; t < T; ++t) {
            CHECK(got_f[t].k == got_r[t].k);
            CHECK(got_f[t].max_logit == doctest::Approx(got_r[t].max_logit).epsilon(1e-5f));
            CHECK(got_f[t].lse == doctest::Approx(got_r[t].lse).epsilon(1e-4f));
            for (uint32_t i = 0u; i < got_r[t].k; ++i) {
                CHECK(got_f[t].ids[i] == got_r[t].ids[i]);
                CHECK(got_f[t].logits[i] == doctest::Approx(got_r[t].logits[i]).epsilon(1e-5f));
            }
        }
    }

    // 4. Vectorized kFastCompactKv128 (Q8/Q4) path inside k_paged_fa2_decode_wmma_dsplit (T=16, D=128)
    {
        constexpr uint32_t T       = 16u;
        constexpr uint32_t nHQ     = 8u;
        constexpr uint32_t nHKV    = 2u;
        constexpr uint32_t D       = 128u;
        constexpr uint32_t nKV     = 96u;
        constexpr uint32_t nPrefix = nKV - T;

        auto fx = build_paged_kv_fixture(dev_id, nKV, nHKV, D, KvDtype::Q8, KvDtype::Q4, 0xD584u);
        std::vector<uint16_t> h_q(T * nHQ * D);
        for (uint16_t& v : h_q) v = f32_to_f16(rand_f32(rng, 0.7f));
        auto d_q   = upload_vec(dev_id, h_q);
        auto d_out = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();

        auto sp = StepParamsBuffer::create(dev_id, true).value();
        sp.host_ptr()->n_kv               = nKV;
        sp.host_ptr()->pos                = nPrefix;
        sp.host_ptr()->kv_block_table_dev = fx.d_bt.as<int32_t>();
        REQUIRE(sp.upload_async(stream).ok());

        PagedAttentionParams p{};
        p.q_f16           = d_q.data();
        p.k_pool          = fx.d_k_pool.data();
        p.v_pool          = fx.d_v_pool.data();
        p.out_f32         = d_out.as<float>();
        p.step_params_dev = sp.device_ptr();
        p.T               = T;
        p.n_head_q        = nHQ;
        p.n_head_kv       = nHKV;
        p.head_dim        = D;
        p.n_kv            = nKV;
        p.q_pos_base      = nPrefix;
        p.causal          = true;
        p.k_dtype         = KvDtype::Q8;
        p.v_dtype         = KvDtype::Q4;
        REQUIRE(launch_paged_attention(stream, p).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref(T * nHQ * D, 0.0f);
        REQUIRE(cpu_reference_paged_attention(
            h_q, fx.h_k_pool, fx.h_v_pool, {}, fx.block_table, {},
            T, nHQ, nHKV, D, nKV, nPrefix, 0u, 0u, 0.0f, true, KvDtype::Q8, KvDtype::Q4, ref).ok());
        CHECK(max_abs_diff_f32(download_vec<float>(d_out, T * nHQ * D), ref) < 3e-3f);
    }
}

// ---------------------------------------------------------------------------
// 8. WP1C.1 — Fused Block-32 Q8 Quant+Push & Symmetric Q8 M-Turn Matrix
// ---------------------------------------------------------------------------
TEST_CASE("GPU: WP1C.1 k_q8_quant_and_push_peer & k_m_turn_q8 matrix (bit-identical Rank 0 == Rank 1, tight error bounds)") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    // 1. Invalid argument validation
    {
        PushPeerQ8Params bad{};
        CHECK(launch_push_peer_q8(stream, bad).ok()); // count == 0 -> safe no-op
        float dummy_f = 0.0f;
        bad.count = 32u;
        CHECK_FALSE(launch_push_peer_q8(stream, bad).ok()); // null src_f32
        bad.src_f32 = &dummy_f;
        CHECK_FALSE(launch_push_peer_q8(stream, bad).ok()); // neither local nor peer dst
        bad.local_dst_q = reinterpret_cast<int8_t*>(&dummy_f);
        CHECK_FALSE(launch_push_peer_q8(stream, bad).ok()); // missing local_dst_scales

        MTurnParams bad_m{};
        bad_m.residual_f32   = &dummy_f;
        bad_m.delta_f32      = &dummy_f;
        bad_m.pre_norm_w_f32 = &dummy_f;
        bad_m.norm_out_f16   = &dummy_f;
        bad_m.delta_local_q8 = reinterpret_cast<const int8_t*>(&dummy_f); // incomplete Q8 quadruple
        bad_m.T              = 4u;
        bad_m.H              = 256u;
        CHECK_FALSE(launch_m_turn(stream, bad_m).ok());
    }

    // 2. Shape matrix: T in {1, 63, 64, 65, 128, 512, 2048} x H in {256, 4096, 6656} + scalar fallback H=257
    struct ShapeCase {
        uint32_t T;
        uint32_t H;
        uint32_t max_grid_wgs;
        bool     include_zero_and_outlier;
    };
    const std::vector<ShapeCase> cases = {
        {1u,    256u,  0u,  false},
        {63u,   256u,  0u,  true},
        {64u,   256u,  16u, false},
        {65u,   256u,  0u,  false},
        {128u,  256u,  0u,  false},
        {512u,  256u,  0u,  false},
        {2048u, 256u,  0u,  false},
        {64u,   4096u, 0u,  false},
        {64u,   6656u, 0u,  true},
        {128u,  6656u, 32u, false},
        {512u,  6656u, 0u,  false},
        {2048u, 6656u, 0u,  false},
        {16u,   257u,  0u,  true},  // Scalar fallback k_m_turn_q8 (H % 4 != 0)
    };

    for (const auto& sc : cases) {
        CAPTURE(sc.T);
        CAPTURE(sc.H);
        const size_t N   = static_cast<size_t>(sc.T) * sc.H;
        const auto   lay = compute_tp_q8_slab_layout(N);

        uint32_t rng = 0x1C01BEEFu ^ (sc.T * 131u) ^ (sc.H * 17u);
        std::vector<float> h_res_init(N), h_d0(N), h_d1(N), h_post_w(sc.H), h_pre_w(sc.H);
        for (size_t i = 0u; i < N; ++i) {
            h_res_init[i] = rand_f32(rng, 2.0f);
            h_d0[i]       = rand_f32(rng, 2.5f);
            h_d1[i]       = rand_f32(rng, 2.5f);
        }
        if (sc.include_zero_and_outlier && sc.T >= 4u) {
            // Row 0: exact all-zero row
            std::fill(h_d0.begin(), h_d0.begin() + sc.H, 0.0f);
            std::fill(h_d1.begin(), h_d1.begin() + sc.H, 0.0f);
            // Row 1: extreme outlier element inside block 0
            h_d0[sc.H + 3u] = 50000.0f;
            h_d1[sc.H + 3u] = -49995.0f;
        }
        for (uint32_t h = 0u; h < sc.H; ++h) {
            h_post_w[h] = 0.85f + 0.3f * (static_cast<float>(h % 13u) / 12.0f);
            h_pre_w[h]  = 0.90f + 0.2f * (static_cast<float>(h % 11u) / 10.0f);
        }

        auto d_res0   = upload_vec(dev_id, h_res_init);
        auto d_res1   = upload_vec(dev_id, h_res_init);
        auto d_res_fp = upload_vec(dev_id, h_res_init);
        auto d_d0     = upload_vec(dev_id, h_d0);
        auto d_d1     = upload_vec(dev_id, h_d1);
        auto d_post_w = upload_vec(dev_id, h_post_w);
        auto d_pre_w  = upload_vec(dev_id, h_pre_w);
        auto d_norm0  = HipDeviceBuffer::allocate(N * sizeof(uint16_t), dev_id).value();
        auto d_norm1  = HipDeviceBuffer::allocate(N * sizeof(uint16_t), dev_id).value();
        auto d_norm_f = HipDeviceBuffer::allocate(N * sizeof(uint16_t), dev_id).value();

        // Local + Peer Q8 slabs for both ranks
        auto d_loc0  = HipDeviceBuffer::allocate(lay.total_bytes, dev_id).value();
        auto d_peer0 = HipDeviceBuffer::allocate(lay.total_bytes, dev_id).value();
        auto d_loc1  = HipDeviceBuffer::allocate(lay.total_bytes, dev_id).value();
        auto d_peer1 = HipDeviceBuffer::allocate(lay.total_bytes, dev_id).value();

        auto q_ptr = [](HipDeviceBuffer& b) { return b.as<int8_t>(); };
        auto s_ptr = [&](HipDeviceBuffer& b) {
            return reinterpret_cast<uint16_t*>(b.as<uint8_t>() + lay.scales_offset);
        };

        // Rank 0 pushes to local0 + peer1; Rank 1 pushes to local1 + peer0
        PushPeerQ8Params pp0{};
        pp0.src_f32          = d_d0.as<float>();
        pp0.local_dst_q      = q_ptr(d_loc0);
        pp0.local_dst_scales = s_ptr(d_loc0);
        pp0.peer_dst_q       = q_ptr(d_peer1);
        pp0.peer_dst_scales  = s_ptr(d_peer1);
        pp0.count            = N;
        pp0.max_grid_wgs     = sc.max_grid_wgs;
        REQUIRE(launch_push_peer_q8(stream, pp0).ok());

        PushPeerQ8Params pp1{};
        pp1.src_f32          = d_d1.as<float>();
        pp1.local_dst_q      = q_ptr(d_loc1);
        pp1.local_dst_scales = s_ptr(d_loc1);
        pp1.peer_dst_q       = q_ptr(d_peer0);
        pp1.peer_dst_scales  = s_ptr(d_peer0);
        pp1.count            = N;
        pp1.max_grid_wgs     = sc.max_grid_wgs;
        REQUIRE(launch_push_peer_q8(stream, pp1).ok());

        // Verify local_q == peer_q copy AND matches CPU reference on small/medium shapes
        if (N <= 65536u) {
            REQUIRE(stream.synchronize().ok());
            const auto slab0_loc  = download_vec<uint8_t>(d_loc0, lay.total_bytes);
            const auto slab0_peer = download_vec<uint8_t>(d_peer1, lay.total_bytes);
            CHECK(std::memcmp(slab0_loc.data(), slab0_peer.data(), N) == 0);
            CHECK(std::memcmp(slab0_loc.data() + lay.scales_offset,
                              slab0_peer.data() + lay.scales_offset,
                              lay.n_blocks * sizeof(uint16_t)) == 0);

            std::vector<int8_t>   cpu_q(N);
            std::vector<uint16_t> cpu_s(lay.n_blocks);
            cpu_quantize_q8_slab(h_d0.data(), cpu_q.data(), cpu_s.data(), N);
            const uint16_t* gpu_s = reinterpret_cast<const uint16_t*>(slab0_loc.data() + lay.scales_offset);
            const int8_t*   gpu_q = reinterpret_cast<const int8_t*>(slab0_loc.data());
            for (size_t b = 0u; b < lay.n_blocks; ++b) {
                CHECK(gpu_s[b] == cpu_s[b]);
            }
            for (size_t i = 0u; i < N; ++i) {
                CHECK(std::abs(static_cast<int>(gpu_q[i]) - static_cast<int>(cpu_q[i])) <= 1);
            }
        }

        // Launch symmetric Q8 M-turn on Rank 0 (peer_first=false) and Rank 1 (peer_first=true)
        MTurnParams m0{};
        m0.residual_f32          = d_res0.as<float>();
        m0.delta_f32             = d_d0.as<float>();
        m0.delta_local_q8        = q_ptr(d_loc0);
        m0.delta_local_q8_scales = s_ptr(d_loc0);
        m0.delta_peer_q8         = q_ptr(d_peer0);
        m0.delta_peer_q8_scales  = s_ptr(d_peer0);
        m0.post_norm_w_f32       = d_post_w.as<float>();
        m0.pre_norm_w_f32        = d_pre_w.as<float>();
        m0.norm_out_f16          = d_norm0.data();
        m0.T                     = sc.T;
        m0.H                     = sc.H;
        m0.rms_eps               = 1e-5f;
        m0.peer_first_order      = false;

        MTurnParams m1           = m0;
        m1.residual_f32          = d_res1.as<float>();
        m1.delta_f32             = d_d1.as<float>();
        m1.delta_local_q8        = q_ptr(d_loc1);
        m1.delta_local_q8_scales = s_ptr(d_loc1);
        m1.delta_peer_q8         = q_ptr(d_peer1);
        m1.delta_peer_q8_scales  = s_ptr(d_peer1);
        m1.norm_out_f16          = d_norm1.data();
        m1.peer_first_order      = true;

        // Exact FP32 baseline M-turn
        MTurnParams mf{};
        mf.residual_f32     = d_res_fp.as<float>();
        mf.delta_f32        = d_d0.as<float>();
        mf.delta_peer_f32   = d_d1.as<float>();
        mf.post_norm_w_f32  = d_post_w.as<float>();
        mf.pre_norm_w_f32   = d_pre_w.as<float>();
        mf.norm_out_f16     = d_norm_f.data();
        mf.T                = sc.T;
        mf.H                = sc.H;
        mf.rms_eps          = 1e-5f;
        mf.peer_first_order = false;

        REQUIRE(launch_m_turn(stream, m0).ok());
        REQUIRE(launch_m_turn(stream, m1).ok());
        REQUIRE(launch_m_turn(stream, mf).ok());
        REQUIRE(stream.synchronize().ok());

        const auto out_r0  = download_vec<float>(d_res0, N);
        const auto out_r1  = download_vec<float>(d_res1, N);
        const auto out_rfp = download_vec<float>(d_res_fp, N);
        const auto out_n0  = download_vec<uint16_t>(d_norm0, N);
        const auto out_n1  = download_vec<uint16_t>(d_norm1, N);
        const auto out_nfp = download_vec<uint16_t>(d_norm_f, N);

        // STRICT bit-identical symmetry across Rank 0 and Rank 1!
        REQUIRE(std::memcmp(out_r0.data(), out_r1.data(), N * sizeof(float)) == 0);
        REQUIRE(std::memcmp(out_n0.data(), out_n1.data(), N * sizeof(uint16_t)) == 0);

        // Numerical accuracy vs exact FP32 baseline (skipping intentional extreme-outlier row 1)
        double sq_err_res = 0.0, sq_ref_res = 0.0;
        double sq_err_nrm = 0.0, sq_ref_nrm = 0.0;
        size_t checked = 0u;
        for (uint32_t t = 0u; t < sc.T; ++t) {
            if (sc.include_zero_and_outlier && t == 1u) {
                for (uint32_t h = 0u; h < sc.H; ++h) {
                    REQUIRE(std::isfinite(out_r0[static_cast<size_t>(t) * sc.H + h]));
                }
                continue;
            }
            for (uint32_t h = 0u; h < sc.H; ++h) {
                const size_t idx = static_cast<size_t>(t) * sc.H + h;
                REQUIRE(std::isfinite(out_r0[idx]));
                const double er = static_cast<double>(out_r0[idx]) - static_cast<double>(out_rfp[idx]);
                const double rr = static_cast<double>(out_rfp[idx]);
                sq_err_res += er * er;
                sq_ref_res += rr * rr;

                const double en = static_cast<double>(f16_to_f32(out_n0[idx])) -
                                  static_cast<double>(f16_to_f32(out_nfp[idx]));
                const double rn = static_cast<double>(f16_to_f32(out_nfp[idx]));
                sq_err_nrm += en * en;
                sq_ref_nrm += rn * rn;
                ++checked;
            }
        }
        if (checked > 0u) {
            const double rmse_res = std::sqrt(sq_err_res / static_cast<double>(checked));
            const double rel_res  = std::sqrt(sq_err_res / std::max(sq_ref_res, 1e-12));
            const double rel_nrm  = std::sqrt(sq_err_nrm / std::max(sq_ref_nrm, 1e-12));
            INFO("T=" << sc.T << " H=" << sc.H << " rmse_res=" << rmse_res
                 << " rel_res=" << rel_res << " rel_nrm=" << rel_nrm);
            CHECK(rmse_res < 1e-2);
            CHECK(rel_res < 1.5e-2);
            CHECK(rel_nrm < 1.5e-2);
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Issue #7c Regression: Long-Context WMMA GQA-4 Split-KV (16/32 splits at 4K/16K)
//     Parity vs 1-split dsplit, 5x bit-determinism, DFS padded dummy slot zero-NaN,
//     AND SWA 1-split clamp at n_kv = 16384 with zero Split-KV scratch!
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Long-context WMMA GQA-4 Split-KV (num_splits=16/32 at n_kv=4096/16384) parity + SWA 1-split clamp") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    uint32_t rng = 0x7C16384u;

    constexpr uint32_t T        = 16u;
    constexpr uint32_t nHQ      = 32u;
    constexpr uint32_t nHKV     = 4u;
    constexpr uint32_t D        = 128u;
    constexpr uint32_t kMaxKv   = 16384u;

    auto fx = build_paged_kv_fixture(dev_id, kMaxKv, nHKV, D, KvDtype::Q8, KvDtype::Q8, 0x7C50u);

    std::vector<uint16_t> h_q(T * nHQ * D), h_gate(T * nHQ * D);
    for (auto& x : h_q)    x = f32_to_f16(rand_f32(rng, 0.8f));
    for (auto& x : h_gate) x = f32_to_f16(rand_f32(rng, 2.0f));
    auto d_q    = upload_vec(dev_id, h_q);
    auto d_gate = upload_vec(dev_id, h_gate);

    // 15-node DFS tree + padded dummy slot 15 (mask=0 -> must remain finite zero!)
    const std::vector<int32_t> parents = {-1, 0, 1, 2, 3, 2, 5, 1, 7, 8, 0, 10, 11, 10, 13, -2};
    std::vector<uint32_t> tmask(T, 0u);
    for (uint32_t i = 0u; i < 15u; ++i) {
        int32_t cur = static_cast<int32_t>(i);
        while (cur >= 0) {
            tmask[i] |= (1u << static_cast<uint32_t>(cur));
            cur = parents[static_cast<size_t>(cur)];
        }
    }
    tmask[15] = 0u;
    auto d_tmask = upload_vec(dev_id, tmask);

    auto sp = StepParamsBuffer::create(dev_id, true).value();
    const size_t sc_bytes = paged_attention_required_scratch_bytes(T, nHQ, D, kMaxKv);
    REQUIRE(sc_bytes > 0u);
    auto d_scratch = HipDeviceBuffer::allocate(sc_bytes, dev_id).value();

    auto d_o32_split = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();
    auto d_o16_split = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(uint16_t), dev_id).value();
    auto d_o32_ref1  = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(float), dev_id).value();
    auto d_o16_ref1  = HipDeviceBuffer::allocate(T * nHQ * D * sizeof(uint16_t), dev_id).value();

    // (A) Auto Split-KV GQA-4 at n_kv = 4096 (16 splits) & n_kv = 16384 (32 splits) vs 1-split dsplit
    for (const uint32_t n_kv : {4096u, 16384u}) {
        CAPTURE(n_kv);
        const uint32_t expected_splits = select_paged_attention_splits(T, nHQ, D, n_kv);
        CHECK(expected_splits == (n_kv == 4096u ? 16u : 32u));

        sp.host_ptr()->n_kv               = n_kv;
        sp.host_ptr()->pos                = n_kv - T;
        sp.host_ptr()->kv_block_table_dev = fx.d_bt.as<int32_t>();
        sp.host_ptr()->tree_mask_dev      = d_tmask.as<uint32_t>();
        REQUIRE(sp.upload_async(stream).ok());

        PagedAttentionParams p_split{};
        p_split.q_f16           = d_q.data();
        p_split.k_pool          = fx.d_k_pool.data();
        p_split.v_pool          = fx.d_v_pool.data();
        p_split.gate_f16_opt    = d_gate.data();
        p_split.out_f16         = d_o16_split.data();
        p_split.out_f32         = d_o32_split.as<float>();
        p_split.step_params_dev = sp.device_ptr();
        p_split.scratch         = d_scratch.data();
        p_split.scratch_bytes   = sc_bytes;
        p_split.T               = T;
        p_split.n_head_q        = nHQ;
        p_split.n_head_kv       = nHKV;
        p_split.head_dim        = D;
        p_split.max_n_kv_hint   = n_kv;
        p_split.causal          = true;
        p_split.k_dtype         = KvDtype::Q8;
        p_split.v_dtype         = KvDtype::Q8;

        PagedAttentionParams p_ref1 = p_split;
        p_ref1.out_f16             = d_o16_ref1.data();
        p_ref1.out_f32             = d_o32_ref1.as<float>();
        p_ref1.num_splits_override = 1u;

        REQUIRE(launch_paged_attention(stream, p_split).ok());
        REQUIRE(launch_paged_attention(stream, p_ref1).ok());
        REQUIRE(stream.synchronize().ok());

        const auto got_f32 = download_vec<float>(d_o32_split, T * nHQ * D);
        const auto ref_f32 = download_vec<float>(d_o32_ref1,  T * nHQ * D);
        const auto got_f16 = download_vec<uint16_t>(d_o16_split, T * nHQ * D);
        const auto ref_f16 = download_vec<uint16_t>(d_o16_ref1,  T * nHQ * D);

        for (float v : got_f32) {
            REQUIRE(std::isfinite(v));
        }
        CHECK(max_abs_diff_f32(got_f32, ref_f32) < 2e-3f);
        CHECK(max_abs_diff_f16(got_f16, ref_f16) < 4e-3f);

        // 5x back-to-back bit-exact determinism on 32-split path
        if (n_kv == 16384u) {
            for (int iter = 0; iter < 5; ++iter) {
                REQUIRE(launch_paged_attention(stream, p_split).ok());
                REQUIRE(stream.synchronize().ok());
                const auto run_i = download_vec<float>(d_o32_split, T * nHQ * D);
                CHECK(std::memcmp(got_f32.data(), run_i.data(), got_f32.size() * sizeof(float)) == 0);
            }
        }
    }

    // (B) SWA 1-split clamp at n_kv = 16384 (swa_window = 1024, swa_ring_blocks = 65):
    //     Passing scratch = nullptr / scratch_bytes = 0 PROVES launch_paged_attention clamped
    //     n_kv_hint to swa_window -> num_splits == 1 (zero unnecessary Split-KV merges on SWA layers!).
    {
        constexpr uint32_t swa  = 1024u;
        constexpr uint32_t ring = 65u;
        auto fx_swa = build_paged_kv_fixture(dev_id, kMaxKv, nHKV, D, KvDtype::Q8, KvDtype::Q8, 0x7C99u, ring);

        sp.host_ptr()->n_kv               = kMaxKv;
        sp.host_ptr()->pos                = kMaxKv - T;
        sp.host_ptr()->kv_block_table_dev = fx_swa.d_bt.as<int32_t>();
        sp.host_ptr()->tree_mask_dev      = d_tmask.as<uint32_t>();
        REQUIRE(sp.upload_async(stream).ok());

        PagedAttentionParams p_swa{};
        p_swa.q_f16           = d_q.data();
        p_swa.k_pool          = fx_swa.d_k_pool.data();
        p_swa.v_pool          = fx_swa.d_v_pool.data();
        p_swa.gate_f16_opt    = d_gate.data();
        p_swa.out_f32         = d_o32_split.as<float>();
        p_swa.step_params_dev = sp.device_ptr();
        p_swa.scratch         = nullptr; // Zero scratch -> MUST stay 1-split!
        p_swa.scratch_bytes   = 0u;
        p_swa.T               = T;
        p_swa.n_head_q        = nHQ;
        p_swa.n_head_kv       = nHKV;
        p_swa.head_dim        = D;
        p_swa.max_n_kv_hint   = kMaxKv;
        p_swa.swa_window      = swa;
        p_swa.swa_ring_blocks = ring;
        p_swa.causal          = true;
        p_swa.k_dtype         = KvDtype::Q8;
        p_swa.v_dtype         = KvDtype::Q8;

        REQUIRE(launch_paged_attention(stream, p_swa).ok());
        REQUIRE(stream.synchronize().ok());

        std::vector<float> ref_swa(T * nHQ * D, 0.0f);
        REQUIRE(cpu_reference_paged_attention(
            h_q, fx_swa.h_k_pool, fx_swa.h_v_pool, h_gate, fx_swa.block_table, tmask,
            T, nHQ, nHKV, D, kMaxKv, kMaxKv - T, swa, ring, 0.0f, true,
            KvDtype::Q8, KvDtype::Q8, ref_swa).ok());
        CHECK(max_abs_diff_f32(download_vec<float>(d_o32_split, T * nHQ * D), ref_swa) < 1.5e-3f);
    }

    // (C) Live GPU 512 vs 32K Decode Attention Timing (13 Full Muse layers, T=16, Q8/Q8 KV, 32Q/4KV, D=128):
    //     Compares old broken num_splits=1 (dsplit) vs Issue #7c auto Split-KV GQA-4 (1 -> 16 -> 32 splits).
    {
        constexpr uint32_t kCtx32K = 32768u;
        auto fx32 = build_paged_kv_fixture(dev_id, kCtx32K, nHKV, D, KvDtype::Q8, KvDtype::Q8, 0x32000u);
        auto ev0  = HipEvent::create(dev_id, true).value();
        auto ev1  = HipEvent::create(dev_id, true).value();
        const size_t sc32 = paged_attention_required_scratch_bytes(T, nHQ, D, kCtx32K);
        auto d_sc32 = HipDeviceBuffer::allocate(sc32, dev_id).value();

        auto time_ctx = [&](uint32_t n_kv, uint32_t override_splits) -> double {
            sp.host_ptr()->n_kv               = n_kv;
            sp.host_ptr()->pos                = n_kv - T;
            sp.host_ptr()->kv_block_table_dev = fx32.d_bt.as<int32_t>();
            sp.host_ptr()->tree_mask_dev      = d_tmask.as<uint32_t>();
            REQUIRE(sp.upload_async(stream).ok());

            PagedAttentionParams p{};
            p.q_f16               = d_q.data();
            p.k_pool              = fx32.d_k_pool.data();
            p.v_pool              = fx32.d_v_pool.data();
            p.gate_f16_opt        = d_gate.data();
            p.out_f16             = d_o16_split.data();
            p.step_params_dev     = sp.device_ptr();
            p.scratch             = d_sc32.data();
            p.scratch_bytes       = sc32;
            p.T                   = T;
            p.n_head_q            = nHQ;
            p.n_head_kv           = nHKV;
            p.head_dim            = D;
            p.max_n_kv_hint       = n_kv;
            p.num_splits_override = override_splits;
            p.causal              = true;
            p.k_dtype             = KvDtype::Q8;
            p.v_dtype             = KvDtype::Q8;

            for (int w = 0; w < 3; ++w) REQUIRE(launch_paged_attention(stream, p).ok());
            REQUIRE(stream.synchronize().ok());
            constexpr int kIters = 26; // 2x 13 Full layers
            REQUIRE(stream.record(ev0).ok());
            for (int i = 0; i < kIters; ++i) REQUIRE(launch_paged_attention(stream, p).ok());
            REQUIRE(stream.record(ev1).ok());
            REQUIRE(ev1.synchronize().ok());
            return static_cast<double>(HipEvent::elapsed_ms(ev0, ev1).value()) / static_cast<double>(kIters);
        };

        for (const uint32_t n_kv : {512u, 4096u, 16384u, 32768u}) {
            const uint32_t auto_s  = select_paged_attention_splits(T, nHQ, D, n_kv);
            const double   ms_1    = time_ctx(n_kv, 1u);
            const double   ms_auto = time_ctx(n_kv, 0u);
            std::printf(
                "[FA2 32K Bench] n_kv=%5u | 1-split: %.3f ms/layer (13L=%.2f ms) | auto(%2u-split): %.3f ms/layer (13L=%.2f ms) | speedup=%.2fx\n",
                n_kv, ms_1, ms_1 * 13.0, auto_s, ms_auto, ms_auto * 13.0, ms_1 / std::max(ms_auto, 1e-6));
            std::fflush(stdout);
            if (n_kv == 32768u) {
                CHECK(ms_auto < ms_1); // Split-KV GQA-4 strictly beats 1-split at 32K!
            }
        }
    }

    // (D) Target-1 Regression: Muse-Glimmer GQA-16 (32Q / 2KV -> 8-wave k_paged_fa2_decode_wmma_gqa8)
    //     + vectorized 128-bit D=128 k_paged_fa2_merge across F16/F16 & Q8/Q4 at 16/32 splits.
    {
        constexpr uint32_t kGqa16KvHeads = 2u;
        for (const auto [k_dt, v_dt] : std::array<std::pair<KvDtype, KvDtype>, 2>{
                 {{KvDtype::F16, KvDtype::F16}, {KvDtype::Q8, KvDtype::Q4}}}) {
            auto fx16 = build_paged_kv_fixture(dev_id, kMaxKv, kGqa16KvHeads, D, k_dt, v_dt, 0x9070u);
            for (const uint32_t n_kv : {512u, 4096u, 16384u}) {
                CAPTURE(n_kv);
                sp.host_ptr()->n_kv               = n_kv;
                sp.host_ptr()->pos                = n_kv - T;
                sp.host_ptr()->kv_block_table_dev = fx16.d_bt.as<int32_t>();
                sp.host_ptr()->tree_mask_dev      = d_tmask.as<uint32_t>();
                REQUIRE(sp.upload_async(stream).ok());

                PagedAttentionParams p_gqa8{};
                p_gqa8.q_f16           = d_q.data();
                p_gqa8.k_pool          = fx16.d_k_pool.data();
                p_gqa8.v_pool          = fx16.d_v_pool.data();
                p_gqa8.gate_f16_opt    = d_gate.data();
                p_gqa8.out_f16         = d_o16_split.data();
                p_gqa8.out_f32         = d_o32_split.as<float>();
                p_gqa8.step_params_dev = sp.device_ptr();
                p_gqa8.scratch         = d_scratch.data();
                p_gqa8.scratch_bytes   = sc_bytes;
                p_gqa8.T               = T;
                p_gqa8.n_head_q        = nHQ;
                p_gqa8.n_head_kv       = kGqa16KvHeads;
                p_gqa8.head_dim        = D;
                p_gqa8.max_n_kv_hint   = n_kv;
                p_gqa8.causal          = true;
                p_gqa8.k_dtype         = k_dt;
                p_gqa8.v_dtype         = v_dt;

                PagedAttentionParams p_ref = p_gqa8;
                p_ref.out_f16             = d_o16_ref1.data();
                p_ref.out_f32             = d_o32_ref1.as<float>();
                p_ref.num_splits_override = 1u;

                REQUIRE(launch_paged_attention(stream, p_gqa8).ok());
                REQUIRE(launch_paged_attention(stream, p_ref).ok());
                REQUIRE(stream.synchronize().ok());

                const auto got32 = download_vec<float>(d_o32_split, T * nHQ * D);
                const auto ref32 = download_vec<float>(d_o32_ref1,  T * nHQ * D);
                const auto got16 = download_vec<uint16_t>(d_o16_split, T * nHQ * D);
                const auto ref16 = download_vec<uint16_t>(d_o16_ref1,  T * nHQ * D);
                for (float v : got32) {
                    REQUIRE(std::isfinite(v));
                }
                CHECK(max_abs_diff_f32(got32, ref32) < 2.5e-3f);
                CHECK(max_abs_diff_f16(got16, ref16) < 4.5e-3f);
            }
        }
    }

    // (E) Round 1 CAT3-BLOCKER-3 Regression:
    //     1) 42-split k_paged_fa2_merge (2-pass Wave32 > 32 splits for 42-WGP RX 7900 XT TP=2: 16Q/1KV, D=128)
    //     2) 2048-token SWA window on pipelined gqa8 (WGP-aligned split-KV vs single-pass dsplit reference)
    {
        constexpr uint32_t kTp2Hq  = 16u;
        constexpr uint32_t kTp2Hkv = 1u;
        const size_t sc42_bytes = paged_attention_required_scratch_bytes(T, kTp2Hq, D, kMaxKv, 42u);
        auto d_sc42 = HipDeviceBuffer::allocate(sc42_bytes, dev_id).value();

        for (const auto [k_dt, v_dt] : std::array<std::pair<KvDtype, KvDtype>, 2>{
                 {{KvDtype::F16, KvDtype::F16}, {KvDtype::Q8, KvDtype::Q4}}}) {
            auto fx_tp2 = build_paged_kv_fixture(dev_id, kMaxKv, kTp2Hkv, D, k_dt, v_dt, 0x7900u);
            for (const uint32_t n_kv : {2048u, 16384u}) {
                CAPTURE(n_kv);
                sp.host_ptr()->n_kv               = n_kv;
                sp.host_ptr()->pos                = n_kv - T;
                sp.host_ptr()->kv_block_table_dev = fx_tp2.d_bt.as<int32_t>();
                sp.host_ptr()->tree_mask_dev      = d_tmask.as<uint32_t>();
                REQUIRE(sp.upload_async(stream).ok());

                PagedAttentionParams p_test{};
                p_test.q_f16           = d_q.data();
                p_test.k_pool          = fx_tp2.d_k_pool.data();
                p_test.v_pool          = fx_tp2.d_v_pool.data();
                p_test.gate_f16_opt    = d_gate.data();
                p_test.out_f16         = d_o16_split.data();
                p_test.out_f32         = d_o32_split.as<float>();
                p_test.step_params_dev = sp.device_ptr();
                p_test.scratch         = d_sc42.data();
                p_test.scratch_bytes   = sc42_bytes;
                p_test.T               = T;
                p_test.n_head_q        = kTp2Hq;
                p_test.n_head_kv       = kTp2Hkv;
                p_test.head_dim        = D;
                p_test.max_n_kv_hint   = n_kv;
                p_test.causal          = true;
                p_test.k_dtype         = k_dt;
                p_test.v_dtype         = v_dt;
                p_test.num_splits_override = (n_kv == 16384u) ? 42u : 0u;

                PagedAttentionParams p_ref = p_test;
                p_ref.out_f16              = d_o16_ref1.data();
                p_ref.out_f32              = d_o32_ref1.as<float>();
                p_ref.num_splits_override  = 1u;

                REQUIRE(launch_paged_attention(stream, p_test).ok());
                REQUIRE(launch_paged_attention(stream, p_ref).ok());
                REQUIRE(stream.synchronize().ok());

                const auto got32 = download_vec<float>(d_o32_split, T * kTp2Hq * D);
                const auto ref32 = download_vec<float>(d_o32_ref1,  T * kTp2Hq * D);
                const auto got16 = download_vec<uint16_t>(d_o16_split, T * kTp2Hq * D);
                const auto ref16 = download_vec<uint16_t>(d_o16_ref1,  T * kTp2Hq * D);
                for (float v : got32) {
                    REQUIRE(std::isfinite(v));
                }
                CHECK(max_abs_diff_f32(got32, ref32) < 2.5e-3f);
                CHECK(max_abs_diff_f16(got16, ref16) < 4.5e-3f);
            }
        }
    }

    // (F) Round 2 CAT5-R2-H1(b) Regression:
    //     Warm small-prefill Split-KV WMMA (17 <= T <= 128 when n_kv >= 2048) matches single-split
    //     k_paged_fa2_prefill_wmma across non-multiple-of-16 T (24, 31, 91, 117), Full & SWA 2048,
    //     1x (32Q/2KV) & TP=2 (16Q/1KV), F16 & Q8/Q4, within tight FP16 WMMA tolerance & zero extra scratch!
    {
        constexpr uint32_t kMaxWarmT = 128u;
        const uint32_t wgp_cnt = query_paged_attention_device_wgp_count(dev_id);
        const size_t sc16_bytes = paged_attention_required_scratch_bytes(16u, nHQ, D, kMaxKv, 0u, wgp_cnt);
        for (uint32_t tw : {24u, 31u, 64u, 91u, 117u, 128u}) {
            CHECK(select_paged_attention_splits(tw, nHQ, D, 512u, 0u, wgp_cnt) == 1u); // Short KV stays unsplit
            CHECK(select_paged_attention_splits(tw, nHQ, D, 2048u, 0u, wgp_cnt) >= 2u);
            CHECK(select_paged_attention_splits(tw, nHQ, D, 16384u, 0u, wgp_cnt) >= 2u);
            CHECK(paged_attention_required_scratch_bytes(tw, nHQ, D, kMaxKv, 0u, wgp_cnt) <= sc16_bytes);
        }

        std::vector<uint16_t> h_qw(kMaxWarmT * nHQ * D);
        std::vector<uint16_t> h_gatew(kMaxWarmT * nHQ * D);
        uint32_t rng_w = 0xC475u;
        for (auto& v : h_qw)    { v = f32_to_f16(rand_f32(rng_w, 0.35f)); }
        for (auto& v : h_gatew) { v = f32_to_f16(rand_f32(rng_w, 0.70f)); }
        auto d_qw       = HipDeviceBuffer::allocate(h_qw.size() * sizeof(uint16_t), dev_id).value();
        auto d_gatew    = HipDeviceBuffer::allocate(h_gatew.size() * sizeof(uint16_t), dev_id).value();
        auto d_o16_wsp  = HipDeviceBuffer::allocate(kMaxWarmT * nHQ * D * sizeof(uint16_t), dev_id).value();
        auto d_o32_wsp  = HipDeviceBuffer::allocate(kMaxWarmT * nHQ * D * sizeof(float), dev_id).value();
        auto d_o16_wref = HipDeviceBuffer::allocate(kMaxWarmT * nHQ * D * sizeof(uint16_t), dev_id).value();
        auto d_o32_wref = HipDeviceBuffer::allocate(kMaxWarmT * nHQ * D * sizeof(float), dev_id).value();
        auto d_scw      = HipDeviceBuffer::allocate(std::max<size_t>(sc16_bytes, 256u), dev_id).value();
        REQUIRE(d_qw.copy_from_host(h_qw.data(), h_qw.size() * sizeof(uint16_t)).ok());
        REQUIRE(d_gatew.copy_from_host(h_gatew.data(), h_gatew.size() * sizeof(uint16_t)).ok());

        for (const auto [k_dt, v_dt] : std::array<std::pair<KvDtype, KvDtype>, 2>{
                 {{KvDtype::F16, KvDtype::F16}, {KvDtype::Q8, KvDtype::Q4}}}) {
            auto fx_w = build_paged_kv_fixture(dev_id, kMaxKv, nHKV, D, k_dt, v_dt, 0x517Bu);
            for (const uint32_t tw : {24u, 31u, 91u, 117u}) {
                for (const uint32_t swa_w : {0u, 2048u}) {
                    const uint32_t n_kv = (swa_w > 0u) ? 4096u : 8192u;
                    CAPTURE(tw);
                    CAPTURE(swa_w);
                    CAPTURE(n_kv);
                    PagedAttentionParams p_split{};
                    p_split.q_f16           = d_qw.data();
                    p_split.k_pool          = fx_w.d_k_pool.data();
                    p_split.v_pool          = fx_w.d_v_pool.data();
                    p_split.gate_f16_opt    = d_gatew.data();
                    p_split.out_f16         = d_o16_wsp.data();
                    p_split.out_f32         = d_o32_wsp.as<float>();
                    p_split.block_table_dev = fx_w.d_bt.as<int32_t>();
                    p_split.scratch         = d_scw.data();
                    p_split.scratch_bytes   = sc16_bytes;
                    p_split.T               = tw;
                    p_split.n_head_q        = nHQ;
                    p_split.n_head_kv       = nHKV;
                    p_split.head_dim        = D;
                    p_split.n_kv            = n_kv;
                    p_split.q_pos_base      = n_kv - tw;
                    p_split.swa_window      = swa_w;
                    p_split.causal          = true;
                    p_split.k_dtype         = k_dt;
                    p_split.v_dtype         = v_dt;

                    PagedAttentionParams p_ref = p_split;
                    p_ref.out_f16              = d_o16_wref.data();
                    p_ref.out_f32              = d_o32_wref.as<float>();
                    p_ref.num_splits_override  = 1u;

                    REQUIRE(launch_paged_attention(stream, p_split).ok());
                    REQUIRE(launch_paged_attention(stream, p_ref).ok());
                    REQUIRE(stream.synchronize().ok());

                    const auto got32 = download_vec<float>(d_o32_wsp, tw * nHQ * D);
                    const auto ref32 = download_vec<float>(d_o32_wref, tw * nHQ * D);
                    const auto got16 = download_vec<uint16_t>(d_o16_wsp, tw * nHQ * D);
                    const auto ref16 = download_vec<uint16_t>(d_o16_wref, tw * nHQ * D);
                    for (float v : got32) {
                        REQUIRE(std::isfinite(v));
                    }
                    CHECK(max_abs_diff_f32(got32, ref32) < 2.5e-3f);
                    CHECK(max_abs_diff_f16(got16, ref16) < 4.5e-3f);
                }
            }
        }
    }
}
