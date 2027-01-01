#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "valinor/engine/blocks/recurrent_block.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/gemm.hpp"
#include "valinor/engine/kernels/mamba2.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/tp_world.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::blocks;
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

float rand_f32(uint32_t& rng, float scale = 0.5f) noexcept {
    return (static_cast<int32_t>(next_rng(rng) % 2001u) - 1000) * 0.001f * scale;
}

inline void put_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

template <typename T>
HipDeviceBuffer upload_vec(int dev_id, const std::vector<T>& host) {
    const size_t bytes = std::max<size_t>(host.size() * sizeof(T), 256u);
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

float max_abs_diff_f16(std::span<const uint16_t> a, std::span<const uint16_t> b) noexcept {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        const float fa = f16_to_f32(a[i]);
        const float fb = f16_to_f32(b[i]);
        if (std::isnan(fa) || std::isnan(fb) || std::isinf(fa) || std::isinf(fb)) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(fa - fb));
    }
    return m;
}

float max_abs_diff_f32(std::span<const float> a, std::span<const float> b) noexcept {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i]) || std::isinf(a[i]) || std::isinf(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

struct Mamba2HostWeights {
    Mamba2Config       cfg{};
    std::vector<float> conv_w;
    std::vector<float> conv_bias;
    std::vector<float> A;
    std::vector<float> D;
    std::vector<float> dt_bias;
    std::vector<float> norm_w;
};

struct Mamba2DeviceWeights {
    HipDeviceBuffer conv_w;
    HipDeviceBuffer conv_bias;
    HipDeviceBuffer A;
    HipDeviceBuffer D;
    HipDeviceBuffer dt_bias;
    HipDeviceBuffer norm_w;
};

Mamba2HostWeights make_host_weights(
    const Mamba2Config& cfg,
    uint32_t seed,
    bool include_extreme_cascade3_a = false) {
    Mamba2HostWeights w{};
    w.cfg = cfg;
    uint32_t rng = seed ? seed : 1u;
    w.conv_w.resize(static_cast<size_t>(cfg.conv_dim()) * cfg.d_conv);
    w.conv_bias.resize(cfg.conv_dim());
    w.A.resize(cfg.n_heads);
    w.D.resize(cfg.n_heads);
    w.dt_bias.resize(cfg.n_heads);
    w.norm_w.resize(cfg.d_inner());

    for (float& v : w.conv_w) v = rand_f32(rng, 0.3f);
    for (float& v : w.conv_bias) v = rand_f32(rng, 0.2f);
    for (uint32_t h = 0u; h < cfg.n_heads; ++h) {
        if (include_extreme_cascade3_a && h == 0u) {
            w.A[h]       = -1752.41f;
            w.dt_bias[h] = 21.25f;
        } else if (include_extreme_cascade3_a && h == 1u) {
            w.A[h]       = -0.000503589f;
            w.dt_bias[h] = -9.75f;
        } else {
            w.A[h]       = -(0.02f + std::fabs(rand_f32(rng, 2.5f)));
            w.dt_bias[h] = rand_f32(rng, 1.5f);
        }
        w.D[h] = 0.25f + rand_f32(rng, 1.2f);
    }
    for (float& v : w.norm_w) v = 0.5f + std::fabs(rand_f32(rng, 0.6f));
    return w;
}

Mamba2DeviceWeights upload_weights(int dev_id, const Mamba2HostWeights& w) {
    Mamba2DeviceWeights d{};
    d.conv_w    = upload_vec(dev_id, w.conv_w);
    d.conv_bias = upload_vec(dev_id, w.conv_bias);
    d.A         = upload_vec(dev_id, w.A);
    d.D         = upload_vec(dev_id, w.D);
    d.dt_bias   = upload_vec(dev_id, w.dt_bias);
    d.norm_w    = upload_vec(dev_id, w.norm_w);
    return d;
}

std::vector<uint16_t> make_proj_f16(const Mamba2Config& cfg, uint32_t T, uint32_t seed) {
    uint32_t rng = seed ? seed : 1u;
    std::vector<uint16_t> proj(static_cast<size_t>(T) * cfg.proj_dim());
    for (uint16_t& h : proj) {
        h = f32_to_f16(rand_f32(rng, 0.6f));
    }
    return proj;
}

std::vector<float> make_rand_vec(size_t n, uint32_t seed, float scale) {
    uint32_t rng = seed ? seed : 1u;
    std::vector<float> v(n);
    for (float& x : v) x = rand_f32(rng, scale);
    return v;
}

// Quantize FP32 row-major matrix [rows, cols] into raw GGUF Q8_0 or BF16 and repack into RdnaTile32x256.
struct RepackedWeight {
    std::vector<uint8_t> raw_gguf;
    std::vector<uint8_t> repacked;
    HipDeviceBuffer      dev;
    WeightTensor         tensor;
};

RepackedWeight encode_and_repack_matrix(
    int dev_id,
    QuantId quant,
    const std::vector<float>& f32_mat,
    uint32_t rows,
    uint32_t cols) {
    RepackedWeight out{};
    const uint64_t row_bytes = raw_gguf_row_bytes(quant, cols);
    REQUIRE(row_bytes > 0u);
    out.raw_gguf.assign(static_cast<size_t>(row_bytes * rows), 0u);

    if (quant == QuantId::BF16) {
        for (uint32_t r = 0u; r < rows; ++r) {
            uint8_t* dst = out.raw_gguf.data() + static_cast<size_t>(r) * row_bytes;
            for (uint32_t c = 0u; c < cols; ++c) {
                put_le16(dst + c * 2u, f32_to_bf16(f32_mat[static_cast<size_t>(r) * cols + c]));
            }
        }
    } else {
        REQUIRE(quant == QuantId::Q8_0);
        REQUIRE((cols % 32u) == 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            uint8_t* dst = out.raw_gguf.data() + static_cast<size_t>(r) * row_bytes;
            for (uint32_t b = 0u; b < cols / 32u; ++b) {
                const float* src = f32_mat.data() + static_cast<size_t>(r) * cols + b * 32u;
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    amax = std::max(amax, std::fabs(src[i]));
                }
                const float    d    = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const uint16_t d_h  = f32_to_f16(d);
                const float    d_q  = f16_to_f32(d_h);
                const float    inv  = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                uint8_t*       blk  = dst + static_cast<size_t>(b) * 34u;
                put_le16(blk, d_h);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    int qi = static_cast<int>(std::nearbyint(src[i] * inv));
                    qi     = std::clamp(qi, -127, 127);
                    blk[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(qi));
                }
            }
        }
    }

    const uint64_t rep_bytes = repacked_matrix_bytes(quant, rows, cols);
    out.repacked.assign(static_cast<size_t>(rep_bytes), 0u);
    REQUIRE(repack_gguf_rows_to_tile32x256(quant, out.raw_gguf, 0u, rows, cols, out.repacked).ok());
    out.dev    = upload_vec(dev_id, out.repacked);
    out.tensor = WeightTensor::make_repacked(out.dev.data(), rows, cols, quant);
    out.tensor.fp8_w_scale = compute_tile32x256_fp8_w_scale(quant, out.repacked, rows, cols);
    return out;
}

VramArena make_test_arena(int dev_id, uint64_t state_bytes, uint64_t scratch_bytes) {
    VramZoneBudget b{};
    b.static_weights_bytes     = 4096u;
    b.state_and_kv_bytes       = std::max<uint64_t>(state_bytes, 4096u);
    b.activation_scratch_bytes = std::max<uint64_t>(scratch_bytes, 4096u);
    b.dynamic_pool_bytes       = 4096u;
    auto arena = VramArena::create(dev_id, b);
    REQUIRE_MESSAGE(arena.ok(), arena.status().to_string());
    return std::move(arena.value());
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Exhaustive Prefill Chunked SSD vs FP64 CPU Ref & Sequential GPU Decode
//    Adversarial lengths T in {1, 2, 7, 15, 16, 17, 63, 64, 65, 128, 129, 256, 512}
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Mamba-2 Chunked SSD prefill == CPU ref & sequential GPU decode across adversarial lengths") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();
    REQUIRE(preload_mamba2_module(stream).ok());

    Mamba2Config cfg{};
    cfg.d_model          = 256u;
    cfg.n_heads          = 8u;
    cfg.head_dim         = 32u;
    cfg.d_state          = 64u;
    cfg.n_groups         = 2u;
    cfg.d_conv           = 4u;
    cfg.rms_eps          = 1e-5f;
    cfg.norm_before_gate = false;

    const auto hw = make_host_weights(cfg, 0x1111u, true);
    const auto dw = upload_weights(dev_id, hw);

    const std::array<uint32_t, 13> lengths = {
        1u, 2u, 7u, 15u, 16u, 17u, 63u, 64u, 65u, 128u, 129u, 256u, 512u
    };

    // Force multi-slab handoff on T > 128 by testing max_slab_chunks = 2 (128 tok/slab -> 4 slabs on T=512!)
    for (uint32_t T : lengths) {
        const uint32_t max_slab_chunks = (T >= 256u) ? 2u : kMamba2DefaultSlabChunks;
        const auto h_proj       = make_proj_f16(cfg, T, 0x2000u + T);
        const auto init_conv_st = make_rand_vec(static_cast<size_t>(cfg.conv_state_elems()), 0x3000u + T, 0.25f);
        const auto init_ssm_st  = make_rand_vec(static_cast<size_t>(cfg.ssm_state_elems()), 0x4000u + T, 0.15f);

        // Golden FP64 CPU reference
        auto cpu_conv = init_conv_st;
        auto cpu_ssm  = init_ssm_st;
        std::vector<uint16_t> y_cpu(static_cast<size_t>(T) * cfg.d_inner(), 0u);
        REQUIRE(mamba2_reference_cpu(
                    cfg, h_proj, hw.conv_w, hw.conv_bias, hw.A, hw.D, hw.dt_bias, hw.norm_w,
                    cpu_conv, cpu_ssm, y_cpu, T)
                    .ok());

        // GPU Chunked SSD Prefill
        auto d_proj    = upload_vec(dev_id, h_proj);
        auto d_conv_st = upload_vec(dev_id, init_conv_st);
        auto d_ssm_st  = upload_vec(dev_id, init_ssm_st);
        auto d_y_ssd   = HipDeviceBuffer::allocate(static_cast<size_t>(T) * cfg.d_inner() * sizeof(uint16_t), dev_id);
        REQUIRE(d_y_ssd.ok());
        const size_t ssd_sc_bytes = mamba2_prefill_required_scratch_bytes(cfg, T, max_slab_chunks);
        auto d_ssd_sc = HipDeviceBuffer::allocate(ssd_sc_bytes, dev_id);
        REQUIRE(d_ssd_sc.ok());

        Mamba2PrefillParams pp{};
        pp.cfg             = cfg;
        pp.proj_f16        = d_proj.data();
        pp.conv_w_f32      = dw.conv_w.as<float>();
        pp.conv_bias_f32   = dw.conv_bias.as<float>();
        pp.A_f32           = dw.A.as<float>();
        pp.D_f32           = dw.D.as<float>();
        pp.dt_bias_f32     = dw.dt_bias.as<float>();
        pp.norm_w_f32      = dw.norm_w.as<float>();
        pp.conv_state_f32  = d_conv_st.as<float>();
        pp.ssm_state_f32   = d_ssm_st.as<float>();
        pp.y_norm_f16      = d_y_ssd.value().data();
        pp.scratch         = d_ssd_sc.value().data();
        pp.scratch_bytes   = ssd_sc_bytes;
        pp.T               = T;
        pp.max_slab_chunks = max_slab_chunks;

        REQUIRE(launch_mamba2_prefill_ssd(stream, pp).ok());
        REQUIRE(stream.synchronize().ok());

        const auto y_gpu_ssd    = download_vec<uint16_t>(d_y_ssd.value(), static_cast<size_t>(T) * cfg.d_inner());
        const auto conv_gpu_ssd = download_vec<float>(d_conv_st, init_conv_st.size());
        const auto ssm_gpu_ssd  = download_vec<float>(d_ssm_st, init_ssm_st.size());

        const float err_y_cpu    = max_abs_diff_f16(y_gpu_ssd, y_cpu);
        const float err_conv_cpu = max_abs_diff_f32(conv_gpu_ssd, cpu_conv);
        const float err_ssm_cpu  = max_abs_diff_f32(ssm_gpu_ssd, cpu_ssm);
        INFO("T=" << T << " max_slab_chunks=" << max_slab_chunks
                  << " err_y_cpu=" << err_y_cpu
                  << " err_conv_cpu=" << err_conv_cpu
                  << " err_ssm_cpu=" << err_ssm_cpu);
        CHECK(err_y_cpu <= 2e-3f);
        CHECK(err_conv_cpu <= 1e-5f);
        CHECK(err_ssm_cpu <= 2e-3f);

        // Sequential token-by-token GPU decode equivalence (checked for T <= 129 for brisk runtime)
        if (T <= 129u) {
            auto d_seq_conv = upload_vec(dev_id, init_conv_st);
            auto d_seq_ssm  = upload_vec(dev_id, init_ssm_st);
            auto d_y_seq    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * cfg.d_inner() * sizeof(uint16_t), dev_id);
            REQUIRE(d_y_seq.ok());
            const size_t step_sc_bytes = mamba2_step_required_scratch_bytes(cfg, 1u);
            auto d_step_sc = HipDeviceBuffer::allocate(step_sc_bytes, dev_id);
            REQUIRE(d_step_sc.ok());

            for (uint32_t t = 0u; t < T; ++t) {
                Mamba2StepParams sp{};
                sp.cfg            = cfg;
                sp.proj_f16       = d_proj.as<uint16_t>() + static_cast<size_t>(t) * cfg.proj_dim();
                sp.conv_w_f32     = dw.conv_w.as<float>();
                sp.conv_bias_f32  = dw.conv_bias.as<float>();
                sp.A_f32          = dw.A.as<float>();
                sp.D_f32          = dw.D.as<float>();
                sp.dt_bias_f32    = dw.dt_bias.as<float>();
                sp.norm_w_f32     = dw.norm_w.as<float>();
                sp.conv_state_f32 = d_seq_conv.as<float>();
                sp.ssm_state_f32  = d_seq_ssm.as<float>();
                sp.y_norm_f16     = d_y_seq.value().as<uint16_t>() + static_cast<size_t>(t) * cfg.d_inner();
                sp.scratch        = d_step_sc.value().data();
                sp.scratch_bytes  = step_sc_bytes;
                sp.T              = 1u;
                sp.update_state   = true;
                REQUIRE(launch_mamba2_decode_step(stream, sp).ok());
            }
            REQUIRE(stream.synchronize().ok());

            const auto y_gpu_seq    = download_vec<uint16_t>(d_y_seq.value(), static_cast<size_t>(T) * cfg.d_inner());
            const auto conv_gpu_seq = download_vec<float>(d_seq_conv, init_conv_st.size());
            const auto ssm_gpu_seq  = download_vec<float>(d_seq_ssm, init_ssm_st.size());

            CHECK(max_abs_diff_f16(y_gpu_ssd, y_gpu_seq) <= 2e-3f);
            CHECK(max_abs_diff_f32(conv_gpu_ssd, conv_gpu_seq) == 0.0f);
            CHECK(max_abs_diff_f32(ssm_gpu_ssd, ssm_gpu_seq) <= 2e-3f);
        }
    }

    // Also verify generic d_conv=3, norm_before_gate=true, and null biases
    {
        Mamba2Config alt = cfg;
        alt.d_conv           = 3u;
        alt.norm_before_gate = true;
        const auto ahw       = make_host_weights(alt, 0x7777u);
        const auto adw       = upload_weights(dev_id, ahw);
        const uint32_t T     = 67u;
        const auto h_proj    = make_proj_f16(alt, T, 0x8888u);
        auto cpu_conv        = make_rand_vec(static_cast<size_t>(alt.conv_state_elems()), 0x9999u, 0.2f);
        auto cpu_ssm         = make_rand_vec(static_cast<size_t>(alt.ssm_state_elems()), 0xAAAAu, 0.1f);
        auto d_conv          = upload_vec(dev_id, cpu_conv);
        auto d_ssm           = upload_vec(dev_id, cpu_ssm);
        auto d_proj          = upload_vec(dev_id, h_proj);
        auto d_y             = HipDeviceBuffer::allocate(static_cast<size_t>(T) * alt.d_inner() * sizeof(uint16_t), dev_id);
        REQUIRE(d_y.ok());
        const size_t sc_b    = mamba2_prefill_required_scratch_bytes(alt, T);
        auto d_sc            = HipDeviceBuffer::allocate(sc_b, dev_id);
        REQUIRE(d_sc.ok());

        std::vector<uint16_t> y_cpu(static_cast<size_t>(T) * alt.d_inner());
        REQUIRE(mamba2_reference_cpu(
                    alt, h_proj, ahw.conv_w, {}, ahw.A, ahw.D, {}, ahw.norm_w,
                    cpu_conv, cpu_ssm, y_cpu, T)
                    .ok());

        Mamba2PrefillParams pp{};
        pp.cfg            = alt;
        pp.proj_f16       = d_proj.data();
        pp.conv_w_f32     = adw.conv_w.as<float>();
        pp.A_f32          = adw.A.as<float>();
        pp.D_f32          = adw.D.as<float>();
        pp.norm_w_f32     = adw.norm_w.as<float>();
        pp.conv_state_f32 = d_conv.as<float>();
        pp.ssm_state_f32  = d_ssm.as<float>();
        pp.y_norm_f16     = d_y.value().data();
        pp.scratch        = d_sc.value().data();
        pp.scratch_bytes  = sc_b;
        pp.T              = T;
        REQUIRE(launch_mamba2_prefill_ssd(stream, pp).ok());
        REQUIRE(stream.synchronize().ok());

        const auto y_gpu = download_vec<uint16_t>(d_y.value(), y_cpu.size());
        CHECK(max_abs_diff_f16(y_gpu, y_cpu) <= 2e-3f);
    }
}

// ---------------------------------------------------------------------------
// 2. Exact Cascade-3 (nemotron_h_moe) Full Geometry Parity
//    d_model=2688, d_inner=4096, n_heads=64, head_dim=64, d_state=128, n_groups=8, d_conv=4
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Exact Cascade-3 Mamba-2 geometry (decode T=1, chain T=16, SSD prefill T=129 & T=512)") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    Mamba2Config c3{};
    c3.d_model          = 2688u;
    c3.n_heads          = 64u;
    c3.head_dim         = 64u;
    c3.d_state          = 128u;
    c3.n_groups         = 8u;
    c3.d_conv           = 4u;
    c3.rms_eps          = 1e-5f;
    c3.norm_before_gate = false;

    const auto hw = make_host_weights(c3, 0xC3C3u, true);
    const auto dw = upload_weights(dev_id, hw);

    // T = 1 and T = 16 decode step vs CPU ref
    for (uint32_t T : {1u, 16u}) {
        const auto h_proj   = make_proj_f16(c3, T, 0xC300u + T);
        auto cpu_conv       = make_rand_vec(static_cast<size_t>(c3.conv_state_elems()), 0xC310u + T, 0.2f);
        auto cpu_ssm        = make_rand_vec(static_cast<size_t>(c3.ssm_state_elems()), 0xC320u + T, 0.1f);
        auto d_proj         = upload_vec(dev_id, h_proj);
        auto d_conv         = upload_vec(dev_id, cpu_conv);
        auto d_ssm          = upload_vec(dev_id, cpu_ssm);
        auto d_y            = HipDeviceBuffer::allocate(static_cast<size_t>(T) * c3.d_inner() * sizeof(uint16_t), dev_id);
        REQUIRE(d_y.ok());
        const size_t sc_b   = mamba2_step_required_scratch_bytes(c3, T);
        auto d_sc           = HipDeviceBuffer::allocate(sc_b, dev_id);
        REQUIRE(d_sc.ok());

        std::vector<uint16_t> y_cpu(static_cast<size_t>(T) * c3.d_inner());
        REQUIRE(mamba2_reference_cpu(
                    c3, h_proj, hw.conv_w, hw.conv_bias, hw.A, hw.D, hw.dt_bias, hw.norm_w,
                    cpu_conv, cpu_ssm, y_cpu, T)
                    .ok());

        Mamba2StepParams sp{};
        sp.cfg            = c3;
        sp.proj_f16       = d_proj.data();
        sp.conv_w_f32     = dw.conv_w.as<float>();
        sp.conv_bias_f32  = dw.conv_bias.as<float>();
        sp.A_f32          = dw.A.as<float>();
        sp.D_f32          = dw.D.as<float>();
        sp.dt_bias_f32    = dw.dt_bias.as<float>();
        sp.norm_w_f32     = dw.norm_w.as<float>();
        sp.conv_state_f32 = d_conv.as<float>();
        sp.ssm_state_f32  = d_ssm.as<float>();
        sp.y_norm_f16     = d_y.value().data();
        sp.scratch        = d_sc.value().data();
        sp.scratch_bytes  = sc_b;
        sp.T              = T;
        sp.update_state   = true;
        REQUIRE(launch_mamba2_decode_step(stream, sp).ok());
        REQUIRE(stream.synchronize().ok());

        const auto y_gpu = download_vec<uint16_t>(d_y.value(), y_cpu.size());
        const auto s_gpu = download_vec<float>(d_ssm, cpu_ssm.size());
        CHECK(max_abs_diff_f16(y_gpu, y_cpu) <= 2e-3f);
        CHECK(max_abs_diff_f32(s_gpu, cpu_ssm) <= 1e-4f);
    }

    // T = 129 SSD prefill on exact Cascade-3 dimensions vs CPU ref, plus T = 512 SSD vs 4-chunk slab
    {
        const uint32_t T  = 129u;
        const auto h_proj = make_proj_f16(c3, T, 0xC399u);
        auto cpu_conv     = make_rand_vec(static_cast<size_t>(c3.conv_state_elems()), 0xC39Au, 0.2f);
        auto cpu_ssm      = make_rand_vec(static_cast<size_t>(c3.ssm_state_elems()), 0xC39Bu, 0.1f);
        auto d_proj       = upload_vec(dev_id, h_proj);
        auto d_conv       = upload_vec(dev_id, cpu_conv);
        auto d_ssm        = upload_vec(dev_id, cpu_ssm);
        auto d_y          = HipDeviceBuffer::allocate(static_cast<size_t>(T) * c3.d_inner() * sizeof(uint16_t), dev_id);
        REQUIRE(d_y.ok());
        const size_t sc_b = mamba2_prefill_required_scratch_bytes(c3, T, 8u);
        auto d_sc         = HipDeviceBuffer::allocate(sc_b, dev_id);
        REQUIRE(d_sc.ok());

        std::vector<uint16_t> y_cpu(static_cast<size_t>(T) * c3.d_inner());
        REQUIRE(mamba2_reference_cpu(
                    c3, h_proj, hw.conv_w, hw.conv_bias, hw.A, hw.D, hw.dt_bias, hw.norm_w,
                    cpu_conv, cpu_ssm, y_cpu, T)
                    .ok());

        Mamba2PrefillParams pp{};
        pp.cfg            = c3;
        pp.proj_f16       = d_proj.data();
        pp.conv_w_f32     = dw.conv_w.as<float>();
        pp.conv_bias_f32  = dw.conv_bias.as<float>();
        pp.A_f32          = dw.A.as<float>();
        pp.D_f32          = dw.D.as<float>();
        pp.dt_bias_f32    = dw.dt_bias.as<float>();
        pp.norm_w_f32     = dw.norm_w.as<float>();
        pp.conv_state_f32 = d_conv.as<float>();
        pp.ssm_state_f32  = d_ssm.as<float>();
        pp.y_norm_f16     = d_y.value().data();
        pp.scratch        = d_sc.value().data();
        pp.scratch_bytes  = sc_b;
        pp.T              = T;
        REQUIRE(launch_mamba2_prefill_ssd(stream, pp).ok());
        REQUIRE(stream.synchronize().ok());

        const auto y_gpu = download_vec<uint16_t>(d_y.value(), y_cpu.size());
        const auto s_gpu = download_vec<float>(d_ssm, cpu_ssm.size());
        CHECK(max_abs_diff_f16(y_gpu, y_cpu) <= 2e-3f);
        CHECK(max_abs_diff_f32(s_gpu, cpu_ssm) <= 2e-3f);
    }

    // T = 512 on exact Cascade-3 dims: compare 8-chunk single-slab SSD vs 2-chunk 4-slab streaming SSD!
    {
        const uint32_t T  = 512u;
        const auto h_proj = make_proj_f16(c3, T, 0xC512u);
        auto init_conv    = make_rand_vec(static_cast<size_t>(c3.conv_state_elems()), 0xC513u, 0.2f);
        auto init_ssm     = make_rand_vec(static_cast<size_t>(c3.ssm_state_elems()), 0xC514u, 0.1f);
        auto d_proj       = upload_vec(dev_id, h_proj);

        auto d_conv8 = upload_vec(dev_id, init_conv);
        auto d_ssm8  = upload_vec(dev_id, init_ssm);
        auto d_y8    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * c3.d_inner() * sizeof(uint16_t), dev_id);
        REQUIRE(d_y8.ok());
        const size_t sc8_b = mamba2_prefill_required_scratch_bytes(c3, T, 8u);
        auto d_sc8         = HipDeviceBuffer::allocate(sc8_b, dev_id);
        REQUIRE(d_sc8.ok());

        auto d_conv2 = upload_vec(dev_id, init_conv);
        auto d_ssm2  = upload_vec(dev_id, init_ssm);
        auto d_y2    = HipDeviceBuffer::allocate(static_cast<size_t>(T) * c3.d_inner() * sizeof(uint16_t), dev_id);
        REQUIRE(d_y2.ok());
        const size_t sc2_b = mamba2_prefill_required_scratch_bytes(c3, T, 2u);
        auto d_sc2         = HipDeviceBuffer::allocate(sc2_b, dev_id);
        REQUIRE(d_sc2.ok());

        Mamba2PrefillParams pp{};
        pp.cfg           = c3;
        pp.proj_f16      = d_proj.data();
        pp.conv_w_f32    = dw.conv_w.as<float>();
        pp.conv_bias_f32 = dw.conv_bias.as<float>();
        pp.A_f32         = dw.A.as<float>();
        pp.D_f32         = dw.D.as<float>();
        pp.dt_bias_f32   = dw.dt_bias.as<float>();
        pp.norm_w_f32    = dw.norm_w.as<float>();
        pp.T             = T;

        pp.conv_state_f32  = d_conv8.as<float>();
        pp.ssm_state_f32   = d_ssm8.as<float>();
        pp.y_norm_f16      = d_y8.value().data();
        pp.scratch         = d_sc8.value().data();
        pp.scratch_bytes   = sc8_b;
        pp.max_slab_chunks = 8u;
        REQUIRE(launch_mamba2_prefill_ssd(stream, pp).ok());

        pp.conv_state_f32  = d_conv2.as<float>();
        pp.ssm_state_f32   = d_ssm2.as<float>();
        pp.y_norm_f16      = d_y2.value().data();
        pp.scratch         = d_sc2.value().data();
        pp.scratch_bytes   = sc2_b;
        pp.max_slab_chunks = 2u;
        REQUIRE(launch_mamba2_prefill_ssd(stream, pp).ok());
        REQUIRE(stream.synchronize().ok());

        const auto y8 = download_vec<uint16_t>(d_y8.value(), static_cast<size_t>(T) * c3.d_inner());
        const auto y2 = download_vec<uint16_t>(d_y2.value(), static_cast<size_t>(T) * c3.d_inner());
        const auto s8 = download_vec<float>(d_ssm8, init_ssm.size());
        const auto s2 = download_vec<float>(d_ssm2, init_ssm.size());
        CHECK(max_abs_diff_f16(y8, y2) <= 1e-3f);
        CHECK(max_abs_diff_f32(s8, s2) <= 1e-4f);
    }
}

// ---------------------------------------------------------------------------
// 3. Multi-Slot Batched Decode (B = 1, 4, 8) == Independent Single-Slot Decode Bit-Exact
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Mamba-2 batched decode (B=1, 4, 8) == independent single-slot decode bit-exact") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    Mamba2Config cfg{};
    cfg.d_model  = 256u;
    cfg.n_heads  = 16u;
    cfg.head_dim = 32u;
    cfg.d_state  = 64u;
    cfg.n_groups = 4u;
    cfg.d_conv   = 4u;
    cfg.rms_eps  = 1e-5f;

    const auto hw = make_host_weights(cfg, 0xB001u);
    const auto dw = upload_weights(dev_id, hw);

    RecurrentStatePoolConfig pcfg{};
    pcfg.mamba                   = cfg;
    pcfg.n_layers                = 2u;
    pcfg.max_seqs                = 12u;
    pcfg.max_checkpoints_per_seq = 1u;
    pcfg.enable_spec_tail        = false;
    auto lay = compute_recurrent_state_pool_layout(pcfg);
    REQUIRE(lay.ok());

    auto arena = make_test_arena(dev_id, lay.value().total_vram_bytes * 2u + 4096u, 4096u);
    auto pool_batched_res = RecurrentStatePool::create_in_arena(pcfg, arena, &stream);
    auto pool_single_res  = RecurrentStatePool::create_in_arena(pcfg, arena, &stream);
    REQUIRE(pool_batched_res.ok());
    REQUIRE(pool_single_res.ok());
    auto& pool_batched = pool_batched_res.value();
    auto& pool_single  = pool_single_res.value();

    for (uint32_t s = 0u; s < pcfg.max_seqs; ++s) {
        REQUIRE(pool_batched.acquire_seq(s).ok());
        REQUIRE(pool_single.acquire_seq(s).ok());
    }
    // Synchronize non-blocking stream after async reset before stream-0 state upload
    REQUIRE(stream.synchronize().ok());
    for (uint32_t s = 0u; s < pcfg.max_seqs; ++s) {
        const auto hc = make_rand_vec(static_cast<size_t>(cfg.conv_state_elems()), 0xB100u + s, 0.3f);
        const auto hs = make_rand_vec(static_cast<size_t>(cfg.ssm_state_elems()), 0xB200u + s, 0.2f);
        REQUIRE(hipMemcpy(pool_batched.layer_conv_state(s, 1u), hc.data(), hc.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
        REQUIRE(hipMemcpy(pool_single.layer_conv_state(s, 1u), hc.data(), hc.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
        REQUIRE(hipMemcpy(pool_batched.layer_ssm_state(s, 1u), hs.data(), hs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
        REQUIRE(hipMemcpy(pool_single.layer_ssm_state(s, 1u), hs.data(), hs.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    }

    for (uint32_t B : {1u, 4u, 8u}) {
        std::vector<uint32_t> h_seq_ids(B);
        for (uint32_t b = 0u; b < B; ++b) {
            // gcd(5, 12) == 1 guarantees B distinct non-contiguous sequence slots!
            h_seq_ids[b] = (b * 5u + 1u) % pcfg.max_seqs;
        }
        auto d_seq_ids = upload_vec(dev_id, h_seq_ids);
        const auto h_proj = make_proj_f16(cfg, B, 0xB300u + B);
        auto d_proj       = upload_vec(dev_id, h_proj);

        const size_t y_bytes = static_cast<size_t>(B) * cfg.d_inner() * sizeof(uint16_t);
        auto d_y_batched = HipDeviceBuffer::allocate(y_bytes, dev_id);
        auto d_y_single  = HipDeviceBuffer::allocate(y_bytes, dev_id);
        REQUIRE(d_y_batched.ok());
        REQUIRE(d_y_single.ok());

        const size_t sc_b = mamba2_batched_required_scratch_bytes(cfg, B);
        auto d_sc         = HipDeviceBuffer::allocate(sc_b, dev_id);
        REQUIRE(d_sc.ok());

        Mamba2BatchedDecodeParams bp{};
        bp.cfg                     = cfg;
        bp.proj_f16                = d_proj.data();
        bp.conv_w_f32              = dw.conv_w.as<float>();
        bp.conv_bias_f32           = dw.conv_bias.as<float>();
        bp.A_f32                   = dw.A.as<float>();
        bp.D_f32                   = dw.D.as<float>();
        bp.dt_bias_f32             = dw.dt_bias.as<float>();
        bp.norm_w_f32              = dw.norm_w.as<float>();
        bp.conv_state_pool_f32     = pool_batched.layer_conv_pool_base(1u);
        bp.ssm_state_pool_f32      = pool_batched.layer_ssm_pool_base(1u);
        bp.state_seq_stride_floats = pool_batched.seq_state_stride_floats();
        bp.seq_ids_dev             = d_seq_ids.as<uint32_t>();
        bp.y_norm_f16              = d_y_batched.value().data();
        bp.scratch                 = d_sc.value().data();
        bp.scratch_bytes           = sc_b;
        bp.B                       = B;
        REQUIRE(launch_mamba2_batched_decode(stream, bp).ok());

        for (uint32_t b = 0u; b < B; ++b) {
            Mamba2StepParams sp{};
            sp.cfg            = cfg;
            sp.proj_f16       = d_proj.as<uint16_t>() + static_cast<size_t>(b) * cfg.proj_dim();
            sp.conv_w_f32     = dw.conv_w.as<float>();
            sp.conv_bias_f32  = dw.conv_bias.as<float>();
            sp.A_f32          = dw.A.as<float>();
            sp.D_f32          = dw.D.as<float>();
            sp.dt_bias_f32    = dw.dt_bias.as<float>();
            sp.norm_w_f32     = dw.norm_w.as<float>();
            sp.conv_state_f32 = pool_single.layer_conv_state(h_seq_ids[b], 1u);
            sp.ssm_state_f32  = pool_single.layer_ssm_state(h_seq_ids[b], 1u);
            sp.y_norm_f16     = d_y_single.value().as<uint16_t>() + static_cast<size_t>(b) * cfg.d_inner();
            sp.scratch        = d_sc.value().data();
            sp.scratch_bytes  = sc_b;
            sp.T              = 1u;
            sp.update_state   = true;
            REQUIRE(launch_mamba2_decode_step(stream, sp).ok());
        }
        REQUIRE(stream.synchronize().ok());

        const auto y_bat = download_vec<uint16_t>(d_y_batched.value(), static_cast<size_t>(B) * cfg.d_inner());
        const auto y_sgl = download_vec<uint16_t>(d_y_single.value(), static_cast<size_t>(B) * cfg.d_inner());
        CHECK(std::memcmp(y_bat.data(), y_sgl.data(), y_bytes) == 0);

        for (uint32_t b = 0u; b < B; ++b) {
            auto exp_bat = pool_batched.export_seq_state(stream, h_seq_ids[b]);
            auto exp_sgl = pool_single.export_seq_state(stream, h_seq_ids[b]);
            REQUIRE(exp_bat.ok());
            REQUIRE(exp_sgl.ok());
            CHECK(exp_bat.value().size() == exp_sgl.value().size());
            CHECK(std::memcmp(exp_bat.value().data(), exp_sgl.value().data(), exp_bat.value().size()) == 0);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Speculative DFS Tree + Linear Chain Verify + Partial Accept + Full Rollback
//    + GPU Export/Import Round-Trip (Zero Re-Prefill, Bit-Identical State!)
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Mamba-2 speculative DFS tree/chain verify, partial commit, O(1) rollback & export/import") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    Mamba2Config cfg{};
    cfg.d_model  = 256u;
    cfg.n_heads  = 16u;
    cfg.head_dim = 32u;
    cfg.d_state  = 128u;
    cfg.n_groups = 4u;
    cfg.d_conv   = 4u;
    cfg.rms_eps  = 1e-5f;

    const auto hw = make_host_weights(cfg, 0xD001u, true);
    const auto dw = upload_weights(dev_id, hw);

    RecurrentStatePoolConfig pcfg{};
    pcfg.mamba                   = cfg;
    pcfg.n_layers                = 1u;
    pcfg.max_seqs                = 4u;
    pcfg.max_checkpoints_per_seq = 2u;
    pcfg.max_spec_nodes          = 16u;
    pcfg.enable_spec_tail        = true;
    auto lay = compute_recurrent_state_pool_layout(pcfg);
    REQUIRE(lay.ok());

    auto arena = make_test_arena(dev_id, lay.value().total_vram_bytes + 4096u, 4096u);
    auto pool_res = RecurrentStatePool::create_in_arena(pcfg, arena, &stream);
    REQUIRE(pool_res.ok());
    auto& pool = pool_res.value();
    REQUIRE(pool.register_layer_params(0u, {dw.conv_w.as<float>(), dw.conv_bias.as<float>(),
                                            dw.A.as<float>(), dw.dt_bias.as<float>()}).ok());

    REQUIRE(pool.acquire_seq(0u).ok()); // speculative path
    REQUIRE(pool.acquire_seq(1u).ok()); // clean reference path
    REQUIRE(pool.acquire_seq(2u).ok()); // checkpoint rollback test

    // Prefill 32 tokens into seq 0 to create rich non-zero recurrent anchor state
    const auto pref_proj = make_proj_f16(cfg, 32u, 0xD100u);
    auto d_pref_proj     = upload_vec(dev_id, pref_proj);
    auto d_y_pref        = HipDeviceBuffer::allocate(32u * cfg.d_inner() * sizeof(uint16_t), dev_id);
    REQUIRE(d_y_pref.ok());
    const size_t sc_b    = mamba2_required_scratch_bytes(cfg, 32u);
    auto d_sc            = HipDeviceBuffer::allocate(sc_b, dev_id);
    REQUIRE(d_sc.ok());

    Mamba2PrefillParams pp{};
    pp.cfg            = cfg;
    pp.proj_f16       = d_pref_proj.data();
    pp.conv_w_f32     = dw.conv_w.as<float>();
    pp.conv_bias_f32  = dw.conv_bias.as<float>();
    pp.A_f32          = dw.A.as<float>();
    pp.D_f32          = dw.D.as<float>();
    pp.dt_bias_f32    = dw.dt_bias.as<float>();
    pp.norm_w_f32     = dw.norm_w.as<float>();
    pp.conv_state_f32 = pool.layer_conv_state(0u, 0u);
    pp.ssm_state_f32  = pool.layer_ssm_state(0u, 0u);
    pp.y_norm_f16     = d_y_pref.value().data();
    pp.scratch        = d_sc.value().data();
    pp.scratch_bytes  = sc_b;
    pp.T              = 32u;
    REQUIRE(launch_mamba2_prefill_ssd(stream, pp).ok());
    REQUIRE(pool.fork_seq_async(stream, 0u, 1u).ok());
    REQUIRE(pool.fork_seq_async(stream, 0u, 2u).ok());
    REQUIRE(pool.save_checkpoint_async(stream, 2u, 0u).ok());
    REQUIRE(stream.synchronize().ok());

    const auto anchor_snap = pool.export_seq_state(stream, 0u);
    REQUIRE(anchor_snap.ok());

    // Branching 10-node DFS tree:
    //   0 -> 1, 2; 1 -> 3, 4; 2 -> 5; 3 -> 6; 5 -> 7; 6 -> 8; 7 -> 9
    const std::vector<int32_t> h_parents = {-1, 0, 0, 1, 1, 2, 3, 5, 6, 7};
    auto d_parents   = upload_vec(dev_id, h_parents);
    const auto h_tp  = make_proj_f16(cfg, 10u, 0xD200u);
    auto d_tp        = upload_vec(dev_id, h_tp);
    auto d_y_tree    = HipDeviceBuffer::allocate(10u * cfg.d_inner() * sizeof(uint16_t), dev_id);
    REQUIRE(d_y_tree.ok());

    // Step 4a: DFS tree verify (update_state=false, record_spec_tail=true)
    Mamba2StepParams tp{};
    tp.cfg                = cfg;
    tp.proj_f16           = d_tp.data();
    tp.conv_w_f32         = dw.conv_w.as<float>();
    tp.conv_bias_f32      = dw.conv_bias.as<float>();
    tp.A_f32              = dw.A.as<float>();
    tp.D_f32              = dw.D.as<float>();
    tp.dt_bias_f32        = dw.dt_bias.as<float>();
    tp.norm_w_f32         = dw.norm_w.as<float>();
    tp.conv_state_f32     = pool.layer_conv_state(0u, 0u);
    tp.ssm_state_f32      = pool.layer_ssm_state(0u, 0u);
    tp.y_norm_f16         = d_y_tree.value().data();
    tp.scratch            = d_sc.value().data();
    tp.scratch_bytes      = sc_b;
    tp.T                  = 10u;
    tp.tree_parents_dev   = d_parents.as<int32_t>();
    tp.update_state       = false;
    tp.spec_tail_conv_f16 = pool.layer_spec_tail_conv_f16(0u);
    tp.spec_tail_dt_f16   = pool.layer_spec_tail_dt_f16(0u);
    REQUIRE(launch_mamba2_decode_step(stream, tp).ok());
    REQUIRE(pool.mark_spec_tail_recorded(0u, 0u, 10u).ok());
    REQUIRE(stream.synchronize().ok());

    // Verify full rejection (commit_accepted({})) leaves anchor state bit-identical!
    REQUIRE(pool.commit_accepted_async(stream, 0u, {}).ok());
    REQUIRE(stream.synchronize().ok());
    const auto after_reject_snap = pool.export_seq_state(stream, 0u);
    REQUIRE(after_reject_snap.ok());
    CHECK(after_reject_snap.value() == anchor_snap.value());

    // Re-run verify and accept partial DFS path [0, 2, 5, 7] via K-tail commit (zero re-prefill!)
    REQUIRE(launch_mamba2_decode_step(stream, tp).ok());
    REQUIRE(pool.mark_spec_tail_recorded(0u, 0u, 10u).ok());
    const std::array<int32_t, 4> accepted_path = {0, 2, 5, 7};
    REQUIRE(pool.commit_accepted_async(stream, 0u, accepted_path).ok());

    // Clean path on seq 1: decode the exact 4 accepted tokens 1-by-1
    auto d_y_clean = HipDeviceBuffer::allocate(4u * cfg.d_inner() * sizeof(uint16_t), dev_id);
    REQUIRE(d_y_clean.ok());
    for (uint32_t j = 0u; j < 4u; ++j) {
        Mamba2StepParams sp{};
        sp.cfg            = cfg;
        sp.proj_f16       = d_tp.as<uint16_t>() + static_cast<size_t>(accepted_path[j]) * cfg.proj_dim();
        sp.conv_w_f32     = dw.conv_w.as<float>();
        sp.conv_bias_f32  = dw.conv_bias.as<float>();
        sp.A_f32          = dw.A.as<float>();
        sp.D_f32          = dw.D.as<float>();
        sp.dt_bias_f32    = dw.dt_bias.as<float>();
        sp.norm_w_f32     = dw.norm_w.as<float>();
        sp.conv_state_f32 = pool.layer_conv_state(1u, 0u);
        sp.ssm_state_f32  = pool.layer_ssm_state(1u, 0u);
        sp.y_norm_f16     = d_y_clean.value().as<uint16_t>() + static_cast<size_t>(j) * cfg.d_inner();
        sp.scratch        = d_sc.value().data();
        sp.scratch_bytes  = sc_b;
        sp.T              = 1u;
        sp.update_state   = true;
        REQUIRE(launch_mamba2_decode_step(stream, sp).ok());
    }
    REQUIRE(stream.synchronize().ok());

    // Tree outputs at accepted slots match clean sequential outputs; committed state is BIT-IDENTICAL!
    const auto y_tree_h  = download_vec<uint16_t>(d_y_tree.value(), 10u * cfg.d_inner());
    const auto y_clean_h = download_vec<uint16_t>(d_y_clean.value(), 4u * cfg.d_inner());
    for (uint32_t j = 0u; j < 4u; ++j) {
        auto yt = std::span<const uint16_t>(y_tree_h).subspan(
            static_cast<size_t>(accepted_path[j]) * cfg.d_inner(), cfg.d_inner());
        auto yc = std::span<const uint16_t>(y_clean_h).subspan(j * cfg.d_inner(), cfg.d_inner());
        CHECK(max_abs_diff_f16(yt, yc) <= 1e-3f);
    }

    const auto snap0 = pool.export_seq_state(stream, 0u);
    const auto snap1 = pool.export_seq_state(stream, 1u);
    REQUIRE(snap0.ok());
    REQUIRE(snap1.ok());
    CHECK(snap0.value() == snap1.value()); // 0 ULP bit-identical recurrent state!

    // Decode 3 subsequent tokens on BOTH seq 0 and seq 1 -> bit-identical outputs!
    const auto next3_proj = make_proj_f16(cfg, 3u, 0xD300u);
    auto d_next3 = upload_vec(dev_id, next3_proj);
    auto d_y_n0  = HipDeviceBuffer::allocate(3u * cfg.d_inner() * sizeof(uint16_t), dev_id);
    auto d_y_n1  = HipDeviceBuffer::allocate(3u * cfg.d_inner() * sizeof(uint16_t), dev_id);
    REQUIRE(d_y_n0.ok());
    REQUIRE(d_y_n1.ok());

    Mamba2StepParams nsp{};
    nsp.cfg           = cfg;
    nsp.proj_f16      = d_next3.data();
    nsp.conv_w_f32    = dw.conv_w.as<float>();
    nsp.conv_bias_f32 = dw.conv_bias.as<float>();
    nsp.A_f32         = dw.A.as<float>();
    nsp.D_f32         = dw.D.as<float>();
    nsp.dt_bias_f32   = dw.dt_bias.as<float>();
    nsp.norm_w_f32    = dw.norm_w.as<float>();
    nsp.scratch       = d_sc.value().data();
    nsp.scratch_bytes = sc_b;
    nsp.T             = 3u;
    nsp.update_state  = true;

    nsp.conv_state_f32 = pool.layer_conv_state(0u, 0u);
    nsp.ssm_state_f32  = pool.layer_ssm_state(0u, 0u);
    nsp.y_norm_f16     = d_y_n0.value().data();
    REQUIRE(launch_mamba2_decode_step(stream, nsp).ok());

    nsp.conv_state_f32 = pool.layer_conv_state(1u, 0u);
    nsp.ssm_state_f32  = pool.layer_ssm_state(1u, 0u);
    nsp.y_norm_f16     = d_y_n1.value().data();
    REQUIRE(launch_mamba2_decode_step(stream, nsp).ok());
    REQUIRE(stream.synchronize().ok());

    const auto yn0 = download_vec<uint16_t>(d_y_n0.value(), 3u * cfg.d_inner());
    const auto yn1 = download_vec<uint16_t>(d_y_n1.value(), 3u * cfg.d_inner());
    CHECK(yn0 == yn1);

    // Step 4b: Direct checkpoint save -> mutate live state -> O(1) rollback_to -> bit-identical anchor!
    nsp.conv_state_f32 = pool.layer_conv_state(2u, 0u);
    nsp.ssm_state_f32  = pool.layer_ssm_state(2u, 0u);
    nsp.y_norm_f16     = d_y_n0.value().data();
    REQUIRE(launch_mamba2_decode_step(stream, nsp).ok());
    REQUIRE(pool.rollback_to_async(stream, 2u, 0u).ok());
    REQUIRE(stream.synchronize().ok());
    const auto snap2_rolled = pool.export_seq_state(stream, 2u);
    REQUIRE(snap2_rolled.ok());
    CHECK(snap2_rolled.value() == anchor_snap.value());

    // Step 4c: GPU import_seq_state round-trip restores exact state
    REQUIRE(pool.reset_seq_async(stream, 2u).ok());
    REQUIRE(stream.synchronize().ok());
    REQUIRE(pool.import_seq_state(stream, 2u, snap0.value()).ok());
    const auto snap2_imp = pool.export_seq_state(stream, 2u);
    REQUIRE(snap2_imp.ok());
    CHECK(snap2_imp.value() == snap0.value());
}

// ---------------------------------------------------------------------------
// 5. HIP Graph Capture + 20x Replay == Eager Bit-Identical & HotLoopGuard Clean
// ---------------------------------------------------------------------------
TEST_CASE("GPU: Mamba-2 HIP Graph capture + 20x replay == eager bit-identical & HotLoopGuard zero allocs") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    Mamba2Config cfg{};
    cfg.d_model  = 256u;
    cfg.n_heads  = 16u;
    cfg.head_dim = 32u;
    cfg.d_state  = 128u;
    cfg.n_groups = 4u;
    cfg.d_conv   = 4u;
    cfg.rms_eps  = 1e-5f;

    const auto hw = make_host_weights(cfg, 0xE001u);
    const auto dw = upload_weights(dev_id, hw);

    constexpr uint32_t kB = 4u;
    RecurrentStatePoolConfig pcfg{};
    pcfg.mamba                   = cfg;
    pcfg.n_layers                = 1u;
    pcfg.max_seqs                = kB;
    pcfg.max_checkpoints_per_seq = 0u;
    pcfg.enable_spec_tail        = false;
    auto lay = compute_recurrent_state_pool_layout(pcfg);
    REQUIRE(lay.ok());

    const size_t sc_b = mamba2_batched_required_scratch_bytes(cfg, kB);
    auto arena = make_test_arena(dev_id, lay.value().total_vram_bytes * 2u + 4096u, sc_b * 2u + 4096u);
    auto pool_graph_res = RecurrentStatePool::create_in_arena(pcfg, arena, &stream);
    auto pool_eager_res = RecurrentStatePool::create_in_arena(pcfg, arena, &stream);
    REQUIRE(pool_graph_res.ok());
    REQUIRE(pool_eager_res.ok());
    auto& pool_graph = pool_graph_res.value();
    auto& pool_eager = pool_eager_res.value();
    for (uint32_t s = 0u; s < kB; ++s) {
        REQUIRE(pool_graph.acquire_seq(s).ok());
        REQUIRE(pool_eager.acquire_seq(s).ok());
    }

    const std::array<uint32_t, kB> h_seq_ids = {0u, 1u, 2u, 3u};
    REQUIRE(pool_graph.upload_batched_seq_ids_async(stream, h_seq_ids).ok());
    REQUIRE(pool_eager.upload_batched_seq_ids_async(stream, h_seq_ids).ok());
    REQUIRE(stream.synchronize().ok());

    auto sc_slice = arena.reserve_decode_scratch(sc_b);
    REQUIRE(sc_slice.ok());
    arena.lock_decode_scratch();

    auto d_proj = HipDeviceBuffer::allocate(kB * cfg.proj_dim() * sizeof(uint16_t), dev_id);
    auto d_yg   = HipDeviceBuffer::allocate(kB * cfg.d_inner() * sizeof(uint16_t), dev_id);
    auto d_ye   = HipDeviceBuffer::allocate(kB * cfg.d_inner() * sizeof(uint16_t), dev_id);
    REQUIRE(d_proj.ok());
    REQUIRE(d_yg.ok());
    REQUIRE(d_ye.ok());

    Mamba2BatchedDecodeParams bp{};
    bp.cfg                     = cfg;
    bp.proj_f16                = d_proj.value().data();
    bp.conv_w_f32              = dw.conv_w.as<float>();
    bp.conv_bias_f32           = dw.conv_bias.as<float>();
    bp.A_f32                   = dw.A.as<float>();
    bp.D_f32                   = dw.D.as<float>();
    bp.dt_bias_f32             = dw.dt_bias.as<float>();
    bp.norm_w_f32              = dw.norm_w.as<float>();
    bp.conv_state_pool_f32     = pool_graph.layer_conv_pool_base(0u);
    bp.ssm_state_pool_f32      = pool_graph.layer_ssm_pool_base(0u);
    bp.state_seq_stride_floats = pool_graph.seq_state_stride_floats();
    bp.seq_ids_dev             = pool_graph.batched_seq_ids_dev();
    bp.y_norm_f16              = d_yg.value().data();
    bp.scratch                 = sc_slice.value().ptr;
    bp.scratch_bytes           = sc_b;
    bp.B                       = kB;

    // Capture static HIP Graph
    REQUIRE(HipGraph::begin_capture(stream).ok());
    REQUIRE(launch_mamba2_batched_decode(stream, bp).ok());
    auto graph_res = HipGraph::end_capture(stream);
    REQUIRE(graph_res.ok());
    auto exec_res = graph_res.value().instantiate();
    REQUIRE(exec_res.ok());
    HipGraphExec& gexec = exec_res.value();

    // 20x replay under HotLoopGuard (zero mid-loop hipMalloc / hipFree!)
    HotLoopGuard::reset_violation_count();
    {
        HotLoopGuard guard{};
        for (uint32_t iter = 0u; iter < 20u; ++iter) {
            const auto step_proj = make_proj_f16(cfg, kB, 0xE100u + iter);
            REQUIRE(d_proj.value().copy_from_host_async(
                        step_proj.data(), step_proj.size() * sizeof(uint16_t), stream)
                        .ok());
            REQUIRE(gexec.launch(stream).ok());

            Mamba2BatchedDecodeParams ep = bp;
            ep.conv_state_pool_f32       = pool_eager.layer_conv_pool_base(0u);
            ep.ssm_state_pool_f32        = pool_eager.layer_ssm_pool_base(0u);
            ep.seq_ids_dev               = pool_eager.batched_seq_ids_dev();
            ep.y_norm_f16                = d_ye.value().data();
            REQUIRE(launch_mamba2_batched_decode(stream, ep).ok());
            REQUIRE(stream.synchronize().ok());

            const auto yg = download_vec<uint16_t>(d_yg.value(), kB * cfg.d_inner());
            const auto ye = download_vec<uint16_t>(d_ye.value(), kB * cfg.d_inner());
            CHECK(std::memcmp(yg.data(), ye.data(), yg.size() * sizeof(uint16_t)) == 0);
        }
    }
    CHECK(HotLoopGuard::violation_count() == 0u);

    for (uint32_t s = 0u; s < kB; ++s) {
        auto sg = pool_graph.export_seq_state(stream, s);
        auto se = pool_eager.export_seq_state(stream, s);
        REQUIRE(sg.ok());
        REQUIRE(se.ok());
        CHECK(sg.value() == se.value());
    }
}

// ---------------------------------------------------------------------------
// 6. End-to-End RecurrentBlock (Q8_0 & BF16 Repacked Weights) + TP=2 == 1x Reference
// ---------------------------------------------------------------------------
TEST_CASE("GPU: RecurrentBlock end-to-end (Q8_0 & BF16) + TP=2 same-GPU virtual split == 1x reference") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    // Geometry divisible by 256 for clean RdnaTile32x256 & TP=2 sharding
    Mamba2Config gcfg{};
    gcfg.d_model          = 256u;
    gcfg.n_heads          = 16u;
    gcfg.head_dim         = 32u;  // d_inner = 512 (TP=2 -> 256 per rank!)
    gcfg.d_state          = 64u;
    gcfg.n_groups         = 4u;   // TP=2 -> 2 groups/rank
    gcfg.d_conv           = 4u;
    gcfg.rms_eps          = 1e-5f;
    gcfg.norm_before_gate = false;

    auto shards_res = compute_mamba2_tp_shards(gcfg, 2u);
    REQUIRE(shards_res.ok());
    const auto& shards = shards_res.value();

    auto tp_world_res = TpWorld::create(WorldConfig::same_gpu_virtual_world(dev_id, 2u));
    REQUIRE_MESSAGE(tp_world_res.ok(), tp_world_res.status().to_string());
    TpWorld& tp_world = tp_world_res.value();

    for (QuantId quant : {QuantId::Q8_0, QuantId::BF16}) {
        const auto hw_full = make_host_weights(gcfg, 0xF001u + static_cast<uint32_t>(quant));
        const auto dw_full = upload_weights(dev_id, hw_full);

        // Full W_in [proj_dim, d_model] & W_out [d_model, d_inner]
        const auto w_in_f32  = make_rand_vec(static_cast<size_t>(gcfg.proj_dim()) * gcfg.d_model, 0xF100u, 0.08f);
        const auto w_out_f32 = make_rand_vec(static_cast<size_t>(gcfg.d_model) * gcfg.d_inner(), 0xF200u, 0.08f);

        auto rep_in_full  = encode_and_repack_matrix(dev_id, quant, w_in_f32, gcfg.proj_dim(), gcfg.d_model);
        auto rep_out_full = encode_and_repack_matrix(dev_id, quant, w_out_f32, gcfg.d_model, gcfg.d_inner());

        RecurrentBlockConfig full_bcfg{};
        full_bcfg.mamba = gcfg;
        RecurrentBlockWeights full_bw{};
        full_bw.W_in          = rep_in_full.tensor;
        full_bw.W_out         = rep_out_full.tensor;
        full_bw.conv_w_f32    = dw_full.conv_w.as<float>();
        full_bw.conv_bias_f32 = dw_full.conv_bias.as<float>();
        full_bw.A_f32         = dw_full.A.as<float>();
        full_bw.D_f32         = dw_full.D.as<float>();
        full_bw.dt_bias_f32   = dw_full.dt_bias.as<float>();
        full_bw.norm_w_f32    = dw_full.norm_w.as<float>();
        RecurrentBlock full_blk(full_bcfg, full_bw);
        REQUIRE(full_blk.validate().ok());

        // Partition weights cleanly across TP ranks 0 & 1:
        //   W_in rows are [z (d_inner), x (d_inner), B (G*N), C (G*N), dt (n_heads)]
        //   Each rank r takes its contiguous group slice from each of the 5 bands!
        std::array<RepackedWeight, 2>      tp_in{};
        std::array<RepackedWeight, 2>      tp_out{};
        std::array<Mamba2DeviceWeights, 2> tp_dw{};
        std::array<RecurrentBlock, 2>      tp_blk{};

        for (uint32_t r = 0u; r < 2u; ++r) {
            const auto& sh   = shards[r];
            const auto  lcfg = sh.local_config(gcfg);
            const uint32_t d_in = gcfg.d_inner();
            const uint32_t gn   = gcfg.n_groups * gcfg.d_state;
            const uint32_t lgn  = sh.n_groups_local * gcfg.d_state;
            const uint32_t g_bc = sh.group_start * gcfg.d_state;

            // Slice W_in [proj_dim_local, d_model]
            std::vector<float> win_r(static_cast<size_t>(lcfg.proj_dim()) * gcfg.d_model);
            auto copy_in_rows = [&](uint32_t dst_row, uint32_t src_row, uint32_t count) {
                std::copy_n(
                    w_in_f32.data() + static_cast<size_t>(src_row) * gcfg.d_model,
                    static_cast<size_t>(count) * gcfg.d_model,
                    win_r.data() + static_cast<size_t>(dst_row) * gcfg.d_model);
            };
            uint32_t dst_cursor = 0u;
            copy_in_rows(dst_cursor, sh.d_inner_start, sh.d_inner_local); dst_cursor += sh.d_inner_local; // z
            copy_in_rows(dst_cursor, d_in + sh.d_inner_start, sh.d_inner_local); dst_cursor += sh.d_inner_local; // x
            copy_in_rows(dst_cursor, 2u * d_in + g_bc, lgn); dst_cursor += lgn; // B
            copy_in_rows(dst_cursor, 2u * d_in + gn + g_bc, lgn); dst_cursor += lgn; // C
            copy_in_rows(dst_cursor, 2u * d_in + 2u * gn + sh.head_start, sh.n_heads_local); // dt

            // Slice W_out columns [d_model, d_inner_local]
            std::vector<float> wout_r(static_cast<size_t>(gcfg.d_model) * sh.d_inner_local);
            for (uint32_t row = 0u; row < gcfg.d_model; ++row) {
                std::copy_n(
                    w_out_f32.data() + static_cast<size_t>(row) * d_in + sh.d_inner_start,
                    sh.d_inner_local,
                    wout_r.data() + static_cast<size_t>(row) * sh.d_inner_local);
            }

            tp_in[r]  = encode_and_repack_matrix(dev_id, quant, win_r, lcfg.proj_dim(), gcfg.d_model);
            tp_out[r] = encode_and_repack_matrix(dev_id, quant, wout_r, gcfg.d_model, sh.d_inner_local);

            // Slice 1D/conv Mamba-2 parameters
            Mamba2HostWeights lhw{};
            lhw.cfg = lcfg;
            lhw.conv_w.resize(static_cast<size_t>(lcfg.conv_dim()) * lcfg.d_conv);
            lhw.conv_bias.resize(lcfg.conv_dim());
            auto copy_conv_band = [&](uint32_t dst_c, uint32_t src_c, uint32_t cnt) {
                std::copy_n(hw_full.conv_w.data() + static_cast<size_t>(src_c) * gcfg.d_conv,
                            static_cast<size_t>(cnt) * gcfg.d_conv,
                            lhw.conv_w.data() + static_cast<size_t>(dst_c) * gcfg.d_conv);
                std::copy_n(hw_full.conv_bias.data() + src_c, cnt, lhw.conv_bias.data() + dst_c);
            };
            copy_conv_band(0u, sh.d_inner_start, sh.d_inner_local);
            copy_conv_band(sh.d_inner_local, d_in + g_bc, lgn);
            copy_conv_band(sh.d_inner_local + lgn, d_in + gn + g_bc, lgn);

            lhw.A.assign(hw_full.A.begin() + sh.head_start, hw_full.A.begin() + sh.head_start + sh.n_heads_local);
            lhw.D.assign(hw_full.D.begin() + sh.head_start, hw_full.D.begin() + sh.head_start + sh.n_heads_local);
            lhw.dt_bias.assign(hw_full.dt_bias.begin() + sh.head_start, hw_full.dt_bias.begin() + sh.head_start + sh.n_heads_local);
            lhw.norm_w.assign(hw_full.norm_w.begin() + sh.d_inner_start, hw_full.norm_w.begin() + sh.d_inner_start + sh.d_inner_local);
            tp_dw[r] = upload_weights(dev_id, lhw);

            RecurrentBlockConfig rb{};
            rb.rank        = r;
            rb.group_start = sh.group_start;
            rb.head_start  = sh.head_start;
            rb.mamba       = lcfg;
            RecurrentBlockWeights rw{};
            rw.W_in          = tp_in[r].tensor;
            rw.W_out         = tp_out[r].tensor;
            rw.conv_w_f32    = tp_dw[r].conv_w.as<float>();
            rw.conv_bias_f32 = tp_dw[r].conv_bias.as<float>();
            rw.A_f32         = tp_dw[r].A.as<float>();
            rw.D_f32         = tp_dw[r].D.as<float>();
            rw.dt_bias_f32   = tp_dw[r].dt_bias.as<float>();
            rw.norm_w_f32    = tp_dw[r].norm_w.as<float>();
            tp_blk[r]        = RecurrentBlock(rb, rw);
            REQUIRE(tp_blk[r].validate().ok());
        }

        // Arena & pools for 1x and TP=2
        RecurrentStatePoolConfig full_pcfg{gcfg, 1u, 2u, 1u, 16u, true};
        RecurrentStatePoolConfig tp_pcfg{shards[0].local_config(gcfg), 1u, 2u, 1u, 16u, true};
        auto lay_f = compute_recurrent_state_pool_layout(full_pcfg);
        auto lay_t = compute_recurrent_state_pool_layout(tp_pcfg);
        REQUIRE(lay_f.ok());
        REQUIRE(lay_t.ok());

        auto arena = make_test_arena(
            dev_id, lay_f.value().total_vram_bytes + 2u * lay_t.value().total_vram_bytes + 8192u, 4096u);
        auto pool_full_r = RecurrentStatePool::create_in_arena(full_pcfg, arena, &stream);
        auto pool_r0_r   = RecurrentStatePool::create_in_arena(tp_pcfg, arena, &tp_world.stream(0u));
        auto pool_r1_r   = RecurrentStatePool::create_in_arena(tp_pcfg, arena, &tp_world.stream(1u));
        REQUIRE(pool_full_r.ok());
        REQUIRE(pool_r0_r.ok());
        REQUIRE(pool_r1_r.ok());
        REQUIRE(pool_full_r.value().acquire_seq(0u).ok());
        REQUIRE(pool_r0_r.value().acquire_seq(0u).ok());
        REQUIRE(pool_r1_r.value().acquire_seq(0u).ok());

        // Test BOTH prefill (T = 129, Chunked SSD) AND subsequent decode (T = 1)!
        for (uint32_t T : {129u, 1u}) {
            std::vector<uint16_t> h_x(static_cast<size_t>(T) * gcfg.d_model);
            uint32_t rng = 0xF500u + T;
            for (uint16_t& h : h_x) h = f32_to_f16(rand_f32(rng, 0.7f));
            auto d_x = upload_vec(dev_id, h_x);

            // 1x forward
            const auto req_f = full_blk.required_scratch_bytes(T);
            auto d_pf        = HipDeviceBuffer::allocate(req_f.proj_f16_bytes, dev_id);
            auto d_ynf       = HipDeviceBuffer::allocate(req_f.y_norm_f16_bytes, dev_id);
            auto d_gsf       = HipDeviceBuffer::allocate(std::max<size_t>(req_f.gemm_bytes, 256u), dev_id);
            auto d_msf       = HipDeviceBuffer::allocate(req_f.mamba_bytes, dev_id);
            auto d_out_full  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * gcfg.d_model * sizeof(float), dev_id);
            REQUIRE(d_pf.ok()); REQUIRE(d_ynf.ok()); REQUIRE(d_gsf.ok()); REQUIRE(d_msf.ok()); REQUIRE(d_out_full.ok());

            RecurrentScratchBuffers sbf{
                d_pf.value().data(), d_ynf.value().data(),
                d_gsf.value().data(), req_f.gemm_bytes,
                d_msf.value().data(), req_f.mamba_bytes};
            RecurrentForwardInputs inf{};
            inf.x_norm_f16      = d_x.data();
            inf.out_partial_f32 = d_out_full.value().as<float>();
            inf.state_pool      = &pool_full_r.value();
            inf.seq_id          = 0u;
            inf.T               = T;
            REQUIRE(full_blk.forward_local(stream, inf, sbf).ok());
            REQUIRE(stream.synchronize().ok());

            // TP=2 forward + AllReduce
            const auto req_t = tp_blk[0].required_scratch_bytes(T);
            std::array<HipDeviceBuffer, 2> d_pt, d_ynt, d_gst, d_mst, d_out_tp;
            for (uint32_t r = 0u; r < 2u; ++r) {
                auto p  = HipDeviceBuffer::allocate(req_t.proj_f16_bytes, dev_id);
                auto y  = HipDeviceBuffer::allocate(req_t.y_norm_f16_bytes, dev_id);
                auto g  = HipDeviceBuffer::allocate(std::max<size_t>(req_t.gemm_bytes, 256u), dev_id);
                auto m  = HipDeviceBuffer::allocate(req_t.mamba_bytes, dev_id);
                auto o  = HipDeviceBuffer::allocate(static_cast<size_t>(T) * gcfg.d_model * sizeof(float), dev_id);
                REQUIRE(p.ok()); REQUIRE(y.ok()); REQUIRE(g.ok()); REQUIRE(m.ok()); REQUIRE(o.ok());
                d_pt[r] = std::move(p.value()); d_ynt[r] = std::move(y.value());
                d_gst[r] = std::move(g.value()); d_mst[r] = std::move(m.value());
                d_out_tp[r] = std::move(o.value());
            }

            std::array<RecurrentStatePool*, 2> tp_pools = {&pool_r0_r.value(), &pool_r1_r.value()};
            REQUIRE(tp_world.parallel_for_ranks([&](uint32_t r) -> Status {
                RecurrentScratchBuffers sbt{
                    d_pt[r].data(), d_ynt[r].data(),
                    d_gst[r].data(), req_t.gemm_bytes,
                    d_mst[r].data(), req_t.mamba_bytes};
                RecurrentForwardInputs inr{};
                inr.x_norm_f16      = d_x.data();
                inr.out_partial_f32 = d_out_tp[r].as<float>();
                inr.state_pool      = tp_pools[r];
                inr.seq_id          = 0u;
                inr.T               = T;
                return tp_blk[r].forward_local(tp_world.stream(r), inr, sbt);
            }).ok());

            std::array<float*, 2> partials = {d_out_tp[0].as<float>(), d_out_tp[1].as<float>()};
            REQUIRE(RecurrentBlock::allreduce_output(tp_world, partials, T, gcfg.d_model).ok());
            REQUIRE(tp_world.synchronize_all().ok());

            const auto out_1x = download_vec<float>(d_out_full.value(), static_cast<size_t>(T) * gcfg.d_model);
            const auto out_r0 = download_vec<float>(d_out_tp[0], static_cast<size_t>(T) * gcfg.d_model);
            const auto out_r1 = download_vec<float>(d_out_tp[1], static_cast<size_t>(T) * gcfg.d_model);

            const float diff_tp = max_abs_diff_f32(out_1x, out_r0);
            INFO("quant=" << quant_id_name(quant) << " T=" << T << " diff_tp=" << diff_tp);
            CHECK(diff_tp <= 2e-3f);
            CHECK(out_r0 == out_r1); // Deterministic AllReduce: rank 0 == rank 1 bit-exact!
        }
    }
}

// ---------------------------------------------------------------------------
// 7. RecurrentBlock::forward_local_batched (B=4), Speculative Tree + ILoRAHook & Idle Rank
// ---------------------------------------------------------------------------
TEST_CASE("GPU: RecurrentBlock forward_local_batched, speculative K-tail via state_pool, ILoRAHook & idle rank") {
    const int dev_id = pick_gpu_device();
    auto stream_res  = HipStream::create(dev_id, StreamKind::PrimaryCompute);
    REQUIRE(stream_res.ok());
    HipStream& stream = stream_res.value();

    Mamba2Config cfg{};
    cfg.d_model  = 256u;
    cfg.n_heads  = 8u;
    cfg.head_dim = 32u;
    cfg.d_state  = 64u;
    cfg.n_groups = 2u;
    cfg.d_conv   = 4u;
    cfg.rms_eps  = 1e-5f;

    const auto hw  = make_host_weights(cfg, 0x7701u);
    const auto dw  = upload_weights(dev_id, hw);
    const auto win = encode_and_repack_matrix(
        dev_id, QuantId::Q8_0,
        make_rand_vec(static_cast<size_t>(cfg.proj_dim()) * cfg.d_model, 0x7702u, 0.08f),
        cfg.proj_dim(), cfg.d_model);
    const auto wout = encode_and_repack_matrix(
        dev_id, QuantId::Q8_0,
        make_rand_vec(static_cast<size_t>(cfg.d_model) * cfg.d_inner(), 0x7703u, 0.08f),
        cfg.d_model, cfg.d_inner());

    RecurrentBlockConfig bcfg{};
    bcfg.layer_idx           = 3u;
    bcfg.recurrent_layer_idx = 0u;
    bcfg.mamba               = cfg;
    RecurrentBlockWeights bw{};
    bw.W_in          = win.tensor;
    bw.W_out         = wout.tensor;
    bw.conv_w_f32    = dw.conv_w.as<float>();
    bw.conv_bias_f32 = dw.conv_bias.as<float>();
    bw.A_f32         = dw.A.as<float>();
    bw.D_f32         = dw.D.as<float>();
    bw.dt_bias_f32   = dw.dt_bias.as<float>();
    bw.norm_w_f32    = dw.norm_w.as<float>();
    RecurrentBlock blk(bcfg, bw);
    REQUIRE(blk.validate().ok());

    constexpr uint32_t kB = 4u;
    RecurrentStatePoolConfig pcfg{cfg, 1u, kB, 1u, 16u, true};
    auto lay = compute_recurrent_state_pool_layout(pcfg);
    REQUIRE(lay.ok());
    auto arena = make_test_arena(dev_id, lay.value().total_vram_bytes * 2u + 8192u, 4096u);

    auto p_bat_r = RecurrentStatePool::create_in_arena(pcfg, arena, &stream);
    auto p_sgl_r = RecurrentStatePool::create_in_arena(pcfg, arena, &stream);
    REQUIRE(p_bat_r.ok());
    REQUIRE(p_sgl_r.ok());
    auto& p_bat = p_bat_r.value();
    auto& p_sgl = p_sgl_r.value();
    REQUIRE(p_bat.register_layer_params(0u, {bw.conv_w_f32, bw.conv_bias_f32, bw.A_f32, bw.dt_bias_f32}).ok());

    for (uint32_t s = 0u; s < kB; ++s) {
        REQUIRE(p_bat.acquire_seq(s).ok());
        REQUIRE(p_sgl.acquire_seq(s).ok());
    }
    const std::array<uint32_t, kB> seq_ids = {3u, 0u, 2u, 1u};
    REQUIRE(p_bat.upload_batched_seq_ids_async(stream, seq_ids).ok());

    std::vector<uint16_t> h_x(kB * cfg.d_model);
    uint32_t rng = 0x7710u;
    for (uint16_t& h : h_x) h = f32_to_f16(rand_f32(rng, 0.5f));
    auto d_x = upload_vec(dev_id, h_x);

    const auto req = blk.required_scratch_bytes(kB);
    auto d_proj = HipDeviceBuffer::allocate(req.proj_f16_bytes, dev_id);
    auto d_yn   = HipDeviceBuffer::allocate(req.y_norm_f16_bytes, dev_id);
    auto d_gs   = HipDeviceBuffer::allocate(std::max<size_t>(req.gemm_bytes, 256u), dev_id);
    auto d_ms   = HipDeviceBuffer::allocate(req.mamba_bytes, dev_id);
    auto d_ob   = HipDeviceBuffer::allocate(kB * cfg.d_model * sizeof(float), dev_id);
    auto d_os   = HipDeviceBuffer::allocate(kB * cfg.d_model * sizeof(float), dev_id);
    REQUIRE(d_proj.ok()); REQUIRE(d_yn.ok()); REQUIRE(d_gs.ok()); REQUIRE(d_ms.ok()); REQUIRE(d_ob.ok()); REQUIRE(d_os.ok());
    RecurrentScratchBuffers sb{d_proj.value().data(), d_yn.value().data(), d_gs.value().data(), req.gemm_bytes, d_ms.value().data(), req.mamba_bytes};

    struct CountingLoraHook final : public ILoRAHook {
        uint32_t calls = 0u;
        Status apply_delta(
            const HipStream&, uint32_t, uint32_t, ProjectionKind,
            const void*, void*, bool, uint32_t, uint32_t, uint32_t, uint32_t) override {
            ++calls;
            return Status::Ok();
        }
        Status apply_embedding_delta(
            const HipStream&, const int32_t*, uint32_t, float*, uint32_t, uint32_t) override {
            return Status::Ok();
        }
        Status apply_embedding_delta_host(
            std::span<const int32_t>, std::span<float>, uint32_t, uint32_t) override {
            return Status::Ok();
        }
    } lora_hook;

    RecurrentBatchedForwardInputs bin{};
    bin.x_norm_f16      = d_x.data();
    bin.out_partial_f32 = d_ob.value().as<float>();
    bin.seq_ids_dev     = p_bat.batched_seq_ids_dev();
    bin.state_pool      = &p_bat;
    bin.B               = kB;
    bin.lora_hook       = &lora_hook;
    REQUIRE(blk.forward_local_batched(stream, bin, sb).ok());
    CHECK(lora_hook.calls == 2u); // W_in + W_out LoRA hooks invoked

    for (uint32_t b = 0u; b < kB; ++b) {
        RecurrentForwardInputs sin{};
        sin.x_norm_f16      = d_x.as<uint16_t>() + static_cast<size_t>(b) * cfg.d_model;
        sin.out_partial_f32 = d_os.value().as<float>() + static_cast<size_t>(b) * cfg.d_model;
        sin.state_pool      = &p_sgl;
        sin.seq_id          = seq_ids[b];
        sin.T               = 1u;
        REQUIRE(blk.forward_local(stream, sin, sb).ok());
    }
    REQUIRE(stream.synchronize().ok());

    const auto ob = download_vec<float>(d_ob.value(), kB * cfg.d_model);
    const auto os = download_vec<float>(d_os.value(), kB * cfg.d_model);
    CHECK(max_abs_diff_f32(ob, os) <= 2e-3f);

    // Speculative verify via RecurrentBlock + state_pool K-tail commit
    const std::vector<int32_t> parents = {-1, 0, 1, 0};
    auto d_parents = upload_vec(dev_id, parents);
    RecurrentForwardInputs spec_in{};
    spec_in.x_norm_f16       = d_x.data();
    spec_in.out_partial_f32  = d_ob.value().as<float>();
    spec_in.state_pool       = &p_bat;
    spec_in.seq_id           = 0u;
    spec_in.T                = 4u;
    spec_in.tree_parents_dev = d_parents.as<int32_t>();
    spec_in.update_state     = false;
    spec_in.record_spec_tail = true;
    REQUIRE(blk.forward_local(stream, spec_in, sb).ok());
    CHECK(p_bat.spec_tail_recorded_nodes(0u, 0u) == 4u);
    const std::array<int32_t, 2> acc = {0, 3};
    REQUIRE(p_bat.commit_accepted(0u, acc).ok());
    CHECK(p_bat.spec_tail_recorded_nodes(0u, 0u) == 0u);
    REQUIRE(stream.synchronize().ok());

    // Idle rank RecurrentBlock zero-fills out_partial_f32 cleanly
    RecurrentBlockConfig idle_cfg{};
    idle_cfg.mamba.d_model = cfg.d_model;
    RecurrentBlock idle_blk(idle_cfg, {});
    REQUIRE(idle_blk.validate().ok());
    RecurrentForwardInputs idle_in{};
    idle_in.out_partial_f32 = d_ob.value().as<float>();
    idle_in.T               = 2u;
    REQUIRE(idle_blk.forward_local(stream, idle_in, sb).ok());
    REQUIRE(stream.synchronize().ok());
    const auto zero_out = download_vec<float>(d_ob.value(), 2u * cfg.d_model);
    for (float v : zero_out) {
        CHECK(v == 0.0f);
    }
}
