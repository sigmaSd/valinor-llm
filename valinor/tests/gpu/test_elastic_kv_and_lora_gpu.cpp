#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/blocks/attention_block.hpp"
#include "valinor/engine/blocks/dense_ffn_block.hpp"
#include "valinor/engine/blocks/recurrent_block.hpp"
#include "valinor/engine/hooks/lora_hook.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kv/elastic_kv.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/models/nemotron_h_moe.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

using valinor::core::ErrorCode;
using valinor::core::GgufQuantType;
using valinor::core::IFileSystem;
using valinor::core::Result;
using valinor::core::Status;
using namespace valinor::engine;
using namespace valinor::engine::blocks;
using namespace valinor::engine::hooks;
using namespace valinor::engine::kernels;
using namespace valinor::engine::kv;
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

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return -1.0;
        }
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff_f32(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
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

class GpuTestMemFs final : public IFileSystem {
public:
    bool exists(const std::filesystem::path& path) const override {
        return files_.find(path.generic_string()) != files_.end();
    }
    bool is_regular_file(const std::filesystem::path& path) const override { return exists(path); }
    Result<uint64_t> file_size(const std::filesystem::path& path) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) return Status::Error(ErrorCode::NotFound, "not found");
        return static_cast<uint64_t>(it->second.size());
    }
    Result<int64_t> mtime_ns(const std::filesystem::path& path) const override {
        if (!exists(path)) return Status::Error(ErrorCode::NotFound, "not found");
        return int64_t{1000};
    }
    Result<std::vector<uint8_t>> read_all(const std::filesystem::path& path) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) return Status::Error(ErrorCode::NotFound, "not found");
        return it->second;
    }
    Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& path, uint64_t offset, size_t size) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) return Status::Error(ErrorCode::NotFound, "not found");
        if (offset >= it->second.size()) return std::vector<uint8_t>{};
        const size_t take = std::min<size_t>(size, it->second.size() - static_cast<size_t>(offset));
        return std::vector<uint8_t>(
            it->second.begin() + static_cast<std::ptrdiff_t>(offset),
            it->second.begin() + static_cast<std::ptrdiff_t>(offset + take));
    }
    Status write_all(const std::filesystem::path& path, std::span<const uint8_t> data) const override {
        files_[path.generic_string()].assign(data.begin(), data.end());
        return Status::Ok();
    }
    Status create_directories(const std::filesystem::path&) const override { return Status::Ok(); }
    bool remove_file(const std::filesystem::path& path) const override {
        return files_.erase(path.generic_string()) > 0u;
    }

private:
    mutable std::unordered_map<std::string, std::vector<uint8_t>> files_;
};

struct RepackedF16Matrix {
    HipDeviceBuffer buf;
    WeightTensor    tensor{};
};

RepackedF16Matrix make_f16_weight(int dev_id, uint32_t rows, uint32_t cols, std::span<const float> row_major_f32) {
    REQUIRE(row_major_f32.size() == static_cast<size_t>(rows) * cols);
    std::vector<uint8_t> raw_f16(static_cast<size_t>(rows) * cols * 2u, 0u);
    for (size_t i = 0u; i < row_major_f32.size(); ++i) {
        const uint16_t h = f32_to_f16(row_major_f32[i]);
        std::memcpy(raw_f16.data() + i * 2u, &h, 2u);
    }
    const uint64_t rep_bytes = repacked_matrix_bytes(QuantId::F16, rows, cols);
    std::vector<uint8_t> repacked(static_cast<size_t>(rep_bytes), 0u);
    REQUIRE(repack_gguf_rows_to_tile32x256(QuantId::F16, raw_f16, 0u, rows, cols, repacked).ok());

    auto dbuf = upload_vec(dev_id, repacked);
    WeightTensor wt = WeightTensor::make_repacked(dbuf.data(), rows, cols, QuantId::F16);
    wt.fp8_w_scale  = compute_tile32x256_fp8_w_scale(QuantId::F16, repacked, rows, cols);
    REQUIRE(wt.valid());
    return RepackedF16Matrix{std::move(dbuf), wt};
}

} // namespace

// ===========================================================================
// 1. GPU Elastic KV Down-Quantization (F16->Q6, F16->Q4, F16->Q8, Q8->Q4)
//    Both DualTierPool and InPlace modes verified against kv_dequantize_vec_cpu
// ===========================================================================
TEST_CASE("WP2.3 GPU: k_elastic_kv_downquant_k/v DualTierPool & InPlace accuracy across dtypes") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    const auto& stream = stream_res.value();

    constexpr uint32_t n_blocks  = 6u;
    constexpr uint32_t n_head_kv = 4u;
    constexpr uint32_t head_dim  = 128u;

    struct DtypePair {
        KvDtype near_k;
        KvDtype near_v;
        KvDtype far_k;
        KvDtype far_v;
        double  min_cos_k;
        double  min_cos_v;
    };
    const std::array<DtypePair, 4> cases = {{
        {KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, 0.998, 0.990},
        {KvDtype::F16, KvDtype::F16, KvDtype::Q8, KvDtype::Q6, 0.999, 0.998},
        {KvDtype::F16, KvDtype::F16, KvDtype::Q4, KvDtype::Q4, 0.990, 0.990},
        {KvDtype::Q8,  KvDtype::Q8,  KvDtype::Q4, KvDtype::Q4, 0.990, 0.990},
    }};

    uint32_t rng = 0x20261231u;
    for (const auto& c : cases) {
        const size_t near_k_hb = kv_head_block_bytes(c.near_k, head_dim);
        const size_t near_v_hb = kv_head_block_bytes(c.near_v, head_dim);
        const size_t far_k_hb  = kv_head_block_bytes(c.far_k, head_dim);
        const size_t far_v_hb  = kv_head_block_bytes(c.far_v, head_dim);
        const size_t near_k_bb = kv_block_bytes(c.near_k, n_head_kv, head_dim);
        const size_t near_v_bb = kv_block_bytes(c.near_v, n_head_kv, head_dim);
        const size_t far_k_bb  = kv_block_bytes(c.far_k, n_head_kv, head_dim);
        const size_t far_v_bb  = kv_block_bytes(c.far_v, n_head_kv, head_dim);

        std::vector<uint8_t> h_near_k(n_blocks * near_k_bb, 0u);
        std::vector<uint8_t> h_near_v(n_blocks * near_v_bb, 0u);
        std::vector<float>   orig_k(n_blocks * n_head_kv * kKvBlockSize * head_dim);
        std::vector<float>   orig_v(n_blocks * n_head_kv * kKvBlockSize * head_dim);

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            for (uint32_t h = 0u; h < n_head_kv; ++h) {
                for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                    const size_t base = ((static_cast<size_t>(b) * n_head_kv + h) * kKvBlockSize + t) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        orig_k[base + d] = rand_f32(rng, 2.5f);
                        orig_v[base + d] = rand_f32(rng, 2.0f);
                    }
                    REQUIRE(kv_quantize_vec_cpu(
                        c.near_k, n_head_kv, head_dim, b, h, t,
                        std::span<const float>(orig_k.data() + base, head_dim),
                        h_near_k).ok());
                    REQUIRE(kv_quantize_vec_cpu(
                        c.near_v, n_head_kv, head_dim, b, h, t,
                        std::span<const float>(orig_v.data() + base, head_dim),
                        h_near_v).ok());
                }
            }
        }

        // --- Mode A: DualTierPool (non-trivial src -> dst permutation) ---
        {
            const std::vector<ElasticBlockPair> pairs = {{0, 3}, {2, 0}, {5, 1}, {1, 2}};
            auto d_near_k = upload_vec(dev_id, h_near_k);
            auto d_near_v = upload_vec(dev_id, h_near_v);
            auto d_far_k  = HipDeviceBuffer::allocate(4u * far_k_bb, dev_id);
            auto d_far_v  = HipDeviceBuffer::allocate(4u * far_v_bb, dev_id);
            REQUIRE(d_far_k.ok());
            REQUIRE(d_far_v.ok());
            auto d_pairs = upload_vec(dev_id, pairs);

            ElasticKvDownquantParams dp{};
            dp.near_k_pool  = d_near_k.data();
            dp.near_v_pool  = d_near_v.data();
            dp.far_k_pool   = d_far_k.value().data();
            dp.far_v_pool   = d_far_v.value().data();
            dp.pairs_dev    = static_cast<const ElasticBlockPair*>(d_pairs.data());
            dp.num_pairs    = static_cast<uint32_t>(pairs.size());
            dp.n_head_kv    = n_head_kv;
            dp.head_dim     = head_dim;
            dp.near_k_dtype = c.near_k;
            dp.near_v_dtype = c.near_v;
            dp.far_k_dtype  = c.far_k;
            dp.far_v_dtype  = c.far_v;
            dp.in_place     = false;

            {
                HotLoopGuard guard;
                REQUIRE_MESSAGE(launch_elastic_kv_downquant(stream, dp).ok(), "dual-tier downquant failed");
                REQUIRE(stream.synchronize().ok());
                CHECK(guard.violation_count() == 0u);
            }

            const auto h_far_k = download_vec<uint8_t>(d_far_k.value(), 4u * far_k_bb);
            const auto h_far_v = download_vec<uint8_t>(d_far_v.value(), 4u * far_v_bb);

            std::vector<float> ref_k_all, got_k_all, ref_v_all, got_v_all;
            std::vector<float> dq(head_dim);
            for (const auto& pr : pairs) {
                for (uint32_t h = 0u; h < n_head_kv; ++h) {
                    for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                        const size_t base = ((static_cast<size_t>(pr.src_block) * n_head_kv + h) * kKvBlockSize + t) * head_dim;
                        REQUIRE(kv_dequantize_vec_cpu(
                            c.far_k, n_head_kv, head_dim, static_cast<uint32_t>(pr.dst_block), h, t,
                            h_far_k, dq).ok());
                        ref_k_all.insert(ref_k_all.end(), orig_k.begin() + static_cast<std::ptrdiff_t>(base), orig_k.begin() + static_cast<std::ptrdiff_t>(base + head_dim));
                        got_k_all.insert(got_k_all.end(), dq.begin(), dq.end());

                        REQUIRE(kv_dequantize_vec_cpu(
                            c.far_v, n_head_kv, head_dim, static_cast<uint32_t>(pr.dst_block), h, t,
                            h_far_v, dq).ok());
                        ref_v_all.insert(ref_v_all.end(), orig_v.begin() + static_cast<std::ptrdiff_t>(base), orig_v.begin() + static_cast<std::ptrdiff_t>(base + head_dim));
                        got_v_all.insert(got_v_all.end(), dq.begin(), dq.end());
                    }
                }
            }
            CHECK(cosine_similarity(ref_k_all, got_k_all) >= c.min_cos_k);
            CHECK(cosine_similarity(ref_v_all, got_v_all) >= c.min_cos_v);
        }

        // --- Mode B: InPlace (re-encodes directly inside near_k_pool / near_v_pool) ---
        {
            const std::vector<ElasticBlockPair> pairs = {{0, 0}, {3, 3}, {5, 5}};
            auto d_near_k = upload_vec(dev_id, h_near_k);
            auto d_near_v = upload_vec(dev_id, h_near_v);
            auto d_pairs  = upload_vec(dev_id, pairs);

            ElasticKvDownquantParams dp{};
            dp.near_k_pool  = d_near_k.data();
            dp.near_v_pool  = d_near_v.data();
            dp.far_k_pool   = d_near_k.data();
            dp.far_v_pool   = d_near_v.data();
            dp.pairs_dev    = static_cast<const ElasticBlockPair*>(d_pairs.data());
            dp.num_pairs    = static_cast<uint32_t>(pairs.size());
            dp.n_head_kv    = n_head_kv;
            dp.head_dim     = head_dim;
            dp.near_k_dtype = c.near_k;
            dp.near_v_dtype = c.near_v;
            dp.far_k_dtype  = c.far_k;
            dp.far_v_dtype  = c.far_v;
            dp.in_place     = true;

            REQUIRE(launch_elastic_kv_downquant(stream, dp).ok());
            REQUIRE(stream.synchronize().ok());

            const auto h_ip_k = download_vec<uint8_t>(d_near_k, n_blocks * near_k_bb);
            const auto h_ip_v = download_vec<uint8_t>(d_near_v, n_blocks * near_v_bb);

            std::vector<float> ref_k_all, got_k_all, ref_v_all, got_v_all;
            std::vector<float> dq(head_dim);
            for (const auto& pr : pairs) {
                for (uint32_t h = 0u; h < n_head_kv; ++h) {
                    for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                        const size_t base = ((static_cast<size_t>(pr.src_block) * n_head_kv + h) * kKvBlockSize + t) * head_dim;
                        REQUIRE(kv_dequantize_vec_cpu(
                            c.far_k, 1u, head_dim, 0u, 0u, t,
                            std::span<const uint8_t>(h_ip_k.data() + static_cast<size_t>(pr.src_block) * near_k_bb + h * near_k_hb, far_k_hb),
                            dq).ok());
                        ref_k_all.insert(ref_k_all.end(), orig_k.begin() + static_cast<std::ptrdiff_t>(base), orig_k.begin() + static_cast<std::ptrdiff_t>(base + head_dim));
                        got_k_all.insert(got_k_all.end(), dq.begin(), dq.end());

                        REQUIRE(kv_dequantize_vec_cpu(
                            c.far_v, 1u, head_dim, 0u, 0u, t,
                            std::span<const uint8_t>(h_ip_v.data() + static_cast<size_t>(pr.src_block) * near_v_bb + h * near_v_hb, far_v_hb),
                            dq).ok());
                        ref_v_all.insert(ref_v_all.end(), orig_v.begin() + static_cast<std::ptrdiff_t>(base), orig_v.begin() + static_cast<std::ptrdiff_t>(base + head_dim));
                        got_v_all.insert(got_v_all.end(), dq.begin(), dq.end());
                    }
                }
            }
            CHECK(cosine_similarity(ref_k_all, got_k_all) >= c.min_cos_k);
            CHECK(cosine_similarity(ref_v_all, got_v_all) >= c.min_cos_v);
        }
    }
}

// ===========================================================================
// 2. GPU Mixed-Tier Elastic KV Paged Attention Decode
//    n_kv in {32, 64, 256, 1024}, DualTierPool & InPlace, vs Pure F16 CPU Ref,
//    plus Static HIP Graph == --no-graphs bit-identity!
// ===========================================================================
TEST_CASE("WP2.3 GPU: k_elastic_kv_paged_attention_decode mixed near-F16 / far-Q6/Q4 & HIP Graph bit-identity") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    auto& stream = stream_res.value();

    constexpr uint32_t T         = 1u;
    constexpr uint32_t n_head_q  = 8u;
    constexpr uint32_t n_head_kv = 2u;
    constexpr uint32_t head_dim  = 128u;

    const std::array<uint32_t, 4> n_kv_cases = {32u, 64u, 256u, 1024u};
    uint32_t rng = 0x51A2B3C4u;

    for (uint32_t n_kv : n_kv_cases) {
        const uint32_t n_blocks  = (n_kv + kKvBlockSize - 1u) / kKvBlockSize;
        const uint32_t far_count = n_blocks / 2u; // Older half far (Q6/Q4), newer half near (F16/F16)

        const size_t near_k_bb = kv_block_bytes(KvDtype::F16, n_head_kv, head_dim);
        const size_t near_v_bb = kv_block_bytes(KvDtype::F16, n_head_kv, head_dim);
        const size_t far_k_bb  = kv_block_bytes(KvDtype::Q6, n_head_kv, head_dim);
        const size_t far_v_bb  = kv_block_bytes(KvDtype::Q4, n_head_kv, head_dim);

        std::vector<uint8_t> h_near_k(n_blocks * near_k_bb, 0u);
        std::vector<uint8_t> h_near_v(n_blocks * near_v_bb, 0u);
        std::vector<int32_t> pure_bt(n_blocks);
        std::iota(pure_bt.begin(), pure_bt.end(), 0);

        for (uint32_t b = 0u; b < n_blocks; ++b) {
            for (uint32_t h = 0u; h < n_head_kv; ++h) {
                for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                    std::vector<float> kv(head_dim), vv(head_dim);
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        kv[d] = rand_f32(rng, 1.0f);
                        vv[d] = rand_f32(rng, 1.0f);
                    }
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, head_dim, b, h, t, kv, h_near_k).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, head_dim, b, h, t, vv, h_near_v).ok());
                }
            }
        }

        std::vector<uint16_t> h_q(T * n_head_q * head_dim);
        std::vector<uint16_t> h_gate(T * n_head_q * head_dim);
        for (size_t i = 0u; i < h_q.size(); ++i) {
            h_q[i]    = f32_to_f16(rand_f32(rng, 1.0f));
            h_gate[i] = f32_to_f16(rand_f32(rng, 1.5f));
        }

        // Pure F16 CPU reference
        std::vector<float> ref_pure_f16(T * n_head_q * head_dim, 0.0f);
        REQUIRE(cpu_reference_elastic_kv_attention(
            h_q, h_near_k, h_near_v, {}, {}, h_gate, pure_bt, {},
            T, n_head_q, n_head_kv, head_dim, n_kv, n_kv - 1u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, ref_pure_f16).ok());

        // Down-quantize older half on GPU into dedicated far pool
        auto d_near_k = upload_vec(dev_id, h_near_k);
        auto d_near_v = upload_vec(dev_id, h_near_v);
        auto d_far_k  = HipDeviceBuffer::allocate(std::max<size_t>(far_count * far_k_bb, 64u), dev_id);
        auto d_far_v  = HipDeviceBuffer::allocate(std::max<size_t>(far_count * far_v_bb, 64u), dev_id);
        REQUIRE(d_far_k.ok());
        REQUIRE(d_far_v.ok());

        std::vector<ElasticBlockPair> pairs;
        std::vector<int32_t> dual_bt(n_blocks);
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            if (b < far_count) {
                pairs.push_back(ElasticBlockPair{static_cast<int32_t>(b), static_cast<int32_t>(b)});
                dual_bt[b] = encode_far_block_id(static_cast<int32_t>(b));
            } else {
                dual_bt[b] = static_cast<int32_t>(b);
            }
        }
        auto d_pairs = upload_vec(dev_id, pairs);

        ElasticKvDownquantParams dp{};
        dp.near_k_pool  = d_near_k.data();
        dp.near_v_pool  = d_near_v.data();
        dp.far_k_pool   = d_far_k.value().data();
        dp.far_v_pool   = d_far_v.value().data();
        dp.pairs_dev    = static_cast<const ElasticBlockPair*>(d_pairs.data());
        dp.num_pairs    = static_cast<uint32_t>(pairs.size());
        dp.n_head_kv    = n_head_kv;
        dp.head_dim     = head_dim;
        dp.near_k_dtype = KvDtype::F16;
        dp.near_v_dtype = KvDtype::F16;
        dp.far_k_dtype  = KvDtype::Q6;
        dp.far_v_dtype  = KvDtype::Q4;
        dp.in_place     = false;
        REQUIRE(launch_elastic_kv_downquant(stream, dp).ok());
        REQUIRE(stream.synchronize().ok());

        auto d_q    = upload_vec(dev_id, h_q);
        auto d_gate = upload_vec(dev_id, h_gate);
        auto d_bt   = upload_vec(dev_id, dual_bt);

        const size_t scratch_b = elastic_kv_attention_required_scratch_bytes(T, n_head_q, head_dim, n_kv);
        auto d_scratch = HipDeviceBuffer::allocate(std::max<size_t>(scratch_b, 64u), dev_id);
        REQUIRE(d_scratch.ok());
        auto d_out_eager = HipDeviceBuffer::allocate(T * n_head_q * head_dim * sizeof(float), dev_id);
        auto d_out_graph = HipDeviceBuffer::allocate(T * n_head_q * head_dim * sizeof(float), dev_id);
        auto d_out_f16   = HipDeviceBuffer::allocate(T * n_head_q * head_dim * sizeof(uint16_t), dev_id);
        REQUIRE(d_out_eager.ok());
        REQUIRE(d_out_graph.ok());
        REQUIRE(d_out_f16.ok());

        ElasticKvAttentionParams ap{};
        ap.q_f16           = d_q.data();
        ap.near_k_pool     = d_near_k.data();
        ap.near_v_pool     = d_near_v.data();
        ap.far_k_pool      = d_far_k.value().data();
        ap.far_v_pool      = d_far_v.value().data();
        ap.gate_f16_opt    = d_gate.data();
        ap.out_f16         = d_out_f16.value().data();
        ap.out_f32         = static_cast<float*>(d_out_eager.value().data());
        ap.block_table_dev = static_cast<const int32_t*>(d_bt.data());
        ap.scratch         = d_scratch.value().data();
        ap.scratch_bytes   = scratch_b;
        ap.T               = T;
        ap.n_head_q        = n_head_q;
        ap.n_head_kv       = n_head_kv;
        ap.head_dim        = head_dim;
        ap.n_kv            = n_kv;
        ap.q_pos_base      = n_kv - 1u;
        ap.max_n_kv_hint   = n_kv;
        ap.causal          = true;
        ap.near_k_dtype    = KvDtype::F16;
        ap.near_v_dtype    = KvDtype::F16;
        ap.far_k_dtype     = KvDtype::Q6;
        ap.far_v_dtype     = KvDtype::Q4;

        // Eager run under HotLoopGuard
        {
            HotLoopGuard guard;
            REQUIRE_MESSAGE(launch_elastic_kv_paged_attention_decode(stream, ap).ok(), "elastic attention eager failed");
            REQUIRE(stream.synchronize().ok());
            CHECK(guard.violation_count() == 0u);
        }

        const auto h_eager = download_vec<float>(d_out_eager.value(), T * n_head_q * head_dim);
        const double cos_vs_f16 = cosine_similarity(ref_pure_f16, h_eager);
        CHECK_MESSAGE(cos_vs_f16 >= 0.998, "n_kv=" << n_kv << " cos=" << cos_vs_f16);

        // Static HIP Graph capture & replay must be BIT-IDENTICAL to eager!
        ap.out_f32 = static_cast<float*>(d_out_graph.value().data());
        GraphCache gcache;
        const GraphKey gkey{0xE1A5u, T, n_kv};
        REQUIRE(gcache.execute_or_capture(
            gkey, stream, [&](HipStream& s) { return launch_elastic_kv_paged_attention_decode(s, ap); }).ok());
        // Replay cached graph a second time to confirm cached launch hit!
        REQUIRE(gcache.execute_or_capture(
            gkey, stream, [&](HipStream& s) { return launch_elastic_kv_paged_attention_decode(s, ap); }).ok());
        CHECK(gcache.stats().hits == 1u);
        REQUIRE(stream.synchronize().ok());
        const auto h_graph = download_vec<float>(d_out_graph.value(), T * n_head_q * head_dim);
        CHECK(std::memcmp(h_eager.data(), h_graph.data(), h_eager.size() * sizeof(float)) == 0);

        // Also verify InPlace mode on GPU (n_kv == 256)
        if (n_kv == 256u) {
            std::vector<ElasticBlockPair> ip_pairs;
            std::vector<uint8_t> h_tiers(n_blocks, 0u);
            for (uint32_t b = 0u; b < far_count; ++b) {
                ip_pairs.push_back(ElasticBlockPair{static_cast<int32_t>(b), static_cast<int32_t>(b)});
                h_tiers[b] = 1u;
            }
            auto d_ip_pairs = upload_vec(dev_id, ip_pairs);
            auto d_tiers    = upload_vec(dev_id, h_tiers);
            auto d_pure_bt  = upload_vec(dev_id, pure_bt);

            ElasticKvDownquantParams ip_dp = dp;
            ip_dp.far_k_pool = d_near_k.data();
            ip_dp.far_v_pool = d_near_v.data();
            ip_dp.pairs_dev  = static_cast<const ElasticBlockPair*>(d_ip_pairs.data());
            ip_dp.in_place   = true;
            REQUIRE(launch_elastic_kv_downquant(stream, ip_dp).ok());
            REQUIRE(stream.synchronize().ok());

            ElasticKvAttentionParams ip_ap = ap;
            ip_ap.far_k_pool      = nullptr;
            ip_ap.far_v_pool      = nullptr;
            ip_ap.block_table_dev = static_cast<const int32_t*>(d_pure_bt.data());
            ip_ap.block_tiers_dev = static_cast<const uint8_t*>(d_tiers.data());
            ip_ap.out_f32         = static_cast<float*>(d_out_graph.value().data());
            REQUIRE(launch_elastic_kv_paged_attention_decode(stream, ip_ap).ok());
            REQUIRE(stream.synchronize().ok());

            const auto h_ip = download_vec<float>(d_out_graph.value(), T * n_head_q * head_dim);
            CHECK(std::memcmp(h_eager.data(), h_ip.data(), h_eager.size() * sizeof(float)) == 0);
        }
    }
}

// ===========================================================================
// 3. GPU LoraHook::apply_delta Matrix: T, rank, FP32/FP16, Multi-Adapter,
//    TP out_row_offset, Zero/Empty No-Op, HotLoopGuard & HIP Graph Bit-Identity
// ===========================================================================
TEST_CASE("WP2.3 GPU: LoraHook::apply_delta exhaustive T/rank/dtype/multi-adapter/TP/Graph parity") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    auto& stream = stream_res.value();

    GpuTestMemFs fs;
    constexpr uint32_t in_dim  = 256u;
    constexpr uint32_t out_dim = 320u;

    const std::array<uint32_t, 5> ranks = {4u, 8u, 16u, 32u, 64u};
    const std::array<uint32_t, 5> t_vals = {1u, 4u, 16u, 64u, 256u};

    LoraHook hook;
    for (uint32_t r : ranks) {
        SyntheticLoraSpec s1{};
        s1.alpha = static_cast<float>(r * 2u);
        s1.seed  = 0x1000ULL + r;
        s1.pairs = {
            SyntheticLoraPairSpec{r, ProjectionKind::AttnQ, in_dim, out_dim, r, GgufQuantType::F16, {}, {}},
        };
        const std::filesystem::path p1 = "mem/lora1_r" + std::to_string(r) + ".gguf";
        REQUIRE(write_synthetic_lora_gguf(p1, s1, &fs).ok());
        REQUIRE(hook.registry().load_from_gguf(p1, "a1_r" + std::to_string(r), 1.0f, &fs).ok());

        SyntheticLoraSpec s2{};
        s2.alpha = static_cast<float>(r);
        s2.seed  = 0x9000ULL + r;
        s2.pairs = {
            SyntheticLoraPairSpec{r, ProjectionKind::AttnQ, in_dim, out_dim, r, GgufQuantType::F32, {}, {}},
        };
        const std::filesystem::path p2 = "mem/lora2_r" + std::to_string(r) + ".gguf";
        REQUIRE(write_synthetic_lora_gguf(p2, s2, &fs).ok());
        REQUIRE(hook.registry().load_from_gguf(p2, "a2_r" + std::to_string(r), 1.0f, &fs).ok());
    }

    const std::array<int, 1> dev_ids = {dev_id};
    REQUIRE(hook.init_gpu_ranks(dev_ids, 256u).ok());
    REQUIRE(hook.gpu_initialized());
    CHECK(hook.max_T() == 256u);
    CHECK(hook.max_rank() == 64u);

    uint32_t rng = 0x77AA88BBu;
    std::vector<uint16_t> h_x_full(256u * in_dim);
    std::vector<float>    h_base_f32_full(256u * out_dim);
    std::vector<uint16_t> h_base_f16_full(256u * out_dim);
    for (auto& v : h_x_full) {
        v = f32_to_f16(rand_f32(rng, 0.8f));
    }
    for (size_t i = 0u; i < h_base_f32_full.size(); ++i) {
        const float f = rand_f32(rng, 0.5f);
        h_base_f32_full[i] = f;
        h_base_f16_full[i] = f32_to_f16(f);
    }

    auto d_x       = upload_vec(dev_id, h_x_full);
    auto d_out_f32 = HipDeviceBuffer::allocate(256u * out_dim * sizeof(float), dev_id);
    auto d_out_f16 = HipDeviceBuffer::allocate(256u * out_dim * sizeof(uint16_t), dev_id);
    REQUIRE(d_out_f32.ok());
    REQUIRE(d_out_f16.ok());

    // 3a. Empty & zero-scale no-op leaves output untouched
    {
        REQUIRE(d_out_f32.value().copy_from_host(h_base_f32_full.data(), 16u * out_dim * sizeof(float)).ok());
        hook.clear_active_adapters();
        REQUIRE(hook.apply_delta(stream, 0u, 16u, ProjectionKind::AttnQ,
                                 d_x.data(), d_out_f32.value().data(), true, 16u, in_dim, out_dim, 0u).ok());
        const std::array<ActiveLoraRef, 1> zero_ref = {ActiveLoraRef{"a1_r16", 0.0f}};
        REQUIRE(hook.set_active_adapters(zero_ref).ok());
        REQUIRE(hook.apply_delta(stream, 0u, 16u, ProjectionKind::AttnQ,
                                 d_x.data(), d_out_f32.value().data(), true, 16u, in_dim, out_dim, 0u).ok());
        REQUIRE(stream.synchronize().ok());
        const auto got = download_vec<float>(d_out_f32.value(), 16u * out_dim);
        CHECK(std::memcmp(got.data(), h_base_f32_full.data(), got.size() * sizeof(float)) == 0);
    }

    // 3b. Sweep T x rank x {output_is_f32=true, false} with multi-adapter composition + TP out_row_offset
    for (uint32_t r : ranks) {
        const std::array<ActiveLoraRef, 2> active = {
            ActiveLoraRef{"a1_r" + std::to_string(r), 0.7f},
            ActiveLoraRef{"a2_r" + std::to_string(r), 0.4f},
        };
        REQUIRE(hook.set_active_adapters(active).ok());

        for (uint32_t T : t_vals) {
            const uint32_t tp_off = (T == 16u) ? 96u : 0u;
            const uint32_t tp_out = (T == 16u) ? 160u : out_dim;

            // FP32 output check
            std::vector<float> ref_f32(h_base_f32_full.begin(), h_base_f32_full.begin() + static_cast<std::ptrdiff_t>(T * tp_out));
            REQUIRE(lora_reference_cpu(
                hook.registry(), active, r, ProjectionKind::AttnQ,
                std::span<const uint16_t>(h_x_full.data(), static_cast<size_t>(T) * in_dim),
                ref_f32, {}, T, in_dim, tp_out, tp_off).ok());

            REQUIRE(d_out_f32.value().copy_from_host(h_base_f32_full.data(), static_cast<size_t>(T) * tp_out * sizeof(float)).ok());
            {
                HotLoopGuard guard;
                REQUIRE(hook.apply_delta(
                    stream, 0u, r, ProjectionKind::AttnQ,
                    d_x.data(), d_out_f32.value().data(), true, T, in_dim, tp_out, tp_off).ok());
                REQUIRE(stream.synchronize().ok());
                CHECK(guard.violation_count() == 0u);
            }
            const auto got_f32 = download_vec<float>(d_out_f32.value(), static_cast<size_t>(T) * tp_out);
            const float err_f32 = max_abs_diff_f32(ref_f32, got_f32);
            CHECK_MESSAGE(err_f32 <= 2e-3f, "FP32 T=" << T << " r=" << r << " err=" << err_f32);

            // FP16 output check
            std::vector<uint16_t> ref_f16(h_base_f16_full.begin(), h_base_f16_full.begin() + static_cast<std::ptrdiff_t>(T * tp_out));
            REQUIRE(lora_reference_cpu(
                hook.registry(), active, r, ProjectionKind::AttnQ,
                std::span<const uint16_t>(h_x_full.data(), static_cast<size_t>(T) * in_dim),
                {}, ref_f16, T, in_dim, tp_out, tp_off).ok());

            REQUIRE(d_out_f16.value().copy_from_host(h_base_f16_full.data(), static_cast<size_t>(T) * tp_out * sizeof(uint16_t)).ok());
            REQUIRE(hook.apply_delta(
                stream, 0u, r, ProjectionKind::AttnQ,
                d_x.data(), d_out_f16.value().data(), false, T, in_dim, tp_out, tp_off).ok());
            REQUIRE(stream.synchronize().ok());
            const auto got_f16 = download_vec<uint16_t>(d_out_f16.value(), static_cast<size_t>(T) * tp_out);
            std::vector<float> ref_f16_as_f32(ref_f16.size()), got_f16_as_f32(got_f16.size());
            for (size_t i = 0u; i < ref_f16.size(); ++i) {
                ref_f16_as_f32[i] = f16_to_f32(ref_f16[i]);
                got_f16_as_f32[i] = f16_to_f32(got_f16[i]);
            }
            const float err_f16 = max_abs_diff_f32(ref_f16_as_f32, got_f16_as_f32);
            CHECK_MESSAGE(err_f16 <= 2e-3f, "FP16 T=" << T << " r=" << r << " err=" << err_f16);
        }
    }

    // 3c. HIP Graph capture & replay bit-identical to eager
    {
        const std::array<ActiveLoraRef, 2> active = {
            ActiveLoraRef{"a1_r32", 0.65f},
            ActiveLoraRef{"a2_r32", 0.35f},
        };
        REQUIRE(hook.set_active_adapters(active).ok());
        constexpr uint32_t T = 16u;

        REQUIRE(d_out_f32.value().copy_from_host(h_base_f32_full.data(), T * out_dim * sizeof(float)).ok());
        REQUIRE(hook.apply_delta(stream, 0u, 32u, ProjectionKind::AttnQ,
                                 d_x.data(), d_out_f32.value().data(), true, T, in_dim, out_dim, 0u).ok());
        REQUIRE(stream.synchronize().ok());
        const auto eager = download_vec<float>(d_out_f32.value(), T * out_dim);

        auto d_graph_out = HipDeviceBuffer::allocate(T * out_dim * sizeof(float), dev_id);
        REQUIRE(d_graph_out.ok());
        REQUIRE(d_graph_out.value().copy_from_host(h_base_f32_full.data(), T * out_dim * sizeof(float)).ok());
        GraphCache gcache;
        const GraphKey gk{0x104Au, T, 32u};
        REQUIRE(gcache.execute_or_capture(gk, stream, [&](HipStream& s) {
            return hook.apply_delta(s, 0u, 32u, ProjectionKind::AttnQ,
                                    d_x.data(), d_graph_out.value().data(), true, T, in_dim, out_dim, 0u);
        }).ok());
        REQUIRE(stream.synchronize().ok());
        const auto graph_res = download_vec<float>(d_graph_out.value(), T * out_dim);
        CHECK(std::memcmp(eager.data(), graph_res.data(), eager.size() * sizeof(float)) == 0);
    }
}

// ===========================================================================
// 4. Full Live AttentionBlock & DenseFfnBlock with Active LoraHook
//    Proves GPU output == merged W_base*x + scale*(x*A^T)*B^T end-to-end!
// ===========================================================================
TEST_CASE("WP2.3 GPU: Live AttentionBlock & DenseFfnBlock with active LoraHook match merged base+LoRA weights") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    const auto& stream = stream_res.value();

    constexpr uint32_t T         = 4u;
    constexpr uint32_t H         = 256u;
    constexpr uint32_t ffn_dim   = 256u;
    constexpr uint32_t n_head_q  = 4u;
    constexpr uint32_t n_head_kv = 2u;
    constexpr uint32_t head_dim  = 64u;
    constexpr uint32_t q_dim     = n_head_q * head_dim;
    constexpr uint32_t kv_dim    = n_head_kv * head_dim;
    constexpr uint32_t rank      = 8u;
    constexpr float    alpha     = 16.0f;
    constexpr float    req_scale = 0.75f;
    const float        eff_scale = req_scale * (alpha / static_cast<float>(rank));

    uint32_t rng = 0xCAFEBABEu;
    auto gen_mat = [&](uint32_t rows, uint32_t cols, float s = 0.15f) {
        std::vector<float> m(static_cast<size_t>(rows) * cols);
        for (auto& v : m) v = rand_f32(rng, s);
        return m;
    };

    const auto w_q_base    = gen_mat(q_dim, H);
    const auto w_k_base    = gen_mat(kv_dim, H);
    const auto w_v_base    = gen_mat(kv_dim, H);
    const auto w_gate_base = gen_mat(q_dim, H);
    const auto w_o_base    = gen_mat(H, q_dim);

    const auto w_fgate_base = gen_mat(ffn_dim, H);
    const auto w_fup_base   = gen_mat(ffn_dim, H);
    const auto w_fdown_base = gen_mat(H, ffn_dim);

    // Build synthetic LoRA for AttnQ, AttnK, AttnV, AttnGate, AttnO, FfnGate, FfnUp, and FfnDown (C3!)
    GpuTestMemFs fs;
    SyntheticLoraSpec lspec{};
    lspec.alpha = alpha;
    lspec.seed  = 0x42424242ULL;
    lspec.pairs = {
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ,    H,       q_dim,   rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnK,    H,       kv_dim,  rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnV,    H,       kv_dim,  rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnGate, H,       q_dim,   rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnO,    q_dim,   H,       rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnGate,  H,       ffn_dim, rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnUp,    H,       ffn_dim, rank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnDown,  ffn_dim, H,       rank, GgufQuantType::F16, {}, {}},
    };
    REQUIRE(write_synthetic_lora_gguf("mem/block_lora.gguf", lspec, &fs).ok());

    LoraHook hook;
    REQUIRE(hook.registry().load_from_gguf("mem/block_lora.gguf", "blk", 1.0f, &fs).ok());
    const std::array<int, 1> dev_ids = {dev_id};
    REQUIRE(hook.init_gpu_ranks(dev_ids, 16u).ok());
    const std::array<ActiveLoraRef, 1> active = {ActiveLoraRef{"blk", req_scale}};
    REQUIRE(hook.set_active_adapters(active).ok());

    const auto* host_adp = hook.registry().find("blk");
    REQUIRE(host_adp != nullptr);

    auto merge_lora_into_weight = [&](const std::vector<float>& w_base, uint32_t out_d, uint32_t in_d, ProjectionKind pk) {
        const auto* pr = host_adp->find(0u, pk);
        REQUIRE(pr != nullptr);
        std::vector<float> merged = w_base;
        for (uint32_t row = 0u; row < out_d; ++row) {
            for (uint32_t col = 0u; col < in_d; ++col) {
                double delta = 0.0;
                for (uint32_t k = 0u; k < rank; ++k) {
                    const double b = static_cast<double>(f16_to_f32(pr->b_f16[row * rank + k]));
                    const double a = static_cast<double>(f16_to_f32(pr->a_f16[k * in_d + col]));
                    delta += b * a;
                }
                merged[row * in_d + col] += static_cast<float>(eff_scale * delta);
            }
        }
        return merged;
    };

    // Input activations x_norm [T, H] FP16
    std::vector<uint16_t> h_x(T * H);
    for (auto& v : h_x) v = f32_to_f16(rand_f32(rng, 0.7f));
    auto d_x = upload_vec(dev_id, h_x);

    // --- Part 4A: DenseFfnBlock live forward with LoraHook (FfnGate + FfnUp + FfnDown) vs merged weights ---
    //     Tests both T=1 (decode) and T=4 (prefill), plus HotLoopGuard (0 mid-loop hipMalloc)!
    {
        auto m_gate_base  = make_f16_weight(dev_id, ffn_dim, H, w_fgate_base);
        auto m_up_base    = make_f16_weight(dev_id, ffn_dim, H, w_fup_base);
        auto m_down_base  = make_f16_weight(dev_id, H, ffn_dim, w_fdown_base);
        auto m_gate_merge = make_f16_weight(dev_id, ffn_dim, H,
            merge_lora_into_weight(w_fgate_base, ffn_dim, H, ProjectionKind::FfnGate));
        auto m_up_merge   = make_f16_weight(dev_id, ffn_dim, H,
            merge_lora_into_weight(w_fup_base, ffn_dim, H, ProjectionKind::FfnUp));
        auto m_down_merge = make_f16_weight(dev_id, H, ffn_dim,
            merge_lora_into_weight(w_fdown_base, H, ffn_dim, ProjectionKind::FfnDown));

        DenseFfnConfig fcfg{};
        fcfg.layer_idx      = 0u;
        fcfg.rank           = 0u;
        fcfg.hidden_size    = H;
        fcfg.ffn_local_size = ffn_dim;
        fcfg.ffn_row_offset = 0u;

        DenseFfnBlock blk_base(fcfg, DenseFfnWeights{m_gate_base.tensor, m_up_base.tensor, m_down_base.tensor});
        DenseFfnBlock blk_merge(fcfg, DenseFfnWeights{m_gate_merge.tensor, m_up_merge.tensor, m_down_merge.tensor});
        REQUIRE(blk_base.validate().ok());
        REQUIRE(blk_merge.validate().ok());

        const size_t scratch_b = std::max<size_t>(blk_base.required_gemm_scratch_bytes(T), 64u);
        auto d_scratch = HipDeviceBuffer::allocate(scratch_b, dev_id);
        auto d_hidden  = HipDeviceBuffer::allocate(T * ffn_dim * sizeof(uint16_t), dev_id);
        auto d_out_l   = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        auto d_out_m   = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        auto d_out_b   = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        REQUIRE(d_scratch.ok());
        REQUIRE(d_hidden.ok());
        REQUIRE(d_out_l.ok());
        REQUIRE(d_out_m.ok());
        REQUIRE(d_out_b.ok());

        for (uint32_t cur_T : std::array<uint32_t, 2>{1u, T}) {
            {
                HotLoopGuard guard;
                REQUIRE(blk_base.forward_local(
                    stream, d_x.data(), d_hidden.value().data(), static_cast<float*>(d_out_l.value().data()),
                    cur_T, d_scratch.value().data(), scratch_b, &hook).ok());
                REQUIRE(stream.synchronize().ok());
                CHECK(guard.violation_count() == 0u);
            }
            REQUIRE(blk_merge.forward_local(
                stream, d_x.data(), d_hidden.value().data(), static_cast<float*>(d_out_m.value().data()),
                cur_T, d_scratch.value().data(), scratch_b, nullptr).ok());
            REQUIRE(blk_base.forward_local(
                stream, d_x.data(), d_hidden.value().data(), static_cast<float*>(d_out_b.value().data()),
                cur_T, d_scratch.value().data(), scratch_b, nullptr).ok());
            REQUIRE(stream.synchronize().ok());

            const auto h_lora  = download_vec<float>(d_out_l.value(), cur_T * H);
            const auto h_merge = download_vec<float>(d_out_m.value(), cur_T * H);
            const auto h_base  = download_vec<float>(d_out_b.value(), cur_T * H);
            const float diff   = max_abs_diff_f32(h_lora, h_merge);
            const float shift  = max_abs_diff_f32(h_lora, h_base);
            CHECK_MESSAGE(shift > 0.02f, "DenseFfnBlock FfnGate/Up/Down LoRA must alter output at T=" << cur_T);
            CHECK_MESSAGE(diff <= 3e-3f, "DenseFfnBlock LoRA vs merged T=" << cur_T << " max_abs_err=" << diff);
            CHECK(cosine_similarity(h_lora, h_merge) >= 0.9999);
        }
    }

    // --- Part 4B: AttentionBlock live forward with LoraHook (AttnQ/K/V/Gate/O) vs merged weights ---
    {
        auto m_q_b  = make_f16_weight(dev_id, q_dim, H, w_q_base);
        auto m_k_b  = make_f16_weight(dev_id, kv_dim, H, w_k_base);
        auto m_v_b  = make_f16_weight(dev_id, kv_dim, H, w_v_base);
        auto m_g_b  = make_f16_weight(dev_id, q_dim, H, w_gate_base);
        auto m_o_b  = make_f16_weight(dev_id, H, q_dim, w_o_base);

        auto m_q_m  = make_f16_weight(dev_id, q_dim, H, merge_lora_into_weight(w_q_base, q_dim, H, ProjectionKind::AttnQ));
        auto m_k_m  = make_f16_weight(dev_id, kv_dim, H, merge_lora_into_weight(w_k_base, kv_dim, H, ProjectionKind::AttnK));
        auto m_v_m  = make_f16_weight(dev_id, kv_dim, H, merge_lora_into_weight(w_v_base, kv_dim, H, ProjectionKind::AttnV));
        auto m_g_m  = make_f16_weight(dev_id, q_dim, H, merge_lora_into_weight(w_gate_base, q_dim, H, ProjectionKind::AttnGate));
        auto m_o_m  = make_f16_weight(dev_id, H, q_dim, merge_lora_into_weight(w_o_base, H, q_dim, ProjectionKind::AttnO));

        AttentionBlockConfig acfg{};
        acfg.layer_idx        = 0u;
        acfg.rank             = 0u;
        acfg.hidden_size      = H;
        acfg.n_head_q_local   = n_head_q;
        acfg.n_head_kv_local  = n_head_kv;
        acfg.gqa_ratio_global = n_head_q / n_head_kv;
        acfg.head_dim         = head_dim;
        acfg.rope_dim         = head_dim;
        acfg.k_dtype          = KvDtype::F16;
        acfg.v_dtype          = KvDtype::F16;
        acfg.causal           = true;

        AttentionBlockWeights aw_base{};
        aw_base.W_q      = m_q_b.tensor;
        aw_base.W_k      = m_k_b.tensor;
        aw_base.W_v      = m_v_b.tensor;
        aw_base.W_gate   = m_g_b.tensor;
        aw_base.W_o      = m_o_b.tensor;
        aw_base.has_gate = true;

        AttentionBlockWeights aw_merge{};
        aw_merge.W_q      = m_q_m.tensor;
        aw_merge.W_k      = m_k_m.tensor;
        aw_merge.W_v      = m_v_m.tensor;
        aw_merge.W_gate   = m_g_m.tensor;
        aw_merge.W_o      = m_o_m.tensor;
        aw_merge.has_gate = true;

        AttentionBlock ablk_base(acfg, aw_base);
        AttentionBlock ablk_merge(acfg, aw_merge);
        REQUIRE(ablk_base.validate().ok());
        REQUIRE(ablk_merge.validate().ok());

        const size_t gemm_b = std::max<size_t>(ablk_base.required_gemm_scratch_bytes(T), 64u);
        const size_t fa2_b  = std::max<size_t>(ablk_base.required_fa2_scratch_bytes(T, 16u), 64u);
        const size_t kv_b   = kv_block_bytes(KvDtype::F16, n_head_kv, head_dim) * 2u;

        auto d_q_s     = HipDeviceBuffer::allocate(T * q_dim * sizeof(uint16_t), dev_id);
        auto d_k_s     = HipDeviceBuffer::allocate(T * kv_dim * sizeof(uint16_t), dev_id);
        auto d_v_s     = HipDeviceBuffer::allocate(T * kv_dim * sizeof(uint16_t), dev_id);
        auto d_g_s     = HipDeviceBuffer::allocate(T * q_dim * sizeof(uint16_t), dev_id);
        auto d_ao_s    = HipDeviceBuffer::allocate(T * q_dim * sizeof(uint16_t), dev_id);
        auto d_gemm_s  = HipDeviceBuffer::allocate(gemm_b, dev_id);
        auto d_fa2_s   = HipDeviceBuffer::allocate(fa2_b, dev_id);
        auto d_k_pool1 = HipDeviceBuffer::allocate(kv_b, dev_id);
        auto d_v_pool1 = HipDeviceBuffer::allocate(kv_b, dev_id);
        auto d_k_pool2 = HipDeviceBuffer::allocate(kv_b, dev_id);
        auto d_v_pool2 = HipDeviceBuffer::allocate(kv_b, dev_id);
        auto d_out_l   = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        auto d_out_m   = HipDeviceBuffer::allocate(T * H * sizeof(float), dev_id);
        REQUIRE(d_q_s.ok()); REQUIRE(d_k_s.ok()); REQUIRE(d_v_s.ok()); REQUIRE(d_g_s.ok());
        REQUIRE(d_ao_s.ok()); REQUIRE(d_gemm_s.ok()); REQUIRE(d_fa2_s.ok());
        REQUIRE(d_k_pool1.ok()); REQUIRE(d_v_pool1.ok()); REQUIRE(d_k_pool2.ok()); REQUIRE(d_v_pool2.ok());
        REQUIRE(d_out_l.ok()); REQUIRE(d_out_m.ok());

        const std::vector<int32_t> h_bt    = {0, 1};
        const std::vector<int32_t> h_slots = {0, 1, 2, 3};
        const std::vector<int32_t> h_pos   = {0, 1, 2, 3};
        auto d_bt    = upload_vec(dev_id, h_bt);
        auto d_slots = upload_vec(dev_id, h_slots);
        auto d_pos   = upload_vec(dev_id, h_pos);

        AttentionScratchBuffers sc{};
        sc.q_f16        = d_q_s.value().data();
        sc.k_f16        = d_k_s.value().data();
        sc.v_f16        = d_v_s.value().data();
        sc.gate_f16     = d_g_s.value().data();
        sc.attn_out_f16 = d_ao_s.value().data();
        sc.gemm_scratch = d_gemm_s.value().data();
        sc.gemm_bytes   = gemm_b;
        sc.fa2_scratch  = d_fa2_s.value().data();
        sc.fa2_bytes    = fa2_b;

        AttentionForwardInputs in_lora{};
        in_lora.x_norm_f16      = d_x.data();
        in_lora.out_partial_f32 = static_cast<float*>(d_out_l.value().data());
        in_lora.k_pool_dev      = d_k_pool1.value().data();
        in_lora.v_pool_dev      = d_v_pool1.value().data();
        in_lora.block_table_dev = static_cast<const int32_t*>(d_bt.data());
        in_lora.write_slots_dev = static_cast<const int32_t*>(d_slots.data());
        in_lora.positions_dev   = static_cast<const int32_t*>(d_pos.data());
        in_lora.T               = T;
        in_lora.n_kv            = T;
        in_lora.pos_base        = 0u;
        in_lora.max_n_kv_hint   = 16u;
        in_lora.lora_hook       = &hook;

        AttentionForwardInputs in_merge = in_lora;
        in_merge.out_partial_f32 = static_cast<float*>(d_out_m.value().data());
        in_merge.k_pool_dev      = d_k_pool2.value().data();
        in_merge.v_pool_dev      = d_v_pool2.value().data();
        in_merge.lora_hook       = nullptr;

        REQUIRE(ablk_base.forward_local(stream, in_lora, sc).ok());
        REQUIRE(ablk_merge.forward_local(stream, in_merge, sc).ok());
        REQUIRE(stream.synchronize().ok());

        const auto h_lora  = download_vec<float>(d_out_l.value(), T * H);
        const auto h_merge = download_vec<float>(d_out_m.value(), T * H);
        const float diff = max_abs_diff_f32(h_lora, h_merge);
        CHECK_MESSAGE(diff <= 3e-3f, "AttentionBlock LoRA vs merged max_abs_err=" << diff);
        CHECK(cosine_similarity(h_lora, h_merge) >= 0.9999);
    }
}

// ===========================================================================
// 5. WP 2.3B GPU: TokenEmbd LoRA (k_lora_embed_add_f32) Exhaustive Rank/T,
//    Multi-Adapter Composition, Out-of-Range Token Safety, Zero/Empty No-Op,
//    HotLoopGuard & HIP Graph Bit-Exact Replay
// ===========================================================================
TEST_CASE("WP2.3B GPU: LoraHook::apply_embedding_delta (TokenEmbd) parity, multi-adapter, bounds & Graph") {
    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    auto& stream = stream_res.value();

    GpuTestMemFs fs;
    constexpr uint32_t vocab_size  = 1024u;
    constexpr uint32_t hidden_size = 384u;
    const std::array<uint32_t, 5> ranks  = {1u, 4u, 16u, 64u, 128u};
    const std::array<uint32_t, 4> t_vals = {1u, 8u, 32u, 128u};

    LoraHook hook;
    for (uint32_t r : ranks) {
        SyntheticLoraSpec s1{};
        s1.alpha = static_cast<float>(r * 2u);
        s1.seed  = 0xE100ULL + r;
        s1.pairs = {
            SyntheticLoraPairSpec{0u, ProjectionKind::TokenEmbd, vocab_size, hidden_size, r, GgufQuantType::F16, {}, {}},
        };
        const std::filesystem::path p1 = "mem/emb_lora1_r" + std::to_string(r) + ".gguf";
        REQUIRE(write_synthetic_lora_gguf(p1, s1, &fs).ok());
        REQUIRE(hook.registry().load_from_gguf(p1, "e1_r" + std::to_string(r), 1.0f, &fs).ok());

        SyntheticLoraSpec s2{};
        s2.alpha = static_cast<float>(r);
        s2.seed  = 0xE900ULL + r;
        s2.pairs = {
            SyntheticLoraPairSpec{0u, ProjectionKind::TokenEmbd, vocab_size, hidden_size, r, GgufQuantType::BF16, {}, {}},
        };
        const std::filesystem::path p2 = "mem/emb_lora2_r" + std::to_string(r) + ".gguf";
        REQUIRE(write_synthetic_lora_gguf(p2, s2, &fs).ok());
        REQUIRE(hook.registry().load_from_gguf(p2, "e2_r" + std::to_string(r), 0.5f, &fs).ok());
    }

    const std::array<int, 1> dev_ids = {dev_id};
    REQUIRE(hook.init_gpu_ranks(dev_ids, 128u).ok());

    uint32_t rng = 0xCAFE5511u;
    std::vector<int32_t> h_toks_full(128u);
    for (uint32_t i = 0u; i < 128u; ++i) {
        h_toks_full[i] = static_cast<int32_t>(next_rng(rng) % vocab_size);
    }
    // Include negative and >= vocab_size sentinel IDs to verify safe bounds guard
    h_toks_full[0] = -1;
    h_toks_full[3] = static_cast<int32_t>(vocab_size + 7u);

    std::vector<float> h_res_base(128u * hidden_size);
    for (float& v : h_res_base) {
        v = rand_f32(rng, 0.5f);
    }
    auto d_toks  = upload_vec(dev_id, h_toks_full);
    auto d_res   = HipDeviceBuffer::allocate(128u * hidden_size * sizeof(float), dev_id);
    auto d_graph = HipDeviceBuffer::allocate(128u * hidden_size * sizeof(float), dev_id);
    REQUIRE(d_res.ok());
    REQUIRE(d_graph.ok());

    // 5a. Empty & zero-scale no-op leaves residual untouched
    {
        REQUIRE(d_res.value().copy_from_host(h_res_base.data(), 16u * hidden_size * sizeof(float)).ok());
        hook.clear_active_adapters();
        REQUIRE(hook.apply_embedding_delta(
            stream, static_cast<const int32_t*>(d_toks.data()), 16u,
            static_cast<float*>(d_res.value().data()), hidden_size, vocab_size).ok());
        const std::array<ActiveLoraRef, 1> zero_ref = {ActiveLoraRef{"e1_r16", 0.0f}};
        REQUIRE(hook.set_active_adapters(zero_ref).ok());
        REQUIRE(hook.apply_embedding_delta(
            stream, static_cast<const int32_t*>(d_toks.data()), 16u,
            static_cast<float*>(d_res.value().data()), hidden_size, vocab_size).ok());
        REQUIRE(stream.synchronize().ok());
        const auto got = download_vec<float>(d_res.value(), 16u * hidden_size);
        CHECK(std::memcmp(got.data(), h_res_base.data(), got.size() * sizeof(float)) == 0);
    }

    // 5b. Multi-adapter GPU vs FP64 CPU reference parity across ranks & T + HotLoopGuard
    for (uint32_t r : ranks) {
        const std::array<ActiveLoraRef, 2> active = {
            ActiveLoraRef{"e1_r" + std::to_string(r), 0.8f},
            ActiveLoraRef{"e2_r" + std::to_string(r), 0.35f},
        };
        REQUIRE(hook.set_active_adapters(active).ok());

        for (uint32_t T : t_vals) {
            std::vector<float> ref(h_res_base.begin(), h_res_base.begin() + static_cast<std::ptrdiff_t>(T * hidden_size));
            REQUIRE(lora_embedding_reference_cpu(
                hook.registry(), active,
                std::span<const int32_t>(h_toks_full.data(), T),
                ref, hidden_size, vocab_size).ok());

            REQUIRE(d_res.value().copy_from_host(h_res_base.data(), static_cast<size_t>(T) * hidden_size * sizeof(float)).ok());
            {
                HotLoopGuard guard;
                REQUIRE(hook.apply_embedding_delta(
                    stream, static_cast<const int32_t*>(d_toks.data()), T,
                    static_cast<float*>(d_res.value().data()), hidden_size, vocab_size).ok());
                REQUIRE(stream.synchronize().ok());
                CHECK(guard.violation_count() == 0u);
            }
            const auto got = download_vec<float>(d_res.value(), static_cast<size_t>(T) * hidden_size);
            const float diff = max_abs_diff_f32(ref, got);
            CHECK_MESSAGE(diff <= 2e-3f, "TokenEmbd GPU vs CPU r=" << r << " T=" << T << " max_abs_err=" << diff);
            // Out-of-range token row 0 (-1) must remain bit-identical to base residual
            CHECK(std::memcmp(got.data(), h_res_base.data(), hidden_size * sizeof(float)) == 0);
        }
    }

    // 5c. Static HIP Graph capture & replay bit-exact equivalence
    {
        const std::array<ActiveLoraRef, 2> active = {
            ActiveLoraRef{"e1_r16", 0.9f},
            ActiveLoraRef{"e2_r16", 0.6f},
        };
        REQUIRE(hook.set_active_adapters(active).ok());
        constexpr uint32_t T = 32u;
        REQUIRE(d_res.value().copy_from_host(h_res_base.data(), T * hidden_size * sizeof(float)).ok());
        REQUIRE(hook.apply_embedding_delta(
            stream, static_cast<const int32_t*>(d_toks.data()), T,
            static_cast<float*>(d_res.value().data()), hidden_size, vocab_size).ok());
        REQUIRE(stream.synchronize().ok());
        const auto h_eager = download_vec<float>(d_res.value(), T * hidden_size);

        GraphCache gcache;
        const GraphKey gkey{0xE1B0u, T, 16u};
        REQUIRE(d_graph.value().copy_from_host(h_res_base.data(), T * hidden_size * sizeof(float)).ok());
        REQUIRE(gcache.execute_or_capture(gkey, stream, [&](HipStream& s) {
            return hook.apply_embedding_delta(
                s, static_cast<const int32_t*>(d_toks.data()), T,
                static_cast<float*>(d_graph.value().data()), hidden_size, vocab_size);
        }).ok());
        REQUIRE(stream.synchronize().ok());
        REQUIRE(d_graph.value().copy_from_host(h_res_base.data(), T * hidden_size * sizeof(float)).ok());
        REQUIRE(gcache.execute_or_capture(gkey, stream, [&](HipStream& s) {
            return hook.apply_embedding_delta(
                s, static_cast<const int32_t*>(d_toks.data()), T,
                static_cast<float*>(d_graph.value().data()), hidden_size, vocab_size);
        }).ok());
        CHECK(gcache.stats().hits == 1u);
        REQUIRE(stream.synchronize().ok());
        const auto h_graph = download_vec<float>(d_graph.value(), T * hidden_size);
        CHECK_MESSAGE(
            std::memcmp(h_eager.data(), h_graph.data(), h_eager.size() * sizeof(float)) == 0,
            "max_abs_diff=" << max_abs_diff_f32(h_eager, h_graph));
    }
}

// ===========================================================================
// 6. M2 Audit C1 + C3 GPU: TP=2 Virtual-Rank Sharded LoRA Equivalence
//    (All Sharded Projection Kinds incl. 5-Span Gathered SsmIn, Row-Parallel
//     AttnO/SsmOut/FfnDown/MoeDown, Contiguous Col-Parallel, & TP=2 DenseFfnBlock)
// ===========================================================================
TEST_CASE("M2 Audit C1+C3 GPU: TP=2 virtual-rank LoRA matches TP=1 across all projection kinds & DenseFfnBlock") {
    using namespace valinor::engine::models;

    const int dev_id = pick_gpu_device();
    auto stream_res = HipStream::create(dev_id);
    REQUIRE(stream_res.ok());
    auto& stream = stream_res.value();

    constexpr uint32_t kT         = 8u;
    constexpr uint32_t kH         = 256u;
    constexpr uint32_t kHeadDim   = 64u;
    constexpr uint32_t kNHeadQ    = 4u;  // q_dim = 256
    constexpr uint32_t kNHeadKv   = 2u;  // kv_dim = 128
    constexpr uint32_t kQDim      = kNHeadQ * kHeadDim;
    constexpr uint32_t kKvDim     = kNHeadKv * kHeadDim;
    constexpr uint32_t kFfn       = 512u;
    constexpr uint32_t kSharedFfn = 256u;
    constexpr uint32_t kVocab     = 512u;
    constexpr uint32_t kRank      = 16u;
    constexpr float    kAlpha     = 32.0f;
    constexpr float    kScale     = 0.75f;

    Mamba2Config mcfg{};
    mcfg.d_model  = kH;
    mcfg.n_heads  = 8u;
    mcfg.head_dim = 32u; // d_inner = 256
    mcfg.n_groups = 2u;
    mcfg.d_state  = 64u; // bc = 128
    mcfg.d_conv   = 4u;
    const uint32_t kDInner  = mcfg.d_inner();
    const uint32_t kProjDim = mcfg.proj_dim();

    auto mshards_res = compute_mamba2_tp_shards(mcfg, 2u);
    REQUIRE(mshards_res.ok());
    const auto& mshards = mshards_res.value();
    auto spans0_res = compute_mamba2_ssm_in_row_spans(mcfg, mshards[0]);
    auto spans1_res = compute_mamba2_ssm_in_row_spans(mcfg, mshards[1]);
    REQUIRE(spans0_res.ok());
    REQUIRE(spans1_res.ok());

    const std::array<DenseRankShardGeometry, 2> dense_geom = {{
        DenseRankShardGeometry{dev_id, RankKvHeadAssignment{0u, 0u, 2u, 0u, 1u, 1u, false}, ShardRange{0u, 256u}, ShardRange{0u, 256u}},
        DenseRankShardGeometry{dev_id, RankKvHeadAssignment{1u, 2u, 2u, 1u, 1u, 1u, false}, ShardRange{256u, 512u}, ShardRange{256u, 512u}},
    }};
    const LoraTpShardPlan dense_plan = build_dense_lora_tp_shard_plan(dense_geom, kHeadDim);

    const std::array<NemotronRankShardGeometry, 2> nemo_geom = {{
        NemotronRankShardGeometry{
            dev_id, RankKvHeadAssignment{0u, 0u, 2u, 0u, 1u, 1u, false}, mshards[0], ShardRange{0u, 256u},
            {NemotronSharedFfnLayerShard{1u, 0u, 128u}}},
        NemotronRankShardGeometry{
            dev_id, RankKvHeadAssignment{1u, 2u, 2u, 1u, 1u, 1u, false}, mshards[1], ShardRange{256u, 512u},
            {NemotronSharedFfnLayerShard{1u, 128u, 128u}}},
    }};
    const LoraTpShardPlan nemo_plan = build_nemotron_h_moe_lora_tp_shard_plan(nemo_geom, kHeadDim, &mcfg);

    // Combine dense + nemotron shard defaults into one unified test plan covering all 14 projection kinds
    LoraTpShardPlan full_plan = nemo_plan;
    for (uint32_t r = 0u; r < 2u; ++r) {
        full_plan.ranks[r].set_default(ProjectionKind::AttnGate, *dense_plan.ranks[r].find(0u, ProjectionKind::AttnGate));
        full_plan.ranks[r].set_default(ProjectionKind::FfnGate,  *dense_plan.ranks[r].find(0u, ProjectionKind::FfnGate));
        full_plan.ranks[r].set_default(ProjectionKind::FfnUp,    *dense_plan.ranks[r].find(0u, ProjectionKind::FfnUp));
        full_plan.ranks[r].set_default(ProjectionKind::FfnDown,  *dense_plan.ranks[r].find(0u, ProjectionKind::FfnDown));
    }

    GpuTestMemFs fs;
    SyntheticLoraSpec lspec{};
    lspec.architecture = "nemotron_h_moe";
    lspec.alpha        = kAlpha;
    lspec.seed         = 0x79207920ULL;
    lspec.pairs        = {
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ,    kH,         kQDim,      kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnK,    kH,         kKvDim,     kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnV,    kH,         kKvDim,     kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnGate, kH,         kQDim,      kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnO,    kQDim,      kH,         kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnGate,  kH,         kFfn,       kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnUp,    kH,         kFfn,       kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnDown,  kFfn,       kH,         kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::SsmIn,    kH,         kProjDim,   kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::SsmOut,   kDInner,    kH,         kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{1u, ProjectionKind::MoeUp,    kH,         kSharedFfn, kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{1u, ProjectionKind::MoeDown,  kSharedFfn, kH,         kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::LmHead,   kH,         kVocab,     kRank, GgufQuantType::F16, {}, {}},
    };
    REQUIRE(write_synthetic_lora_gguf("mem/tp2_gpu_lora.gguf", lspec, &fs).ok());

    LoraHook hook_tp1;
    LoraHook hook_tp2;
    REQUIRE(hook_tp1.registry().load_from_gguf("mem/tp2_gpu_lora.gguf", "tp", 1.0f, &fs).ok());
    REQUIRE(hook_tp2.registry().load_from_gguf("mem/tp2_gpu_lora.gguf", "tp", 1.0f, &fs).ok());

    const std::array<int, 1> dev1 = {dev_id};
    const std::array<int, 2> dev2 = {dev_id, dev_id};
    REQUIRE(hook_tp1.init_gpu_ranks(dev1, 32u).ok());
    // Refuses TP=2 without shard plan
    CHECK(hook_tp2.init_gpu_ranks(dev2, 32u, 0u, nullptr).code == ErrorCode::InvalidArgument);
    // Succeeds with shard plan
    REQUIRE(hook_tp2.init_gpu_ranks(dev2, 32u, 0u, &full_plan).ok());

    const std::array<ActiveLoraRef, 1> active = {ActiveLoraRef{"tp", kScale}};
    REQUIRE(hook_tp1.set_active_adapters(active).ok());
    REQUIRE(hook_tp2.set_active_adapters(active).ok());

    uint32_t rng = 0x55443322u;
    auto gen_f16 = [&](uint32_t n) {
        std::vector<uint16_t> v(n);
        for (auto& e : v) e = f32_to_f16(rand_f32(rng, 0.7f));
        return v;
    };
    auto slice_cols_f16 = [](const std::vector<uint16_t>& x, uint32_t T, uint32_t full_in, uint32_t c0, uint32_t cnt) {
        std::vector<uint16_t> out(static_cast<size_t>(T) * cnt);
        for (uint32_t t = 0u; t < T; ++t) {
            std::memcpy(out.data() + static_cast<size_t>(t) * cnt,
                        x.data() + static_cast<size_t>(t) * full_in + c0,
                        static_cast<size_t>(cnt) * sizeof(uint16_t));
        }
        return out;
    };

    // 6a. Row-parallel GPU TP=2 vs TP=1: AttnO, FfnDown, SsmOut, MoeDown
    auto verify_row_parallel_gpu = [&](uint32_t layer, ProjectionKind pk, uint32_t full_in, uint32_t half_in) {
        const auto h_x  = gen_f16(kT * full_in);
        const auto h_x0 = slice_cols_f16(h_x, kT, full_in, 0u, half_in);
        const auto h_x1 = slice_cols_f16(h_x, kT, full_in, half_in, full_in - half_in);

        auto d_x  = upload_vec(dev_id, h_x);
        auto d_x0 = upload_vec(dev_id, h_x0);
        auto d_x1 = upload_vec(dev_id, h_x1);

        const std::vector<float> zeros(kT * kH, 0.0f);
        auto d_y1 = upload_vec(dev_id, zeros);
        auto d_p0 = upload_vec(dev_id, zeros);
        auto d_p1 = upload_vec(dev_id, zeros);

        {
            HotLoopGuard guard;
            REQUIRE(hook_tp1.apply_delta(stream, 0u, layer, pk, d_x.data(), d_y1.data(), true, kT, full_in, kH, 0u).ok());
            REQUIRE(hook_tp2.apply_delta(stream, 0u, layer, pk, d_x0.data(), d_p0.data(), true, kT, half_in, kH, 0u).ok());
            REQUIRE(hook_tp2.apply_delta(stream, 1u, layer, pk, d_x1.data(), d_p1.data(), true, kT, full_in - half_in, kH, 0u).ok());
            REQUIRE(stream.synchronize().ok());
            CHECK(guard.violation_count() == 0u);
        }

        const auto h_y1 = download_vec<float>(d_y1, kT * kH);
        const auto h_p0 = download_vec<float>(d_p0, kT * kH);
        const auto h_p1 = download_vec<float>(d_p1, kT * kH);
        std::vector<float> h_tp2(kT * kH);
        for (size_t i = 0u; i < h_tp2.size(); ++i) h_tp2[i] = h_p0[i] + h_p1[i];
        const float err = max_abs_diff_f32(h_y1, h_tp2);
        CHECK_MESSAGE(err <= 1e-3f, "GPU row-parallel TP=2 vs TP=1 " << projection_kind_name(pk) << " err=" << err);
    };

    verify_row_parallel_gpu(0u, ProjectionKind::AttnO,   kQDim,      kQDim / 2u);
    verify_row_parallel_gpu(0u, ProjectionKind::FfnDown, kFfn,       kFfn / 2u);
    verify_row_parallel_gpu(0u, ProjectionKind::SsmOut,  kDInner,    kDInner / 2u);
    verify_row_parallel_gpu(1u, ProjectionKind::MoeDown, kSharedFfn, kSharedFfn / 2u);

    // 6b. Gathered 5-span SsmIn GPU TP=2 vs TP=1 + HIP Graph bit-identity
    {
        const auto h_x = gen_f16(kT * kH);
        auto d_x = upload_vec(dev_id, h_x);

        const std::vector<float> z_full(kT * kProjDim, 0.0f);
        const std::vector<float> z_r0(kT * mshards[0].proj_dim_local, 0.0f);
        const std::vector<float> z_r1(kT * mshards[1].proj_dim_local, 0.0f);
        auto d_y1   = upload_vec(dev_id, z_full);
        auto d_y2_0 = upload_vec(dev_id, z_r0);
        auto d_y2_1 = upload_vec(dev_id, z_r1);

        {
            HotLoopGuard guard;
            REQUIRE(hook_tp1.apply_delta(stream, 0u, 0u, ProjectionKind::SsmIn, d_x.data(), d_y1.data(), true, kT, kH, kProjDim, 0u).ok());
            REQUIRE(hook_tp2.apply_delta(stream, 0u, 0u, ProjectionKind::SsmIn, d_x.data(), d_y2_0.data(), true, kT, kH, mshards[0].proj_dim_local, 0u).ok());
            REQUIRE(hook_tp2.apply_delta(stream, 1u, 0u, ProjectionKind::SsmIn, d_x.data(), d_y2_1.data(), true, kT, kH, mshards[1].proj_dim_local, 0u).ok());
            REQUIRE(stream.synchronize().ok());
            CHECK(guard.violation_count() == 0u);
        }

        const auto h_y1   = download_vec<float>(d_y1, kT * kProjDim);
        const auto h_y2_0 = download_vec<float>(d_y2_0, kT * mshards[0].proj_dim_local);
        const auto h_y2_1 = download_vec<float>(d_y2_1, kT * mshards[1].proj_dim_local);

        std::vector<float> h_scat(kT * kProjDim, -999.0f);
        auto scatter = [&](const std::vector<float>& yr, uint32_t ldim, const std::vector<LoraIndexSpan>& spans) {
            for (uint32_t t = 0u; t < kT; ++t) {
                uint32_t off = 0u;
                for (const auto& sp : spans) {
                    for (uint32_t k = 0u; k < sp.count; ++k) {
                        h_scat[t * kProjDim + sp.start + k] = yr[t * ldim + off + k];
                    }
                    off += sp.count;
                }
            }
        };
        scatter(h_y2_0, mshards[0].proj_dim_local, spans0_res.value());
        scatter(h_y2_1, mshards[1].proj_dim_local, spans1_res.value());
        const float err = max_abs_diff_f32(h_y1, h_scat);
        CHECK_MESSAGE(err <= 1e-3f, "GPU gathered SsmIn TP=2 vs TP=1 err=" << err);

        // HIP Graph replay bit-identity for TP=2 SsmIn rank 0
        auto d_graph = upload_vec(dev_id, z_r0);
        GraphCache gc;
        const GraphKey gk{0xC155u, kT, 0u};
        REQUIRE(gc.execute_or_capture(gk, stream, [&](HipStream& s) {
            return hook_tp2.apply_delta(s, 0u, 0u, ProjectionKind::SsmIn, d_x.data(), d_graph.data(), true, kT, kH, mshards[0].proj_dim_local, 0u);
        }).ok());
        REQUIRE(stream.synchronize().ok());
        const auto h_g = download_vec<float>(d_graph, kT * mshards[0].proj_dim_local);
        CHECK(std::memcmp(h_y2_0.data(), h_g.data(), h_y2_0.size() * sizeof(float)) == 0);
    }

    // 6c. Contiguous col-parallel GPU TP=2 vs TP=1: AttnQ/K/V/Gate, FfnGate/Up, MoeUp, LmHead
    auto verify_col_parallel_gpu = [&](uint32_t layer, ProjectionKind pk, uint32_t full_out, uint32_t half_out) {
        const auto h_x = gen_f16(kT * kH);
        auto d_x = upload_vec(dev_id, h_x);
        const std::vector<float> z_full(kT * full_out, 0.0f);
        const std::vector<float> z_half(kT * half_out, 0.0f);
        auto d_y1   = upload_vec(dev_id, z_full);
        auto d_y2_0 = upload_vec(dev_id, z_half);
        auto d_y2_1 = upload_vec(dev_id, z_half);

        REQUIRE(hook_tp1.apply_delta(stream, 0u, layer, pk, d_x.data(), d_y1.data(), true, kT, kH, full_out, 0u).ok());
        REQUIRE(hook_tp2.apply_delta(stream, 0u, layer, pk, d_x.data(), d_y2_0.data(), true, kT, kH, half_out, 0u).ok());
        REQUIRE(hook_tp2.apply_delta(stream, 1u, layer, pk, d_x.data(), d_y2_1.data(), true, kT, kH, half_out, half_out).ok());
        REQUIRE(stream.synchronize().ok());

        const auto h_y1   = download_vec<float>(d_y1, kT * full_out);
        const auto h_y2_0 = download_vec<float>(d_y2_0, kT * half_out);
        const auto h_y2_1 = download_vec<float>(d_y2_1, kT * half_out);
        std::vector<float> h_cat(kT * full_out);
        for (uint32_t t = 0u; t < kT; ++t) {
            std::memcpy(h_cat.data() + t * full_out, h_y2_0.data() + t * half_out, half_out * sizeof(float));
            std::memcpy(h_cat.data() + t * full_out + half_out, h_y2_1.data() + t * half_out, half_out * sizeof(float));
        }
        const float err = max_abs_diff_f32(h_y1, h_cat);
        CHECK_MESSAGE(err <= 1e-3f, "GPU col-parallel TP=2 vs TP=1 " << projection_kind_name(pk) << " err=" << err);
    };

    verify_col_parallel_gpu(0u, ProjectionKind::AttnQ,    kQDim,      kQDim / 2u);
    verify_col_parallel_gpu(0u, ProjectionKind::AttnK,    kKvDim,     kKvDim / 2u);
    verify_col_parallel_gpu(0u, ProjectionKind::AttnV,    kKvDim,     kKvDim / 2u);
    verify_col_parallel_gpu(0u, ProjectionKind::AttnGate, kQDim,      kQDim / 2u);
    verify_col_parallel_gpu(0u, ProjectionKind::FfnGate,  kFfn,       kFfn / 2u);
    verify_col_parallel_gpu(0u, ProjectionKind::FfnUp,    kFfn,       kFfn / 2u);
    verify_col_parallel_gpu(1u, ProjectionKind::MoeUp,    kSharedFfn, kSharedFfn / 2u);
    verify_col_parallel_gpu(0u, ProjectionKind::LmHead,   kVocab,     kVocab / 2u);

    // 6d. End-to-end TP=2 DenseFfnBlock with FfnGate + FfnUp + FfnDown LoRA vs TP=1 DenseFfnBlock!
    {
        auto gen_mat = [&](uint32_t rows, uint32_t cols) {
            std::vector<float> m(static_cast<size_t>(rows) * cols);
            for (auto& v : m) v = rand_f32(rng, 0.15f);
            return m;
        };
        const auto wg = gen_mat(kFfn, kH);
        const auto wu = gen_mat(kFfn, kH);
        const auto wd = gen_mat(kH, kFfn);

        auto slice_rows = [](const std::vector<float>& m, uint32_t r0, uint32_t cnt, uint32_t cols) {
            return std::vector<float>(m.begin() + static_cast<std::ptrdiff_t>(r0 * cols),
                                      m.begin() + static_cast<std::ptrdiff_t>((r0 + cnt) * cols));
        };
        auto slice_cols_f32 = [](const std::vector<float>& m, uint32_t rows, uint32_t full_c, uint32_t c0, uint32_t cnt) {
            std::vector<float> out(static_cast<size_t>(rows) * cnt);
            for (uint32_t r = 0u; r < rows; ++r) {
                std::memcpy(out.data() + static_cast<size_t>(r) * cnt,
                            m.data() + static_cast<size_t>(r) * full_c + c0,
                            static_cast<size_t>(cnt) * sizeof(float));
            }
            return out;
        };

        const uint32_t half_f = kFfn / 2u;
        auto mg_full = make_f16_weight(dev_id, kFfn, kH, wg);
        auto mu_full = make_f16_weight(dev_id, kFfn, kH, wu);
        auto md_full = make_f16_weight(dev_id, kH, kFfn, wd);

        auto mg_r0 = make_f16_weight(dev_id, half_f, kH, slice_rows(wg, 0u, half_f, kH));
        auto mu_r0 = make_f16_weight(dev_id, half_f, kH, slice_rows(wu, 0u, half_f, kH));
        auto md_r0 = make_f16_weight(dev_id, kH, half_f, slice_cols_f32(wd, kH, kFfn, 0u, half_f));

        auto mg_r1 = make_f16_weight(dev_id, half_f, kH, slice_rows(wg, half_f, half_f, kH));
        auto mu_r1 = make_f16_weight(dev_id, half_f, kH, slice_rows(wu, half_f, half_f, kH));
        auto md_r1 = make_f16_weight(dev_id, kH, half_f, slice_cols_f32(wd, kH, kFfn, half_f, half_f));

        DenseFfnBlock b_tp1(DenseFfnConfig{0u, 0u, kH, kFfn, 0u}, DenseFfnWeights{mg_full.tensor, mu_full.tensor, md_full.tensor});
        DenseFfnBlock b_r0(DenseFfnConfig{0u, 0u, kH, half_f, 0u}, DenseFfnWeights{mg_r0.tensor, mu_r0.tensor, md_r0.tensor});
        DenseFfnBlock b_r1(DenseFfnConfig{0u, 1u, kH, half_f, half_f}, DenseFfnWeights{mg_r1.tensor, mu_r1.tensor, md_r1.tensor});
        REQUIRE(b_tp1.validate().ok());
        REQUIRE(b_r0.validate().ok());
        REQUIRE(b_r1.validate().ok());

        const auto h_x = gen_f16(kT * kH);
        auto d_x       = upload_vec(dev_id, h_x);
        const size_t sb = std::max<size_t>(b_tp1.required_gemm_scratch_bytes(kT), 256u);
        auto d_scr  = HipDeviceBuffer::allocate(sb, dev_id);
        auto d_hid  = HipDeviceBuffer::allocate(kT * kFfn * sizeof(uint16_t), dev_id);
        auto d_y1   = HipDeviceBuffer::allocate(kT * kH * sizeof(float), dev_id);
        auto d_p0   = HipDeviceBuffer::allocate(kT * kH * sizeof(float), dev_id);
        auto d_p1   = HipDeviceBuffer::allocate(kT * kH * sizeof(float), dev_id);
        REQUIRE(d_scr.ok()); REQUIRE(d_hid.ok()); REQUIRE(d_y1.ok()); REQUIRE(d_p0.ok()); REQUIRE(d_p1.ok());

        {
            HotLoopGuard guard;
            REQUIRE(b_tp1.forward_local(stream, d_x.data(), d_hid.value().data(), static_cast<float*>(d_y1.value().data()), kT, d_scr.value().data(), sb, &hook_tp1).ok());
            REQUIRE(b_r0.forward_local(stream, d_x.data(), d_hid.value().data(), static_cast<float*>(d_p0.value().data()), kT, d_scr.value().data(), sb, &hook_tp2).ok());
            REQUIRE(b_r1.forward_local(stream, d_x.data(), d_hid.value().data(), static_cast<float*>(d_p1.value().data()), kT, d_scr.value().data(), sb, &hook_tp2).ok());
            REQUIRE(stream.synchronize().ok());
            CHECK(guard.violation_count() == 0u);
        }

        const auto h_y1 = download_vec<float>(d_y1.value(), kT * kH);
        const auto h_p0 = download_vec<float>(d_p0.value(), kT * kH);
        const auto h_p1 = download_vec<float>(d_p1.value(), kT * kH);
        std::vector<float> h_tp2(kT * kH);
        for (size_t i = 0u; i < h_tp2.size(); ++i) h_tp2[i] = h_p0[i] + h_p1[i];
        const float err = max_abs_diff_f32(h_y1, h_tp2);
        CHECK_MESSAGE(err <= 2e-3f, "GPU TP=2 DenseFfnBlock (FfnGate+Up+Down LoRA) vs TP=1 err=" << err);
        CHECK(cosine_similarity(h_y1, h_tp2) >= 0.9999);
    }
}

// ===========================================================================
// 7. M2 Audit C5: End-to-End Runner GPU Tests for --elastic-kv
//    (Toy MuseGlimmerRunner + Toy NemotronHMoeRunner with live downquant,
//     mixed near/far attention, Graph==NoGraph parity, & HotLoopGuard == 0)
// ===========================================================================
namespace {

class ToyC5BinWriter {
public:
    template <typename T>
    void write_le(T v) {
        const size_t pos = buf_.size();
        buf_.resize(pos + sizeof(T));
        std::memcpy(buf_.data() + pos, &v, sizeof(T));
    }
    void write_string(std::string_view s) {
        write_le<uint64_t>(s.size());
        buf_.insert(buf_.end(), s.begin(), s.end());
    }
    void write_kv_string(std::string_view k, std::string_view v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::String));
        write_string(v);
        ++kv_count_;
    }
    void write_kv_u32(std::string_view k, uint32_t v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::Uint32));
        write_le<uint32_t>(v);
        ++kv_count_;
    }
    void write_kv_f32(std::string_view k, float v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::Float32));
        write_le<float>(v);
        ++kv_count_;
    }
    void write_kv_bool(std::string_view k, bool v) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::Bool));
        write_le<uint8_t>(v ? 1u : 0u);
        ++kv_count_;
    }
    void write_kv_bool_array(std::string_view k, const std::vector<bool>& vals) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::Array));
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::Bool));
        write_le<uint64_t>(vals.size());
        for (bool b : vals) write_le<uint8_t>(b ? 1u : 0u);
        ++kv_count_;
    }
    void write_kv_u32_array(std::string_view k, const std::vector<uint32_t>& vals) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::Array));
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::Uint32));
        write_le<uint64_t>(vals.size());
        for (uint32_t v : vals) write_le<uint32_t>(v);
        ++kv_count_;
    }
    void write_kv_string_array(std::string_view k, const std::vector<std::string>& vals) {
        write_string(k);
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::Array));
        write_le<uint32_t>(static_cast<uint32_t>(valinor::core::GgufValueType::String));
        write_le<uint64_t>(vals.size());
        for (const auto& s : vals) write_string(s);
        ++kv_count_;
    }
    void append_bytes(const std::vector<uint8_t>& b) { buf_.insert(buf_.end(), b.begin(), b.end()); }
    void pad_to(size_t align) {
        const size_t rem = buf_.size() % align;
        if (rem != 0u) buf_.resize(buf_.size() + (align - rem), 0u);
    }
    std::vector<uint8_t>& bytes() noexcept { return buf_; }
    uint64_t              kv_count() const noexcept { return kv_count_; }

private:
    std::vector<uint8_t> buf_;
    uint64_t             kv_count_ = 0u;
};

struct ToyC5Tensor {
    std::string           name;
    std::vector<uint64_t> dims;
    GgufQuantType         qtype = GgufQuantType::F32;
    std::vector<uint8_t>  data;
    uint64_t              rel_offset = 0u;
};

Status write_c5_gguf_file(
    const std::filesystem::path& path,
    ToyC5BinWriter& kv,
    std::vector<ToyC5Tensor>& tensors) {
    constexpr uint32_t kAlign = 32u;
    uint64_t rel_cursor = 0u;
    for (auto& t : tensors) {
        const uint64_t rem = rel_cursor % kAlign;
        if (rem != 0u) rel_cursor += (kAlign - rem);
        t.rel_offset = rel_cursor;
        rel_cursor  += t.data.size();
    }
    ToyC5BinWriter file;
    file.write_le<uint32_t>(0x46554747u); // "GGUF"
    file.write_le<uint32_t>(3u);
    file.write_le<uint64_t>(tensors.size());
    file.write_le<uint64_t>(kv.kv_count());
    file.append_bytes(kv.bytes());
    for (const auto& t : tensors) {
        file.write_string(t.name);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) file.write_le<uint64_t>(d);
        file.write_le<uint32_t>(static_cast<uint32_t>(t.qtype));
        file.write_le<uint64_t>(t.rel_offset);
    }
    file.pad_to(kAlign);
    const size_t data_base = file.bytes().size();
    file.bytes().resize(data_base + static_cast<size_t>(rel_cursor), 0u);
    for (const auto& t : tensors) {
        std::memcpy(file.bytes().data() + data_base + t.rel_offset, t.data.data(), t.data.size());
    }
    valinor::core::RealFileSystem io;
    return io.write_all(path, file.bytes());
}

std::vector<std::string> make_c5_vocab(uint32_t V) {
    std::vector<std::string> tok(V);
    tok[0] = "<bos>";
    tok[1] = "<eos>";
    for (uint32_t i = 2u; i < V; ++i) {
        tok[i] = "t" + std::to_string(i);
    }
    return tok;
}

Status write_c5_toy_muse_gguf(const std::filesystem::path& path, uint32_t context_length = 256u) {
    constexpr uint32_t H = 256u, FFN = 512u, n_hq = 4u, n_hkv = 2u, D = 64u, V = 256u, n_layers = 2u;
    constexpr uint32_t Q_DIM = n_hq * D, K_DIM = n_hkv * D;
    uint32_t rng = 0xC5A10001u;
    std::vector<ToyC5Tensor> tensors;

    auto add_norm = [&](std::string name, uint32_t dim) {
        std::vector<float> vals(dim);
        for (uint32_t i = 0u; i < dim; ++i) vals[i] = 1.0f + rand_f32(rng, 0.05f);
        ToyC5Tensor t{std::move(name), {dim}, GgufQuantType::F32, std::vector<uint8_t>(dim * sizeof(float)), 0u};
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };
    auto add_f16 = [&](std::string name, uint32_t rows, uint32_t cols, float scale_mult) {
        const float s = scale_mult / std::sqrt(static_cast<float>(cols));
        std::vector<uint16_t> w(static_cast<size_t>(rows) * cols);
        for (auto& v : w) v = f32_to_f16(rand_f32(rng, s));
        ToyC5Tensor t{std::move(name), {cols, rows}, GgufQuantType::F16, std::vector<uint8_t>(w.size() * 2u), 0u};
        std::memcpy(t.data.data(), w.data(), t.data.size());
        tensors.push_back(std::move(t));
    };

    add_f16("token_embd.weight", V, H, 1.8f);
    add_f16("output.weight", V, H, 2.0f);
    add_norm("output_norm.weight", H);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f16(p + "attn_q.weight", Q_DIM, H, 0.7f);
        add_f16(p + "attn_k.weight", K_DIM, H, 0.7f);
        add_f16(p + "attn_v.weight", K_DIM, H, 0.7f);
        add_f16(p + "attn_gate.weight", Q_DIM, H, 0.7f);
        add_f16(p + "attn_output.weight", H, Q_DIM, 0.5f);
        add_f16(p + "ffn_gate.weight", FFN, H, 0.6f);
        add_f16(p + "ffn_up.weight", FFN, H, 0.6f);
        add_f16(p + "ffn_down.weight", H, FFN, 0.5f);
        add_norm(p + "attn_norm.weight", H);
        add_norm(p + "ffn_norm.weight", H);
        add_norm(p + "post_attention_norm.weight", H);
        add_norm(p + "post_ffw_norm.weight", H);
        add_norm(p + "attn_q_norm.weight", D);
        add_norm(p + "attn_k_norm.weight", D);
    }

    ToyC5BinWriter kv;
    kv.write_kv_string("general.architecture", "muse-glimmer");
    kv.write_kv_string("general.name", "Toy-Muse-C5-ElasticKV");
    kv.write_kv_u32("general.alignment", 32u);
    kv.write_kv_u32("muse-glimmer.block_count", n_layers);
    kv.write_kv_u32("muse-glimmer.embedding_length", H);
    kv.write_kv_u32("muse-glimmer.feed_forward_length", FFN);
    kv.write_kv_u32("muse-glimmer.attention.head_count", n_hq);
    kv.write_kv_u32("muse-glimmer.attention.head_count_kv", n_hkv);
    kv.write_kv_u32("muse-glimmer.attention.key_length", D);
    kv.write_kv_u32("muse-glimmer.attention.value_length", D);
    kv.write_kv_u32("muse-glimmer.rope.dimension_count", D);
    kv.write_kv_f32("muse-glimmer.rope.freq_base", 500000.0f);
    kv.write_kv_f32("muse-glimmer.rope.freq_base_swa", 10000.0f);
    kv.write_kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.write_kv_u32("muse-glimmer.attention.sliding_window", 64u);
    kv.write_kv_bool_array("muse-glimmer.attention.sliding_window_pattern", {true, false});
    kv.write_kv_f32("muse-glimmer.logit_scale", 1.0f);
    kv.write_kv_f32("muse-glimmer.final_logit_softcapping", 30.0f);
    kv.write_kv_u32("muse-glimmer.vocab_size", V);
    kv.write_kv_u32("muse-glimmer.context_length", context_length);
    kv.write_kv_string("tokenizer.model", "gpt2");
    kv.write_kv_string("tokenizer.pre", "inkling2");
    kv.write_kv_string_array("tokenizer.tokens", make_c5_vocab(V));
    kv.write_kv_string_array("tokenizer.merges", {"t h", "e r"});
    kv.write_kv_u32("tokenizer.bos_token_id", 0u);
    kv.write_kv_u32("tokenizer.eos_token_id", 1u);
    return write_c5_gguf_file(path, kv, tensors);
}

Status write_c5_toy_cascade3_gguf(const std::filesystem::path& path) {
    constexpr uint32_t H = 256u, V = 256u;
    constexpr uint32_t ssm_n_heads = 4u, ssm_head_dim = 64u, ssm_n_groups = 2u, ssm_d_state = 16u, ssm_d_conv = 4u;
    constexpr uint32_t d_inner = ssm_n_heads * ssm_head_dim;
    constexpr uint32_t conv_dim = d_inner + 2u * ssm_n_groups * ssm_d_state;
    constexpr uint32_t proj_dim = 2u * d_inner + 2u * ssm_n_groups * ssm_d_state + ssm_n_heads;
    constexpr uint32_t moe_n_exp = 4u, moe_top_k = 2u, moe_exp_ffn = 128u, moe_sh_ffn = 128u;
    constexpr uint32_t n_hq = 4u, n_hkv = 2u, D = 64u, q_dim = n_hq * D, kv_dim = n_hkv * D;
    uint32_t rng = 0xC5B20002u;
    std::vector<ToyC5Tensor> tensors;

    auto add_f32_1d = [&](std::string name, uint32_t dim, float base_v, float noise) {
        std::vector<float> vals(dim);
        for (uint32_t i = 0u; i < dim; ++i) vals[i] = base_v + rand_f32(rng, noise);
        ToyC5Tensor t{std::move(name), {dim}, GgufQuantType::F32, std::vector<uint8_t>(dim * sizeof(float)), 0u};
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };
    auto add_f32_2d = [&](std::string name, uint32_t rows, uint32_t cols, float scale_mult) {
        const float s = scale_mult / std::sqrt(static_cast<float>(cols));
        std::vector<float> vals(static_cast<size_t>(rows) * cols);
        for (auto& v : vals) v = rand_f32(rng, s);
        ToyC5Tensor t{std::move(name), {cols, rows}, GgufQuantType::F32, std::vector<uint8_t>(vals.size() * sizeof(float)), 0u};
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    };
    auto add_f16 = [&](std::string name, uint32_t rows, uint32_t cols, float scale_mult) {
        const float s = scale_mult / std::sqrt(static_cast<float>(cols));
        std::vector<uint16_t> w(static_cast<size_t>(rows) * cols);
        for (auto& v : w) v = f32_to_f16(rand_f32(rng, s));
        ToyC5Tensor t{std::move(name), {cols, rows}, GgufQuantType::F16, std::vector<uint8_t>(w.size() * 2u), 0u};
        std::memcpy(t.data.data(), w.data(), t.data.size());
        tensors.push_back(std::move(t));
    };
    auto add_exps_f16 = [&](std::string name, uint32_t n_exp, uint32_t rows, uint32_t cols, float scale_mult) {
        const float s = scale_mult / std::sqrt(static_cast<float>(cols));
        std::vector<uint16_t> w(static_cast<size_t>(n_exp) * rows * cols);
        for (auto& v : w) v = f32_to_f16(rand_f32(rng, s));
        ToyC5Tensor t{std::move(name), {cols, rows, n_exp}, GgufQuantType::F16, std::vector<uint8_t>(w.size() * 2u), 0u};
        std::memcpy(t.data.data(), w.data(), t.data.size());
        tensors.push_back(std::move(t));
    };

    add_f16("token_embd.weight", V, H, 1.8f);
    add_f16("output.weight", V, H, 2.0f);
    add_f32_1d("output_norm.weight", H, 1.0f, 0.06f);

    // Layer 0: Mamba-2
    add_f32_1d("blk.0.attn_norm.weight", H, 1.0f, 0.06f);
    add_f16("blk.0.ssm_in.weight", proj_dim, H, 0.7f);
    add_f16("blk.0.ssm_out.weight", H, d_inner, 0.6f);
    add_f32_2d("blk.0.ssm_conv1d.weight", conv_dim, ssm_d_conv, 0.5f);
    add_f32_1d("blk.0.ssm_conv1d.bias", conv_dim, 0.0f, 0.04f);
    add_f32_1d("blk.0.ssm_dt.bias", ssm_n_heads, 0.2f, 0.08f);
    add_f32_1d("blk.0.ssm_a", ssm_n_heads, -1.2f, 0.3f);
    add_f32_1d("blk.0.ssm_d", ssm_n_heads, 1.0f, 0.08f);
    add_f32_1d("blk.0.ssm_norm.weight", d_inner, 1.0f, 0.06f);

    // Layer 1: MoE
    add_f32_1d("blk.1.attn_norm.weight", H, 1.0f, 0.06f);
    add_f32_2d("blk.1.ffn_gate_inp.weight", moe_n_exp, H, 1.0f);
    add_f32_1d("blk.1.exp_probs_b.bias", moe_n_exp, 0.0f, 0.1f);
    add_exps_f16("blk.1.ffn_up_exps.weight", moe_n_exp, moe_exp_ffn, H, 0.6f);
    add_exps_f16("blk.1.ffn_down_exps.weight", moe_n_exp, H, moe_exp_ffn, 0.5f);
    add_f16("blk.1.ffn_up_shexp.weight", moe_sh_ffn, H, 0.6f);
    add_f16("blk.1.ffn_down_shexp.weight", H, moe_sh_ffn, 0.5f);

    // Layer 2: NoPE GQA Attention
    add_f32_1d("blk.2.attn_norm.weight", H, 1.0f, 0.06f);
    add_f16("blk.2.attn_q.weight", q_dim, H, 0.7f);
    add_f16("blk.2.attn_k.weight", kv_dim, H, 0.7f);
    add_f16("blk.2.attn_v.weight", kv_dim, H, 0.7f);
    add_f16("blk.2.attn_output.weight", H, q_dim, 0.6f);

    ToyC5BinWriter kv;
    kv.write_kv_string("general.architecture", "nemotron_h_moe");
    kv.write_kv_string("general.name", "Toy-Cascade3-C5-ElasticKV");
    kv.write_kv_u32("general.alignment", 32u);
    kv.write_kv_u32("nemotron_h_moe.block_count", 3u);
    kv.write_kv_u32("nemotron_h_moe.embedding_length", H);
    kv.write_kv_u32_array("nemotron_h_moe.feed_forward_length", {0u, moe_sh_ffn, 0u});
    kv.write_kv_u32("nemotron_h_moe.attention.head_count", n_hq);
    kv.write_kv_u32_array("nemotron_h_moe.attention.head_count_kv", {0u, 0u, n_hkv});
    kv.write_kv_u32("nemotron_h_moe.attention.key_length", D);
    kv.write_kv_u32("nemotron_h_moe.attention.value_length", D);
    kv.write_kv_u32("nemotron_h_moe.rope.dimension_count", D);
    kv.write_kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.write_kv_u32("nemotron_h_moe.context_length", 256u);
    kv.write_kv_u32("nemotron_h_moe.vocab_size", V);
    kv.write_kv_u32("nemotron_h_moe.expert_count", moe_n_exp);
    kv.write_kv_u32("nemotron_h_moe.expert_used_count", moe_top_k);
    kv.write_kv_u32("nemotron_h_moe.expert_feed_forward_length", moe_exp_ffn);
    kv.write_kv_u32("nemotron_h_moe.expert_shared_feed_forward_length", moe_sh_ffn);
    kv.write_kv_bool("nemotron_h_moe.expert_weights_norm", true);
    kv.write_kv_f32("nemotron_h_moe.expert_weights_scale", 2.5f);
    kv.write_kv_u32("nemotron_h_moe.ssm.conv_kernel", ssm_d_conv);
    kv.write_kv_u32("nemotron_h_moe.ssm.state_size", ssm_d_state);
    kv.write_kv_u32("nemotron_h_moe.ssm.group_count", ssm_n_groups);
    kv.write_kv_u32("nemotron_h_moe.ssm.inner_size", d_inner);
    kv.write_kv_u32("nemotron_h_moe.ssm.time_step_rank", ssm_n_heads);
    kv.write_kv_string("tokenizer.model", "gpt2");
    kv.write_kv_string("tokenizer.pre", "llama-bpe");
    kv.write_kv_string_array("tokenizer.tokens", make_c5_vocab(V));
    kv.write_kv_string_array("tokenizer.merges", {"t h", "e r"});
    kv.write_kv_u32("tokenizer.bos_token_id", 0u);
    kv.write_kv_u32("tokenizer.eos_token_id", 1u);
    return write_c5_gguf_file(path, kv, tensors);
}

} // namespace

TEST_CASE("M2 Audit C5 GPU E2E: Toy MuseGlimmerRunner with --elastic-kv downquant, logit cosine >= 0.99, & Graph == NoGraph") {
    const int dev_id = pick_gpu_device();
    auto devs = query_hip_device_info();
    REQUIRE(devs.ok());
    valinor::core::GpuArch arch = valinor::core::GpuArch::Unknown;
    for (const auto& d : devs.value()) {
        if (d.device_id == dev_id) {
            arch = d.arch;
            break;
        }
    }

    const auto dir = std::filesystem::temp_directory_path() / "valinor_gpu_c5_elastic_kv";
    std::filesystem::create_directories(dir);
    const auto gguf_path = dir / "toy_muse_c5_elastic.gguf";
    REQUIRE_MESSAGE(write_c5_toy_muse_gguf(gguf_path).ok(), "failed writing toy muse gguf");

    // 96-token prompt (6 blocks) + 16 forced decode tokens (total 112 tokens = 7 blocks)
    std::vector<int32_t> prompt(96u);
    for (uint32_t i = 0u; i < 96u; ++i) {
        prompt[i] = static_cast<int32_t>(2u + ((i * 17u + 5u) % 250u));
    }
    std::vector<int32_t> dec_inputs(16u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        dec_inputs[i] = static_cast<int32_t>(10u + ((i * 23u + 3u) % 240u));
    }

    // 1. Baseline non-elastic F16 runner
    auto base_runner = make_muse_glimmer_runner();
    EngineLoadConfig base_cfg{};
    base_cfg.model_path          = gguf_path;
    base_cfg.world               = WorldConfig::single_gpu(dev_id, arch);
    base_cfg.max_ctx             = 256u;
    base_cfg.max_prefill_chunk   = 64u;
    base_cfg.kv_k_dtype          = KvDtype::F16;
    base_cfg.kv_v_dtype          = KvDtype::F16;
    base_cfg.enable_graphs       = true;
    base_cfg.capture_full_logits = true;
    REQUIRE_MESSAGE(base_runner->load(base_cfg).ok(), "baseline MuseGlimmerRunner::load failed");

    auto run_sequence = [&](IModelRunner& r, bool check_hot_loop) -> std::pair<std::vector<float>, RunnerTelemetry> {
        SamplingConfig greedy{};
        greedy.temperature = 0.0f;
        ForwardRequest pre{};
        pre.seq_id           = 0u;
        pre.tokens           = prompt;
        pre.sampling         = greedy;
        pre.use_prefix_cache = false;
        auto pr = r.prefill(pre);
        REQUIRE_MESSAGE(pr.ok(), pr.status().to_string());

        HotLoopGuard::reset_violation_count();
        for (uint32_t s = 0u; s < dec_inputs.size(); ++s) {
            HotLoopGuard guard;
            ForwardRequest dec{};
            dec.seq_id           = 0u;
            dec.tokens           = std::span<const int32_t>(&dec_inputs[s], 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = false;
            auto dr = r.decode_step(dec);
            REQUIRE_MESSAGE(dr.ok(), dr.status().to_string());
            if (check_hot_loop) {
                CHECK(guard.violation_count() == 0u);
            }
        }
        auto lg = r.get_last_logits_f32();
        REQUIRE_MESSAGE(lg.ok(), lg.status().to_string());
        return {std::move(lg.value()), r.telemetry()};
    };

    const auto [base_logits, base_tel] = run_sequence(*base_runner, true);
    CHECK(base_tel.elastic_kv_blocks_downquantized == 0u);
    CHECK(base_tel.elastic_kv_bytes_saved == 0u);
    CHECK(base_tel.elastic_kv_active_far_blocks == 0u);

    // 2. Elastic KV runner with tight near pool + Graph ON
    auto ek_runner = make_muse_glimmer_runner();
    EngineLoadConfig ek_cfg = base_cfg;
    ek_cfg.elastic_kv = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 32u).value();
    ek_cfg.elastic_kv.pressure_trigger_ratio = 0.50f;
    ek_cfg.elastic_kv.pressure_target_ratio  = 0.30f;
    REQUIRE_MESSAGE(ek_runner->load(ek_cfg).ok(), "elastic MuseGlimmerRunner::load failed");

    const auto [ek_graph_logits, ek_graph_tel] = run_sequence(*ek_runner, true);
    CHECK(ek_graph_tel.elastic_kv_blocks_downquantized > 0u);
    CHECK(ek_graph_tel.elastic_kv_bytes_saved > 0u);
    CHECK(ek_graph_tel.elastic_kv_active_far_blocks > 0u);
    CHECK(ek_graph_tel.elastic_kv_pressure_events >= 1u);
    CHECK(ek_graph_tel.graph_captures >= 1u);
    CHECK(ek_graph_tel.graph_hits >= 10u);
    CHECK(ek_graph_tel.hot_loop_violations == 0u);

    const double cos = cosine_similarity(base_logits, ek_graph_logits);
    CHECK_MESSAGE(cos >= 0.99, "Muse Elastic KV vs F16 baseline logit cosine=" << cos);

    // 3. Same Elastic KV runner with --no-graphs must be BIT-IDENTICAL to Graph ON!
    ek_runner->set_graphs_enabled(false);
    ek_runner->clear_kv();
    const auto [ek_nograph_logits, ek_nograph_tel] = run_sequence(*ek_runner, true);
    CHECK(ek_nograph_tel.elastic_kv_blocks_downquantized > 0u);
    CHECK(ek_nograph_tel.elastic_kv_active_far_blocks > 0u);
    REQUIRE(ek_graph_logits.size() == ek_nograph_logits.size());
    CHECK(std::memcmp(ek_graph_logits.data(), ek_nograph_logits.data(),
                      ek_graph_logits.size() * sizeof(float)) == 0);

    // 4. Regression for C5 near-pool free-block double-count:
    //    max_ctx=2048, near_window_tokens=128 (15 near full blocks), 380-token prompt (> 15 blocks)
    //    MUST chunk prefill and downquantize mid-prefill with ZERO OutOfMemory!
    {
        const auto gguf_long = dir / "toy_muse_c5_elastic_2048.gguf";
        REQUIRE_MESSAGE(write_c5_toy_muse_gguf(gguf_long, 2048u).ok(), "failed writing 2048 toy muse gguf");

        std::vector<int32_t> long_prompt(380u);
        for (uint32_t i = 0u; i < 380u; ++i) {
            long_prompt[i] = static_cast<int32_t>(2u + ((i * 31u + 11u) % 250u));
        }

        auto long_base = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_long;
        lcfg.world               = WorldConfig::single_gpu(dev_id, arch);
        lcfg.max_ctx             = 2048u;
        lcfg.max_prefill_chunk   = 512u;
        lcfg.kv_k_dtype          = KvDtype::F16;
        lcfg.kv_v_dtype          = KvDtype::F16;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE_MESSAGE(long_base->load(lcfg).ok(), "long baseline Muse load failed");

        auto long_ek = make_muse_glimmer_runner();
        EngineLoadConfig lek_cfg = lcfg;
        lek_cfg.elastic_kv = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 128u).value();
        REQUIRE_MESSAGE(long_ek->load(lek_cfg).ok(), "long elastic Muse load failed");

        SamplingConfig greedy{};
        greedy.temperature = 0.0f;
        ForwardRequest pre{};
        pre.seq_id           = 0u;
        pre.tokens           = long_prompt;
        pre.sampling         = greedy;
        pre.use_prefix_cache = false;

        auto pb = long_base->prefill(pre);
        REQUIRE_MESSAGE(pb.ok(), pb.status().to_string());
        auto pe = long_ek->prefill(pre);
        REQUIRE_MESSAGE(pe.ok(), pe.status().to_string());

        for (uint32_t s = 0u; s < 16u; ++s) {
            ForwardRequest dec{};
            dec.seq_id           = 0u;
            dec.tokens           = std::span<const int32_t>(&dec_inputs[s], 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = false;
            REQUIRE_MESSAGE(long_base->decode_step(dec).ok(), "long base decode failed");
            REQUIRE_MESSAGE(long_ek->decode_step(dec).ok(), "long elastic decode failed");
        }
        const auto tel = long_ek->telemetry();
        CHECK(tel.elastic_kv_blocks_downquantized > 0u);
        CHECK(tel.elastic_kv_active_far_blocks > 0u);
        auto lb = long_base->get_last_logits_f32();
        auto le = long_ek->get_last_logits_f32();
        REQUIRE(lb.ok());
        REQUIRE(le.ok());
        const double lcos = cosine_similarity(lb.value(), le.value());
        CHECK_MESSAGE(lcos >= 0.99, "Muse 380-tok near=128 Elastic KV cosine=" << lcos);
    }
}

TEST_CASE("M2 Audit C5 GPU E2E: Toy NemotronHMoeRunner with --elastic-kv downquant, logit cosine >= 0.99, Graph==NoGraph & Zero HotLoop Violations") {
    const int dev_id = pick_gpu_device();
    auto devs = query_hip_device_info();
    REQUIRE(devs.ok());
    valinor::core::GpuArch arch = valinor::core::GpuArch::Unknown;
    for (const auto& d : devs.value()) {
        if (d.device_id == dev_id) {
            arch = d.arch;
            break;
        }
    }

    const auto dir = std::filesystem::temp_directory_path() / "valinor_gpu_c5_elastic_kv";
    std::filesystem::create_directories(dir);
    const auto gguf_path = dir / "toy_cascade3_c5_elastic.gguf";
    REQUIRE_MESSAGE(write_c5_toy_cascade3_gguf(gguf_path).ok(), "failed writing toy cascade3 gguf");

    std::vector<int32_t> prompt(96u);
    for (uint32_t i = 0u; i < 96u; ++i) {
        prompt[i] = static_cast<int32_t>(2u + ((i * 19u + 7u) % 250u));
    }
    std::vector<int32_t> dec_inputs(16u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        dec_inputs[i] = static_cast<int32_t>(12u + ((i * 29u + 1u) % 240u));
    }

    // 1. Baseline non-elastic F16 Cascade-3 runner
    auto base_runner = make_nemotron_h_moe_runner();
    EngineLoadConfig base_cfg{};
    base_cfg.model_path          = gguf_path;
    base_cfg.world               = WorldConfig::single_gpu(dev_id, arch);
    base_cfg.max_ctx             = 256u;
    base_cfg.max_prefill_chunk   = 64u;
    base_cfg.kv_k_dtype          = KvDtype::F16;
    base_cfg.kv_v_dtype          = KvDtype::F16;
    base_cfg.enable_graphs       = true;
    base_cfg.capture_full_logits = true;
    REQUIRE_MESSAGE(base_runner->load(base_cfg).ok(), "baseline NemotronHMoeRunner::load failed");

    auto run_sequence = [&](IModelRunner& r) -> std::pair<std::vector<float>, RunnerTelemetry> {
        SamplingConfig greedy{};
        greedy.temperature = 0.0f;
        ForwardRequest pre{};
        pre.seq_id           = 0u;
        pre.tokens           = prompt;
        pre.sampling         = greedy;
        pre.use_prefix_cache = false;
        auto pr = r.prefill(pre);
        REQUIRE_MESSAGE(pr.ok(), pr.status().to_string());

        HotLoopGuard::reset_violation_count();
        for (uint32_t s = 0u; s < dec_inputs.size(); ++s) {
            HotLoopGuard guard;
            ForwardRequest dec{};
            dec.seq_id           = 0u;
            dec.tokens           = std::span<const int32_t>(&dec_inputs[s], 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = false;
            auto dr = r.decode_step(dec);
            REQUIRE_MESSAGE(dr.ok(), dr.status().to_string());
            CHECK(guard.violation_count() == 0u);
        }
        auto lg = r.get_last_logits_f32();
        REQUIRE_MESSAGE(lg.ok(), lg.status().to_string());
        return {std::move(lg.value()), r.telemetry()};
    };

    const auto [base_logits, base_tel] = run_sequence(*base_runner);
    CHECK(base_tel.elastic_kv_blocks_downquantized == 0u);
    CHECK(base_tel.elastic_kv_bytes_saved == 0u);
    CHECK(base_tel.elastic_kv_active_far_blocks == 0u);

    // 2. Elastic KV Cascade-3 runner (Mamba-2 + MoE + Elastic NoPE GQA Attention) with Graph ON
    auto ek_runner = make_nemotron_h_moe_runner();
    EngineLoadConfig ek_cfg = base_cfg;
    ek_cfg.elastic_kv = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 32u).value();
    ek_cfg.elastic_kv.pressure_trigger_ratio = 0.50f;
    ek_cfg.elastic_kv.pressure_target_ratio  = 0.30f;
    REQUIRE_MESSAGE(ek_runner->load(ek_cfg).ok(), "elastic NemotronHMoeRunner::load failed");

    const auto [ek_graph_logits, ek_graph_tel] = run_sequence(*ek_runner);
    CHECK(ek_graph_tel.elastic_kv_blocks_downquantized > 0u);
    CHECK(ek_graph_tel.elastic_kv_bytes_saved > 0u);
    CHECK(ek_graph_tel.elastic_kv_active_far_blocks > 0u);
    CHECK(ek_graph_tel.elastic_kv_pressure_events >= 1u);
    CHECK(ek_graph_tel.graph_captures >= 1u);
    CHECK(ek_graph_tel.graph_hits >= 10u);
    CHECK(ek_graph_tel.hot_loop_violations == 0u);

    const double cos = cosine_similarity(base_logits, ek_graph_logits);
    CHECK_MESSAGE(cos >= 0.99, "Cascade-3 Elastic KV vs F16 baseline logit cosine=" << cos);

    // 3. Same Elastic KV runner with --no-graphs must be BIT-IDENTICAL to Graph ON!
    ek_runner->set_graphs_enabled(false);
    ek_runner->clear_kv();
    const auto [ek_nograph_logits, ek_nograph_tel] = run_sequence(*ek_runner);
    CHECK(ek_nograph_tel.elastic_kv_blocks_downquantized > 0u);
    CHECK(ek_nograph_tel.elastic_kv_active_far_blocks > 0u);
    REQUIRE(ek_graph_logits.size() == ek_nograph_logits.size());
    CHECK(std::memcmp(ek_graph_logits.data(), ek_nograph_logits.data(),
                      ek_graph_logits.size() * sizeof(float)) == 0);
}
