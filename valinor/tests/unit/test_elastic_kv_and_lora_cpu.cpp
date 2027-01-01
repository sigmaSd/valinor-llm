#include <doctest.h>

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/blocks/attention_block.hpp"
#include "valinor/engine/blocks/dense_ffn_block.hpp"
#include "valinor/engine/blocks/recurrent_block.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/hooks/lora_hook.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kv/elastic_kv.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/kv/radix_prefix_tree.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/models/nemotron_h_moe.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using valinor::core::ErrorCode;
using valinor::core::FaultInjector;
using valinor::core::GgufQuantType;
using valinor::core::IClock;
using valinor::core::IFileSystem;
using valinor::core::Result;
using valinor::core::ScopedFault;
using valinor::core::Status;
using namespace valinor::engine;
using namespace valinor::engine::hooks;
using namespace valinor::engine::kernels;
using namespace valinor::engine::kv;
using namespace valinor::server;

class InMemFs final : public IFileSystem {
public:
    bool exists(const std::filesystem::path& path) const override {
        return files_.find(path.generic_string()) != files_.end();
    }
    bool is_regular_file(const std::filesystem::path& path) const override {
        return exists(path);
    }
    Result<uint64_t> file_size(const std::filesystem::path& path) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) {
            return Status::Error(ErrorCode::NotFound, "not found");
        }
        return static_cast<uint64_t>(it->second.size());
    }
    Result<int64_t> mtime_ns(const std::filesystem::path& path) const override {
        if (!exists(path)) {
            return Status::Error(ErrorCode::NotFound, "not found");
        }
        return int64_t{1000};
    }
    Result<std::vector<uint8_t>> read_all(const std::filesystem::path& path) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) {
            return Status::Error(ErrorCode::NotFound, "not found");
        }
        return it->second;
    }
    Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& path,
        uint64_t offset,
        size_t size) const override {
        auto it = files_.find(path.generic_string());
        if (it == files_.end()) {
            return Status::Error(ErrorCode::NotFound, "not found");
        }
        if (offset >= it->second.size()) {
            return std::vector<uint8_t>{};
        }
        const size_t take = std::min<size_t>(size, it->second.size() - static_cast<size_t>(offset));
        return std::vector<uint8_t>(
            it->second.begin() + static_cast<std::ptrdiff_t>(offset),
            it->second.begin() + static_cast<std::ptrdiff_t>(offset + take));
    }
    Status write_all(const std::filesystem::path& path, std::span<const uint8_t> data) const override {
        files_[path.generic_string()].assign(data.begin(), data.end());
        return Status::Ok();
    }
    Status create_directories(const std::filesystem::path&) const override {
        return Status::Ok();
    }
    bool remove_file(const std::filesystem::path& path) const override {
        return files_.erase(path.generic_string()) > 0u;
    }

    std::vector<uint8_t>& mutable_bytes(const std::filesystem::path& path) {
        return files_[path.generic_string()];
    }

private:
    mutable std::unordered_map<std::string, std::vector<uint8_t>> files_;
};

class UnitFakeClock final : public IClock {
public:
    int64_t steady = 1'000'000'000LL;
    int64_t epoch  = 1'772'000'000'000'000'000LL;
    int64_t steady_ns() const override { return steady; }
    int64_t system_epoch_ns() const override { return epoch; }
};

PagedKvConfig make_elastic_kv_mgr_cfg(
    uint32_t near_blocks = 10u,
    uint32_t far_blocks = 16u,
    KvDtype near_k = KvDtype::F16,
    KvDtype near_v = KvDtype::F16,
    KvDtype far_k = KvDtype::Q6,
    KvDtype far_v = KvDtype::Q4) {
    PagedKvConfig cfg{};
    cfg.n_layers               = 4u;
    cfg.n_head_kv              = 2u;
    cfg.head_dim               = 64u;
    cfg.total_full_blocks      = near_blocks;
    cfg.total_swa_blocks       = 8u;
    cfg.total_far_full_blocks  = far_blocks;
    cfg.swa_window             = 64u;
    cfg.k_dtype                = near_k;
    cfg.v_dtype                = near_v;
    cfg.far_k_dtype            = far_k;
    cfg.far_v_dtype            = far_v;
    cfg.layer_is_swa           = {false, true, false, true};
    return cfg;
}

valinor::engine::vocab::Tokenizer make_minimal_tokenizer() {
    valinor::engine::vocab::TokenizerSpec spec{};
    spec.model         = valinor::engine::vocab::TokenizerModel::ByteBpe;
    spec.pre_tokenizer = valinor::engine::vocab::PreTokenizerKind::Inkling2;
    for (int b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        spec.tokens.push_back(valinor::engine::vocab::gpt2_bytes_to_unicode(std::string_view(&ch, 1u)));
        spec.token_types.push_back(static_cast<int32_t>(valinor::engine::vocab::TokenType::Normal));
    }
    spec.bos_token_id = static_cast<int32_t>(spec.tokens.size());
    spec.tokens.push_back("<|bos|>");
    spec.token_types.push_back(static_cast<int32_t>(valinor::engine::vocab::TokenType::Control));
    spec.eos_token_id = static_cast<int32_t>(spec.tokens.size());
    spec.tokens.push_back("<|eos|>");
    spec.token_types.push_back(static_cast<int32_t>(valinor::engine::vocab::TokenType::Control));
    spec.add_bos_token = true;
    auto res = valinor::engine::vocab::Tokenizer::from_spec(std::move(spec));
    REQUIRE(res.ok());
    return std::move(res.value());
}

class LoraRecordingRunner final : public IModelRunner {
public:
    LoraRecordingRunner(std::shared_ptr<LoraHook> hook, int32_t eos_tok)
        : hook_(std::move(hook)), eos_tok_(eos_tok) {
        spec_.architecture = "muse-glimmer";
        spec_.model_name   = "mock-lora-muse";
        spec_.vocab_size   = 258u;
        spec_.max_ctx      = 512u;
        spec_.n_layers     = 2u;
    }

    Status load(const EngineLoadConfig&) override { return Status::Ok(); }

    Result<StepOutput> prefill(const ForwardRequest& req) override {
        record_active("prefill");
        StepOutput out{};
        out.prefilled_tokens = static_cast<uint32_t>(req.tokens.size());
        out.seq_len_after    = static_cast<uint32_t>(req.tokens.size());
        out.next_token       = static_cast<int32_t>('A');
        return out;
    }

    Result<StepOutput> decode_step(const ForwardRequest&) override {
        record_active("decode");
        StepOutput out{};
        out.next_token    = eos_tok_;
        out.seq_len_after = 10u;
        return out;
    }

    Result<BatchDecodeOutput> decode_batch(const BatchDecodeRequest& req) override {
        record_active("decode_batch");
        BatchDecodeOutput out{};
        for (size_t i = 0u; i < req.items.size(); ++i) {
            out.next_tokens.push_back(eos_tok_);
            out.seq_lens_after.push_back(12u);
        }
        return out;
    }

    Result<StepOutput> verify_tree(
        uint32_t, const DraftTree&, const SamplingConfig&, bool) override {
        return StepOutput{};
    }

    Result<std::vector<float>> get_last_logits_f32() const override {
        return std::vector<float>(spec_.vocab_size, 0.0f);
    }

    void reset_graphs() noexcept override { reset_graphs_calls.fetch_add(1u, std::memory_order_relaxed); }
    void clear_kv() noexcept override {}
    void clear_prefix_cache() noexcept override {}
    void free_seq(uint32_t) noexcept override {}
    void set_graphs_enabled(bool) noexcept override {}
    Status set_loop_count(uint32_t) override { return Status::Ok(); }
    const ModelSpec& spec() const noexcept override { return spec_; }
    RunnerTelemetry  telemetry() const noexcept override {
        RunnerTelemetry t{};
        t.kv_blocks_used  = 1u;
        t.kv_blocks_total = 32u;
        return t;
    }

    struct ObservedCall {
        std::string                op;
        std::vector<ActiveLoraRef> adapters;
    };

    std::vector<ObservedCall> snapshot_calls() const {
        std::lock_guard<std::mutex> lk(mu_);
        return calls_;
    }

    std::atomic<uint32_t> reset_graphs_calls{0u};

private:
    void record_active(const char* op) {
        std::lock_guard<std::mutex> lk(mu_);
        ObservedCall c{};
        c.op = op;
        if (hook_) {
            const auto span = hook_->active_adapters();
            c.adapters.assign(span.begin(), span.end());
        }
        calls_.push_back(std::move(c));
    }

    std::shared_ptr<LoraHook>  hook_;
    int32_t                    eos_tok_ = 257;
    ModelSpec                  spec_{};
    mutable std::mutex         mu_;
    std::vector<ObservedCall>  calls_;
};

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
    REQUIRE(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

} // namespace

// ===========================================================================
// 1. Elastic KV Config Validation, Mode/Tier Names & Block Encoding
// ===========================================================================
TEST_CASE("WP2.3: ElasticKvConfig validation and block tier encoding helpers") {
    CHECK(kv_block_tier_name(KvBlockTier::Near) == "near");
    CHECK(kv_block_tier_name(KvBlockTier::Far) == "far");
    CHECK(kv_block_tier_name(static_cast<KvBlockTier>(99)) == "unknown");

    CHECK(elastic_kv_mode_name(ElasticKvMode::DualTierPool) == "dual_tier_pool");
    CHECK(elastic_kv_mode_name(ElasticKvMode::InPlace) == "in_place");
    CHECK(elastic_kv_mode_name(static_cast<ElasticKvMode>(99)) == "unknown");

    // Block encoding bit-30 roundtrip
    CHECK_FALSE(is_encoded_far_block(-1));
    CHECK_FALSE(is_encoded_far_block(0));
    CHECK_FALSE(is_encoded_far_block(42));
    CHECK(decode_physical_block_id(42) == 42);
    CHECK(decode_physical_block_id(-1) == -1);
    const int32_t enc = encode_far_block_id(17);
    CHECK(enc > 0);
    CHECK(is_encoded_far_block(enc));
    CHECK(decode_physical_block_id(enc) == 17);
    CHECK(encode_far_block_id(-1) == -1);

    // Disabled config is valid immediately
    ElasticKvConfig cfg{};
    CHECK(cfg.validate().ok());

    // Valid enabled DualTierPool config
    cfg.enabled = true;
    CHECK(cfg.validate().ok());

    // Valid enabled InPlace config with Q8/Q5
    ElasticKvConfig ip = cfg;
    ip.mode        = ElasticKvMode::InPlace;
    ip.far_k_dtype = KvDtype::Q8;
    ip.far_v_dtype = KvDtype::Q5;
    CHECK(ip.validate().ok());

    // Invalid mode
    {
        ElasticKvConfig bad = cfg;
        bad.mode = static_cast<ElasticKvMode>(77);
        CHECK_FALSE(bad.validate().ok());
    }
    // Invalid near/far dtypes
    {
        ElasticKvConfig bad = cfg;
        bad.near_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.far_k_dtype = KvDtype::F16; // Not a split-scale lower-precision target
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.far_v_dtype = KvDtype::Fp8; // Not in {Q8,Q6,Q5,Q4}
        CHECK_FALSE(bad.validate().ok());
    }
    // Far >= near bitwidth rejected
    {
        ElasticKvConfig bad = cfg;
        bad.near_k_dtype = KvDtype::Q6;
        bad.far_k_dtype  = KvDtype::Q8;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.near_v_dtype = KvDtype::Q4;
        bad.far_v_dtype  = KvDtype::Q4;
        CHECK_FALSE(bad.validate().ok());
    }
    // Near window == 0 or unaligned
    {
        ElasticKvConfig bad = cfg;
        bad.near_window_tokens = 0u;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.near_window_tokens = 24u;
        CHECK_FALSE(bad.validate().ok());
    }
    // Pressure ratios out of bounds or inverted
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_trigger_ratio = 0.0f;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_trigger_ratio = 1.1f;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_trigger_ratio = std::numeric_limits<float>::quiet_NaN();
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_target_ratio = -0.1f;
        CHECK_FALSE(bad.validate().ok());
    }
    {
        ElasticKvConfig bad = cfg;
        bad.pressure_target_ratio = 0.90f; // > trigger 0.80
        CHECK_FALSE(bad.validate().ok());
    }
}

// ===========================================================================
// 2. ElasticKvController DualTierPool: Pressure, Hysteresis, Shared Prefix,
//    Near-Window Protection, Pinning, FaultInjector OOM & PagedKvManager
// ===========================================================================
TEST_CASE("WP2.3: ElasticKvController DualTierPool pressure trigger, hysteresis, shared-prefix protection & PagedKvManager") {
    auto kv_cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/10u, /*far_blocks=*/12u);
    CHECK(kv_cfg.has_far_full_pool());
    CHECK(kv_cfg.layer_far_k_pool_bytes(0u) > 0u);
    CHECK(kv_cfg.layer_far_v_pool_bytes(0u) > 0u);
    CHECK(kv_cfg.layer_far_k_pool_bytes(0u) < kv_cfg.layer_k_pool_bytes(0u));
    CHECK(kv_cfg.layer_far_k_pool_bytes(1u) == 0u); // SWA layer has no far full pool

    auto mgr_res = PagedKvManager::create(kv_cfg);
    REQUIRE(mgr_res.ok());
    auto mgr = std::move(mgr_res.value());

    ElasticKvConfig ecfg{};
    ecfg.enabled                = true;
    ecfg.mode                   = ElasticKvMode::DualTierPool;
    ecfg.near_k_dtype           = KvDtype::F16;
    ecfg.near_v_dtype           = KvDtype::F16;
    ecfg.far_k_dtype            = KvDtype::Q6;
    ecfg.far_v_dtype            = KvDtype::Q4;
    ecfg.near_window_tokens     = 32u; // Keep latest 2 full blocks in near F16
    ecfg.pressure_trigger_ratio = 0.80f;
    ecfg.pressure_target_ratio  = 0.50f;

    // Controller create validation errors
    CHECK_FALSE(ElasticKvController::create(ecfg, 0u, 2u, 2u, 64u).ok());
    CHECK_FALSE(ElasticKvController::create(ecfg, 10u, 2u, 0u, 64u).ok());
    CHECK_FALSE(ElasticKvController::create(ecfg, 10u, 2u, 2u, 0u).ok());

    auto ctrl_res = ElasticKvController::create(ecfg, 10u, 2u, 2u, 64u);
    REQUIRE(ctrl_res.ok());
    auto ctrl = std::move(ctrl_res.value());
    CHECK(ctrl.enabled());
    CHECK(ctrl.bytes_saved_per_block() > 0u);

    // Allocate seq 1 with 112 tokens (7 blocks = 70% < 80% trigger => no pressure yet)
    auto a1 = mgr.allocate_slots(1u, 112u);
    REQUIRE(a1.ok());
    CHECK_FALSE(ctrl.evaluate_pressure(mgr));
    auto empty_plan = ctrl.plan_downquant_batch(mgr);
    REQUIRE(empty_plan.ok());
    CHECK(empty_plan.value().empty());

    // Fork seq 1 -> seq 2 and truncate seq 2 to 32 tokens (blocks 0 and 1 are in seq 2's near window!)
    REQUIRE(mgr.fork_seq(1u, 2u).ok());
    REQUIRE(mgr.truncate_seq(2u, 32u).ok());
    CHECK(mgr.block_ref_count(mgr.full_block_table(1u)[0]) == 2u);
    CHECK(mgr.block_ref_count(mgr.full_block_table(1u)[1]) == 2u);

    // Pin block 2 explicitly to near tier
    const int32_t pinned_blk = mgr.full_block_table(1u)[2];
    REQUIRE(ctrl.pin_near_block(pinned_blk).ok());
    CHECK(ctrl.is_pinned_near(pinned_blk));
    CHECK_FALSE(ctrl.pin_near_block(-1).ok());
    CHECK_FALSE(ctrl.unpin_near_block(999).ok());

    // Grow seq 1 by 32 more tokens -> 144 tokens (9 blocks = 90% >= 80% trigger!)
    // Logical blocks of seq 1: 0,1,2,3,4,5,6,7,8 (seq_len=144, near_window=32 => near_start=112 => blocks 7,8 protected).
    // Blocks 0,1 are shared with seq 2 whose seq_len=32 (near_start=0 => blocks 0,1 protected!).
    // Block 2 is pinned => protected!
    // Eligible far candidates for seq 1: blocks 3,4,5,6 (4 blocks).
    REQUIRE(mgr.allocate_slots(1u, 32u).ok());
    CHECK(mgr.near_full_utilization() >= 0.89f);

    // Test FaultInjector OOM during far block acquisition => clean rollback (0 leaked far blocks)
    {
        ScopedFault fault(kFaultKvBlockOom, Status::Error(ErrorCode::OutOfMemory, "injected far OOM"));
        const uint32_t far_free_before = mgr.free_far_full_blocks();
        auto oom_plan = ctrl.plan_downquant_batch(mgr);
        CHECK_FALSE(oom_plan.ok());
        CHECK(oom_plan.error_code() == ErrorCode::OutOfMemory);
        CHECK(mgr.free_far_full_blocks() == far_free_before);
    }

    // Plan downquant batch cleanly
    auto plan_res = ctrl.plan_downquant_batch(mgr);
    REQUIRE(plan_res.ok());
    const auto& ops = plan_res.value();
    // Target is 50% (5 near blocks); current is 9 => needs to free 4 blocks => exactly blocks 3,4,5,6!
    REQUIRE(ops.size() == 4u);
    CHECK(ops[0].src_block == mgr.full_block_table(1u)[3]);
    CHECK(ops[1].src_block == mgr.full_block_table(1u)[4]);
    CHECK(ops[2].src_block == mgr.full_block_table(1u)[5]);
    CHECK(ops[3].src_block == mgr.full_block_table(1u)[6]);
    for (const auto& op : ops) {
        CHECK_FALSE(op.in_place);
        CHECK(op.dst_block >= 0);
        CHECK(mgr.far_block_ref_count(op.dst_block) == 1u);
    }

    // Test abort rollback path first
    {
        const uint32_t far_free_before = mgr.free_far_full_blocks();
        ctrl.abort_downquant_batch(mgr, ops);
        CHECK(mgr.free_far_full_blocks() == far_free_before + 4u);
    }

    // Re-plan and commit!
    auto plan2 = ctrl.plan_downquant_batch(mgr);
    REQUIRE(plan2.ok());
    REQUIRE(plan2.value().size() == 4u);
    const uint32_t near_free_before = mgr.stats().free_full_blocks;
    REQUIRE(ctrl.commit_downquant_batch(mgr, plan2.value()).ok());

    // 4 near F16 blocks were FREED back to the near pool!
    const auto st_after = mgr.stats();
    CHECK(st_after.free_full_blocks == near_free_before + 4u);
    CHECK(st_after.active_full_blocks == 5u);
    CHECK(st_after.active_far_full_blocks == 4u);
    CHECK(ctrl.stats().blocks_downquantized == 4u);
    CHECK(ctrl.stats().bytes_saved_estimate == 4u * ctrl.bytes_saved_per_block());
    CHECK(ctrl.stats().pressure_events >= 1u);
    CHECK(ctrl.stats().active_near_blocks == 5u);
    CHECK(ctrl.stats().active_far_blocks == 4u);
    CHECK_FALSE(ctrl.stats().under_pressure); // Hysteresis released at 50% <= 50%!

    // Verify block_table entries: 0,1,2 near; 3,4,5,6 encoded far; 7,8 near
    const auto bt1 = mgr.full_block_table(1u);
    REQUIRE(bt1.size() == 9u);
    CHECK(ctrl.block_tier(bt1[0]) == KvBlockTier::Near);
    CHECK(ctrl.block_tier(bt1[1]) == KvBlockTier::Near);
    CHECK(ctrl.block_tier(bt1[2]) == KvBlockTier::Near);
    CHECK(ctrl.block_tier(bt1[3]) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(bt1[4]) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(bt1[5]) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(bt1[6]) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(bt1[7]) == KvBlockTier::Near);
    CHECK(ctrl.block_tier(bt1[8]) == KvBlockTier::Near);

    std::vector<uint8_t> tiers;
    ctrl.build_block_tiers(bt1, tiers);
    REQUIRE(tiers.size() == 9u);
    CHECK(tiers[0] == 0u);
    CHECK(tiers[3] == 1u);
    CHECK(tiers[7] == 0u);

    // Fork seq 1 -> seq 3 (verifies far-block refcounting on fork, truncate, and free!)
    REQUIRE(mgr.fork_seq(1u, 3u).ok());
    CHECK(mgr.far_block_ref_count(decode_physical_block_id(bt1[3])) == 2u);
    CHECK(mgr.check_invariants());

    REQUIRE(mgr.truncate_seq(3u, 64u).ok()); // Keeps blocks 0..3; releases far blocks 4,5,6 from seq 3
    CHECK(mgr.far_block_ref_count(decode_physical_block_id(bt1[3])) == 2u);
    CHECK(mgr.far_block_ref_count(decode_physical_block_id(bt1[4])) == 1u);
    CHECK(mgr.check_invariants());

    // Unpin block 2 and verify invariants on full teardown
    REQUIRE(ctrl.unpin_near_block(pinned_blk).ok());
    CHECK_FALSE(ctrl.is_pinned_near(pinned_blk));
    REQUIRE(mgr.free_seq(1u).ok());
    REQUIRE(mgr.free_seq(2u).ok());
    REQUIRE(mgr.free_seq(3u).ok());
    CHECK(mgr.stats().active_full_blocks == 0u);
    CHECK(mgr.stats().active_far_full_blocks == 0u);
    CHECK(mgr.check_invariants());

    // Stats & reset_all check
    const auto st = mgr.stats();
    CHECK(st.total_far_full_blocks == 12u);
    CHECK(st.free_far_full_blocks == 12u);
    ctrl.reset_all();
    CHECK(ctrl.stats().blocks_downquantized == 0u);
    CHECK(ctrl.stats().pressure_events == 0u);
}

// ===========================================================================
// 3. ElasticKvController InPlace Mode & CPU Reference Mixed-Tier Attention
// ===========================================================================
TEST_CASE("WP2.3: ElasticKvController InPlace mode & cpu_reference_elastic_kv_attention") {
    auto kv_cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/8u, /*far_blocks=*/0u);
    CHECK_FALSE(kv_cfg.has_far_full_pool());
    auto mgr_res = PagedKvManager::create(kv_cfg);
    REQUIRE(mgr_res.ok());
    auto mgr = std::move(mgr_res.value());

    ElasticKvConfig ecfg{};
    ecfg.enabled                = true;
    ecfg.mode                   = ElasticKvMode::InPlace;
    ecfg.near_k_dtype           = KvDtype::F16;
    ecfg.near_v_dtype           = KvDtype::F16;
    ecfg.far_k_dtype            = KvDtype::Q6;
    ecfg.far_v_dtype            = KvDtype::Q4;
    ecfg.near_window_tokens     = 32u;
    ecfg.pressure_trigger_ratio = 0.75f;
    ecfg.pressure_target_ratio  = 0.50f;
    ecfg.max_ops_per_step       = 2u;

    auto ctrl_res = ElasticKvController::create(ecfg, 8u, 2u, 2u, 64u);
    REQUIRE(ctrl_res.ok());
    auto ctrl = std::move(ctrl_res.value());

    // Allocate 6 blocks (96 tokens = 75% => triggers pressure; blocks 0..3 eligible, capped at 2 by max_ops_per_step)
    REQUIRE(mgr.allocate_slots(1u, 96u).ok());
    auto plan = ctrl.plan_downquant_batch(mgr);
    REQUIRE(plan.ok());
    REQUIRE(plan.value().size() == 2u);
    CHECK(plan.value()[0].in_place);
    CHECK(plan.value()[0].src_block == plan.value()[0].dst_block);
    REQUIRE(ctrl.commit_downquant_batch(mgr, plan.value()).ok());
    CHECK(ctrl.block_tier(plan.value()[0].src_block) == KvBlockTier::Far);
    CHECK(ctrl.block_tier(plan.value()[1].src_block) == KvBlockTier::Far);
    CHECK(ctrl.stats().active_far_blocks == 2u);
    CHECK(ctrl.stats().active_near_blocks == 4u);

    // Build block tiers for InPlace mode
    std::vector<uint8_t> tiers;
    ctrl.build_block_tiers(mgr.full_block_table(1u), tiers);
    REQUIRE(tiers.size() == 6u);
    CHECK(tiers[0] == 1u);
    CHECK(tiers[1] == 1u);
    CHECK(tiers[2] == 0u);

    // Near block reset returns it to Near tier
    ctrl.on_near_block_reset(plan.value()[0].src_block);
    CHECK(ctrl.block_tier(plan.value()[0].src_block) == KvBlockTier::Near);

    // CPU reference mixed-tier attention accuracy check vs pure F16
    constexpr uint32_t T         = 1u;
    constexpr uint32_t n_head_q  = 4u;
    constexpr uint32_t n_head_kv = 2u;
    constexpr uint32_t D         = 64u;
    constexpr uint32_t n_kv      = 64u; // 4 blocks: 0,1 far (Q6/Q4), 2,3 near (F16/F16)
    constexpr uint32_t n_blocks  = 4u;

    const size_t near_k_blk_b = kv_block_bytes(KvDtype::F16, n_head_kv, D);
    const size_t near_v_blk_b = kv_block_bytes(KvDtype::F16, n_head_kv, D);
    const size_t far_k_blk_b  = kv_block_bytes(KvDtype::Q6, n_head_kv, D);
    const size_t far_v_blk_b  = kv_block_bytes(KvDtype::Q4, n_head_kv, D);

    std::vector<uint8_t> pure_k_f16(n_blocks * near_k_blk_b, 0u);
    std::vector<uint8_t> pure_v_f16(n_blocks * near_v_blk_b, 0u);
    std::vector<uint8_t> far_k_pool(2u * far_k_blk_b, 0u);
    std::vector<uint8_t> far_v_pool(2u * far_v_blk_b, 0u);
    std::vector<uint8_t> inplace_k(n_blocks * near_k_blk_b, 0u);
    std::vector<uint8_t> inplace_v(n_blocks * near_v_blk_b, 0u);

    uint32_t rng = 0x13579BDFu;
    auto next_f = [&]() {
        rng ^= rng << 13u;
        rng ^= rng >> 17u;
        rng ^= rng << 5u;
        return (static_cast<int32_t>(rng % 2001u) - 1000) * 0.001f;
    };

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        for (uint32_t h = 0u; h < n_head_kv; ++h) {
            for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
                std::vector<float> kv(D), vv(D);
                for (uint32_t d = 0u; d < D; ++d) {
                    kv[d] = next_f();
                    vv[d] = next_f();
                }
                const size_t f16_hb = kv_head_block_bytes(KvDtype::F16, D);
                const size_t fk_hb  = kv_head_block_bytes(KvDtype::Q6, D);
                const size_t fv_hb  = kv_head_block_bytes(KvDtype::Q4, D);

                REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, D, b, h, t, kv, pure_k_f16).ok());
                REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, D, b, h, t, vv, pure_v_f16).ok());

                if (b < 2u) {
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::Q6, n_head_kv, D, b, h, t, kv, far_k_pool).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::Q4, n_head_kv, D, b, h, t, vv, far_v_pool).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::Q6, 1u, D, 0u, 0u, t, kv,
                        std::span<uint8_t>(inplace_k.data() + b * near_k_blk_b + h * f16_hb, fk_hb)).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::Q4, 1u, D, 0u, 0u, t, vv,
                        std::span<uint8_t>(inplace_v.data() + b * near_v_blk_b + h * f16_hb, fv_hb)).ok());
                } else {
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, D, b, h, t, kv, inplace_k).ok());
                    REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, n_head_kv, D, b, h, t, vv, inplace_v).ok());
                }
            }
        }
    }

    std::vector<uint16_t> q_f16(T * n_head_q * D);
    std::vector<uint16_t> gate_f16(T * n_head_q * D);
    for (size_t i = 0u; i < q_f16.size(); ++i) {
        q_f16[i]    = f32_to_f16(next_f());
        gate_f16[i] = f32_to_f16(next_f());
    }

    const std::vector<int32_t> pure_bt  = {0, 1, 2, 3};
    const std::vector<int32_t> dual_bt  = {encode_far_block_id(0), encode_far_block_id(1), 2, 3};
    const std::vector<uint8_t> ip_tiers = {1u, 1u, 0u, 0u};

    std::vector<float> out_pure(T * n_head_q * D, 0.0f);
    std::vector<float> out_dual(T * n_head_q * D, 0.0f);
    std::vector<float> out_ip(T * n_head_q * D, 0.0f);

    REQUIRE(cpu_reference_elastic_kv_attention(
        q_f16, pure_k_f16, pure_v_f16, {}, {}, gate_f16, pure_bt, {},
        T, n_head_q, n_head_kv, D, n_kv, n_kv - 1u, 0u, 0.0f, true,
        KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out_pure).ok());

    REQUIRE(cpu_reference_elastic_kv_attention(
        q_f16, pure_k_f16, pure_v_f16, far_k_pool, far_v_pool, gate_f16, dual_bt, {},
        T, n_head_q, n_head_kv, D, n_kv, n_kv - 1u, 0u, 0.0f, true,
        KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out_dual).ok());

    REQUIRE(cpu_reference_elastic_kv_attention(
        q_f16, inplace_k, inplace_v, {}, {}, gate_f16, pure_bt, ip_tiers,
        T, n_head_q, n_head_kv, D, n_kv, n_kv - 1u, 0u, 0.0f, true,
        KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out_ip).ok());

    CHECK(cosine_similarity(out_pure, out_dual) >= 0.998);
    CHECK(cosine_similarity(out_dual, out_ip) >= 0.999999);
}

// ===========================================================================
// 4. Clean-Room LoRA Tensor Name Parsing, CLI Parsing & GGUF Roundtrip
// ===========================================================================
TEST_CASE("WP2.3: LoRA tensor name parser, CLI spec parser, synthetic GGUF writer & loader") {
    // ProjectionKind name checks for new M2 entries
    CHECK(projection_kind_name(ProjectionKind::SsmIn) == "ssm_in");
    CHECK(projection_kind_name(ProjectionKind::SsmOut) == "ssm_out");
    CHECK(projection_kind_name(ProjectionKind::MoeUp) == "ffn_up_shexp");
    CHECK(projection_kind_name(ProjectionKind::MoeDown) == "ffn_down_shexp");
    CHECK(projection_kind_name(ProjectionKind::TokenEmbd) == "token_embd");

    // Valid tensor names across all 14 ProjectionKinds
    struct NameCase {
        const char*    name;
        uint32_t       layer;
        ProjectionKind proj;
        bool           is_b;
    };
    const std::array<NameCase, 16> cases = {{
        {"blk.0.attn_q.weight.lora_a", 0u, ProjectionKind::AttnQ, false},
        {"blk.0.attn_q.weight.lora_b", 0u, ProjectionKind::AttnQ, true},
        {"blk.3.attn_k.weight.lora_a", 3u, ProjectionKind::AttnK, false},
        {"blk.3.attn_v.weight.lora_b", 3u, ProjectionKind::AttnV, true},
        {"blk.5.attn_gate.weight.lora_a", 5u, ProjectionKind::AttnGate, false},
        {"blk.5.attn_output.weight.lora_b", 5u, ProjectionKind::AttnO, true},
        {"blk.7.ffn_gate.weight.lora_a", 7u, ProjectionKind::FfnGate, false},
        {"blk.7.ffn_up.weight.lora_b", 7u, ProjectionKind::FfnUp, true},
        {"blk.7.ffn_down.weight.lora_a", 7u, ProjectionKind::FfnDown, false},
        {"blk.12.ssm_in.weight.lora_a", 12u, ProjectionKind::SsmIn, false},
        {"blk.12.ssm_out.weight.lora_b", 12u, ProjectionKind::SsmOut, true},
        {"blk.14.ffn_up_shexp.weight.lora_a", 14u, ProjectionKind::MoeUp, false},
        {"blk.14.ffn_down_shexp.weight.lora_b", 14u, ProjectionKind::MoeDown, true},
        {"output.weight.lora_b", 0u, ProjectionKind::LmHead, true},
        {"token_embd.weight.lora_a", 0u, ProjectionKind::TokenEmbd, false},
        {"token_embd.weight.lora_b", 0u, ProjectionKind::TokenEmbd, true},
    }};
    for (const auto& c : cases) {
        const auto p = parse_lora_tensor_name(c.name);
        REQUIRE(p.has_value());
        CHECK(p->layer_idx == c.layer);
        CHECK(p->proj == c.proj);
        CHECK(p->is_b == c.is_b);
    }

    // Invalid tensor names
    CHECK_FALSE(parse_lora_tensor_name("").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk.0.attn_q.weight").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk.abc.attn_q.weight.lora_a").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk..attn_q.weight.lora_a").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk.0.unknown_proj.weight.lora_a").has_value());
    CHECK_FALSE(parse_lora_tensor_name("token_embd_extra.weight.lora_a").has_value());
    CHECK_FALSE(parse_lora_tensor_name("blk.999999999999.attn_q.weight.lora_a").has_value());

    // CLI spec parser (id=path[:scale] AND bare path[:scale], Unix + Windows drive letters)
    {
        auto r1 = parse_lora_cli_spec("code=/models/code-lora.gguf");
        REQUIRE(r1.ok());
        CHECK(r1.value().id == "code");
        CHECK(r1.value().path == std::filesystem::path("/models/code-lora.gguf"));
        CHECK(r1.value().scale == doctest::Approx(1.0f));

        auto r2 = parse_lora_cli_spec("style=C:\\models\\style.gguf:0.75");
        REQUIRE(r2.ok());
        CHECK(r2.value().id == "style");
        CHECK(r2.value().path == std::filesystem::path("C:\\models\\style.gguf"));
        CHECK(r2.value().scale == doctest::Approx(0.75f));

        auto r3 = parse_lora_cli_spec("win=C:\\adapters\\my.gguf");
        REQUIRE(r3.ok());
        CHECK(r3.value().id == "win");
        CHECK(r3.value().path == std::filesystem::path("C:\\adapters\\my.gguf"));
        CHECK(r3.value().scale == doctest::Approx(1.0f));

        // Bare path[:scale] derives id from filename stem (Windows drive-letter safe!)
        auto r4 = parse_lora_cli_spec("C:\\models\\my-lora.gguf:0.8");
        REQUIRE(r4.ok());
        CHECK(r4.value().id == "my-lora");
        CHECK(r4.value().path == std::filesystem::path("C:\\models\\my-lora.gguf"));
        CHECK(r4.value().scale == doctest::Approx(0.8f));

        auto r5 = parse_lora_cli_spec("C:\\models\\plain-lora.gguf");
        REQUIRE(r5.ok());
        CHECK(r5.value().id == "plain-lora");
        CHECK(r5.value().path == std::filesystem::path("C:\\models\\plain-lora.gguf"));
        CHECK(r5.value().scale == doctest::Approx(1.0f));

        auto r6 = parse_lora_cli_spec("/models/runs/r=16/ablit.gguf:0.65");
        REQUIRE(r6.ok());
        CHECK(r6.value().id == "ablit");
        CHECK(r6.value().path == std::filesystem::path("/models/runs/r=16/ablit.gguf"));
        CHECK(r6.value().scale == doctest::Approx(0.65f));

        CHECK_FALSE(parse_lora_cli_spec("").ok());
        CHECK_FALSE(parse_lora_cli_spec("/").ok());
        CHECK_FALSE(parse_lora_cli_spec(".").ok());
        CHECK_FALSE(parse_lora_cli_spec("..").ok());
        CHECK_FALSE(parse_lora_cli_spec("C:\\models\\").ok());
        CHECK_FALSE(parse_lora_cli_spec("=path.gguf").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=path.gguf:").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=path.gguf:-0.5").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=path.gguf:150.0").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=path.gguf:abc").ok());
    }

    // Synthetic LoRA GGUF roundtrip across F32, F16, and BF16 tensors
    InMemFs fs;
    SyntheticLoraSpec sspec{};
    sspec.name         = "UnitTest-LoRA";
    sspec.architecture = "muse-glimmer";
    sspec.alpha        = 16.0f;
    sspec.pairs        = {
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 32u, 64u, 8u, GgufQuantType::F32, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::AttnO, 64u, 32u, 4u, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{1u, ProjectionKind::FfnDown, 48u, 32u, 8u, GgufQuantType::BF16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::LmHead, 32u, 40u, 4u, GgufQuantType::F16, {}, {}},
    };
    const std::filesystem::path lora_path = "mem/test_lora.gguf";
    REQUIRE(write_synthetic_lora_gguf(lora_path, sspec, &fs).ok());

    auto loaded = load_lora_adapter_host(lora_path, "adapter_a", 1.0f, &fs);
    REQUIRE(loaded.ok());
    CHECK(loaded.value().spec.id == "adapter_a");
    CHECK(loaded.value().spec.name == "UnitTest-LoRA");
    CHECK(loaded.value().spec.architecture == "muse-glimmer");
    CHECK(loaded.value().spec.alpha == doctest::Approx(16.0f));
    CHECK(loaded.value().spec.max_rank == 8u);
    CHECK(loaded.value().pairs.size() == 4u);
    CHECK(loaded.value().effective_scale(8u, 0.5f) == doctest::Approx(1.0f));
    REQUIRE(loaded.value().find(0u, ProjectionKind::AttnQ) != nullptr);
    CHECK(loaded.value().find(0u, ProjectionKind::AttnQ)->in_dim == 32u);
    CHECK(loaded.value().find(0u, ProjectionKind::AttnQ)->out_dim == 64u);
    CHECK(loaded.value().find(0u, ProjectionKind::AttnQ)->rank == 8u);
    CHECK(loaded.value().find(99u, ProjectionKind::AttnQ) == nullptr);

    // Corrupt / bad scale / empty spec rejection
    CHECK_FALSE(load_lora_adapter_host(lora_path, "bad", -1.0f, &fs).ok());
    CHECK_FALSE(load_lora_adapter_host("mem/missing.gguf", "bad", 1.0f, &fs).ok());
    {
        auto& bytes = fs.mutable_bytes("mem/corrupt.gguf");
        bytes = {0x47, 0x47, 0x55, 0x46, 0x00, 0x00};
        CHECK_FALSE(load_lora_adapter_host("mem/corrupt.gguf", "bad", 1.0f, &fs).ok());
    }
    {
        SyntheticLoraSpec empty_s{};
        CHECK_FALSE(write_synthetic_lora_gguf("mem/empty.gguf", empty_s, &fs).ok());
    }
    {
        SyntheticLoraSpec bad_q = sspec;
        bad_q.pairs[0].qtype = GgufQuantType::Q4_K;
        CHECK_FALSE(write_synthetic_lora_gguf("mem/badq.gguf", bad_q, &fs).ok());
    }
}

// ===========================================================================
// 5. LoraRegistry & Exact Multi-Adapter Linear Composition + TP Row Slicing
// ===========================================================================
TEST_CASE("WP2.3: LoraRegistry & lora_reference_cpu multi-adapter composition + TP row slicing") {
    InMemFs fs;
    // Adapter 1: rank=2, alpha=4.0 (alpha/rank = 2.0), in_dim=4, out_dim=6
    SyntheticLoraSpec s1{};
    s1.alpha = 4.0f;
    SyntheticLoraPairSpec p1{};
    p1.layer_idx = 0u;
    p1.proj      = ProjectionKind::AttnQ;
    p1.in_dim    = 4u;
    p1.out_dim   = 6u;
    p1.rank      = 2u;
    p1.qtype     = GgufQuantType::F32;
    p1.a_f32     = {1.0f, 0.5f, -0.5f, 0.25f,
                    0.0f, 1.0f,  0.5f, -0.5f};
    p1.b_f32     = {1.0f, 0.0f,
                    0.0f, 1.0f,
                    0.5f, 0.5f,
                    -0.5f, 0.25f,
                    0.25f, -0.5f,
                    1.0f, -1.0f};
    s1.pairs = {p1};
    REQUIRE(write_synthetic_lora_gguf("mem/a1.gguf", s1, &fs).ok());

    // Adapter 2: rank=2, alpha=2.0 (alpha/rank = 1.0), same shape
    SyntheticLoraSpec s2{};
    s2.alpha = 2.0f;
    SyntheticLoraPairSpec p2 = p1;
    p2.qtype = GgufQuantType::F16;
    p2.a_f32 = {0.5f, -0.25f, 0.25f, 1.0f,
                -0.5f, 0.5f,  1.0f, 0.0f};
    p2.b_f32 = {0.25f, 0.5f,
                -0.5f, 0.5f,
                1.0f,  0.0f,
                0.0f, -1.0f,
                0.5f,  0.5f,
                -0.25f, 0.75f};
    s2.pairs = {p2};
    REQUIRE(write_synthetic_lora_gguf("mem/a2.gguf", s2, &fs).ok());

    LoraRegistry reg;
    REQUIRE(reg.load_from_gguf("mem/a1.gguf", "a1", 1.0f, &fs).ok());
    REQUIRE(reg.load_from_gguf("mem/a2.gguf", "a2", 1.0f, &fs).ok());
    CHECK(reg.size() == 2u);
    CHECK(reg.max_rank() == 2u);
    CHECK(reg.has_adapter("a1"));
    CHECK(reg.list_ids() == std::vector<std::string>{"a1", "a2"});

    // Duplicate registration rejected
    CHECK_FALSE(reg.load_from_gguf("mem/a1.gguf", "a1", 1.0f, &fs).ok());

    // Validation errors
    const std::array<ActiveLoraRef, 1> bad_unknown = {ActiveLoraRef{"missing", 1.0f}};
    CHECK_FALSE(reg.validate_active_adapters(bad_unknown).ok());
    const std::array<ActiveLoraRef, 1> bad_empty = {ActiveLoraRef{"", 1.0f}};
    CHECK_FALSE(reg.validate_active_adapters(bad_empty).ok());
    const std::array<ActiveLoraRef, 1> bad_scale = {ActiveLoraRef{"a1", -0.5f}};
    CHECK_FALSE(reg.validate_active_adapters(bad_scale).ok());

    // Input x [T=2, in_dim=4]
    const std::vector<float> x_f32 = {
        1.0f, -2.0f, 0.5f, 1.5f,
        -0.5f, 1.0f, 2.0f, -1.0f,
    };
    std::vector<uint16_t> x_f16(x_f32.size());
    for (size_t i = 0u; i < x_f32.size(); ++i) {
        x_f16[i] = f32_to_f16(x_f32[i]);
    }

    const std::array<ActiveLoraRef, 2> both = {
        ActiveLoraRef{"a1", 0.5f},
        ActiveLoraRef{"a2", 0.75f},
    };
    const std::array<ActiveLoraRef, 1> only1 = {both[0]};
    const std::array<ActiveLoraRef, 1> only2 = {both[1]};

    std::vector<float> y1(2u * 6u, 0.0f);
    std::vector<float> y2(2u * 6u, 0.0f);
    std::vector<float> y_both(2u * 6u, 0.0f);
    std::vector<uint16_t> y_both_f16(2u * 6u, 0u);

    REQUIRE(lora_reference_cpu(reg, only1, 0u, ProjectionKind::AttnQ, x_f16, y1, {}, 2u, 4u, 6u, 0u).ok());
    REQUIRE(lora_reference_cpu(reg, only2, 0u, ProjectionKind::AttnQ, x_f16, y2, {}, 2u, 4u, 6u, 0u).ok());
    REQUIRE(lora_reference_cpu(reg, both, 0u, ProjectionKind::AttnQ, x_f16, y_both, y_both_f16, 2u, 4u, 6u, 0u).ok());

    // Linearity: y_both == y1 + y2
    for (size_t i = 0u; i < y_both.size(); ++i) {
        CHECK(y_both[i] == doctest::Approx(y1[i] + y2[i]).epsilon(1e-5f));
        CHECK(f16_to_f32(y_both_f16[i]) == doctest::Approx(y_both[i]).epsilon(5e-3f));
    }

    // TP row slicing: rank0 gets rows [0..3), rank1 gets rows [3..6)
    std::vector<float> y_r0(2u * 3u, 0.0f);
    std::vector<float> y_r1(2u * 3u, 0.0f);
    REQUIRE(lora_reference_cpu(reg, both, 0u, ProjectionKind::AttnQ, x_f16, y_r0, {}, 2u, 4u, 3u, 0u).ok());
    REQUIRE(lora_reference_cpu(reg, both, 0u, ProjectionKind::AttnQ, x_f16, y_r1, {}, 2u, 4u, 3u, 3u).ok());
    for (uint32_t t = 0u; t < 2u; ++t) {
        for (uint32_t c = 0u; c < 3u; ++c) {
            CHECK(y_r0[t * 3u + c] == doctest::Approx(y_both[t * 6u + c]).epsilon(1e-6f));
            CHECK(y_r1[t * 3u + c] == doctest::Approx(y_both[t * 6u + 3u + c]).epsilon(1e-6f));
        }
    }

    // Out-of-bounds TP slice rejected
    CHECK_FALSE(lora_reference_cpu(reg, both, 0u, ProjectionKind::AttnQ, x_f16, y_r1, {}, 2u, 4u, 4u, 4u).ok());
    // Unmatched layer is a clean no-op
    std::vector<float> untouched(2u * 6u, 3.25f);
    REQUIRE(lora_reference_cpu(reg, both, 9u, ProjectionKind::AttnQ, x_f16, untouched, {}, 2u, 4u, 6u, 0u).ok());
    CHECK(untouched[0] == doctest::Approx(3.25f));

    CHECK(reg.unregister_adapter("a2"));
    CHECK_FALSE(reg.unregister_adapter("a2"));
    CHECK(reg.size() == 1u);
    reg.clear();
    CHECK(reg.empty());
}

// ===========================================================================
// 6. Server Protocol JSON `"lora"` Parsing & Scheduler Per-Request Wiring
// ===========================================================================
TEST_CASE("WP2.3: Server OpenAI JSON 'lora' parsing & Scheduler per-request LoRA binding") {
    RuntimeConfigSnapshot rc{};

    // Single string adapter ID in /v1/chat/completions
    {
        nlohmann::json body = {
            {"model", "muse"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"lora", "code-v1"},
        };
        auto req = parse_openai_chat_request(body, rc, "muse");
        REQUIRE(req.ok());
        REQUIRE(req.value().lora_adapters.size() == 1u);
        CHECK(req.value().lora_adapters[0].adapter_id == "code-v1");
        CHECK(req.value().lora_adapters[0].scale == doctest::Approx(1.0f));
    }

    // Array of {id, scale} in /v1/completions (with default scale on second entry)
    {
        nlohmann::json body = {
            {"model", "muse"},
            {"prompt", "hello"},
            {"lora", nlohmann::json::array({
                {{"id", "style"}, {"scale", 0.6}},
                {{"id", "domain"}}
            })},
        };
        auto req = parse_openai_completions_request(body, rc, "muse");
        REQUIRE(req.ok());
        REQUIRE(req.value().lora_adapters.size() == 2u);
        CHECK(req.value().lora_adapters[0].adapter_id == "style");
        CHECK(req.value().lora_adapters[0].scale == doctest::Approx(0.6f));
        CHECK(req.value().lora_adapters[1].adapter_id == "domain");
        CHECK(req.value().lora_adapters[1].scale == doctest::Approx(1.0f));
    }

    // Empty array is valid no-op
    {
        nlohmann::json body = {
            {"model", "muse"},
            {"prompt", "hello"},
            {"lora", nlohmann::json::array()},
        };
        auto req = parse_openai_completions_request(body, rc, "muse");
        REQUIRE(req.ok());
        CHECK(req.value().lora_adapters.empty());
    }

    // Invalid payloads rejected with InvalidArgument (HTTP 400)
    auto expect_bad = [&](const nlohmann::json& lora_val) {
        nlohmann::json body = {
            {"model", "muse"},
            {"prompt", "hello"},
            {"lora", lora_val},
        };
        auto req = parse_openai_completions_request(body, rc, "muse");
        CHECK_FALSE(req.ok());
        CHECK(req.error_code() == ErrorCode::InvalidArgument);
    };
    expect_bad("");
    expect_bad(123);
    expect_bad(nlohmann::json::object({{"id", "x"}}));
    expect_bad(nlohmann::json::array({"not_an_object"}));
    expect_bad(nlohmann::json::array({{{"scale", 1.0}}}));
    expect_bad(nlohmann::json::array({{{"id", ""}}}));
    expect_bad(nlohmann::json::array({{{"id", "a"}, {"scale", "bad"}}}));
    expect_bad(nlohmann::json::array({{{"id", "a"}, {"scale", -0.1}}}));
    expect_bad(nlohmann::json::array({{{"id", "a"}, {"scale", 150.0}}}));

    // Live ServerScheduler CPU test verifying active LoRA binding, graph reset on switch, and HTTP 400 on unknown ID
    InMemFs fs;
    SyntheticLoraSpec s{};
    s.alpha = 8.0f;
    s.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 16u, 16u, 4u, GgufQuantType::F16, {}, {}}};
    REQUIRE(write_synthetic_lora_gguf("mem/code.gguf", s, &fs).ok());
    REQUIRE(write_synthetic_lora_gguf("mem/chat.gguf", s, &fs).ok());

    auto lora_hook = std::make_shared<LoraHook>();
    REQUIRE(lora_hook->registry().load_from_gguf("mem/code.gguf", "code", 1.0f, &fs).ok());
    REQUIRE(lora_hook->registry().load_from_gguf("mem/chat.gguf", "chat", 1.0f, &fs).ok());

    auto tok = make_minimal_tokenizer();
    const int32_t eos_tok = tok.eos_token_id();
    auto runner_owned = std::make_unique<LoraRecordingRunner>(lora_hook, eos_tok);
    auto* runner_ptr  = runner_owned.get();

    RuntimeConfigStore rt_store(rc);
    UnitFakeClock clk;
    SchedulerConfig scfg{};
    scfg.model_id            = "mock-lora-muse";
    scfg.num_slots           = 2u;
    scfg.enable_prompt_cache = false;

    ServerScheduler sched(
        scfg,
        std::move(runner_owned),
        nullptr,
        std::move(tok),
        ChatTemplateEngine{},
        &rt_store,
        &clk,
        nullptr,
        nullptr,
        nullptr,
        {},
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        lora_hook);
    CHECK(sched.registered_lora_ids() == std::vector<std::string>{"chat", "code"});
    sched.start();

    // 1. Unknown LoRA ID rejected cleanly with InvalidArgument (HTTP 400)
    {
        InferenceRequest req{};
        req.protocol      = ApiProtocol::OpenAiCompletions;
        req.is_chat       = false;
        req.raw_prompt    = "test";
        req.max_tokens    = 4u;
        req.lora_adapters = {ActiveLoraRef{"nonexistent", 1.0f}};
        auto res = sched.submit(std::move(req)).wait_for_result();
        CHECK_FALSE(res.ok());
        CHECK(res.error_code() == ErrorCode::InvalidArgument);
    }

    // 2. Valid request with adapter "code" binds "code" and resets graphs once
    {
        InferenceRequest req{};
        req.protocol      = ApiProtocol::OpenAiCompletions;
        req.is_chat       = false;
        req.raw_prompt    = "hello";
        req.max_tokens    = 4u;
        req.lora_adapters = {ActiveLoraRef{"code", 0.8f}};
        auto res = sched.submit(std::move(req)).wait_for_result();
        REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    }

    // 3. Second request with SAME adapter "code" @ 0.8f incurs ZERO extra reset_graphs()
    const uint32_t resets_after_first = runner_ptr->reset_graphs_calls.load();
    CHECK(resets_after_first == 1u);
    {
        InferenceRequest req{};
        req.protocol      = ApiProtocol::OpenAiCompletions;
        req.is_chat       = false;
        req.raw_prompt    = "world";
        req.max_tokens    = 4u;
        req.lora_adapters = {ActiveLoraRef{"code", 0.8f}};
        auto res = sched.submit(std::move(req)).wait_for_result();
        REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    }
    CHECK(runner_ptr->reset_graphs_calls.load() == resets_after_first);

    // 4. Request with empty adapter list clears active LoRA and resets graphs cleanly
    {
        InferenceRequest req{};
        req.protocol   = ApiProtocol::OpenAiCompletions;
        req.is_chat    = false;
        req.raw_prompt = "plain";
        req.max_tokens = 4u;
        auto res = sched.submit(std::move(req)).wait_for_result();
        REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    }
    CHECK(runner_ptr->reset_graphs_calls.load() == resets_after_first + 1u);

    sched.stop();

    const auto calls = runner_ptr->snapshot_calls();
    REQUIRE(calls.size() >= 6u);
    CHECK(calls[0].adapters == std::vector<ActiveLoraRef>{ActiveLoraRef{"code", 0.8f}});
    CHECK(calls.back().adapters.empty());
}

// ===========================================================================
// 7. Comprehensive Zone 1 Edge-Case & Error-Branch Coverage
// ===========================================================================
TEST_CASE("WP2.3: Zone 1 Elastic KV, PagedKvManager far-tier, LoRA & Scheduler edge cases") {
    // 7a. PagedKvManager far-tier error branches & edge cases
    {
        auto cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/4u, /*far_blocks=*/2u);
        auto mgr_res = PagedKvManager::create(cfg);
        REQUIRE(mgr_res.ok());
        auto mgr = std::move(mgr_res.value());

        CHECK(mgr.total_far_full_blocks() == 2u);
        CHECK(mgr.free_far_full_blocks() == 2u);
        CHECK(mgr.is_far_block_free(-1));
        CHECK(mgr.is_far_block_free(99));
        CHECK(mgr.far_block_ref_count(-1) == 0u);
        CHECK(mgr.far_block_ref_count(99) == 0u);
        CHECK_FALSE(mgr.retain_far_block(-1).ok());
        CHECK_FALSE(mgr.retain_far_block(0).ok()); // still free
        CHECK_FALSE(mgr.release_far_block(-1).ok());
        CHECK_FALSE(mgr.release_far_block(0).ok()); // active_refs == 0

        auto f0 = mgr.acquire_far_block();
        auto f1 = mgr.acquire_far_block();
        REQUIRE(f0.ok());
        REQUIRE(f1.ok());
        CHECK_FALSE(mgr.is_far_block_free(f0.value()));
        // Far pool exhausted => OOM
        CHECK(mgr.acquire_far_block().error_code() == ErrorCode::OutOfMemory);
        REQUIRE(mgr.retain_far_block(f0.value()).ok());
        CHECK(mgr.far_block_ref_count(f0.value()) == 2u);
        REQUIRE(mgr.release_far_block(f0.value()).ok());
        CHECK(mgr.far_block_ref_count(f0.value()) == 1u);
        // Invalid migrate_full_block_to_far calls
        CHECK_FALSE(mgr.migrate_full_block_to_far(-1, f0.value()).ok());
        CHECK_FALSE(mgr.migrate_full_block_to_far(0, -1).ok());
        CHECK_FALSE(mgr.migrate_full_block_to_far(0, f0.value()).ok()); // near block 0 is free

        REQUIRE(mgr.release_far_block(f0.value()).ok());
        REQUIRE(mgr.release_far_block(f1.value()).ok());
        CHECK(mgr.free_far_full_blocks() == 2u);

        // Invalid far dtype config in PagedKvConfig::validate()
        auto bad_cfg = cfg;
        bad_cfg.far_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(bad_cfg.validate().ok());
        auto bad_cfg2 = cfg;
        bad_cfg2.far_v_dtype = KvDtype::Unknown;
        CHECK_FALSE(bad_cfg2.validate().ok());
    }

    // 7b. ElasticKvController disabled/error branches & launch wrapper parameter validation
    {
        auto cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/4u, /*far_blocks=*/2u);
        auto mgr = PagedKvManager::create(cfg).value();

        ElasticKvConfig disabled_cfg{};
        disabled_cfg.enabled = false;
        auto dctrl = ElasticKvController::create(disabled_cfg, 4u, 2u, 2u, 64u);
        REQUIRE(dctrl.ok());
        CHECK_FALSE(dctrl.value().enabled());
        CHECK_FALSE(dctrl.value().evaluate_pressure(mgr));
        CHECK(dctrl.value().plan_downquant_batch(mgr).value().empty());
        CHECK(dctrl.value().block_tier(-1) == KvBlockTier::Near);
        CHECK(dctrl.value().block_tier(999) == KvBlockTier::Near);
        CHECK_FALSE(dctrl.value().is_pinned_near(-1));
        CHECK_FALSE(dctrl.value().is_pinned_near(999));

        const std::array<ElasticDownquantOp, 1> bad_op = {ElasticDownquantOp{999, 0, 0u, 1u, true}};
        CHECK_FALSE(dctrl.value().commit_downquant_batch(mgr, bad_op).ok());

        // Scratch bytes helper edge cases
        CHECK(elastic_kv_attention_required_scratch_bytes(0u, 4u, 64u, 1024u) == 0u);
        CHECK(elastic_kv_attention_required_scratch_bytes(1u, 4u, 64u, 64u) == 0u);
        CHECK(elastic_kv_attention_required_scratch_bytes(1u, 4u, 64u, 1024u) > 0u);
        CHECK(elastic_kv_attention_required_scratch_bytes(1u, 4u, 64u, 64u, 4u) > 0u);

        // Launcher validation errors (returns before touching GPU)
        valinor::engine::runtime::HipStream dummy_stream{};
        ElasticKvDownquantParams dp{};
        CHECK(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // num_pairs == 0 no-op
        dp.num_pairs = 1u;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // null pairs_dev
        const ElasticBlockPair dummy_pair{0, 0};
        uint8_t dummy_byte = 0u;
        dp.pairs_dev = &dummy_pair;
        dp.n_head_kv = 2u;
        dp.head_dim  = 64u;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // both pools null
        dp.near_k_pool  = &dummy_byte;
        dp.near_k_dtype = KvDtype::Q4;
        dp.far_k_dtype  = KvDtype::Q6;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // invalid K target
        dp.near_k_dtype = KvDtype::F16;
        dp.far_k_dtype  = KvDtype::Q6;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // null far_k_pool in dual-tier
        dp.far_k_pool   = &dummy_byte;
        dp.near_v_pool  = &dummy_byte;
        dp.near_v_dtype = KvDtype::Q4;
        dp.far_v_dtype  = KvDtype::Q8;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // invalid V target
        dp.near_v_dtype = KvDtype::F16;
        dp.far_v_dtype  = KvDtype::Q4;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok()); // null far_v_pool in dual-tier

        ElasticKvAttentionParams ap{};
        CHECK(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // T == 0 no-op
        ap.T = 1u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // missing buffers
        float dummy_f = 0.0f;
        ap.q_f16       = &dummy_byte;
        ap.near_k_pool = &dummy_byte;
        ap.near_v_pool = &dummy_byte;
        ap.out_f32     = &dummy_f;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // missing bt & step_params
        const int32_t dummy_bt = 0;
        ap.block_table_dev = &dummy_bt;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // invalid head geometry
        ap.n_head_q  = 4u;
        ap.n_head_kv = 2u;
        ap.head_dim  = 64u;
        ap.far_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // invalid dtype
        ap.far_k_dtype         = KvDtype::Q6;
        ap.n_kv                = 1024u;
        ap.num_splits_override = 4u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok()); // split scratch too small

        // cpu_reference_elastic_kv_attention error branches
        std::vector<float> tiny_out(4u, 0.0f);
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            {}, {}, {}, {}, {}, {}, {}, {}, 0u, 2u, 2u, 64u, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, tiny_out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            {}, {}, {}, {}, {}, {}, {}, {}, 1u, 2u, 2u, 64u, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, tiny_out).ok());
    }

    // 7c. LoraRegistry & LoraHook error paths + Scheduler without LoraHook rejection
    {
        LoraRegistry reg;
        LoraAdapterWeights bad_empty_id{};
        CHECK_FALSE(reg.register_adapter(bad_empty_id).ok());
        bad_empty_id.spec.id = "empty_pairs";
        CHECK_FALSE(reg.register_adapter(bad_empty_id).ok());

        LoraHook hook;
        CHECK_FALSE(hook.has_active_adapters());
        CHECK_FALSE(hook.gpu_initialized());
        CHECK(hook.set_active_adapters({}).ok());
        const std::array<ActiveLoraRef, 1> unknown_a = {ActiveLoraRef{"nope", 1.0f}};
        CHECK_FALSE(hook.set_active_adapters(unknown_a).ok());
        CHECK_FALSE(hook.upload_adapter_to_gpu("nope").ok());

        // Scheduler with lora_hook == nullptr cleanly rejects request with lora_adapters (HTTP 400)
        RuntimeConfigSnapshot rc{};
        RuntimeConfigStore rt_store(rc);
        UnitFakeClock clk;
        auto tok = make_minimal_tokenizer();
        const int32_t eos_tok = tok.eos_token_id();
        auto runner_owned = std::make_unique<LoraRecordingRunner>(nullptr, eos_tok);
        SchedulerConfig scfg{};
        scfg.model_id            = "plain-muse";
        scfg.num_slots           = 1u;
        scfg.enable_prompt_cache = false;
        ServerScheduler sched(
            scfg,
            std::move(runner_owned),
            nullptr,
            std::move(tok),
            ChatTemplateEngine{},
            &rt_store,
            &clk);
        CHECK(sched.registered_lora_ids().empty());
        sched.start();

        InferenceRequest req{};
        req.protocol      = ApiProtocol::OpenAiCompletions;
        req.is_chat       = false;
        req.raw_prompt    = "hi";
        req.max_tokens    = 4u;
        req.lora_adapters = {ActiveLoraRef{"any", 1.0f}};
        auto res = sched.submit(std::move(req)).wait_for_result();
        CHECK_FALSE(res.ok());
        CHECK(res.error_code() == ErrorCode::InvalidArgument);

        sched.stop();
    }
}

// ===========================================================================
// 8. Exhaustive Zone 1 Branch Coverage for Elastic KV & Clean-Room LoRA Loader
// ===========================================================================
TEST_CASE("WP2.3: Exhaustive Zone 1 branch coverage for elastic_kv.cpp and lora_hook.cpp") {
    // --- 8A. Elastic KV remaining branches ---
    {
        // Invalid config passed to ElasticKvController::create + zero n_full_layers
        ElasticKvConfig bad_cfg{};
        bad_cfg.enabled      = true;
        bad_cfg.near_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(ElasticKvController::create(bad_cfg, 8u, 2u, 2u, 64u).ok());
        bad_cfg.near_k_dtype = KvDtype::F16;
        bad_cfg.far_k_dtype  = KvDtype::Unknown;
        CHECK_FALSE(ElasticKvController::create(bad_cfg, 8u, 2u, 2u, 64u).ok());
        bad_cfg.far_k_dtype  = KvDtype::Q6;
        CHECK_FALSE(ElasticKvController::create(bad_cfg, 8u, 0u, 2u, 64u).ok());

        // Split-KV scratch sizing with base_wgs >= 256 and n_head_q == 0
        CHECK(elastic_kv_attention_required_scratch_bytes(1u, 0u, 64u, 1024u) == 0u);
        CHECK(elastic_kv_attention_required_scratch_bytes(32u, 8u, 64u, 1024u) == 0u);

        // Two sequences both with blocks at pos 0 -> exercises tie-breaker (a.src_block < b.src_block),
        // pressure release via evaluate_pressure after free_seq, far-pool exhaustion break,
        // and out-of-range on_near_block_reset / pin / unpin / commit error branches.
        auto kv_cfg = make_elastic_kv_mgr_cfg(/*near_blocks=*/6u, /*far_blocks=*/1u);
        auto mgr    = PagedKvManager::create(kv_cfg).value();

        ElasticKvConfig ecfg{};
        ecfg.enabled                = true;
        ecfg.mode                   = ElasticKvMode::DualTierPool;
        ecfg.near_window_tokens     = 16u;
        ecfg.pressure_trigger_ratio = 0.80f;
        ecfg.pressure_target_ratio  = 0.50f;
        auto ctrl = ElasticKvController::create(ecfg, 6u, 2u, 2u, 64u).value();

        // Out-of-range reset & unpin when pin_refs == 0
        ctrl.on_near_block_reset(-1);
        ctrl.on_near_block_reset(999);
        REQUIRE(ctrl.unpin_near_block(0).ok()); // pin_refs already 0

        // Seq 1 gets 48 tokens (3 blocks), Seq 2 gets 48 tokens (3 blocks) => 6/6 = 100% util!
        // Both seq 1 block[0] and seq 2 block[0] have logical_pos == 0 (triggers tie-break sort!).
        // Only 1 far block exists => hits free_far_full_blocks() == 0 break!
        REQUIRE(mgr.allocate_slots(1u, 48u).ok());
        REQUIRE(mgr.allocate_slots(2u, 48u).ok());
        auto plan = ctrl.plan_downquant_batch(mgr);
        REQUIRE(plan.ok());
        REQUIRE(plan.value().size() == 1u);
        REQUIRE(ctrl.commit_downquant_batch(mgr, plan.value()).ok());
        // Still under pressure (5/6 > 0.50); free seq 2 so util drops to 2/6 <= 0.50 -> evaluate_pressure releases!
        CHECK(ctrl.stats().under_pressure);
        REQUIRE(mgr.free_seq(2u).ok());
        CHECK_FALSE(ctrl.evaluate_pressure(mgr));
        CHECK_FALSE(ctrl.stats().under_pressure);

        // commit_downquant_batch with invalid src_block & free near block error
        const std::array<ElasticDownquantOp, 1> neg_op = {ElasticDownquantOp{-1, 0, 0u, 1u, false}};
        CHECK_FALSE(ctrl.commit_downquant_batch(mgr, neg_op).ok());
        // Free seq 1 -> block 0 is free -> migrate_full_block_to_far returns error
        REQUIRE(mgr.free_seq(1u).ok());
        const std::array<ElasticDownquantOp, 1> bad_mig = {ElasticDownquantOp{0, 0, 0u, 1u, false}};
        CHECK_FALSE(ctrl.commit_downquant_batch(mgr, bad_mig).ok());

        // Abort no-op on in_place op and negative dst_block
        const std::array<ElasticDownquantOp, 2> noop_aborts = {
            ElasticDownquantOp{0, 0, 0u, 1u, true},
            ElasticDownquantOp{0, -1, 0u, 1u, false},
        };
        ctrl.abort_downquant_batch(mgr, noop_aborts);

        // Launch wrapper extra validation branches (head_dim > 256, non-multiple of 32, n_head_kv == 0,
        // non-divisible GQA, in-place valid call on CPU build -> UnsupportedHardware)
        valinor::engine::runtime::HipStream dummy_stream{};
        const ElasticBlockPair pair0{0, 0};
        uint8_t byte_buf = 0u;
        float   f_buf    = 0.0f;
        const int32_t bt0 = 0;

        ElasticKvDownquantParams dp{};
        dp.num_pairs    = 1u;
        dp.pairs_dev    = &pair0;
        dp.n_head_kv    = 0u;
        dp.head_dim     = 64u;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok());
        dp.n_head_kv    = 2u;
        dp.head_dim     = 0u;
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok());
        dp.head_dim     = 48u; // not multiple of 32
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok());
        dp.head_dim     = 512u; // > 256
        CHECK_FALSE(launch_elastic_kv_downquant(dummy_stream, dp).ok());
        dp.head_dim     = 64u;
        dp.near_v_pool  = &byte_buf;
        dp.far_v_pool   = &byte_buf;
        dp.near_v_dtype = KvDtype::F16;
        dp.far_v_dtype  = KvDtype::Q4;
        dp.in_place     = true;
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(launch_elastic_kv_downquant(dummy_stream, dp).code == ErrorCode::UnsupportedHardware);
#endif

        ElasticKvAttentionParams ap{};
        ap.T               = 1u;
        ap.q_f16           = &byte_buf;
        ap.near_k_pool     = nullptr;
        ap.near_v_pool     = &byte_buf;
        ap.out_f32         = &f_buf;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.near_k_pool     = &byte_buf;
        ap.near_v_pool     = nullptr;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.near_v_pool     = &byte_buf;
        ap.out_f32         = nullptr;
        ap.out_f16         = nullptr;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.out_f16         = &byte_buf;
        ap.block_table_dev = &bt0;
        ap.n_head_q        = 3u;
        ap.n_head_kv       = 2u; // not divisible
        ap.head_dim        = 64u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.n_head_q        = 4u;
        ap.head_dim        = 512u; // > 256
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.head_dim        = 64u;
        ap.near_v_dtype    = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.near_v_dtype    = KvDtype::F16;
        ap.far_v_dtype     = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.far_v_dtype     = KvDtype::Q4;
        ap.n_kv            = 16u;
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).code == ErrorCode::UnsupportedHardware);
#endif

        // cpu_reference_elastic_kv_attention: non-causal, SWA window, explicit scale, ungated, block_table OOB & in-place OOB
        constexpr uint32_t D = 32u;
        std::vector<uint16_t> q(D, f32_to_f16(0.5f));
        const size_t blk_b = kv_block_bytes(KvDtype::F16, 1u, D);
        std::vector<uint8_t> k_pool(2u * blk_b, 0u);
        std::vector<uint8_t> v_pool(2u * blk_b, 0u);
        std::vector<float> vec(D, 0.25f);
        for (uint32_t t = 0u; t < kKvBlockSize; ++t) {
            REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, 1u, D, 0u, 0u, t, vec, k_pool).ok());
            REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, 1u, D, 0u, 0u, t, vec, v_pool).ok());
            REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, 1u, D, 1u, 0u, t, vec, k_pool).ok());
            REQUIRE(kv_quantize_vec_cpu(KvDtype::F16, 1u, D, 1u, 0u, t, vec, v_pool).ok());
        }
        std::vector<float> out(D, 0.0f);
        const std::vector<int32_t> bt2 = {0, 1};
        REQUIRE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, D, 32u, 20u, 8u, 0.125f, false,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        // Additional geometry / buffer / n_kv==0 / SWA < window checks for >=90% branch coverage
        REQUIRE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, D, 0u, 0u, 8u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 0u, 1u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 0u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 3u, 2u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, 0u, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, 48u, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt2, {},
            1u, 1u, 1u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, std::span<float>(out.data(), 4u)).ok());
        // Additional launch_elastic_kv_paged_attention_decode error branches
        ap.n_head_kv = 0u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.n_head_kv = 2u;
        ap.head_dim  = 0u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.head_dim  = 48u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.head_dim     = 64u;
        ap.near_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        ap.near_k_dtype = KvDtype::F16;
        ap.max_n_kv_hint = 1024u;
        ap.num_splits_override = 4u;
        ap.scratch = &byte_buf;
        ap.scratch_bytes = 8u; // non-null but too small
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, ap).ok());
        // Additional ElasticKvConfig::validate() checks
        {
            ElasticKvConfig b = ecfg;
            b.near_v_dtype = KvDtype::Unknown;
            CHECK_FALSE(b.validate().ok());
            b = ecfg;
            b.pressure_target_ratio = std::numeric_limits<float>::quiet_NaN();
            CHECK_FALSE(b.validate().ok());
            b = ecfg;
            b.near_k_dtype = KvDtype::F16;
            b.far_k_dtype  = KvDtype::Q6;
            CHECK_FALSE(ElasticKvController::create(b, 6u, 2u, 2u, 48u).ok());
            // Pin already pinned block -> refcount > 1, then unpin twice
            REQUIRE(ctrl.pin_near_block(0).ok());
            REQUIRE(ctrl.pin_near_block(0).ok());
            REQUIRE(ctrl.unpin_near_block(0).ok());
            CHECK(ctrl.is_pinned_near(0));
            REQUIRE(ctrl.unpin_near_block(0).ok());
            CHECK_FALSE(ctrl.is_pinned_near(0));
        }
        // block_table OOB
        const std::vector<int32_t> bt1 = {0};
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt1, {},
            1u, 1u, 1u, D, 32u, 31u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
        // in-place OOB (physical block 99 far)
        const std::vector<int32_t> bt_oob = {encode_far_block_id(99)};
        CHECK_FALSE(cpu_reference_elastic_kv_attention(
            q, k_pool, v_pool, {}, {}, {}, bt_oob, {},
            1u, 1u, 1u, D, 16u, 15u, 0u, 0.0f, true,
            KvDtype::F16, KvDtype::F16, KvDtype::Q6, KvDtype::Q4, out).ok());
    }

    // --- 8B. Clean-Room LoRA GGUF Loader, Writer, Registry & Hook branches ---
    {
        InMemFs fs;
        // Minimal raw GGUF writer to exercise every corrupt/unsupported metadata & tensor path
        struct RawTensor {
            std::string          name;
            std::vector<uint64_t> dims;
            GgufQuantType        qtype;
            std::vector<uint8_t> data;
        };
        auto write_raw_gguf = [&](
                                  const std::filesystem::path& path,
                                  const std::vector<std::pair<std::string, std::string>>& str_kvs,
                                  std::optional<float> alpha_kv,
                                  const std::vector<RawTensor>& tensors) {
            std::vector<uint8_t> buf;
            auto push_u32 = [&](uint32_t v) {
                for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
            };
            auto push_u64 = [&](uint64_t v) {
                for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
            };
            auto push_f32 = [&](float v) {
                uint32_t bits = 0u;
                std::memcpy(&bits, &v, 4u);
                push_u32(bits);
            };
            auto push_str = [&](std::string_view s) {
                push_u64(s.size());
                buf.insert(buf.end(), s.begin(), s.end());
            };
            buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
            push_u32(3u);
            push_u64(tensors.size());
            push_u64(str_kvs.size() + (alpha_kv.has_value() ? 1u : 0u));
            for (const auto& [k, v] : str_kvs) {
                push_str(k);
                push_u32(8u); // STRING
                push_str(v);
            }
            if (alpha_kv.has_value()) {
                push_str("adapter.lora.alpha");
                push_u32(6u); // FLOAT32
                push_f32(*alpha_kv);
            }
            uint64_t rel = 0u;
            std::vector<uint64_t> offs;
            for (const auto& t : tensors) {
                rel = (rel + 31ull) & ~31ull;
                offs.push_back(rel);
                push_str(t.name);
                push_u32(static_cast<uint32_t>(t.dims.size()));
                for (uint64_t d : t.dims) push_u64(d);
                push_u32(static_cast<uint32_t>(t.qtype));
                push_u64(rel);
                rel += t.data.size();
            }
            while ((buf.size() % 32u) != 0u) buf.push_back(0u);
            const size_t base = buf.size();
            buf.resize(base + static_cast<size_t>(rel), 0u);
            for (size_t i = 0u; i < tensors.size(); ++i) {
                if (!tensors[i].data.empty()) {
                    std::memcpy(buf.data() + base + offs[i], tensors[i].data.data(), tensors[i].data.size());
                }
            }
            REQUIRE(fs.write_all(path, buf).ok());
        };

        // 1. Missing general.type == adapter
        write_raw_gguf("mem/no_gen.gguf", {{"adapter.type", "lora"}}, 8.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/no_gen.gguf", "x", 1.0f, &fs).ok());

        // 2. Wrong adapter.type
        write_raw_gguf("mem/bad_adp.gguf", {{"general.type", "adapter"}, {"adapter.type", "other"}}, 8.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/bad_adp.gguf", "x", 1.0f, &fs).ok());

        // 3. Invalid alpha (<= 0)
        write_raw_gguf("mem/bad_alpha.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, -2.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/bad_alpha.gguf", "x", 1.0f, &fs).ok());

        // 4. Zero LoRA tensor pairs (with one non-LoRA ignored tensor)
        write_raw_gguf("mem/no_pairs.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, std::nullopt,
            {RawTensor{"ignored.meta", {4u}, GgufQuantType::F32, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/no_pairs.gguf", "x", 1.0f, &fs).ok());

        // 5. Unrecognized .lora_a tensor name
        write_raw_gguf("mem/unrec.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.bogus.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/unrec.gguf", "x", 1.0f, &fs).ok());

        // 6. Unpaired lora_a
        write_raw_gguf("mem/unpaired.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/unpaired.gguf", "x", 1.0f, &fs).ok());

        // 7. Non-2D lora tensors
        write_raw_gguf("mem/not2d.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {8u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {8u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/not2d.gguf", "x", 1.0f, &fs).ok());

        // 8. Mismatched ranks
        write_raw_gguf("mem/badrank.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {3u, 4u}, GgufQuantType::F16, std::vector<uint8_t>(24u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/badrank.gguf", "x", 1.0f, &fs).ok());

        // 9. Unsupported quant type (Q8_0) in LoRA tensor (ne0=32 divisible by Q8_0 block_size=32)
        write_raw_gguf("mem/q8.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {32u, 32u}, GgufQuantType::Q8_0, std::vector<uint8_t>(32u * 34u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {32u, 32u}, GgufQuantType::Q8_0, std::vector<uint8_t>(32u * 34u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/q8.gguf", "x", 1.0f, &fs).ok());

        // 9b. Additional shape / metadata error branches: unpaired lora_b, 1D lora_b, rank > 256,
        //     zero dim, missing general.type value, NaN alpha, unrecognized .lora_b
        write_raw_gguf("mem/unpaired_b.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_b", {2u, 4u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/unpaired_b.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/b_1d.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {8u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/b_1d.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/rank_big.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {2u, 257u}, GgufQuantType::F16, std::vector<uint8_t>(2u * 257u * 2u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {257u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(2u * 257u * 2u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/rank_big.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/unrec_b.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}}, 8.0f,
            {RawTensor{"blk.0.bogus.weight.lora_b", {2u, 4u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        CHECK_FALSE(load_lora_adapter_host("mem/unrec_b.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/nan_alpha.gguf", {{"general.type", "adapter"}, {"adapter.type", "lora"}},
            std::numeric_limits<float>::quiet_NaN(), {});
        CHECK_FALSE(load_lora_adapter_host("mem/nan_alpha.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/wrong_gen.gguf", {{"general.type", "model"}, {"adapter.type", "lora"}}, 8.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/wrong_gen.gguf", "x", 1.0f, &fs).ok());

        write_raw_gguf("mem/no_adp_type.gguf", {{"general.type", "adapter"}}, 8.0f, {});
        CHECK_FALSE(load_lora_adapter_host("mem/no_adp_type.gguf", "x", 1.0f, &fs).ok());

        // 10. Valid F16/F32/BF16 GGUFs read through a short-read FS to exercise truncated payload & read failure checks
        class ShortReadFs final : public IFileSystem {
        public:
            explicit ShortReadFs(const InMemFs& base) : base_(base) {}
            bool exists(const std::filesystem::path& p) const override { return base_.exists(p); }
            bool is_regular_file(const std::filesystem::path& p) const override { return base_.is_regular_file(p); }
            Result<uint64_t> file_size(const std::filesystem::path& p) const override { return base_.file_size(p); }
            Result<int64_t> mtime_ns(const std::filesystem::path& p) const override { return base_.mtime_ns(p); }
            Result<std::vector<uint8_t>> read_all(const std::filesystem::path& p) const override { return base_.read_all(p); }
            Result<std::vector<uint8_t>> read_range(const std::filesystem::path& p, uint64_t off, size_t sz) const override {
                ++calls;
                if (fail_on_call > 0u && calls == fail_on_call) {
                    return Status::Error(ErrorCode::IoError, "injected read_range failure");
                }
                auto res = base_.read_range(p, off, sz);
                if (res.ok() && truncate_on_call > 0u && calls == truncate_on_call && res.value().size() > 2u) {
                    res.value().resize(2u);
                }
                return res;
            }
            Status write_all(const std::filesystem::path& p, std::span<const uint8_t> d) const override { return base_.write_all(p, d); }
            Status create_directories(const std::filesystem::path& p) const override { return base_.create_directories(p); }
            bool remove_file(const std::filesystem::path& p) const override { return base_.remove_file(p); }
            const InMemFs& base_;
            mutable uint32_t calls = 0u;
            uint32_t fail_on_call = 0u;
            uint32_t truncate_on_call = 0u;
        };
        for (const auto qt : {GgufQuantType::F16, GgufQuantType::F32, GgufQuantType::BF16}) {
            SyntheticLoraSpec ts{};
            ts.name.clear();
            ts.architecture.clear();
            ts.alpha = 0.0f; // valid empty name/arch/alpha path in write_synthetic_lora_gguf!
            ts.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 4u, 4u, 2u, qt, {}, {}}};
            const std::filesystem::path tp = "mem/valid_qt_" + std::to_string(static_cast<int>(qt)) + ".gguf";
            REQUIRE(write_synthetic_lora_gguf(tp, ts, &fs).ok());
            // Call 1 = header read_range inside read_gguf_file; Call 2 = lora_a read_range; Call 3 = lora_b read_range
            ShortReadFs sfs_trunc_a(fs);
            sfs_trunc_a.truncate_on_call = 2u;
            CHECK_FALSE(load_lora_adapter_host(tp, "x", 1.0f, &sfs_trunc_a).ok());
            if (qt == GgufQuantType::F16) {
                ShortReadFs sfs_trunc_b(fs);
                sfs_trunc_b.truncate_on_call = 3u;
                CHECK_FALSE(load_lora_adapter_host(tp, "x", 1.0f, &sfs_trunc_b).ok());
                ShortReadFs sfs_fail_a(fs);
                sfs_fail_a.fail_on_call = 2u;
                CHECK_FALSE(load_lora_adapter_host(tp, "x", 1.0f, &sfs_fail_a).ok());
                ShortReadFs sfs_fail_b(fs);
                sfs_fail_b.fail_on_call = 3u;
                CHECK_FALSE(load_lora_adapter_host(tp, "x", 1.0f, &sfs_fail_b).ok());
            }
        }

        // 11. Omitted alpha + omitted id (uses filename stem) + omitted name/arch
        write_raw_gguf("mem/default_alpha_stem.gguf",
            {{"general.type", "adapter"}, {"adapter.type", "lora"}}, std::nullopt,
            {RawTensor{"blk.0.attn_q.weight.lora_a", {4u, 2u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)},
             RawTensor{"blk.0.attn_q.weight.lora_b", {2u, 4u}, GgufQuantType::F16, std::vector<uint8_t>(16u, 0u)}});
        auto def_res = load_lora_adapter_host("mem/default_alpha_stem.gguf", "", 1.0f, &fs);
        REQUIRE(def_res.ok());
        CHECK(def_res.value().spec.id == "default_alpha_stem");
        CHECK(def_res.value().effective_scale(0u, 1.0f) == doctest::Approx(0.0f));
        CHECK(def_res.value().effective_scale(4u, 0.5f) == doctest::Approx(0.5f)); // alpha == 0 => alpha/rank = 1

        // 12. Extra parse_lora_cli_spec & parse_lora_tensor_name & write_synthetic_lora_gguf edge branches
        CHECK_FALSE(parse_lora_cli_spec("id=:1.0").ok());
        CHECK(parse_lora_cli_spec("id=C:\\dir:sub\\file.gguf").ok());
        CHECK(parse_lora_cli_spec("id=c:\\lower\\file.gguf").ok());
        CHECK(parse_lora_cli_spec("id=a/b:c/file.gguf").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=file.gguf:nan").ok());
        CHECK_FALSE(parse_lora_cli_spec("id=file.gguf:1.0extra").ok());
        CHECK(parse_lora_tensor_name("output.weight.lora_a").has_value());
        CHECK_FALSE(parse_lora_tensor_name("blk.0").has_value());
        CHECK_FALSE(parse_lora_tensor_name("blk.0.weight.lora_a").has_value());
        CHECK_FALSE(parse_lora_tensor_name("foo.bar.weight.lora_a").has_value());
        CHECK_FALSE(load_lora_adapter_host("mem/default_alpha_stem.gguf", "x", 200.0f, &fs).ok());
        CHECK_FALSE(load_lora_adapter_host("mem/default_alpha_stem.gguf", "x", std::numeric_limits<float>::quiet_NaN(), &fs).ok());

        SyntheticLoraSpec bad_dims{};
        bad_dims.name.clear();
        bad_dims.architecture.clear();
        bad_dims.alpha = 0.0f;
        bad_dims.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 0u, 4u, 2u, GgufQuantType::F16, {}, {}}};
        CHECK_FALSE(write_synthetic_lora_gguf("mem/baddims.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].in_dim = 4u;
        bad_dims.pairs[0].out_dim = 0u;
        CHECK_FALSE(write_synthetic_lora_gguf("mem/baddims2.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].out_dim = 4u;
        bad_dims.pairs[0].rank = 0u;
        CHECK_FALSE(write_synthetic_lora_gguf("mem/baddims3.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].rank = kMaxLoraRank + 1u;
        CHECK_FALSE(write_synthetic_lora_gguf("mem/baddims4.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].rank = 2u;
        bad_dims.pairs[0].a_f32  = {1.0f}; // wrong size
        CHECK_FALSE(write_synthetic_lora_gguf("mem/bada.gguf", bad_dims, &fs).ok());
        bad_dims.pairs[0].a_f32.clear();
        bad_dims.pairs[0].b_f32  = {1.0f}; // wrong size
        CHECK_FALSE(write_synthetic_lora_gguf("mem/badb.gguf", bad_dims, &fs).ok());

        // 13. LoraRegistry::load_from_gguf failure propagation & lora_reference_cpu edge cases
        LoraRegistry reg;
        CHECK_FALSE(reg.load_from_gguf("mem/does_not_exist.gguf", "x", 1.0f, &fs).ok());
        REQUIRE(reg.register_adapter(std::move(def_res.value())).ok());

        const std::array<ActiveLoraRef, 1> bad_ref   = {ActiveLoraRef{"missing", 1.0f}};
        const std::array<ActiveLoraRef, 1> nan_ref   = {ActiveLoraRef{"default_alpha_stem", std::numeric_limits<float>::quiet_NaN()}};
        const std::array<ActiveLoraRef, 1> big_ref   = {ActiveLoraRef{"default_alpha_stem", 200.0f}};
        const std::array<ActiveLoraRef, 1> zero_ref  = {ActiveLoraRef{"default_alpha_stem", 0.0f}};
        const std::array<ActiveLoraRef, 1> valid_ref = {ActiveLoraRef{"default_alpha_stem", 1.0f}};
        CHECK_FALSE(reg.validate_active_adapters(nan_ref).ok());
        CHECK_FALSE(reg.validate_active_adapters(big_ref).ok());
        std::vector<uint16_t> x_in(4u, f32_to_f16(1.0f));
        std::vector<float> y_f32(4u, 0.0f);
        std::vector<uint16_t> y_f16(4u, 0u);

        CHECK_FALSE(lora_reference_cpu(reg, bad_ref, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 1u, 4u, 4u).ok());
        CHECK(lora_reference_cpu(reg, {}, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 1u, 4u, 4u).ok());
        CHECK(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 0u, 4u, 4u).ok());
        CHECK(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 1u, 4u, 0u).ok());
        CHECK_FALSE(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, {}, y_f32, {}, 1u, 4u, 4u).ok());
        CHECK_FALSE(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, std::span<float>(y_f32.data(), 1u), {}, 1u, 4u, 4u).ok());
        CHECK_FALSE(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, {}, std::span<uint16_t>(y_f16.data(), 1u), 1u, 4u, 4u).ok());
        CHECK(lora_reference_cpu(reg, zero_ref, 0u, ProjectionKind::AttnQ, x_in, y_f32, {}, 1u, 4u, 4u).ok());
        CHECK_FALSE(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, std::vector<uint16_t>(8u, 0u), y_f32, {}, 1u, 8u, 4u).ok()); // in_dim mismatch
        CHECK(lora_reference_cpu(reg, valid_ref, 0u, ProjectionKind::AttnQ, x_in, {}, y_f16, 1u, 4u, 4u).ok()); // f16-only output

        // 14. LoraAdapterGpu::find & LoraHook GPU-rank / apply_delta host validation branches
        LoraAdapterGpu gpu_adp{};
        CHECK(gpu_adp.find(0u, ProjectionKind::AttnQ) == nullptr);
        gpu_adp.pairs[LoraKey{0u, ProjectionKind::AttnQ}] = LoraTensorPairGpu{4u, 4u, 2u, nullptr, nullptr};
        CHECK(gpu_adp.find(0u, ProjectionKind::AttnQ) != nullptr);

        LoraHook hook;
        REQUIRE(hook.registry().load_from_gguf("mem/default_alpha_stem.gguf", "stem", 1.0f, &fs).ok());
        CHECK_FALSE(hook.init_gpu_ranks({}, 16u).ok());
        const std::array<int, 1> dev0 = {0};
        CHECK_FALSE(hook.init_gpu_ranks(dev0, 0u).ok());
        CHECK_FALSE(hook.init_gpu_ranks(dev0, 16u, kMaxLoraRank + 1u).ok());
        CHECK_FALSE(hook.upload_adapter_to_gpu("stem").ok()); // ranks uninitialized
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(hook.init_gpu_ranks(dev0, 16u).code == ErrorCode::UnsupportedHardware);
#endif
        valinor::engine::runtime::HipStream dummy_s{};
        CHECK(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, nullptr, nullptr, true, 1u, 4u, 4u, 0u).ok()); // empty active no-op
        const std::array<ActiveLoraRef, 1> act = {ActiveLoraRef{"stem", 1.0f}};
        REQUIRE(hook.set_active_adapters(act).ok());
        CHECK(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, nullptr, nullptr, true, 0u, 4u, 4u, 0u).ok()); // T == 0
        CHECK(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, nullptr, nullptr, true, 1u, 4u, 0u, 0u).ok()); // out_dim == 0
        CHECK_FALSE(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, nullptr, y_f32.data(), true, 1u, 4u, 4u, 0u).ok()); // null input
        CHECK_FALSE(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, x_in.data(), nullptr, true, 1u, 4u, 4u, 0u).ok()); // null output
        CHECK_FALSE(hook.apply_delta(dummy_s, 0u, 0u, ProjectionKind::AttnQ, x_in.data(), y_f32.data(), true, 1u, 4u, 4u, 0u).ok()); // rank OOB
    }
}

// ===========================================================================
// 8. WP 2.3B: Pillar 1 TokenEmbd LoRA + Pillar 2 Defaults/Opt-Out + Pillar 3 Fingerprints
// ===========================================================================
TEST_CASE("WP2.3B: TokenEmbd LoRA GGUF, CPU math, apply_embedding_delta_host & shape checks") {
    InMemFs fs;
    constexpr uint32_t kVocab  = 5u;
    constexpr uint32_t kHidden = 4u;
    constexpr uint32_t kRank   = 2u;

    // Adapter 1 (F32): A [vocab=5, rank=2], B [hidden=4, rank=2], alpha=4.0 (alpha/rank = 2.0)
    SyntheticLoraSpec s1{};
    s1.name         = "Embed-LoRA-F32";
    s1.architecture = "muse-glimmer";
    s1.alpha        = 4.0f;
    SyntheticLoraPairSpec p1{};
    p1.layer_idx = 0u;
    p1.proj      = ProjectionKind::TokenEmbd;
    p1.in_dim    = kVocab;
    p1.out_dim   = kHidden;
    p1.rank      = kRank;
    p1.qtype     = GgufQuantType::F32;
    p1.a_f32     = {
        1.0f,  0.5f,   // tok 0
        -0.5f, 1.0f,   // tok 1
        0.25f, -0.25f, // tok 2
        2.0f,  0.0f,   // tok 3
        0.0f,  -1.5f,  // tok 4
    };
    p1.b_f32     = {
        1.0f,  0.0f,   // h 0
        0.0f,  1.0f,   // h 1
        0.5f, -0.5f,   // h 2
        -1.0f, 0.25f,  // h 3
    };
    s1.pairs = {p1};
    REQUIRE(write_synthetic_lora_gguf("mem/emb_f32.gguf", s1, &fs).ok());

    // Adapter 2 (BF16) and Adapter 3 (F16)
    SyntheticLoraSpec s2 = s1;
    s2.name              = "Embed-LoRA-BF16";
    s2.alpha             = 2.0f; // alpha/rank = 1.0
    s2.pairs[0].qtype    = GgufQuantType::BF16;
    s2.pairs[0].a_f32    = {
        0.5f, -0.5f,
        1.0f,  0.25f,
        -1.0f, 0.5f,
        0.25f, 0.75f,
        -0.5f, 0.0f,
    };
    REQUIRE(write_synthetic_lora_gguf("mem/emb_bf16.gguf", s2, &fs).ok());

    SyntheticLoraSpec s3 = s1;
    s3.name              = "Embed-LoRA-F16";
    s3.pairs[0].qtype    = GgufQuantType::F16;
    REQUIRE(write_synthetic_lora_gguf("mem/emb_f16.gguf", s3, &fs).ok());

    // Adapter 4 (no TokenEmbd pair, only AttnQ)
    SyntheticLoraSpec s4{};
    s4.alpha = 4.0f;
    s4.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 4u, 4u, 2u, GgufQuantType::F16, {}, {}}};
    REQUIRE(write_synthetic_lora_gguf("mem/no_emb.gguf", s4, &fs).ok());

    LoraHook hook;
    REQUIRE(hook.registry().load_from_gguf("mem/emb_f32.gguf", "e1", 0.5f, &fs).ok());
    REQUIRE(hook.registry().load_from_gguf("mem/emb_bf16.gguf", "e2", 1.0f, &fs).ok());
    REQUIRE(hook.registry().load_from_gguf("mem/emb_f16.gguf", "e3", 1.0f, &fs).ok());
    REQUIRE(hook.registry().load_from_gguf("mem/no_emb.gguf", "noemb", 1.0f, &fs).ok());

    const auto* e1_pair = hook.registry().find("e1")->find(0u, ProjectionKind::TokenEmbd);
    REQUIRE(e1_pair != nullptr);
    CHECK(e1_pair->in_dim == kVocab);
    CHECK(e1_pair->out_dim == kHidden);
    CHECK(e1_pair->rank == kRank);
    CHECK(hook.registry().find("e1")->spec.content_hash != 0ull);

    // Exact math check for e1 (default_scale=0.5, alpha=4, rank=2 => eff_scale = 0.5 * 4/2 = 1.0)
    // Include valid tokens (0, 3) and out-of-range tokens (-1, 99)
    const std::array<int32_t, 4> toks = {0, 3, -1, 99};
    std::vector<float> res1(toks.size() * kHidden, 10.0f);
    const std::array<ActiveLoraRef, 1> ref1_def = {ActiveLoraRef{"e1", 1.0f, /*use_default_scale=*/true}};
    REQUIRE(lora_embedding_reference_cpu(hook.registry(), ref1_def, toks, res1, kHidden, kVocab).ok());

    // tok=0: A=[1.0, 0.5], B rows: [1,0], [0,1], [0.5,-0.5], [-1,0.25] -> dot=[1.0, 0.5, 0.25, -0.875]
    CHECK(res1[0] == doctest::Approx(11.0f));
    CHECK(res1[1] == doctest::Approx(10.5f));
    CHECK(res1[2] == doctest::Approx(10.25f));
    CHECK(res1[3] == doctest::Approx(9.125f));
    // tok=3: A=[2.0, 0.0] -> dot=[2.0, 0.0, 1.0, -2.0]
    CHECK(res1[4] == doctest::Approx(12.0f));
    CHECK(res1[5] == doctest::Approx(10.0f));
    CHECK(res1[6] == doctest::Approx(11.0f));
    CHECK(res1[7] == doctest::Approx(8.0f));
    // Out-of-range tokens (-1, 99) untouched!
    for (size_t i = 8u; i < res1.size(); ++i) {
        CHECK(res1[i] == doctest::Approx(10.0f));
    }

    // Multi-adapter linear composition: e1 + e2 == delta(e1) + delta(e2)
    std::vector<float> d1(toks.size() * kHidden, 0.0f);
    std::vector<float> d2(toks.size() * kHidden, 0.0f);
    std::vector<float> d_both(toks.size() * kHidden, 0.0f);
    const std::array<ActiveLoraRef, 1> r1 = {ActiveLoraRef{"e1", 0.5f}};
    const std::array<ActiveLoraRef, 1> r2 = {ActiveLoraRef{"e2", 0.75f}};
    const std::array<ActiveLoraRef, 2> r12 = {r1[0], r2[0]};
    REQUIRE(lora_embedding_reference_cpu(hook.registry(), r1, toks, d1, kHidden, kVocab).ok());
    REQUIRE(lora_embedding_reference_cpu(hook.registry(), r2, toks, d2, kHidden, kVocab).ok());
    REQUIRE(lora_embedding_reference_cpu(hook.registry(), r12, toks, d_both, kHidden, kVocab).ok());
    for (size_t i = 0u; i < d_both.size(); ++i) {
        CHECK(d_both[i] == doctest::Approx(d1[i] + d2[i]).epsilon(1e-5f));
    }

    // Zero-scale & adapter-without-TokenEmbd are clean no-ops
    std::vector<float> untouched(toks.size() * kHidden, 3.5f);
    const std::array<ActiveLoraRef, 2> noop_refs = {ActiveLoraRef{"e1", 0.0f}, ActiveLoraRef{"noemb", 1.0f}};
    REQUIRE(lora_embedding_reference_cpu(hook.registry(), noop_refs, toks, untouched, kHidden, kVocab).ok());
    for (float v : untouched) {
        CHECK(v == doctest::Approx(3.5f));
    }

    // LoraHook::apply_embedding_delta_host & apply_embedding_delta validation branches
    valinor::engine::runtime::HipStream dummy_s{};
    std::vector<float> host_out(toks.size() * kHidden, 0.0f);
    CHECK(hook.apply_embedding_delta_host(toks, host_out, kHidden, kVocab).ok()); // inactive no-op
    CHECK(hook.apply_embedding_delta(dummy_s, nullptr, 0u, nullptr, kHidden, kVocab).ok()); // inactive no-op

    REQUIRE(hook.set_active_adapters(ref1_def).ok()); // resolves default_scale=0.5!
    REQUIRE(hook.active_adapters().size() == 1u);
    CHECK(hook.active_adapters()[0].scale == doctest::Approx(0.5f));
    CHECK_FALSE(hook.active_adapters()[0].use_default_scale);

    REQUIRE(hook.apply_embedding_delta_host(toks, host_out, kHidden, kVocab).ok());
    for (size_t i = 0u; i < host_out.size(); ++i) {
        CHECK(host_out[i] == doctest::Approx(d1[i]).epsilon(1e-5f));
    }
    // Edge errors on lora_embedding_reference_cpu & apply_embedding_delta
    CHECK(lora_embedding_reference_cpu(hook.registry(), {}, toks, host_out, kHidden, kVocab).ok());
    CHECK(lora_embedding_reference_cpu(hook.registry(), r1, {}, host_out, kHidden, kVocab).ok());
    CHECK(lora_embedding_reference_cpu(hook.registry(), r1, toks, host_out, 0u, kVocab).ok());
    CHECK_FALSE(lora_embedding_reference_cpu(hook.registry(), r1, toks, host_out, kHidden, 0u).ok());
    CHECK_FALSE(lora_embedding_reference_cpu(hook.registry(), r1, toks, std::span<float>(host_out.data(), 2u), kHidden, kVocab).ok());
    CHECK_FALSE(lora_embedding_reference_cpu(hook.registry(), r1, toks, host_out, kHidden + 1u, kVocab).ok());
    const std::array<ActiveLoraRef, 1> unknown_r = {ActiveLoraRef{"unknown", 1.0f}};
    CHECK_FALSE(lora_embedding_reference_cpu(hook.registry(), unknown_r, toks, host_out, kHidden, kVocab).ok());

    CHECK(hook.apply_embedding_delta(dummy_s, toks.data(), 0u, host_out.data(), kHidden, kVocab).ok());
    CHECK(hook.apply_embedding_delta(dummy_s, toks.data(), 2u, host_out.data(), 0u, kVocab).ok());
    CHECK_FALSE(hook.apply_embedding_delta(dummy_s, nullptr, 2u, host_out.data(), kHidden, kVocab).ok());
    CHECK_FALSE(hook.apply_embedding_delta(dummy_s, toks.data(), 2u, nullptr, kHidden, kVocab).ok());
    CHECK_FALSE(hook.apply_embedding_delta(dummy_s, toks.data(), 2u, host_out.data(), kHidden, 0u).ok());
    CHECK_FALSE(hook.apply_embedding_delta(dummy_s, toks.data(), 2u, host_out.data(), kHidden, kVocab).ok()); // GPU ranks uninitialized

    // Mismatched rank on token_embd GGUF rejected with structured log_diag_error
    {
        auto raw_ok = fs.read_all("mem/emb_f16.gguf");
        REQUIRE(raw_ok.ok());
        // Build minimal corrupt GGUF with token_embd.weight.lora_a [ne0=2, ne1=5] and lora_b [ne0=3, ne1=4]
        std::vector<uint8_t> buf;
        auto w_le = [&](auto v) {
            const size_t p = buf.size();
            buf.resize(p + sizeof(v));
            std::memcpy(buf.data() + p, &v, sizeof(v));
        };
        auto w_str = [&](std::string_view s) {
            w_le(static_cast<uint64_t>(s.size()));
            buf.insert(buf.end(), s.begin(), s.end());
        };
        w_le(uint32_t{0x46554747u}); // GGUF
        w_le(uint32_t{3u});          // v3
        w_le(uint64_t{2u});          // 2 tensors
        w_le(uint64_t{2u});          // 2 kv
        w_str("general.type"); w_le(static_cast<uint32_t>(valinor::core::GgufValueType::String)); w_str("adapter");
        w_str("adapter.type"); w_le(static_cast<uint32_t>(valinor::core::GgufValueType::String)); w_str("lora");
        w_str("token_embd.weight.lora_a"); w_le(uint32_t{2u}); w_le(uint64_t{2u}); w_le(uint64_t{5u}); w_le(static_cast<uint32_t>(GgufQuantType::F16)); w_le(uint64_t{0u});
        w_str("token_embd.weight.lora_b"); w_le(uint32_t{2u}); w_le(uint64_t{3u}); w_le(uint64_t{4u}); w_le(static_cast<uint32_t>(GgufQuantType::F16)); w_le(uint64_t{32u});
        while ((buf.size() % 32u) != 0u) buf.push_back(0u);
        buf.resize(buf.size() + 64u, 0u);
        REQUIRE(fs.write_all("mem/emb_bad_rank.gguf", buf).ok());

        valinor::core::ScopedDiagnosticCapture cap;
        auto bad_r = load_lora_adapter_host("mem/emb_bad_rank.gguf", "bad_emb", 1.0f, &fs);
        CHECK_FALSE(bad_r.ok());
        CHECK(bad_r.error_code() == ErrorCode::CorruptFormat);
        CHECK(cap.count() >= 1u);
    }
}

TEST_CASE("WP2.3B: --lora-default CLI parsing, resolver, canonical fingerprints & protocol opt-out") {
    // 1. parse_lora_default_cli_spec
    {
        auto d1 = parse_lora_default_cli_spec("ablit");
        REQUIRE(d1.ok());
        CHECK(d1.value().id == "ablit");
        CHECK_FALSE(d1.value().has_explicit_scale);
        CHECK_FALSE(d1.value().is_all);

        auto d2 = parse_lora_default_cli_spec("ablit:0.6");
        REQUIRE(d2.ok());
        CHECK(d2.value().id == "ablit");
        CHECK(d2.value().has_explicit_scale);
        CHECK(d2.value().scale == doctest::Approx(0.6f));
        CHECK_FALSE(d2.value().is_all);

        auto d3 = parse_lora_default_cli_spec("ALL");
        REQUIRE(d3.ok());
        CHECK(d3.value().is_all);

        CHECK_FALSE(parse_lora_default_cli_spec("").ok());
        CHECK_FALSE(parse_lora_default_cli_spec(":0.5").ok());
        CHECK_FALSE(parse_lora_default_cli_spec("ablit:").ok());
        CHECK_FALSE(parse_lora_default_cli_spec("all:0.5").ok());
        CHECK_FALSE(parse_lora_default_cli_spec("ablit:-0.1").ok());
        CHECK_FALSE(parse_lora_default_cli_spec("ablit:150.0").ok());
        CHECK_FALSE(parse_lora_default_cli_spec("ablit:nan").ok());
        CHECK_FALSE(parse_lora_default_cli_spec("ablit:xyz").ok());
    }

    // 2. resolve_default_lora_cli_specs & resolve_default_lora_specs
    {
        valinor::core::ScopedDiagnosticCapture cap;
        const std::vector<LoraCliSpec> cli_specs = {
            LoraCliSpec{"zeta", "mem/z.gguf", 0.4f},
            LoraCliSpec{"alpha", "mem/a.gguf", 0.8f},
        };
        const std::vector<LoraDefaultCliSpec> empty_defs;
        auto r_empty = resolve_default_lora_cli_specs(cli_specs, empty_defs);
        REQUIRE(r_empty.ok());
        CHECK(r_empty.value().empty());

        const std::vector<LoraDefaultCliSpec> def_all = {parse_lora_default_cli_spec("all").value()};
        CHECK_FALSE(resolve_default_lora_cli_specs({}, def_all).ok()); // no --lora configured

        auto r_all = resolve_default_lora_cli_specs(cli_specs, def_all);
        REQUIRE(r_all.ok());
        REQUIRE(r_all.value().size() == 2u);
        CHECK(r_all.value()[0].adapter_id == "alpha");
        CHECK(r_all.value()[0].scale == doctest::Approx(0.8f));
        CHECK(r_all.value()[1].adapter_id == "zeta");
        CHECK(r_all.value()[1].scale == doctest::Approx(0.4f));

        // Explicit scale override + duplicate upsert
        const std::vector<LoraDefaultCliSpec> def_ovr = {
            parse_lora_default_cli_spec("all").value(),
            parse_lora_default_cli_spec("alpha:0.25").value(),
            parse_lora_default_cli_spec("zeta").value(),
        };
        auto r_ovr = resolve_default_lora_cli_specs(cli_specs, def_ovr);
        REQUIRE(r_ovr.ok());
        REQUIRE(r_ovr.value().size() == 2u);
        CHECK(r_ovr.value()[0].scale == doctest::Approx(0.25f));
        CHECK(r_ovr.value()[1].scale == doctest::Approx(0.4f));

        const std::vector<LoraDefaultCliSpec> def_bad = {parse_lora_default_cli_spec("ghost").value()};
        CHECK_FALSE(resolve_default_lora_cli_specs(cli_specs, def_bad).ok());
        CHECK(cap.count() >= 2u);
    }

    // 3. LoraRegistry::compute_lora_fingerprint & resolve_default_lora_specs
    {
        InMemFs fs;
        SyntheticLoraSpec sa{};
        sa.alpha = 8.0f;
        sa.seed  = 1111ull;
        sa.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 8u, 8u, 2u, GgufQuantType::F16, {}, {}}};
        REQUIRE(write_synthetic_lora_gguf("mem/fa.gguf", sa, &fs).ok());

        SyntheticLoraSpec sb = sa;
        sb.seed = 2222ull;
        REQUIRE(write_synthetic_lora_gguf("mem/fb.gguf", sb, &fs).ok());

        LoraRegistry reg;
        const std::vector<LoraDefaultCliSpec> def_a = {parse_lora_default_cli_spec("a").value()};
        {
            valinor::core::ScopedDiagnosticCapture cap;
            CHECK_FALSE(resolve_default_lora_specs(reg, def_a).ok()); // empty registry
        }
        REQUIRE(reg.load_from_gguf("mem/fa.gguf", "a", 0.75f, &fs).ok());
        REQUIRE(reg.load_from_gguf("mem/fb.gguf", "b", 0.50f, &fs).ok());

        auto res_empty = resolve_default_lora_specs(reg, {});
        REQUIRE(res_empty.ok());
        CHECK(res_empty.value().empty());

        const std::vector<LoraDefaultCliSpec> def_mix = {
            parse_lora_default_cli_spec("all").value(),
            parse_lora_default_cli_spec("b:0.9").value(),
        };
        auto res_mix = resolve_default_lora_specs(reg, def_mix);
        REQUIRE(res_mix.ok());
        REQUIRE(res_mix.value().size() == 2u);
        CHECK(res_mix.value()[0].adapter_id == "a");
        CHECK(res_mix.value()[0].scale == doctest::Approx(0.75f));
        CHECK(res_mix.value()[1].adapter_id == "b");
        CHECK(res_mix.value()[1].scale == doctest::Approx(0.9f));

        {
            valinor::core::ScopedDiagnosticCapture cap;
            const std::vector<LoraDefaultCliSpec> def_unk = {parse_lora_default_cli_spec("nope").value()};
            CHECK_FALSE(resolve_default_lora_specs(reg, def_unk).ok());
            CHECK(cap.count() >= 1u);
        }

        // Fingerprint invariants
        CHECK(reg.compute_lora_fingerprint({}) == 0ull);
        const std::array<ActiveLoraRef, 2> zeros = {ActiveLoraRef{"a", 0.0f}, ActiveLoraRef{"", 1.0f}};
        CHECK(reg.compute_lora_fingerprint(zeros) == 0ull);

        const std::array<ActiveLoraRef, 1> a_def  = {ActiveLoraRef{"a", 1.0f, true}};
        const std::array<ActiveLoraRef, 1> a_075  = {ActiveLoraRef{"a", 0.75f, false}};
        const std::array<ActiveLoraRef, 1> a_050  = {ActiveLoraRef{"a", 0.50f, false}};
        const std::array<ActiveLoraRef, 2> a_dup  = {ActiveLoraRef{"a", 0.25f}, ActiveLoraRef{"a", 0.50f}};
        const std::array<ActiveLoraRef, 2> ab_1   = {ActiveLoraRef{"a", 0.75f}, ActiveLoraRef{"b", 0.50f}};
        const std::array<ActiveLoraRef, 2> ba_1   = {ActiveLoraRef{"b", 0.50f}, ActiveLoraRef{"a", 0.75f}};

        const uint64_t fp_a075 = reg.compute_lora_fingerprint(a_075);
        CHECK(fp_a075 != 0ull);
        CHECK(reg.compute_lora_fingerprint(a_def) == fp_a075);
        CHECK(reg.compute_lora_fingerprint(a_dup) == fp_a075);
        CHECK(reg.compute_lora_fingerprint(a_050) != fp_a075);
        CHECK(reg.compute_lora_fingerprint(ab_1) == reg.compute_lora_fingerprint(ba_1));
        CHECK(reg.compute_lora_fingerprint(ab_1) != fp_a075);

        // Same ID with different weights MUST produce a different content_hash & fingerprint!
        LoraRegistry reg2;
        REQUIRE(reg2.load_from_gguf("mem/fb.gguf", "a", 0.75f, &fs).ok());
        CHECK(reg2.compute_lora_fingerprint(a_075) != fp_a075);

        // Manual register_adapter with content_hash==0 auto-computes non-zero content_hash
        auto manual_w = load_lora_adapter_host("mem/fa.gguf", "manual", 1.0f, &fs);
        REQUIRE(manual_w.ok());
        manual_w.value().spec.content_hash = 0ull;
        REQUIRE(reg2.register_adapter(std::move(manual_w.value())).ok());
        CHECK(reg2.find("manual")->spec.content_hash != 0ull);
    }

    // 4. Protocol parsing across all 4 endpoints: omitted/null vs []/"none" opt-out vs default-scale flag
    {
        RuntimeConfigSnapshot rc{};

        // Omitted & null => lora_explicit == false
        auto r_omit = parse_openai_chat_request(
            nlohmann::json{{"model", "m"}, {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})}},
            rc, "m");
        REQUIRE(r_omit.ok());
        CHECK_FALSE(r_omit.value().lora_explicit);
        CHECK(r_omit.value().lora_adapters.empty());

        auto r_null = parse_openai_completions_request(
            nlohmann::json{{"model", "m"}, {"prompt", "hi"}, {"lora", nullptr}}, rc, "m");
        REQUIRE(r_null.ok());
        CHECK_FALSE(r_null.value().lora_explicit);

        // Explicit opt-out: "none" (case-insensitive) & []
        auto r_none = parse_anthropic_messages_request(
            nlohmann::json{{"model", "m"}, {"max_tokens", 8},
                           {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                           {"lora", "NoNe"}},
            rc, "m");
        REQUIRE(r_none.ok());
        CHECK(r_none.value().lora_explicit);
        CHECK(r_none.value().lora_adapters.empty());

        auto r_arr0 = parse_openai_responses_request(
            nlohmann::json{{"model", "m"}, {"input", "hi"}, {"lora", nlohmann::json::array()}}, rc, "m");
        REQUIRE(r_arr0.ok());
        CHECK(r_arr0.value().lora_explicit);
        CHECK(r_arr0.value().lora_adapters.empty());

        // String form & object without scale set use_default_scale = true
        auto r_str = parse_openai_responses_request(
            nlohmann::json{{"model", "m"}, {"input", "hi"}, {"lora", "ablit"}}, rc, "m");
        REQUIRE(r_str.ok());
        CHECK(r_str.value().lora_explicit);
        REQUIRE(r_str.value().lora_adapters.size() == 1u);
        CHECK(r_str.value().lora_adapters[0].adapter_id == "ablit");
        CHECK(r_str.value().lora_adapters[0].use_default_scale);

        auto r_obj = parse_openai_chat_request(
            nlohmann::json{{"model", "m"},
                           {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                           {"lora", nlohmann::json::array({{{"id", "a"}}, {{"id", "b"}, {"scale", 0.5}}})}},
            rc, "m");
        REQUIRE(r_obj.ok());
        CHECK(r_obj.value().lora_explicit);
        REQUIRE(r_obj.value().lora_adapters.size() == 2u);
        CHECK(r_obj.value().lora_adapters[0].use_default_scale);
        CHECK_FALSE(r_obj.value().lora_adapters[1].use_default_scale);
        CHECK(r_obj.value().lora_adapters[1].scale == doctest::Approx(0.5f));
    }

    // 5. Additional edge coverage: compute_lora_fingerprint NaN/negative/unknown,
    //    lora_reference_cpu use_default_scale, lora_embedding_reference_cpu shape errors,
    //    and LoraHook::apply_embedding_delta CPU validation + empty/zero host guards.
    {
        InMemFs fs;
        SyntheticLoraSpec sp{};
        sp.alpha = 4.0f;
        SyntheticLoraPairSpec lp{};
        lp.layer_idx = 0u;
        lp.proj      = ProjectionKind::AttnQ;
        lp.in_dim    = 4u;
        lp.out_dim   = 4u;
        lp.rank      = 2u;
        lp.qtype     = GgufQuantType::F16;
        lp.a_f32.assign(8u, 0.5f);
        lp.b_f32.assign(8u, 0.25f);
        sp.pairs.push_back(lp);

        SyntheticLoraPairSpec ep{};
        ep.layer_idx = 0u;
        ep.proj      = ProjectionKind::TokenEmbd;
        ep.in_dim    = 5u;
        ep.out_dim   = 4u;
        ep.rank      = 2u;
        ep.qtype     = GgufQuantType::F16;
        ep.a_f32.assign(10u, 0.5f);
        ep.b_f32.assign(8u, 0.25f);
        sp.pairs.push_back(ep);

        REQUIRE(write_synthetic_lora_gguf("mem/edge_lora.gguf", sp, &fs).ok());
        auto w = load_lora_adapter_host("mem/edge_lora.gguf", "edge", 0.5f, &fs);
        REQUIRE(w.ok());

        LoraHook hook;
        REQUIRE(hook.registry().register_adapter(std::move(w.value())).ok());

        // Non-finite, negative, and unknown adapter IDs in compute_lora_fingerprint
        const std::vector<ActiveLoraRef> weird_refs = {
            ActiveLoraRef{"edge", std::numeric_limits<float>::quiet_NaN(), false},
            ActiveLoraRef{"edge", -1.0f, false},
            ActiveLoraRef{"ghost_id", 1.0f, true},
        };
        CHECK(hook.registry().compute_lora_fingerprint(weird_refs) != 0ull);
        const std::vector<ActiveLoraRef> only_bad = {
            ActiveLoraRef{"edge", std::numeric_limits<float>::quiet_NaN(), false},
            ActiveLoraRef{"edge", -0.5f, false},
        };
        CHECK(hook.registry().compute_lora_fingerprint(only_bad) == 0ull);

        // lora_reference_cpu with use_default_scale = true
        std::vector<uint16_t> x_f16(4u, f32_to_f16(1.0f));
        std::vector<float> y_def(4u, 0.0f);
        const std::vector<ActiveLoraRef> ref_def = {ActiveLoraRef{"edge", 99.0f, true}};
        REQUIRE(lora_reference_cpu(
                    hook.registry(), ref_def, 0u, ProjectionKind::AttnQ,
                    x_f16, y_def, {}, 1u, 4u, 4u, 0u).ok());
        CHECK(y_def[0] > 0.0f);

        // lora_embedding_reference_cpu shape mismatch (vocab mismatch + hidden mismatch)
        const std::vector<int32_t> tids = {0};
        std::vector<float> res(8u, 0.0f);
        CHECK_FALSE(lora_embedding_reference_cpu(
                        hook.registry(), ref_def, tids, res, 4u, 99u).ok());
        CHECK_FALSE(lora_embedding_reference_cpu(
                        hook.registry(), ref_def, tids, res, 8u, 5u).ok());

        // LoraHook::apply_embedding_delta_host empty/zero early returns + CPU apply_embedding_delta validation
        REQUIRE(hook.set_active_adapters(ref_def).ok());
        CHECK(hook.apply_embedding_delta_host({}, res, 4u, 5u).ok());
        CHECK(hook.apply_embedding_delta_host(tids, res, 0u, 5u).ok());
        valinor::engine::runtime::HipStream dummy_stream;
        int32_t dummy_tid = 0;
        float dummy_res   = 0.0f;
        CHECK(hook.apply_embedding_delta(dummy_stream, &dummy_tid, 0u, &dummy_res, 4u, 5u).ok());
        CHECK(hook.apply_embedding_delta(dummy_stream, nullptr, 1u, &dummy_res, 4u, 5u).code ==
              ErrorCode::InvalidArgument);
        CHECK(hook.apply_embedding_delta(dummy_stream, &dummy_tid, 1u, &dummy_res, 4u, 0u).code ==
              ErrorCode::InvalidArgument);
        CHECK(hook.apply_embedding_delta(dummy_stream, &dummy_tid, 1u, &dummy_res, 4u, 5u).code ==
              ErrorCode::InvalidArgument); // GPU ranks uninitialized
    }
}

TEST_CASE("WP 2.3C: estimate_lora_gguf_vram_bytes & list estimator (F32/F16/BF16, token_embd, errors)") {
    InMemFs fs;
    auto align256 = [](uint64_t v) -> uint64_t { return (v + 255ull) & ~255ull; };

    // 1. F16, F32, and BF16 LoRA GGUFs with identical shapes (projection + token_embd) must yield
    //    identical per-rank FP16 weight slab bytes (256 B aligned per tensor), matching LoraHook::init_gpu_ranks().
    auto make_spec = [](GgufQuantType qt) {
        SyntheticLoraSpec sp{};
        sp.name         = "vram-est-lora";
        sp.architecture = "muse-glimmer";
        sp.alpha        = 32.0f;

        SyntheticLoraPairSpec q{};
        q.layer_idx = 0u;
        q.proj      = ProjectionKind::AttnQ;
        q.in_dim    = 128u;
        q.out_dim   = 64u;
        q.rank      = 16u;
        q.qtype     = qt;
        sp.pairs.push_back(q);

        SyntheticLoraPairSpec ffn{};
        ffn.layer_idx = 1u;
        ffn.proj      = ProjectionKind::FfnDown;
        ffn.in_dim    = 96u;
        ffn.out_dim   = 128u;
        ffn.rank      = 12u; // intentionally non-256-aligned byte size to verify 256 B alignment
        ffn.qtype     = qt;
        sp.pairs.push_back(ffn);

        SyntheticLoraPairSpec emb{};
        emb.layer_idx = 0u;
        emb.proj      = ProjectionKind::TokenEmbd;
        emb.in_dim    = 257u; // vocab_size
        emb.out_dim   = 128u; // hidden_size
        emb.rank      = 8u;
        emb.qtype     = qt;
        sp.pairs.push_back(emb);

        return sp;
    };

    const uint64_t expected_one =
        align256(128ull * 16ull * 2ull) + align256(16ull * 64ull * 2ull) +
        align256(96ull * 12ull * 2ull) + align256(12ull * 128ull * 2ull) +
        align256(8ull * 257ull * 2ull) + align256(8ull * 128ull * 2ull);

    REQUIRE(write_synthetic_lora_gguf("mem/lora_f16.gguf", make_spec(GgufQuantType::F16), &fs).ok());
    REQUIRE(write_synthetic_lora_gguf("mem/lora_f32.gguf", make_spec(GgufQuantType::F32), &fs).ok());
    REQUIRE(write_synthetic_lora_gguf("mem/lora_bf16.gguf", make_spec(GgufQuantType::BF16), &fs).ok());

    const auto r_f16  = estimate_lora_gguf_vram_bytes("mem/lora_f16.gguf", &fs);
    const auto r_f32  = estimate_lora_gguf_vram_bytes("mem/lora_f32.gguf", &fs);
    const auto r_bf16 = estimate_lora_gguf_vram_bytes("mem/lora_bf16.gguf", &fs);
    REQUIRE(r_f16.ok());
    REQUIRE(r_f32.ok());
    REQUIRE(r_bf16.ok());
    CHECK(r_f16.value() == expected_one);
    CHECK(r_f32.value() == expected_one);
    CHECK(r_bf16.value() == expected_one);

    // 2. Multi-adapter list summing + per-rank activation scratch (max(max_batch, 32) * 256 * 4)
    {
        const std::vector<std::filesystem::path> empty_list;
        auto r0 = estimate_lora_list_vram_bytes(empty_list, 2048u, &fs);
        REQUIRE(r0.ok());
        CHECK(r0.value() == 0ull);

        const std::vector<std::filesystem::path> two = {"mem/lora_f16.gguf", "mem/lora_f32.gguf"};
        auto r2 = estimate_lora_list_vram_bytes(two, 2048u, &fs);
        REQUIRE(r2.ok());
        CHECK(r2.value() == 2ull * expected_one + 2048ull * kMaxLoraRank * sizeof(float));

        auto r_small_b = estimate_lora_list_vram_bytes(two, 8u, &fs);
        REQUIRE(r_small_b.ok());
        CHECK(r_small_b.value() == 2ull * expected_one + 32ull * kMaxLoraRank * sizeof(float));

        const std::vector<std::filesystem::path> with_bad = {"mem/lora_f16.gguf", "mem/missing.gguf"};
        CHECK_FALSE(estimate_lora_list_vram_bytes(with_bad, 2048u, &fs).ok());
    }

    // 3. Error & edge branches: missing file, non-adapter metadata, zero LoRA tensors, 1D shape, unsupported quant
    CHECK_FALSE(estimate_lora_gguf_vram_bytes("mem/does_not_exist.gguf", &fs).ok());

    auto write_raw_gguf = [&](const std::filesystem::path& p,
                              const std::vector<std::pair<std::string, std::string>>& str_kvs,
                              const std::vector<std::tuple<std::string, std::vector<uint64_t>, uint32_t, uint64_t>>& tensors) {
        std::vector<uint8_t> b;
        auto push_u32 = [&](uint32_t v) {
            const size_t pos = b.size();
            b.resize(pos + 4u);
            std::memcpy(b.data() + pos, &v, 4u);
        };
        auto push_u64 = [&](uint64_t v) {
            const size_t pos = b.size();
            b.resize(pos + 8u);
            std::memcpy(b.data() + pos, &v, 8u);
        };
        auto push_str = [&](std::string_view s) {
            push_u64(s.size());
            b.insert(b.end(), s.begin(), s.end());
        };
        push_u32(0x46554747u); // GGUF
        push_u32(3u);
        push_u64(tensors.size());
        push_u64(str_kvs.size());
        for (const auto& [k, v] : str_kvs) {
            push_str(k);
            push_u32(static_cast<uint32_t>(valinor::core::GgufValueType::String));
            push_str(v);
        }
        uint64_t rel_off = 0u;
        for (const auto& [name, dims, qtype, nbytes] : tensors) {
            push_str(name);
            push_u32(static_cast<uint32_t>(dims.size()));
            for (uint64_t d : dims) push_u64(d);
            push_u32(qtype);
            push_u64(rel_off);
            rel_off += ((nbytes + 31ull) & ~31ull);
        }
        while ((b.size() % 32u) != 0u) b.push_back(0u);
        b.resize(b.size() + static_cast<size_t>(rel_off), 0u);
        REQUIRE(fs.write_all(p, b).ok());
    };

    // Missing adapter metadata
    write_raw_gguf("mem/not_adapter.gguf", {{"general.type", "model"}}, {});
    CHECK(estimate_lora_gguf_vram_bytes("mem/not_adapter.gguf", &fs).status().code == ErrorCode::CorruptFormat);

    // Adapter metadata present, only non-LoRA tensor (hits continue + zero LoRA tensors)
    write_raw_gguf("mem/empty_lora.gguf",
                   {{"general.type", "adapter"}, {"adapter.type", "lora"}},
                   {{"blk.0.attn_norm.weight", {16u}, static_cast<uint32_t>(GgufQuantType::F16), 32u}});
    CHECK(estimate_lora_gguf_vram_bytes("mem/empty_lora.gguf", &fs).status().code == ErrorCode::CorruptFormat);

    // 1D LoRA tensor -> CorruptFormat
    write_raw_gguf("mem/bad_dims_lora.gguf",
                   {{"general.type", "adapter"}, {"adapter.type", "lora"}},
                   {{"blk.0.attn_q.weight.lora_a", {16u}, static_cast<uint32_t>(GgufQuantType::F16), 32u}});
    CHECK(estimate_lora_gguf_vram_bytes("mem/bad_dims_lora.gguf", &fs).status().code == ErrorCode::CorruptFormat);

    // Unsupported quant type (Q4_0) on LoRA tensor -> UnsupportedFormat
    write_raw_gguf("mem/bad_quant_lora.gguf",
                   {{"general.type", "adapter"}, {"adapter.type", "lora"}},
                   {{"blk.0.attn_q.weight.lora_a", {32u, 4u}, static_cast<uint32_t>(GgufQuantType::Q4_0), 72u}});
    CHECK(estimate_lora_gguf_vram_bytes("mem/bad_quant_lora.gguf", &fs).status().code == ErrorCode::UnsupportedFormat);

    // 4. CAT3-R5-M1: FfnGate / FfnUp adapters MUST include exact ffn_up_scratch_f16 bytes
    //    (max_T * max_ffn_up_out * sizeof(uint16_t), matching LoraHook::upload_adapter_to_rank()!).
    {
        auto make_mlp_spec = [](ProjectionKind proj, uint32_t in_dim, uint32_t out_dim, uint32_t rank) {
            SyntheticLoraSpec sp{};
            sp.name         = "mlp-scratch-lora";
            sp.architecture = "muse-glimmer";
            sp.alpha        = 16.0f;
            SyntheticLoraPairSpec p{};
            p.layer_idx = 0u;
            p.proj      = proj;
            p.in_dim    = in_dim;
            p.out_dim   = out_dim;
            p.rank      = rank;
            p.qtype     = GgufQuantType::F16;
            sp.pairs.push_back(p);
            return sp;
        };

        // FfnGate adapter (out_dim = 512) -> weight slab + 2048 * 512 * 2 ffn_up_scratch_f16
        REQUIRE(write_synthetic_lora_gguf(
                    "mem/lora_ffn_gate.gguf", make_mlp_spec(ProjectionKind::FfnGate, 256u, 512u, 16u), &fs)
                    .ok());
        const uint64_t gate_weights = align256(256ull * 16ull * 2ull) + align256(16ull * 512ull * 2ull);
        const uint64_t gate_scratch_2k = 2048ull * 512ull * sizeof(uint16_t);
        const auto r_gate = estimate_lora_gguf_vram_bytes("mem/lora_ffn_gate.gguf", &fs);
        REQUIRE(r_gate.ok());
        CHECK(r_gate.value() == gate_weights + gate_scratch_2k);

        // FfnUp adapter with larger out_dim = 1024 -> weight slab + 2048 * 1024 * 2 ffn_up_scratch_f16
        REQUIRE(write_synthetic_lora_gguf(
                    "mem/lora_ffn_up.gguf", make_mlp_spec(ProjectionKind::FfnUp, 256u, 1024u, 8u), &fs)
                    .ok());
        const uint64_t up_weights = align256(256ull * 8ull * 2ull) + align256(8ull * 1024ull * 2ull);
        const uint64_t up_scratch_2k = 2048ull * 1024ull * sizeof(uint16_t);
        const auto r_up = estimate_lora_gguf_vram_bytes("mem/lora_ffn_up.gguf", &fs);
        REQUIRE(r_up.ok());
        CHECK(r_up.value() == up_weights + up_scratch_2k);

        // Muse 30B-scale FfnUp header (out_dim = 19968) via raw GGUF -> exact +78 MiB (81,788,928 B) at T=2048
        const uint64_t muse_in  = 6656ull;
        const uint64_t muse_out = 19968ull;
        const uint64_t muse_r   = 16ull;
        write_raw_gguf("mem/lora_muse_ffn_up.gguf",
                       {{"general.type", "adapter"}, {"adapter.type", "lora"}},
                       {
                           {"blk.0.ffn_up.weight.lora_a", {muse_in, muse_r},
                            static_cast<uint32_t>(GgufQuantType::F16), muse_in * muse_r * 2ull},
                           {"blk.0.ffn_up.weight.lora_b", {muse_r, muse_out},
                            static_cast<uint32_t>(GgufQuantType::F16), muse_r * muse_out * 2ull},
                       });
        const uint64_t muse_weights = align256(muse_in * muse_r * 2ull) + align256(muse_r * muse_out * 2ull);
        const uint64_t muse_scratch_2k = 2048ull * muse_out * sizeof(uint16_t); // 81,788,928 B = 78.000 MiB
        CHECK(muse_scratch_2k == 78ull * 1024ull * 1024ull);
        const auto r_muse = estimate_lora_gguf_vram_bytes("mem/lora_muse_ffn_up.gguf", &fs);
        REQUIRE(r_muse.ok());
        CHECK(r_muse.value() == muse_weights + muse_scratch_2k);

        // List estimator shares ONE ffn_up_scratch_f16 sized to max(max_batch, 32) * global_max_ffn_up_out * 2
        const std::vector<std::filesystem::path> mlp_list = {
            "mem/lora_ffn_gate.gguf", "mem/lora_ffn_up.gguf", "mem/lora_f16.gguf"};
        const auto r_list_4k = estimate_lora_list_vram_bytes(mlp_list, 4096u, &fs);
        REQUIRE(r_list_4k.ok());
        const uint64_t expected_list_4k =
            gate_weights + up_weights + expected_one +
            4096ull * kMaxLoraRank * sizeof(float) +
            4096ull * 1024ull * sizeof(uint16_t);
        CHECK(r_list_4k.value() == expected_list_4k);

        // Small max_batch clamps eff_max_t to 32
        const auto r_list_small = estimate_lora_list_vram_bytes(mlp_list, 8u, &fs);
        REQUIRE(r_list_small.ok());
        const uint64_t expected_list_32 =
            gate_weights + up_weights + expected_one +
            32ull * kMaxLoraRank * sizeof(float) +
            32ull * 1024ull * sizeof(uint16_t);
        CHECK(r_list_small.value() == expected_list_32);
    }
}

// ===========================================================================
// 9. M2 Audit C1: TP=2 LoRA Sharding Equivalence Across All 14 Projection Kinds
//    (Row-parallel A-col slicing, 5-span gathered Mamba-2 SsmIn, Contiguous
//     col-parallel B-row slicing, Replicated TokenEmbd, & Multi-GPU Safety Guards)
// ===========================================================================
TEST_CASE("M2 Audit C1: TP=2 LoRA sharding equivalence across all 14 projection kinds & safety guards") {
    using namespace valinor::engine::blocks;
    using namespace valinor::engine::models;
    using namespace valinor::engine::runtime;

    InMemFs fs;
    constexpr uint32_t kT          = 5u;
    constexpr uint32_t kH          = 32u;
    constexpr uint32_t kHeadDim    = 8u;
    constexpr uint32_t kNHeadQ     = 4u;  // q_dim = 32
    constexpr uint32_t kNHeadKv    = 2u;  // kv_dim = 16
    constexpr uint32_t kQDim       = kNHeadQ * kHeadDim;
    constexpr uint32_t kKvDim      = kNHeadKv * kHeadDim;
    constexpr uint32_t kFfnSize    = 64u;
    constexpr uint32_t kSharedFfn  = 32u;
    constexpr uint32_t kVocab      = 48u;
    constexpr uint32_t kRank1      = 4u;
    constexpr uint32_t kRank2      = 2u;

    Mamba2Config mcfg{};
    mcfg.d_model  = kH;
    mcfg.n_heads  = 4u;
    mcfg.head_dim = 8u; // d_inner = 32
    mcfg.n_groups = 2u;
    mcfg.d_state  = 16u; // bc = 32
    mcfg.d_conv   = 4u;
    const uint32_t kDInner  = mcfg.d_inner();  // 32
    const uint32_t kProjDim = mcfg.proj_dim(); // 32+32+32+32+4 = 132

    auto mshards_res = compute_mamba2_tp_shards(mcfg, 2u);
    REQUIRE(mshards_res.ok());
    const auto& mshards = mshards_res.value();
    REQUIRE(mshards.size() == 2u);

    // Verify compute_mamba2_ssm_in_row_spans: exact 5 spans per rank, disjoint union covers [0, kProjDim)
    auto spans0_res = compute_mamba2_ssm_in_row_spans(mcfg, mshards[0]);
    auto spans1_res = compute_mamba2_ssm_in_row_spans(mcfg, mshards[1]);
    REQUIRE(spans0_res.ok());
    REQUIRE(spans1_res.ok());
    REQUIRE(spans0_res.value().size() == 5u);
    REQUIRE(spans1_res.value().size() == 5u);
    {
        std::vector<uint32_t> cover(kProjDim, 0u);
        for (const auto& s : spans0_res.value()) {
            for (uint32_t i = s.start; i < s.start + s.count; ++i) ++cover[i];
        }
        for (const auto& s : spans1_res.value()) {
            for (uint32_t i = s.start; i < s.start + s.count; ++i) ++cover[i];
        }
        for (uint32_t c : cover) {
            CHECK(c == 1u);
        }
        // Error branches for compute_mamba2_ssm_in_row_spans
        Mamba2Config bad_mcfg = mcfg;
        bad_mcfg.d_model      = 0u;
        CHECK_FALSE(compute_mamba2_ssm_in_row_spans(bad_mcfg, mshards[0]).ok());
        Mamba2TpShard bad_sh = mshards[0];
        bad_sh.d_inner_start = kDInner;
        CHECK_FALSE(compute_mamba2_ssm_in_row_spans(mcfg, bad_sh).ok());
        bad_sh               = mshards[0];
        bad_sh.group_start   = mcfg.n_groups;
        CHECK_FALSE(compute_mamba2_ssm_in_row_spans(mcfg, bad_sh).ok());
        bad_sh               = mshards[0];
        bad_sh.head_start    = mcfg.n_heads;
        CHECK_FALSE(compute_mamba2_ssm_in_row_spans(mcfg, bad_sh).ok());
    }

    // Build Dense (asymmetric FFN 48/16 & vocab 32/16) and NemotronHMoe (per-layer MoE override) TP=2 plans
    const std::array<DenseRankShardGeometry, 2> dense_geom = {{
        DenseRankShardGeometry{0, RankKvHeadAssignment{0u, 0u, 2u, 0u, 1u, 1u, false}, ShardRange{0u, 48u}, ShardRange{0u, 32u}},
        DenseRankShardGeometry{1, RankKvHeadAssignment{1u, 2u, 2u, 1u, 1u, 1u, false}, ShardRange{48u, 64u}, ShardRange{32u, 48u}},
    }};
    const LoraTpShardPlan dense_plan = build_dense_lora_tp_shard_plan(dense_geom, kHeadDim);
    REQUIRE(dense_plan.world_size() == 2u);
    CHECK_FALSE(dense_plan.empty());

    const std::array<NemotronRankShardGeometry, 2> nemo_geom = {{
        NemotronRankShardGeometry{
            0, RankKvHeadAssignment{0u, 0u, 2u, 0u, 1u, 1u, false}, mshards[0], ShardRange{0u, 32u},
            {NemotronSharedFfnLayerShard{1u, 0u, 16u}, NemotronSharedFfnLayerShard{3u, 0u, 24u}}},
        NemotronRankShardGeometry{
            1, RankKvHeadAssignment{1u, 2u, 2u, 1u, 1u, 1u, false}, mshards[1], ShardRange{32u, 48u},
            {NemotronSharedFfnLayerShard{1u, 16u, 16u}, NemotronSharedFfnLayerShard{3u, 24u, 8u}}},
    }};
    const LoraTpShardPlan nemo_plan = build_nemotron_h_moe_lora_tp_shard_plan(nemo_geom, kHeadDim, &mcfg);
    REQUIRE(nemo_plan.world_size() == 2u);

    // Check layer override update & unloaded runner defaults
    {
        LoraRankShardPlan tmp = nemo_plan.ranks[0];
        tmp.add_layer_override(1u, ProjectionKind::MoeUp, LoraProjectionShard::make_col_parallel_contiguous(0u, 12u));
        REQUIRE(tmp.find(1u, ProjectionKind::MoeUp) != nullptr);
        CHECK(tmp.find(1u, ProjectionKind::MoeUp)->total_b_rows() == 12u);

        auto muse_r = make_muse_glimmer_runner();
        auto nemo_r = make_nemotron_h_moe_runner();
        CHECK(muse_r->build_lora_tp_shard_plan().empty());
        CHECK(nemo_r->build_lora_tp_shard_plan().empty());
        // Base IModelRunner default returns empty
        const LoraTpShardPlan no_mamba_plan = build_nemotron_h_moe_lora_tp_shard_plan(nemo_geom, kHeadDim, nullptr);
        CHECK(no_mamba_plan.ranks[0].find(0u, ProjectionKind::SsmIn) == nullptr);
    }

    // Build two adapters covering ALL 14 ProjectionKinds (incl. layer 3 MoE override)
    auto make_all_proj_spec = [&](uint32_t r, uint64_t seed, float alpha) {
        SyntheticLoraSpec sp{};
        sp.architecture = "nemotron_h_moe";
        sp.alpha        = alpha;
        sp.seed         = seed;
        sp.pairs        = {
            SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ,     kH,         kQDim,      r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::AttnK,     kH,         kKvDim,     r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::AttnV,     kH,         kKvDim,     r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::AttnGate,  kH,         kQDim,      r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::AttnO,     kQDim,      kH,         r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::FfnGate,   kH,         kFfnSize,   r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::FfnUp,     kH,         kFfnSize,   r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::FfnDown,   kFfnSize,   kH,         r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::SsmIn,     kH,         kProjDim,   r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::SsmOut,    kDInner,    kH,         r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{1u, ProjectionKind::MoeUp,     kH,         kSharedFfn, r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{1u, ProjectionKind::MoeDown,   kSharedFfn, kH,         r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{3u, ProjectionKind::MoeUp,     kH,         kSharedFfn, r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{3u, ProjectionKind::MoeDown,   kSharedFfn, kH,         r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::LmHead,    kH,         kVocab,     r, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::TokenEmbd, kVocab,     kH,         r, GgufQuantType::F16, {}, {}},
        };
        return sp;
    };
    REQUIRE(write_synthetic_lora_gguf("mem/c1_a1.gguf", make_all_proj_spec(kRank1, 0xC101ULL, 8.0f), &fs).ok());
    REQUIRE(write_synthetic_lora_gguf("mem/c1_a2.gguf", make_all_proj_spec(kRank2, 0xC102ULL, 4.0f), &fs).ok());

    LoraRegistry reg;
    REQUIRE(reg.load_from_gguf("mem/c1_a1.gguf", "a1", 0.75f, &fs).ok());
    REQUIRE(reg.load_from_gguf("mem/c1_a2.gguf", "a2", 0.40f, &fs).ok());
    const std::array<ActiveLoraRef, 3> active = {
        ActiveLoraRef{"a1", 0.75f, false},
        ActiveLoraRef{"a2", 1.0f, true},  // uses default_scale = 0.40
        ActiveLoraRef{"a1", 0.0f, false}, // zero-scale no-op
    };

    auto make_x_f16 = [](uint32_t rows, uint32_t cols, uint32_t seed) {
        std::vector<uint16_t> x(static_cast<size_t>(rows) * cols);
        for (size_t i = 0u; i < x.size(); ++i) {
            const float v = 0.6f * std::sin(static_cast<float>(i + seed * 19u) * 0.17f);
            x[i] = f32_to_f16(v);
        }
        return x;
    };
    auto slice_cols = [](const std::vector<uint16_t>& x, uint32_t T, uint32_t full_in, uint32_t c0, uint32_t cnt) {
        std::vector<uint16_t> sub(static_cast<size_t>(T) * cnt);
        for (uint32_t t = 0u; t < T; ++t) {
            std::memcpy(sub.data() + static_cast<size_t>(t) * cnt,
                        x.data() + static_cast<size_t>(t) * full_in + c0,
                        static_cast<size_t>(cnt) * sizeof(uint16_t));
        }
        return sub;
    };

    // 1. Row-parallel projections (AttnO, FfnDown, SsmOut, MoeDown@1, MoeDown@3):
    //    partial_rank0 + partial_rank1 MUST equal TP=1 output!
    auto check_row_parallel = [&](const LoraTpShardPlan& plan, uint32_t layer, ProjectionKind pk,
                                  uint32_t full_in, uint32_t col0_start, uint32_t col0_cnt,
                                  uint32_t col1_start, uint32_t col1_cnt) {
        const auto x_full = make_x_f16(kT, full_in, static_cast<uint32_t>(pk) + layer * 13u);
        const auto x_r0   = slice_cols(x_full, kT, full_in, col0_start, col0_cnt);
        const auto x_r1   = slice_cols(x_full, kT, full_in, col1_start, col1_cnt);

        // Unsharded path (reproducing pre-fix C1 bug) fails on rank-0 local in_dim!
        std::vector<float> bad_r0(kT * kH, 0.0f);
        CHECK_FALSE(lora_reference_cpu(reg, active, layer, pk, x_r0, bad_r0, {}, kT, col0_cnt, kH, 0u).ok());

        // TP=1 reference
        std::vector<float> ref_tp1(kT * kH, 0.0f);
        REQUIRE(lora_reference_cpu(reg, active, layer, pk, x_full, ref_tp1, {}, kT, full_in, kH, 0u).ok());

        // TP=2 sharded rank 0 + rank 1 -> AllReduce sum
        std::vector<float> p0(kT * kH, 0.0f);
        std::vector<float> p1(kT * kH, 0.0f);
        REQUIRE(lora_sharded_reference_cpu(
            reg, active, &plan.ranks[0], 2u, layer, pk, x_r0, p0, {}, kT, col0_cnt, kH, 0u).ok());
        REQUIRE(lora_sharded_reference_cpu(
            reg, active, &plan.ranks[1], 2u, layer, pk, x_r1, p1, {}, kT, col1_cnt, kH, 0u).ok());

        float max_err = 0.0f;
        float max_mag = 0.0f;
        for (size_t i = 0u; i < ref_tp1.size(); ++i) {
            const float sum_tp2 = p0[i] + p1[i];
            max_err = std::max(max_err, std::fabs(sum_tp2 - ref_tp1[i]));
            max_mag = std::max(max_mag, std::fabs(ref_tp1[i]));
        }
        CHECK(max_mag > 1e-3f);
        CHECK_MESSAGE(max_err < 1e-5f, "Row-parallel TP=2 mismatch for " << projection_kind_name(pk) << ": " << max_err);
    };

    check_row_parallel(dense_plan, 0u, ProjectionKind::AttnO,   kQDim,      0u, 16u, 16u, 16u);
    check_row_parallel(dense_plan, 0u, ProjectionKind::FfnDown, kFfnSize,   0u, 48u, 48u, 16u);
    check_row_parallel(nemo_plan,  0u, ProjectionKind::SsmOut,  kDInner,    0u, 16u, 16u, 16u);
    check_row_parallel(nemo_plan,  1u, ProjectionKind::MoeDown, kSharedFfn, 0u, 16u, 16u, 16u);
    check_row_parallel(nemo_plan,  3u, ProjectionKind::MoeDown, kSharedFfn, 0u, 24u, 24u, 8u);

    // 2. Gathered col-parallel SsmIn (5 spans [z_r, x_r, B_r, C_r, dt_r]):
    {
        const auto x_full = make_x_f16(kT, kH, 99u);
        std::vector<float> ref_tp1(kT * kProjDim, 0.0f);
        REQUIRE(lora_reference_cpu(reg, active, 0u, ProjectionKind::SsmIn, x_full, ref_tp1, {}, kT, kH, kProjDim, 0u).ok());

        // Pre-fix bug reproduction: unsharded call with out_row_offset=0 returns Ok() with WRONG rows!
        std::vector<float> buggy_r0(kT * mshards[0].proj_dim_local, 0.0f);
        REQUIRE(lora_reference_cpu(
            reg, active, 0u, ProjectionKind::SsmIn, x_full, buggy_r0, {}, kT, kH, mshards[0].proj_dim_local, 0u).ok());

        // Fixed TP=2 gathered SsmIn on both ranks (FP32 + FP16 outputs)
        std::vector<float>    y_r0(kT * mshards[0].proj_dim_local, 0.0f);
        std::vector<float>    y_r1(kT * mshards[1].proj_dim_local, 0.0f);
        std::vector<uint16_t> y_r0_f16(kT * mshards[0].proj_dim_local, 0u);
        REQUIRE(lora_sharded_reference_cpu(
            reg, active, &nemo_plan.ranks[0], 2u, 0u, ProjectionKind::SsmIn,
            x_full, y_r0, y_r0_f16, kT, kH, mshards[0].proj_dim_local, 0u).ok());
        REQUIRE(lora_sharded_reference_cpu(
            reg, active, &nemo_plan.ranks[1], 2u, 0u, ProjectionKind::SsmIn,
            x_full, y_r1, {}, kT, kH, mshards[1].proj_dim_local, 0u).ok());

        // Confirm pre-fix unsharded output actually differed substantially from gathered rank-0 output
        float buggy_diff = 0.0f;
        for (size_t i = 0u; i < y_r0.size(); ++i) {
            buggy_diff = std::max(buggy_diff, std::fabs(buggy_r0[i] - y_r0[i]));
        }
        CHECK(buggy_diff > 1e-2f);

        // Scatter rank 0 and rank 1 gathered outputs back to global [kT, kProjDim] and compare to TP=1!
        std::vector<float> scattered(kT * kProjDim, -999.0f);
        auto scatter_rank = [&](const std::vector<float>& yr, uint32_t local_dim, const std::vector<LoraIndexSpan>& spans) {
            for (uint32_t t = 0u; t < kT; ++t) {
                uint32_t src_off = 0u;
                for (const auto& sp : spans) {
                    for (uint32_t k = 0u; k < sp.count; ++k) {
                        scattered[t * kProjDim + sp.start + k] = yr[t * local_dim + src_off + k];
                    }
                    src_off += sp.count;
                }
            }
        };
        scatter_rank(y_r0, mshards[0].proj_dim_local, spans0_res.value());
        scatter_rank(y_r1, mshards[1].proj_dim_local, spans1_res.value());

        float max_err = 0.0f;
        for (size_t i = 0u; i < ref_tp1.size(); ++i) {
            max_err = std::max(max_err, std::fabs(scattered[i] - ref_tp1[i]));
        }
        CHECK_MESSAGE(max_err < 1e-5f, "Gathered SsmIn TP=2 vs TP=1 max_err=" << max_err);
        for (size_t i = 0u; i < y_r0.size(); ++i) {
            CHECK(std::fabs(f16_to_f32(y_r0_f16[i]) - y_r0[i]) <= 2e-3f);
        }
    }

    // 3. Contiguous col-parallel projections (AttnQ/K/V/Gate, FfnGate/Up, MoeUp@1/3, LmHead):
    auto check_col_parallel = [&](const LoraTpShardPlan& plan, uint32_t layer, ProjectionKind pk,
                                  uint32_t full_out, uint32_t off0, uint32_t cnt0,
                                  uint32_t off1, uint32_t cnt1) {
        const auto x_full = make_x_f16(kT, kH, 200u + static_cast<uint32_t>(pk) + layer * 7u);
        std::vector<float> ref_tp1(kT * full_out, 0.0f);
        REQUIRE(lora_reference_cpu(reg, active, layer, pk, x_full, ref_tp1, {}, kT, kH, full_out, 0u).ok());

        std::vector<float> y0(kT * cnt0, 0.0f);
        std::vector<float> y1(kT * cnt1, 0.0f);
        REQUIRE(lora_sharded_reference_cpu(
            reg, active, &plan.ranks[0], 2u, layer, pk, x_full, y0, {}, kT, kH, cnt0, off0).ok());
        REQUIRE(lora_sharded_reference_cpu(
            reg, active, &plan.ranks[1], 2u, layer, pk, x_full, y1, {}, kT, kH, cnt1, off1).ok());

        float max_err = 0.0f;
        for (uint32_t t = 0u; t < kT; ++t) {
            for (uint32_t o = 0u; o < cnt0; ++o) {
                max_err = std::max(max_err, std::fabs(y0[t * cnt0 + o] - ref_tp1[t * full_out + off0 + o]));
            }
            for (uint32_t o = 0u; o < cnt1; ++o) {
                max_err = std::max(max_err, std::fabs(y1[t * cnt1 + o] - ref_tp1[t * full_out + off1 + o]));
            }
        }
        CHECK_MESSAGE(max_err < 1e-5f, "Col-parallel TP=2 mismatch for " << projection_kind_name(pk) << ": " << max_err);
    };

    check_col_parallel(dense_plan, 0u, ProjectionKind::AttnQ,    kQDim,      0u, 16u, 16u, 16u);
    check_col_parallel(dense_plan, 0u, ProjectionKind::AttnK,    kKvDim,     0u, 8u,  8u,  8u);
    check_col_parallel(dense_plan, 0u, ProjectionKind::AttnV,    kKvDim,     0u, 8u,  8u,  8u);
    check_col_parallel(dense_plan, 0u, ProjectionKind::AttnGate, kQDim,      0u, 16u, 16u, 16u);
    check_col_parallel(dense_plan, 0u, ProjectionKind::FfnGate,  kFfnSize,   0u, 48u, 48u, 16u);
    check_col_parallel(dense_plan, 0u, ProjectionKind::FfnUp,    kFfnSize,   0u, 48u, 48u, 16u);
    check_col_parallel(nemo_plan,  1u, ProjectionKind::MoeUp,    kSharedFfn, 0u, 16u, 16u, 16u);
    check_col_parallel(nemo_plan,  3u, ProjectionKind::MoeUp,    kSharedFfn, 0u, 24u, 24u, 8u);
    check_col_parallel(dense_plan, 0u, ProjectionKind::LmHead,   kVocab,     0u, 32u, 32u, 16u);

    // 4. TokenEmbd stays replicated across all TP ranks
    {
        const auto* te_pair = reg.find("a1")->find(0u, ProjectionKind::TokenEmbd);
        REQUIRE(te_pair != nullptr);
        auto sh0 = slice_lora_pair_for_rank(*te_pair, &dense_plan.ranks[0], 2u);
        auto sh1 = slice_lora_pair_for_rank(*te_pair, &dense_plan.ranks[1], 2u);
        REQUIRE(sh0.ok());
        REQUIRE(sh1.ok());
        CHECK(sh0.value().in_dim == kVocab);
        CHECK(sh0.value().out_dim == kH);
        CHECK(sh0.value().a_f16 == te_pair->a_f16);
        CHECK(sh1.value().b_f16 == te_pair->b_f16);
    }

    // 5. Safety guards: multi-GPU upload without shard plan refuses AttnO/FfnDown/SsmIn/SsmOut/MoeDown,
    //    allows TokenEmbd & AttnQ, and catches OOB slices / bad offsets!
    {
        CHECK(projection_requires_tp_shard_plan(ProjectionKind::AttnO));
        CHECK(projection_requires_tp_shard_plan(ProjectionKind::FfnDown));
        CHECK(projection_requires_tp_shard_plan(ProjectionKind::SsmIn));
        CHECK(projection_requires_tp_shard_plan(ProjectionKind::SsmOut));
        CHECK(projection_requires_tp_shard_plan(ProjectionKind::MoeDown));
        CHECK_FALSE(projection_requires_tp_shard_plan(ProjectionKind::AttnQ));
        CHECK_FALSE(projection_requires_tp_shard_plan(ProjectionKind::TokenEmbd));
        CHECK_FALSE(projection_requires_tp_shard_plan(static_cast<ProjectionKind>(99)));

        // LoraHook::init_gpu_ranks with world_size=2 and NO shard plan refuses adapter with SsmIn/AttnO/etc.
        {
            valinor::core::ScopedDiagnosticCapture cap;
            LoraHook hook;
            REQUIRE(hook.registry().load_from_gguf("mem/c1_a1.gguf", "a1", 1.0f, &fs).ok());
            const std::array<int, 2> devs2 = {0, 1};
            auto st_no_plan = hook.init_gpu_ranks(devs2, 16u, 0u, nullptr);
            CHECK(st_no_plan.code == ErrorCode::InvalidArgument);
            CHECK(cap.count() >= 1u);

            // Wrong shard_plan world_size rejected
            LoraTpShardPlan bad_ws_plan;
            bad_ws_plan.ranks.push_back(dense_plan.ranks[0]);
            CHECK(hook.init_gpu_ranks(devs2, 16u, 0u, &bad_ws_plan).code == ErrorCode::InvalidArgument);
        }

        // TokenEmbd-only & AttnQ-only adapters are allowed on world_size=2 without shard plan (hit UnsupportedHardware on CPU)
        {
            SyntheticLoraSpec te_only{};
            te_only.pairs = {
                SyntheticLoraPairSpec{0u, ProjectionKind::TokenEmbd, kVocab, kH, 2u, GgufQuantType::F16, {}, {}},
                SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, kH, kQDim, 2u, GgufQuantType::F16, {}, {}},
            };
            REQUIRE(write_synthetic_lora_gguf("mem/c1_te_q.gguf", te_only, &fs).ok());
            LoraHook hook;
            REQUIRE(hook.registry().load_from_gguf("mem/c1_te_q.gguf", "teq", 1.0f, &fs).ok());
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
            const std::array<int, 2> devs2 = {0, 1};
            CHECK(hook.init_gpu_ranks(devs2, 16u, 0u, nullptr).code == ErrorCode::UnsupportedHardware);
#endif
        }

        // slice_lora_pair_for_rank error & idle-rank branches
        {
            LoraTensorPairHost bad_pair = *reg.find("a1")->find(0u, ProjectionKind::AttnO);
            bad_pair.rank               = 0u;
            CHECK_FALSE(slice_lora_pair_for_rank(bad_pair, &dense_plan.ranks[0], 2u).ok());
            bad_pair.rank = kMaxLoraRank + 1u;
            CHECK_FALSE(slice_lora_pair_for_rank(bad_pair, &dense_plan.ranks[0], 2u).ok());
            bad_pair = *reg.find("a1")->find(0u, ProjectionKind::AttnO);
            bad_pair.a_f16.pop_back();
            CHECK_FALSE(slice_lora_pair_for_rank(bad_pair, &dense_plan.ranks[0], 2u).ok());

            const auto& good_o = *reg.find("a1")->find(0u, ProjectionKind::AttnO);
            const auto& good_q = *reg.find("a1")->find(0u, ProjectionKind::AttnQ);
            {
                valinor::core::ScopedDiagnosticCapture cap;
                LoraRankShardPlan oob_plan{};
                oob_plan.set_default(ProjectionKind::AttnO, LoraProjectionShard::make_row_parallel(20u, 32u));
                oob_plan.set_default(ProjectionKind::AttnQ, LoraProjectionShard::make_col_parallel_contiguous(20u, 32u));
                CHECK_FALSE(slice_lora_pair_for_rank(good_o, &oob_plan, 2u).ok());
                CHECK_FALSE(slice_lora_pair_for_rank(good_q, &oob_plan, 2u).ok());
                CHECK(cap.count() >= 2u);
            }

            // Idle rank (0 local cols / 0 local rows)
            LoraRankShardPlan idle_plan{};
            idle_plan.set_default(ProjectionKind::AttnO, LoraProjectionShard::make_row_parallel(kQDim, 0u));
            idle_plan.set_default(ProjectionKind::AttnQ, LoraProjectionShard::make_col_parallel_contiguous(kQDim, 0u));
            auto sh_idle_o = slice_lora_pair_for_rank(good_o, &idle_plan, 2u);
            auto sh_idle_q = slice_lora_pair_for_rank(good_q, &idle_plan, 2u);
            REQUIRE(sh_idle_o.ok());
            REQUIRE(sh_idle_q.ok());
            CHECK(sh_idle_o.value().in_dim == 0u);
            CHECK(sh_idle_q.value().out_dim == 0u);

            // lora_sharded_reference_cpu edge cases & error propagation
            const auto x_one = make_x_f16(1u, kH, 1u);
            std::vector<float> y_one(kQDim, 0.0f);
            std::vector<uint16_t> y_one_f16(kQDim, 0u);
            const std::array<ActiveLoraRef, 1> bad_act = {ActiveLoraRef{"missing", 1.0f}};
            CHECK_FALSE(lora_sharded_reference_cpu(reg, bad_act, &dense_plan.ranks[0], 2u, 0u, ProjectionKind::AttnQ, x_one, y_one, {}, 1u, kH, 16u, 0u).ok());
            CHECK(lora_sharded_reference_cpu(reg, {}, &dense_plan.ranks[0], 2u, 0u, ProjectionKind::AttnQ, x_one, y_one, {}, 1u, kH, 16u, 0u).ok());
            CHECK(lora_sharded_reference_cpu(reg, active, &dense_plan.ranks[0], 2u, 0u, ProjectionKind::AttnQ, x_one, y_one, {}, 0u, kH, 16u, 0u).ok());
            CHECK_FALSE(lora_sharded_reference_cpu(reg, active, &dense_plan.ranks[0], 2u, 0u, ProjectionKind::AttnQ, {}, y_one, {}, 1u, kH, 16u, 0u).ok());
            CHECK_FALSE(lora_sharded_reference_cpu(reg, active, &dense_plan.ranks[0], 2u, 0u, ProjectionKind::AttnQ, x_one, std::span<float>(y_one.data(), 1u), {}, 1u, kH, 16u, 0u).ok());
            CHECK_FALSE(lora_sharded_reference_cpu(reg, active, &dense_plan.ranks[0], 2u, 0u, ProjectionKind::AttnQ, x_one, {}, std::span<uint16_t>(y_one_f16.data(), 1u), 1u, kH, 16u, 0u).ok());
            // Missing pair at layer 99 -> no-op
            CHECK(lora_sharded_reference_cpu(reg, active, &dense_plan.ranks[0], 2u, 99u, ProjectionKind::AttnQ, x_one, y_one, {}, 1u, kH, 16u, 0u).ok());
            // Idle rank -> clean no-op
            CHECK(lora_sharded_reference_cpu(reg, active, &idle_plan, 2u, 0u, ProjectionKind::AttnQ, x_one, y_one, {}, 1u, kH, 16u, 0u).ok());
            // Missing shard plan on world_size=2 for SsmIn -> error
            {
                valinor::core::ScopedDiagnosticCapture cap;
                CHECK_FALSE(lora_sharded_reference_cpu(reg, active, nullptr, 2u, 0u, ProjectionKind::SsmIn, x_one, y_one, {}, 1u, kH, 16u, 0u).ok());
            }
            // Offset error propagation
            CHECK_FALSE(lora_sharded_reference_cpu(reg, active, &dense_plan.ranks[1], 2u, 0u, ProjectionKind::AttnQ, x_one, y_one, {}, 1u, kH, 16u, 0u).ok());
        }

        // resolve_lora_apply_b_row_offset all branches
        CHECK_FALSE(resolve_lora_apply_b_row_offset(16u, 32u, 0u, false, 8u, 32u, 0u, "a", 0u, ProjectionKind::AttnQ).ok());
        CHECK_FALSE(resolve_lora_apply_b_row_offset(16u, 66u, 0u, true, 16u, 66u, 4u, "a", 0u, ProjectionKind::SsmIn).ok());
        CHECK_FALSE(resolve_lora_apply_b_row_offset(16u, 66u, 0u, true, 16u, 60u, 0u, "a", 0u, ProjectionKind::SsmIn).ok());
        CHECK(resolve_lora_apply_b_row_offset(16u, 66u, 0u, true, 16u, 66u, 0u, "a", 0u, ProjectionKind::SsmIn).value() == 0u);
        CHECK_FALSE(resolve_lora_apply_b_row_offset(16u, 16u, 16u, false, 16u, 16u, 8u, "a", 0u, ProjectionKind::AttnQ).ok());
        CHECK_FALSE(resolve_lora_apply_b_row_offset(16u, 16u, 16u, false, 16u, 20u, 16u, "a", 0u, ProjectionKind::AttnQ).ok());
        CHECK(resolve_lora_apply_b_row_offset(16u, 16u, 16u, false, 16u, 16u, 16u, "a", 0u, ProjectionKind::AttnQ).value() == 0u);
    }
}

// ===========================================================================
// 10. M2 Audit C3: DenseFfnBlock FfnGate / FfnUp LoRA Hook, Scratch Planner,
//     & Merged-Weight CPU Parity (T=1 & T=4, TP=1 & TP=2)
// ===========================================================================
TEST_CASE("M2 Audit C3: DenseFfnBlock FfnGate/FfnUp LoRA has_active_pair, scratch plan & merged-weight parity") {
    using namespace valinor::engine::blocks;
    using namespace valinor::engine::models;
    using namespace valinor::engine::runtime;

    InMemFs fs;
    constexpr uint32_t kH     = 32u;
    constexpr uint32_t kFfn   = 64u;
    constexpr uint32_t kRank  = 4u;
    constexpr float    kAlpha = 8.0f;
    constexpr float    kScale = 0.8f;

    SyntheticLoraSpec gate_only{};
    gate_only.alpha = kAlpha;
    gate_only.seed  = 0xC301ULL;
    gate_only.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::FfnGate, kH, kFfn, kRank, GgufQuantType::F16, {}, {}}};
    REQUIRE(write_synthetic_lora_gguf("mem/c3_gate.gguf", gate_only, &fs).ok());

    SyntheticLoraSpec up_only{};
    up_only.alpha = kAlpha;
    up_only.seed  = 0xC302ULL;
    up_only.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::FfnUp, kH, kFfn, kRank, GgufQuantType::F16, {}, {}}};
    REQUIRE(write_synthetic_lora_gguf("mem/c3_up.gguf", up_only, &fs).ok());

    SyntheticLoraSpec full_ffn{};
    full_ffn.alpha = kAlpha;
    full_ffn.seed  = 0xC303ULL;
    full_ffn.pairs = {
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnGate, kH,   kFfn, kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnUp,   kH,   kFfn, kRank, GgufQuantType::F16, {}, {}},
        SyntheticLoraPairSpec{0u, ProjectionKind::FfnDown, kFfn, kH,   kRank, GgufQuantType::F16, {}, {}},
    };
    REQUIRE(write_synthetic_lora_gguf("mem/c3_full.gguf", full_ffn, &fs).ok());

    LoraHook hook;
    REQUIRE(hook.registry().load_from_gguf("mem/c3_gate.gguf", "gate_only", 1.0f, &fs).ok());
    REQUIRE(hook.registry().load_from_gguf("mem/c3_up.gguf", "up_only", 1.0f, &fs).ok());
    REQUIRE(hook.registry().load_from_gguf("mem/c3_full.gguf", "full_ffn", 1.0f, &fs).ok());

    // 1. has_active_pair & ffn_up_scratch_f16 checks
    CHECK_FALSE(hook.has_active_pair(0u, ProjectionKind::FfnGate));
    CHECK_FALSE(hook.has_active_pair(0u, ProjectionKind::FfnUp));
    CHECK(hook.ffn_up_scratch_f16(0u, 1u, kFfn) == nullptr);

    const std::array<ActiveLoraRef, 1> act_zero = {ActiveLoraRef{"full_ffn", 0.0f}};
    REQUIRE(hook.set_active_adapters(act_zero).ok());
    CHECK_FALSE(hook.has_active_pair(0u, ProjectionKind::FfnGate));
    CHECK_FALSE(hook.has_active_pair(0u, ProjectionKind::FfnUp));

    const std::array<ActiveLoraRef, 1> act_gate = {ActiveLoraRef{"gate_only", kScale}};
    REQUIRE(hook.set_active_adapters(act_gate).ok());
    CHECK(hook.has_active_pair(0u, ProjectionKind::FfnGate));
    CHECK_FALSE(hook.has_active_pair(0u, ProjectionKind::FfnUp));
    CHECK_FALSE(hook.has_active_pair(1u, ProjectionKind::FfnGate));

    const std::array<ActiveLoraRef, 1> act_up = {ActiveLoraRef{"up_only", kScale}};
    REQUIRE(hook.set_active_adapters(act_up).ok());
    CHECK_FALSE(hook.has_active_pair(0u, ProjectionKind::FfnGate));
    CHECK(hook.has_active_pair(0u, ProjectionKind::FfnUp));

    // 2. plan_dense_ffn_lora_swiglu_scratch + DenseFfnBlock CPU validation branches
    {
        struct ScratchProvidingHook final : public ILoRAHook {
            void* buf = nullptr;
            bool  has_g = true;
            bool  has_u = false;
            bool has_active_pair(uint32_t, ProjectionKind p) const noexcept override {
                return (p == ProjectionKind::FfnGate && has_g) || (p == ProjectionKind::FfnUp && has_u);
            }
            void* ffn_up_scratch_f16(uint32_t, uint32_t, uint32_t) const noexcept override { return buf; }
            Status apply_delta(const HipStream&, uint32_t, uint32_t, ProjectionKind,
                               const void*, void*, bool, uint32_t, uint32_t, uint32_t, uint32_t) override {
                return Status::Ok();
            }
            Status apply_embedding_delta(const HipStream&, const int32_t*, uint32_t, float*, uint32_t, uint32_t) override {
                return Status::Ok();
            }
            Status apply_embedding_delta_host(std::span<const int32_t>, std::span<float>, uint32_t, uint32_t) override {
                return Status::Ok();
            }
        };

        DenseFfnConfig cfg{0u, 0u, 256u, 256u, 0u};
        std::vector<uint8_t> hook_buf(4096u, 0u);
        std::vector<uint8_t> gs_buf(65536u, 0u);
        ScratchProvidingHook sh{};
        sh.buf = hook_buf.data();

        // Invalid dims (hidden_size == 0, ffn_local_size == 0, T == 0)
        DenseFfnConfig bad_cfg = cfg;
        bad_cfg.hidden_size    = 0u;
        CHECK_FALSE(plan_dense_ffn_lora_swiglu_scratch(bad_cfg, 1u, 0u, gs_buf.data(), gs_buf.size(), &sh).ok());
        DenseFfnConfig bad_ffn_cfg = cfg;
        bad_ffn_cfg.ffn_local_size = 0u;
        CHECK_FALSE(plan_dense_ffn_lora_swiglu_scratch(bad_ffn_cfg, 1u, 0u, gs_buf.data(), gs_buf.size(), &sh).ok());
        CHECK_FALSE(plan_dense_ffn_lora_swiglu_scratch(cfg, 0u, 0u, gs_buf.data(), gs_buf.size(), &sh).ok());

        // Hook-provided scratch (incl. K=2048 split-K where min_gemm > 0!)
        auto p_hook = plan_dense_ffn_lora_swiglu_scratch(cfg, 1u, 0u, gs_buf.data(), gs_buf.size(), &sh);
        REQUIRE(p_hook.ok());
        CHECK(p_hook.value().used_hook_scratch);
        CHECK(p_hook.value().up_buf_f16 == hook_buf.data());
        DenseFfnConfig splitk_cfg{0u, 0u, 2048u, 256u, 0u};
        const size_t min_g = gemm_required_scratch_bytes(splitk_cfg.ffn_local_size, splitk_cfg.hidden_size, 1u, 2u);
        REQUIRE(min_g > 0u);
        CHECK_FALSE(plan_dense_ffn_lora_swiglu_scratch(splitk_cfg, 1u, 2u, nullptr, min_g, &sh).ok());
        CHECK_FALSE(plan_dense_ffn_lora_swiglu_scratch(splitk_cfg, 1u, 2u, gs_buf.data(), min_g - 1u, &sh).ok());
        CHECK(plan_dense_ffn_lora_swiglu_scratch(splitk_cfg, 1u, 2u, gs_buf.data(), gs_buf.size(), &sh).ok());

        // Fallback carving from gemm_scratch (null, undersized, exact fit, and with remainder)
        sh.buf = nullptr;
        {
            valinor::core::ScopedDiagnosticCapture cap;
            CHECK(plan_dense_ffn_lora_swiglu_scratch(cfg, 1u, 0u, nullptr, gs_buf.size(), &sh).error_code() == ErrorCode::OutOfMemory);
        }
        auto p_carve = plan_dense_ffn_lora_swiglu_scratch(cfg, 1u, 0u, gs_buf.data(), gs_buf.size(), &sh);
        REQUIRE(p_carve.ok());
        CHECK_FALSE(p_carve.value().used_hook_scratch);
        CHECK(p_carve.value().up_buf_f16 == gs_buf.data());

        // Exact fit with rem == 0 (for T=32 prefill where split_k==1 so min_gemm==0)
        const size_t exact_up = ((32u * 256u * 2u + 255u) & ~size_t{255u});
        auto p_exact = plan_dense_ffn_lora_swiglu_scratch(cfg, 32u, 0u, gs_buf.data(), exact_up, nullptr);
        REQUIRE(p_exact.ok());
        CHECK(p_exact.value().sub_gemm_scratch == nullptr);
        CHECK(p_exact.value().sub_gemm_scratch_bytes == 0u);

        // Insufficient scratch -> OOM + diagnostic
        {
            valinor::core::ScopedDiagnosticCapture cap;
            auto p_oom = plan_dense_ffn_lora_swiglu_scratch(cfg, 1u, 0u, gs_buf.data(), 16u, &sh);
            CHECK(p_oom.error_code() == ErrorCode::OutOfMemory);
            CHECK(cap.count() >= 1u);
        }

        // Default ILoRAHook base implementations + out-of-range LoraRankShardPlan ProjectionKind
        {
            struct MinimalHook final : public ILoRAHook {
                Status apply_delta(const HipStream&, uint32_t, uint32_t, ProjectionKind,
                                   const void*, void*, bool, uint32_t, uint32_t, uint32_t, uint32_t) override {
                    return Status::Ok();
                }
                Status apply_embedding_delta(const HipStream&, const int32_t*, uint32_t, float*, uint32_t, uint32_t) override {
                    return Status::Ok();
                }
                Status apply_embedding_delta_host(std::span<const int32_t>, std::span<float>, uint32_t, uint32_t) override {
                    return Status::Ok();
                }
            } min_hook;
            CHECK_FALSE(min_hook.has_active_pair(0u, ProjectionKind::FfnGate));
            CHECK(min_hook.ffn_up_scratch_f16(0u, 1u, 256u) == nullptr);
            CHECK(min_hook.validate_against_model_arch("muse-glimmer").ok());

            LoraRankShardPlan rp{};
            rp.set_default(static_cast<ProjectionKind>(99), LoraProjectionShard::make_row_parallel(0u, 8u));
            CHECK(rp.find(0u, static_cast<ProjectionKind>(99)) == nullptr);
        }

        // DenseFfnBlock full validation & CPU dispatch coverage
        const void* dummy_ptr = gs_buf.data();
        DenseFfnWeights fw{};
        fw.W_gate = WeightTensor::make_repacked(dummy_ptr, 256u, 256u, QuantId::Q4_K);
        fw.W_up   = WeightTensor::make_repacked(dummy_ptr, 256u, 256u, QuantId::Q4_K);
        fw.W_down = WeightTensor::make_repacked(dummy_ptr, 256u, 256u, QuantId::Q4_K);
        DenseFfnBlock fb(cfg, fw);
        HipStream dummy_s{};
        float out_dummy = 0.0f;
        const WeightTensor inv_wt{};
        WeightTensor bad_rows = fw.W_gate; bad_rows.rows = 64u;
        WeightTensor bad_cols = fw.W_gate; bad_cols.cols = 64u;

        // Invalid weights in validate() (invalid, bad rows, bad cols for each of W_gate/W_up/W_down)
        CHECK_FALSE(DenseFfnBlock(cfg, DenseFfnWeights{inv_wt,   fw.W_up,   fw.W_down}).validate().ok());
        CHECK_FALSE(DenseFfnBlock(cfg, DenseFfnWeights{bad_rows, fw.W_up,   fw.W_down}).validate().ok());
        CHECK_FALSE(DenseFfnBlock(cfg, DenseFfnWeights{bad_cols, fw.W_up,   fw.W_down}).validate().ok());
        CHECK_FALSE(DenseFfnBlock(cfg, DenseFfnWeights{fw.W_gate, inv_wt,   fw.W_down}).validate().ok());
        CHECK_FALSE(DenseFfnBlock(cfg, DenseFfnWeights{fw.W_gate, bad_rows, fw.W_down}).validate().ok());
        CHECK_FALSE(DenseFfnBlock(cfg, DenseFfnWeights{fw.W_gate, bad_cols, fw.W_down}).validate().ok());
        CHECK_FALSE(DenseFfnBlock(cfg, DenseFfnWeights{fw.W_gate, fw.W_up,  inv_wt}).validate().ok());
        CHECK_FALSE(DenseFfnBlock(cfg, DenseFfnWeights{fw.W_gate, fw.W_up,  bad_rows}).validate().ok());
        CHECK_FALSE(DenseFfnBlock(cfg, DenseFfnWeights{fw.W_gate, fw.W_up,  bad_cols}).validate().ok());

        // Idle rank (ffn_local_size == 0)
        DenseFfnConfig idle_cfg = cfg;
        idle_cfg.ffn_local_size = 0u;
        DenseFfnBlock idle_fb(idle_cfg, {});
        CHECK(idle_fb.validate().ok());
        CHECK(idle_fb.required_gemm_scratch_bytes(4u) == 0u);
        CHECK(idle_fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, dummy_ptr, gs_buf.data(), 1u, nullptr, 0u).ok());
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(idle_fb.forward_local(dummy_s, dummy_ptr, gs_buf.data(), &out_dummy, 1u, nullptr, 0u).code == ErrorCode::UnsupportedHardware);
        CHECK(idle_fb.forward_local(dummy_s, dummy_ptr, gs_buf.data(), &out_dummy, 1u, nullptr, 0u, nullptr, 0u, nullptr, nullptr, nullptr, gs_buf.data(), gs_buf.size()).code == ErrorCode::UnsupportedHardware);
#endif
        CHECK(idle_fb.forward_local(dummy_s, dummy_ptr, gs_buf.data(), &out_dummy, 0u, nullptr, 0u).ok());

        // Error branches on forward_swiglu_with_weights / forward_down_with_weights / forward_local_with_weights
        DenseFfnBlock bad_h_fb(bad_cfg, fw);
        CHECK_FALSE(bad_h_fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(bad_h_fb.forward_down_with_weights(dummy_s, fw.W_down, dummy_ptr, &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(bad_h_fb.forward_local(dummy_s, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());

        CHECK_FALSE(fb.forward_swiglu_with_weights(dummy_s, inv_wt,   fw.W_up, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_swiglu_with_weights(dummy_s, bad_rows, fw.W_up, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_swiglu_with_weights(dummy_s, bad_cols, fw.W_up, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, inv_wt,   dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, bad_rows, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, bad_cols, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, dummy_ptr, gs_buf.data(), 0u, gs_buf.data(), gs_buf.size()).ok());

        CHECK_FALSE(fb.forward_down_with_weights(dummy_s, inv_wt,   dummy_ptr, &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_down_with_weights(dummy_s, bad_rows, dummy_ptr, &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_down_with_weights(dummy_s, bad_cols, dummy_ptr, &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK(fb.forward_down_with_weights(dummy_s, fw.W_down, dummy_ptr, &out_dummy, 0u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_down_with_weights(dummy_s, fw.W_down, dummy_ptr, nullptr, 1u, gs_buf.data(), gs_buf.size()).ok());

        CHECK_FALSE(fb.forward_local_with_weights(dummy_s, DenseFfnWeights{inv_wt,   fw.W_up,   fw.W_down}, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_local_with_weights(dummy_s, DenseFfnWeights{bad_rows, fw.W_up,   fw.W_down}, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_local_with_weights(dummy_s, DenseFfnWeights{bad_cols, fw.W_up,   fw.W_down}, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_local_with_weights(dummy_s, DenseFfnWeights{fw.W_gate, inv_wt,   fw.W_down}, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_local_with_weights(dummy_s, DenseFfnWeights{fw.W_gate, bad_rows, fw.W_down}, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_local_with_weights(dummy_s, DenseFfnWeights{fw.W_gate, bad_cols, fw.W_down}, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_local_with_weights(dummy_s, DenseFfnWeights{fw.W_gate, fw.W_up,  inv_wt},   dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_local_with_weights(dummy_s, DenseFfnWeights{fw.W_gate, fw.W_up,  bad_rows}, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_local_with_weights(dummy_s, DenseFfnWeights{fw.W_gate, fw.W_up,  bad_cols}, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size()).ok());
        CHECK_FALSE(fb.forward_local(dummy_s, dummy_ptr, gs_buf.data(), nullptr, 1u, gs_buf.data(), gs_buf.size()).ok());

        // Active FfnGate/FfnUp LoRA checks: gate-only, up-only, both-off non-null hook, null buffers, scratch OOM
        CHECK_FALSE(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, nullptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size(), 0u, nullptr, nullptr, nullptr, &sh).ok());
        CHECK_FALSE(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, dummy_ptr, nullptr, 1u, gs_buf.data(), gs_buf.size(), 0u, nullptr, nullptr, nullptr, &sh).ok());
        {
            valinor::core::ScopedDiagnosticCapture cap;
            CHECK(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), 16u, 0u, nullptr, nullptr, nullptr, &sh).code == ErrorCode::OutOfMemory);
        }
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size(), 0u, nullptr, nullptr, nullptr, &sh).code == ErrorCode::UnsupportedHardware);
        sh.has_g = false; sh.has_u = true;
        CHECK(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size(), 0u, nullptr, nullptr, nullptr, &sh).code == ErrorCode::UnsupportedHardware);
        sh.has_g = false; sh.has_u = false;
        CHECK(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size(), 0u, nullptr, nullptr, nullptr, &sh).code == ErrorCode::UnsupportedHardware);
        CHECK(fb.forward_swiglu_with_weights(dummy_s, fw.W_gate, fw.W_up, dummy_ptr, gs_buf.data(), 1u, gs_buf.data(), gs_buf.size(), 0u, nullptr, nullptr, nullptr, nullptr).code == ErrorCode::UnsupportedHardware);
        CHECK(fb.forward_down_with_weights(dummy_s, fw.W_down, dummy_ptr, &out_dummy, 1u, gs_buf.data(), gs_buf.size()).code == ErrorCode::UnsupportedHardware);
        sh.has_g = true;
        CHECK(fb.forward_local(dummy_s, dummy_ptr, gs_buf.data(), &out_dummy, 1u, gs_buf.data(), gs_buf.size(), &sh).code == ErrorCode::UnsupportedHardware);
        CHECK(launch_swiglu_mul_f16(dummy_s, gs_buf.data(), hook_buf.data(), 16u).code == ErrorCode::UnsupportedHardware);
#endif
        TpWorld tp_single;
        std::array<float*, 1> parts = {&out_dummy};
        CHECK(DenseFfnBlock::allreduce_output(tp_single, parts, 1u, 256u).ok());
        const WorldConfig w2 = WorldConfig::same_gpu_virtual_world(0, 2u);
        TpWorldOptions tp_opts{};
        tp_opts.max_allreduce_bytes = 64u * 1024u;
        tp_opts.enable_p2p          = false;
        auto tp2_res = TpWorld::create(w2, tp_opts);
        if (tp2_res.ok()) {
            std::vector<float> ar0(64u * 32u, 1.0f);
            std::vector<float> ar1(64u * 32u, 2.0f);
            std::array<float*, 2> ar_ptrs = {ar0.data(), ar1.data()};
            CHECK(DenseFfnBlock::allreduce_output(tp2_res.value(), ar_ptrs, 0u, 32u).ok());
            CHECK(DenseFfnBlock::allreduce_output(tp2_res.value(), ar_ptrs, 1u, 0u).ok());
            (void)DenseFfnBlock::allreduce_output(tp2_res.value(), ar_ptrs, 1u, 32u, 64u);
            (void)DenseFfnBlock::allreduce_output(tp2_res.value(), ar_ptrs, 64u, 32u, 64u);
        }
    }

    // 3. Exact CPU merged-weight parity for FfnGate-only, FfnUp-only, and FfnGate+FfnUp+FfnDown
    //    across T=1 (decode) and T=4 (prefill) on BOTH TP=1 and TP=2!
    auto gen_w = [](uint32_t rows, uint32_t cols, uint32_t seed) {
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        for (size_t i = 0u; i < w.size(); ++i) {
            w[i] = 0.25f * std::sin(static_cast<float>(i * 3u + seed * 11u) * 0.09f);
        }
        return w;
    };
    const auto w_gate_base = gen_w(kFfn, kH, 1u);
    const auto w_up_base   = gen_w(kFfn, kH, 2u);
    const auto w_down_base = gen_w(kH, kFfn, 3u);

    auto matmul_f16_in = [](const std::vector<float>& W, const std::vector<uint16_t>& X,
                            uint32_t T, uint32_t out_d, uint32_t in_d, uint32_t row0 = 0u, uint32_t col0 = 0u, uint32_t full_in = 0u) {
        const uint32_t stride_in = (full_in > 0u) ? full_in : in_d;
        std::vector<float> Y(static_cast<size_t>(T) * out_d, 0.0f);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t o = 0u; o < out_d; ++o) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < in_d; ++k) {
                    acc += static_cast<double>(W[(row0 + o) * stride_in + (col0 + k)]) *
                           static_cast<double>(f16_to_f32(X[t * in_d + k]));
                }
                Y[t * out_d + o] = static_cast<float>(acc);
            }
        }
        return Y;
    };
    auto to_f16 = [](const std::vector<float>& v) {
        std::vector<uint16_t> out(v.size());
        for (size_t i = 0u; i < v.size(); ++i) out[i] = f32_to_f16(v[i]);
        return out;
    };
    auto merge_w = [&](const std::vector<float>& W, const std::string& adp_id, ProjectionKind pk,
                       uint32_t out_d, uint32_t in_d) {
        std::vector<float> out = W;
        const auto* adp = hook.registry().find(adp_id);
        const auto* pr  = adp ? adp->find(0u, pk) : nullptr;
        if (pr == nullptr) return out;
        const double eff = static_cast<double>(adp->effective_scale(pr->rank, kScale));
        for (uint32_t r = 0u; r < out_d; ++r) {
            for (uint32_t c = 0u; c < in_d; ++c) {
                double d = 0.0;
                for (uint32_t k = 0u; k < pr->rank; ++k) {
                    d += static_cast<double>(f16_to_f32(pr->b_f16[r * pr->rank + k])) *
                         static_cast<double>(f16_to_f32(pr->a_f16[k * in_d + c]));
                }
                out[r * in_d + c] += static_cast<float>(eff * d);
            }
        }
        return out;
    };

    const std::array<DenseRankShardGeometry, 2> tp2_geom = {{
        DenseRankShardGeometry{0, RankKvHeadAssignment{0u, 0u, 2u, 0u, 1u, 1u, false}, ShardRange{0u, 40u}, ShardRange{0u, 24u}},
        DenseRankShardGeometry{1, RankKvHeadAssignment{1u, 2u, 2u, 1u, 1u, 1u, false}, ShardRange{40u, 64u}, ShardRange{24u, 48u}},
    }};
    const LoraTpShardPlan tp2_plan = build_dense_lora_tp_shard_plan(tp2_geom, 8u);

    const std::array<std::string, 3> cases = {"gate_only", "up_only", "full_ffn"};
    for (const auto& adp_id : cases) {
        const std::array<ActiveLoraRef, 1> act = {ActiveLoraRef{adp_id, kScale}};
        const auto wg_m = merge_w(w_gate_base, adp_id, ProjectionKind::FfnGate, kFfn, kH);
        const auto wu_m = merge_w(w_up_base,   adp_id, ProjectionKind::FfnUp,   kFfn, kH);
        const auto wd_m = merge_w(w_down_base, adp_id, ProjectionKind::FfnDown, kH,   kFfn);

        for (uint32_t T : std::array<uint32_t, 2>{1u, 4u}) {
            std::vector<uint16_t> x(static_cast<size_t>(T) * kH);
            for (size_t i = 0u; i < x.size(); ++i) {
                x[i] = f32_to_f16(0.7f * std::cos(static_cast<float>(i + T * 17u) * 0.13f));
            }

            // Base (no LoRA) output
            auto g_base = to_f16(matmul_f16_in(w_gate_base, x, T, kFfn, kH));
            auto u_base = to_f16(matmul_f16_in(w_up_base,   x, T, kFfn, kH));
            swiglu_mul_f16_cpu(g_base, u_base);
            const auto y_base = matmul_f16_in(w_down_base, g_base, T, kH, kFfn);

            // Merged-weight reference output
            auto g_m = to_f16(matmul_f16_in(wg_m, x, T, kFfn, kH));
            auto u_m = to_f16(matmul_f16_in(wu_m, x, T, kFfn, kH));
            swiglu_mul_f16_cpu(g_m, u_m);
            const auto y_merged = matmul_f16_in(wd_m, g_m, T, kH, kFfn);

            // Split Gate/Up + LoRA TP=1 path (exact DenseFfnBlock algorithm)
            auto g_l1 = to_f16(matmul_f16_in(w_gate_base, x, T, kFfn, kH));
            auto u_l1 = to_f16(matmul_f16_in(w_up_base,   x, T, kFfn, kH));
            REQUIRE(lora_reference_cpu(hook.registry(), act, 0u, ProjectionKind::FfnGate, x, {}, g_l1, T, kH, kFfn, 0u).ok());
            REQUIRE(lora_reference_cpu(hook.registry(), act, 0u, ProjectionKind::FfnUp,   x, {}, u_l1, T, kH, kFfn, 0u).ok());
            swiglu_mul_f16_cpu(g_l1, u_l1);
            auto y_l1 = matmul_f16_in(w_down_base, g_l1, T, kH, kFfn);
            REQUIRE(lora_reference_cpu(hook.registry(), act, 0u, ProjectionKind::FfnDown, g_l1, y_l1, {}, T, kFfn, kH, 0u).ok());

            // Split Gate/Up + LoRA TP=2 path (rank 0 [0..40) + rank 1 [40..64) -> AllReduce)
            auto run_tp2_rank = [&](uint32_t r, uint32_t f0, uint32_t fn) {
                auto gr = to_f16(matmul_f16_in(w_gate_base, x, T, fn, kH, f0, 0u, kH));
                auto ur = to_f16(matmul_f16_in(w_up_base,   x, T, fn, kH, f0, 0u, kH));
                REQUIRE(lora_sharded_reference_cpu(hook.registry(), act, &tp2_plan.ranks[r], 2u, 0u, ProjectionKind::FfnGate, x, {}, gr, T, kH, fn, f0).ok());
                REQUIRE(lora_sharded_reference_cpu(hook.registry(), act, &tp2_plan.ranks[r], 2u, 0u, ProjectionKind::FfnUp,   x, {}, ur, T, kH, fn, f0).ok());
                swiglu_mul_f16_cpu(gr, ur);
                auto yr = matmul_f16_in(w_down_base, gr, T, kH, fn, 0u, f0, kFfn);
                REQUIRE(lora_sharded_reference_cpu(hook.registry(), act, &tp2_plan.ranks[r], 2u, 0u, ProjectionKind::FfnDown, gr, yr, {}, T, fn, kH, 0u).ok());
                return yr;
            };
            const auto yr0 = run_tp2_rank(0u, 0u,  40u);
            const auto yr1 = run_tp2_rank(1u, 40u, 24u);

            float diff_vs_base   = 0.0f;
            float diff_vs_merged = 0.0f;
            float diff_tp2_tp1   = 0.0f;
            for (size_t i = 0u; i < y_merged.size(); ++i) {
                const float y_l2 = yr0[i] + yr1[i];
                diff_vs_base   = std::max(diff_vs_base,   std::fabs(y_l1[i] - y_base[i]));
                diff_vs_merged = std::max(diff_vs_merged, std::fabs(y_l1[i] - y_merged[i]));
                diff_tp2_tp1   = std::max(diff_tp2_tp1,   std::fabs(y_l2 - y_l1[i]));
            }
            CHECK_MESSAGE(diff_vs_base > 0.02f, "C3 LoRA must change output for " << adp_id << " T=" << T);
            CHECK_MESSAGE(diff_vs_merged < 1.5e-2f, "C3 LoRA vs merged for " << adp_id << " T=" << T << " err=" << diff_vs_merged);
            CHECK_MESSAGE(diff_tp2_tp1 < 1e-4f, "C3 TP=2 vs TP=1 for " << adp_id << " T=" << T << " err=" << diff_tp2_tp1);
        }
    }
}

// ===========================================================================
// 11. M2 Audit M8: LoRA general.architecture Validation Against Model Arch
// ===========================================================================
TEST_CASE("M2 Audit M8: LoRA general.architecture validation (match, case-insensitive, empty allowed, mismatch rejected)") {
    InMemFs fs;
    auto write_arch_lora = [&](const std::filesystem::path& p, const std::string& arch) {
        SyntheticLoraSpec sp{};
        sp.name         = "arch-test";
        sp.architecture = arch;
        sp.alpha        = 8.0f;
        sp.pairs        = {SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 16u, 16u, 4u, GgufQuantType::F16, {}, {}}};
        REQUIRE(write_synthetic_lora_gguf(p, sp, &fs).ok());
    };

    write_arch_lora("mem/m8_muse.gguf", "muse-glimmer");
    write_arch_lora("mem/m8_muse_upper.gguf", "Muse-Glimmer");
    write_arch_lora("mem/m8_empty.gguf", "");
    write_arch_lora("mem/m8_qwen3.gguf", "qwen3");
    write_arch_lora("mem/m8_nemo.gguf", "nemotron_h_moe");

    // Direct helper tests
    LoraAdapterSpec s_muse{};
    s_muse.id           = "m";
    s_muse.architecture = "muse-glimmer";
    CHECK(validate_lora_adapter_arch(s_muse, "muse-glimmer").ok());
    CHECK(validate_lora_adapter_arch(s_muse, "MUSE-GLIMMER").ok());
    CHECK(validate_lora_adapter_arch(s_muse, "").ok());

    LoraAdapterSpec s_empty{};
    s_empty.id           = "legacy";
    s_empty.architecture = "";
    CHECK(validate_lora_adapter_arch(s_empty, "muse-glimmer").ok());

    // Mismatch rejected with actionable log_diag_error
    {
        valinor::core::ScopedDiagnosticCapture cap;
        LoraAdapterSpec s_bad{};
        s_bad.id           = "qwen3_adp";
        s_bad.architecture = "qwen3";
        s_bad.path         = "mem/m8_qwen3.gguf";
        auto st = validate_lora_adapter_arch(s_bad, "muse-glimmer");
        CHECK(st.code == ErrorCode::InvalidArgument);
        CHECK(st.message.find("arch_mismatch") != std::string::npos);
        CHECK(st.message.find("qwen3") != std::string::npos);
        CHECK(st.message.find("muse-glimmer") != std::string::npos);
        REQUIRE(cap.count() >= 1u);
        CHECK(cap.lines().back().find("arch_mismatch") != std::string::npos);
        CHECK(cap.lines().back().find("Fix:") != std::string::npos);
    }

    // LoraRegistry::load_from_gguf with expected_model_arch
    LoraRegistry reg;
    REQUIRE(reg.load_from_gguf("mem/m8_muse.gguf", "good1", 1.0f, &fs, "muse-glimmer").ok());
    REQUIRE(reg.load_from_gguf("mem/m8_muse_upper.gguf", "good2", 1.0f, &fs, "muse-glimmer").ok());
    REQUIRE(reg.load_from_gguf("mem/m8_empty.gguf", "legacy_empty", 1.0f, &fs, "muse-glimmer").ok());
    {
        valinor::core::ScopedDiagnosticCapture cap;
        auto st_bad = reg.load_from_gguf("mem/m8_qwen3.gguf", "bad_arch", 1.0f, &fs, "muse-glimmer");
        CHECK(st_bad.code == ErrorCode::InvalidArgument);
        CHECK_FALSE(reg.has_adapter("bad_arch"));
        CHECK(cap.count() >= 1u);
    }
    CHECK(reg.validate_against_model_arch("muse-glimmer").ok());
    CHECK(reg.validate_against_model_arch("").ok());

    // LoraRegistry::validate_against_model_arch catches post-load mismatch (via LoraHook override too)
    LoraHook hook;
    REQUIRE(hook.registry().load_from_gguf("mem/m8_empty.gguf", "legacy", 1.0f, &fs).ok());
    REQUIRE(hook.registry().load_from_gguf("mem/m8_nemo.gguf", "nemo", 1.0f, &fs).ok());
    CHECK(hook.validate_against_model_arch("nemotron_h_moe").ok());
    {
        valinor::core::ScopedDiagnosticCapture cap;
        auto st = hook.validate_against_model_arch("muse-glimmer");
        CHECK(st.code == ErrorCode::InvalidArgument);
        CHECK(st.message.find("arch_mismatch") != std::string::npos);
        CHECK(cap.count() >= 1u);
    }
}

// ===========================================================================
// 12. M2 Audit C5: Elastic KV Runtime Wiring, Pool Sizing, AttentionBlock
//     Mixed-Tier Dispatch, Batched Validation, & RadixPrefixTree Far Safety
// ===========================================================================
TEST_CASE("M2 Audit C5: make_elastic_kv_config, plan_elastic_kv_pool_blocks, and prefill chunk clamping") {
    // 12A. make_elastic_kv_config across all KvDtype combinations
    {
        auto f16 = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 1024u);
        REQUIRE(f16.ok());
        CHECK(f16.value().enabled);
        CHECK(f16.value().mode == ElasticKvMode::DualTierPool);
        CHECK(f16.value().near_k_dtype == KvDtype::F16);
        CHECK(f16.value().near_v_dtype == KvDtype::F16);
        CHECK(f16.value().far_k_dtype == KvDtype::Q6);
        CHECK(f16.value().far_v_dtype == KvDtype::Q4);
        CHECK(f16.value().near_window_tokens == 1024u);

        auto fp8 = make_elastic_kv_config(KvDtype::Fp8, KvDtype::Q8, 256u);
        REQUIRE(fp8.ok());
        CHECK(fp8.value().far_k_dtype == KvDtype::Q6);
        CHECK(fp8.value().far_v_dtype == KvDtype::Q4);

        auto q8 = make_elastic_kv_config(KvDtype::Q8, KvDtype::Q6, 128u);
        REQUIRE(q8.ok());
        CHECK(q8.value().far_k_dtype == KvDtype::Q6);
        CHECK(q8.value().far_v_dtype == KvDtype::Q4);

        auto q6 = make_elastic_kv_config(KvDtype::Q6, KvDtype::Q5, 64u);
        REQUIRE(q6.ok());
        CHECK(q6.value().far_k_dtype == KvDtype::Q5);
        CHECK(q6.value().far_v_dtype == KvDtype::Q4);

        auto q5 = make_elastic_kv_config(KvDtype::Q5, KvDtype::Q5, 32u, ElasticKvMode::InPlace);
        REQUIRE(q5.ok());
        CHECK(q5.value().far_k_dtype == KvDtype::Q4);
        CHECK(q5.value().far_v_dtype == KvDtype::Q4);
        CHECK(q5.value().mode == ElasticKvMode::InPlace);

        // Q4 near K or Q4 near V cannot be strictly down-quantized further -> rejected!
        CHECK_FALSE(make_elastic_kv_config(KvDtype::Q4, KvDtype::F16, 64u).ok());
        CHECK_FALSE(make_elastic_kv_config(KvDtype::F16, KvDtype::Q4, 64u).ok());
        CHECK_FALSE(make_elastic_kv_config(KvDtype::Unknown, KvDtype::F16, 64u).ok());
        CHECK_FALSE(make_elastic_kv_config(KvDtype::F16, KvDtype::Unknown, 64u).ok());
        CHECK_FALSE(make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 0u).ok());
        CHECK_FALSE(make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 20u).ok());
        // Out-of-enum cast exercises default switch branch
        CHECK_FALSE(make_elastic_kv_config(static_cast<KvDtype>(99), KvDtype::F16, 64u).ok());
        CHECK_FALSE(make_elastic_kv_config(KvDtype::F16, static_cast<KvDtype>(99), 64u).ok());
    }

    // 12B. plan_elastic_kv_pool_blocks: disabled (0 B overhead), InPlace (0 extra far), DualTierPool
    {
        ElasticKvConfig off{};
        off.enabled = false;
        const auto p_off = plan_elastic_kv_pool_blocks(off, 256u, 4096u, 1u);
        CHECK(p_off.near_full_blocks == 256u);
        CHECK(p_off.far_full_blocks == 0u);

        ElasticKvConfig inp = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 64u, ElasticKvMode::InPlace).value();
        const auto p_ip = plan_elastic_kv_pool_blocks(inp, 256u, 4096u, 1u);
        CHECK(p_ip.near_full_blocks == 256u);
        CHECK(p_ip.far_full_blocks == 0u);

        ElasticKvConfig dt = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 1024u).value();
        // Zero full blocks -> no-op
        const auto p_zero = plan_elastic_kv_pool_blocks(dt, 0u, 32768u, 1u);
        CHECK(p_zero.near_full_blocks == 0u);
        CHECK(p_zero.far_full_blocks == 0u);

        // Production 32K context: compact near pool + large far pool saving > 50% KV VRAM
        const auto p_32k = plan_elastic_kv_pool_blocks(dt, 2080u, 32768u, 1u);
        CHECK(p_32k.near_full_blocks >= 66u);
        CHECK(p_32k.near_full_blocks < 256u);
        CHECK(p_32k.far_full_blocks >= 1900u);

        // Toy config (tight near pool so pressure triggers cleanly in E2E)
        ElasticKvConfig toy = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 32u).value();
        toy.pressure_trigger_ratio = 0.50f;
        toy.pressure_target_ratio  = 0.30f;
        const auto p_toy = plan_elastic_kv_pool_blocks(toy, 52u, 256u, 1u);
        CHECK(p_toy.near_full_blocks >= 4u);
        CHECK(p_toy.near_full_blocks <= 16u);
        CHECK(p_toy.far_full_blocks >= 16u);

        // Short max_ctx <= near_window_tokens & max_ctx == 0 fallback + multi-slot
        const auto p_short = plan_elastic_kv_pool_blocks(dt, 96u, 512u, 2u);
        CHECK(p_short.near_full_blocks == 96u);
        CHECK(p_short.far_full_blocks >= 4u);
        const auto p_noctx = plan_elastic_kv_pool_blocks(toy, 52u, 0u, 0u);
        CHECK(p_noctx.near_full_blocks < 52u);
        CHECK(p_noctx.far_full_blocks >= 4u);
    }

    // 12C. compute_elastic_kv_prefill_chunk
    {
        CHECK(compute_elastic_kv_prefill_chunk(0u, 10u) == 0u);
        CHECK(compute_elastic_kv_prefill_chunk(128u, 0u) == 16u);
        CHECK(compute_elastic_kv_prefill_chunk(128u, 1u) == 16u);
        CHECK(compute_elastic_kv_prefill_chunk(128u, 2u) == 16u);
        CHECK(compute_elastic_kv_prefill_chunk(128u, 3u) == 32u);
        CHECK(compute_elastic_kv_prefill_chunk(128u, 9u) == 128u);
        CHECK(compute_elastic_kv_prefill_chunk(512u, 9u) == 128u);
        CHECK(compute_elastic_kv_prefill_chunk(10u, 9u) == 10u);
    }
}

TEST_CASE("M2 Audit C5: EngineLoadConfig/RunnerTelemetry propagation, AttentionBlock far validation, & Batched/GQA checks") {
    // 12D. EngineLoadConfig & RunnerTelemetry defaults + runner load fail-fast validation on CPU build
    {
        EngineLoadConfig lcfg{};
        CHECK_FALSE(lcfg.elastic_kv.enabled);
        RunnerTelemetry tel{};
        CHECK(tel.elastic_kv_blocks_downquantized == 0u);
        CHECK(tel.elastic_kv_bytes_saved == 0u);
        CHECK(tel.elastic_kv_pressure_events == 0u);
        CHECK(tel.elastic_kv_active_far_blocks == 0u);

        auto muse = make_muse_glimmer_runner();
        auto c3   = make_nemotron_h_moe_runner();

        // Invalid ElasticKvConfig (Q4 near -> Q4 far) rejected before HIP check
        EngineLoadConfig bad_ek{};
        bad_ek.kv_k_dtype                = KvDtype::Q4;
        bad_ek.kv_v_dtype                = KvDtype::F16;
        bad_ek.elastic_kv.enabled        = true;
        bad_ek.elastic_kv.near_k_dtype   = KvDtype::Q4;
        bad_ek.elastic_kv.far_k_dtype    = KvDtype::Q4;
        auto st_m1 = muse->load(bad_ek);
        CHECK(st_m1.code == ErrorCode::InvalidArgument);
        auto st_c1 = c3->load(bad_ek);
        CHECK(st_c1.code == ErrorCode::InvalidArgument);

        // Near dtype mismatch between EngineLoadConfig::kv_*_dtype and elastic_kv.near_*_dtype rejected
        EngineLoadConfig mismatch{};
        mismatch.kv_k_dtype = KvDtype::Q8;
        mismatch.kv_v_dtype = KvDtype::F16;
        mismatch.elastic_kv = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 64u).value();
        CHECK(muse->load(mismatch).code == ErrorCode::InvalidArgument);
        CHECK(c3->load(mismatch).code == ErrorCode::InvalidArgument);

        EngineLoadConfig mismatch_v{};
        mismatch_v.kv_k_dtype = KvDtype::F16;
        mismatch_v.kv_v_dtype = KvDtype::Q8;
        mismatch_v.elastic_kv = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 64u).value();
        CHECK(muse->load(mismatch_v).code == ErrorCode::InvalidArgument);
        CHECK(c3->load(mismatch_v).code == ErrorCode::InvalidArgument);

        // Valid elastic_kv passes validation and hits UnsupportedHardware on CPU build
        EngineLoadConfig valid_ek{};
        valid_ek.kv_k_dtype = KvDtype::F16;
        valid_ek.kv_v_dtype = KvDtype::F16;
        valid_ek.elastic_kv = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 64u).value();
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(muse->load(valid_ek).code == ErrorCode::UnsupportedHardware);
        CHECK(c3->load(valid_ek).code == ErrorCode::UnsupportedHardware);
#endif
    }

    // 12E. Elastic KV split-KV scratch & batched / straddling-GQA validation
    {
        // T == 16, n_head_q == 16 => base_wgs == 256 => 1 split => 0 scratch
        CHECK(elastic_kv_attention_required_scratch_bytes(16u, 16u, 64u, 1024u) == 0u);
        // T == 32 (prefill > 16) => 1 split => 0 scratch even for small n_head_q == 4
        CHECK(elastic_kv_attention_required_scratch_bytes(32u, 4u, 64u, 1024u) == 0u);
        // Explicit override for T == 1
        CHECK(elastic_kv_attention_required_scratch_bytes(1u, 4u, 64u, 1024u, 4u) > 0u);

        // Batched scratch sizing branches
        CHECK(elastic_kv_attention_batched_required_scratch_bytes(0u, 8u, 64u, 1024u) == 0u);
        CHECK(elastic_kv_attention_batched_required_scratch_bytes(33u, 8u, 64u, 1024u) == 0u);
        CHECK(elastic_kv_attention_batched_required_scratch_bytes(1u, 0u, 64u, 1024u) == 0u);
        CHECK(elastic_kv_attention_batched_required_scratch_bytes(1u, 8u, 64u, 128u) == 0u);  // < 16 blocks
        CHECK(elastic_kv_attention_batched_required_scratch_bytes(32u, 8u, 64u, 1024u) == 0u); // base_wgs == 256
        const size_t bat_sc = elastic_kv_attention_batched_required_scratch_bytes(2u, 4u, 64u, 1024u);
        CHECK(bat_sc > 0u);
        CHECK((bat_sc % 256u) == 0u);
        CHECK(elastic_kv_attention_batched_required_scratch_bytes(2u, 4u, 64u, 128u, 4u) > 0u);

        valinor::engine::runtime::HipStream dummy_stream{};
        uint8_t byte_buf = 0u;
        float   f_buf    = 0.0f;
        int32_t bt_buf   = 0;
        valinor::engine::runtime::BatchStepParams bsp{};

        // Straddling GQA validation on decode wrapper
        ElasticKvAttentionParams dp{};
        dp.q_f16              = &byte_buf;
        dp.near_k_pool        = &byte_buf;
        dp.near_v_pool        = &byte_buf;
        dp.out_f32            = &f_buf;
        dp.block_table_dev    = &bt_buf;
        dp.T                  = 1u;
        dp.n_head_q           = 3u;
        dp.n_head_kv          = 2u;
        dp.head_dim           = 64u;
        dp.n_kv               = 32u;
        dp.gqa_ratio_override = 0u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, dp).ok()); // 3 % 2 != 0
        // Straddling GQA out-of-range
        dp.gqa_ratio_override = 2u;
        dp.gqa_q_offset       = 2u; // kv_first = 1, kv_last = 2
        dp.gqa_kv_offset      = 2u; // kv_first < gqa_kv_offset
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, dp).ok());
        dp.gqa_kv_offset      = 0u; // kv_last = 2 >= 0 + 2
        CHECK_FALSE(launch_elastic_kv_paged_attention_decode(dummy_stream, dp).ok());
        // Valid straddling GQA -> reaches CPU UnsupportedHardware
        dp.gqa_kv_offset      = 1u; // kv_first=1 >= 1, kv_last=2 < 3
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(launch_elastic_kv_paged_attention_decode(dummy_stream, dp).code == ErrorCode::UnsupportedHardware);
#endif

        // Batched wrapper exhaustive validation (every null pointer, geometry, GQA, dtype & scratch branch)
        ElasticKvAttentionBatchedParams bp{};
        bp.B = 0u;
        CHECK(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok());
        bp.B = valinor::engine::runtime::kMaxParallelSlots + 1u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok());
        bp.B = 2u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // null q_f16
        bp.q_f16 = &byte_buf;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // null near_k_pool
        bp.near_k_pool = &byte_buf;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // null near_v_pool
        bp.near_v_pool = &byte_buf;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // null batch_params_dev
        bp.batch_params_dev = &bsp;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // null out_f16 & out_f32
        bp.out_f16 = &byte_buf;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // n_head_q == 0
        bp.out_f16 = nullptr;
        bp.out_f32 = &f_buf;
        bp.n_head_q = 4u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // n_head_kv == 0
        bp.n_head_kv = 2u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // head_dim == 0
        bp.head_dim = 48u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // head_dim % 32 != 0
        bp.head_dim = 320u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // head_dim > 256
        bp.head_dim = 64u;
        bp.n_head_q = 3u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // 3 % 2 != 0
        bp.n_head_q = 4u;
        bp.near_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // invalid near_k_dtype
        bp.near_k_dtype = KvDtype::F16;
        bp.near_v_dtype = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // invalid near_v_dtype
        bp.near_v_dtype = KvDtype::F16;
        bp.far_k_dtype = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // invalid far_k_dtype
        bp.far_k_dtype = KvDtype::Q6;
        bp.far_v_dtype = KvDtype::Unknown;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // invalid far_v_dtype
        bp.far_v_dtype = KvDtype::Q4;
        // Single-split aligned GQA path (num_splits == 1 -> bypasses scratch check)
        bp.max_n_kv_hint = 32u;
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).code == ErrorCode::UnsupportedHardware);
#endif
        // Straddling GQA both OOB conditions + valid straddling + split-KV scratch checks
        bp.n_head_q           = 3u;
        bp.gqa_ratio_override = 2u;
        bp.gqa_q_offset       = 2u; // kv_first = 1, kv_last = 2
        bp.gqa_kv_offset      = 2u; // kv_first < gqa_kv_offset
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok());
        bp.gqa_kv_offset      = 0u; // kv_last >= gqa_kv_offset + n_head_kv
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok());
        bp.gqa_kv_offset      = 1u; // valid straddling
        bp.max_n_kv_hint      = 1024u;
        bp.scratch            = nullptr;
        bp.scratch_bytes      = 0u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // null scratch
        std::vector<uint8_t> scr_vec(elastic_kv_attention_batched_required_scratch_bytes(2u, 3u, 64u, 1024u), 0u);
        bp.scratch            = scr_vec.data();
        bp.scratch_bytes      = scr_vec.size() - 1u;
        CHECK_FALSE(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).ok()); // scratch_bytes too small
        bp.scratch_bytes      = scr_vec.size();
#if !defined(VALINOR_HAS_HIP) || !VALINOR_HAS_HIP
        CHECK(launch_elastic_kv_paged_attention_batched(dummy_stream, bp).code == ErrorCode::UnsupportedHardware);
#endif
    }

    // 12F. AttentionBlock far-pool scratch sizing & input validation
    {
        uint8_t dummy_w = 0u;
        valinor::engine::blocks::AttentionBlockConfig acfg{};
        acfg.hidden_size      = 64u;
        acfg.n_head_q_local   = 4u;
        acfg.n_head_kv_local  = 2u;
        acfg.gqa_ratio_global = 2u;
        acfg.head_dim         = 64u;
        acfg.swa_window       = 0u; // Full attention
        valinor::engine::blocks::AttentionBlockWeights aw{};
        aw.W_q = WeightTensor::make_repacked(&dummy_w, 256u, 64u, QuantId::F16);
        aw.W_k = WeightTensor::make_repacked(&dummy_w, 128u, 64u, QuantId::F16);
        aw.W_v = WeightTensor::make_repacked(&dummy_w, 128u, 64u, QuantId::F16);
        aw.W_o = WeightTensor::make_repacked(&dummy_w, 64u, 256u, QuantId::F16);

        valinor::engine::blocks::AttentionBlock blk_full(acfg, aw);
        REQUIRE(blk_full.validate().ok());

        // Elastic KV scratch >= baseline scratch (and strictly > baseline for T=16, head_dim=64, n_kv=512 where WMMA uses 1 split)
        const size_t base_s16 = blk_full.required_fa2_scratch_bytes(16u, 512u, false);
        const size_t elas_s16 = blk_full.required_fa2_scratch_bytes(16u, 512u, true);
        CHECK(elas_s16 >= base_s16);
        CHECK(elas_s16 > 0u);
        const size_t base_bat = blk_full.required_fa2_batched_scratch_bytes(2u, 1024u, false);
        const size_t elas_bat = blk_full.required_fa2_batched_scratch_bytes(2u, 1024u, true);
        CHECK(elas_bat >= base_bat);
        CHECK(elas_bat > 0u);

        // SWA layer never uses elastic far pool -> identical scratch whether elastic_kv is false or true
        acfg.swa_window = 128u;
        valinor::engine::blocks::AttentionBlock blk_swa(acfg, aw);
        CHECK(blk_swa.required_fa2_scratch_bytes(16u, 512u, true) ==
              blk_swa.required_fa2_scratch_bytes(16u, 512u, false));
        CHECK(blk_swa.required_fa2_batched_scratch_bytes(2u, 1024u, true) ==
              blk_swa.required_fa2_batched_scratch_bytes(2u, 1024u, false));

        // Validation: mismatched far_k_pool_dev / far_v_pool_dev & invalid far dtypes rejected cleanly
        valinor::engine::runtime::HipStream dummy_stream{};
        valinor::engine::blocks::AttentionScratchBuffers asc{};
        float out_p = 0.0f;
        uint8_t pool_byte = 0u;
        valinor::engine::blocks::AttentionForwardInputs afi{};
        afi.out_partial_f32 = &out_p;
        afi.T               = 1u;
        afi.far_k_pool_dev  = &pool_byte;
        afi.far_v_pool_dev  = nullptr;
        CHECK(blk_full.forward_local(dummy_stream, afi, asc).code == ErrorCode::InvalidArgument);
        afi.far_k_pool_dev  = nullptr;
        afi.far_v_pool_dev  = &pool_byte;
        CHECK(blk_full.forward_local(dummy_stream, afi, asc).code == ErrorCode::InvalidArgument);
        afi.far_k_pool_dev  = &pool_byte;
        afi.far_v_pool_dev  = &pool_byte;
        afi.far_k_dtype     = KvDtype::Unknown;
        CHECK(blk_full.forward_local(dummy_stream, afi, asc).code == ErrorCode::InvalidArgument);
        afi.far_k_dtype     = KvDtype::Q6;
        afi.far_v_dtype     = KvDtype::Unknown;
        CHECK(blk_full.forward_local(dummy_stream, afi, asc).code == ErrorCode::InvalidArgument);
        // Valid far pools & null far pools both pass far-pool validation (proceeding to GEMM validation/CPU stub)
        afi.far_v_dtype     = KvDtype::Q4;
        CHECK_FALSE(blk_full.forward_local(dummy_stream, afi, asc).ok());
        afi.far_k_pool_dev  = nullptr;
        afi.far_v_pool_dev  = nullptr;
        CHECK_FALSE(blk_full.forward_local(dummy_stream, afi, asc).ok());

        valinor::engine::runtime::BatchStepParams bsp{};
        valinor::engine::blocks::AttentionBatchedForwardInputs abi{};
        abi.out_partial_f32  = &out_p;
        abi.batch_params_dev = &bsp;
        abi.B                = 2u;
        abi.far_k_pool_dev   = &pool_byte;
        abi.far_v_pool_dev   = nullptr;
        CHECK(blk_full.forward_local_batched(dummy_stream, abi, asc).code == ErrorCode::InvalidArgument);
        abi.far_k_pool_dev   = nullptr;
        abi.far_v_pool_dev   = &pool_byte;
        CHECK(blk_full.forward_local_batched(dummy_stream, abi, asc).code == ErrorCode::InvalidArgument);
        abi.far_k_pool_dev   = &pool_byte;
        abi.far_v_pool_dev   = &pool_byte;
        abi.far_k_dtype      = KvDtype::Unknown;
        CHECK(blk_full.forward_local_batched(dummy_stream, abi, asc).code == ErrorCode::InvalidArgument);
        abi.far_k_dtype      = KvDtype::Q6;
        abi.far_v_dtype      = KvDtype::Unknown;
        CHECK(blk_full.forward_local_batched(dummy_stream, abi, asc).code == ErrorCode::InvalidArgument);
        abi.far_v_dtype      = KvDtype::Q4;
        CHECK_FALSE(blk_full.forward_local_batched(dummy_stream, abi, asc).ok());
        abi.far_k_pool_dev   = nullptr;
        abi.far_v_pool_dev   = nullptr;
        CHECK_FALSE(blk_full.forward_local_batched(dummy_stream, abi, asc).ok());
    }
}

TEST_CASE("M2 Audit C5: End-to-end Zone 1 Elastic KV pressure -> migration -> RadixPrefixTree eviction & far-block decode") {
    ElasticKvConfig ecfg = make_elastic_kv_config(KvDtype::F16, KvDtype::F16, 32u).value();
    ecfg.pressure_trigger_ratio = 0.50f;
    ecfg.pressure_target_ratio  = 0.30f;

    const auto pool_plan = plan_elastic_kv_pool_blocks(ecfg, 52u, 256u, 1u);
    REQUIRE(pool_plan.near_full_blocks >= 4u);
    REQUIRE(pool_plan.near_full_blocks <= 16u);
    REQUIRE(pool_plan.far_full_blocks >= 16u);

    PagedKvConfig kv_cfg{};
    kv_cfg.n_layers              = 2u;
    kv_cfg.n_head_kv             = 2u;
    kv_cfg.head_dim              = 64u;
    kv_cfg.k_dtype               = KvDtype::F16;
    kv_cfg.v_dtype               = KvDtype::F16;
    kv_cfg.far_k_dtype           = ecfg.far_k_dtype;
    kv_cfg.far_v_dtype           = ecfg.far_v_dtype;
    kv_cfg.block_size            = kKvBlockSize;
    kv_cfg.total_full_blocks     = pool_plan.near_full_blocks;
    kv_cfg.total_far_full_blocks = pool_plan.far_full_blocks;
    kv_cfg.layer_is_swa          = {false, false};

    auto mgr  = PagedKvManager::create(kv_cfg).value();
    auto ctrl = ElasticKvController::create(ecfg, kv_cfg.total_full_blocks, 2u, 2u, 64u).value();
    RadixPrefixTree tree;
    tree.attach_kv_manager(&mgr);
    // Chained callback matching runner wiring
    mgr.set_full_block_evict_callback([&](int32_t bid) {
        tree.on_block_evicted(bid);
        ctrl.on_near_block_reset(bid);
    });

    // Allocate 96 tokens (6 full blocks >= 50% of near_full_blocks=9) and insert prefix into RadixPrefixTree!
    std::vector<int32_t> toks(96u);
    std::iota(toks.begin(), toks.end(), 100);
    REQUIRE(mgr.allocate_slots(1u, 96u).ok());
    REQUIRE(tree.insert_prefix(toks, mgr.full_block_table(1u)).ok());
    CHECK(tree.stats().cached_nodes == 6u);

    // Pressure triggers -> oldest 4 blocks (outside 32-token near window) migrate near -> far
    // and RadixPrefixTree cleanly detaches the migrated cached nodes without dangling refs!
    auto ops = ctrl.plan_downquant_batch(mgr);
    REQUIRE(ops.ok());
    REQUIRE(ops.value().size() >= 3u);
    REQUIRE(ctrl.commit_downquant_batch(mgr, ops.value()).ok());

    CHECK(ctrl.stats().blocks_downquantized == ops.value().size());
    CHECK(ctrl.stats().bytes_saved_estimate > 0u);
    CHECK(ctrl.stats().active_far_blocks == ops.value().size());
    CHECK(ctrl.stats().pressure_events == 1u);
    CHECK(tree.stats().cached_nodes == 0u); // Root prefix block migrated -> entire stale chain evicted cleanly!

    // Subsequent insert_prefix on a sequence whose prefix starts with encoded far blocks stops cleanly (Ok, 0 nodes)
    const auto bt_after = mgr.full_block_table(1u);
    REQUIRE(is_encoded_far_block(bt_after[0]));
    REQUIRE(tree.insert_prefix(toks, bt_after).ok());
    CHECK(tree.stats().cached_nodes == 0u);

    // Continue chunked prefill beyond near pool capacity (another 96 tokens = 192 total > 9*16=144 near cap!)
    uint32_t rem = 96u;
    while (rem > 0u) {
        auto more_ops = ctrl.plan_downquant_batch(mgr);
        REQUIRE(more_ops.ok());
        if (!more_ops.value().empty()) {
            REQUIRE(ctrl.commit_downquant_batch(mgr, more_ops.value()).ok());
        }
        const uint32_t avail = mgr.stats().free_full_blocks + mgr.reclaimable_full_blocks();
        const uint32_t chunk = compute_elastic_kv_prefill_chunk(rem, avail);
        REQUIRE(chunk > 0u);
        REQUIRE(mgr.allocate_slots(1u, chunk).ok());
        rem -= chunk;
    }
    CHECK(mgr.seq_len(1u) == 192u);
    CHECK(ctrl.stats().active_far_blocks >= 4u);

    // Cleanup frees both near & far blocks cleanly back to 0 active
    REQUIRE(mgr.free_seq(1u).ok());
    ctrl.reset_all();
    CHECK(mgr.stats().active_full_blocks == 0u);
    CHECK(mgr.stats().active_far_full_blocks == 0u);
    CHECK(ctrl.stats().blocks_downquantized == 0u);
    mgr.set_full_block_evict_callback(nullptr);

    // Also verify cached-block migration when evict callback is null (clean unmark_block_cached without crash)
    REQUIRE(mgr.allocate_slots(2u, 32u).ok());
    const int32_t cached_blk = mgr.full_block_table(2u)[0];
    REQUIRE(mgr.mark_block_cached(cached_blk).ok());
    auto far_blk = mgr.acquire_far_block();
    REQUIRE(far_blk.ok());
    REQUIRE(mgr.migrate_full_block_to_far(cached_blk, far_blk.value()).ok());
    CHECK_FALSE(mgr.is_block_cached(cached_blk));
    REQUIRE(mgr.free_seq(2u).ok());
}
