#include <doctest.h>

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/blocks/attention_block.hpp"
#include "valinor/engine/blocks/dense_ffn_block.hpp"
#include "valinor/engine/blocks/lm_head_block.hpp"
#include "valinor/engine/blocks/norm_block.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/kv/elastic_kv.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/kv/radix_prefix_tree.hpp"
#include "valinor/engine/loop_adapter.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/parity.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::blocks;
using namespace valinor::engine::kernels;
using namespace valinor::engine::kv;
using namespace valinor::engine::runtime;

namespace {

class MemoryFs final : public IFileSystem {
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
        const size_t avail = std::min<size_t>(size, it->second.size() - static_cast<size_t>(offset));
        return std::vector<uint8_t>(
            it->second.begin() + static_cast<std::ptrdiff_t>(offset),
            it->second.begin() + static_cast<std::ptrdiff_t>(offset + avail));
    }

    Status write_all(
        const std::filesystem::path& path,
        std::span<const uint8_t> data) const override {
        files_[path.generic_string()].assign(data.begin(), data.end());
        return Status::Ok();
    }

    Status create_directories(const std::filesystem::path&) const override {
        return Status::Ok();
    }

    bool remove_file(const std::filesystem::path& path) const override {
        return files_.erase(path.generic_string()) > 0u;
    }

private:
    mutable std::unordered_map<std::string, std::vector<uint8_t>> files_;
};

std::vector<int32_t> make_seq_tokens(int32_t start, size_t count) {
    std::vector<int32_t> v(count);
    std::iota(v.begin(), v.end(), start);
    return v;
}

PagedKvConfig make_hybrid_kv_cfg(uint32_t full_blocks = 16u, uint32_t swa_blocks = 12u) {
    PagedKvConfig cfg{};
    cfg.n_layers               = 4u;
    cfg.n_head_kv              = 2u;
    cfg.head_dim               = 64u;
    cfg.k_dtype                = valinor::engine::kernels::KvDtype::Q8;
    cfg.v_dtype                = valinor::engine::kernels::KvDtype::Q4;
    cfg.block_size             = kKvBlockSize;
    cfg.total_full_blocks      = full_blocks;
    cfg.total_swa_blocks       = swa_blocks;
    cfg.swa_window             = 32u;
    cfg.layer_is_swa           = {true, true, true, false};
    cfg.layer_backing          = {KvBackingMode::Vram, KvBackingMode::Vram, KvBackingMode::Vram, KvBackingMode::HostMappedSparse};
    return cfg;
}

template <typename T>
void push_le(std::vector<uint8_t>& buf, T v) {
    const size_t pos = buf.size();
    buf.resize(pos + sizeof(T));
    std::memcpy(buf.data() + pos, &v, sizeof(T));
}

void push_gguf_str(std::vector<uint8_t>& buf, std::string_view s) {
    push_le<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

std::vector<uint8_t> make_minimal_gguf_bytes(std::optional<std::string_view> arch) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    push_le<uint32_t>(buf, 3u); // version 3
    push_le<uint64_t>(buf, 0u); // n_tensors = 0
    push_le<uint64_t>(buf, arch.has_value() ? 1u : 0u); // n_kv
    if (arch.has_value()) {
        push_gguf_str(buf, "general.architecture");
        push_le<uint32_t>(buf, 8u); // GGUF_TYPE_STRING
        push_gguf_str(buf, *arch);
    }
    const size_t aligned = (buf.size() + 31u) & ~size_t{31u};
    buf.resize(aligned, 0u);
    return buf;
}

} // namespace

TEST_CASE("WP1.5 Day-1 hooks: LoopConfig, ProjectionKind, TreeConfig, DraftTree") {
    // LoopKvMode strings & parsing
    CHECK(loop_kv_mode_name(LoopKvMode::Shared) == "shared");
    CHECK(loop_kv_mode_name(LoopKvMode::PerIter) == "per_iter");
    CHECK(loop_kv_mode_name(static_cast<LoopKvMode>(99)) == "unknown");
    CHECK(parse_loop_kv_mode("SHARED") == LoopKvMode::Shared);
    CHECK(parse_loop_kv_mode("per_iter") == LoopKvMode::PerIter);
    CHECK(parse_loop_kv_mode("per-iter") == LoopKvMode::PerIter);
    CHECK(parse_loop_kv_mode("periter") == LoopKvMode::PerIter);
    CHECK(parse_loop_kv_mode("per_loop") == LoopKvMode::PerIter);
    CHECK(parse_loop_kv_mode("per-loop") == LoopKvMode::PerIter);
    CHECK(parse_loop_kv_mode("perloop") == LoopKvMode::PerIter);
    CHECK_FALSE(parse_loop_kv_mode("invalid").has_value());

    // LoopConfig inactive (loop_count == 1) -> zero extra slots
    LoopConfig lc{};
    CHECK_FALSE(lc.is_active());
    CHECK(lc.validate(4u).ok());
    CHECK(lc.total_kv_layer_slots(4u) == 4u);
    CHECK(lc.kv_slot_for(2u, 0u, 4u) == 2u);

    // LoopConfig active Shared vs PerIter
    LoopConfig lc_shared{1u, 3u, 3u, LoopKvMode::Shared};
    CHECK(lc_shared.is_active());
    CHECK(lc_shared.validate(4u).ok());
    CHECK(lc_shared.total_kv_layer_slots(4u) == 4u);
    CHECK(lc_shared.kv_slot_for(1u, 2u, 4u) == 1u);

    LoopConfig lc_per{1u, 3u, 3u, LoopKvMode::PerIter};
    CHECK(lc_per.validate(4u).ok());
    CHECK(lc_per.total_kv_layer_slots(4u) == 8u); // 4 + (3-1)*2
    CHECK(lc_per.total_kv_layer_slots(2u) == 2u); // loop_end > n_layers fallback
    CHECK(lc_per.kv_slot_for(0u, 0u, 4u) == 0u);
    CHECK(lc_per.kv_slot_for(0u, 1u, 4u) == 0u);  // layer_idx < loop_start
    CHECK(lc_per.kv_slot_for(3u, 1u, 4u) == 3u);  // layer_idx >= loop_end
    CHECK(lc_per.kv_slot_for(1u, 1u, 2u) == 1u);  // loop_end > n_layers
    CHECK(lc_per.kv_slot_for(1u, 0u, 4u) == 1u);
    CHECK(lc_per.kv_slot_for(1u, 1u, 4u) == 4u);
    CHECK(lc_per.kv_slot_for(2u, 1u, 4u) == 5u);
    CHECK(lc_per.kv_slot_for(1u, 2u, 4u) == 6u);
    CHECK(lc_per.kv_slot_for(2u, 2u, 4u) == 7u);
    CHECK(lc_per.kv_slot_for(2u, 99u, 4u) == 7u); // clamped to loop_count - 1
    CHECK(lc_per.kv_slot_for(3u, 0u, 4u) == 3u);
    CHECK_FALSE(LoopConfig{3u, 2u, 2u, LoopKvMode::Shared}.is_active()); // loop_end <= loop_start

    // LoopConfig validation errors & max_loop_count / max_kv_layer_slots
    CHECK_FALSE(LoopConfig{0u, 0u, 0u, LoopKvMode::Shared}.validate(4u).ok());
    CHECK_FALSE(LoopConfig{0u, 2u, 2u, LoopKvMode::Shared}.validate(0u).ok());
    CHECK_FALSE(LoopConfig{2u, 2u, 2u, LoopKvMode::Shared}.validate(4u).ok());
    CHECK_FALSE(LoopConfig{1u, 5u, 2u, LoopKvMode::Shared}.validate(4u).ok());
    CHECK_FALSE(LoopConfig{1u, 3u, 2u, static_cast<LoopKvMode>(77)}.validate(4u).ok());

    {
        LoopConfig per_pre{1u, 3u, 1u, LoopKvMode::PerIter, 4u, 0.25f, 0.5f};
        CHECK(per_pre.validate(4u).ok());
        CHECK(per_pre.effective_max_loop_count() == 4u);
        CHECK(per_pre.total_kv_layer_slots(4u) == 4u);
        CHECK(per_pre.max_kv_layer_slots(4u) == 10u); // 4 + (4 - 1) * 2
        CHECK(per_pre.max_kv_layer_slots(2u) == 2u);  // loop_end > n_layers fallback

        LoopConfig shared_def{1u, 3u, 1u, LoopKvMode::Shared, 0u, 0.0f, 0.0f};
        CHECK(shared_def.effective_max_loop_count() == 8u);
        CHECK(shared_def.max_kv_layer_slots(4u) == 4u);

        LoopConfig bad_max{1u, 3u, 3u, LoopKvMode::Shared, 2u, 0.0f, 0.0f};
        CHECK_FALSE(bad_max.validate(4u).ok());
        CHECK(bad_max.effective_max_loop_count() == 3u);

        LoopConfig bad_mix{1u, 3u, 2u, LoopKvMode::Shared, 4u, 1.5f, 0.0f};
        CHECK_FALSE(bad_mix.validate(4u).ok());
        LoopConfig bad_mix_neg{1u, 3u, 2u, LoopKvMode::Shared, 4u, -0.1f, 0.0f};
        CHECK_FALSE(bad_mix_neg.validate(4u).ok());
        LoopConfig bad_halt{1u, 3u, 2u, LoopKvMode::Shared, 4u, 0.0f, 1.2f};
        CHECK_FALSE(bad_halt.validate(4u).ok());
        LoopConfig bad_range_lc1{3u, 2u, 1u, LoopKvMode::Shared, 4u, 0.0f, 0.0f};
        CHECK_FALSE(bad_range_lc1.validate(4u).ok());
    }

    // ProjectionKind names
    CHECK(projection_kind_name(ProjectionKind::AttnQ) == "attn_q");
    CHECK(projection_kind_name(ProjectionKind::AttnK) == "attn_k");
    CHECK(projection_kind_name(ProjectionKind::AttnV) == "attn_v");
    CHECK(projection_kind_name(ProjectionKind::AttnGate) == "attn_gate");
    CHECK(projection_kind_name(ProjectionKind::AttnO) == "attn_output");
    CHECK(projection_kind_name(ProjectionKind::FfnGate) == "ffn_gate");
    CHECK(projection_kind_name(ProjectionKind::FfnUp) == "ffn_up");
    CHECK(projection_kind_name(ProjectionKind::FfnDown) == "ffn_down");
    CHECK(projection_kind_name(ProjectionKind::LmHead) == "lm_head");
    CHECK(projection_kind_name(ProjectionKind::TokenEmbd) == "token_embd");
    CHECK(projection_kind_name(static_cast<ProjectionKind>(99)) == "unknown");

    // TreeConfig validation
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    CHECK(TreeConfig{}.validate().ok());
    CHECK_FALSE(TreeConfig{qnan, 0.0f, 15u, 16u}.validate().ok());
    CHECK_FALSE(TreeConfig{0.0f, 0.0f, 15u, 16u}.validate().ok());
    CHECK_FALSE(TreeConfig{1.0f, qnan, 15u, 16u}.validate().ok());
    CHECK_FALSE(TreeConfig{1.0f, -0.1f, 15u, 16u}.validate().ok());
    CHECK_FALSE(TreeConfig{1.0f, 1.5f, 15u, 16u}.validate().ok());
    CHECK_FALSE(TreeConfig{1.0f, 0.0f, 0u, 16u}.validate().ok());
    CHECK_FALSE(TreeConfig{1.0f, 0.0f, 17u, 16u}.validate().ok());
    CHECK_FALSE(TreeConfig{1.0f, 0.0f, 10u, 0u}.validate().ok());
    CHECK_FALSE(TreeConfig{1.0f, 0.0f, 10u, 17u}.validate().ok());
    CHECK_FALSE(TreeConfig{1.0f, 0.0f, 10u, 8u}.validate().ok());

    // DraftTree chain (empty + explicit probs) & branching DFS masks + error checks
    auto dt_empty = DraftTree::make_chain({}, {}, 16u);
    CHECK(dt_empty.n_nodes == 0u);
    CHECK(dt_empty.pad_to == 16u);

    const std::array<int32_t, 4> chain = {10, 20, 30, 40};
    const std::array<float, 2>   partial_probs = {0.9f, 0.5f};
    auto dt = DraftTree::make_chain(chain, partial_probs, 16u);
    CHECK(dt.n_nodes == 4u);
    CHECK(dt.pad_to == 16u);
    CHECK(dt.draft_probs[0] == doctest::Approx(0.9f));
    CHECK(dt.draft_probs[1] == doctest::Approx(0.5f));
    CHECK(dt.draft_probs[2] == doctest::Approx(1.0f));
    CHECK(dt.depths[0] == 0u);
    CHECK(dt.depths[3] == 3u);
    CHECK(dt.tree_masks[0] == 0b0001u);
    CHECK(dt.tree_masks[1] == 0b0011u);
    CHECK(dt.tree_masks[2] == 0b0111u);
    CHECK(dt.tree_masks[3] == 0b1111u);

    // Branching DFS tree: 0 -> 1 -> 2, and 0 -> 3
    DraftTree br{};
    br.n_nodes     = 4u;
    br.pad_to      = 8u;
    br.parents     = {-1, 0, 1, 0};
    br.draft_probs = {1.0f, 0.8f, 0.7f, 0.2f};
    REQUIRE(br.finalize_and_validate().ok());
    CHECK(br.depths[3] == 1u);
    CHECK(br.tree_masks[3] == 0b1001u); // Ancestors: {0, 3}

    // Invalid DraftTree cases
    DraftTree bad{};
    bad.n_nodes = 0u;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.n_nodes = 17u;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.n_nodes = 2u;
    bad.pad_to  = 1u;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.pad_to = 17u;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.pad_to     = 4u;
    bad.parents[0] = 0;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.parents[0]     = -1;
    bad.draft_probs[0] = qnan;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.draft_probs[0] = -0.1f;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.draft_probs[0] = 2.0f;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.draft_probs[0] = 1.0f;
    bad.parents[1]     = -1; // Negative non-root parent
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.parents[1]     = 1; // Self-parent violates strict DFS ordering
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.parents[1]     = 0;
    bad.draft_probs[1] = qnan;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.draft_probs[1] = -0.1f;
    CHECK_FALSE(bad.finalize_and_validate().ok());
    bad.draft_probs[1] = 1.5f;
    CHECK_FALSE(bad.finalize_and_validate().ok());
}

TEST_CASE("WP1.5 PagedKvConfig validation, hybrid geometry, and safe SWA chunking") {
    auto cfg = make_hybrid_kv_cfg();
    CHECK(cfg.validate().ok());
    CHECK(cfg.has_full_layers());
    CHECK(cfg.has_swa_layers());
    CHECK(cfg.is_layer_swa(0u));
    CHECK_FALSE(cfg.is_layer_swa(3u));
    CHECK_FALSE(cfg.is_layer_swa(99u));
    CHECK(cfg.backing_for_layer(0u) == KvBackingMode::Vram);
    CHECK(cfg.backing_for_layer(3u) == KvBackingMode::HostMappedSparse);
    CHECK(cfg.backing_for_layer(99u) == KvBackingMode::Vram);

    // SWA window 32 -> ceil(32/16) + 2 = 4 blocks strictly!
    CHECK(cfg.swa_ring_blocks() == 4u);
    CHECK(cfg.max_safe_prefill_chunk(0u, 512u) == 64u);
    CHECK(cfg.max_safe_prefill_chunk(64u, 512u) == 32u);
    CHECK(cfg.max_safe_prefill_chunk(33u, 512u) == 31u);
    CHECK(cfg.max_safe_prefill_chunk(0u, 0u) == 0u);
    CHECK(cfg.total_vram_pool_bytes() > 0u);
    CHECK(cfg.total_host_mapped_pool_bytes() > 0u);

    // Full-only config (no SWA) & SWA-only config (no full layers)
    PagedKvConfig full_only{};
    full_only.n_layers          = 2u;
    full_only.n_head_kv         = 2u;
    full_only.head_dim          = 64u;
    full_only.total_full_blocks = 8u;
    CHECK(full_only.validate().ok());
    CHECK(full_only.has_full_layers());
    CHECK_FALSE(full_only.has_swa_layers());
    CHECK(full_only.swa_ring_blocks() == 0u);
    CHECK(full_only.max_safe_prefill_chunk(100u, 512u) == 512u);

    PagedKvConfig swa_only{};
    swa_only.n_layers         = 2u;
    swa_only.n_head_kv        = 2u;
    swa_only.head_dim         = 64u;
    swa_only.total_swa_blocks = 8u;
    swa_only.swa_window       = 32u;
    swa_only.layer_is_swa     = {true, true};
    CHECK(swa_only.validate().ok());
    CHECK_FALSE(swa_only.has_full_layers());
    CHECK(swa_only.has_swa_layers());

    // Zero block_size fallback on helper geometry & swa_window == 0 edge
    PagedKvConfig zero_bs = swa_only;
    zero_bs.block_size = 0u;
    CHECK(zero_bs.swa_ring_blocks() == 4u);
    CHECK(zero_bs.max_safe_prefill_chunk(0u, 100u) == 64u);
    PagedKvConfig zero_win = swa_only;
    zero_win.swa_window = 0u;
    CHECK(zero_win.swa_ring_blocks() == 0u);
    // Degenerate huge start_pos vs swa_window
    PagedKvConfig tiny_win = swa_only;
    tiny_win.swa_window = 1024u; // ring = 66, still > start_pos, test normal chunking
    CHECK(tiny_win.max_safe_prefill_chunk(0u, 512u) == 512u);

    // Invalid configs
    auto bad = cfg;
    bad.n_layers = 0u;
    CHECK_FALSE(bad.validate().ok());
    CHECK_FALSE(PagedKvManager::create(bad).ok());
    bad = cfg; bad.n_head_kv = 0u;
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.head_dim = 0u;
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.head_dim = 48u;
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.block_size = 8u;
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.k_dtype = valinor::engine::kernels::KvDtype::Unknown;
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.v_dtype = valinor::engine::kernels::KvDtype::Unknown;
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.layer_is_swa = {true};
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.layer_backing = {KvBackingMode::Vram};
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.total_full_blocks = 0u;
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.swa_window = 0u;
    CHECK_FALSE(bad.validate().ok());
    bad = cfg; bad.total_swa_blocks = 2u; // < swa_ring_blocks (4)
    CHECK_FALSE(bad.validate().ok());
}

TEST_CASE("WP1.5 PagedKvManager: refcounts, LRU eviction, SWA recycling, truncate, OOM & FaultInjector") {
    auto cfg = make_hybrid_kv_cfg(6u, 8u); // 6 full blocks, 8 SWA blocks (ring = 4)
    auto mgr_res = PagedKvManager::create(cfg);
    REQUIRE(mgr_res.ok());
    auto& mgr = mgr_res.value();
    CHECK(mgr.check_invariants());

    // Low-level acquire / retain / release / cache / LRU eviction
    auto b0 = mgr.acquire_block();
    auto b1 = mgr.acquire_block();
    REQUIRE(b0.ok());
    REQUIRE(b1.ok());
    CHECK(b0.value() == 0);
    CHECK(b1.value() == 1);
    CHECK(mgr.block_ref_count(0) == 1u);
    REQUIRE(mgr.retain_block(0).ok());
    CHECK(mgr.block_ref_count(0) == 2u);
    REQUIRE(mgr.mark_block_cached(0).ok());
    CHECK(mgr.is_block_cached(0));
    REQUIRE(mgr.release_block(0).ok());
    REQUIRE(mgr.release_block(0).ok());
    CHECK(mgr.block_ref_count(0) == 0u);
    // Block 0 stays cached (not free!) until evicted or unmarked
    CHECK(mgr.stats().cached_full_blocks == 1u);
    CHECK(mgr.stats().free_full_blocks == 4u);

    // Exhaust remaining 4 free blocks -> next acquire must LRU-evict cached block 0!
    // Also exercise callback returning victim_blk to free_list via unmark_block_cached!
    std::vector<int32_t> held = {b1.value()};
    for (int i = 0; i < 4; ++i) {
        auto bx = mgr.acquire_block();
        REQUIRE(bx.ok());
        held.push_back(bx.value());
    }
    int32_t evicted_seen = -1;
    mgr.set_full_block_evict_callback([&](int32_t id) {
        evicted_seen = id;
        (void)mgr.unmark_block_cached(id); // Pushes id into free_list; acquire_from_pool must cleanly remove it
    });
    auto ev_blk = mgr.acquire_block();
    REQUIRE(ev_blk.ok());
    CHECK(ev_blk.value() == 0);
    CHECK(evicted_seen == 0);
    CHECK(mgr.stats().full_evictions == 1u);
    held.push_back(ev_blk.value());
    CHECK(mgr.check_invariants());

    // Now all 6 blocks actively referenced -> OOM!
    auto oom = mgr.acquire_block();
    CHECK_FALSE(oom.ok());
    CHECK(oom.error_code() == ErrorCode::OutOfMemory);

    // Invalid IDs (negative AND >= pool.size()) & double-release checks
    CHECK_FALSE(mgr.retain_block(-1).ok());
    CHECK_FALSE(mgr.retain_block(999).ok());
    CHECK_FALSE(mgr.release_block(-1).ok());
    CHECK_FALSE(mgr.release_block(999).ok());
    CHECK_FALSE(mgr.mark_block_cached(-1).ok());
    CHECK_FALSE(mgr.mark_block_cached(999).ok());
    CHECK_FALSE(mgr.unmark_block_cached(-1).ok());
    CHECK_FALSE(mgr.unmark_block_cached(999).ok());
    CHECK(mgr.block_ref_count(-1) == 0u);
    CHECK(mgr.block_ref_count(999) == 0u);
    CHECK_FALSE(mgr.is_block_cached(-1));
    CHECK_FALSE(mgr.is_block_cached(999));
    CHECK(mgr.full_block_generation(-1) == 0u);
    CHECK(mgr.full_block_generation(999) == 0u);

    // Unknown sequence queries
    CHECK(mgr.seq_len(999u) == 0u);
    CHECK(mgr.full_block_table(999u).empty());
    CHECK(mgr.swa_block_table(999u).empty());
    CHECK_FALSE(mgr.allocate_slots(1u, 0u).ok());

    mgr.set_full_block_evict_callback({});
    for (int32_t b : held) {
        REQUIRE(mgr.release_block(b).ok());
    }
    CHECK_FALSE(mgr.release_block(0).ok()); // active_refs already 0
    CHECK_FALSE(mgr.retain_block(0).ok());  // cannot retain free block
    CHECK_FALSE(mgr.mark_block_cached(0).ok());
    CHECK(mgr.check_invariants());

    // Sequence allocation + SWA recycling past swa_window = 32 (ring = 4 -> 64 tokens)
    // First allocate 48 tokens (3 blocks, pre-wrap) and truncate to 10 -> exercises pre-wrap SWA slot release!
    auto prewrap = mgr.allocate_slots(1u, 48u);
    REQUIRE(prewrap.ok());
    REQUIRE(mgr.truncate_seq(1u, 10u).ok());
    CHECK(mgr.seq_len(1u) == 10u);
    CHECK(mgr.stats().active_swa_blocks == 1u);
    // Append 1 token inside existing block (10 -> 11: new_blocks == old_blocks path!)
    auto intra = mgr.allocate_slots(1u, 1u);
    REQUIRE(intra.ok());
    CHECK(intra.value().newly_allocated_full_blocks == 0u);
    CHECK(intra.value().newly_allocated_swa_blocks == 0u);
    REQUIRE(mgr.free_seq(1u).ok());
    CHECK(mgr.check_invariants());

    // Allocate 96 tokens in 16-token chunks (6 full blocks, SWA strictly bounded at 4 blocks!)
    for (uint32_t c = 0u; c < 6u; ++c) {
        auto alloc = mgr.allocate_slots(1u, 16u);
        REQUIRE(alloc.ok());
        CHECK(alloc.value().start_pos == c * 16u);
        CHECK(alloc.value().new_len == (c + 1u) * 16u);
        CHECK(alloc.value().swa_block_table.size() == 4u);
    }
    CHECK(mgr.seq_len(1u) == 96u);
    CHECK(mgr.full_block_table(1u).size() == 6u);
    CHECK(mgr.swa_block_table(1u).size() == 4u);
    // Blocks 4 and 5 wrapped around ring of 4 -> 2 SWA blocks recycled in place!
    CHECK(mgr.stats().swa_recycled_blocks == 2u);
    CHECK(mgr.stats().active_swa_blocks == 4u); // Strictly bounded by ceil(32/16)+2!
    CHECK(mgr.check_invariants());

    // Snapshot export hook
    auto snap = mgr.export_seq_snapshot(1u);
    REQUIRE(snap.ok());
    CHECK(snap.value().seq_len == 96u);
    CHECK(snap.value().full_block_table.size() == 6u);
    CHECK(snap.value().swa_block_table.size() == 4u);
    CHECK_FALSE(mgr.export_seq_snapshot(999u).ok());

    // Truncate & free
    CHECK_FALSE(mgr.truncate_seq(999u, 0u).ok());
    CHECK_FALSE(mgr.truncate_seq(1u, 128u).ok());
    REQUIRE(mgr.truncate_seq(1u, 48u).ok());
    CHECK(mgr.seq_len(1u) == 48u);
    CHECK(mgr.full_block_table(1u).size() == 3u);
    REQUIRE(mgr.truncate_seq(1u, 48u).ok()); // No-op
    REQUIRE(mgr.truncate_seq(1u, 0u).ok());
    CHECK(mgr.stats().active_full_blocks == 0u);
    CHECK(mgr.stats().active_swa_blocks == 0u);
    REQUIRE(mgr.free_seq(1u).ok());
    CHECK_FALSE(mgr.free_seq(1u).ok());
    CHECK(mgr.check_invariants());

    // Single-call multi-wrap allocate_slots (n_tokens = 80 > ring * 16 = 64 -> staged_this_call path!)
    auto wrap_one = mgr.allocate_slots(10u, 80u);
    REQUIRE(wrap_one.ok());
    CHECK(wrap_one.value().swa_recycled_count == 1u);
    REQUIRE(mgr.free_seq(10u).ok());
    CHECK(mgr.check_invariants());

    // Copy-on-recycle for shared SWA block + SWA LRU eviction + SWA OOM rollback!
    auto s_cow = mgr.allocate_slots(20u, 64u); // Uses 4 full blocks, 4 SWA blocks
    REQUIRE(s_cow.ok());
    // Mark first SWA block cached (and also retain it so active_refs > 1) -> wrapping must CoW!
    const int32_t first_swa = s_cow.value().swa_block_table[0];
    REQUIRE(mgr.mark_swa_block_cached(first_swa).ok());
    CHECK(mgr.stats().cached_swa_blocks == 1u);
    REQUIRE(mgr.retain_swa_block(first_swa).ok());
    auto s_cow2 = mgr.allocate_slots(20u, 16u); // Wraps ridx 0 -> CoW acquires a fresh SWA block!
    REQUIRE(s_cow2.ok());
    CHECK(s_cow2.value().swa_block_table[0] != first_swa);
    REQUIRE(mgr.release_swa_block(first_swa).ok()); // Now active_refs == 0, still cached!
    // Also test CoW when cached && !swa_free_.empty() with active_refs == 1
    const int32_t second_swa = s_cow2.value().swa_block_table[1];
    REQUIRE(mgr.mark_swa_block_cached(second_swa).ok());
    auto s_cow3 = mgr.allocate_slots(20u, 16u); // Wraps ridx 1 -> CoW because cached && !swa_free_.empty()
    REQUIRE(s_cow3.ok());
    CHECK(s_cow3.value().swa_block_table[1] != second_swa);
    REQUIRE(mgr.free_seq(20u).ok());

    // Exhaust all SWA free blocks -> next acquire_swa_block must LRU-evict a cached unreferenced SWA block!
    std::vector<int32_t> held_swa;
    for (uint32_t i = 0u; i < 8u; ++i) {
        auto sb_ev = mgr.acquire_swa_block();
        REQUIRE(sb_ev.ok());
        held_swa.push_back(sb_ev.value());
    }
    CHECK(mgr.stats().swa_evictions >= 1u);
    // Now all 8 SWA blocks are actively referenced -> SWA OOM!
    auto swa_oom = mgr.acquire_swa_block();
    CHECK_FALSE(swa_oom.ok());
    CHECK(swa_oom.error_code() == ErrorCode::OutOfMemory);
    // Transactional rollback on SWA exhaustion inside allocate_slots (rolls back acquired Full blocks!)
    auto rollback_swa = mgr.allocate_slots(30u, 32u);
    CHECK_FALSE(rollback_swa.ok());
    CHECK_FALSE(mgr.has_seq(30u));
    CHECK(mgr.stats().free_full_blocks == 6u);
    // Transactional rollback on CoW SWA exhaustion on existing sequence!
    REQUIRE(mgr.release_swa_block(held_swa.back()).ok());
    held_swa.pop_back();
    REQUIRE(mgr.release_swa_block(held_swa.back()).ok());
    held_swa.pop_back();
    REQUIRE(mgr.release_swa_block(held_swa.back()).ok());
    held_swa.pop_back();
    REQUIRE(mgr.release_swa_block(held_swa.back()).ok());
    held_swa.pop_back();
    auto s_cow_oom = mgr.allocate_slots(31u, 64u); // Takes remaining 4 SWA blocks
    REQUIRE(s_cow_oom.ok());
    const int32_t pinned_swa = s_cow_oom.value().swa_block_table[0];
    REQUIRE(mgr.retain_swa_block(pinned_swa).ok()); // Forces CoW on wrap, but 0 SWA free/cached!
    auto s_cow_fail = mgr.allocate_slots(31u, 16u);
    CHECK_FALSE(s_cow_fail.ok());
    CHECK(mgr.seq_len(31u) == 64u); // Unchanged on transactional rollback!
    REQUIRE(mgr.release_swa_block(pinned_swa).ok());
    REQUIRE(mgr.free_seq(31u).ok());
    for (int32_t b : held_swa) {
        REQUIRE(mgr.release_swa_block(b).ok());
    }
    CHECK(mgr.check_invariants());

    // FaultInjector OOM rollback check (transactional safety!)
    {
        ScopedFault f(kFaultKvBlockOom, Status::Error(ErrorCode::OutOfMemory, "injected kv oom"));
        auto fail_alloc = mgr.allocate_slots(2u, 32u);
        CHECK_FALSE(fail_alloc.ok());
        CHECK_FALSE(mgr.has_seq(2u));
        CHECK(mgr.stats().free_full_blocks == 6u);
        CHECK(mgr.check_invariants());
    }

    // attach_prefix error paths (duplicate seq, unaligned, count mismatch, invalid full/SWA IDs)
    auto a_ok = mgr.allocate_slots(40u, 16u);
    REQUIRE(a_ok.ok());
    const int32_t f0 = a_ok.value().full_block_table[0];
    const int32_t s0 = a_ok.value().swa_block_table[0];
    const std::array<int32_t, 1> f_valid = {f0};
    const std::array<int32_t, 1> s_valid = {s0};
    const std::array<int32_t, 5> s_too_big = {s0, s0, s0, s0, s0};
    const std::array<int32_t, 1> neg_blk = {-1};
    const std::array<int32_t, 1> oob_blk = {999};
    const std::array<int32_t, 1> free_f  = {5};
    const std::array<int32_t, 1> free_s  = {7};

    CHECK_FALSE(mgr.attach_prefix(40u, 16u, f_valid, s_valid).ok()); // duplicate seq_id
    CHECK_FALSE(mgr.attach_prefix(41u, 15u, f_valid, s_valid).ok()); // unaligned matched_tokens
    CHECK_FALSE(mgr.attach_prefix(41u, 32u, f_valid, s_valid).ok()); // full_prefix_blocks mismatch
    CHECK_FALSE(mgr.attach_prefix(41u, 16u, neg_blk, s_valid).ok()); // full blk < 0
    CHECK_FALSE(mgr.attach_prefix(41u, 16u, oob_blk, s_valid).ok()); // full blk >= size
    CHECK_FALSE(mgr.attach_prefix(41u, 16u, free_f,  s_valid).ok()); // full blk free
    CHECK_FALSE(mgr.attach_prefix(41u, 16u, f_valid, s_too_big).ok()); // swa > ring
    CHECK_FALSE(mgr.attach_prefix(41u, 16u, f_valid, neg_blk).ok()); // swa blk < 0
    CHECK_FALSE(mgr.attach_prefix(41u, 16u, f_valid, oob_blk).ok()); // swa blk >= size
    CHECK_FALSE(mgr.attach_prefix(41u, 16u, f_valid, free_s).ok());  // swa blk free
    // Attach without SWA blocks (swa_prefix_blocks empty -> valid!)
    REQUIRE(mgr.attach_prefix(41u, 16u, f_valid, {}).ok());
    REQUIRE(mgr.free_seq(41u).ok());
    REQUIRE(mgr.free_seq(40u).ok());

    // Full-only manager (ring == 0): attach_prefix with non-empty SWA fails, allocate/truncate/free work
    PagedKvConfig full_only_cfg{};
    full_only_cfg.n_layers = 2u; full_only_cfg.n_head_kv = 2u; full_only_cfg.head_dim = 64u;
    full_only_cfg.total_full_blocks = 4u;
    auto fm_res = PagedKvManager::create(full_only_cfg);
    REQUIRE(fm_res.ok());
    auto& fm = fm_res.value();
    auto fa = fm.allocate_slots(1u, 32u);
    REQUIRE(fa.ok());
    CHECK_FALSE(fm.attach_prefix(2u, 16u, std::span<const int32_t>(fa.value().full_block_table).subspan(0, 1), s_valid).ok());
    REQUIRE(fm.attach_prefix(2u, 16u, std::span<const int32_t>(fa.value().full_block_table).subspan(0, 1), {}).ok());
    REQUIRE(fm.truncate_seq(1u, 16u).ok());
    REQUIRE(fm.free_seq(2u).ok());
    REQUIRE(fm.free_seq(1u).ok());
    CHECK(fm.check_invariants());

    // SWA-only manager (has_full_layers == false)
    PagedKvConfig swa_only_cfg{};
    swa_only_cfg.n_layers = 2u; swa_only_cfg.n_head_kv = 2u; swa_only_cfg.head_dim = 64u;
    swa_only_cfg.total_swa_blocks = 6u; swa_only_cfg.swa_window = 32u; swa_only_cfg.layer_is_swa = {true, true};
    auto sm_res = PagedKvManager::create(swa_only_cfg);
    REQUIRE(sm_res.ok());
    auto& sm = sm_res.value();
    auto sa = sm.allocate_slots(1u, 32u);
    REQUIRE(sa.ok());
    CHECK(sa.value().full_block_table.empty());
    REQUIRE(sm.attach_prefix(2u, 16u, {}, std::span<const int32_t>(sa.value().swa_block_table).subspan(0, 1)).ok());
    REQUIRE(sm.free_seq(2u).ok());
    REQUIRE(sm.free_seq(1u).ok());
    CHECK(sm.check_invariants());

    // SWA low-level bounds & reset_all
    auto sb = mgr.acquire_swa_block();
    REQUIRE(sb.ok());
    REQUIRE(mgr.retain_swa_block(sb.value()).ok());
    CHECK(mgr.swa_block_ref_count(sb.value()) == 2u);
    REQUIRE(mgr.mark_swa_block_cached(sb.value()).ok());
    REQUIRE(mgr.unmark_swa_block_cached(sb.value()).ok());
    REQUIRE(mgr.release_swa_block(sb.value()).ok());
    REQUIRE(mgr.release_swa_block(sb.value()).ok());
    CHECK_FALSE(mgr.release_swa_block(sb.value()).ok()); // active_refs already 0
    CHECK_FALSE(mgr.retain_swa_block(sb.value()).ok());  // cannot retain free block
    CHECK_FALSE(mgr.mark_swa_block_cached(sb.value()).ok()); // cannot cache free block
    CHECK_FALSE(mgr.retain_swa_block(-1).ok());
    CHECK_FALSE(mgr.retain_swa_block(999).ok());
    CHECK_FALSE(mgr.release_swa_block(-1).ok());
    CHECK_FALSE(mgr.release_swa_block(999).ok());
    CHECK_FALSE(mgr.mark_swa_block_cached(-1).ok());
    CHECK_FALSE(mgr.mark_swa_block_cached(999).ok());
    CHECK_FALSE(mgr.unmark_swa_block_cached(-1).ok());
    CHECK_FALSE(mgr.unmark_swa_block_cached(999).ok());
    CHECK(mgr.swa_block_ref_count(-1) == 0u);
    CHECK(mgr.swa_block_ref_count(999) == 0u);
    CHECK(mgr.swa_block_generation(-1) == 0u);
    CHECK(mgr.swa_block_generation(999) == 0u);
    mgr.reset_all();
    CHECK(mgr.check_invariants());
}

TEST_CASE("WP1.5 RadixPrefixTree: exact match, hash collision safety, SWA tail check & LRU leaf eviction") {
    auto cfg = make_hybrid_kv_cfg(8u, 16u);
    auto mgr_res = PagedKvManager::create(cfg);
    REQUIRE(mgr_res.ok());
    auto& mgr = mgr_res.value();

    // Force identical 64-bit hashes for ALL blocks to prove exact 16-token verification prevents false reuse!
    RadixPrefixTree tree(&mgr, [](std::span<const int32_t>) { return uint64_t{0xDEADBEEFULL}; });

    // Turn 1: allocate 32 tokens (2 blocks)
    const auto p1 = make_seq_tokens(100, 32);
    auto a1 = mgr.allocate_slots(1u, 32u);
    REQUIRE(a1.ok());
    REQUIRE(tree.insert_prefix(p1, a1.value().full_block_table, a1.value().swa_block_table).ok());
    CHECK(tree.cached_block_count() == 2u);

    // Exact match returns 32 tokens + valid SWA tail
    auto m1 = tree.match_prefix(p1);
    CHECK(m1.matched_tokens == 32u);
    CHECK(m1.full_block_ids == a1.value().full_block_table);
    CHECK(m1.swa_tail_valid);
    CHECK(m1.swa_block_ids.size() == 2u);

    // Different tokens with IDENTICAL forced hash -> MUST NOT MATCH (0 matched tokens, collision recorded!)
    const auto p2 = make_seq_tokens(500, 32);
    auto m_col = tree.match_prefix(p2);
    CHECK(m_col.matched_tokens == 0u);
    CHECK(tree.stats().hash_collisions_seen >= 1u);

    // Insert p2 under same colliding hash bucket -> both prefixes coexist cleanly!
    auto a2 = mgr.allocate_slots(2u, 32u);
    REQUIRE(a2.ok());
    REQUIRE(tree.insert_prefix(p2, a2.value().full_block_table, a2.value().swa_block_table).ok());
    CHECK(tree.cached_block_count() == 4u);
    CHECK(tree.match_prefix(p1).matched_tokens == 32u);
    CHECK(tree.match_prefix(p2).matched_tokens == 32u);

    // Partial prefix match: first 16 tokens match p1, second 16 diverge
    std::vector<int32_t> p3 = p1;
    p3[20] = 9999;
    auto m3 = tree.match_prefix(p3);
    CHECK(m3.matched_tokens == 16u);
    CHECK(m3.full_block_ids.size() == 1u);
    CHECK(m3.full_block_ids[0] == a1.value().full_block_table[0]);

    // Zero-copy prefix attach on seq 3
    REQUIRE(mgr.attach_prefix(3u, m1.matched_tokens, m1.full_block_ids, m1.swa_block_ids, m1.swa_start_logical_blk).ok());
    CHECK(mgr.block_ref_count(a1.value().full_block_table[0]) == 2u);
    CHECK(mgr.seq_len(3u) == 32u);
    CHECK(mgr.check_invariants());

    // Free seq 1 and seq 2 -> p2 blocks become unreferenced (active_refs == 0) while p1 is still held by seq 3!
    REQUIRE(mgr.free_seq(1u).ok());
    REQUIRE(mgr.free_seq(2u).ok());

    // Evicting 2 LRU blocks MUST evict p2's leaf-then-parent (never touching referenced p1 held by seq 3!)
    const uint32_t evicted = tree.evict_lru_blocks(2u);
    CHECK(evicted == 2u);
    CHECK(tree.cached_block_count() == 2u);
    CHECK(tree.match_prefix(p2).matched_tokens == 0u);
    CHECK(tree.match_prefix(p1).matched_tokens == 32u);
    CHECK(mgr.check_invariants());

    // Free seq 3 -> now pool pressure triggers PagedKvManager -> RadixPrefixTree eviction callback!
    REQUIRE(mgr.free_seq(3u).ok());
    std::vector<int32_t> drain;
    for (int i = 0; i < 8; ++i) {
        auto b = mgr.acquire_block();
        REQUIRE(b.ok());
        drain.push_back(b.value());
    }
    CHECK(tree.cached_block_count() == 0u);
    for (int32_t b : drain) {
        REQUIRE(mgr.release_block(b).ok());
    }
    CHECK(mgr.check_invariants());

    // Default hash function distributes distinct blocks
    CHECK(hash_token_block_16(std::span<const int32_t>(p1).subspan(0, 16)) !=
          hash_token_block_16(std::span<const int32_t>(p2).subspan(0, 16)));

    // Extended RadixPrefixTree edge cases:
    // 1. Short input (< 16 tokens), invalid full_block_ids length, invalid free full block ID
    RadixPrefixTree default_tree(&mgr);
    const std::vector<int32_t> short_toks = {1, 2, 3};
    CHECK(default_tree.match_prefix(short_toks).matched_tokens == 0u);
    CHECK(default_tree.insert_prefix(short_toks, {}).ok());
    CHECK(default_tree.match_prefix(p1).matched_tokens == 0u); // hash miss at root
    const std::array<int32_t, 1> too_short_ids = {0};
    CHECK_FALSE(default_tree.insert_prefix(p1, too_short_ids).ok());
    const std::array<int32_t, 2> free_ids = {0, 1};
    CHECK_FALSE(default_tree.insert_prefix(p1, free_ids).ok()); // free block cannot be cached

    // 2. Long prefix (> swa_window = 32 -> 80 tokens = 5 blocks > ring 4) + SWA refresh + stale SWA invalidation!
    const auto long_p = make_seq_tokens(1000, 80);
    auto al = mgr.allocate_slots(10u, 80u);
    REQUIRE(al.ok());
    REQUIRE(default_tree.insert_prefix(long_p, al.value().full_block_table, al.value().swa_block_table).ok());
    auto ml = default_tree.match_prefix(long_p);
    CHECK(ml.matched_tokens == 80u);
    CHECK(ml.swa_tail_valid);
    CHECK(ml.swa_start_logical_blk == 3u); // (80 - 32) / 16 = 3
    CHECK(ml.swa_block_ids.size() == 2u);

    // Re-insert identical prefix when SWA is already valid (no-op refresh)
    REQUIRE(default_tree.insert_prefix(long_p, al.value().full_block_table, al.value().swa_block_table).ok());

    // Evict while all nodes are actively referenced -> evicts 0!
    CHECK(default_tree.evict_lru_blocks(2u) == 0u);
    // on_block_evicted for unknown block ID -> safe no-op
    default_tree.on_block_evicted(777);

    // Externally recycle SWA block (simulating SWA ring wrap) -> match_prefix reports swa_tail_valid == false!
    REQUIRE(mgr.free_seq(10u).ok());
    // Acquire & release SWA blocks until the tail SWA block generation bumps!
    const int32_t stale_swa_id = ml.swa_block_ids.back();
    REQUIRE(mgr.unmark_swa_block_cached(stale_swa_id).ok());
    std::vector<int32_t> bump_swa;
    for (uint32_t i = 0u; i < 16u; ++i) {
        auto b = mgr.acquire_swa_block();
        if (!b.ok()) break;
        bump_swa.push_back(b.value());
    }
    auto ml_stale = default_tree.match_prefix(long_p);
    CHECK(ml_stale.matched_tokens == 80u);
    CHECK_FALSE(ml_stale.swa_tail_valid);
    CHECK(ml_stale.swa_recompute_start == 48u);

    // Re-insert long_p with fresh valid SWA table -> refreshes stale SWA node binding!
    REQUIRE(default_tree.insert_prefix(long_p, al.value().full_block_table, bump_swa).ok());
    CHECK(default_tree.match_prefix(long_p).swa_tail_valid);
    for (int32_t b : bump_swa) {
        REQUIRE(mgr.release_swa_block(b).ok());
    }

    // Externally reset_all() on mgr bumps full_block_generation -> match_prefix detects stale full gen!
    mgr.reset_all();
    CHECK(default_tree.match_prefix(long_p).matched_tokens == 0u);

    // 3. attach_kv_manager switching (mgr -> nullptr -> mgr) & standalone tree (kv_manager == nullptr)
    default_tree.attach_kv_manager(nullptr);
    CHECK(default_tree.cached_block_count() == 0u);
    const std::array<int32_t, 2> standalone_ids = {10, 11};
    const std::array<int32_t, 2> neg_full_ids   = {-1, -1};
    REQUIRE(default_tree.insert_prefix(p1, standalone_ids).ok());
    REQUIRE(default_tree.insert_prefix(p2, neg_full_ids).ok());
    CHECK(default_tree.match_prefix(p1).matched_tokens == 32u);
    CHECK(default_tree.match_prefix(p2).matched_tokens == 32u);
    // Both p1 and p2 are unreferenced -> evict_lru_blocks compares lru_tick via std::min_element!
    CHECK(default_tree.evict_lru_blocks(2u) == 2u);
    default_tree.attach_kv_manager(&mgr);
    CHECK(default_tree.cached_block_count() == 0u);

    // 4. Full-only manager (no SWA) insert/match/clear path + partial SWA table with -1 entry
    PagedKvConfig fo_cfg{};
    fo_cfg.n_layers = 2u; fo_cfg.n_head_kv = 2u; fo_cfg.head_dim = 64u; fo_cfg.total_full_blocks = 4u;
    auto fo_mgr = PagedKvManager::create(fo_cfg).value();
    RadixPrefixTree fo_tree(&fo_mgr);
    auto fo_a = fo_mgr.allocate_slots(1u, 32u);
    REQUIRE(fo_a.ok());
    REQUIRE(fo_tree.insert_prefix(p1, fo_a.value().full_block_table).ok());
    CHECK(fo_tree.match_prefix(p1).matched_tokens == 32u);
    fo_tree.clear();
    CHECK(fo_tree.cached_block_count() == 0u);

    // SWA block_table with -1 slot (uncached SWA slot -> node->swa_block_id remains -1 -> swa_tail_valid == false!)
    auto a_neg_swa = mgr.allocate_slots(99u, 32u);
    REQUIRE(a_neg_swa.ok());
    const std::array<int32_t, 4> neg_swa_table = {-1, -1, -1, -1};
    REQUIRE(default_tree.insert_prefix(p1, a_neg_swa.value().full_block_table, neg_swa_table).ok());
    auto m_neg = default_tree.match_prefix(p1);
    CHECK(m_neg.matched_tokens == 32u);
    CHECK_FALSE(m_neg.swa_tail_valid);
    // Re-insert p1 with real SWA table -> refreshes from swa_block_id < 0!
    REQUIRE(default_tree.insert_prefix(p1, a_neg_swa.value().full_block_table, a_neg_swa.value().swa_block_table).ok());
    CHECK(default_tree.match_prefix(p1).swa_tail_valid);
    // Re-insert p1 with neg_swa_table (tests swa_blk < 0 branch on existing node)
    REQUIRE(default_tree.insert_prefix(p1, a_neg_swa.value().full_block_table, neg_swa_table).ok());
    REQUIRE(mgr.free_seq(99u).ok());
    default_tree.clear();
}

TEST_CASE("WP1.5 Composable blocks validation & scratch sizing (Zone 1 CPU)") {
    // NormBlock validation
    NormBlock nb_bad(NormBlockConfig{nullptr, nullptr, 0u, 1e-5f});
    CHECK_FALSE(nb_bad.validate().ok());
    NormBlock nb_bad_eps(NormBlockConfig{nullptr, nullptr, 256u, 0.0f});
    CHECK_FALSE(nb_bad_eps.validate().ok());
    NormBlock nb_ok(NormBlockConfig{nullptr, nullptr, 256u, 1e-5f});
    CHECK(nb_ok.validate().ok());

    // Fake non-null pointer for pure geometry validation
    const int dummy = 0;
    const void* ptr = &dummy;

    AttentionBlockConfig acfg{};
    acfg.hidden_size      = 256u;
    acfg.n_head_q_local   = 4u;
    acfg.n_head_kv_local  = 2u;
    acfg.gqa_ratio_global = 2u;
    acfg.head_dim         = 64u;
    acfg.swa_window       = 32u;

    AttentionBlockWeights aw{};
    aw.W_q      = WeightTensor::make_repacked(ptr, 256u, 256u, QuantId::Q4_K);
    aw.W_k      = WeightTensor::make_repacked(ptr, 128u, 256u, QuantId::Q4_K);
    aw.W_v      = WeightTensor::make_repacked(ptr, 128u, 256u, QuantId::Q4_K);
    aw.W_gate   = WeightTensor::make_repacked(ptr, 256u, 256u, QuantId::Q4_K);
    aw.W_o      = WeightTensor::make_repacked(ptr, 256u, 256u, QuantId::Q4_K);
    aw.has_gate = true;

    AttentionBlock ab(acfg, aw);
    CHECK(ab.validate().ok());
    CHECK(ab.has_local_work());
    CHECK(ab.required_gemm_scratch_bytes(0u) == 0u);
    CHECK(ab.required_fa2_scratch_bytes(0u, 1024u) == 0u);
    (void)ab.required_gemm_scratch_bytes(1u);
    (void)ab.required_fa2_scratch_bytes(1u, 1024u);

    // Idle rank (n_head_q_local == 0) is valid
    AttentionBlockConfig idle_acfg = acfg;
    idle_acfg.n_head_q_local = 0u;
    CHECK(AttentionBlock(idle_acfg, AttentionBlockWeights{}).validate().ok());
    CHECK_FALSE(AttentionBlock(idle_acfg, AttentionBlockWeights{}).has_local_work());

    // DenseFfnBlock validation & scratch sizing
    DenseFfnConfig fcfg{0u, 0u, 256u, 512u, 0u};
    DenseFfnWeights fw{};
    fw.W_gate = WeightTensor::make_repacked(ptr, 512u, 256u, QuantId::Q4_K);
    fw.W_up   = WeightTensor::make_repacked(ptr, 512u, 256u, QuantId::Q4_K);
    fw.W_down = WeightTensor::make_repacked(ptr, 256u, 512u, QuantId::Q4_K);
    DenseFfnBlock fb(fcfg, fw);
    CHECK(fb.validate().ok());
    CHECK(fb.required_gemm_scratch_bytes(0u) == 0u);
    (void)fb.required_gemm_scratch_bytes(1u);

    DenseFfnConfig bad_fcfg = fcfg;
    bad_fcfg.hidden_size = 0u;
    CHECK_FALSE(DenseFfnBlock(bad_fcfg, fw).validate().ok());

    // LmHeadBlock validation & scratch sizing
    LmHeadConfig lcfg{};
    lcfg.hidden_size  = 256u;
    lcfg.vocab_local  = 512u;
    lcfg.vocab_offset = 0u;
    lcfg.vocab_total  = 512u;
    lcfg.topk_k       = 128u;
    LmHeadWeights lw{};
    lw.W_lm_head = WeightTensor::make_repacked(ptr, 512u, 256u, QuantId::Q4_K);
    LmHeadBlock lb(lcfg, lw);
    CHECK(lb.validate().ok());
    CHECK(lb.required_gemm_scratch_bytes(0u) == 0u);
    CHECK(lb.required_vtopk_scratch_bytes(0u) == 0u);
    (void)lb.required_vtopk_scratch_bytes(1u);

    LmHeadConfig bad_lcfg = lcfg;
    bad_lcfg.vocab_offset = 400u;
    CHECK_FALSE(LmHeadBlock(bad_lcfg, lw).validate().ok());
    bad_lcfg = lcfg;
    bad_lcfg.topk_k = 512u;
    CHECK_FALSE(LmHeadBlock(bad_lcfg, lw).validate().ok());
}

TEST_CASE("WP1.6 ModelRegistry & Parity Comparison / Dump I/O (Zone 1 CPU)") {
    // Global registry pre-registers muse-glimmer
    CHECK(ModelRegistry::global().has_architecture("muse-glimmer"));
    auto r = ModelRegistry::global().create_for_architecture("muse-glimmer");
    REQUIRE(r.ok());
    CHECK(r.value() != nullptr);
    CHECK_FALSE(ModelRegistry::global().create_for_architecture("nonexistent-arch").ok());

    auto archs = ModelRegistry::global().supported_architectures();
    CHECK(std::find(archs.begin(), archs.end(), "muse-glimmer") != archs.end());

    // Isolated registry error paths + create_for_gguf via MemoryFs
    ModelRegistry local_reg;
    CHECK_FALSE(local_reg.register_architecture("", []() { return make_muse_glimmer_runner(); }).ok());
    CHECK_FALSE(local_reg.register_architecture("bad", nullptr).ok());
    REQUIRE(local_reg.register_architecture("null_factory", []() -> std::unique_ptr<IModelRunner> { return nullptr; }).ok());
    CHECK_FALSE(local_reg.create_for_architecture("null_factory").ok());

    MemoryFs fs;
    CHECK_FALSE(ModelRegistry::global().create_for_gguf("missing.gguf", &fs).ok());
    REQUIRE(fs.write_all("no_arch.gguf", make_minimal_gguf_bytes(std::nullopt)).ok());
    auto r_no_arch = ModelRegistry::global().create_for_gguf("no_arch.gguf", &fs);
    CHECK_FALSE(r_no_arch.ok());
    CHECK(r_no_arch.error_code() == ErrorCode::CorruptFormat);
    REQUIRE(fs.write_all("muse.gguf", make_minimal_gguf_bytes("muse-glimmer")).ok());
    auto r_gguf_ok = ModelRegistry::global().create_for_gguf("muse.gguf", &fs);
    REQUIRE(r_gguf_ok.ok());
    CHECK(r_gguf_ok.value() != nullptr);
    REQUIRE(fs.write_all("other.gguf", make_minimal_gguf_bytes("unknown-family")).ok());
    CHECK_FALSE(ModelRegistry::global().create_for_gguf("other.gguf", &fs).ok());

    // Parity comparison: exact PASS, logit drift FAIL, cosine FAIL, token mismatch/length FAIL, zero-norm, NaN FAIL
    ParitySample ref{};
    ref.model_name        = "Toy-Muse";
    ref.prompt_tokens     = {1, 2, 3, 4};
    ref.generated_tokens  = {10, 20, 30, 40};
    ref.first_step_logits = {0.5f, 2.5f, -1.0f, 0.25f};

    ParitySample act = ref;
    act.first_step_logits[0] += 0.002f;
    auto ok_cmp = compare_parity(ref, act, ParityThresholds{0.05f, 0.999, true});
    REQUIRE(ok_cmp.ok());
    CHECK(ok_cmp.value().passed);
    CHECK(ok_cmp.value().tokens_exact_match);
    CHECK(ok_cmp.value().argmax_match);
    CHECK(ok_cmp.value().cosine_similarity > 0.9999);

    // Token count mismatch (prefix matches, lengths differ -> first_mismatch_index = min_toks)
    ParitySample shorter = act;
    shorter.generated_tokens.pop_back();
    auto c_len = compare_parity(ref, shorter, ParityThresholds{0.05f, 0.999, true});
    REQUIRE(c_len.ok());
    CHECK_FALSE(c_len.value().passed);
    CHECK(c_len.value().first_mismatch_index == 3u);

    // Tokens-only comparison (no logits) and logits-only comparison (no tokens)
    ParitySample toks_only = ref;
    toks_only.first_step_logits.clear();
    auto c_tok_only = compare_parity(toks_only, toks_only);
    REQUIRE(c_tok_only.ok());
    CHECK(c_tok_only.value().passed);
    CHECK_FALSE(c_tok_only.value().logits_compared);
    CHECK(c_tok_only.value().checked_logits == 0u);
    CHECK(c_tok_only.value().summary.find("SKIPPED") != std::string::npos);
    CHECK(compare_parity(ref, toks_only).value().passed); // ref has logits, act empty

    // --require-logits MUST fail when reference or actual lacks logits/top_logprobs (B1)
    ParityThresholds req_logits_th{};
    req_logits_th.require_logits = true;
    auto c_req_missing = compare_parity(toks_only, act, req_logits_th);
    REQUIRE(c_req_missing.ok());
    CHECK_FALSE(c_req_missing.value().passed);
    CHECK(c_req_missing.value().checked_logits == 0u);
    CHECK(c_req_missing.value().summary.find("REQUIRED_MISSING") != std::string::npos);
    auto c_req_ok = compare_parity(ref, act, req_logits_th);
    REQUIRE(c_req_ok.ok());
    CHECK(c_req_ok.value().passed);
    CHECK(c_req_ok.value().checked_logits == ref.first_step_logits.size());

    // Top-K logprobs comparison (cross-engine reference JSON format) + error/edge branches
    // For ref.first_step_logits = {0.5, 2.5, -1.0, 0.25}, compute exact log_softmax
    {
        double sum_e = 0.0;
        for (float v : ref.first_step_logits) sum_e += std::exp(static_cast<double>(v - 2.5f));
        const double lz = 2.5 + std::log(sum_e);

        ParitySample tlp_ref = toks_only;
        tlp_ref.first_step_top_logprobs = {
            TopLogprobEntry{1, static_cast<float>(2.5 - lz)},
            TopLogprobEntry{0, static_cast<float>(0.5 - lz)},
            TopLogprobEntry{3, static_cast<float>(0.25 - lz)},
        };
        auto c_tlp_ok = compare_parity(tlp_ref, act, req_logits_th);
        REQUIRE(c_tlp_ok.ok());
        CHECK(c_tlp_ok.value().passed);
        CHECK(c_tlp_ok.value().top_logprobs_compared);
        CHECK(c_tlp_ok.value().checked_top_logprobs == 3u);
        CHECK(c_tlp_ok.value().argmax_match);
        CHECK(c_tlp_ok.value().max_abs_logprob_diff < 0.01f);
        CHECK(c_tlp_ok.value().summary.find("checked_top_logprobs=3") != std::string::npos);

        // Top-logprobs diff exceeds threshold -> FAIL
        ParitySample tlp_drift = tlp_ref;
        tlp_drift.first_step_top_logprobs[1].logprob -= 1.0f;
        auto c_tlp_drift = compare_parity(tlp_drift, act, req_logits_th);
        REQUIRE(c_tlp_drift.ok());
        CHECK_FALSE(c_tlp_drift.value().passed);

        // Deep-tail token (logprob < -6.0, p < 0.25%) allows 2x logprob margin, fails above 2x
        ParitySample act_tail = act;
        act_tail.first_step_logits = {0.5f, 12.0f, 3.0f, 2.5f};
        double sum_tail = 0.0;
        for (float v : act_tail.first_step_logits) sum_tail += std::exp(static_cast<double>(v - 12.0f));
        const double lz_tail = 12.0 + std::log(sum_tail);
        ParitySample ref_tail = toks_only;
        ref_tail.first_step_top_logprobs = {
            TopLogprobEntry{1, static_cast<float>(12.0 - lz_tail)},
            TopLogprobEntry{0, static_cast<float>(0.5 - lz_tail + 0.6)}, // deep-tail (< -6.0): diff 0.6 <= 2*0.5 -> PASS
        };
        auto c_tail_ok = compare_parity(ref_tail, act_tail, req_logits_th);
        REQUIRE(c_tail_ok.ok());
        CHECK(c_tail_ok.value().passed);
        ref_tail.first_step_top_logprobs[1].logprob += 0.8f; // diff 1.4 > 2*0.5 -> FAIL
        auto c_tail_fail = compare_parity(ref_tail, act_tail, req_logits_th);
        REQUIRE(c_tail_fail.ok());
        CHECK_FALSE(c_tail_fail.value().passed);

        // Top-logprobs argmax mismatch -> FAIL
        ParitySample tlp_wrong_arg = tlp_ref;
        tlp_wrong_arg.first_step_top_logprobs[0].logprob = -5.0f;
        tlp_wrong_arg.first_step_top_logprobs[1].logprob = -0.1f;
        auto c_tlp_arg = compare_parity(tlp_wrong_arg, act, ParityThresholds{0.05f, 0.999, true, true, 10.0f});
        REQUIRE(c_tlp_arg.ok());
        CHECK_FALSE(c_tlp_arg.value().argmax_match);
        CHECK_FALSE(c_tlp_arg.value().passed);

        // Top-logprobs NaN in actual or reference -> FAIL
        ParitySample act_nan_lp = act;
        act_nan_lp.first_step_logits[2] = std::numeric_limits<float>::quiet_NaN();
        auto c_tlp_act_nan = compare_parity(tlp_ref, act_nan_lp, req_logits_th);
        REQUIRE(c_tlp_act_nan.ok());
        CHECK_FALSE(c_tlp_act_nan.value().passed);

        ParitySample ref_nan_lp = tlp_ref;
        ref_nan_lp.first_step_top_logprobs[0].logprob = std::numeric_limits<float>::quiet_NaN();
        auto c_tlp_ref_nan = compare_parity(ref_nan_lp, act, req_logits_th);
        REQUIRE(c_tlp_ref_nan.ok());
        CHECK_FALSE(c_tlp_ref_nan.value().passed);

        // Top-logprobs token_id out of vocab range -> InvalidArgument
        ParitySample tlp_oob = tlp_ref;
        tlp_oob.first_step_top_logprobs[0].token_id = 999;
        CHECK_FALSE(compare_parity(tlp_oob, act, req_logits_th).ok());
        tlp_oob.first_step_top_logprobs[0].token_id = -1;
        CHECK_FALSE(compare_parity(tlp_oob, act, req_logits_th).ok());

        // Invalid max_top_logprob_diff threshold
        CHECK_FALSE(compare_parity(tlp_ref, act, ParityThresholds{0.05f, 0.999, true, true, -0.1f}).ok());
        CHECK_FALSE(compare_parity(tlp_ref, act, ParityThresholds{0.05f, 0.999, true, true, std::numeric_limits<float>::quiet_NaN()}).ok());

        // Top-logprobs only (no generated tokens) is non-empty reference
        ParitySample tlp_only = tlp_ref;
        tlp_only.generated_tokens.clear();
        CHECK(compare_parity(tlp_only, act, ParityThresholds{0.05f, 0.999, false, true, 0.5f}).value().passed);

        // Round-trip save & load JSON with first_step_top_logprobs AND legacy completion_probabilities format!
        REQUIRE(save_parity_dump("tlp.json", tlp_ref, &fs).ok());
        auto loaded_tlp = load_parity_dump("tlp.json", &fs);
        REQUIRE(loaded_tlp.ok());
        REQUIRE(loaded_tlp.value().first_step_top_logprobs.size() == 3u);
        CHECK(loaded_tlp.value().first_step_top_logprobs[0].token_id == 1);

        const std::string legacy_cp =
            R"({"model_name":"legacy","prompt_tokens":[1],"generated_tokens":[10],"first_step_logits":[],)"
            R"("completion_probabilities":[{"id":10,"top_logprobs":[{"id":1,"logprob":-0.25},{"id":0,"logprob":-2.25},"bad",{"id":"x","logprob":0}]}]})";
        REQUIRE(fs.write_all("legacy_cp.json", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(legacy_cp.data()), legacy_cp.size())).ok());
        auto loaded_leg = load_parity_dump("legacy_cp.json", &fs);
        REQUIRE(loaded_leg.ok());
        REQUIRE(loaded_leg.value().first_step_top_logprobs.size() == 2u);
        CHECK(loaded_leg.value().first_step_top_logprobs[0].token_id == 1);
        CHECK(loaded_leg.value().first_step_top_logprobs[1].token_id == 0);

        const std::string bad_tlp = R"({"first_step_top_logprobs": 123})";
        REQUIRE(fs.write_all("bad_tlp.json", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bad_tlp.data()), bad_tlp.size())).ok());
        auto loaded_bad_tlp = load_parity_dump("bad_tlp.json", &fs);
        REQUIRE(loaded_bad_tlp.ok());
        CHECK(loaded_bad_tlp.value().first_step_top_logprobs.empty());
    }

    ParitySample logits_only = ref;
    logits_only.generated_tokens.clear();
    CHECK(compare_parity(logits_only, logits_only).value().passed);

    // Max-logit-diff fail and cosine-similarity fail
    ParitySample big_diff = ref;
    big_diff.first_step_logits[0] += 1.0f;
    CHECK_FALSE(compare_parity(ref, big_diff, ParityThresholds{0.05f, 0.0, true}).value().passed);
    ParitySample flipped = ref;
    for (float& v : flipped.first_step_logits) v = -v;
    CHECK_FALSE(compare_parity(ref, flipped, ParityThresholds{100.0f, 0.99, true}).value().passed);

    // All-zero logits (denom == 0 -> exact 1.0 vs mismatch 0.0)
    ParitySample zref = ref;
    zref.first_step_logits = {0.0f, 0.0f, 0.0f, 0.0f};
    auto cz_eq = compare_parity(zref, zref);
    REQUIRE(cz_eq.ok());
    CHECK(cz_eq.value().cosine_similarity == doctest::Approx(1.0));
    ParitySample zact = zref;
    zact.first_step_logits[0] = 0.01f;
    auto cz_neq = compare_parity(zref, zact, ParityThresholds{1.0f, 0.5, true});
    REQUIRE(cz_neq.ok());
    CHECK(cz_neq.value().cosine_similarity == doctest::Approx(0.0));
    CHECK_FALSE(cz_neq.value().passed);

    // Token mismatch -> FAIL when require_exact_tokens == true, PASS when false
    ParitySample tok_bad = act;
    tok_bad.generated_tokens[2] = 999;
    auto c_tok_fail = compare_parity(ref, tok_bad, ParityThresholds{0.05f, 0.999, true});
    REQUIRE(c_tok_fail.ok());
    CHECK_FALSE(c_tok_fail.value().passed);
    CHECK(c_tok_fail.value().first_mismatch_index == 2u);
    auto c_tok_relaxed = compare_parity(ref, tok_bad, ParityThresholds{0.05f, 0.999, false});
    REQUIRE(c_tok_relaxed.ok());
    CHECK(c_tok_relaxed.value().passed);

    // NaN logit in actual AND in reference -> FAIL
    ParitySample nan_act = act;
    nan_act.first_step_logits[1] = std::numeric_limits<float>::quiet_NaN();
    auto c_nan = compare_parity(ref, nan_act);
    REQUIRE(c_nan.ok());
    CHECK_FALSE(c_nan.value().passed);
    CHECK_FALSE(compare_parity(nan_act, act).value().passed);

    // Invalid parity inputs
    const float qnan_f = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(compare_parity(ref, act, ParityThresholds{qnan_f, 0.99, true}).ok());
    CHECK_FALSE(compare_parity(ref, act, ParityThresholds{-1.0f, 0.99, true}).ok());
    CHECK_FALSE(compare_parity(ref, act, ParityThresholds{0.1f, std::numeric_limits<double>::quiet_NaN(), true}).ok());
    CHECK_FALSE(compare_parity(ref, act, ParityThresholds{0.1f, -2.0, true}).ok());
    CHECK_FALSE(compare_parity(ref, act, ParityThresholds{0.1f, 2.0, true}).ok());
    CHECK_FALSE(compare_parity(ParitySample{}, act).ok());
    ParitySample wrong_len = act;
    wrong_len.first_step_logits.push_back(0.0f);
    CHECK_FALSE(compare_parity(ref, wrong_len).ok());

    // Round-trip save & load parity dump (JSON, .bin, .vpar, and empty-vector .bin via injected MemoryFs)
    REQUIRE(save_parity_dump("dump.json", ref, &fs).ok());
    auto loaded_json = load_parity_dump("dump.json", &fs);
    REQUIRE(loaded_json.ok());
    CHECK(loaded_json.value().model_name == ref.model_name);
    CHECK(loaded_json.value().prompt_tokens == ref.prompt_tokens);
    CHECK(loaded_json.value().generated_tokens == ref.generated_tokens);
    CHECK(loaded_json.value().first_step_logits == ref.first_step_logits);

    REQUIRE(save_parity_dump("dump.bin", ref, &fs).ok());
    auto loaded_bin = load_parity_dump("dump.bin", &fs);
    REQUIRE(loaded_bin.ok());
    CHECK(loaded_bin.value().model_name == ref.model_name);
    CHECK(loaded_bin.value().generated_tokens == ref.generated_tokens);
    CHECK(loaded_bin.value().first_step_logits == ref.first_step_logits);

    ParitySample empty_vecs{};
    empty_vecs.model_name = "empty";
    REQUIRE(save_parity_dump("empty.vpar", empty_vecs, &fs).ok());
    auto loaded_vpar = load_parity_dump("empty.vpar", &fs);
    REQUIRE(loaded_vpar.ok());
    CHECK(loaded_vpar.value().model_name == "empty");
    CHECK(loaded_vpar.value().prompt_tokens.empty());
    CHECK(loaded_vpar.value().generated_tokens.empty());
    CHECK(loaded_vpar.value().first_step_logits.empty());

    // RealFileSystem default (fs == nullptr) round-trip in temp dir
    const auto tmp_parity = std::filesystem::temp_directory_path() / "valinor_unit_parity_tmp.json";
    REQUIRE(save_parity_dump(tmp_parity, ref, nullptr).ok());
    auto loaded_real = load_parity_dump(tmp_parity, nullptr);
    REQUIRE(loaded_real.ok());
    CHECK(loaded_real.value().generated_tokens == ref.generated_tokens);
    std::error_code ec;
    std::filesystem::remove(tmp_parity, ec);

    // Corrupt & truncated binary dump handling at every header/section boundary
    auto full_bin = fs.read_all("dump.bin").value();
    auto test_trunc = [&](size_t len) {
        std::vector<uint8_t> sub(full_bin.begin(), full_bin.begin() + static_cast<std::ptrdiff_t>(len));
        REQUIRE(fs.write_all("trunc.bin", sub).ok());
        CHECK_FALSE(load_parity_dump("trunc.bin", &fs).ok());
    };
    test_trunc(8u);  // Missing name_len
    test_trunc(14u); // Truncated inside model_name ("Toy-Muse" is 8 bytes at offset 12)
    test_trunc(20u); // Missing n_prompt
    test_trunc(26u); // Truncated inside prompt_tokens
    test_trunc(40u); // Missing n_gen
    test_trunc(46u); // Truncated inside generated_tokens
    test_trunc(60u); // Missing n_logits
    test_trunc(66u); // Truncated inside first_step_logits
    // Wrong version in VPAR header
    auto bad_ver = full_bin;
    bad_ver[4] = 99u;
    REQUIRE(fs.write_all("badver.bin", bad_ver).ok());
    CHECK_FALSE(load_parity_dump("badver.bin", &fs).ok());

    // Corrupt / short / non-object / partial JSON handling
    const std::string short_bad = "[]";
    REQUIRE(fs.write_all("arr.json", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(short_bad.data()), short_bad.size())).ok());
    CHECK_FALSE(load_parity_dump("arr.json", &fs).ok());
    const std::string empty_obj = "{}";
    REQUIRE(fs.write_all("empty.json", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(empty_obj.data()), empty_obj.size())).ok());
    CHECK(load_parity_dump("empty.json", &fs).ok());
    const std::string wrong_types = R"({"model_name":1,"prompt_tokens":2,"generated_tokens":3,"first_step_logits":4})";
    REQUIRE(fs.write_all("wt.json", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(wrong_types.data()), wrong_types.size())).ok());
    CHECK(load_parity_dump("wt.json", &fs).ok());
    const std::string bad_json = "{not valid";
    REQUIRE(fs.write_all("bad.json", std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(bad_json.data()), bad_json.size())).ok());
    CHECK_FALSE(load_parity_dump("bad.json", &fs).ok());
    CHECK_FALSE(load_parity_dump("missing.json", &fs).ok());

    // CSV parsers
    auto tids = parse_token_id_csv("1, 2, 3, 42");
    REQUIRE(tids.ok());
    CHECK(tids.value() == std::vector<int32_t>{1, 2, 3, 42});
    CHECK_FALSE(parse_token_id_csv("").ok());
    CHECK_FALSE(parse_token_id_csv("1,,2").ok());
    CHECK_FALSE(parse_token_id_csv("-5").ok());
    CHECK_FALSE(parse_token_id_csv("12abc").ok());
    CHECK_FALSE(parse_token_id_csv("9999999999999").ok()); // > INT32_MAX
    CHECK_FALSE(parse_token_id_csv("abc").ok());

    auto weights = parse_double_csv("0.6, 0.4");
    REQUIRE(weights.ok());
    REQUIRE(weights.value().size() == 2u);
    CHECK(weights.value()[0] == doctest::Approx(0.6));

    // Multi-ref path CSV parser (--refs)
    auto paths_single = parse_path_csv("ref_2k.json");
    REQUIRE(paths_single.ok());
    REQUIRE(paths_single.value().size() == 1u);
    CHECK(paths_single.value()[0] == std::filesystem::path("ref_2k.json"));

    auto paths_multi = parse_path_csv(" C:/tmp/ref_2k.json , /dev/shm/ref_8k.json,\tref_32k.vpar ");
    REQUIRE(paths_multi.ok());
    REQUIRE(paths_multi.value().size() == 3u);
    CHECK(paths_multi.value()[0] == std::filesystem::path("C:/tmp/ref_2k.json"));
    CHECK(paths_multi.value()[1] == std::filesystem::path("/dev/shm/ref_8k.json"));
    CHECK(paths_multi.value()[2] == std::filesystem::path("ref_32k.vpar"));

    CHECK_FALSE(parse_path_csv("").ok());
    CHECK_FALSE(parse_path_csv("   ").ok());
    CHECK_FALSE(parse_path_csv("a.json,,b.json").ok());
    CHECK_FALSE(parse_path_csv("a.json,").ok());
    CHECK_FALSE(parse_path_csv(",b.json").ok());
    CHECK(weights.value()[1] == doctest::Approx(0.4));
    CHECK_FALSE(parse_double_csv("").ok());
    CHECK_FALSE(parse_double_csv("0.5,,0.5").ok());
    CHECK_FALSE(parse_double_csv("-0.5,0.5").ok());
    CHECK_FALSE(parse_double_csv("0.5xyz").ok());
    CHECK_FALSE(parse_double_csv("nan").ok());
    CHECK_FALSE(parse_double_csv("notanumber").ok());

    // launch_kv_compact_tail_batched Zone 1 CPU stub / validation check
    {
        valinor::engine::runtime::HipStream dummy_stream{};
        valinor::engine::kernels::KvCompactTailBatchedParams bp{};
        CHECK_FALSE(valinor::engine::kernels::launch_kv_compact_tail_batched(dummy_stream, bp).ok());
    }
}

namespace {

// Minimal GGUF v3 binary builder for LoopAdapter Zone 1 tests (F32 / F16 / BF16 / Q4_K)
struct MiniAdapterGguf {
    struct Kv {
        std::string          key;
        uint32_t             vtype = 0u;
        std::vector<uint8_t> payload;
    };
    struct Tensor {
        std::string           name;
        std::vector<uint64_t> dims;
        GgufQuantType         qtype = GgufQuantType::F32;
        std::vector<uint8_t>  bytes;
    };
    std::vector<Kv>     kvs;
    std::vector<Tensor> tensors;

    static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t p = b.size();
        b.resize(p + 4u);
        std::memcpy(b.data() + p, &v, 4u);
    }
    static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t p = b.size();
        b.resize(p + 8u);
        std::memcpy(b.data() + p, &v, 8u);
    }
    static void append_str(std::vector<uint8_t>& b, std::string_view s) {
        append_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void add_str(std::string k, std::string_view v) {
        std::vector<uint8_t> p;
        append_str(p, v);
        kvs.push_back(Kv{std::move(k), static_cast<uint32_t>(GgufValueType::String), std::move(p)});
    }
    void add_u32(std::string k, uint32_t v) {
        std::vector<uint8_t> p;
        append_u32(p, v);
        kvs.push_back(Kv{std::move(k), static_cast<uint32_t>(GgufValueType::Uint32), std::move(p)});
    }
    void add_f32(std::string k, float v) {
        std::vector<uint8_t> p(4u);
        std::memcpy(p.data(), &v, 4u);
        kvs.push_back(Kv{std::move(k), static_cast<uint32_t>(GgufValueType::Float32), std::move(p)});
    }
    void add_bool(std::string k, bool v) {
        kvs.push_back(Kv{std::move(k), static_cast<uint32_t>(GgufValueType::Bool), {static_cast<uint8_t>(v ? 1 : 0)}});
    }
    void add_tensor_f32(std::string name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        tensors.push_back(Tensor{std::move(name), std::move(dims), GgufQuantType::F32, std::move(raw)});
    }
    void add_tensor_u16(std::string name, std::vector<uint64_t> dims, GgufQuantType qt, const std::vector<uint16_t>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(uint16_t));
        std::memcpy(raw.data(), vals.data(), raw.size());
        tensors.push_back(Tensor{std::move(name), std::move(dims), qt, std::move(raw)});
    }
    std::vector<uint8_t> build() const {
        std::vector<uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        append_u32(out, 3u);
        append_u64(out, tensors.size());
        append_u64(out, kvs.size());
        for (const auto& kv : kvs) {
            append_str(out, kv.key);
            append_u32(out, kv.vtype);
            out.insert(out.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t off = 0u;
        std::vector<uint64_t> offs;
        for (const auto& t : tensors) {
            off = (off + 31ull) & ~31ull;
            offs.push_back(off);
            append_str(out, t.name);
            append_u32(out, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) append_u64(out, d);
            append_u32(out, static_cast<uint32_t>(t.qtype));
            append_u64(out, off);
            off += t.bytes.size();
        }
        const size_t base = (out.size() + 31u) & ~size_t{31u};
        out.resize(base + static_cast<size_t>(off), 0u);
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (!tensors[i].bytes.empty()) {
                std::memcpy(out.data() + base + offs[i], tensors[i].bytes.data(), tensors[i].bytes.size());
            }
        }
        return out;
    }
};

} // namespace

TEST_CASE("WP1B.5 LoopAdapter GGUF parsing, validation, CPU reference & synthetic writer") {
    MemoryFs fs;

    // 1. Synthetic writer + full round-trip load (vector_mix=false, vector_scale=true, low_rank=4, include_iter0=true)
    SyntheticLoopAdapterOptions sopts{};
    sopts.hidden_size     = 16u;
    sopts.loop_start      = 1u;
    sopts.loop_end        = 3u;
    sopts.loop_count      = 2u;
    sopts.max_loop_count  = 4u;
    sopts.kv_mode         = LoopKvMode::PerIter;
    sopts.input_mix_alpha = 0.25f;
    sopts.halt_threshold  = 0.75f;
    sopts.num_iters       = 3u;
    sopts.include_iter0   = true;
    sopts.include_norm    = true;
    sopts.include_scale   = true;
    sopts.low_rank        = 4u;
    sopts.vector_mix      = false;
    sopts.vector_scale    = true;
    REQUIRE(write_synthetic_loop_adapter_gguf("syn_a.gguf", sopts, &fs).ok());

    auto ad_res = LoopAdapter::load_from_gguf("syn_a.gguf", 16u, 4u, &fs);
    REQUIRE_MESSAGE(ad_res.ok(), ad_res.status().to_string());
    const auto& ad = ad_res.value();
    CHECK(ad.valid());
    CHECK(ad.has_iter(0u));
    CHECK(ad.has_iter(1u));
    CHECK(ad.has_iter(2u));
    CHECK_FALSE(ad.has_iter(3u));
    CHECK(ad.uses_input_mix());
    CHECK(ad.required_vram_bytes() > 0u);
    CHECK(ad.spec().loop_start == 1u);
    CHECK(ad.spec().loop_end == 3u);
    CHECK(ad.spec().loop_count == 2u);
    CHECK(ad.spec().max_loop_count == 4u);
    CHECK(ad.spec().kv_mode == LoopKvMode::PerIter);
    CHECK(ad.spec().input_mix_alpha == doctest::Approx(0.25f));
    CHECK(ad.spec().halt_threshold == doctest::Approx(0.75f));

    // Resolve loop config (model + adapter + overrides)
    LoopConfig model_lc{};
    auto resolved = ad.resolve_loop_config(model_lc, 4u);
    REQUIRE(resolved.ok());
    CHECK(resolved.value().loop_start == 1u);
    CHECK(resolved.value().loop_end == 3u);
    CHECK(resolved.value().loop_count == 2u);
    CHECK(resolved.value().max_loop_count == 4u);
    CHECK(resolved.value().kv_mode == LoopKvMode::PerIter);

    auto resolved_ov = ad.resolve_loop_config(model_lc, 4u, 0u, 4u, 3u, 5u, LoopKvMode::Shared);
    REQUIRE(resolved_ov.ok());
    CHECK(resolved_ov.value().loop_start == 0u);
    CHECK(resolved_ov.value().loop_end == 4u);
    CHECK(resolved_ov.value().loop_count == 3u);
    CHECK(resolved_ov.value().max_loop_count == 5u);
    CHECK(resolved_ov.value().kv_mode == LoopKvMode::Shared);

    // Invalid resolve_loop_config (count_override=0, bad end)
    CHECK_FALSE(ad.resolve_loop_config(model_lc, 4u, std::nullopt, std::nullopt, 0u).ok());
    CHECK_FALSE(ad.resolve_loop_config(model_lc, 4u, 2u, 1u, 2u).ok());

    // Empty/unloaded LoopAdapter default behavior & resolve_loop_config
    LoopAdapter empty_ad{};
    CHECK_FALSE(empty_ad.valid());
    CHECK_FALSE(empty_ad.uses_input_mix());
    CHECK(empty_ad.required_vram_bytes() == 0u);
    std::vector<float> dummy_res(16u, 1.0f);
    CHECK(empty_ad.apply_iter_cpu_f32(1u, dummy_res, dummy_res, 1u, 1e-5f).ok());
    auto empty_res = empty_ad.resolve_loop_config(model_lc, 4u, std::nullopt, std::nullopt, 2u);
    REQUIRE(empty_res.ok());
    CHECK(empty_res.value().loop_start == 0u);
    CHECK(empty_res.value().loop_end == 4u);
    CHECK(empty_res.value().loop_count == 2u);

    // CPU reference apply_iter_cpu_f32 verification + error checks
    std::vector<float> entry(32u), res(32u);
    for (size_t i = 0; i < 32u; ++i) {
        entry[i] = 0.25f + 0.05f * static_cast<float>(i);
        res[i]   = -0.5f + 0.08f * static_cast<float>(i);
    }
    const std::vector<float> res_before = res;
    REQUIRE(ad.apply_iter_cpu_f32(1u, res, entry, 2u, 1e-5f).ok());
    CHECK(res != res_before);
    CHECK_FALSE(ad.apply_iter_cpu_f32(1u, std::span<float>(res.data(), 8u), entry, 2u, 1e-5f).ok()); // residual too small
    CHECK_FALSE(ad.apply_iter_cpu_f32(1u, res, std::span<const float>(entry.data(), 8u), 2u, 1e-5f).ok()); // entry too small

    // 2. Second synthetic variant (vector_mix=true, vector_scale=false, include_iter0=false, low_rank=0)
    SyntheticLoopAdapterOptions sopts2 = sopts;
    sopts2.include_iter0   = false;
    sopts2.vector_mix      = true;
    sopts2.vector_scale    = false;
    sopts2.include_norm    = false;
    sopts2.low_rank        = 0u;
    sopts2.kv_mode         = LoopKvMode::Shared;
    REQUIRE(write_synthetic_loop_adapter_gguf("syn_b.gguf", sopts2, &fs).ok());
    auto ad2_res = LoopAdapter::load_from_gguf("syn_b.gguf", 16u, 4u, &fs);
    REQUIRE(ad2_res.ok());
    CHECK_FALSE(ad2_res.value().has_iter(0u));
    CHECK(ad2_res.value().has_iter(1u));
    // iter 0 is a no-op when !has_iter(0)
    std::vector<float> r0 = res_before;
    REQUIRE(ad2_res.value().apply_iter_cpu_f32(0u, r0, {}, 2u, 1e-5f).ok());
    CHECK(r0 == res_before);
    // iter 5 (beyond iters.size()) still applies global input_mix_alpha when > 0
    std::vector<float> r5 = res_before;
    REQUIRE(ad2_res.value().apply_iter_cpu_f32(5u, r5, entry, 2u, 1e-5f).ok());
    CHECK(r5 != res_before);

    // Invalid synthetic writer args
    SyntheticLoopAdapterOptions bad_sopts = sopts;
    bad_sopts.hidden_size = 0u;
    CHECK_FALSE(write_synthetic_loop_adapter_gguf("bad.gguf", bad_sopts, &fs).ok());

    // 3. F16 & BF16 tensors + bool loop.input_mixing + loop.rms_eps + ignored non-iter tensor
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_str("general.architecture", "muse-glimmer");
        g.add_u32("muse-glimmer.embedding_length", 8u);
        g.add_bool("loop.input_mixing", true);
        g.add_f32("loop.rms_eps", 1e-4f);
        std::vector<uint16_t> f16_scale(8u, f32_to_f16(1.5f));
        std::vector<uint16_t> bf16_norm(8u, 0x3F80u); // 1.0 in BF16
        g.add_tensor_u16("loop.iter.1.scale", {8u}, GgufQuantType::F16, f16_scale);
        g.add_tensor_u16("loop.iter.1.norm.weight", {8u}, GgufQuantType::BF16, bf16_norm);
        g.add_tensor_f32("unrelated.tensor", {8u}, std::vector<float>(8u, 1.0f));
        g.add_tensor_f32("loop.iter.abc.scale", {8u}, std::vector<float>(8u, 1.0f));
        g.add_tensor_f32("loop.iter.1.unknown_suffix", {8u}, std::vector<float>(8u, 1.0f));
        REQUIRE(fs.write_all("f16_bf16.gguf", g.build()).ok());
        auto r = LoopAdapter::load_from_gguf("f16_bf16.gguf", 8u, 4u, &fs);
        REQUIRE_MESSAGE(r.ok(), r.status().to_string());
        CHECK(r.value().spec().input_mix_alpha == doctest::Approx(1.0f));
        CHECK(r.value().spec().rms_eps == doctest::Approx(1e-4f));
    }

    // 4. Exhaustive validation error paths
    CHECK_FALSE(LoopAdapter::load_from_gguf("syn_a.gguf", 0u, 4u, &fs).ok());
    CHECK_FALSE(LoopAdapter::load_from_gguf("syn_a.gguf", 16u, 0u, &fs).ok());
    CHECK_FALSE(LoopAdapter::load_from_gguf("missing.gguf", 16u, 4u, &fs).ok());
    CHECK_FALSE(LoopAdapter::load_from_gguf("syn_a.gguf", 32u, 4u, &fs).ok()); // hidden_size mismatch

    auto check_bad_gguf = [&](const std::string& name, const MiniAdapterGguf& g, uint32_t H = 8u, uint32_t L = 4u) {
        REQUIRE(fs.write_all(name, g.build()).ok());
        CHECK_FALSE(LoopAdapter::load_from_gguf(name, H, L, &fs).ok());
    };
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "model"); // Not adapter and no loop.* keys
        check_bad_gguf("not_adapter.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_u32("loop.count", 0u);
        check_bad_gguf("lc0.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_u32("loop.start", 3u);
        g.add_u32("loop.end", 2u);
        check_bad_gguf("bad_range.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_u32("loop.end", 9u);
        check_bad_gguf("bad_end.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_u32("loop.start", 9u);
        check_bad_gguf("bad_start.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_u32("loop.kv_mode", 1u); // Non-string
        check_bad_gguf("bad_kvm_type.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_str("loop.kv_mode", "bogus");
        check_bad_gguf("bad_kvm_val.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_f32("loop.input_mix_alpha", 2.0f);
        check_bad_gguf("bad_alpha.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_f32("loop.input_mixing", -0.5f);
        check_bad_gguf("bad_mix2.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_f32("loop.halt_threshold", 1.5f);
        check_bad_gguf("bad_halt.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_f32("loop.rms_eps", 0.0f);
        check_bad_gguf("bad_eps.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_tensor_f32("loop.iter.99.scale", {1u}, {1.0f}); // Exceeds kMaxLoopAdapterIters
        check_bad_gguf("bad_iter_idx.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_tensor_f32("loop.iter.1.input_mix", {4u}, std::vector<float>(4u, 0.5f)); // Wrong dim
        check_bad_gguf("bad_mix_dim.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_tensor_f32("loop.iter.1.scale", {4u}, std::vector<float>(4u, 1.0f)); // Wrong dim
        check_bad_gguf("bad_scale_dim.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_tensor_f32("loop.iter.1.norm.weight", {4u}, std::vector<float>(4u, 1.0f)); // Wrong dim
        check_bad_gguf("bad_norm_dim.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_tensor_f32("loop.iter.1.down.weight", {4u, 2u}, std::vector<float>(8u, 0.1f)); // Wrong dim[0]
        check_bad_gguf("bad_down_dim.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_tensor_f32("loop.iter.1.up.weight", {2u, 4u}, std::vector<float>(8u, 0.1f)); // Wrong dim[1]
        check_bad_gguf("bad_up_dim.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_tensor_f32("loop.iter.1.down.weight", {8u, 2u}, std::vector<float>(16u, 0.1f)); // Missing up.weight
        check_bad_gguf("unpaired_down.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.add_tensor_f32("loop.iter.1.down.weight", {8u, 2u}, std::vector<float>(16u, 0.1f));
        g.add_tensor_f32("loop.iter.1.up.weight", {4u, 8u}, std::vector<float>(32u, 0.1f)); // Rank mismatch 2 vs 4
        check_bad_gguf("rank_mismatch.gguf", g);
    }
    {
        MiniAdapterGguf g;
        g.add_str("general.type", "adapter");
        g.tensors.push_back(MiniAdapterGguf::Tensor{"loop.iter.1.scale", {256u}, GgufQuantType::Q4_K, std::vector<uint8_t>(144u, 0u)});
        check_bad_gguf("unsupported_q4k.gguf", g, 256u, 4u);
    }

    // 5. Additional LoopAdapter branch coverage: vector_mix + scalar_scale + no_norm + no_low_rank +
    //    uses_input_mix false/true + Shared count_override > max_loop_count + float loop.input_mixing + parent dir creation
    {
        SyntheticLoopAdapterOptions vo{};
        vo.hidden_size     = 16u;
        vo.loop_start      = 1u;
        vo.loop_end        = 3u;
        vo.loop_count      = 2u;
        vo.max_loop_count  = 2u;
        vo.kv_mode         = LoopKvMode::Shared;
        vo.input_mix_alpha = 0.15f;
        vo.halt_threshold  = 0.0f;
        vo.num_iters       = 3u;
        vo.include_iter0   = false;
        vo.include_norm    = false;
        vo.include_scale   = true;
        vo.low_rank        = 0u;
        vo.vector_mix      = true;
        vo.vector_scale    = false;
        REQUIRE(write_synthetic_loop_adapter_gguf("subdir/syn_vec_mix.gguf", vo, &fs).ok());
        auto va_res = LoopAdapter::load_from_gguf("subdir/syn_vec_mix.gguf", 16u, 4u, &fs);
        REQUIRE(va_res.ok());
        const auto& va = va_res.value();
        CHECK(va.uses_input_mix());
        CHECK(va.required_vram_bytes() > 0u);
        std::vector<float> res16(16u, 1.0f);
        const std::vector<float> ent16(16u, 2.0f);
        CHECK(va.apply_iter_cpu_f32(1u, res16, ent16, 1u, 1e-5f).ok());
        // Per-iter input_mix tensor WITHOUT global loop.input_mix_alpha -> exercises uses_input_mix() loop!
        MiniAdapterGguf g_per_mix;
        g_per_mix.add_str("general.type", "adapter");
        g_per_mix.add_tensor_f32("loop.iter.1.input_mix", {1u}, {0.25f});
        REQUIRE(fs.write_all("per_iter_mix_only.gguf", g_per_mix.build()).ok());
        auto pm_res = LoopAdapter::load_from_gguf("per_iter_mix_only.gguf", 8u, 4u, &fs);
        REQUIRE(pm_res.ok());
        CHECK(pm_res.value().uses_input_mix());
        // Shared mode with count_override > max_loop_count auto-raises max_loop_count!
        auto rc_shared = va.resolve_loop_config(LoopConfig{}, 4u, std::nullopt, std::nullopt, 5u);
        REQUIRE(rc_shared.ok());
        CHECK(rc_shared.value().loop_count == 5u);
        CHECK(rc_shared.value().max_loop_count == 5u);

        // Minimal adapter: no input_mix, no norm, no scale, no loop.start/end/count/kv_mode -> uses_input_mix() == false
        MiniAdapterGguf gm;
        gm.add_str("general.type", "adapter");
        gm.add_f32("loop.input_mixing", 0.0f);
        gm.add_f32("loop.rms_eps", 1e-6f);
        gm.add_tensor_f32("loop.iter.1.scale", {1u}, {1.25f});
        REQUIRE(fs.write_all("minimal_no_mix.gguf", gm.build()).ok());
        auto mn_res = LoopAdapter::load_from_gguf("minimal_no_mix.gguf", 8u, 4u, &fs);
        REQUIRE(mn_res.ok());
        CHECK_FALSE(mn_res.value().uses_input_mix());
        std::vector<float> r8(8u, 2.0f);
        CHECK(mn_res.value().apply_iter_cpu_f32(1u, r8, {}, 1u, 1e-5f).ok());
        CHECK(r8[0] == doctest::Approx(2.5f));
        // Empty entry_f32 when mix active returns InvalidArgument
        CHECK_FALSE(va.apply_iter_cpu_f32(1u, res16, {}, 1u, 1e-5f).ok());
        // apply_iter_cpu_f32 on iter with neither weights nor mix is no-op Ok
        CHECK(mn_res.value().apply_iter_cpu_f32(0u, r8, {}, 1u, 1e-5f).ok());
        // resolve_loop_config inheriting all fields from model_loop_cfg when adapter leaves them unset
        LoopConfig model_lc{};
        model_lc.loop_start = 1u; model_lc.loop_end = 3u; model_lc.loop_count = 2u; model_lc.kv_mode = LoopKvMode::PerIter;
        auto inherited = mn_res.value().resolve_loop_config(model_lc, 4u);
        REQUIRE(inherited.ok());
        CHECK(inherited.value().loop_start == 1u);
        CHECK(inherited.value().loop_end == 3u);
        CHECK(inherited.value().loop_count == 2u);

        // Float loop.input_mixing = 0.35f + invalid synthetic options
        MiniAdapterGguf gf;
        gf.add_str("general.type", "adapter");
        gf.add_f32("loop.input_mixing", 0.35f);
        REQUIRE(fs.write_all("float_mix.gguf", gf.build()).ok());
        auto gf_res = LoopAdapter::load_from_gguf("float_mix.gguf", 8u, 4u, &fs);
        REQUIRE(gf_res.ok());
        CHECK(gf_res.value().spec().input_mix_alpha == doctest::Approx(0.35f));

        SyntheticLoopAdapterOptions bad_so{};
        bad_so.hidden_size = 0u;
        CHECK_FALSE(write_synthetic_loop_adapter_gguf("bad1.gguf", bad_so, &fs).ok());
        bad_so.hidden_size = 16u; bad_so.loop_count = 0u;
        CHECK_FALSE(write_synthetic_loop_adapter_gguf("bad2.gguf", bad_so, &fs).ok());
        bad_so.loop_count = 1u; bad_so.loop_start = 3u; bad_so.loop_end = 2u;
        CHECK_FALSE(write_synthetic_loop_adapter_gguf("bad3.gguf", bad_so, &fs).ok());

        // Additional bad tensor/meta branches: unknown iter tensor, bad iter suffix, non-2D down/up, negative alpha/halt
        MiniAdapterGguf ge1;
        ge1.add_str("general.type", "adapter");
        ge1.add_u32("loop.end", 0u);
        check_bad_gguf("end0.gguf", ge1);

        MiniAdapterGguf ge2;
        ge2.add_str("general.type", "adapter");
        ge2.add_f32("loop.input_mix_alpha", -0.1f);
        check_bad_gguf("neg_alpha.gguf", ge2);

        MiniAdapterGguf ge3;
        ge3.add_str("general.type", "adapter");
        ge3.add_f32("loop.halt_threshold", -0.1f);
        check_bad_gguf("neg_halt.gguf", ge3);

        MiniAdapterGguf ge4;
        ge4.add_str("general.type", "adapter");
        ge4.add_tensor_f32("loop.iter.1.down.weight", {8u}, std::vector<float>(8u, 0.1f)); // 1D instead of 2D
        check_bad_gguf("down_1d.gguf", ge4);

        MiniAdapterGguf ge5;
        ge5.add_str("general.type", "adapter");
        ge5.add_tensor_f32("loop.iter.1.up.weight", {8u}, std::vector<float>(8u, 0.1f)); // 1D instead of 2D
        check_bad_gguf("up_1d.gguf", ge5);

        MiniAdapterGguf ge6;
        ge6.add_str("general.type", "adapter");
        ge6.add_tensor_f32("loop.iter.1.up.weight", {2u, 8u}, std::vector<float>(16u, 0.1f)); // Unpaired up without down
        check_bad_gguf("unpaired_up.gguf", ge6);

        MiniAdapterGguf ge7;
        ge7.add_str("general.type", "adapter");
        ge7.add_bool("loop.input_mixing", false);
        ge7.add_tensor_f32("other.weight", {1u}, {1.0f});              // Non-loop tensor ignored
        ge7.add_tensor_f32("loop.iter.1", {1u}, {1.0f});               // Missing second dot ignored
        ge7.add_tensor_f32("loop.iter..scale", {1u}, {1.0f});          // Empty index ignored
        ge7.add_tensor_f32("loop.iter.1234567.scale", {1u}, {1.0f});   // Index > 6 digits ignored
        ge7.add_tensor_f32("loop.iter.1.", {1u}, {1.0f});              // Empty suffix ignored
        ge7.add_tensor_f32("loop.iter.abc.scale", {1u}, {1.0f});       // Non-numeric iter idx ignored
        ge7.add_tensor_f32("loop.iter.1.unknown_suffix", {1u}, {1.0f}); // Unknown suffix ignored
        REQUIRE(fs.write_all("ign_extra.gguf", ge7.build()).ok());
        auto ge7_res = LoopAdapter::load_from_gguf("ign_extra.gguf", 8u, 4u, &fs);
        CHECK(ge7_res.ok());

        // Adapter without general.type (recognized purely via loop.* keys) + loop_end > n_layers + bad types/NaNs
        MiniAdapterGguf ge8;
        ge8.add_u32("loop.start", 1u);
        ge8.add_u32("loop.end", 3u);
        ge8.add_u32("loop.count", 2u);
        REQUIRE(fs.write_all("no_general_type.gguf", ge8.build()).ok());
        CHECK(LoopAdapter::load_from_gguf("no_general_type.gguf", 8u, 4u, &fs).ok());

        MiniAdapterGguf ge9;
        ge9.add_str("general.type", "adapter");
        ge9.add_u32("loop.start", 1u);
        ge9.add_u32("loop.end", 9u);
        check_bad_gguf("start_lt_end_gt_layers.gguf", ge9);

        MiniAdapterGguf ge10;
        ge10.add_str("general.type", "adapter");
        ge10.add_str("loop.input_mix_alpha", "not_a_number");
        check_bad_gguf("str_alpha.gguf", ge10);

        MiniAdapterGguf ge11;
        ge11.add_str("general.type", "adapter");
        ge11.add_f32("loop.input_mix_alpha", std::numeric_limits<float>::quiet_NaN());
        check_bad_gguf("nan_alpha.gguf", ge11);

        MiniAdapterGguf ge12;
        ge12.add_str("general.type", "adapter");
        ge12.add_str("loop.input_mixing", "not_a_number");
        check_bad_gguf("str_mix2.gguf", ge12);

        MiniAdapterGguf ge13;
        ge13.add_str("general.type", "adapter");
        ge13.add_f32("loop.input_mixing", 2.0f);
        check_bad_gguf("gt1_mix2.gguf", ge13);

        MiniAdapterGguf ge14;
        ge14.add_str("general.type", "adapter");
        ge14.add_str("loop.halt_threshold", "not_a_number");
        check_bad_gguf("str_halt.gguf", ge14);

        MiniAdapterGguf ge15;
        ge15.add_str("general.type", "adapter");
        ge15.add_f32("loop.halt_threshold", std::numeric_limits<float>::quiet_NaN());
        check_bad_gguf("nan_halt.gguf", ge15);

        MiniAdapterGguf ge16;
        ge16.add_str("general.type", "adapter");
        ge16.add_str("loop.rms_eps", "not_a_number");
        check_bad_gguf("str_eps.gguf", ge16);

        MiniAdapterGguf ge17;
        ge17.add_str("general.type", "adapter");
        ge17.add_f32("loop.rms_eps", std::numeric_limits<float>::quiet_NaN());
        check_bad_gguf("nan_eps.gguf", ge17);

        MiniAdapterGguf ge18;
        ge18.add_str("general.type", "adapter");
        ge18.add_tensor_f32("loop.iter.1.input_mix", {4u, 2u}, std::vector<float>(8u, 0.1f)); // 2D input_mix
        check_bad_gguf("mix_2d.gguf", ge18);

        MiniAdapterGguf ge19;
        ge19.add_str("general.type", "adapter");
        ge19.add_tensor_f32("loop.iter.1.scale", {4u, 2u}, std::vector<float>(8u, 0.1f)); // 2D scale
        check_bad_gguf("scale_2d.gguf", ge19);

        MiniAdapterGguf ge20;
        ge20.add_str("general.type", "adapter");
        ge20.add_tensor_f32("loop.iter.1.norm.weight", {4u, 2u}, std::vector<float>(8u, 0.1f)); // 2D norm
        check_bad_gguf("norm_2d.gguf", ge20);

        MiniAdapterGguf ge21;
        ge21.add_str("general.type", "adapter");
        ge21.tensors.push_back(MiniAdapterGguf::Tensor{"loop.iter.1.input_mix", {256u}, GgufQuantType::Q4_K, std::vector<uint8_t>(144u, 0u)});
        check_bad_gguf("q4k_mix.gguf", ge21, 256u, 4u);

        MiniAdapterGguf ge22;
        ge22.add_str("general.type", "adapter");
        ge22.tensors.push_back(MiniAdapterGguf::Tensor{"loop.iter.1.norm.weight", {256u}, GgufQuantType::Q4_K, std::vector<uint8_t>(144u, 0u)});
        check_bad_gguf("q4k_norm.gguf", ge22, 256u, 4u);

        MiniAdapterGguf ge23;
        ge23.add_str("general.type", "adapter");
        ge23.tensors.push_back(MiniAdapterGguf::Tensor{"loop.iter.1.down.weight", {256u, 2u}, GgufQuantType::Q4_K, std::vector<uint8_t>(288u, 0u)});
        check_bad_gguf("q4k_down.gguf", ge23, 256u, 4u);

        MiniAdapterGguf ge24;
        ge24.add_str("general.type", "adapter");
        ge24.tensors.push_back(MiniAdapterGguf::Tensor{"loop.iter.1.up.weight", {256u, 256u}, GgufQuantType::Q4_K, std::vector<uint8_t>(256u * 144u, 0u)});
        check_bad_gguf("q4k_up.gguf", ge24, 256u, 4u);

        // Real filesystem default path (fs == nullptr) round-trip
        const auto disk_tmp = std::filesystem::temp_directory_path() / "valinor_wp1b5_adapter_disk_cov.gguf";
        REQUIRE(write_synthetic_loop_adapter_gguf(disk_tmp, vo, nullptr).ok());
        CHECK(LoopAdapter::load_from_gguf(disk_tmp, 16u, 4u, nullptr).ok());
        std::error_code rm_ec;
        std::filesystem::remove(disk_tmp, rm_ec);
    }

    // 6. launch_loop_iter_condition Zone 1 dispatch validation
    {
        HipStream dummy_stream{};
        LoopIterConditionParams p{};
        CHECK_FALSE(launch_loop_iter_condition(dummy_stream, p).ok()); // null residual / T=0 / H=0
        float f_dummy = 0.0f;
        p.residual_f32 = &f_dummy;
        p.T = 1u;
        p.H = 16u;
        p.down_w_f32 = &f_dummy;
        p.up_w_f32   = &f_dummy;
        p.rank       = 4u;
        CHECK_FALSE(launch_loop_iter_condition(dummy_stream, p).ok()); // missing scratch_x_f32
        p.scratch_x_f32 = &f_dummy;
        p.mix_vec_f32   = &f_dummy;
        CHECK_FALSE(launch_loop_iter_condition(dummy_stream, p).ok()); // missing entry_f32 when mix active
    }

    // 7. WP1C.2 Zone 1 GEMM epilogue peer-push eligibility guards (100% branch coverage)
    {
        CHECK(can_fuse_gemm_peer_push_f16(8192u, 2048u, 1u, false, 0u));
        CHECK(can_fuse_gemm_peer_push_f16(6656u, 2048u, 1u, false, 1u));
        CHECK(can_fuse_gemm_peer_push_f16(6656u, 9984u, 16u, false, 0u));
        CHECK(can_fuse_gemm_peer_push_f16(832u, 6656u, 16u, false, 1u));
        CHECK_FALSE(can_fuse_gemm_peer_push_f16(6656u, 2048u, 16u, true, 0u));   // accumulate
        CHECK_FALSE(can_fuse_gemm_peer_push_f16(0u, 2048u, 16u, false, 0u));     // N == 0
        CHECK_FALSE(can_fuse_gemm_peer_push_f16(6656u, 0u, 16u, false, 0u));     // K == 0
        CHECK_FALSE(can_fuse_gemm_peer_push_f16(6656u, 2048u, 0u, false, 0u));   // T == 0
        CHECK_FALSE(can_fuse_gemm_peer_push_f16(6656u, 2048u, 17u, false, 0u));  // T > 16
        CHECK_FALSE(can_fuse_gemm_peer_push_f16(1024u, 6656u, 16u, false, 0u));  // auto split_k > 1

        CHECK(can_fuse_gemm_peer_push_q8(6656u, 2048u, 129u, false));
        CHECK(can_fuse_gemm_peer_push_q8(6656u, 9984u, 512u, false));
        CHECK(can_fuse_gemm_peer_push_q8(256u, 512u, 257u, false));
        CHECK_FALSE(can_fuse_gemm_peer_push_q8(6656u, 2048u, 512u, true));   // accumulate
        CHECK_FALSE(can_fuse_gemm_peer_push_q8(6656u, 0u, 512u, false));     // K == 0
        CHECK_FALSE(can_fuse_gemm_peer_push_q8(64u, 512u, 512u, false));     // N < 128
        CHECK_FALSE(can_fuse_gemm_peer_push_q8(6660u, 2048u, 512u, false));  // N % 128 != 0
        CHECK_FALSE(can_fuse_gemm_peer_push_q8(6656u, 2048u, 128u, false));  // T <= 128
        CHECK_FALSE(can_fuse_gemm_peer_push_q8(256u, 512u, 256u, false));    // T <= 256 && N < 4096

        // M1C MED-2 prefill peer-push F16 (T in [17..64]) & 128x64 Q8 (T in [65..128]) eligibility guards
        CHECK(can_fuse_gemm_prefill_peer_push_f16(64u, 2048u, 17u, false));
        CHECK(can_fuse_gemm_prefill_peer_push_f16(6656u, 9984u, 64u, false));
        CHECK_FALSE(can_fuse_gemm_prefill_peer_push_f16(6656u, 2048u, 16u, false));  // T <= 16
        CHECK_FALSE(can_fuse_gemm_prefill_peer_push_f16(6656u, 2048u, 65u, false));  // T > 64
        CHECK_FALSE(can_fuse_gemm_prefill_peer_push_f16(6656u, 2048u, 32u, true));   // accumulate
        CHECK_FALSE(can_fuse_gemm_prefill_peer_push_f16(6656u, 0u, 32u, false));     // K == 0
        CHECK_FALSE(can_fuse_gemm_prefill_peer_push_f16(32u, 2048u, 32u, false));    // N < 64
        CHECK_FALSE(can_fuse_gemm_prefill_peer_push_f16(6660u, 2048u, 32u, false));  // N % 64 != 0

        CHECK(can_fuse_gemm_prefill_128_peer_push_q8(64u, 2048u, 65u, false));
        CHECK(can_fuse_gemm_prefill_128_peer_push_q8(6656u, 9984u, 128u, false));
        CHECK_FALSE(can_fuse_gemm_prefill_128_peer_push_q8(6656u, 2048u, 64u, false));   // T <= 64
        CHECK_FALSE(can_fuse_gemm_prefill_128_peer_push_q8(6656u, 2048u, 129u, false));  // T > 128
        CHECK_FALSE(can_fuse_gemm_prefill_128_peer_push_q8(6656u, 2048u, 96u, true));    // accumulate
        CHECK_FALSE(can_fuse_gemm_prefill_128_peer_push_q8(6656u, 0u, 96u, false));      // K == 0
        CHECK_FALSE(can_fuse_gemm_prefill_128_peer_push_q8(32u, 2048u, 96u, false));     // N < 64
        CHECK_FALSE(can_fuse_gemm_prefill_128_peer_push_q8(6660u, 2048u, 96u, false));   // N % 64 != 0

        // Non-HIP / invalid-stream dispatch guards (including eager module preloads & dense-stream barriers)
        HipStream dummy_stream{};
        WeightTensor dummy_w{};
        GemmPeerPushF16 pf16{};
        GemmPeerPushQ8  pq8{};
        CHECK_FALSE(gemm_f16_in_f32_out_peer_push_f16(dummy_stream, dummy_w, nullptr, nullptr, 1u, nullptr, 0u, pf16).ok());
        CHECK_FALSE(gemm_f16_in_f32_out_peer_push_q8(dummy_stream, dummy_w, nullptr, nullptr, 1u, nullptr, 0u, pq8).ok());
        CHECK_FALSE(preload_quant_module(dummy_stream, QuantId::Q4_K).ok());
        CHECK_FALSE(preload_splitk_reduce_module(dummy_stream).ok());
        CHECK_FALSE(preload_fused_ops_module(dummy_stream).ok());
        CHECK_FALSE(preload_paged_attention_module(dummy_stream, valinor::engine::kernels::KvDtype::Q6).ok());
        CHECK_FALSE(preload_tp_sampler_module(dummy_stream).ok());
        CHECK_FALSE(launch_dense_stream_wait_dma(dummy_stream, nullptr, nullptr).ok());
        CHECK_FALSE(launch_dense_stream_signal_compute(dummy_stream, nullptr, nullptr).ok());
    }
}

TEST_CASE("Regression: RadixPrefixTree 20,000-block deep chain uses O(1) stack on pin, evict & teardown") {
    // Reproduces the exact Windows 1 MiB stack overflow (0xC0000005 in ntdll!RtlDispatchException)
    // triggered when a 200K+ token prompt (~13,000+ blocks deep) undergoes eviction or destruction.
    constexpr uint32_t kDeepBlocks = 20000u;
    constexpr uint32_t kBs         = valinor::engine::kernels::kKvBlockSize;

    PagedKvConfig cfg{};
    cfg.n_layers          = 1u;
    cfg.n_head_kv         = 1u;
    cfg.head_dim          = 64u;
    cfg.k_dtype           = valinor::engine::kernels::KvDtype::F16;
    cfg.v_dtype           = valinor::engine::kernels::KvDtype::F16;
    cfg.total_full_blocks = kDeepBlocks + 4u;
    cfg.total_swa_blocks  = 0u;
    cfg.swa_window        = 0u;
    cfg.layer_is_swa      = {false};

    auto mgr_res = PagedKvManager::create(cfg);
    REQUIRE(mgr_res.ok());
    auto& mgr = mgr_res.value();

    std::vector<int32_t> deep_tokens(static_cast<size_t>(kDeepBlocks) * kBs);
    for (size_t i = 0; i < deep_tokens.size(); ++i) {
        deep_tokens[i] = static_cast<int32_t>((i % 30000u) + 1u);
    }

    {
        RadixPrefixTree tree(&mgr);
        mgr.set_full_block_evict_callback([&tree](int32_t bid) { tree.on_block_evicted(bid); });

        auto alloc = mgr.allocate_slots(1u, static_cast<uint32_t>(deep_tokens.size()));
        REQUIRE(alloc.ok());
        REQUIRE(tree.insert_prefix(deep_tokens, alloc.value().full_block_table).ok());
        const int32_t block0 = alloc.value().full_block_table[0];
        REQUIRE(mgr.free_seq(1u).ok());
        CHECK(tree.cached_block_count() == kDeepBlocks);

        // Pin & unpin oldest unreferenced prefix across 20,000-block depth (iterative path walk)
        REQUIRE(tree.pin_prefix(deep_tokens).ok());
        CHECK(tree.pinned_prefix_count() == 1u);
        CHECK(tree.unpin_oldest_unreferenced_prefix());
        CHECK(tree.pinned_prefix_count() == 0u);

        // LRU leaf eviction across 20,000-block depth (iterative collect_evictable_leaves)
        CHECK(tree.evict_lru_blocks(1u) == 1u);
        CHECK(tree.cached_block_count() == kDeepBlocks - 1u);

        // Evicting block 0 tears down all 19,999 remaining blocks iteratively (exact crash path!)
        tree.on_block_evicted(block0);
        CHECK(tree.cached_block_count() == 0u);

        // Re-insert deep chain and verify iterative Node::~Node() on scope exit (without calling clear)
        auto alloc2 = mgr.allocate_slots(2u, static_cast<uint32_t>(deep_tokens.size()));
        REQUIRE(alloc2.ok());
        REQUIRE(tree.insert_prefix(deep_tokens, alloc2.value().full_block_table).ok());
        REQUIRE(mgr.free_seq(2u).ok());
        CHECK(tree.cached_block_count() == kDeepBlocks);
        mgr.set_full_block_evict_callback({});
    }

    CHECK(mgr.check_invariants());
}

TEST_CASE("Regression F-R2-KV-01 / CAT5-R2-B2: RadixPrefixTree backtracks to longest live SWA ancestor") {
    // Reproduces win_tier2_ora Turn 5: a 6,160-token (385-block) pinned system prompt lives in
    // VRAM (full blocks [0..384] + pinned SWA tail [257..384]), followed by a deeper Turn 4
    // continuation up to 12,352 tokens (772 blocks) whose SWA ring wraps and recycles unpinned
    // intermediate SWA blocks [385..513]. When Turn 5 diverges at block 600 (9,600 tokens),
    // BOTH peek_prefix_match_tokens() and match_prefix() MUST backtrack in O(L) to the live
    // 6,160-token pinned ancestor instead of collapsing to 0 tokens / triggering a false RAM hit!
    constexpr uint32_t kBs            = valinor::engine::kernels::kKvBlockSize;
    constexpr uint32_t kSysBlocks     = 385u; // 6,160 tokens
    constexpr uint32_t kTurn4Blocks   = 772u; // 12,352 tokens
    constexpr uint32_t kTurn5DivBlks  = 600u; // 9,600 tokens
    constexpr uint32_t kSwaWinToks    = 2048u;
    constexpr uint32_t kSwaTailBlocks = kSwaWinToks / kBs; // 128 blocks

    PagedKvConfig cfg{};
    cfg.n_layers              = 2u;
    cfg.n_head_kv             = 2u;
    cfg.head_dim              = 64u;
    cfg.k_dtype               = valinor::engine::kernels::KvDtype::F16;
    cfg.v_dtype               = valinor::engine::kernels::KvDtype::F16;
    cfg.total_full_blocks     = 900u;
    cfg.total_swa_blocks      = 516u; // 2x ring (258) -> room for 128 pinned SWA + 258 active ring
    cfg.swa_window            = kSwaWinToks;
    cfg.swa_extra_ring_blocks = 128u; // ring = 130 + 128 = 258 blocks
    cfg.layer_is_swa          = {false, true};

    auto mgr_res = PagedKvManager::create(cfg);
    REQUIRE(mgr_res.ok());
    auto& mgr = mgr_res.value();
    RadixPrefixTree tree(&mgr);

    // 1. Insert & pin 6,160-token system prompt (blocks [0..384], SWA tail [257..384])
    const auto full_t4 = make_seq_tokens(10000, kTurn4Blocks * kBs);
    const std::span<const int32_t> sys_span(full_t4.data(), kSysBlocks * kBs);
    auto a_sys = mgr.allocate_slots(1u, static_cast<uint32_t>(sys_span.size()));
    REQUIRE(a_sys.ok());
    REQUIRE(tree.insert_prefix(sys_span, a_sys.value().full_block_table, a_sys.value().swa_block_table).ok());
    REQUIRE(tree.pin_prefix(sys_span).ok());
    REQUIRE(mgr.free_seq(1u).ok());
    CHECK(tree.peek_prefix_match_tokens(sys_span) == kSysBlocks * kBs);

    // 2. Extend seq 2 from the pinned 6,160-token prefix all the way to 12,352 tokens (772 blocks).
    //    Ring size is 258 blocks, so advancing to block 772 naturally wraps and recycles unpinned
    //    intermediate SWA blocks [385..513] while pinned SWA blocks [257..384] remain protected!
    auto m_sys = tree.match_prefix(sys_span);
    REQUIRE(m_sys.matched_tokens == kSysBlocks * kBs);
    REQUIRE(m_sys.swa_tail_valid);
    REQUIRE(mgr.attach_prefix(2u, m_sys.matched_tokens, m_sys.full_block_ids, m_sys.swa_block_ids, m_sys.swa_start_logical_blk).ok());
    auto a_t4 = mgr.allocate_slots(2u, (kTurn4Blocks - kSysBlocks) * kBs);
    REQUIRE(a_t4.ok());
    REQUIRE(tree.insert_prefix(full_t4, a_t4.value().full_block_table, a_t4.value().swa_block_table).ok());
    REQUIRE(mgr.free_seq(2u).ok());

    // 3. Turn 5 prompt shares 600 blocks (9,600 tokens) with Turn 4, then diverges!
    //    At block 600, SWA tail [472..599] includes stale/unmapped blocks [472..513],
    //    so BOTH peek and match MUST backtrack cleanly to the pinned 6,160-token ancestor!
    std::vector<int32_t> turn5(full_t4.begin(), full_t4.begin() + static_cast<std::ptrdiff_t>(kTurn5DivBlks * kBs));
    for (uint32_t i = 0u; i < 64u; ++i) {
        turn5.push_back(900000 + static_cast<int32_t>(i));
    }

    const uint32_t peeked = tree.peek_prefix_match_tokens(turn5);
    CHECK(peeked == kSysBlocks * kBs);

    auto m5 = tree.match_prefix(turn5);
    CHECK(m5.matched_tokens == kSysBlocks * kBs);
    CHECK(m5.swa_tail_valid);
    CHECK(m5.full_block_ids.size() == kSysBlocks);
    CHECK(m5.swa_start_logical_blk == kSysBlocks - kSwaTailBlocks);
    CHECK(m5.swa_block_ids.size() == kSwaTailBlocks);
    CHECK(m5.swa_recompute_start == kSysBlocks * kBs);

    // 4. Full Turn 4 continuation itself STILL matches all 12,352 tokens (its SWA tail [644..771] is live!)
    CHECK(tree.peek_prefix_match_tokens(full_t4) == kTurn4Blocks * kBs);
    auto m4 = tree.match_prefix(full_t4);
    CHECK(m4.matched_tokens == kTurn4Blocks * kBs);
    CHECK(m4.swa_tail_valid);
    CHECK(mgr.check_invariants());
}

TEST_CASE("Regression CAT5-R2-B1: Multi-slot SWA pool allows full 4096-tok prefill chunks via single-active headroom + trim") {
    constexpr uint32_t kBs            = kernels::kKvBlockSize; // 16
    constexpr uint32_t kSwaWin        = 2048u;
    constexpr uint32_t kMaxBatch      = 4096u;
    constexpr uint32_t kParallelSlots = 8u;

    PagedKvConfig cfg{};
    cfg.n_layers              = 2u;
    cfg.n_head_kv             = 2u;
    cfg.head_dim              = 128u;
    cfg.total_full_blocks     = 4608u;
    cfg.swa_window            = kSwaWin;
    cfg.swa_extra_ring_blocks = kMaxBatch / kBs; // 256 blocks
    cfg.layer_is_swa          = {false, true};

    const uint32_t base_ring = cfg.swa_base_ring_blocks();
    const uint32_t full_ring = cfg.swa_ring_blocks();
    REQUIRE(base_ring == 130u);
    REQUIRE(full_ring == 386u);

    // Allocate swa_extra_ring_blocks ONCE for the single actively prefilling sequence!
    cfg.total_swa_blocks        = base_ring * (kParallelSlots + 2u) + cfg.swa_extra_ring_blocks;
    cfg.min_unpinned_swa_blocks = kParallelSlots * base_ring + cfg.swa_extra_ring_blocks + 4u;
    REQUIRE(cfg.validate().ok());

    // 1. max_safe_prefill_chunk MUST stay 4096 at all prompt positions (no 544-token clamping!)
    for (uint32_t pos : {0u, 2048u, 2592u, 4096u, 8192u, 16384u, 24576u, 32768u}) {
        CHECK(cfg.max_safe_prefill_chunk(pos, kMaxBatch) == kMaxBatch);
    }

    auto mgr_res = PagedKvManager::create(cfg);
    REQUIRE(mgr_res.ok());
    auto& mgr = mgr_res.value();

    // Pinned SWA budget must still fit a full 128-block pinned system prompt!
    CHECK(mgr.available_swa_pin_budget() >= 128u);

    // 2. All 8 concurrent sequences grow past swa_window via 4096-tok chunks + trim_expired_swa_blocks
    //    with ZERO OOM and active_swa_blocks bounded strictly by (kParallelSlots * base_ring)!
    for (uint32_t sid = 1u; sid <= kParallelSlots; ++sid) {
        // Two 4096-token chunks -> 8192 tokens (512 blocks > full_ring 386, testing modular wrap!)
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            auto a = mgr.allocate_slots(sid, kMaxBatch);
            REQUIRE(a.ok());
            const uint32_t freed = mgr.trim_expired_swa_blocks(sid);
            CHECK(freed > 0u);
        }
        // Further 1-token decode crossing a block boundary trims cleanly too.
        for (uint32_t d = 0u; d < 20u; ++d) {
            auto a = mgr.allocate_slots(sid, 1u);
            REQUIRE(a.ok());
            (void)mgr.trim_expired_swa_blocks(sid);
        }
        CHECK(mgr.check_invariants());
    }
    CHECK(mgr.stats().active_swa_blocks == kParallelSlots * base_ring);

    // 3. Unknown seq_id and no-op early-length trim are safe.
    CHECK(mgr.trim_expired_swa_blocks(9999u) == 0u);
    REQUIRE(mgr.free_seq(1u).ok());
    auto short_a = mgr.allocate_slots(100u, 512u);
    REQUIRE(short_a.ok());
    CHECK(mgr.trim_expired_swa_blocks(100u) == 0u);
    CHECK(mgr.check_invariants());
}

TEST_CASE("Round 3 F-R3-KV-01A / F-R3-TOK-01: SWA free_seq logical LRU order & non-destructive recycling") {
    constexpr uint32_t kBs      = kernels::kKvBlockSize; // 16
    constexpr uint32_t kSwaWin  = 2048u;
    constexpr uint32_t kRing    = 258u;  // 130 base + 128 extra (exact W7a tight-KV geometry!)
    constexpr uint32_t kSeqBlks = 392u;  // 6,272 tokens (> ring=258 so logical block 258 wraps to slot 0!)

    // 1. F-R3-KV-01A: free_seq() MUST release SWA blocks in ascending logical block order so
    //    logical block 258 (258 % 258 == 0, first SWA tail block of a 6176-tok system prompt!)
    //    gets a HIGHER lru_tick than obsolete logical blocks 134..257 and is NOT evicted first!
    {
        PagedKvConfig cfg{};
        cfg.n_layers                = 2u;
        cfg.n_head_kv               = 2u;
        cfg.head_dim                = 64u;
        cfg.total_full_blocks       = 512u;
        cfg.total_swa_blocks        = 266u; // ring (258) + 8 free headroom (exact W7a pool!)
        cfg.swa_window              = kSwaWin;
        cfg.swa_extra_ring_blocks   = 128u;
        cfg.min_unpinned_swa_blocks = 262u;
        cfg.layer_is_swa            = {false, true};
        REQUIRE(cfg.swa_ring_blocks() == kRing);

        auto mgr_res = PagedKvManager::create(cfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();
        RadixPrefixTree tree(&mgr);

        const auto toks = make_seq_tokens(50000, kSeqBlks * kBs);
        // Allocate in 128-block chunks (matching prefill ubatch)
        auto a1 = mgr.allocate_slots(1u, 128u * kBs);
        REQUIRE(a1.ok());
        auto a2 = mgr.allocate_slots(1u, 128u * kBs);
        REQUIRE(a2.ok());
        auto a3 = mgr.allocate_slots(1u, (kSeqBlks - 256u) * kBs);
        REQUIRE(a3.ok());
        REQUIRE(tree.insert_prefix(toks, a3.value().full_block_table, a3.value().swa_block_table).ok());

        // Capture physical SWA blocks for logical blocks 134..257 vs 258..391 before free_seq()
        const auto sbt = mgr.swa_block_table(1u);
        REQUIRE(sbt.size() == kRing);
        const int32_t phys_lb_134 = sbt[134u % kRing];
        const int32_t phys_lb_257 = sbt[257u % kRing];
        const int32_t phys_lb_258 = sbt[258u % kRing]; // slot 0!
        const int32_t phys_lb_391 = sbt[391u % kRing];
        REQUIRE(phys_lb_134 >= 0);
        REQUIRE(phys_lb_257 >= 0);
        REQUIRE(phys_lb_258 >= 0);
        REQUIRE(phys_lb_391 >= 0);
        const uint64_t gen_258_before = mgr.swa_block_generation(phys_lb_258);

        REQUIRE(mgr.free_seq(1u).ok());
        // Strict chronological LRU ordering: lb 134 < lb 257 < lb 258 < lb 391!
        CHECK(mgr.swa_block_lru_tick(phys_lb_134) < mgr.swa_block_lru_tick(phys_lb_257));
        CHECK(mgr.swa_block_lru_tick(phys_lb_257) < mgr.swa_block_lru_tick(phys_lb_258));
        CHECK(mgr.swa_block_lru_tick(phys_lb_258) < mgr.swa_block_lru_tick(phys_lb_391));
        CHECK(mgr.swa_block_lru_tick(-1) == 0u);
        CHECK(mgr.swa_block_lru_tick(999999) == 0u);

        // Exhaust all 8 free blocks + trigger 10 LRU evictions (simulating Turn 2 on W7a):
        // logical block 134 MUST be the very first evicted, and logical block 258 MUST survive intact!
        std::vector<int32_t> temp_blks;
        for (uint32_t i = 0u; i < 18u; ++i) {
            auto b = mgr.acquire_swa_block();
            REQUIRE(b.ok());
            temp_blks.push_back(b.value());
        }
        CHECK(temp_blks[8] == phys_lb_134);
        CHECK(mgr.swa_block_generation(phys_lb_258) == gen_258_before);
        // The 6,176-token system prompt (386 blocks, SWA tail [258..385]) is STILL 100% live in RadixPrefixTree!
        const std::span<const int32_t> sys_6176(toks.data(), 386u * kBs);
        CHECK(tree.peek_prefix_match_tokens(sys_6176) == 386u * kBs);
        for (int32_t b : temp_blks) {
            REQUIRE(mgr.release_swa_block(b).ok());
        }

        // Also verify free_seq() & trim_expired_swa_blocks() after truncate_seq() on a wrapped sequence!
        auto at = mgr.allocate_slots(2u, 200u * kBs);
        REQUIRE(at.ok());
        auto at2 = mgr.allocate_slots(2u, 100u * kBs); // 300 blocks > ring=258 -> wrapped!
        REQUIRE(at2.ok());
        REQUIRE(mgr.truncate_seq(2u, 150u * kBs).ok()); // 150 < ring=258, leaves slots [150..257] populated!
        CHECK(mgr.trim_expired_swa_blocks(2u) > 0u);
        REQUIRE(mgr.free_seq(2u).ok());
        auto at3 = mgr.allocate_slots(3u, 200u * kBs);
        REQUIRE(at3.ok());
        auto at4 = mgr.allocate_slots(3u, 100u * kBs);
        REQUIRE(at4.ok());
        REQUIRE(mgr.truncate_seq(3u, 100u * kBs).ok()); // Leaves slots [100..257] populated for free_seq()!
        REQUIRE(mgr.free_seq(3u).ok());
        CHECK(mgr.check_invariants());
    }

    // 2. F-R3-TOK-01: allocate_slots() prefers evicting globally older idle cached SWA blocks
    //    instead of punching an in-place recycled hole through the active sequence's own cached prefix!
    {
        PagedKvConfig cfg{};
        cfg.n_layers            = 2u;
        cfg.n_head_kv           = 2u;
        cfg.head_dim            = 64u;
        cfg.total_full_blocks   = 128u;
        cfg.total_swa_blocks    = 12u; // ring = 6 (swa_window=64 -> 4+2=6), 2x ring total
        cfg.swa_window          = 64u;
        cfg.layer_is_swa        = {false, true};
        REQUIRE(cfg.swa_ring_blocks() == 6u);

        auto mgr_res = PagedKvManager::create(cfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();
        RadixPrefixTree tree(&mgr);

        // Old request 1 caches 6 SWA blocks (fills half the pool with older idle cached blocks)
        const auto old_toks = make_seq_tokens(100, 6u * kBs);
        auto a_old = mgr.allocate_slots(1u, 6u * kBs);
        REQUIRE(a_old.ok());
        REQUIRE(tree.insert_prefix(old_toks, a_old.value().full_block_table, a_old.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(1u).ok());

        // Active conversation Turn 1 caches 6 SWA blocks (now swa_free_ is completely EMPTY!)
        const auto conv_toks = make_seq_tokens(2000, 6u * kBs);
        auto a_c1 = mgr.allocate_slots(2u, 6u * kBs);
        REQUIRE(a_c1.ok());
        REQUIRE(tree.insert_prefix(conv_toks, a_c1.value().full_block_table, a_c1.value().swa_block_table).ok());
        REQUIRE(mgr.stats().free_swa_blocks == 0u);
        const int32_t conv_swa_blk0 = a_c1.value().swa_block_table[0];
        const uint64_t gen_conv0    = mgr.swa_block_generation(conv_swa_blk0);
        REQUIRE(mgr.free_seq(2u).ok());

        // Turn 2 attaches conversation prefix (retains its 6 newer SWA blocks) and grows by 2 blocks,
        // wrapping slot 0..1 while swa_free_ is empty: pin old_toks block 0 so pin_refs>0 is skipped,
        // while unpinned older blocks are still evicted instead of recycling conv_swa_blk0 in place!
        REQUIRE(mgr.pin_swa_block(a_old.value().swa_block_table[0]).ok());
        auto m_c = tree.match_prefix(conv_toks);
        REQUIRE(m_c.matched_tokens == 6u * kBs);
        REQUIRE(mgr.attach_prefix(3u, m_c.matched_tokens, m_c.full_block_ids, m_c.swa_block_ids, m_c.swa_start_logical_blk).ok());
        auto a_c2 = mgr.allocate_slots(3u, 2u * kBs);
        REQUIRE(a_c2.ok());
        CHECK(a_c2.value().swa_recycled_count == 0u);
        CHECK(mgr.swa_block_generation(conv_swa_blk0) == gen_conv0);
        REQUIRE(mgr.unpin_swa_block(a_old.value().swa_block_table[0]).ok());
        REQUIRE(mgr.free_seq(3u).ok());
        CHECK(mgr.check_invariants());
    }

    // 3. RadixPrefixTree::pin_prefix() SWA-pin upgrade & is_prefix_swa_pinned()
    {
        PagedKvConfig cfg{};
        cfg.n_layers                = 2u;
        cfg.n_head_kv               = 2u;
        cfg.head_dim                = 64u;
        cfg.total_full_blocks       = 32u;
        cfg.total_swa_blocks        = 12u; // ring=6, budget=6 (enough for 1x 4-blk tail, NOT 2x 4-blk tails)
        cfg.swa_window              = 64u;
        cfg.min_unpinned_swa_blocks = 6u;
        cfg.layer_is_swa            = {false, true};
        auto mgr_res = PagedKvManager::create(cfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();
        RadixPrefixTree tree(&mgr);

        const auto p1 = make_seq_tokens(700, 4u * kBs);
        const auto p2 = make_seq_tokens(900, 4u * kBs);
        auto a1 = mgr.allocate_slots(1u, 4u * kBs);
        REQUIRE(a1.ok());
        REQUIRE(tree.insert_prefix(p1, a1.value().full_block_table, a1.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(1u).ok());
        auto a2 = mgr.allocate_slots(2u, 4u * kBs);
        REQUIRE(a2.ok());
        REQUIRE(tree.insert_prefix(p2, a2.value().full_block_table, a2.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(2u).ok());

        REQUIRE(tree.pin_prefix(p1).ok());
        CHECK(tree.is_prefix_swa_pinned(p1));
        REQUIRE(tree.pin_prefix(p1).ok()); // Idempotent!
        // p2 exceeds remaining SWA budget (6 - 4 = 2 < 4) -> Full-only pin initially
        REQUIRE(tree.pin_prefix(p2).ok());
        CHECK(tree.is_prefix_pinned(p2));
        CHECK_FALSE(tree.is_prefix_swa_pinned(p2));
        // Unpinning p1 frees budget -> re-pinning p2 upgrades SWA pin cleanly without double-counting!
        REQUIRE(tree.unpin_prefix(p1).ok());
        REQUIRE(tree.pin_prefix(p2).ok());
        CHECK(tree.is_prefix_swa_pinned(p2));
        CHECK(tree.pinned_prefix_count() == 1u);
        REQUIRE(tree.unpin_prefix(p2).ok());
        CHECK(mgr.check_invariants());
    }

    // 4. F-R3-KV-01(B) & F-R3-KV-01(D): insert_prefix() BEFORE trim_expired_swa_blocks() preserves
    //    multi-slot SWA tail blocks [0..5] on 2172-tok prompts, and RadixPrefixTree::match_prefix()
    //    honors min_swa_prefix_tokens (Source 2 swa_floor) when preceding SWA blocks are still live!
    {
        PagedKvConfig cfg{};
        cfg.n_layers                = 2u;
        cfg.n_head_kv               = 2u;
        cfg.head_dim                = 64u;
        cfg.total_full_blocks       = 256u;
        cfg.total_swa_blocks        = 320u;
        cfg.swa_window              = 2048u;
        cfg.swa_extra_ring_blocks   = 128u; // base_ring=130, full ring=258 (mirrors multi-slot L6!)
        cfg.min_unpinned_swa_blocks = 130u;
        cfg.layer_is_swa            = {false, true};
        REQUIRE(cfg.swa_ring_blocks() == 258u);

        auto mgr_res = PagedKvManager::create(cfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();
        RadixPrefixTree tree(&mgr);

        // Simulate probe 3a (2176 tokens = 136 blocks > base_ring=130):
        // insert_prefix() MUST run BEFORE trim_expired_swa_blocks()!
        const auto toks = make_seq_tokens(50000, 136u * kBs);
        auto a1 = mgr.allocate_slots(1u, 136u * kBs);
        REQUIRE(a1.ok());
        REQUIRE(tree.insert_prefix(toks, mgr.full_block_table(1u), mgr.swa_block_table(1u)).ok());
        CHECK(mgr.trim_expired_swa_blocks(1u) == 6u); // releases active refs on [0..5], keeping them cached!

        // 2032-token prefix (127 blocks, SWA tail [0..126]) MUST stay 100% live and SWA-pinnable!
        const std::span<const int32_t> p2032(toks.data(), 127u * kBs);
        auto m2032 = tree.match_prefix(p2032);
        CHECK(m2032.matched_tokens == 127u * kBs);
        CHECK(m2032.swa_tail_valid);
        CHECK(m2032.swa_start_logical_blk == 0u);
        CHECK(m2032.swa_block_ids.size() == 127u);
        REQUIRE(tree.pin_prefix(p2032).ok());
        CHECK(tree.is_prefix_swa_pinned(p2032));

        // F-R3-KV-01(D): match_prefix(full_136_blks, min_swa_prefix_tokens=2032) MUST extend
        // swa_start_logical_blk from 8 (136 - 128) back to 0 so exact-prompt replays stay live!
        auto m_no_floor = tree.match_prefix(toks, 0u);
        CHECK(m_no_floor.matched_tokens == 136u * kBs);
        CHECK(m_no_floor.swa_tail_valid);
        CHECK(m_no_floor.swa_start_logical_blk == 8u);
        CHECK(m_no_floor.swa_block_ids.size() == 128u);

        auto m_with_floor = tree.match_prefix(toks, 127u * kBs);
        CHECK(m_with_floor.matched_tokens == 136u * kBs);
        CHECK(m_with_floor.swa_tail_valid);
        CHECK(m_with_floor.swa_start_logical_blk == 0u);
        CHECK(m_with_floor.swa_block_ids.size() == 136u);

        // Also test 1-extra-block floor extension when floor_blk > 0 (e.g. 136 blks with floor=134 blks -> floor_blk=6 -> cand 5)
        auto m_mid_floor = tree.match_prefix(toks, 134u * kBs);
        CHECK(m_mid_floor.matched_tokens == 136u * kBs);
        CHECK(m_mid_floor.swa_tail_valid);
        CHECK(m_mid_floor.swa_start_logical_blk == 5u);
        CHECK(m_mid_floor.swa_block_ids.size() == 131u);

        REQUIRE(tree.unpin_prefix(p2032).ok());
        REQUIRE(mgr.free_seq(1u).ok());
        CHECK(mgr.check_invariants());
    }
}

TEST_CASE("WP2.3B: RadixPrefixTree multi-namespace LoRA isolation & shared LRU/pin eviction") {
    constexpr uint32_t kBs = valinor::engine::kernels::kKvBlockSize;
    PagedKvConfig cfg{};
    cfg.n_layers          = 2u;
    cfg.n_head_kv         = 2u;
    cfg.head_dim          = 64u;
    cfg.total_full_blocks = 12u;
    cfg.total_swa_blocks  = 0u;
    cfg.layer_is_swa      = {false, false};

    auto mgr_res = PagedKvManager::create(cfg);
    REQUIRE(mgr_res.ok());
    auto& mgr = mgr_res.value();

    RadixPrefixTree tree(&mgr);
    CHECK(tree.active_namespace() == 0ull);

    const std::vector<int32_t> toks = [&]() {
        std::vector<int32_t> v(2u * kBs);
        for (size_t i = 0u; i < v.size(); ++i) v[i] = static_cast<int32_t>(100 + i);
        return v;
    }();

    // Allocate distinct physical KV blocks for Base (ns=0), LoRA-A (ns=0xAAA1), LoRA-B (ns=0xBBB2)
    REQUIRE(mgr.allocate_slots(1u, 2u * kBs).ok());
    REQUIRE(mgr.allocate_slots(2u, 2u * kBs).ok());
    REQUIRE(mgr.allocate_slots(3u, 2u * kBs).ok());
    const auto bt_base  = mgr.full_block_table(1u);
    const auto bt_loraA = mgr.full_block_table(2u);
    const auto bt_loraB = mgr.full_block_table(3u);

    tree.set_active_namespace(0ull);
    REQUIRE(tree.insert_prefix(toks, bt_base).ok());

    constexpr uint64_t kNsA = 0xAAA1ull;
    constexpr uint64_t kNsB = 0xBBB2ull;
    constexpr uint64_t kNsC = 0xCCC3ull;

    // Unseen namespace must return 0 match and fail pin cleanly (zero cross-hit with base!)
    tree.set_active_namespace(kNsA);
    CHECK(tree.active_namespace() == kNsA);
    CHECK(tree.peek_prefix_match_tokens(toks) == 0u);
    CHECK(tree.match_prefix(toks).matched_tokens == 0u);
    CHECK_FALSE(tree.pin_prefix(toks).ok());
    CHECK_FALSE(tree.is_prefix_pinned(toks));

    // Insert same tokens under LoRA-A and LoRA-B
    REQUIRE(tree.insert_prefix(toks, bt_loraA).ok());
    tree.set_active_namespace(kNsB);
    REQUIRE(tree.insert_prefix(toks, bt_loraB).ok());
    CHECK(tree.cached_block_count() == 6u);

    // Verify exact namespace-isolated matches
    tree.set_active_namespace(0ull);
    auto m_base = tree.match_prefix(toks);
    CHECK(m_base.matched_tokens == 2u * kBs);
    CHECK(m_base.full_block_ids == std::vector<int32_t>(bt_base.begin(), bt_base.end()));

    tree.set_active_namespace(kNsA);
    auto m_a = tree.match_prefix(toks);
    CHECK(m_a.matched_tokens == 2u * kBs);
    CHECK(m_a.full_block_ids == std::vector<int32_t>(bt_loraA.begin(), bt_loraA.end()));
    CHECK(tree.peek_prefix_match_tokens(toks) == 2u * kBs);

    tree.set_active_namespace(kNsB);
    auto m_b = tree.match_prefix(toks);
    CHECK(m_b.matched_tokens == 2u * kBs);
    CHECK(m_b.full_block_ids == std::vector<int32_t>(bt_loraB.begin(), bt_loraB.end()));

    // Unseen namespace C still returns 0
    tree.set_active_namespace(kNsC);
    CHECK(tree.peek_prefix_match_tokens(toks) == 0u);
    CHECK(tree.match_prefix(toks).matched_tokens == 0u);

    // Release active seq refs so blocks become evictable/unpinnable across namespaces
    REQUIRE(mgr.free_seq(1u).ok());
    REQUIRE(mgr.free_seq(2u).ok());
    REQUIRE(mgr.free_seq(3u).ok());

    // Pin LoRA-A prefix, verify global unpin_oldest_unreferenced_prefix finds it even when active ns is kNsC
    tree.set_active_namespace(kNsA);
    REQUIRE(tree.pin_prefix(toks).ok());
    CHECK(tree.pinned_prefix_count() == 1u);
    CHECK(tree.is_prefix_pinned(toks));

    tree.set_active_namespace(kNsC);
    CHECK(tree.unpin_oldest_unreferenced_prefix());
    CHECK(tree.pinned_prefix_count() == 0u);

    // Global LRU eviction evicts across ALL namespaces (base was touched earliest -> evicted first!)
    CHECK(tree.evict_lru_blocks(2u) == 2u);
    CHECK(tree.cached_block_count() == 4u);
    tree.set_active_namespace(0ull);
    CHECK(tree.peek_prefix_match_tokens(toks) == 0u);
    tree.set_active_namespace(kNsA);
    CHECK(tree.peek_prefix_match_tokens(toks) == 2u * kBs);

    tree.clear();
    CHECK(tree.cached_block_count() == 0u);
    CHECK(mgr.check_invariants());

    // KvCacheFingerprint::matches_base_layout field-by-field coverage + corrupt zero lora_fingerprint .valkv
    {
        KvCacheFingerprint fp{};
        fp.model_fingerprint    = "m1";
        fp.architecture         = "muse-glimmer";
        fp.n_layers             = 2u;
        fp.n_head_kv            = 2u;
        fp.head_dim             = 64u;
        fp.block_size           = 16u;
        fp.swa_window           = 0u;
        fp.kv_k_dtype           = kernels::KvDtype::F16;
        fp.kv_v_dtype           = kernels::KvDtype::F16;
        fp.world_size           = 1u;
        fp.tp_shard_hash        = "s0";
        fp.cache_format_version = kValkvFormatVersion;
        fp.lora_fingerprint     = 0x123456789ABCDEF0ull;

        auto diff_check = [&](auto mutator) {
            KvCacheFingerprint b = fp;
            mutator(b);
            CHECK_FALSE(fp.matches_base_layout(b));
        };
        diff_check([](KvCacheFingerprint& b) { b.model_fingerprint = "m2"; });
        diff_check([](KvCacheFingerprint& b) { b.architecture = "other"; });
        diff_check([](KvCacheFingerprint& b) { b.n_layers = 4u; });
        diff_check([](KvCacheFingerprint& b) { b.n_head_kv = 4u; });
        diff_check([](KvCacheFingerprint& b) { b.head_dim = 128u; });
        diff_check([](KvCacheFingerprint& b) { b.block_size = 32u; });
        diff_check([](KvCacheFingerprint& b) { b.swa_window = 2048u; });
        diff_check([](KvCacheFingerprint& b) { b.kv_k_dtype = kernels::KvDtype::Q8; });
        diff_check([](KvCacheFingerprint& b) { b.kv_v_dtype = kernels::KvDtype::Q8; });
        diff_check([](KvCacheFingerprint& b) { b.world_size = 2u; });
        diff_check([](KvCacheFingerprint& b) { b.tp_shard_hash = "s1"; });
        diff_check([](KvCacheFingerprint& b) { b.cache_format_version = 999u; });

        // Serialize a LoRA snapshot, then zero the trailing 8-byte lora_fingerprint in header -> must fail
        KvPrefixSnapshot snap{};
        snap.fingerprint     = fp;
        snap.tokens          = make_seq_tokens(100, 16u);
        snap.num_full_blocks = 1u;
        snap.num_swa_blocks  = 0u;
        const size_t blk_b =
            (kernels::kv_block_bytes(fp.kv_k_dtype, fp.n_head_kv, fp.head_dim) +
             kernels::kv_block_bytes(fp.kv_v_dtype, fp.n_head_kv, fp.head_dim)) *
            fp.n_layers;
        snap.rank_payloads.resize(1u);
        snap.rank_payloads[0].assign(blk_b, 0x11u);
        auto ser = serialize_valkv(snap, /*pinned=*/false, 1770000000LL);
        REQUIRE(ser.ok());
        auto bytes = ser.value();
        // Header length is at offset 12 (u32 LE); last 8 bytes of header are lora_fingerprint
        uint32_t hdr_len = 0u;
        std::memcpy(&hdr_len, bytes.data() + 12u, sizeof(uint32_t));
        REQUIRE(hdr_len >= 8u);
        std::memset(bytes.data() + hdr_len - 8u, 0, 8u);
        auto bad_hdr = parse_valkv_header(bytes, static_cast<uint64_t>(bytes.size()));
        CHECK_FALSE(bad_hdr.ok());
        CHECK(bad_hdr.error_code() == ErrorCode::CorruptFormat);
    }
}

TEST_CASE("CAT3-R5 Stage-B Remediation: H2 budget sentinel, M2 InPlace reject & far-block rollback, M4 RadixPrefixTree pruning") {
    constexpr uint32_t kBs = valinor::engine::kernels::kKvBlockSize;

    // 1. CAT3-R5-H2: EngineLoadConfig::moe_vram_expert_budget_bytes defaults to UINT64_MAX (unlimited ALL-VRAM),
    //    unambiguously distinct from 0 (0 bytes VRAM experts = 100% host RAM).
    {
        EngineLoadConfig def_cfg{};
        CHECK(def_cfg.moe_vram_expert_budget_bytes == std::numeric_limits<uint64_t>::max());
    }

    // 2. CAT3-R5-M2 / CAT1-MED-1: Both MuseGlimmerRunner::load() and NemotronHMoeRunner::load()
    //    loudly reject unwired ElasticKvMode::InPlace with InvalidArgument.
    {
        auto inp_res = make_elastic_kv_config(
            valinor::engine::kernels::KvDtype::F16,
            valinor::engine::kernels::KvDtype::F16,
            64u,
            ElasticKvMode::InPlace);
        REQUIRE(inp_res.ok());

        EngineLoadConfig cfg{};
        cfg.kv_k_dtype = valinor::engine::kernels::KvDtype::F16;
        cfg.kv_v_dtype = valinor::engine::kernels::KvDtype::F16;
        cfg.elastic_kv = inp_res.value();

        auto muse = make_muse_glimmer_runner();
        REQUIRE(muse != nullptr);
        const auto st_muse = muse->load(cfg);
        CHECK_FALSE(st_muse.ok());
        CHECK(st_muse.code == ErrorCode::InvalidArgument);
        CHECK(st_muse.message.find("DualTierPool") != std::string::npos);

        auto c3 = make_nemotron_h_moe_runner();
        REQUIRE(c3 != nullptr);
        const auto st_c3 = c3->load(cfg);
        CHECK_FALSE(st_c3.ok());
        CHECK(st_c3.code == ErrorCode::InvalidArgument);
        CHECK(st_c3.message.find("DualTierPool") != std::string::npos);
    }

    // 3. CAT3-R5-M2: ElasticKvController::commit_downquant_batch() leaks ZERO far blocks on
    //    mid-batch migrate_full_block_to_far() failure, OOB src_block failure, or shared far block.
    {
        PagedKvConfig kv_cfg{};
        kv_cfg.n_layers              = 2u;
        kv_cfg.n_head_kv             = 2u;
        kv_cfg.head_dim              = 64u;
        kv_cfg.k_dtype               = valinor::engine::kernels::KvDtype::F16;
        kv_cfg.v_dtype               = valinor::engine::kernels::KvDtype::F16;
        kv_cfg.total_full_blocks     = 8u;
        kv_cfg.total_far_full_blocks = 6u;
        kv_cfg.far_k_dtype           = valinor::engine::kernels::KvDtype::Q6;
        kv_cfg.far_v_dtype           = valinor::engine::kernels::KvDtype::Q4;
        kv_cfg.layer_is_swa          = {false, false};

        auto mgr_res = PagedKvManager::create(kv_cfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();

        ElasticKvConfig ecfg{};
        ecfg.enabled                = true;
        ecfg.mode                   = ElasticKvMode::DualTierPool;
        ecfg.near_k_dtype           = valinor::engine::kernels::KvDtype::F16;
        ecfg.near_v_dtype           = valinor::engine::kernels::KvDtype::F16;
        ecfg.far_k_dtype            = valinor::engine::kernels::KvDtype::Q6;
        ecfg.far_v_dtype            = valinor::engine::kernels::KvDtype::Q4;
        ecfg.near_window_tokens     = kBs;
        ecfg.pressure_trigger_ratio = 0.75f;
        ecfg.pressure_target_ratio  = 0.25f;

        auto ctrl_res = ElasticKvController::create(ecfg, kv_cfg.total_full_blocks, 2u, 2u, 64u);
        REQUIRE(ctrl_res.ok());
        auto& ctrl = ctrl_res.value();

        // Fill 7/8 near blocks (87.5% >= 75%) -> 5 eligible blocks planned to reach 2/8 (25%)
        REQUIRE(mgr.allocate_slots(1u, 7u * kBs).ok());
        auto batch_res = ctrl.plan_downquant_batch(mgr);
        REQUIRE(batch_res.ok());
        auto ops = std::move(batch_res.value());
        REQUIRE(ops.size() >= 3u);
        const uint32_t free_far_after_plan = mgr.free_far_full_blocks();
        CHECK(free_far_after_plan == kv_cfg.total_far_full_blocks - static_cast<uint32_t>(ops.size()));

        // Force mid-batch failure at index 1 by pinning ops[1].src_block after planning
        REQUIRE(mgr.pin_block(ops[1].src_block).ok());
        const auto commit_st = ctrl.commit_downquant_batch(mgr, ops);
        CHECK_FALSE(commit_st.ok());

        // Index 0 migrated cleanly; indices [1..n-1] MUST be returned to far_full_free_ (0 leaked far blocks!)
        CHECK_FALSE(mgr.is_far_block_free(ops[0].dst_block));
        CHECK(mgr.far_block_ref_count(ops[0].dst_block) == 1u);
        for (size_t k = 1u; k < ops.size(); ++k) {
            CHECK(mgr.is_far_block_free(ops[k].dst_block));
        }
        CHECK(mgr.free_far_full_blocks() == kv_cfg.total_far_full_blocks - 1u);
        CHECK(mgr.check_invariants());
        REQUIRE(mgr.unpin_block(ops[1].src_block).ok());

        // Also test OOB src_block failure at index 0 -> releases ALL acquired far blocks!
        auto f0 = mgr.acquire_far_block();
        auto f1 = mgr.acquire_far_block();
        REQUIRE(f0.ok());
        REQUIRE(f1.ok());
        const uint32_t free_before_oob = mgr.free_far_full_blocks();
        std::vector<ElasticDownquantOp> bad_ops(2u);
        bad_ops[0].src_block = -1;
        bad_ops[0].dst_block = f0.value();
        bad_ops[0].in_place  = false;
        bad_ops[1].src_block = ops[1].src_block;
        bad_ops[1].dst_block = f1.value();
        bad_ops[1].in_place  = false;
        CHECK_FALSE(ctrl.commit_downquant_batch(mgr, bad_ops).ok());
        CHECK(mgr.is_far_block_free(f0.value()));
        CHECK(mgr.is_far_block_free(f1.value()));
        CHECK(mgr.free_far_full_blocks() == free_before_oob + 2u);
        CHECK(mgr.check_invariants());

        // Also test already-shared far block (active_refs == 2) at failing index: never corrupts its refcount
        // while still releasing subsequent freshly-acquired far blocks!
        REQUIRE(mgr.retain_far_block(ops[0].dst_block).ok());
        CHECK(mgr.far_block_ref_count(ops[0].dst_block) == 2u);
        auto f_tail = mgr.acquire_far_block();
        REQUIRE(f_tail.ok());
        std::vector<ElasticDownquantOp> shared_fail_ops(2u);
        shared_fail_ops[0].src_block = ops[1].src_block;
        shared_fail_ops[0].dst_block = ops[0].dst_block; // ref == 2 -> migrate rejects without touching it
        shared_fail_ops[0].in_place  = false;
        shared_fail_ops[1].src_block = ops[2].src_block;
        shared_fail_ops[1].dst_block = f_tail.value();
        shared_fail_ops[1].in_place  = false;
        CHECK_FALSE(ctrl.commit_downquant_batch(mgr, shared_fail_ops).ok());
        CHECK(mgr.far_block_ref_count(ops[0].dst_block) == 2u);
        CHECK(mgr.is_far_block_free(f_tail.value()));
        REQUIRE(mgr.release_far_block(ops[0].dst_block).ok());
        REQUIRE(mgr.free_seq(1u).ok());
        CHECK(mgr.free_far_full_blocks() == kv_cfg.total_far_full_blocks);
        CHECK(mgr.check_invariants());
    }

    // 4. CAT3-R5-M4 (L2): RadixPrefixTree prunes empty non-default LoRA namespace roots on eviction,
    //    failed/far inserts, and bounds idle namespaces via soft cap.
    {
        // 4a. Insert & evict 100 distinct LoRA namespaces -> roots_.size() returns to 1 (default root only)!
        PagedKvConfig cfg{};
        cfg.n_layers          = 2u;
        cfg.n_head_kv         = 2u;
        cfg.head_dim          = 64u;
        cfg.total_full_blocks = 128u;
        cfg.layer_is_swa      = {false, false};
        auto mgr_res          = PagedKvManager::create(cfg);
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();

        RadixPrefixTree tree(&mgr);
        CHECK(tree.namespace_count() == 1u);

        for (uint64_t ns = 1ull; ns <= 100ull; ++ns) {
            const auto toks = make_seq_tokens(static_cast<int32_t>(ns * 100ull), kBs);
            auto a = mgr.allocate_slots(static_cast<uint32_t>(ns), kBs);
            REQUIRE(a.ok());
            tree.set_active_namespace(ns);
            REQUIRE(tree.insert_prefix(toks, a.value().full_block_table).ok());
            REQUIRE(mgr.free_seq(static_cast<uint32_t>(ns)).ok());
        }
        CHECK(tree.cached_block_count() == 100u);
        CHECK(tree.namespace_count() == 101u);

        const uint32_t evicted = tree.evict_lru_blocks(100u);
        CHECK(evicted == 100u);
        CHECK(tree.cached_block_count() == 0u);
        CHECK(tree.namespace_count() == 1u); // Default namespace 0 only!
        CHECK(mgr.check_invariants());

        // 4b. Failed insert (free block) & far-encoded block insert on unseen namespaces leave zero empty roots!
        const auto dummy_toks = make_seq_tokens(90000, kBs);
        tree.set_active_namespace(0xDEAD0001ull);
        const std::array<int32_t, 1> far_ids = {encode_far_block_id(0)};
        CHECK(tree.insert_prefix(dummy_toks, far_ids).ok());
        CHECK(tree.namespace_count() == 1u);

        tree.set_active_namespace(0xDEAD0002ull);
        const std::array<int32_t, 1> free_ids = {0};
        CHECK_FALSE(tree.insert_prefix(dummy_toks, free_ids).ok());
        CHECK(tree.namespace_count() == 1u);

        // 4c. Pool-pressure eviction (on_block_evicted) across 100 distinct LoRA namespaces on a 4-block pool
        PagedKvConfig tiny_cfg = cfg;
        tiny_cfg.total_full_blocks = 4u;
        auto tmgr_res = PagedKvManager::create(tiny_cfg);
        REQUIRE(tmgr_res.ok());
        auto& tmgr = tmgr_res.value();
        RadixPrefixTree ttree(&tmgr);
        for (uint64_t ns = 1001ull; ns <= 1100ull; ++ns) {
            const auto toks = make_seq_tokens(static_cast<int32_t>(ns * 32ull), kBs);
            auto a = tmgr.allocate_slots(1u, kBs);
            REQUIRE(a.ok());
            ttree.set_active_namespace(ns);
            REQUIRE(ttree.insert_prefix(toks, a.value().full_block_table).ok());
            REQUIRE(tmgr.free_seq(1u).ok());
            CHECK(ttree.namespace_count() <= 5u);
        }
        // Drain all 4 blocks -> evicts all cached namespaces via on_block_evicted -> back to 1!
        std::vector<int32_t> held;
        for (uint32_t i = 0u; i < 4u; ++i) {
            auto b = tmgr.acquire_block();
            REQUIRE(b.ok());
            held.push_back(b.value());
        }
        CHECK(ttree.cached_block_count() == 0u);
        CHECK(ttree.namespace_count() == 1u);
        for (int32_t b : held) {
            REQUIRE(tmgr.release_block(b).ok());
        }
        CHECK(tmgr.check_invariants());

        // 4d. Soft namespace cap (kMaxNamespaces) evicts oldest idle namespace while protecting pinned
        //     and actively-referenced namespaces!
        {
            PagedKvConfig cap_cfg = cfg;
            cap_cfg.total_full_blocks = static_cast<uint32_t>(RadixPrefixTree::kMaxNamespaces) + 40u;
            auto cmgr_res = PagedKvManager::create(cap_cfg);
            REQUIRE(cmgr_res.ok());
            auto& cmgr = cmgr_res.value();
            RadixPrefixTree cap_tree(&cmgr);

            // ns = 1: pinned (unreferenced) -> must survive cap eviction
            const auto pinned_toks = make_seq_tokens(1, kBs);
            auto a_pin = cmgr.allocate_slots(1u, kBs);
            REQUIRE(a_pin.ok());
            cap_tree.set_active_namespace(1ull);
            REQUIRE(cap_tree.insert_prefix(pinned_toks, a_pin.value().full_block_table).ok());
            REQUIRE(cmgr.free_seq(1u).ok());
            REQUIRE(cap_tree.pin_prefix(pinned_toks).ok());

            // ns = 2: actively referenced (seq 2 still live) -> must survive cap eviction
            const auto active_toks = make_seq_tokens(200, kBs);
            auto a_act = cmgr.allocate_slots(2u, kBs);
            REQUIRE(a_act.ok());
            cap_tree.set_active_namespace(2ull);
            REQUIRE(cap_tree.insert_prefix(active_toks, a_act.value().full_block_table).ok());

            // ns = 3..total_ns: idle cached namespaces -> exceed kMaxNamespaces and trigger eviction of oldest idle (ns = 3)
            const uint64_t total_ns = static_cast<uint64_t>(RadixPrefixTree::kMaxNamespaces) + 20ull;
            for (uint64_t ns = 3ull; ns <= total_ns; ++ns) {
                const auto toks = make_seq_tokens(static_cast<int32_t>(ns * 64ull), kBs);
                auto a = cmgr.allocate_slots(3u, kBs);
                REQUIRE(a.ok());
                cap_tree.set_active_namespace(ns);
                REQUIRE(cap_tree.insert_prefix(toks, a.value().full_block_table).ok());
                REQUIRE(cmgr.free_seq(3u).ok());
            }
            CHECK(cap_tree.namespace_count() <= RadixPrefixTree::kMaxNamespaces);
            cap_tree.set_active_namespace(1ull);
            CHECK(cap_tree.peek_prefix_match_tokens(pinned_toks) == kBs);
            cap_tree.set_active_namespace(2ull);
            CHECK(cap_tree.peek_prefix_match_tokens(active_toks) == kBs);
            cap_tree.set_active_namespace(3ull);
            CHECK(cap_tree.peek_prefix_match_tokens(make_seq_tokens(3 * 64, kBs)) == 0u);
            cap_tree.set_active_namespace(total_ns);
            CHECK(cap_tree.peek_prefix_match_tokens(make_seq_tokens(static_cast<int32_t>(total_ns * 64ull), kBs)) == kBs);

            REQUIRE(cmgr.free_seq(2u).ok());
            cap_tree.clear();
            CHECK(cap_tree.namespace_count() == 1u);
            CHECK(cmgr.check_invariants());
        }
    }
}
