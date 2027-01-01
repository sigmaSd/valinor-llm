#include <doctest.h>

#include "valinor/core/gguf.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"
#include "valinor/engine/spec/grammar_sampler.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"
#include "valinor/engine/spec/tree_builder.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::kernels;
using namespace valinor::engine::runtime;
using namespace valinor::engine::spec;

namespace {

std::vector<std::string> make_ascii_vocab(uint32_t vocab_size = 128u) {
    std::vector<std::string> v;
    v.reserve(vocab_size);
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        if (i == 0u) v.emplace_back("<|bos|>");
        else if (i == 1u) v.emplace_back("<|eos|>");
        else if (i < 97u) v.emplace_back(1, static_cast<char>(32 + (i - 2u)));
        else v.emplace_back("tok_" + std::to_string(i));
    }
    return v;
}

int32_t ascii_tok(char ch) {
    return 2 + static_cast<int32_t>(static_cast<unsigned char>(ch) - 32u);
}

bool bitmask_allows(std::span<const uint32_t> mask, int32_t tok_id) {
    const uint32_t u = static_cast<uint32_t>(tok_id);
    return ((mask[u >> 5u] >> (u & 31u)) & 1u) != 0u;
}

class StubNeuralDrafter final : public IDrafter {
public:
    std::vector<uint32_t> tap_layers         = {0u, 2u};
    bool                  evicted            = false;
    bool                  fail_observe       = false;
    bool                  fail_commit        = false;
    bool                  graphs_enabled_val = true;
    uint32_t              propose_n          = 0u;
    uint32_t              commit_n           = 0u;
    uint32_t              ingest_n           = 0u;
    uint32_t              prompt_n           = 0u;
    uint32_t              reset_n            = 0u;
    uint32_t              reset_graphs_n     = 0u;

    void reset_state() noexcept override { ++reset_n; }
    Status observe_prompt(std::span<const int32_t>) override {
        ++prompt_n;
        return fail_observe ? Status::Error(ErrorCode::InternalError, "stub observe fail") : Status::Ok();
    }
    Status ingest_taps(const HipStream&, const void* const*, uint32_t, uint32_t, const int32_t*) override {
        ++ingest_n;
        return Status::Ok();
    }
    std::span<const uint32_t> target_tap_layers() const noexcept override { return tap_layers; }
    Status propose_tree(const HipStream&, int32_t anchor, const void*, const TreeConfig& cfg, DraftTree& out) override {
        ++propose_n;
        const std::array<int32_t, 3> ch = {anchor, anchor + 1, anchor + 2};
        out = DraftTree::make_chain(ch, {}, cfg.pad_to);
        return out.finalize_and_validate();
    }
    Status commit_accepted(std::span<const int32_t>, std::span<const int32_t>) override {
        ++commit_n;
        return fail_commit ? Status::Error(ErrorCode::InternalError, "stub commit fail") : Status::Ok();
    }
    Status evict_for_prefill() override { evicted = true; return Status::Ok(); }
    Status restore_after_prefill(const HipStream&, VramArena&) override { evicted = false; return Status::Ok(); }
    bool   is_evicted() const noexcept override { return evicted; }
    uint64_t resident_vram_bytes() const noexcept override { return evicted ? 0u : 4096u; }
    void   set_graphs_enabled(bool enabled) noexcept override { graphs_enabled_val = enabled; }
    void   reset_graphs() noexcept override { ++reset_graphs_n; }
};

} // namespace

// ===========================================================================
// 1. DFS Draft Tree Builder (Zone 1)
// ===========================================================================
TEST_CASE("WP1.7 build_dfs_draft_tree: DFS Ordering, Primary Spine 0..k, Tree Masks & Padding") {
    constexpr uint32_t n_slots = 4u;
    constexpr uint32_t K       = 4u;
    std::vector<CandidateSlot> slots(n_slots);
    for (uint32_t s = 0u; s < n_slots; ++s) {
        slots[s].k = K;
        for (uint32_t i = 0u; i < K; ++i) {
            slots[s].token_ids[i]    = static_cast<int32_t>(100 + s * 10 + i);
            slots[s].unary_logits[i] = 4.0f - static_cast<float>(i) * 1.1f;
        }
    }

    // Build transition scores with strong primary spine (0->0->0->0) plus strong side branch at depth 1 (cand 1)
    std::vector<float> scores(n_slots * K * K, -5.0f);
    auto set_s = [&](uint32_t s, uint32_t a, uint32_t b, float val) {
        scores[(s * K + a) * K + b] = val;
    };
    // Slot 0 (from anchor a=0): cand 0 best (5.0), cand 1 close runner-up (4.2), cand 2 weak (0.1)
    set_s(0, 0, 0, 5.0f);
    set_s(0, 0, 1, 4.2f);
    set_s(0, 0, 2, 0.1f);
    set_s(0, 0, 3, -3.0f);
    // Slot 1: under cand 0 -> cand 0 (4.8) & cand 1 (3.6); under cand 1 -> cand 2 (4.5)
    set_s(1, 0, 0, 4.8f);
    set_s(1, 0, 1, 3.6f);
    set_s(1, 1, 2, 4.5f);
    // Slot 2 & 3 continuations
    set_s(2, 0, 0, 4.7f);
    set_s(2, 2, 3, 4.4f);
    set_s(3, 0, 0, 4.6f);

    TreeConfig cfg{};
    cfg.alpha     = 0.85f;
    cfg.min_p     = 0.05f;
    cfg.max_nodes = 15u;
    cfg.pad_to    = 16u;

    auto res = build_dfs_draft_tree(42, slots, scores, K, cfg);
    REQUIRE_MESSAGE(res.ok(), res.status().to_string());
    const auto& tree = res.value();

    CHECK(tree.n_nodes >= 6u);
    CHECK(tree.n_nodes <= 15u);
    CHECK(tree.pad_to == 16u);
    CHECK(tree.tokens[0] == 42);
    CHECK(tree.parents[0] == -1);
    CHECK(tree.depths[0] == 0u);
    CHECK(tree.tree_masks[0] == 1u);

    // Primary spine MUST occupy contiguous slots 0, 1, 2, ..., spine_len-1!
    const uint32_t spine_len = primary_spine_length(tree);
    CHECK(spine_len >= 4u);
    CHECK(tree.tokens[1] == 100);
    CHECK(tree.tokens[2] == 110);
    CHECK(tree.tokens[3] == 120);
    CHECK(tree.tokens[4] == 130);

    // Verify strict DFS parent invariant & ancestor bitmasks on every active node
    for (uint32_t i = 1u; i < tree.n_nodes; ++i) {
        CHECK(tree.parents[i] >= 0);
        CHECK(static_cast<uint32_t>(tree.parents[i]) < i);
        const uint32_t p = static_cast<uint32_t>(tree.parents[i]);
        CHECK(tree.depths[i] == tree.depths[p] + 1u);
        CHECK(tree.tree_masks[i] == (tree.tree_masks[p] | (1u << i)));
        CHECK(tree.draft_probs[i] == doctest::Approx(1.0f));
    }
    // Padded slots n_nodes..15 must be zero-masked
    for (uint32_t i = tree.n_nodes; i < 16u; ++i) {
        CHECK(tree.parents[i] == -1);
        CHECK(tree.tree_masks[i] == 0u);
        CHECK(tree.draft_probs[i] == 0.0f);
    }

    // is_primary_spine verification
    const std::array<int32_t, 4> spine_slots = {0, 1, 2, 3};
    const std::array<int32_t, 3> side_slots  = {0, 5, 6};
    CHECK(is_primary_spine(spine_slots));
    CHECK_FALSE(is_primary_spine(side_slots));
    CHECK(is_primary_spine({}));
    CHECK(primary_spine_length(DraftTree{}) == 0u);
}

TEST_CASE("WP1.7 build_dfs_draft_tree: Unary-Only, Alpha/Min-P Pruning, Dedup & Validation") {
    // Unary-only mode (empty transition_scores) + duplicate candidate token dedup + negative token skip
    std::vector<CandidateSlot> slots(3);
    slots[0].k = 4u;
    slots[0].token_ids    = {10, 10, -1, 11};
    slots[0].unary_logits = {5.0f, 4.9f, 4.8f, 4.5f};

    // Non-finite logits edge case on slot 1 -> uniform softmax fallback
    slots[1].k = 2u;
    slots[1].token_ids    = {20, 21};
    slots[1].unary_logits = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};

    // Empty slot 2 (k = 0)
    slots[2].k = 0u;

    TreeConfig cfg{};
    cfg.alpha     = 1.0f;
    cfg.min_p     = 0.0f;
    cfg.max_nodes = 8u;
    cfg.pad_to    = 16u;

    auto r1 = build_dfs_draft_tree(7, slots, {}, 0u, cfg);
    REQUIRE(r1.ok());
    CHECK(r1.value().n_nodes >= 3u);
    // Token 10 must not appear twice as direct child of root 0!
    uint32_t root_child_10_count = 0u;
    for (uint32_t i = 1u; i < r1.value().n_nodes; ++i) {
        if (r1.value().parents[i] == 0 && r1.value().tokens[i] == 10) {
            ++root_child_10_count;
        }
    }
    CHECK(root_child_10_count == 1u);

    // High min_p=0.99 prunes runner-up branches cleanly -> pure spine!
    TreeConfig strict_cfg = cfg;
    strict_cfg.min_p      = 0.99f;
    strict_cfg.max_nodes  = 4u;
    auto r2 = build_dfs_draft_tree(7, slots, {}, 0u, strict_cfg);
    REQUIRE(r2.ok());
    CHECK(r2.value().tokens[1] == 10);

    // max_nodes == 1 (root only) and empty slots
    TreeConfig single_cfg{1.0f, 0.0f, 1u, 16u};
    auto r3 = build_dfs_draft_tree(99, {}, {}, 0u, single_cfg);
    REQUIRE(r3.ok());
    CHECK(r3.value().n_nodes == 1u);
    CHECK(r3.value().tokens[0] == 99);

    // Error handling
    TreeConfig bad_cfg{0.0f, 0.0f, 15u, 16u};
    CHECK_FALSE(build_dfs_draft_tree(7, slots, {}, 0u, bad_cfg).ok());
    std::vector<float> tiny_scores(2, 0.0f);
    CHECK_FALSE(build_dfs_draft_tree(7, slots, tiny_scores, 0u, cfg).ok());
    CHECK_FALSE(build_dfs_draft_tree(7, slots, tiny_scores, 4u, cfg).ok());
}

// ===========================================================================
// 2. Always-On Zero-VRAM SuffixDrafter & CompositeDrafter (Zone 1)
// ===========================================================================
TEST_CASE("WP1.7 SuffixDrafter: Exact N-Gram Matching, Longest-Match, Rollback, Window Compact & Zero VRAM") {
    SuffixDrafterConfig bad{};
    bad.min_match_len = 0u;
    CHECK_FALSE(SuffixDrafter::create(bad).ok());
    bad = SuffixDrafterConfig{}; bad.max_match_len = 1u;
    CHECK_FALSE(SuffixDrafter::create(bad).ok());
    bad = SuffixDrafterConfig{}; bad.max_draft_len = 16u;
    CHECK_FALSE(SuffixDrafter::create(bad).ok());
    bad = SuffixDrafterConfig{}; bad.max_window_tokens = 2u;
    CHECK_FALSE(SuffixDrafter::create(bad).ok());
    bad = SuffixDrafterConfig{}; bad.max_chain_steps = 0u;
    CHECK_FALSE(SuffixDrafter::create(bad).ok());
    bad = SuffixDrafterConfig{}; bad.hash_table_bits = 2u;
    CHECK_FALSE(SuffixDrafter::create(bad).ok());
    bad = SuffixDrafterConfig{}; bad.draft_prob_base = 0.0f;
    CHECK_FALSE(SuffixDrafter::create(bad).ok());

    SuffixDrafterConfig scfg{};
    scfg.min_match_len     = 3u;
    scfg.max_match_len     = 16u;
    scfg.max_draft_len     = 8u;
    scfg.max_window_tokens = 64u;
    scfg.hash_table_bits   = 8u;

    auto dr_res = SuffixDrafter::create(scfg);
    REQUIRE(dr_res.ok());
    auto& drafter = dr_res.value();

    CHECK(drafter.resident_vram_bytes() == 0u);
    CHECK_FALSE(drafter.is_evicted());
    CHECK(drafter.target_tap_layers().empty());
    CHECK(drafter.evict_for_prefill().ok());
    HipStream dummy_stream;
    VramArena dummy_arena;
    CHECK(drafter.restore_after_prefill(dummy_stream, dummy_arena).ok());

    // Prompt containing repeated code/JSON patterns:
    // Occurrence 1 (len 3 match): [10, 20, 30] -> [99, 98]
    // Occurrence 2 (len 5 match): [5, 6, 10, 20, 30] -> [77, 78, 79, 80]
    // Current suffix ends with:   [5, 6, 10, 20, 30]
    const std::vector<int32_t> prompt = {
        1, 10, 20, 30, 99, 98,
        2, 5, 6, 10, 20, 30, 77, 78, 79, 80,
        3, 5, 6, 10, 20, 30
    };
    REQUIRE(drafter.observe_prompt(prompt).ok());
    CHECK(drafter.history_size() == prompt.size());

    TreeConfig tcfg{1.0f, 0.0f, 15u, 16u};
    DraftTree  tree{};
    REQUIRE(drafter.propose_tree(dummy_stream, 30, nullptr, tcfg, tree).ok());
    // Must prefer the 5-token match over the 3-token match -> drafts [77, 78, 79, 80, 3, 5, 6, 10]!
    CHECK(drafter.stats().last_match_len == 5u);
    CHECK(drafter.stats().last_draft_len == 8u);
    CHECK(tree.n_nodes == 9u);
    CHECK(tree.pad_to == 16u);
    CHECK(tree.tokens[0] == 30);
    CHECK(tree.tokens[1] == 77);
    CHECK(tree.tokens[2] == 78);
    CHECK(tree.tokens[3] == 79);
    CHECK(tree.tokens[4] == 80);
    for (uint32_t i = 0u; i < tree.n_nodes; ++i) {
        CHECK(tree.draft_probs[i] == doctest::Approx(1.0f));
    }

    // Virtual trailing anchor (not yet in history) also matches!
    const std::vector<int32_t> p2 = {11, 12, 13, 14, 15, 16, 99, 11, 12};
    REQUIRE(drafter.observe_prompt(p2).ok());
    REQUIRE(drafter.propose_tree_cpu(13, tcfg, tree).ok());
    CHECK(drafter.stats().last_match_len == 3u);
    CHECK(tree.tokens[1] == 14);
    CHECK(tree.tokens[2] == 15);

    // Zero-match graceful fallback (1-node root tree)
    REQUIRE(drafter.propose_tree_cpu(444, tcfg, tree).ok());
    CHECK(drafter.stats().last_match_len == 0u);
    CHECK(tree.n_nodes == 1u);
    CHECK(tree.tokens[0] == 444);

    // Commit + rollback + window compaction (> 64 tokens)
    const std::array<int32_t, 2> acc = {14, 15};
    REQUIRE(drafter.commit_accepted(acc, {}).ok());
    const uint32_t before_rb = drafter.history_size();
    drafter.rollback(2u);
    CHECK(drafter.history_size() == before_rb - 2u);
    drafter.rollback(0u);
    drafter.rollback(1000u);
    CHECK(drafter.history_size() == 0u);

    std::vector<int32_t> big_prompt(150);
    for (size_t i = 0; i < big_prompt.size(); ++i) {
        big_prompt[i] = static_cast<int32_t>(i % 17);
    }
    REQUIRE(drafter.observe_prompt(big_prompt).ok());
    CHECK(drafter.history_size() == scfg.max_window_tokens);
    // Adding one more triggers in-place compaction cleanly
    drafter.observe_token(999);
    CHECK(drafter.history_size() == (scfg.max_window_tokens / 2u) + 1u);

    // Invalid TreeConfig rejected
    CHECK_FALSE(drafter.propose_tree_cpu(1, TreeConfig{0.0f, 0.0f, 15u, 16u}, tree).ok());
}

TEST_CASE("WP1.7 CompositeDrafter: Suffix Fast-Path Override & Neural Fallback Delegation") {
    auto sdr = SuffixDrafter::create();
    REQUIRE(sdr.ok());
    StubNeuralDrafter neural;

    CompositeDrafter comp(&sdr.value(), &neural, CompositeDrafterConfig{4u, 2u});
    CHECK(comp.target_tap_layers().size() == 2u);
    CHECK(comp.resident_vram_bytes() == 4096u);

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 99, 1, 2, 3, 4};
    REQUIRE(comp.observe_prompt(prompt).ok());
    CHECK(neural.prompt_n == 1u);

    HipStream dummy_stream;
    VramArena dummy_arena;
    TreeConfig tcfg{1.0f, 0.0f, 15u, 16u};
    DraftTree  tree{};

    // Strong 4-token suffix match -> bypasses neural drafter!
    REQUIRE(comp.propose_tree(dummy_stream, 4, nullptr, tcfg, tree).ok());
    CHECK(comp.stats().suffix_proposals == 1u);
    CHECK(comp.stats().neural_proposals == 0u);
    CHECK(tree.tokens[1] == 5);
    CHECK(tree.tokens[2] == 6);

    // Unmatched token -> delegates cleanly to neural drafter!
    REQUIRE(comp.propose_tree(dummy_stream, 777, nullptr, tcfg, tree).ok());
    CHECK(comp.stats().neural_proposals == 1u);
    CHECK(neural.propose_n == 1u);
    CHECK(tree.tokens[1] == 778);

    // Lifecycle forwarding (evict/restore/ingest/commit/reset)
    CHECK(comp.ingest_taps(dummy_stream, nullptr, 0u, 0u).ok());
    CHECK(neural.ingest_n == 1u);
    const std::array<int32_t, 1> acc = {778};
    CHECK(comp.commit_accepted(acc, {}).ok());
    CHECK(neural.commit_n == 1u);
    CHECK(comp.evict_for_prefill().ok());
    CHECK(comp.is_evicted());
    CHECK(comp.resident_vram_bytes() == 0u);
    // While neural is evicted, composite falls back cleanly to suffix drafter!
    REQUIRE(comp.propose_tree(dummy_stream, 888, nullptr, tcfg, tree).ok());
    CHECK(comp.stats().suffix_proposals == 2u);
    CHECK(comp.restore_after_prefill(dummy_stream, dummy_arena).ok());
    CHECK_FALSE(comp.is_evicted());
    comp.reset_state();
    CHECK(neural.reset_n == 1u);

    // Graph hook delegation to neural drafter (and null-safe no-op when neural == nullptr)
    comp.set_graphs_enabled(false);
    CHECK_FALSE(neural.graphs_enabled_val);
    comp.set_graphs_enabled(true);
    CHECK(neural.graphs_enabled_val);
    comp.reset_graphs();
    CHECK(neural.reset_graphs_n == 1u);

    // WP 1C.4 host-FC staging hook delegation (neural non-null vs null)
    CHECK(comp.host_fc_src_ptr() == nullptr);
    CHECK(comp.host_fc_stage_dst_ptr() == nullptr);
    CHECK(comp.host_fc_bytes() == 0u);
    comp.set_fc_staged_ready(true);
    comp.set_fc_staged_ready(false);

    // Propagate neural observe_prompt & commit_accepted errors
    neural.fail_observe = true;
    CHECK_FALSE(comp.observe_prompt(prompt).ok());
    neural.fail_observe = false;
    neural.fail_commit  = true;
    CHECK_FALSE(comp.commit_accepted(acc, {}).ok());
    neural.fail_commit  = false;

    // Suffix-only composite (neural == nullptr): no-match fallback builds 1-node root tree!
    CompositeDrafter suffix_only(&sdr.value(), nullptr, CompositeDrafterConfig{4u, 2u});
    suffix_only.set_graphs_enabled(false);
    suffix_only.reset_graphs();
    CHECK(suffix_only.host_fc_src_ptr() == nullptr);
    CHECK(suffix_only.host_fc_stage_dst_ptr() == nullptr);
    CHECK(suffix_only.host_fc_bytes() == 0u);
    suffix_only.set_fc_staged_ready(true);
    CHECK(suffix_only.target_tap_layers().empty());
    CHECK(suffix_only.resident_vram_bytes() == 0u);
    CHECK_FALSE(suffix_only.is_evicted());
    CHECK(suffix_only.evict_for_prefill().ok());
    CHECK(suffix_only.restore_after_prefill(dummy_stream, dummy_arena).ok());
    REQUIRE(suffix_only.propose_tree(dummy_stream, 555, nullptr, tcfg, tree).ok());
    CHECK(tree.n_nodes == 1u);
    CHECK(tree.tokens[0] == 555);

    // Null composite rejected cleanly
    CompositeDrafter empty(nullptr, nullptr);
    CHECK_FALSE(empty.propose_tree(dummy_stream, 1, nullptr, tcfg, tree).ok());
}

// ===========================================================================
// 3. XGrammar GPU Token-Bitmask Engine (Zone 1)
// ===========================================================================
TEST_CASE("WP1.7 XGrammar: JSON Schema, Regex, EBNF, Cache Reuse, Speculative Rollback & Tree Masks") {
    const auto vocab = make_ascii_vocab(128u);
    CHECK_FALSE(GrammarCompilerCache::create({}).ok());

    auto cache_res = GrammarCompilerCache::create(vocab, GrammarVocabKind::Raw, {1}, 2);
    REQUIRE_MESSAGE(cache_res.ok(), cache_res.status().to_string());
    auto& cache = cache_res.value();
    CHECK(cache.valid());
    CHECK(cache.vocab_size() == 128u);
    CHECK(cache.bitmask_words() == 4u);

    // 3a. Real JSON Schema (required typed object + enum + array)
    const std::string schema = R"({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer"},
            "role": {"type": "string", "enum": ["dev", "ops"]},
            "tags": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["name", "count"]
    })";
    const auto spec_schema = GrammarSpec::json_schema(schema);
    auto m1_res = cache.create_matcher(spec_schema);
    REQUIRE_MESSAGE(m1_res.ok(), m1_res.status().to_string());
    CHECK(cache.cache_misses() == 1u);
    CHECK(cache.cache_hits() == 0u);

    // Second creation with same schema MUST hit GrammarCompilerCache!
    auto m2_res = cache.create_matcher(spec_schema);
    REQUIRE(m2_res.ok());
    CHECK(cache.cache_hits() == 1u);
    CHECK(cache.cached_grammars() == 1u);

    auto& matcher = m1_res.value();
    CHECK(matcher.valid());
    CHECK_FALSE(matcher.is_terminated());
    CHECK_FALSE(matcher.is_completed());
    std::vector<uint32_t> mask(matcher.bitmask_words(), 0u);

    // Initially only '{' (and optional whitespace) is allowed; digits/letters must be masked out!
    auto fm0 = matcher.fill_next_token_bitmask(mask);
    REQUIRE(fm0.ok());
    CHECK(fm0.value() == true);
    CHECK(bitmask_allows(mask, ascii_tok('{')));
    CHECK_FALSE(bitmask_allows(mask, ascii_tok('9')));
    CHECK_FALSE(bitmask_allows(mask, 1)); // EOS not allowed yet

    // Measure bitmask generation latency (< 100 us/token target from ADR-0007!)
    const std::string valid_json = R"({"name":"valinor","count":42})";
    const auto t0 = std::chrono::steady_clock::now();
    for (char ch : valid_json) {
        auto fm = matcher.fill_next_token_bitmask(mask);
        REQUIRE(fm.ok());
        const int32_t tid = ascii_tok(ch);
        REQUIRE(bitmask_allows(mask, tid));
        auto acc = matcher.accept_token(tid);
        REQUIRE(acc.ok());
        REQUIRE(acc.value() == true);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_tok =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(valid_json.size());
    INFO("XGrammar bitmask latency = " << us_per_tok << " us/token");
    CHECK(us_per_tok < 250.0); // Generous CI headroom (typically < 15 us/tok!)

    CHECK(matcher.is_completed());
    CHECK(matcher.accepted_depth() == valid_json.size());

    // Speculative rollback test: roll back last 3 chars ("42}"), verify state matches, accept "7}" + EOS!
    REQUIRE(matcher.rollback(3u).ok());
    CHECK_FALSE(matcher.is_completed());
    CHECK(matcher.accepted_depth() == valid_json.size() - 3u);
    for (char ch : std::string("7}")) {
        auto acc = matcher.accept_token(ascii_tok(ch));
        REQUIRE(acc.ok());
        CHECK(acc.value() == true);
    }
    CHECK(matcher.is_completed());
    auto eos_acc = matcher.accept_token(1);
    REQUIRE(eos_acc.ok());
    CHECK(eos_acc.value() == true);
    CHECK(matcher.is_terminated());

    // Speculative DFS DraftTree bitmask traversal (leaves matcher state completely unchanged!)
    matcher.reset();
    CHECK(matcher.accepted_depth() == 0u);
    REQUIRE(matcher.accept_token(ascii_tok('{')).value() == true);
    // Branching DFS tree: root='{'(already accepted), child 1='"'(valid), child 2='n'(valid under '"'), child 3='9'(invalid!)
    DraftTree tree{};
    tree.n_nodes = 4u;
    tree.pad_to  = 16u;
    tree.tokens  = {ascii_tok('{'), ascii_tok('"'), ascii_tok('n'), ascii_tok('9')};
    tree.parents = {-1, 0, 1, 0};
    tree.draft_probs = {1.0f, 0.8f, 0.7f, 0.1f};
    REQUIRE(tree.finalize_and_validate().ok());

    std::vector<uint32_t> tree_masks(tree.pad_to * matcher.bitmask_words(), 0u);
    REQUIRE(matcher.fill_draft_tree_bitmasks(tree, tree_masks).ok());
    CHECK(matcher.accepted_depth() == 1u); // Unchanged after DFS traversal!
    const uint32_t bw = matcher.bitmask_words();
    // Node 0 (after '{'): '"' allowed, '9' disallowed
    CHECK(bitmask_allows(std::span<const uint32_t>(tree_masks.data() + 0u * bw, bw), ascii_tok('"')));
    CHECK_FALSE(bitmask_allows(std::span<const uint32_t>(tree_masks.data() + 0u * bw, bw), ascii_tok('9')));
    // Node 1 (after '{"'): 'n' allowed (property "name")
    CHECK(bitmask_allows(std::span<const uint32_t>(tree_masks.data() + 1u * bw, bw), ascii_tok('n')));
    // Node 2 (after '{"n'): 'a' allowed
    CHECK(bitmask_allows(std::span<const uint32_t>(tree_masks.data() + 2u * bw, bw), ascii_tok('a')));

    // 3b. Builtin JSON, Regex, and EBNF grammars
    auto m_json = cache.create_matcher(GrammarSpec::json_builtin());
    REQUIRE(m_json.ok());
    CHECK(m_json.value().accept_token(ascii_tok('[')).value() == true);

    auto m_re = cache.create_matcher(GrammarSpec::regex(R"(ok-[0-9]+)"));
    REQUIRE_MESSAGE(m_re.ok(), m_re.status().to_string());
    for (char ch : std::string("ok-123")) {
        CHECK(m_re.value().accept_token(ascii_tok(ch)).value() == true);
    }
    CHECK(m_re.value().is_completed());
    CHECK(m_re.value().accept_token(ascii_tok('x')).value() == false);

    auto m_ebnf = cache.create_matcher(GrammarSpec::ebnf(R"(root ::= "yes" | "no")"));
    REQUIRE_MESSAGE(m_ebnf.ok(), m_ebnf.status().to_string());
    CHECK(m_ebnf.value().accept_token(ascii_tok('y')).value() == true);
    CHECK(m_ebnf.value().accept_token(ascii_tok('e')).value() == true);
    CHECK(m_ebnf.value().accept_token(ascii_tok('s')).value() == true);
    CHECK(m_ebnf.value().is_completed());

    // 3c. Invalid schemas, invalid regex, invalid EBNF, rollback OOB, buffer too small
    CHECK_FALSE(cache.create_matcher(GrammarSpec::json_schema("")).ok());
    CHECK_FALSE(cache.create_matcher(GrammarSpec::json_schema("{not valid json")).ok());
    CHECK_FALSE(cache.create_matcher(GrammarSpec::regex("")).ok());
    CHECK_FALSE(cache.create_matcher(GrammarSpec::regex("[unclosed")).ok());
    CHECK_FALSE(cache.create_matcher(GrammarSpec::ebnf("")).ok());
    CHECK_FALSE(cache.create_matcher(GrammarSpec::ebnf("root ::= @@@invalid")).ok());
    CHECK_FALSE(matcher.rollback(99u).ok());
    CHECK_FALSE(matcher.accept_token(-1).ok());
    CHECK_FALSE(matcher.accept_token(9999).ok());
    std::vector<uint32_t> tiny_mask(1u, 0u);
    CHECK_FALSE(matcher.fill_next_token_bitmask(tiny_mask).ok());
    CHECK_FALSE(matcher.fill_draft_tree_bitmasks(tree, tiny_mask).ok());

    cache.clear_cache();
    CHECK(cache.cached_grammars() == 0u);
}

// ===========================================================================
// 4. CpuFallbackSampler: DRY, XTC, logit_bias, logprobs & Philox Determinism
// ===========================================================================
TEST_CASE("WP1.7 CpuFallbackSampler: Routing Guard, DRY, XTC, logit_bias, logprobs & Philox Parity") {
    // Verify fast-path vs CPU-fallback routing guard (ADR-0006, ADR-0009)
    ExtendedSamplingConfig std_cfg{};
    std_cfg.base.temperature       = 0.8f;
    std_cfg.base.top_k             = 40;
    std_cfg.base.top_p             = 0.9f;
    std_cfg.base.min_p             = 0.05f;
    std_cfg.base.repeat_penalty    = 1.1f;
    std_cfg.base.presence_penalty  = 0.2f;
    std_cfg.base.frequency_penalty = 0.1f;
    CHECK_FALSE(std_cfg.requires_cpu_fallback()); // Standard stays 100% on GPU!

    // Empty logits error
    CHECK_FALSE(CpuFallbackSampler::sample({}, std_cfg).ok());

    std::vector<float> logits = {1.0f, 3.0f, 2.5f, 2.4f, 0.5f, -1.0f};

    // 4a. logit_bias + logprobs
    {
        ExtendedSamplingConfig cfg{};
        cfg.base.temperature = 0.0f;
        cfg.logit_bias[4]    = 10.0f; // Boosts token 4 from 0.5 -> 10.5 (clear argmax!)
        cfg.top_logprobs     = 3u;
        CHECK(cfg.requires_cpu_fallback());

        auto r = CpuFallbackSampler::sample(logits, cfg);
        REQUIRE(r.ok());
        CHECK(r.value().token_id == 4);
        REQUIRE(r.value().top_logprobs.size() == 3u);
        CHECK(r.value().top_logprobs[0].token_id == 4);
        CHECK(r.value().top_logprobs[0].logprob == doctest::Approx(r.value().chosen_logprob).epsilon(1e-6));
        CHECK(r.value().top_logprobs[0].logprob > r.value().top_logprobs[1].logprob);
        CHECK(r.value().top_logprobs[1].logprob > r.value().top_logprobs[2].logprob);
    }

    // 4b. DRY (Don't Repeat Yourself) n-gram sequence penalty + sequence breaker
    {
        // History has [10->2->1], and ends with [10->2]; token 1 would repeat the 2-gram [10,2]->1!
        const std::vector<int32_t> hist = {5, 3, 2, 1, 0, 3, 2};
        ExtendedSamplingConfig cfg{};
        cfg.base.temperature   = 0.0f;
        cfg.dry_multiplier     = 2.0f;
        cfg.dry_base           = 1.75f;
        cfg.dry_allowed_length = 2u;
        CHECK(cfg.requires_cpu_fallback());

        auto r = CpuFallbackSampler::sample(logits, cfg, hist);
        REQUIRE(r.ok());
        // Token 1 (logit 3.0) penalized by 2.0 * 1.75^0 = 2.0 -> 1.0, so token 2 (2.5) wins!
        CHECK(r.value().token_id == 2);

        // With token 3 as sequence breaker, match length drops to 1 (< allowed_length=2) -> token 1 still wins!
        cfg.dry_sequence_breakers = {3};
        auto r_brk = CpuFallbackSampler::sample(logits, cfg, hist);
        REQUIRE(r_brk.ok());
        CHECK(r_brk.value().token_id == 1);
    }

    // 4c. XTC (Exclude Top Choices) excludes the top candidate when probability == 1.0
    {
        // Tokens 1, 2, 3 have nearly equal high probs (> 0.25 each >= xtc_threshold=0.15)
        std::vector<float> xtc_logits = {-5.0f, 3.0f, 2.95f, 2.90f, -5.0f, -5.0f};
        ExtendedSamplingConfig cfg{};
        cfg.base.temperature = 1.0f;
        cfg.base.rng_seed    = 12345u;
        cfg.base.rng_counter = 1u;
        cfg.xtc_probability  = 1.0f; // Always trigger XTC
        cfg.xtc_threshold    = 0.15f;
        CHECK(cfg.requires_cpu_fallback());

        // Tokens 1 and 2 must be excluded; token 3 (lowest prob above threshold) must survive and win!
        for (uint64_t ctr = 0u; ctr < 20u; ++ctr) {
            cfg.base.rng_counter = ctr;
            auto r = CpuFallbackSampler::sample(xtc_logits, cfg);
            REQUIRE(r.ok());
            CHECK(r.value().token_id != 1);
            CHECK(r.value().token_id != 2);
        }
    }

    // 4d. Penalties + Grammar bitmask + Deterministic Philox seeded sampling
    {
        std::vector<uint32_t> mask = {0b001001u}; // Only tokens 0 and 3 allowed
        ExtendedSamplingConfig cfg{};
        cfg.base.temperature       = 0.7f;
        cfg.base.top_k             = 4;
        cfg.base.top_p             = 0.95f;
        cfg.base.min_p             = 0.01f;
        cfg.base.repeat_penalty    = 1.2f;
        cfg.base.presence_penalty  = 0.1f;
        cfg.base.frequency_penalty = 0.05f;
        cfg.base.rng_seed          = 999u;
        cfg.base.rng_counter       = 7u;
        cfg.top_logprobs           = 2u;
        const std::vector<int32_t> hist = {3, 3, 1};

        auto r1 = CpuFallbackSampler::sample(logits, cfg, hist, mask);
        auto r2 = CpuFallbackSampler::sample(logits, cfg, hist, mask);
        REQUIRE(r1.ok());
        REQUIRE(r2.ok());
        CHECK(r1.value().token_id == r2.value().token_id);
        CHECK((r1.value().token_id == 0 || r1.value().token_id == 3));

        // Degenerate all-zero mask preserves logits without NaN
        std::vector<uint32_t> zero_mask = {0u};
        auto r_zero = CpuFallbackSampler::sample(logits, cfg, hist, zero_mask);
        REQUIRE(r_zero.ok());
    }
}

// ===========================================================================
// 5. DFlash2 Zone 1 Spec Validation & CPU Reference Math
// ===========================================================================
TEST_CASE("WP1.7 DFlash2 Zone 1: Spec Validation, DynConv CPU Ref & Selector Score CPU Ref") {
    DFlash2Spec sp{};
    CHECK_FALSE(sp.validate().ok());
    sp.n_layers         = 2u;
    sp.hidden_size      = 64u;
    sp.ffn_size         = 128u;
    sp.n_head_q         = 4u;
    sp.n_head_kv        = 2u;
    sp.head_dim         = 32u;
    sp.block_size       = 16u;
    sp.conv_group_size  = 16u;
    sp.selector_rank    = 16u;
    sp.selector_top_k   = 8u;
    sp.target_layers    = {0u, 2u};
    sp.has_selector     = true;
    CHECK(sp.validate().ok());
    CHECK(sp.n_conv_groups() == 4u);
    CHECK(sp.swa_ring_blocks() == 131u);

    // Invalid spec checks
    DFlash2Spec bad = sp; bad.block_size = 1u; CHECK_FALSE(bad.validate().ok());
    bad = sp; bad.target_layers.clear(); CHECK_FALSE(bad.validate().ok());
    bad = sp; bad.head_dim = 17u; CHECK_FALSE(bad.validate().ok());
    bad = sp; bad.conv_group_size = 3u; CHECK_FALSE(bad.validate().ok());
    bad = sp; bad.selector_top_k = 0u; CHECK_FALSE(bad.validate().ok());
    bad = sp; bad.selector_rank = 0u; CHECK_FALSE(bad.validate().ok());

    // DynConv CPU Reference: verify causal boundary at t=0 (x_{-1} = 0) and exact 2-tap mixing at t=1
    constexpr uint32_t B = 3u, H = 32u, G = 16u, NG = H / G;
    std::vector<float> s0(B * H, 1.0f), s1(B * H, 2.0f);
    std::vector<float> base(4u * H, 0.0f);
    std::vector<float> delta(B * 4u * NG, 0.0f);
    for (uint32_t c = 0u; c < H; ++c) {
        base[0u * H + c] = 0.5f;  // s0 tap0
        base[1u * H + c] = 0.25f; // s0 tap1
        base[2u * H + c] = 1.0f;  // s1 tap0
        base[3u * H + c] = -0.5f; // s1 tap1
    }
    delta[0u * 4u * NG + 0u] = 0.1f; // t=0, s0 tap0 group 0
    auto conv_r = dflash2_dyn_conv_cpu_ref(s0, s1, base, delta, B, H, G, 2u);
    REQUIRE(conv_r.ok());
    // t=0, c=0 (g=0): (0.5+0.1)*1.0 + 0.25*0 + 1.0*2.0 + (-0.5)*0 = 2.6
    CHECK(conv_r.value()[0] == doctest::Approx(2.6f).epsilon(1e-6));
    // t=1, c=0 (g=0): 0.5*1.0 + 0.25*1.0 + 1.0*2.0 + (-0.5)*2.0 = 1.75
    CHECK(conv_r.value()[H] == doctest::Approx(1.75f).epsilon(1e-6));

    // Single-stream modes 0 and 1
    auto conv_s0 = dflash2_dyn_conv_cpu_ref(s0, {}, base, delta, B, H, G, 0u);
    REQUIRE(conv_s0.ok());
    CHECK(conv_s0.value()[0] == doctest::Approx(0.6f).epsilon(1e-6));
    auto conv_s1 = dflash2_dyn_conv_cpu_ref({}, s1, base, delta, B, H, G, 1u);
    REQUIRE(conv_s1.ok());
    CHECK(conv_s1.value()[H] == doctest::Approx(1.0f).epsilon(1e-6));
    CHECK_FALSE(dflash2_dyn_conv_cpu_ref(s0, s1, base, delta, 0u, H, G, 2u).ok());

    // Selector score CPU Reference (BF16 & F16)
    constexpr uint32_t n_slots = 2u, K = 2u, R = 4u, V = 8u;
    std::vector<VTopKRow> unary(n_slots);
    unary[0].k = 2u; unary[0].ids[0] = 2; unary[0].logits[0] = 1.5f; unary[0].ids[1] = 3; unary[0].logits[1] = 0.5f;
    unary[1].k = 2u; unary[1].ids[0] = 4; unary[1].logits[0] = 2.0f; unary[1].ids[1] = 5; unary[1].logits[1] = 1.0f;
    std::vector<float> proj(n_slots * R, 1.0f);
    std::vector<uint16_t> pred_bf16(V * R, f32_to_bf16(0.5f));
    std::vector<uint16_t> succ_bf16(V * R, f32_to_bf16(0.5f));
    auto sc_r = dflash2_selector_score_cpu_ref(unary, proj, pred_bf16, succ_bf16, 1, K, R, V, true);
    REQUIRE(sc_r.ok());
    // d=0, a=0, b=0: unary(1.5) + sum_{r=0..3}(0.5 * 1.0 * 0.5) = 1.5 + 1.0 = 2.5
    CHECK(sc_r.value()[0] == doctest::Approx(2.5f).epsilon(1e-5));
    // d=0, a=1, b=0: invalid predecessor at slot 0 -> -inf
    CHECK(std::isinf(sc_r.value()[K]));
    // d=1, a=0, b=0: unary(2.0) + 1.0 = 3.0
    CHECK(sc_r.value()[1u * K * K + 0u] == doctest::Approx(3.0f).epsilon(1e-5));
    CHECK_FALSE(dflash2_selector_score_cpu_ref({}, proj, pred_bf16, succ_bf16, 1, K, R, V, false).ok());
}

// ===========================================================================
// 6. Comprehensive Zone 1 Edge Cases (TreeBuilder, Suffix/Composite, XGrammar, CpuFallbackSampler)
// ===========================================================================
TEST_CASE("WP1.7 Zone 1 Edge Cases: TreeBuilder Tie-Breaks, Suffix Limits, XGrammar Uninit/Non-32 & Sampler Corners") {
    // --- 6a. TreeBuilder edge cases & tie-breakers ---
    {
        // All-linear chain -> primary_spine_length == n_nodes
        DraftTree lin = DraftTree::make_chain({{10, 20, 30}}, {{1.0f, 0.9f, 0.8f}}, 16u);
        REQUIRE(lin.finalize_and_validate().ok());
        CHECK(primary_spine_length(lin) == 3u);

        // max_nodes == 1 -> root-only tree
        std::vector<CandidateSlot> one_slot(1u);
        one_slot[0].k = 2u;
        one_slot[0].token_ids = {11, 12};
        one_slot[0].unary_logits = {2.0f, -std::numeric_limits<float>::infinity()};
        auto r1 = build_dfs_draft_tree(7, one_slot, {}, 0u, TreeConfig{0.8f, 0.0f, 1u, 16u});
        REQUIRE(r1.ok());
        CHECK(r1.value().n_nodes == 1u);

        // Mixed finite & -inf scores in compute_softmax_probs (skips p <= 0.0f)
        auto r_inf = build_dfs_draft_tree(7, one_slot, {}, 0u, TreeConfig{0.8f, 0.0f, 4u, 16u});
        REQUIRE(r_inf.ok());
        CHECK(r_inf.value().n_nodes == 2u);
        CHECK(r_inf.value().tokens[1] == 11);

        // transition_stride_k > kMaxSelectorTopK -> error
        std::vector<float> dummy_tr(4u, 0.0f);
        CHECK_FALSE(build_dfs_draft_tree(7, one_slot, dummy_tr, kMaxSelectorTopK + 1u, TreeConfig{}).ok());

        // transition_stride_k < k -> safely falls back to unary logits when transition_scores is empty
        // Equal-priority tie-break in edge_better (cond_prob tie-break & depth tie-break) + child sort priority/token tie-break
        std::vector<CandidateSlot> tie_slots(2u);
        // Slot 0: two equal logits (prob=0.5, 0.5 -> equal cond_prob AND priority -> token_id tie-break!)
        tie_slots[0].k = 2u;
        tie_slots[0].token_ids = {50, 40};
        tie_slots[0].unary_logits = {1.0f, 1.0f};
        // Slot 1: single token with prob=1.0 -> with alpha=1.0, depth-2 child has priority 0.5*1.0*1.0 == 0.5 (same priority as depth-1 sibling, higher cond_prob 1.0 > 0.5!)
        tie_slots[1].k = 1u;
        tie_slots[1].token_ids = {60};
        tie_slots[1].unary_logits = {2.0f};
        auto r_tie = build_dfs_draft_tree(1, tie_slots, {}, 0u, TreeConfig{1.0f, 0.0f, 4u, 16u});
        REQUIRE(r_tie.ok());
        CHECK(r_tie.value().n_nodes == 4u);
        // Depth-1 equal-prob children sorted by lowest token_id first: 40 before 50!
        CHECK(r_tie.value().tokens[1] == 40);

        // Depth tie-break: equal priority AND equal cond_prob across depths (alpha=1.0, slot0 prob=1.0, slot1 prob=0.5, slot2 prob=1.0 -> depth 1 vs depth 2)
        std::vector<CandidateSlot> depth_tie(2u);
        depth_tie[0].k = 2u;
        depth_tie[0].token_ids = {10, 20};
        depth_tie[0].unary_logits = {0.0f, 0.0f}; // probs 0.5, 0.5
        depth_tie[1].k = 2u;
        depth_tie[1].token_ids = {30, 40};
        depth_tie[1].unary_logits = {0.0f, 0.0f}; // probs 0.5, 0.5 -> priority 0.25 at depth 2
        // With alpha = 2.0: depth-1 edge has priority = 1.0 * 2.0 * 0.5 = 1.0; depth-2 edge has priority = 1.0 * 2.0 * 0.5 = 1.0, SAME priority AND SAME cond_prob=0.5, DIFFERENT depth (1 < 2)!
        auto r_dtie = build_dfs_draft_tree(1, depth_tie, {}, 0u, TreeConfig{2.0f, 0.0f, 5u, 16u});
        REQUIRE(r_dtie.ok());
        CHECK(r_dtie.value().n_nodes == 5u);
    }

    // --- 6b. SuffixDrafter & CompositeDrafter thorough branch coverage ---
    {
        SuffixDrafterConfig bad{};
        bad = {}; bad.min_match_len = 17u; CHECK_FALSE(SuffixDrafter::create(bad).ok());
        bad = {}; bad.max_match_len = 300u; CHECK_FALSE(SuffixDrafter::create(bad).ok());
        bad = {}; bad.max_draft_len = 0u; CHECK_FALSE(SuffixDrafter::create(bad).ok());
        bad = {}; bad.max_draft_len = 16u; CHECK_FALSE(SuffixDrafter::create(bad).ok());
        bad = {}; bad.hash_table_bits = 21u; CHECK_FALSE(SuffixDrafter::create(bad).ok());
        bad = {}; bad.draft_prob_base = std::numeric_limits<float>::quiet_NaN(); CHECK_FALSE(SuffixDrafter::create(bad).ok());
        bad = {}; bad.draft_prob_base = 1.5f; CHECK_FALSE(SuffixDrafter::create(bad).ok());

        SuffixDrafterConfig scfg{};
        scfg.min_match_len   = 2u;
        scfg.max_match_len   = 3u;
        scfg.max_draft_len   = 4u;
        scfg.max_chain_steps = 1u;
        auto sdr_r = SuffixDrafter::create(scfg);
        REQUIRE(sdr_r.ok());
        auto& sdr = sdr_r.value();

        // Rollback edge cases: 0 and empty history
        sdr.rollback(0u);
        sdr.rollback(5u);
        CHECK(sdr.stats().history_len == 0u);

        // Query when history is empty / too short and when max_nodes == 1
        DraftTree dt{};
        REQUIRE(sdr.propose_tree_cpu(99, TreeConfig{1.0f, 0.0f, 8u, 16u}, dt).ok());
        CHECK(dt.n_nodes == 1u);
        sdr.observe_token(10);
        REQUIRE(sdr.propose_tree_cpu(10, TreeConfig{1.0f, 0.0f, 1u, 16u}, dt).ok());
        CHECK(dt.n_nodes == 1u);

        // Hit exact max_match_len == 3 break & max_chain_steps == 1 stop!
        const std::vector<int32_t> prompt = {1, 2, 3, 44, 55, 9, 1, 2, 3, 66, 77, 8, 1, 2, 3};
        REQUIRE(sdr.observe_prompt(prompt).ok());
        REQUIRE(sdr.propose_tree_cpu(3, TreeConfig{1.0f, 0.0f, 8u, 16u}, dt).ok());
        CHECK(dt.n_nodes == 5u);
        CHECK(dt.tokens[1] == 66); // Most recent match hit max_match_len=3 immediately!
        CHECK(sdr.stats().last_match_len == 3u);

        // CompositeDrafter with suffix-only (neural == nullptr)
        runtime::HipStream dummy_stream{};
        runtime::VramArena dummy_arena{};
        CompositeDrafter comp_suf_only(&sdr, nullptr, CompositeDrafterConfig{2u, 1u});
        CHECK(comp_suf_only.target_tap_layers().empty());
        CHECK(comp_suf_only.resident_vram_bytes() == 0u);
        CHECK_FALSE(comp_suf_only.is_evicted());
        CHECK(comp_suf_only.evict_for_prefill().ok());
        CHECK(comp_suf_only.restore_after_prefill(dummy_stream, dummy_arena).ok());
        CHECK(comp_suf_only.ingest_taps(dummy_stream, nullptr, 0u, 0u, nullptr).ok());
        CHECK(comp_suf_only.observe_prompt(prompt).ok());
        DraftTree cdt{};
        CHECK(comp_suf_only.propose_tree(dummy_stream, 3, nullptr, TreeConfig{1.0f, 0.0f, 8u, 16u}, cdt).ok());
        CHECK(comp_suf_only.stats().suffix_proposals == 1u);
        // Invalid TreeConfig propagates error through CompositeDrafter!
        CHECK_FALSE(comp_suf_only.propose_tree(dummy_stream, 3, nullptr, TreeConfig{0.0f, 0.0f, 8u, 16u}, cdt).ok());
        const std::array<int32_t, 1> acc_t{66};
        const std::array<int32_t, 1> acc_s{0};
        CHECK(comp_suf_only.commit_accepted(acc_t, acc_s).ok());
        comp_suf_only.reset_state();
        CHECK(sdr.stats().history_len == 0u);

        // CompositeDrafter with neural-only (suffix == nullptr) & neural-evicted fallback
        struct StubNeural final : IDrafter {
            bool evicted_flag = false;
            std::vector<uint32_t> taps{1u};
            std::span<const uint32_t> target_tap_layers() const noexcept override { return taps; }
            Status propose_tree(const runtime::HipStream&, int32_t anchor, const void*, const TreeConfig& cfg, DraftTree& out) override {
                out = DraftTree::make_chain({{anchor, 88}}, {{1.0f, 0.9f}}, cfg.pad_to);
                return out.finalize_and_validate();
            }
            Status commit_accepted(std::span<const int32_t>, std::span<const int32_t>) override { return Status::Ok(); }
            Status evict_for_prefill() override { evicted_flag = true; return Status::Ok(); }
            Status restore_after_prefill(const runtime::HipStream&, runtime::VramArena&) override { evicted_flag = false; return Status::Ok(); }
            bool is_evicted() const noexcept override { return evicted_flag; }
            uint64_t resident_vram_bytes() const noexcept override { return evicted_flag ? 0u : 4096u; }
        } stub_neural;

        CompositeDrafter comp_neural_only(nullptr, &stub_neural);
        CHECK(comp_neural_only.observe_prompt(prompt).ok());
        CHECK(comp_neural_only.propose_tree(dummy_stream, 3, nullptr, TreeConfig{1.0f, 0.0f, 8u, 16u}, cdt).ok());
        CHECK(cdt.tokens[1] == 88);
        CHECK(comp_neural_only.stats().neural_proposals == 1u);
        CHECK(comp_neural_only.commit_accepted(acc_t, acc_s).ok());
        comp_neural_only.reset_state();

        // Neural evicted -> CompositeDrafter falls back cleanly to SuffixDrafter even on weak/no suffix match!
        REQUIRE(stub_neural.evict_for_prefill().ok());
        CompositeDrafter comp_evicted(&sdr, &stub_neural, CompositeDrafterConfig{10u, 10u});
        CHECK(comp_evicted.is_evicted());
        CHECK(comp_evicted.propose_tree(dummy_stream, 3, nullptr, TreeConfig{1.0f, 0.0f, 8u, 16u}, cdt).ok());
        CHECK(comp_evicted.stats().suffix_proposals == 1u);
        CHECK(comp_evicted.stats().neural_proposals == 0u);
    }

    // --- 6c. XGrammar GrammarCompilerCache & GrammarMatcher edge cases ---
    {
        // Uninitialized cache & matcher accessors + error guards
        GrammarCompilerCache uninit_cache;
        CHECK_FALSE(uninit_cache.valid());
        CHECK(uninit_cache.vocab_size() == 0u);
        CHECK(uninit_cache.bitmask_words() == 0u);
        CHECK(uninit_cache.cache_hits() == 0u);
        CHECK(uninit_cache.cache_misses() == 0u);
        CHECK(uninit_cache.cached_grammars() == 0u);
        uninit_cache.clear_cache();
        CHECK_FALSE(uninit_cache.create_matcher(GrammarSpec::json_builtin()).ok());

        GrammarMatcher uninit_m;
        CHECK_FALSE(uninit_m.valid());
        CHECK_FALSE(uninit_m.is_terminated());
        CHECK_FALSE(uninit_m.is_completed());
        CHECK(uninit_m.vocab_size() == 0u);
        CHECK(uninit_m.bitmask_words() == 0u);
        CHECK(uninit_m.accepted_depth() == 0u);
        uninit_m.reset();
        CHECK_FALSE(uninit_m.accept_token(0).ok());
        CHECK_FALSE(uninit_m.rollback(1u).ok());
        std::vector<uint32_t> tmp_w(4u, 0u);
        CHECK_FALSE(uninit_m.fill_next_token_bitmask(tmp_w).ok());
        runtime::HipPinnedBuffer uninit_pin;
        CHECK_FALSE(uninit_m.fill_next_token_bitmask_pinned(uninit_pin).ok());
        DraftTree dummy_dt = DraftTree::make_chain({{1}}, {{1.0f}}, 16u);
        CHECK_FALSE(uninit_m.fill_draft_tree_bitmasks(dummy_dt, tmp_w).ok());

        // Non-multiple-of-32 vocab (100 tokens => rem=4), ByteFallback + ByteLevel + max_threads=0 + empty stops + move-assign!
        auto vocab100 = make_ascii_vocab();
        vocab100.resize(100u);
        auto c_bf = GrammarCompilerCache::create(vocab100, GrammarVocabKind::ByteFallback, {}, 0);
        REQUIRE(c_bf.ok());
        auto c_bl = GrammarCompilerCache::create(vocab100, GrammarVocabKind::ByteLevel, {1}, 1);
        REQUIRE(c_bl.ok());
        GrammarCompilerCache moved_cache;
        moved_cache = std::move(c_bl.value());
        CHECK(moved_cache.valid());
        CHECK(moved_cache.vocab_size() == 100u);
        CHECK(moved_cache.bitmask_words() == 4u);

        // JSON schema non-object array -> rejected; boolean "true" schema + any_whitespace=false, strict=false -> accepted
        CHECK_FALSE(moved_cache.create_matcher(GrammarSpec::json_schema("[1,2,3]")).ok());
        auto m_bool = moved_cache.create_matcher(GrammarSpec::json_schema("true", false, false));
        REQUIRE(m_bool.ok());

        // Move-assign GrammarMatcher + rollback(0) + fill_next_token_bitmask_pinned invalid buffer + terminated behavior
        GrammarMatcher m_assigned;
        auto m_re = moved_cache.create_matcher(GrammarSpec::regex("a"), true);
        REQUIRE(m_re.ok());
        m_assigned = std::move(m_re.value());
        CHECK(m_assigned.vocab_size() == 100u);
        CHECK(m_assigned.rollback(0u).ok());
        CHECK_FALSE(m_assigned.fill_next_token_bitmask_pinned(uninit_pin).ok());

        // Non-32 trailing bits masked cleanly (bits >= 100 must be 0!)
        std::vector<uint32_t> mask100(4u, 0xFFFFFFFFu);
        auto fm1 = m_assigned.fill_next_token_bitmask(mask100);
        REQUIRE(fm1.ok());
        CHECK((mask100[3] & ~((1u << 4u) - 1u)) == 0u);

        // Terminate matcher (accept 'a'), then test accept_token + fill_next_token_bitmask + fill_draft_tree_bitmasks on terminated!
        REQUIRE(m_assigned.accept_token(ascii_tok('a')).value() == true);
        CHECK(m_assigned.is_terminated());
        CHECK(m_assigned.accept_token(ascii_tok('a')).value() == false);
        auto fm_term = m_assigned.fill_next_token_bitmask(mask100);
        REQUIRE(fm_term.ok());
        CHECK_FALSE(fm_term.value()); // terminated => no mask needed, all valid vocab bits set, trailing bits zeroed!
        CHECK((mask100[3] & 0xFu) == 0xFu);
        CHECK((mask100[3] & ~0xFu) == 0u);

        // fill_draft_tree_bitmasks: invalid tree error, out-of-range child token skipped, terminated node early return
        DraftTree bad_tree{};
        bad_tree.n_nodes = 0u;
        bad_tree.pad_to  = 16u;
        std::vector<uint32_t> tmasks(16u * 4u, 0u);
        CHECK_FALSE(m_assigned.fill_draft_tree_bitmasks(bad_tree, tmasks).ok());
        // Valid tree on terminated matcher
        DraftTree ok_tree = DraftTree::make_chain({{ascii_tok('a'), 999, -1}}, {{1.0f, 0.5f, 0.5f}}, 16u);
        REQUIRE(m_assigned.fill_draft_tree_bitmasks(ok_tree, tmasks).ok());
        // Reset matcher and run tree with out-of-range child (-1, 999) + terminating child ('a')!
        m_assigned.reset();
        DraftTree branch_tree{};
        branch_tree.n_nodes = 4u;
        branch_tree.pad_to  = 16u;
        branch_tree.tokens  = {0, -1, 999, ascii_tok('a')};
        branch_tree.parents = {-1, 0, 0, 0};
        branch_tree.draft_probs = {1.0f, 0.3f, 0.3f, 0.4f};
        REQUIRE(m_assigned.fill_draft_tree_bitmasks(branch_tree, tmasks).ok());
        CHECK(m_assigned.accepted_depth() == 0u);

        // Unconstrained regex ".*" exercises !needs_mask fast-path in fill_next_token_bitmask
        auto m_any = moved_cache.create_matcher(GrammarSpec::regex(".*"));
        REQUIRE(m_any.ok());
        auto fm_any = m_any.value().fill_next_token_bitmask(mask100);
        REQUIRE(fm_any.ok());
    }

    // --- 6d. CpuFallbackSampler edge cases ---
    {
        std::vector<float> logits = {1.0f, -2.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
        ExtendedSamplingConfig cfg{};
        // grammar_bitmask too small -> error
        CHECK_FALSE(CpuFallbackSampler::sample(std::vector<float>(40, 0.0f), cfg, {}, std::vector<uint32_t>{1u}).ok());

        // Out-of-range & NaN logit_bias, bias on masked -inf token, negative logit w/ repeat_penalty, OOB history token
        cfg.base.temperature       = 0.0f;
        cfg.base.repeat_penalty    = 1.5f;
        cfg.base.presence_penalty  = 0.2f;
        cfg.base.frequency_penalty = 0.1f;
        cfg.logit_bias[-1]         = 5.0f;
        cfg.logit_bias[99]         = 5.0f;
        cfg.logit_bias[0]          = std::numeric_limits<float>::quiet_NaN();
        cfg.logit_bias[2]          = 5.0f; // token 2 is NaN -> -inf after sanitize
        const std::vector<int32_t> hist = {-5, 99, 1, 3, 2};
        auto r = CpuFallbackSampler::sample(logits, cfg, hist);
        REQUIRE(r.ok());

        // Penalties configured but empty history -> cleanly skipped
        CHECK(CpuFallbackSampler::sample(logits, cfg, {}).ok());

        // Presence penalty alone (repeat_penalty == 1.0f)
        ExtendedSamplingConfig pres_cfg{};
        pres_cfg.base.temperature      = 0.0f;
        pres_cfg.base.presence_penalty = 0.5f;
        CHECK(CpuFallbackSampler::sample(logits, pres_cfg, hist).ok());

        // Frequency penalty alone (repeat_penalty == 1.0f, presence == 0.0f)
        ExtendedSamplingConfig freq_cfg{};
        freq_cfg.base.temperature       = 0.0f;
        freq_cfg.base.frequency_penalty = 0.5f;
        CHECK(CpuFallbackSampler::sample(logits, freq_cfg, hist).ok());

        // DRY edge cases: dry_base<=1, short history, dry_penalty_last_n>0, breaker at last_tok, negative/OOB/masked next_tok
        ExtendedSamplingConfig dry_cfg{};
        dry_cfg.base.temperature      = 0.0f;
        dry_cfg.dry_multiplier        = 1.5f;
        dry_cfg.dry_base              = 1.0f; // dry_base <= 1.0 -> skip
        CHECK(CpuFallbackSampler::sample(logits, dry_cfg, std::vector<int32_t>{1, 2, 1}).ok());
        dry_cfg.dry_base              = 1.75f;
        CHECK(CpuFallbackSampler::sample(logits, dry_cfg, std::vector<int32_t>{1}).ok()); // history < 2 -> skip
        dry_cfg.dry_allowed_length    = 1u;
        dry_cfg.dry_penalty_last_n    = 4u; // bounded tail window
        dry_cfg.dry_sequence_breakers = {0};
        // Case 1: last_tok is a breaker (0) -> early skip
        CHECK(CpuFallbackSampler::sample(logits, dry_cfg, std::vector<int32_t>{1, 2, 0}).ok());
        // Case 2: next_tok is negative (-1), breaker (0), OOB (99), and masked token (2)
        dry_cfg.dry_penalty_last_n = 0u;
        CHECK(CpuFallbackSampler::sample(logits, dry_cfg, std::vector<int32_t>{1, -1, 1, 0, 1, 99, 1, 2, 1}).ok());
        dry_cfg.dry_penalty_last_n = 4u;
        CHECK(CpuFallbackSampler::sample(logits, dry_cfg, std::vector<int32_t>{3, 1, 3, 1, 3}).ok());

        // All -inf logits (both greedy AND stochastic sum_w <= 0.0 path!)
        std::vector<float> all_ninf(4u, -std::numeric_limits<float>::infinity());
        ExtendedSamplingConfig g_ninf{};
        g_ninf.base.temperature = 0.0f;
        g_ninf.top_logprobs     = 2u;
        auto rn1 = CpuFallbackSampler::sample(all_ninf, g_ninf);
        REQUIRE(rn1.ok());
        CHECK(std::isinf(rn1.value().chosen_logprob));

        g_ninf.base.temperature = 1.0f;
        auto rn2 = CpuFallbackSampler::sample(all_ninf, g_ninf);
        REQUIRE(rn2.ok());
        CHECK(std::isinf(rn2.value().chosen_logprob));

        // Stochastic truncation & XTC boundary corners: top_k>=vocab, top_k==1 (kept==1), top_p<=0, xtc_threshold out of (0,0.5], all tokens above xtc_threshold
        std::vector<float> uniform_l = {2.0f, 2.0f, 2.0f, 2.0f};
        ExtendedSamplingConfig sc{};
        sc.base.temperature = 1.0f;
        sc.base.top_k       = 10;    // >= vocab_size
        sc.base.top_p       = 0.0f;  // top_p <= 0
        sc.xtc_probability  = 1.0f;
        sc.xtc_threshold    = 0.0f;  // <= 0 -> XTC disabled
        CHECK(CpuFallbackSampler::sample(uniform_l, sc).ok());

        sc.xtc_threshold = 0.6f; // > 0.5 -> XTC disabled
        CHECK(CpuFallbackSampler::sample(uniform_l, sc).ok());

        sc.base.top_k    = 1;    // kept == 1 -> min_p/top_p/XTC kept>1 checks false
        sc.base.min_p    = 0.1f;
        sc.base.top_p    = 0.9f;
        sc.xtc_threshold = 0.1f;
        auto rk1 = CpuFallbackSampler::sample(uniform_l, sc);
        REQUIRE(rk1.ok());
        CHECK(rk1.value().token_id == 0);

        // All kept tokens >= xtc_threshold (above_count == kept!)
        sc.base.top_k    = 0;
        sc.base.min_p    = 0.0f;
        sc.base.top_p    = 0.9999f;
        sc.xtc_threshold = 0.2f; // every token has prob=0.25 >= 0.2!
        auto r_all_xtc = CpuFallbackSampler::sample(uniform_l, sc);
        REQUIRE(r_all_xtc.ok());
        CHECK(r_all_xtc.value().token_id == 3);

        // XTC no-op branches: u_xtc >= prob (xtc_prob tiny) AND above_count < 2 (dominant single token)
        std::vector<float> dominant = {10.0f, -5.0f, -5.0f, -5.0f};
        ExtendedSamplingConfig xtc_noop{};
        xtc_noop.base.temperature = 1.0f;
        xtc_noop.xtc_probability  = 1.0f;
        xtc_noop.xtc_threshold    = 0.25f;
        auto rx1 = CpuFallbackSampler::sample(dominant, xtc_noop);
        REQUIRE(rx1.ok());
        CHECK(rx1.value().token_id == 0);
        xtc_noop.xtc_probability = 1e-9f; // u_xtc >= xtc_probability
        auto rx2 = CpuFallbackSampler::sample(uniform_l, xtc_noop);
        REQUIRE(rx2.ok());

        // Candidate with prob == 0.0f (masked -inf token surviving into active_k)
        std::vector<float> sparse_l = {2.0f, -std::numeric_limits<float>::infinity(), 1.0f, -std::numeric_limits<float>::infinity()};
        ExtendedSamplingConfig sparse_cfg{};
        sparse_cfg.base.temperature = 1.0f;
        sparse_cfg.base.top_p       = 1.0f;
        sparse_cfg.base.min_p       = 0.0f;
        auto rs = CpuFallbackSampler::sample(sparse_l, sparse_cfg);
        REQUIRE(rs.ok());
        CHECK((rs.value().token_id == 0 || rs.value().token_id == 2));

        // Round 1 F2: typical_p + repeat_last_n windowing in CpuFallbackSampler
        {
            const std::vector<float> logits = {4.0f, 2.1f, 1.4f, 0.3f, -5.0f};
            ExtendedSamplingConfig ecfg{};
            ecfg.base.temperature = 1.0f;
            ecfg.base.typical_p   = 0.5f;
            ecfg.base.rng_seed    = 42ull;
            ecfg.base.rng_counter = 7ull;
            auto cres = CpuFallbackSampler::sample(logits, ecfg);
            REQUIRE(cres.ok());
            CHECK(cres.value().token_id == 0);

            ExtendedSamplingConfig rcfg{};
            rcfg.base.temperature    = 0.0f;
            rcfg.base.repeat_penalty = 5.0f;
            rcfg.base.repeat_last_n  = 2;
            const std::vector<int32_t> h4 = {0, 0, 3, 4};
            auto c_out_win = CpuFallbackSampler::sample(logits, rcfg, h4);
            REQUIRE(c_out_win.ok());
            CHECK(c_out_win.value().token_id == 0);

            rcfg.base.repeat_last_n = 4;
            auto c_in_win = CpuFallbackSampler::sample(logits, rcfg, h4);
            REQUIRE(c_in_win.ok());
            CHECK(c_in_win.value().token_id == 1);

            rcfg.base.repeat_last_n = 0;
            auto c_dis_win = CpuFallbackSampler::sample(logits, rcfg, h4);
            REQUIRE(c_dis_win.ok());
            CHECK(c_dis_win.value().token_id == 0);
        }
    }
}

TEST_CASE("WP 2.2B load_draft_vocab_file: Valid Binary Table & Corrupt/Bounds Rejections") {
    const auto dir = std::filesystem::temp_directory_path() / "valinor_test_draft_vocab_wp22b";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    RealFileSystem io;
    // 1. Valid int32 binary vocab table
    {
        const auto p = dir / "valid_vocab.bin";
        const std::vector<int32_t> ids = {0, 5, 42, 511};
        std::vector<uint8_t> raw(ids.size() * sizeof(int32_t));
        std::memcpy(raw.data(), ids.data(), raw.size());
        REQUIRE(io.write_all(p, raw).ok());

        auto r = load_draft_vocab_file(p, &io);
        REQUIRE(r.ok());
        CHECK(r.value() == ids);

        auto r_def = load_draft_vocab_file(p);
        REQUIRE(r_def.ok());
        CHECK(r_def.value() == ids);
    }

    // 2. Missing file, empty file, misaligned size, negative token ID
    {
        CHECK_FALSE(load_draft_vocab_file(dir / "missing.bin", &io).ok());

        const auto p_empty = dir / "empty.bin";
        const std::vector<uint8_t> empty_bytes;
        REQUIRE(io.write_all(p_empty, empty_bytes).ok());
        CHECK_FALSE(load_draft_vocab_file(p_empty, &io).ok());

        const auto p_align = dir / "misaligned.bin";
        const std::vector<uint8_t> bad_bytes = {1u, 2u, 3u, 4u, 5u};
        REQUIRE(io.write_all(p_align, bad_bytes).ok());
        CHECK_FALSE(load_draft_vocab_file(p_align, &io).ok());

        const auto p_neg = dir / "neg.bin";
        const std::vector<int32_t> neg_ids = {1, -3, 7};
        std::vector<uint8_t> raw(neg_ids.size() * sizeof(int32_t));
        std::memcpy(raw.data(), neg_ids.data(), raw.size());
        REQUIRE(io.write_all(p_neg, raw).ok());
        CHECK_FALSE(load_draft_vocab_file(p_neg, &io).ok());
    }

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("DraftTree::prune_excluded_tokens prunes EOG nodes & subtrees cleanly") {
    using valinor::engine::DraftTree;

    // 1. Empty excluded list or root-only tree is a no-op
    {
        const std::array<int32_t, 3> ch = {10, 20, 30};
        DraftTree t = DraftTree::make_chain(ch);
        t.prune_excluded_tokens({});
        CHECK(t.n_nodes == 3u);

        const std::array<int32_t, 1> single = {99};
        DraftTree t1 = DraftTree::make_chain(single);
        const std::array<int32_t, 1> ex = {99};
        t1.prune_excluded_tokens(ex);
        CHECK(t1.n_nodes == 1u);
        CHECK(t1.tokens[0] == 99);
    }

    // 2. Non-matching excluded list leaves tree intact
    {
        const std::array<int32_t, 4> ch = {10, 20, 30, 40};
        DraftTree t = DraftTree::make_chain(ch);
        const std::array<int32_t, 2> ex = {2, 151645};
        t.prune_excluded_tokens(ex);
        CHECK(t.n_nodes == 4u);
        CHECK(t.tokens[3] == 40);
    }

    // 3. Branching DFS tree: prune mid-chain EOG + descendants while remapping surviving sibling subtree
    //    0(root=10) -> 1(20) -> 2(EOG=2) -> 3(30)
    //               -> 4(40) -> 5(50)
    {
        DraftTree t{};
        t.n_nodes = 6u;
        t.pad_to  = 8u;
        t.tokens      = {10, 20, 2, 30, 40, 50};
        t.parents     = {-1, 0,  1,  2,  0,  4};
        t.draft_probs = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        REQUIRE(t.finalize_and_validate().ok());

        const std::array<int32_t, 1> ex = {2};
        t.prune_excluded_tokens(ex);
        CHECK(t.n_nodes == 4u);
        CHECK(t.tokens[0] == 10);
        CHECK(t.tokens[1] == 20);
        CHECK(t.tokens[2] == 40);
        CHECK(t.tokens[3] == 50);
        CHECK(t.parents[0] == -1);
        CHECK(t.parents[1] == 0);
        CHECK(t.parents[2] == 0);
        CHECK(t.parents[3] == 2);
        CHECK(t.depths[3] == 2u);
        CHECK(t.tree_masks[3] == ((1u << 0u) | (1u << 2u) | (1u << 3u)));
        CHECK(t.finalize_and_validate().ok());
    }

    // 4. Root child is EOG -> collapses cleanly to root-only (n_nodes == 1)
    {
        const std::array<int32_t, 3> ch = {10, 2, 30};
        DraftTree t = DraftTree::make_chain(ch);
        const std::array<int32_t, 1> ex = {2};
        t.prune_excluded_tokens(ex);
        CHECK(t.n_nodes == 1u);
        CHECK(t.tokens[0] == 10);
        CHECK(t.finalize_and_validate().ok());
    }
}

