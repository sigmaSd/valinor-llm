#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "toy_gguf_gen.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/hooks/lora_hook.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kv/kv_snapshot.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/models/nemotron_h_moe.hpp"
#include "valinor/engine/parity.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::hooks;
using KernelsKvDtype = valinor::engine::kernels::KvDtype;
using namespace valinor::engine::kv;
using namespace valinor::engine::models;
using namespace valinor::engine::runtime;
using namespace valinor::engine::spec;
using namespace valinor::test_e2e;

namespace {

int pick_gpu_device(GpuArch& out_arch) {
    auto devs = query_hip_device_info();
    REQUIRE_MESSAGE(devs.ok(), devs.status().to_string());
    auto chosen = select_preferred_hip_device(devs.value());
    REQUIRE_MESSAGE(chosen.ok(), chosen.status().to_string());
    for (const auto& d : devs.value()) {
        if (d.device_id == chosen.value()) {
            out_arch = d.arch;
            break;
        }
    }
    return chosen.value();
}

std::filesystem::path c3_temp_dir() {
    auto dir = std::filesystem::temp_directory_path() / "valinor_e2e_cascade3_wp22b";
    std::filesystem::create_directories(dir);
    return dir;
}

struct GreedyRun {
    std::vector<int32_t> tokens;
    std::vector<float>   first_logits;
    std::vector<float>   last_logits;
    RunnerTelemetry      telemetry;
};

GreedyRun run_greedy(
    IModelRunner& runner,
    uint32_t seq_id,
    std::span<const int32_t> prompt,
    uint32_t n_generate,
    bool use_prefix_cache = false,
    bool capture_logits = true) {
    GreedyRun out{};
    SamplingConfig greedy{};
    greedy.temperature = 0.0f;

    ForwardRequest pre{};
    pre.seq_id           = seq_id;
    pre.tokens           = prompt;
    pre.sampling         = greedy;
    pre.use_prefix_cache = use_prefix_cache;
    auto pre_r = runner.prefill(pre);
    REQUIRE_MESSAGE(pre_r.ok(), pre_r.status().to_string());

    if (capture_logits) {
        auto lg0 = runner.get_last_logits_f32();
        REQUIRE_MESSAGE(lg0.ok(), lg0.status().to_string());
        out.first_logits = std::move(lg0.value());
        out.last_logits  = out.first_logits;
    }

    if (n_generate > 0u) {
        int32_t tok = pre_r.value().next_token;
        out.tokens.push_back(tok);
        for (uint32_t s = 1u; s < n_generate; ++s) {
            ForwardRequest dec{};
            dec.seq_id           = seq_id;
            dec.tokens           = std::span<const int32_t>(&tok, 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = use_prefix_cache;
            auto dr = runner.decode_step(dec);
            REQUIRE_MESSAGE(dr.ok(), dr.status().to_string());
            tok = dr.value().next_token;
            out.tokens.push_back(tok);
        }
        if (capture_logits) {
            auto lgn = runner.get_last_logits_f32();
            REQUIRE_MESSAGE(lgn.ok(), lgn.status().to_string());
            out.last_logits = std::move(lgn.value());
        }
    }
    out.telemetry = runner.telemetry();
    return out;
}

} // namespace

// ===========================================================================
// 1. 1x GPU (All-VRAM, Mixed-Quant & Pinned-Host MoE Overflow) vs FP64 CPU Ref
// ===========================================================================
TEST_CASE("WP 2.2B Toy Cascade-3 1x GPU: FP64 CPU Parity, Mixed Quants, Pinned-Host MoE Overflow & Zero HotLoop Violations") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = c3_temp_dir();
    const std::vector<int32_t> prompt = {2, 9, 21, 47, 111, 203, 305, 64};

    for (bool mixed : {false, true}) {
        CAPTURE(mixed);
        ToyCascade3Config tcfg{};
        tcfg.mixed_quants = mixed;
        tcfg.seed         = mixed ? 0xCA5C0002ULL : 0xCA5C0001ULL;

        const auto gguf_path = dir / (mixed ? "toy_c3_mixed.gguf" : "toy_c3_q8.gguf");
        REQUIRE_MESSAGE(write_toy_cascade3_gguf(gguf_path, tcfg).ok(), "failed writing toy cascade3 gguf");

        const uint64_t fsz = std::filesystem::file_size(gguf_path);
        CHECK(fsz > 100'000ULL);
        CHECK(fsz < 4'000'000ULL);

        std::vector<float> ref_logits0;
        auto ref_toks = nemotron_h_moe_cpu_reference_greedy(gguf_path, prompt, 12u, &ref_logits0);
        REQUIRE_MESSAGE(ref_toks.ok(), ref_toks.status().to_string());

        // Create through ModelRegistry::global() to verify "nemotron_h_moe" registration!
        auto r_res = ModelRegistry::global().create_for_gguf(gguf_path);
        REQUIRE_MESSAGE(r_res.ok(), r_res.status().to_string());
        auto runner = std::move(r_res.value());

        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.kv_k_dtype          = KernelsKvDtype::F16;
        lcfg.kv_v_dtype          = KernelsKvDtype::F16;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        // On mixed run, cap VRAM MoE budget to force ~50% GPU-mapped pinned host expert overflow!
        if (mixed) {
            lcfg.moe_vram_expert_budget_bytes = 256ULL * 1024ULL;
        }
        REQUIRE_MESSAGE(runner->load(lcfg).ok(), "NemotronHMoeRunner::load failed");

        if (mixed) {
            const auto tel0 = runner->telemetry();
            CHECK(tel0.moe_vram_experts > 0u);
            CHECK(tel0.moe_host_experts > 0u);
        }

        HotLoopGuard::reset_violation_count();
        auto gpu = run_greedy(*runner, 0u, prompt, 12u);

        ParitySample ref_s{"c3-cpu-ref", prompt, ref_toks.value(), ref_logits0};
        ParitySample gpu_s{"c3-gpu", prompt, gpu.tokens, gpu.first_logits};
        auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.9999, true});
        REQUIRE_MESSAGE(cmp.ok(), cmp.status().to_string());
        INFO(cmp.value().summary);
        CHECK(cmp.value().passed);
        CHECK(gpu.tokens == ref_toks.value());
        CHECK(gpu.telemetry.graph_captures >= 1u);
        CHECK(gpu.telemetry.graph_hits >= 10u);
        CHECK(gpu.telemetry.hot_loop_violations == 0u);
    }
}

// ===========================================================================
// 2. HIP Graph ON vs --no-graphs Bit-Exact & --tp-same-gpu 2 Parity
// ===========================================================================
TEST_CASE("WP 2.2B Toy Cascade-3: Graph ON vs --no-graphs Bit-Exact & --tp-same-gpu 2 Parity") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = c3_temp_dir() / "toy_c3_tp_graph.gguf";
    ToyCascade3Config tcfg{};
    tcfg.mixed_quants = true;
    tcfg.seed         = 0xCA5C0003ULL;
    REQUIRE(write_toy_cascade3_gguf(gguf_path, tcfg).ok());

    const std::vector<int32_t> prompt = {3, 14, 27, 88, 120, 44};

    // 1x GPU with HIP Graphs ON
    auto r_graph = make_nemotron_h_moe_runner();
    EngineLoadConfig lcfg_1x{};
    lcfg_1x.model_path          = gguf_path;
    lcfg_1x.world               = WorldConfig::single_gpu(dev, arch);
    lcfg_1x.max_ctx             = 256u;
    lcfg_1x.kv_k_dtype          = KernelsKvDtype::F16;
    lcfg_1x.kv_v_dtype          = KernelsKvDtype::F16;
    lcfg_1x.enable_graphs       = true;
    lcfg_1x.capture_full_logits = true;
    REQUIRE(r_graph->load(lcfg_1x).ok());
    auto g_on = run_greedy(*r_graph, 0u, prompt, 10u);

    // Same runner with --no-graphs (bit-exact!)
    r_graph->set_graphs_enabled(false);
    r_graph->clear_kv();
    auto g_off = run_greedy(*r_graph, 0u, prompt, 10u);

    CHECK(g_on.telemetry.graph_captures >= 1u);
    CHECK(g_on.telemetry.graph_hits >= 8u);
    CHECK(g_on.tokens == g_off.tokens);
    REQUIRE(g_on.last_logits.size() == g_off.last_logits.size());
    CHECK(std::memcmp(g_on.last_logits.data(), g_off.last_logits.data(), g_on.last_logits.size() * sizeof(float)) == 0);

    // --tp-same-gpu 2 (virtual 2-rank TP with Mamba-2 head/group sharding & 64-aligned MoE sharding!)
    auto r_tp2 = make_nemotron_h_moe_runner();
    EngineLoadConfig lcfg_tp2 = lcfg_1x;
    lcfg_tp2.world = WorldConfig::same_gpu_virtual_world(dev, 2u, arch);
    REQUIRE_MESSAGE(r_tp2->load(lcfg_tp2).ok(), "NemotronHMoeRunner TP=2 load failed");

    HotLoopGuard::reset_violation_count();
    auto tp_run = run_greedy(*r_tp2, 0u, prompt, 10u);

    ParitySample s1{"c3-1x", prompt, g_on.tokens, g_on.first_logits};
    ParitySample s2{"c3-tp2", prompt, tp_run.tokens, tp_run.first_logits};
    auto cmp = compare_parity(s1, s2, ParityThresholds{0.05f, 0.9999, true});
    REQUIRE_MESSAGE(cmp.ok(), cmp.status().to_string());
    INFO(cmp.value().summary);
    CHECK(cmp.value().passed);
    CHECK(tp_run.tokens == g_on.tokens);
    CHECK(tp_run.telemetry.hot_loop_violations == 0u);
}

// ===========================================================================
// 3. Causal DFlash2 Speculative Verify (Linear + Branching DFS Tree) & K-Tail Rollback
// ===========================================================================
TEST_CASE("WP 2.2B Toy Cascade-3: Causal DFlash2 (Q4_0 Codebooks + Draft Vocab) Verify, DFS Tree & Mamba-2 K-Tail Rollback") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = c3_temp_dir();

    const auto model_path = dir / "toy_c3_spec_model.gguf";
    const auto draft_path = dir / "toy_c3_dflash_causal_q4.gguf";
    const auto vocab_path = dir / "toy_c3_draft_vocab.bin";

    ToyCascade3Config mcfg{};
    mcfg.mixed_quants = false;
    mcfg.seed         = 0xCA5C0004ULL;
    REQUIRE(write_toy_cascade3_gguf(model_path, mcfg).ok());

    ToyDFlash2Config dcfg{};
    dcfg.n_layers           = 2u;
    dcfg.hidden_size        = mcfg.hidden_size;
    dcfg.ffn_size           = 512u;
    dcfg.n_head_q           = 4u;
    dcfg.n_head_kv          = 2u;
    dcfg.head_dim           = 64u;
    dcfg.vocab_size         = mcfg.vocab_size;
    dcfg.block_size         = 8u;
    dcfg.conv_kernel_size   = 2u;
    dcfg.conv_group_size    = 16u;
    dcfg.selector_rank      = 32u;
    dcfg.selector_top_k     = 8u;
    dcfg.target_layers      = {0u, 1u, 2u};
    dcfg.mask_token_id      = 18u;
    dcfg.causal             = true;
    dcfg.use_q4_0_codebooks = true;
    REQUIRE(write_toy_dflash2_gguf(draft_path, dcfg).ok());

    // Write a 256-entry --spec-draft-vocab binary table covering tokens 0..255
    {
        std::vector<int32_t> dvocab(256u);
        for (uint32_t i = 0u; i < 256u; ++i) dvocab[i] = static_cast<int32_t>(i);
        std::vector<uint8_t> raw(dvocab.size() * sizeof(int32_t));
        std::memcpy(raw.data(), dvocab.data(), raw.size());
        RealFileSystem io;
        REQUIRE(io.write_all(vocab_path, raw).ok());
    }

    const std::vector<int32_t> prompt = {5, 17, 33, 49, 65, 81, 97, 113};

    // Baseline greedy tokens without drafter
    auto runner = make_nemotron_h_moe_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = model_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.kv_k_dtype          = KernelsKvDtype::F16;
    lcfg.kv_v_dtype          = KernelsKvDtype::F16;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    auto dyn_r = DFlash2Drafter::estimate_required_dynamic_pool_bytes(draft_path, 1u, false, false, 512u);
    REQUIRE_MESSAGE(dyn_r.ok(), dyn_r.status().to_string());
    lcfg.dynamic_pool_bytes  = dyn_r.value();
    lcfg.tap_layers          = dcfg.target_layers;
    REQUIRE(runner->load(lcfg).ok());

    const auto base_run = run_greedy(*runner, 0u, prompt, 14u);
    REQUIRE(base_run.tokens.size() == 14u);

    // 3A. Explicit DFS branching tree verify where primary spine diverges at depth 1
    //     and side branch matches ground truth -> verifies exact Mamba-2 K-tail rollback & compaction!
    {
        runner->clear_kv();
        SamplingConfig greedy{};
        greedy.temperature = 0.0f;

        ForwardRequest pre{};
        pre.seq_id   = 0u;
        pre.tokens   = prompt;
        pre.sampling = greedy;
        auto pr = runner->prefill(pre);
        REQUIRE(pr.ok());
        CHECK(pr.value().next_token == base_run.tokens[0]);

        // Construct a 5-node branching DFS tree rooted at base_run.tokens[0]:
        //   node 0: base[0] (parent -1)
        //   node 1: WRONG   (parent 0, spine depth 1)
        //   node 2: WRONG   (parent 1, spine depth 2)
        //   node 3: base[1] (parent 0, side branch depth 1!)
        //   node 4: base[2] (parent 3, side branch depth 2!)
        const int32_t wrong1 = (base_run.tokens[1] + 7) % static_cast<int32_t>(mcfg.vocab_size);
        const int32_t wrong2 = (base_run.tokens[2] + 11) % static_cast<int32_t>(mcfg.vocab_size);
        DraftTree tree{};
        tree.n_nodes    = 5u;
        tree.pad_to     = 8u;
        tree.tokens[0]  = base_run.tokens[0]; tree.parents[0] = -1; tree.depths[0] = 0u;
        tree.tokens[1]  = wrong1;             tree.parents[1] = 0;  tree.depths[1] = 1u;
        tree.tokens[2]  = wrong2;             tree.parents[2] = 1;  tree.depths[2] = 2u;
        tree.tokens[3]  = base_run.tokens[1]; tree.parents[3] = 0;  tree.depths[3] = 1u;
        tree.tokens[4]  = base_run.tokens[2]; tree.parents[4] = 3;  tree.depths[4] = 2u;
        REQUIRE(tree.finalize_and_validate().ok());

        auto vr = runner->verify_tree(0u, tree, greedy, /*capture_taps=*/false);
        REQUIRE_MESSAGE(vr.ok(), vr.status().to_string());
        REQUIRE(vr.value().accepted_count == 3u); // base[1], base[2], bonus base[3]!
        CHECK(vr.value().accepted_tokens[0] == base_run.tokens[1]);
        CHECK(vr.value().accepted_tokens[1] == base_run.tokens[2]);
        CHECK(vr.value().accepted_tokens[2] == base_run.tokens[3]);
        CHECK(runner->telemetry().spec_side_branch_accepts >= 1u);

        // Continue normal 1-token decode after side-branch K-tail commit -> MUST match base_run[4..13] EXACTLY!
        int32_t tok = vr.value().next_token;
        for (uint32_t idx = 4u; idx < base_run.tokens.size(); ++idx) {
            ForwardRequest dec{};
            dec.seq_id   = 0u;
            dec.tokens   = std::span<const int32_t>(&tok, 1u);
            dec.sampling = greedy;
            auto dr = runner->decode_step(dec);
            REQUIRE(dr.ok());
            tok = dr.value().next_token;
            CHECK(tok == base_run.tokens[idx]);
        }
    }

    // 3B. Full live causal DFlash2 drafter (Q4_0 codebooks + --spec-draft-vocab) via generate_simple()!
    {
        auto dv_r = load_draft_vocab_file(vocab_path);
        REQUIRE(dv_r.ok());

        DFlash2LoadConfig dlcfg{};
        dlcfg.draft_path            = draft_path;
        dlcfg.device_id             = dev;
        dlcfg.vram_arena            = runner->rank_arena_ptr(0u);
        dlcfg.shared_token_embd     = runner->shared_token_embd_tensor();
        dlcfg.shared_lm_head        = runner->shared_lm_head_tensor();
        dlcfg.enable_graphs         = true;
        dlcfg.draft_to_target_vocab = dv_r.value();

        auto drafter = std::make_unique<DFlash2Drafter>();
        auto dl_st   = drafter->load(dlcfg);
        REQUIRE_MESSAGE(dl_st.ok(), dl_st.to_string());
        CHECK(drafter->spec().causal);

        TreeConfig tcfg_spec{};
        tcfg_spec.max_nodes = 7u;
        tcfg_spec.pad_to    = 8u;
        runner->set_drafter(drafter.get());
        runner->set_tree_config(tcfg_spec);
        runner->clear_kv();

        IModelRunner::SimpleGenerateOptions gopts{};
        gopts.seq_id                 = 0u;
        gopts.prompt_tokens          = prompt;
        gopts.max_tokens             = 14u;
        gopts.sampling.temperature   = 0.0f;
        gopts.use_prefix_cache       = false;

        HotLoopGuard::reset_violation_count();
        auto spec_res = runner->generate_simple(gopts);
        REQUIRE_MESSAGE(spec_res.ok(), spec_res.status().to_string());
        CHECK(spec_res.value().tokens == base_run.tokens);
        CHECK(runner->telemetry().spec_steps > 0u);
        CHECK(runner->telemetry().spec_drafted_tokens > 0u);
        CHECK(runner->telemetry().hot_loop_violations == 0u);

        // Also check --no-graphs with causal DFlash2 matches exact greedy tokens!
        runner->set_graphs_enabled(false);
        drafter->set_graphs_enabled(false);
        runner->clear_kv();
        auto spec_ng = runner->generate_simple(gopts);
        REQUIRE_MESSAGE(spec_ng.ok(), spec_ng.status().to_string());
        CHECK(spec_ng.value().tokens == base_run.tokens);

        runner->set_drafter(nullptr);
    }
}

// ===========================================================================
// 4. Batched Decode B=4 == Independent Single-Slot Decode
// ===========================================================================
TEST_CASE("WP 2.2B Toy Cascade-3: Batched Decode B=4 Matches Independent Single-Slot Decode") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = c3_temp_dir() / "toy_c3_batch.gguf";
    ToyCascade3Config tcfg{};
    tcfg.seed = 0xCA5C0005ULL;
    REQUIRE(write_toy_cascade3_gguf(gguf_path, tcfg).ok());

    auto runner = make_nemotron_h_moe_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.max_parallel_slots  = 4u;
    lcfg.kv_k_dtype          = KernelsKvDtype::F16;
    lcfg.kv_v_dtype          = KernelsKvDtype::F16;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = false;
    REQUIRE(runner->load(lcfg).ok());

    const std::array<std::vector<int32_t>, 4> prompts = {{
        {2, 10, 20, 30, 40},
        {5, 15, 25, 35, 45, 55},
        {7, 17, 27, 37},
        {9, 19, 29, 39, 49, 59, 69},
    }};
    constexpr uint32_t kGen = 8u;

    // Independent single-slot baselines
    std::array<std::vector<int32_t>, 4> ref_seqs;
    for (uint32_t b = 0u; b < 4u; ++b) {
        runner->clear_kv();
        ref_seqs[b] = run_greedy(*runner, b, prompts[b], kGen, false, false).tokens;
    }

    // Now prefill all 4 slots simultaneously, then run batched decode_batch(B=4)!
    runner->clear_kv();
    SamplingConfig greedy{};
    greedy.temperature = 0.0f;

    std::array<std::vector<int32_t>, 4> bat_seqs;
    std::array<int32_t, 4> cur_toks{};
    for (uint32_t b = 0u; b < 4u; ++b) {
        ForwardRequest pre{};
        pre.seq_id   = b;
        pre.tokens   = prompts[b];
        pre.sampling = greedy;
        auto pr = runner->prefill(pre);
        REQUIRE(pr.ok());
        cur_toks[b] = pr.value().next_token;
        bat_seqs[b].push_back(cur_toks[b]);
    }

    HotLoopGuard::reset_violation_count();
    for (uint32_t step = 1u; step < kGen; ++step) {
        std::array<BatchDecodeItem, 4> items{};
        for (uint32_t b = 0u; b < 4u; ++b) {
            items[b].seq_id   = b;
            items[b].token_id = cur_toks[b];
            items[b].sampling = greedy;
        }
        BatchDecodeRequest breq{};
        breq.items = items;
        auto br = runner->decode_batch(breq);
        REQUIRE_MESSAGE(br.ok(), br.status().to_string());
        REQUIRE(br.value().next_tokens.size() == 4u);
        for (uint32_t b = 0u; b < 4u; ++b) {
            cur_toks[b] = br.value().next_tokens[b];
            bat_seqs[b].push_back(cur_toks[b]);
        }
    }

    for (uint32_t b = 0u; b < 4u; ++b) {
        CAPTURE(b);
        CHECK(bat_seqs[b] == ref_seqs[b]);
    }
    CHECK(runner->telemetry().hot_loop_violations == 0u);
}

// ===========================================================================
// 5. --cache-disk .valkv (VALREC01 + Attention KV) Export -> Clear -> Import Restart
// ===========================================================================
TEST_CASE("WP 2.2B Toy Cascade-3: .valkv Hybrid Recurrent + KV Snapshot Export/Import Restart Parity") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = c3_temp_dir();
    const auto gguf_path = dir / "toy_c3_valkv.gguf";
    const auto snap_path = dir / "toy_c3_prefix.valkv";
    ToyCascade3Config tcfg{};
    tcfg.seed = 0xCA5C0006ULL;
    REQUIRE(write_toy_cascade3_gguf(gguf_path, tcfg).ok());

    auto runner = make_nemotron_h_moe_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.kv_k_dtype          = KernelsKvDtype::F16;
    lcfg.kv_v_dtype          = KernelsKvDtype::F16;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());

    // 32-token shared prefix (2 full 16-token blocks) + 6-token continuation prompt
    std::vector<int32_t> full_prompt(38u);
    for (size_t i = 0u; i < full_prompt.size(); ++i) {
        full_prompt[i] = static_cast<int32_t>(2u + (i * 11u) % 400u);
    }
    const std::vector<int32_t> prefix32(full_prompt.begin(), full_prompt.begin() + 32);

    // Baseline monolithic run on full 38-token prompt
    const auto base = run_greedy(*runner, 0u, full_prompt, 8u, /*use_prefix_cache=*/false);

    // Prefill prefix32 -> export hybrid .valkv (Attention KV + VALREC01 recurrent state!) -> serialize to disk
    runner->clear_kv();
    {
        ForwardRequest pre{};
        pre.seq_id           = 0u;
        pre.tokens           = prefix32;
        pre.use_prefix_cache = true;
        REQUIRE(runner->prefill(pre).ok());
    }
    auto exp_r = runner->export_prefix_kv_with_swa_floor(0u, prefix32, 0u);
    REQUIRE_MESSAGE(exp_r.ok(), exp_r.status().to_string());
    const auto& snap = exp_r.value();
    CHECK(snap.rank_recurrent_payloads.size() == 1u);
    CHECK_FALSE(snap.rank_recurrent_payloads[0].empty());

    auto ser_r = serialize_valkv(snap, /*pinned=*/true, 1770002222LL);
    REQUIRE(ser_r.ok());
    RealFileSystem io;
    REQUIRE(io.write_all(snap_path, ser_r.value()).ok());

    // Clear ALL state (simulating server restart!), read .valkv from disk, import, and run full_prompt!
    runner->clear_kv();
    const auto fp = runner->kv_cache_fingerprint();
    auto read_r = read_valkv_file(snap_path, &fp);
    REQUIRE_MESSAGE(read_r.ok(), read_r.status().to_string());
    REQUIRE_MESSAGE(runner->import_prefix_kv(read_r.value(), /*pin=*/true).ok(), "import_prefix_kv failed");

    SamplingConfig greedy{};
    greedy.temperature = 0.0f;
    ForwardRequest cont{};
    cont.seq_id           = 0u;
    cont.tokens           = full_prompt;
    cont.sampling         = greedy;
    cont.use_prefix_cache = true;
    auto pr2 = runner->prefill(cont);
    REQUIRE_MESSAGE(pr2.ok(), pr2.status().to_string());
    CHECK(pr2.value().prefix_matched_tokens == 32u);
    CHECK(pr2.value().prefilled_tokens == 6u);

    std::vector<int32_t> rest_toks = {pr2.value().next_token};
    int32_t tok = pr2.value().next_token;
    for (uint32_t s = 1u; s < 8u; ++s) {
        ForwardRequest dec{};
        dec.seq_id   = 0u;
        dec.tokens   = std::span<const int32_t>(&tok, 1u);
        dec.sampling = greedy;
        auto dr = runner->decode_step(dec);
        REQUIRE(dr.ok());
        tok = dr.value().next_token;
        rest_toks.push_back(tok);
    }
    CHECK(rest_toks == base.tokens);
}

// ===========================================================================
// 6. Active LoraHook on Cascade-3 Projections (SsmIn/SsmOut/MoeUp/MoeDown/AttnQ/AttnO)
// ===========================================================================
TEST_CASE("WP 2.2B Toy Cascade-3: Active LoraHook Modifies Logits Cleanly & Inactive Restores Exact Baseline") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = c3_temp_dir() / "toy_c3_lora.gguf";
    ToyCascade3Config tcfg{};
    tcfg.seed = 0xCA5C0007ULL;
    REQUIRE(write_toy_cascade3_gguf(gguf_path, tcfg).ok());

    const uint32_t H = tcfg.hidden_size;
    const uint32_t d_inner = tcfg.ssm_n_heads * tcfg.ssm_head_dim;
    const uint32_t proj_dim = 2u * d_inner + 2u * tcfg.ssm_n_groups * tcfg.ssm_d_state + tcfg.ssm_n_heads;
    const uint32_t q_dim = tcfg.attn_n_head_q * tcfg.attn_head_dim;
    constexpr uint32_t kRank = 8u;

    LoraAdapterWeights adapter{};
    adapter.spec.id           = "c3-test-lora";
    adapter.spec.architecture = "nemotron_h_moe";
    adapter.spec.alpha        = 16.0f;
    adapter.spec.max_rank     = kRank;

    auto add_pair = [&](uint32_t layer, ProjectionKind kind, uint32_t in_d, uint32_t out_d, float scale) {
        LoraTensorPairHost pair{};
        pair.layer_idx = layer;
        pair.proj      = kind;
        pair.in_dim    = in_d;
        pair.out_dim   = out_d;
        pair.rank      = kRank;
        pair.a_f16.resize(static_cast<size_t>(kRank) * in_d);
        pair.b_f16.resize(static_cast<size_t>(out_d) * kRank);
        for (size_t i = 0u; i < pair.a_f16.size(); ++i) {
            pair.a_f16[i] = valinor::engine::kernels::f32_to_f16(scale * std::sin(static_cast<float>(i + layer * 17u) * 0.13f));
        }
        for (size_t i = 0u; i < pair.b_f16.size(); ++i) {
            pair.b_f16[i] = valinor::engine::kernels::f32_to_f16(scale * std::cos(static_cast<float>(i + static_cast<uint32_t>(kind) * 23u) * 0.11f));
        }
        adapter.pairs[LoraKey{layer, kind}] = std::move(pair);
    };

    add_pair(0u, ProjectionKind::SsmIn,   H,               proj_dim,            0.15f);
    add_pair(0u, ProjectionKind::SsmOut,  d_inner,         H,                   0.15f);
    add_pair(1u, ProjectionKind::MoeUp,   H,               tcfg.moe_shared_ffn, 0.15f);
    add_pair(1u, ProjectionKind::MoeDown, tcfg.moe_shared_ffn, H,               0.15f);
    add_pair(2u, ProjectionKind::AttnQ,   H,               q_dim,               0.15f);
    add_pair(2u, ProjectionKind::AttnO,   q_dim,           H,                   0.15f);

    LoraHook lora;
    REQUIRE(lora.registry().register_adapter(std::move(adapter)).ok());
    const std::array<int, 1> devs_arr = {dev};
    REQUIRE(lora.init_gpu_ranks(devs_arr, 64u, kRank).ok());

    auto runner = make_nemotron_h_moe_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.kv_k_dtype          = KernelsKvDtype::F16;
    lcfg.kv_v_dtype          = KernelsKvDtype::F16;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    lcfg.lora_hook           = &lora;
    REQUIRE(runner->load(lcfg).ok());

    const std::vector<int32_t> prompt = {4, 12, 24, 36, 48};

    // Inactive LoRA baseline
    lora.clear_active_adapters();
    const auto base = run_greedy(*runner, 0u, prompt, 4u);

    // Active LoRA -> logits MUST differ significantly and stay finite!
    const std::array<ActiveLoraRef, 1> active = {ActiveLoraRef{"c3-test-lora", 1.5f}};
    REQUIRE(lora.set_active_adapters(active).ok());
    runner->clear_kv();
    runner->reset_graphs();
    const auto with_lora = run_greedy(*runner, 0u, prompt, 4u);

    float max_diff = 0.0f;
    for (size_t i = 0u; i < base.first_logits.size(); ++i) {
        CHECK(std::isfinite(with_lora.first_logits[i]));
        max_diff = std::max(max_diff, std::fabs(with_lora.first_logits[i] - base.first_logits[i]));
    }
    CHECK(max_diff > 0.05f);

    // Clear LoRA -> exact baseline restored!
    lora.clear_active_adapters();
    runner->clear_kv();
    runner->reset_graphs();
    const auto restored = run_greedy(*runner, 0u, prompt, 4u);
    CHECK(restored.tokens == base.tokens);
    CHECK(std::memcmp(restored.first_logits.data(), base.first_logits.data(), base.first_logits.size() * sizeof(float)) == 0);
}

// ===========================================================================
// 7. M2-C2 Regression: Drafter Eviction Recovery After Cancelled Long Prefill
// ===========================================================================
TEST_CASE("M2-C2 Toy Cascade-3: Drafter Eviction Recovery After Cancelled Long Prefill") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = c3_temp_dir();

    const auto model_path = dir / "toy_c3_c2_evict_model.gguf";
    const auto draft_path = dir / "toy_c3_c2_evict_dflash.gguf";

    ToyCascade3Config mcfg{};
    mcfg.mixed_quants = false;
    mcfg.seed         = 0xCA5C0008ULL;
    REQUIRE(write_toy_cascade3_gguf(model_path, mcfg).ok());

    ToyDFlash2Config dcfg{};
    dcfg.n_layers           = 2u;
    dcfg.hidden_size        = mcfg.hidden_size;
    dcfg.ffn_size           = 512u;
    dcfg.n_head_q           = 4u;
    dcfg.n_head_kv          = 2u;
    dcfg.head_dim           = 64u;
    dcfg.vocab_size         = mcfg.vocab_size;
    dcfg.block_size         = 8u;
    dcfg.conv_kernel_size   = 2u;
    dcfg.conv_group_size    = 16u;
    dcfg.selector_rank      = 32u;
    dcfg.selector_top_k     = 8u;
    dcfg.target_layers      = {0u, 1u, 2u};
    dcfg.mask_token_id      = 18u;
    dcfg.causal             = true;
    dcfg.use_q4_0_codebooks = true;
    REQUIRE(write_toy_dflash2_gguf(draft_path, dcfg).ok());

    auto dyn_r = DFlash2Drafter::estimate_required_dynamic_pool_bytes(draft_path, 1u, false, false, 512u);
    REQUIRE_MESSAGE(dyn_r.ok(), dyn_r.status().to_string());

    auto runner = make_nemotron_h_moe_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path                = model_path;
    lcfg.world                     = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx                   = 256u;
    lcfg.max_parallel_slots        = 2u;
    lcfg.kv_k_dtype                = KernelsKvDtype::F16;
    lcfg.kv_v_dtype                = KernelsKvDtype::F16;
    lcfg.enable_graphs             = true;
    lcfg.capture_full_logits       = false;
    lcfg.dynamic_pool_bytes        = dyn_r.value();
    lcfg.tap_layers                = dcfg.target_layers;
    lcfg.spec_skip_prefill_taps    = true;
    lcfg.spec_prefill_evict_tokens = 24u;
    REQUIRE_MESSAGE(runner->load(lcfg).ok(), "NemotronHMoeRunner::load failed");

    const std::vector<int32_t> short_prompt = {5, 17, 33, 49, 65, 81, 97, 113};
    std::vector<int32_t> long_prompt(36u);
    std::vector<int32_t> long_prompt2(32u);
    for (size_t i = 0u; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>(2u + (i * 13u + 7u) % 400u);
    }
    for (size_t i = 0u; i < long_prompt2.size(); ++i) {
        long_prompt2[i] = static_cast<int32_t>(2u + (i * 17u + 19u) % 400u);
    }

    // Exact target-only baselines (drafter detached)
    const auto short_base = run_greedy(*runner, 0u, short_prompt, 10u, false, false);
    runner->clear_kv();
    const auto long2_base = run_greedy(*runner, 0u, long_prompt2, 10u, false, false);
    runner->clear_kv();

    DFlash2LoadConfig dlcfg{};
    dlcfg.draft_path                = draft_path;
    dlcfg.device_id                 = dev;
    dlcfg.vram_arena                = runner->rank_arena_ptr(0u);
    dlcfg.shared_token_embd         = runner->shared_token_embd_tensor();
    dlcfg.shared_lm_head            = runner->shared_lm_head_tensor();
    dlcfg.evict_for_prefill_enabled = true;
    dlcfg.enable_graphs             = true;

    auto drafter = std::make_unique<DFlash2Drafter>();
    auto dl_st   = drafter->load(dlcfg);
    REQUIRE_MESSAGE(dl_st.ok(), dl_st.to_string());

    TreeConfig tcfg_spec{};
    tcfg_spec.max_nodes = 7u;
    tcfg_spec.pad_to    = 8u;
    runner->set_drafter(drafter.get());
    runner->set_tree_config(tcfg_spec);

    // 7A. Trigger eviction on a long prompt (>= 24 tokens), then immediately cancel via free_seq()
    //     BEFORE any speculative_step(). Subsequent normal short drafted request MUST recover and succeed!
    {
        ForwardRequest long_pre{};
        long_pre.seq_id               = 0u;
        long_pre.tokens               = long_prompt;
        long_pre.sampling.temperature = 0.0f;
        long_pre.capture_taps         = true;
        long_pre.use_prefix_cache     = false;
        auto pre_r = runner->prefill(long_pre);
        REQUIRE_MESSAGE(pre_r.ok(), pre_r.status().to_string());
        CHECK(drafter->is_evicted());
        CHECK(runner->telemetry().spec_prefill_evict_cycles >= 1u);

        // Simulate client disconnect / immediate max_tokens==1 stop before first speculative step
        runner->free_seq(0u);
        CHECK(drafter->is_evicted());

        IModelRunner::SimpleGenerateOptions short_opts{};
        short_opts.seq_id               = 1u;
        short_opts.prompt_tokens        = short_prompt;
        short_opts.max_tokens           = 10u;
        short_opts.sampling.temperature = 0.0f;
        short_opts.use_prefix_cache     = false;
        auto short_res = runner->generate_simple(short_opts);
        REQUIRE_MESSAGE(short_res.ok(), short_res.status().to_string());
        CHECK_FALSE(drafter->is_evicted());
        CHECK(drafter->stats().restorations >= 1u);
        CHECK(short_res.value().tokens == short_base.tokens);
    }

    // 7B. Trigger eviction on a long prompt, cancel via free_seq(), then immediately run ANOTHER
    //     long drafted prompt -> must keep drafter evicted during prefill, defer restore, and succeed!
    {
        runner->clear_kv();
        ForwardRequest long_pre{};
        long_pre.seq_id               = 0u;
        long_pre.tokens               = long_prompt;
        long_pre.sampling.temperature = 0.0f;
        long_pre.capture_taps         = true;
        long_pre.use_prefix_cache     = false;
        auto pre_r = runner->prefill(long_pre);
        REQUIRE_MESSAGE(pre_r.ok(), pre_r.status().to_string());
        CHECK(drafter->is_evicted());

        runner->free_seq(0u);
        CHECK(drafter->is_evicted());

        IModelRunner::SimpleGenerateOptions long2_opts{};
        long2_opts.seq_id               = 1u;
        long2_opts.prompt_tokens        = long_prompt2;
        long2_opts.max_tokens           = 10u;
        long2_opts.sampling.temperature = 0.0f;
        long2_opts.use_prefix_cache     = false;
        auto long2_res = runner->generate_simple(long2_opts);
        REQUIRE_MESSAGE(long2_res.ok(), long2_res.status().to_string());
        CHECK_FALSE(drafter->is_evicted());
        CHECK(long2_res.value().tokens == long2_base.tokens);
    }

    // 7C. Evict -> clear_kv() -> flush_deferred_drafter_work() must still restore even after clear_kv()!
    {
        ForwardRequest long_pre{};
        long_pre.seq_id               = 0u;
        long_pre.tokens               = long_prompt;
        long_pre.sampling.temperature = 0.0f;
        long_pre.capture_taps         = true;
        long_pre.use_prefix_cache     = false;
        REQUIRE(runner->prefill(long_pre).ok());
        CHECK(drafter->is_evicted());

        runner->clear_kv();
        CHECK(drafter->is_evicted());
        auto fst = runner->flush_deferred_drafter_work(0u, /*force_sync=*/true);
        REQUIRE_MESSAGE(fst.ok(), fst.to_string());
        CHECK_FALSE(drafter->is_evicted());
    }

    runner->set_drafter(nullptr);
}

// ===========================================================================
// 8. M2-C6 Regression: Batched Decode Honors repeat_last_n Identically to Solo Decode
// ===========================================================================
TEST_CASE("M2-C6 Toy Cascade-3: Batched Decode Honors repeat_last_n Identically to Solo Decode") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = c3_temp_dir() / "toy_c3_c6_repeat_last_n.gguf";

    ToyCascade3Config tcfg{};
    tcfg.seed = 0xCA5C000AULL;
    REQUIRE(write_toy_cascade3_gguf(gguf_path, tcfg).ok());

    auto runner = make_nemotron_h_moe_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.max_parallel_slots  = 4u;
    lcfg.kv_k_dtype          = KernelsKvDtype::F16;
    lcfg.kv_v_dtype          = KernelsKvDtype::F16;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = false;
    REQUIRE(runner->load(lcfg).ok());

    const std::vector<int32_t> prompt = {3, 19, 41, 73, 105, 137};

    // Determine the exact unpenalized next token after step 0 so we can craft histories that
    // unambiguously separate repeat_last_n == 0, small positive repeat_last_n, and repeat_last_n < 0.
    const auto base = run_greedy(*runner, 0u, prompt, 2u, false, false);
    REQUIRE(base.tokens.size() == 2u);
    const int32_t seed_tok   = base.tokens[0];
    const int32_t natural_t1 = base.tokens[1];

    // History A: natural_t1 appears heavily in the older prefix [0..11], followed by 8 distinct
    // non-matching tokens at the tail [12..19].
    std::vector<int32_t> hist_old_match;
    hist_old_match.reserve(20u);
    for (int i = 0; i < 12; ++i) {
        hist_old_match.push_back(natural_t1);
    }
    for (int i = 0; i < 8; ++i) {
        hist_old_match.push_back((natural_t1 + 1 + i) % static_cast<int32_t>(tcfg.vocab_size));
    }

    // History B: natural_t1 appears at the very tail of history.
    std::vector<int32_t> hist_tail_match = {
        (natural_t1 + 2) % static_cast<int32_t>(tcfg.vocab_size),
        (natural_t1 + 3) % static_cast<int32_t>(tcfg.vocab_size),
        (natural_t1 + 4) % static_cast<int32_t>(tcfg.vocab_size),
        natural_t1,
    };

    struct SlotCase {
        int32_t                     repeat_last_n = 0;
        const std::vector<int32_t>* history       = nullptr;
        bool                        expect_natural = false;
    };
    const std::array<SlotCase, 4> cases = {{
        {0,  &hist_tail_match, true},  // repeat_last_n == 0 disables penalties completely!
        {4,  &hist_old_match,  true},  // window=4 excludes older natural_t1!
        {-1, &hist_old_match,  false}, // full history includes older natural_t1 -> penalized away!
        {1,  &hist_tail_match, false}, // window=1 includes tail natural_t1 -> penalized away!
    }};

    auto make_penalized_sampling = [](int32_t rln) {
        SamplingConfig sc{};
        sc.temperature       = 0.0f;
        sc.repeat_penalty    = 5.0f;
        sc.presence_penalty  = 10.0f;
        sc.frequency_penalty = 10.0f;
        sc.repeat_last_n     = rln;
        return sc;
    };

    // 1. Collect solo decode_step() reference outputs for every case
    std::array<int32_t, 4> solo_toks{};
    for (uint32_t b = 0u; b < 4u; ++b) {
        runner->clear_kv();
        ForwardRequest pre{};
        pre.seq_id           = 0u;
        pre.tokens           = prompt;
        pre.use_prefix_cache = false;
        auto pr = runner->prefill(pre);
        REQUIRE(pr.ok());
        REQUIRE(pr.value().next_token == seed_tok);

        ForwardRequest dec{};
        dec.seq_id           = 0u;
        dec.tokens           = std::span<const int32_t>(&seed_tok, 1u);
        dec.sampling         = make_penalized_sampling(cases[b].repeat_last_n);
        dec.history_tokens   = *cases[b].history;
        dec.use_prefix_cache = false;
        auto dr = runner->decode_step(dec);
        REQUIRE_MESSAGE(dr.ok(), dr.status().to_string());
        solo_toks[b] = dr.value().next_token;

        CAPTURE(b);
        if (cases[b].expect_natural) {
            CHECK(solo_toks[b] == natural_t1);
        } else {
            CHECK(solo_toks[b] != natural_t1);
        }
    }

    // 2. Run all 4 cases simultaneously in ONE decode_batch(B=4) call -> MUST match solo bit-identically!
    runner->clear_kv();
    for (uint32_t b = 0u; b < 4u; ++b) {
        ForwardRequest pre{};
        pre.seq_id           = b;
        pre.tokens           = prompt;
        pre.use_prefix_cache = false;
        auto pr = runner->prefill(pre);
        REQUIRE(pr.ok());
        REQUIRE(pr.value().next_token == seed_tok);
    }

    std::array<BatchDecodeItem, 4> items{};
    for (uint32_t b = 0u; b < 4u; ++b) {
        items[b].seq_id           = b;
        items[b].token_id         = seed_tok;
        items[b].sampling         = make_penalized_sampling(cases[b].repeat_last_n);
        items[b].history_tokens   = *cases[b].history;
        items[b].use_prefix_cache = false;
    }
    BatchDecodeRequest breq{};
    breq.items = items;
    auto br = runner->decode_batch(breq);
    REQUIRE_MESSAGE(br.ok(), br.status().to_string());
    REQUIRE(br.value().next_tokens.size() == 4u);

    for (uint32_t b = 0u; b < 4u; ++b) {
        CAPTURE(b);
        CHECK(br.value().next_tokens[b] == solo_toks[b]);
        if (cases[b].expect_natural) {
            CHECK(br.value().next_tokens[b] == natural_t1);
        } else {
            CHECK(br.value().next_tokens[b] != natural_t1);
        }
    }
}

// ===========================================================================
// 9. M2-M4 Regression: Batched Decode Saves Recurrent Prefix Checkpoints for Warm Multi-Turn Reuse
// ===========================================================================
TEST_CASE("M2-M4 Toy Cascade-3: Batched Decode Saves Recurrent Prefix Checkpoints for Warm Multi-Turn Reuse") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = c3_temp_dir() / "toy_c3_m4_batch_ckpt.gguf";

    ToyCascade3Config tcfg{};
    tcfg.seed = 0xCA5C0009ULL;
    REQUIRE(write_toy_cascade3_gguf(gguf_path, tcfg).ok());

    auto runner = make_nemotron_h_moe_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.max_parallel_slots  = 2u;
    lcfg.kv_k_dtype          = KernelsKvDtype::F16;
    lcfg.kv_v_dtype          = KernelsKvDtype::F16;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = false;
    REQUIRE(runner->load(lcfg).ok());

    // Turn 1 prompts: 20 tokens (slot 0) and 18 tokens (slot 1) -> both > 16 and < 32,
    // so crossing block boundary 32 happens STRICTLY inside decode_batch(B=2)!
    std::vector<int32_t> turn1_a(20u);
    std::vector<int32_t> turn1_b(18u);
    for (size_t i = 0u; i < turn1_a.size(); ++i) {
        turn1_a[i] = static_cast<int32_t>(2u + (i * 7u + 3u) % 400u);
    }
    for (size_t i = 0u; i < turn1_b.size(); ++i) {
        turn1_b[i] = static_cast<int32_t>(2u + (i * 13u + 11u) % 400u);
    }

    SamplingConfig greedy{};
    greedy.temperature = 0.0f;

    ForwardRequest pre_a{};
    pre_a.seq_id           = 0u;
    pre_a.tokens           = turn1_a;
    pre_a.sampling         = greedy;
    pre_a.use_prefix_cache = true;
    auto pra = runner->prefill(pre_a);
    REQUIRE_MESSAGE(pra.ok(), pra.status().to_string());

    ForwardRequest pre_b{};
    pre_b.seq_id           = 1u;
    pre_b.tokens           = turn1_b;
    pre_b.sampling         = greedy;
    pre_b.use_prefix_cache = true;
    auto prb = runner->prefill(pre_b);
    REQUIRE_MESSAGE(prb.ok(), prb.status().to_string());

    std::vector<int32_t> seq_a = turn1_a;
    std::vector<int32_t> seq_b = turn1_b;
    int32_t cur_a = pra.value().next_token;
    int32_t cur_b = prb.value().next_token;

    // Advance both slots by 16 batched decode steps -> lengths reach 36 and 34 (crossing 32!).
    for (uint32_t step = 0u; step < 16u; ++step) {
        std::array<BatchDecodeItem, 2> items{};
        items[0].seq_id           = 0u;
        items[0].token_id         = cur_a;
        items[0].sampling         = greedy;
        items[0].use_prefix_cache = true;
        items[1].seq_id           = 1u;
        items[1].token_id         = cur_b;
        items[1].sampling         = greedy;
        items[1].use_prefix_cache = true;

        BatchDecodeRequest breq{};
        breq.items = items;
        auto br = runner->decode_batch(breq);
        REQUIRE_MESSAGE(br.ok(), br.status().to_string());
        REQUIRE(br.value().next_tokens.size() == 2u);
        seq_a.push_back(cur_a);
        seq_b.push_back(cur_b);
        cur_a = br.value().next_tokens[0];
        cur_b = br.value().next_tokens[1];
    }

    // Mirror scheduler completion: promote checkpoints into prefix cache, then free active seqs!
    runner->promote_decoded_prefix(0u, static_cast<uint32_t>(seq_a.size()));
    runner->promote_decoded_prefix(1u, static_cast<uint32_t>(seq_b.size()));
    runner->free_seq(0u);
    runner->free_seq(1u);

    // Turn 2 prompts extend each Turn-1 prompt + batched-decoded response with a new user turn.
    std::vector<int32_t> turn2_a = seq_a;
    std::vector<int32_t> turn2_b = seq_b;
    for (int32_t extra : {91, 92, 93, 94, 95}) {
        turn2_a.push_back(extra);
        turn2_b.push_back(extra + 10);
    }

    // Warm prefix cache MUST match all 32 tokens (including the batched-decoded answer tokens)!
    CHECK(runner->match_vram_prefix_tokens(turn2_a) == 32u);
    CHECK(runner->match_vram_prefix_tokens(turn2_b) == 32u);

    auto run_warm_turn2 = [&](uint32_t sid, const std::vector<int32_t>& prompt_t2) {
        ForwardRequest pre{};
        pre.seq_id           = sid;
        pre.tokens           = prompt_t2;
        pre.sampling         = greedy;
        pre.use_prefix_cache = true;
        auto pr = runner->prefill(pre);
        REQUIRE_MESSAGE(pr.ok(), pr.status().to_string());
        CHECK(pr.value().prefix_matched_tokens == 32u);
        CHECK(pr.value().prefilled_tokens == static_cast<uint32_t>(prompt_t2.size()) - 32u);

        std::vector<int32_t> out = {pr.value().next_token};
        int32_t tok = pr.value().next_token;
        for (uint32_t s = 1u; s < 6u; ++s) {
            ForwardRequest dec{};
            dec.seq_id           = sid;
            dec.tokens           = std::span<const int32_t>(&tok, 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = true;
            auto dr = runner->decode_step(dec);
            REQUIRE(dr.ok());
            tok = dr.value().next_token;
            out.push_back(tok);
        }
        return out;
    };

    const auto warm_a = run_warm_turn2(0u, turn2_a);
    const auto warm_b = run_warm_turn2(1u, turn2_b);

    // Exact parity against cold monolithic prefills (proves batched recurrent checkpoints are exact!)
    runner->clear_kv();
    const auto cold_a = run_greedy(*runner, 0u, turn2_a, 6u, /*use_prefix_cache=*/false, false);
    runner->clear_kv();
    const auto cold_b = run_greedy(*runner, 0u, turn2_b, 6u, /*use_prefix_cache=*/false, false);
    CHECK(warm_a == cold_a.tokens);
    CHECK(warm_b == cold_b.tokens);

    // Negative check: sequences with use_prefix_cache = false must NOT write checkpoints or cache entries.
    runner->clear_kv();
    pre_a.use_prefix_cache = false;
    pre_b.use_prefix_cache = false;
    pra = runner->prefill(pre_a);
    prb = runner->prefill(pre_b);
    REQUIRE((pra.ok() && prb.ok()));
    cur_a = pra.value().next_token;
    cur_b = prb.value().next_token;
    for (uint32_t step = 0u; step < 16u; ++step) {
        std::array<BatchDecodeItem, 2> items{};
        items[0].seq_id           = 0u;
        items[0].token_id         = cur_a;
        items[0].sampling         = greedy;
        items[0].use_prefix_cache = false;
        items[1].seq_id           = 1u;
        items[1].token_id         = cur_b;
        items[1].sampling         = greedy;
        items[1].use_prefix_cache = false;
        BatchDecodeRequest breq{};
        breq.items = items;
        auto br = runner->decode_batch(breq);
        REQUIRE(br.ok());
        cur_a = br.value().next_tokens[0];
        cur_b = br.value().next_tokens[1];
    }
    runner->promote_decoded_prefix(0u, 36u);
    runner->promote_decoded_prefix(1u, 34u);
    runner->free_seq(0u);
    runner->free_seq(1u);
    CHECK(runner->match_vram_prefix_tokens(turn2_a) == 0u);
    CHECK(runner->match_vram_prefix_tokens(turn2_b) == 0u);
}
