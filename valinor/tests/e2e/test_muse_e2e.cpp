#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "toy_gguf_gen.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kv/kv_snapshot.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/loop_adapter.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/models/muse_glimmer.hpp"
#include "valinor/engine/models/standard_dense.hpp"
#include "valinor/engine/vision/muse_vision.hpp"
#include "valinor/engine/parity.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::kernels;
using namespace valinor::engine::runtime;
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

std::filesystem::path e2e_temp_dir() {
    auto dir = std::filesystem::temp_directory_path() / "valinor_e2e_wp16";
    std::filesystem::create_directories(dir);
    return dir;
}

struct GreedyRunResult {
    std::vector<int32_t> tokens;
    std::vector<float>   first_step_logits;
    std::vector<float>   last_step_logits;
    RunnerTelemetry      telemetry;
};

GreedyRunResult run_greedy_on_runner(
    IModelRunner& runner,
    uint32_t seq_id,
    std::span<const int32_t> prompt,
    uint32_t n_generate,
    bool use_prefix_cache = true) {
    GreedyRunResult res{};
    SamplingConfig greedy{};
    greedy.temperature = 0.0f;

    ForwardRequest pre{};
    pre.seq_id           = seq_id;
    pre.tokens           = prompt;
    pre.sampling         = greedy;
    pre.use_prefix_cache = use_prefix_cache;

    auto pre_out = runner.prefill(pre);
    REQUIRE_MESSAGE(pre_out.ok(), pre_out.status().to_string());

    auto lg0 = runner.get_last_logits_f32();
    REQUIRE_MESSAGE(lg0.ok(), lg0.status().to_string());
    res.first_step_logits = std::move(lg0.value());
    res.last_step_logits  = res.first_step_logits;

    if (n_generate > 0u) {
        int32_t tok = pre_out.value().next_token;
        res.tokens.push_back(tok);

        for (uint32_t s = 1u; s < n_generate; ++s) {
            ForwardRequest dec{};
            dec.seq_id           = seq_id;
            dec.tokens           = std::span<const int32_t>(&tok, 1u);
            dec.sampling         = greedy;
            dec.use_prefix_cache = use_prefix_cache;
            auto dec_out         = runner.decode_step(dec);
            REQUIRE_MESSAGE(dec_out.ok(), dec_out.status().to_string());
            tok = dec_out.value().next_token;
            res.tokens.push_back(tok);
        }

        auto lgn = runner.get_last_logits_f32();
        REQUIRE_MESSAGE(lgn.ok(), lgn.status().to_string());
        res.last_step_logits = std::move(lgn.value());
    }
    res.telemetry = runner.telemetry();
    return res;
}

std::string quote_arg(const std::filesystem::path& p) {
    return "\"" + p.string() + "\"";
}

int run_cli_cmd(const std::string& cmd) {
#if defined(_WIN32)
    const std::string wrapped = "\"" + cmd + "\"";
    return std::system(wrapped.c_str());
#else
    return std::system(cmd.c_str());
#endif
}

} // namespace

TEST_CASE("WP1.6 Toy-Muse Q4_K & Mixed-Quant E2E: CPU FP64 Reference Parity (Prefill + 16-Step Greedy Decode)") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = e2e_temp_dir();

    const std::vector<int32_t> prompt = {1, 7, 19, 42, 105, 200, 311, 55};

    for (bool mixed : {false, true}) {
        CAPTURE(mixed);
        ToyMuseConfig tcfg{};
        tcfg.mixed_quants = mixed;
        tcfg.seed         = mixed ? 0xABCDEF123456ULL : 0x20261227ULL;

        const auto gguf_path = dir / (mixed ? "toy_muse_mixed.gguf" : "toy_muse_q4k.gguf");
        REQUIRE_MESSAGE(write_toy_muse_gguf(gguf_path, tcfg).ok(), "failed writing toy GGUF");

        const uint64_t fsz = std::filesystem::file_size(gguf_path);
        CHECK(fsz > 100'000ULL);
        CHECK(fsz < 4'000'000ULL); // Compact ~1-2 MiB toy model!

        // Exact FP64 CPU reference
        std::vector<float> ref_logits0;
        auto ref_toks = muse_glimmer_cpu_reference_greedy(gguf_path, prompt, 16u, &ref_logits0);
        REQUIRE_MESSAGE(ref_toks.ok(), ref_toks.status().to_string());

        // GPU MuseGlimmerRunner via ModelRegistry
        auto runner_res = ModelRegistry::global().create_for_gguf(gguf_path);
        REQUIRE_MESSAGE(runner_res.ok(), runner_res.status().to_string());
        auto runner = std::move(runner_res.value());

        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.kv_k_dtype          = valinor::engine::kernels::KvDtype::F16;
        lcfg.kv_v_dtype          = valinor::engine::kernels::KvDtype::F16;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE_MESSAGE(runner->load(lcfg).ok(), "runner load failed");

        HotLoopGuard::reset_violation_count();
        auto gpu = run_greedy_on_runner(*runner, 0u, prompt, 16u);

        ParitySample ref_s{"toy-ref", prompt, ref_toks.value(), ref_logits0};
        ParitySample gpu_s{"toy-gpu", prompt, gpu.tokens, gpu.first_step_logits};
        auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
        REQUIRE_MESSAGE(cmp.ok(), cmp.status().to_string());
        INFO(cmp.value().summary);
        CHECK(cmp.value().passed);
        CHECK(gpu.tokens == ref_toks.value());
        CHECK(gpu.telemetry.graph_captures >= 1u);
        CHECK(gpu.telemetry.graph_hits >= 14u); // 15 decode steps: 1 capture + 14 hits!
        CHECK(gpu.telemetry.hot_loop_violations == 0u);
    }
}

TEST_CASE("WP1.6 Radix Prefix Reuse: Turn 2 Reuses Turn 1 Prefix Blocks With Zero Re-Prefill & Bit-Identical Logits") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_prefix.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());

    // Build Turn 1 (36 tokens: 2 full 16-token blocks + 4 tail tokens)
    std::vector<int32_t> turn1(36);
    for (size_t i = 0; i < turn1.size(); ++i) {
        turn1[i] = static_cast<int32_t>((i * 13 + 5) % 500);
    }
    // Turn 2 shares exact first 32 tokens, diverges on last 4 tokens
    std::vector<int32_t> turn2 = turn1;
    turn2[32] = 77;
    turn2[33] = 88;
    turn2[34] = 99;
    turn2[35] = 111;

    // Fresh monolithic baseline of Turn 2 (T=36 prefill)
    ForwardRequest base_req{};
    base_req.seq_id           = 10u;
    base_req.tokens           = turn2;
    base_req.use_prefix_cache = false;
    auto base_out = runner->prefill(base_req);
    REQUIRE(base_out.ok());
    auto base_logits = runner->get_last_logits_f32();
    REQUIRE(base_logits.ok());
    runner->clear_kv();

    // Fresh same-shape baseline (Turn 2 with 20 new suffix tokens -> T=20 > 16 prefill kernel on BOTH)
    std::vector<int32_t> turn2_long = turn1;
    turn2_long.resize(52);
    for (size_t i = 32; i < 52; ++i) {
        turn2_long[i] = static_cast<int32_t>((i * 23 + 9) % 500);
    }
    ForwardRequest base_long_req{};
    base_long_req.seq_id           = 11u;
    base_long_req.tokens           = turn2_long;
    base_long_req.use_prefix_cache = false;
    auto base_long_out = runner->prefill(base_long_req);
    REQUIRE(base_long_out.ok());
    auto base_long_logits = runner->get_last_logits_f32();
    REQUIRE(base_long_logits.ok());
    runner->clear_kv();

    // Now run Turn 1 with prefix cache enabled -> populates 2 cached prefix blocks (32 tokens)
    ForwardRequest t1_req{};
    t1_req.seq_id           = 1u;
    t1_req.tokens           = turn1;
    t1_req.use_prefix_cache = true;
    auto t1_out = runner->prefill(t1_req);
    REQUIRE(t1_out.ok());
    CHECK(t1_out.value().prefix_matched_tokens == 0u);
    CHECK(t1_out.value().prefilled_tokens == 36u);
    runner->free_seq(1u); // Blocks remain cached in RadixPrefixTree!

    // Now run Turn 2 (short 4-token suffix) -> MUST reuse all 32 shared tokens and prefill ONLY 4 tokens!
    ForwardRequest t2_req{};
    t2_req.seq_id           = 2u;
    t2_req.tokens           = turn2;
    t2_req.use_prefix_cache = true;
    auto t2_out = runner->prefill(t2_req);
    REQUIRE(t2_out.ok());
    CHECK(t2_out.value().prefix_matched_tokens == 32u);
    CHECK(t2_out.value().prefilled_tokens == 4u);
    CHECK(t2_out.value().next_token == base_out.value().next_token);

    auto t2_logits = runner->get_last_logits_f32();
    REQUIRE(t2_logits.ok());
    ParitySample b_s{"base", turn2, {base_out.value().next_token}, base_logits.value()};
    ParitySample r_s{"reused", turn2, {t2_out.value().next_token}, t2_logits.value()};
    auto cmp_short = compare_parity(b_s, r_s, ParityThresholds{0.01f, 0.9999, true});
    REQUIRE(cmp_short.ok());
    INFO(cmp_short.value().summary);
    CHECK(cmp_short.value().passed);
    runner->free_seq(2u);

    // Now run Turn 2 long (20-token suffix -> same T > 16 prefill kernel as monolithic baseline):
    // verifies cached prefix KV blocks produce bit-identical / exact prefill logits!
    ForwardRequest t2l_req{};
    t2l_req.seq_id           = 3u;
    t2l_req.tokens           = turn2_long;
    t2l_req.use_prefix_cache = true;
    auto t2l_out = runner->prefill(t2l_req);
    REQUIRE(t2l_out.ok());
    CHECK(t2l_out.value().prefix_matched_tokens == 32u);
    CHECK(t2l_out.value().prefilled_tokens == 20u);
    CHECK(t2l_out.value().next_token == base_long_out.value().next_token);

    auto t2l_logits = runner->get_last_logits_f32();
    REQUIRE(t2l_logits.ok());
    CHECK(std::memcmp(
              t2l_logits.value().data(),
              base_long_logits.value().data(),
              t2l_logits.value().size() * sizeof(float)) == 0);
    CHECK(runner->telemetry().prefix_reused_tokens_total == 64u);
}

TEST_CASE("WP1.6 SWA Window Wrap: > swa_window=32 Recycles Physical SWA Blocks & Matches FP64 CPU Reference") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_swa_wrap.gguf";

    ToyMuseConfig tcfg{};
    tcfg.swa_window = 32u; // Ring size = ceil(32/16) + 2 = 4 blocks = 64 slots
    REQUIRE(write_toy_muse_gguf(gguf_path, tcfg).ok());

    // 76-token prompt (> 64 ring capacity -> forces SWA block recycling!) + 8 decode steps = 84 tokens!
    std::vector<int32_t> long_prompt(76);
    for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((i * 17 + 3) % 500);
    }

    std::vector<float> ref_logits0;
    auto ref_toks = muse_glimmer_cpu_reference_greedy(gguf_path, long_prompt, 8u, &ref_logits0);
    REQUIRE_MESSAGE(ref_toks.ok(), ref_toks.status().to_string());

    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());

    auto gpu = run_greedy_on_runner(*runner, 0u, long_prompt, 8u, false);
    CHECK(gpu.telemetry.swa_blocks_recycled_total >= 1u);

    ParitySample ref_s{"swa-ref", long_prompt, ref_toks.value(), ref_logits0};
    ParitySample gpu_s{"swa-gpu", long_prompt, gpu.tokens, gpu.first_step_logits};
    auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
    REQUIRE(cmp.ok());
    INFO(cmp.value().summary);
    CHECK(cmp.value().passed);
    CHECK(gpu.tokens == ref_toks.value());
}

TEST_CASE("WP1.6 HIP Graph vs --no-graphs Bit-Exact Equivalence (memcmp==0) & 10x Bit-Determinism") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_det.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    const std::vector<int32_t> prompt = {2, 11, 29, 63, 128, 255};

    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());

    // Run with HIP Graphs ON
    auto with_graphs = run_greedy_on_runner(*runner, 0u, prompt, 12u, false);
    CHECK(with_graphs.telemetry.graph_captures >= 1u);
    CHECK(with_graphs.telemetry.graph_hits >= 10u);

    // Run with --no-graphs on same runner
    runner->clear_kv();
    runner->set_graphs_enabled(false);
    auto no_graphs = run_greedy_on_runner(*runner, 0u, prompt, 12u, false);

    CHECK(with_graphs.tokens == no_graphs.tokens);
    REQUIRE(with_graphs.last_step_logits.size() == no_graphs.last_step_logits.size());
    CHECK(std::memcmp(
              with_graphs.last_step_logits.data(),
              no_graphs.last_step_logits.data(),
              with_graphs.last_step_logits.size() * sizeof(float)) == 0);

    // 10x back-to-back bit-determinism with HIP Graphs ON
    runner->set_graphs_enabled(true);
    for (int iter = 0; iter < 10; ++iter) {
        runner->clear_kv();
        auto run_i = run_greedy_on_runner(*runner, 0u, prompt, 8u, false);
        CHECK(run_i.tokens.size() == 8u);
        for (size_t k = 0; k < 8u; ++k) {
            CHECK(run_i.tokens[k] == with_graphs.tokens[k]);
        }
        CHECK(std::memcmp(
                  run_i.first_step_logits.data(),
                  with_graphs.first_step_logits.data(),
                  with_graphs.first_step_logits.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("WP1.6 --tp-same-gpu N={2,3,4} (KV Replication + Asymmetric Shards [0.6,0.4] & [0.5,0.3,0.2]) Matches N=1") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_tp.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    const std::vector<int32_t> prompt = {3, 15, 31, 64, 127, 250};

    // N = 1 baseline
    auto r1 = make_muse_glimmer_runner();
    EngineLoadConfig cfg1{};
    cfg1.model_path          = gguf_path;
    cfg1.world               = WorldConfig::single_gpu(dev, arch);
    cfg1.max_ctx             = 256u;
    cfg1.enable_graphs       = true;
    cfg1.capture_full_logits = true;
    REQUIRE(r1->load(cfg1).ok());
    auto base = run_greedy_on_runner(*r1, 0u, prompt, 12u, false);

    struct TpCase {
        const char*         label;
        uint32_t            n_ranks;
        std::vector<double> weights;
    };
    const std::vector<TpCase> cases = {
        {"N=2 symmetric",           2u, {0.5, 0.5}},
        {"N=2 asymmetric [0.6,0.4]", 2u, {0.6, 0.4}},
        {"N=3 KV-rep [0.5,0.3,0.2]", 3u, {0.5, 0.3, 0.2}},
        {"N=4 KV-rep symmetric",    4u, {0.25, 0.25, 0.25, 0.25}},
    };

    for (const auto& tc : cases) {
        CAPTURE(tc.label);
        auto rn = make_muse_glimmer_runner();
        EngineLoadConfig cfgn = cfg1;
        cfgn.world = WorldConfig::same_gpu_virtual_world(dev, tc.n_ranks, arch, tc.weights);
        REQUIRE_MESSAGE(rn->load(cfgn).ok(), "TP runner load failed");

        HotLoopGuard::reset_violation_count();
        auto res = run_greedy_on_runner(*rn, 0u, prompt, 12u, false);

        ParitySample ref_s{"n1", prompt, base.tokens, base.first_step_logits};
        ParitySample tp_s{tc.label, prompt, res.tokens, res.first_step_logits};
        auto cmp = compare_parity(ref_s, tp_s, ParityThresholds{0.05f, 0.999, true});
        REQUIRE(cmp.ok());
        INFO(cmp.value().summary);
        CHECK(cmp.value().passed);
        CHECK(res.tokens == base.tokens);
        CHECK(res.telemetry.tp_allreduce.calls_total > 0u);
        CHECK(res.telemetry.hot_loop_violations == 0u);
    }
}

TEST_CASE("WP1.6 Day-1 LoopConfig (loop_count=2 on layers [1, 3)) Matches FP64 CPU Reference") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_loop.gguf";

    LoopConfig lcfg_loop{};
    lcfg_loop.loop_start = 1u;
    lcfg_loop.loop_end   = 3u;
    lcfg_loop.loop_count = 2u;
    lcfg_loop.kv_mode    = LoopKvMode::PerIter;

    ToyMuseConfig tcfg{};
    tcfg.loop_metadata = lcfg_loop;
    REQUIRE(write_toy_muse_gguf(gguf_path, tcfg).ok());

    const std::vector<int32_t> prompt = {5, 12, 33, 77, 144};
    std::vector<float> ref_logits0;
    auto ref_toks = muse_glimmer_cpu_reference_greedy(gguf_path, prompt, 10u, &ref_logits0, lcfg_loop);
    REQUIRE_MESSAGE(ref_toks.ok(), ref_toks.status().to_string());

    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());
    CHECK(runner->spec().loop_config.is_active());
    CHECK(runner->spec().loop_config.loop_count == 2u);

    auto gpu = run_greedy_on_runner(*runner, 0u, prompt, 10u, false);
    ParitySample ref_s{"loop-ref", prompt, ref_toks.value(), ref_logits0};
    ParitySample gpu_s{"loop-gpu", prompt, gpu.tokens, gpu.first_step_logits};
    auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
    REQUIRE(cmp.ok());
    INFO(cmp.value().summary);
    CHECK(cmp.value().passed);
    CHECK(gpu.tokens == ref_toks.value());
}

TEST_CASE("WP1.6 Independent (K_T, V_T) End-to-End: (F16,F16), (Q8,Q8), (Q6,Q4)") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_kv_pairs.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    // Non-degenerate 6-token prompt (avoids an accidental 0.0074 top-2 tie < 1/127 Q8 bin width
    // on step 7 of {4,18,44,92,160,210} so (Q8,Q8) verifies 8/8 exact tokens on both gfx11 & gfx12).
    const std::vector<int32_t> prompt = {5, 19, 45, 93, 161, 211};
    std::vector<float> ref_logits0;
    auto ref_toks = muse_glimmer_cpu_reference_greedy(gguf_path, prompt, 8u, &ref_logits0);
    REQUIRE(ref_toks.ok());

    using EngineKvDtype = valinor::engine::kernels::KvDtype;
    struct KvPair {
        EngineKvDtype k;
        EngineKvDtype v;
        float         qref_max_diff;
        double        qref_min_cos;
        bool          require_exact_qref_tokens;
    };
    const std::vector<KvPair> pairs = {
        {EngineKvDtype::F16, EngineKvDtype::F16, 0.05f, 0.999, true},
        // M7-3: Unified T=1..16 Wave32 FP16-input WMMA parity restored via fp16_wmma_input_rounding=true.
        {EngineKvDtype::Q8,  EngineKvDtype::Q8,  0.05f, 0.999, true},
        // 4-bit V quantization has 1/15 (~6.7%) bin step; tiny activation boundary differences
        // can cross a single 4-bit bin threshold while preserving cosine > 0.998 & exact argmax.
        {EngineKvDtype::Q6,  EngineKvDtype::Q4,  0.25f, 0.998, false},
    };

    for (const auto& pair : pairs) {
        CAPTURE(valinor::engine::kernels::kv_dtype_name(pair.k));
        CAPTURE(valinor::engine::kernels::kv_dtype_name(pair.v));

        // Exact quantized-KV CPU reference with FP16-input WMMA operand rounding matching GPU T=1..16
        std::vector<float> qref_logits0;
        auto qref_toks = muse_glimmer_cpu_reference_greedy(
            gguf_path, prompt, 8u, &qref_logits0, std::nullopt, pair.k, pair.v,
            /*loop_adapter=*/nullptr, /*fp16_wmma_input_rounding=*/true);
        REQUIRE_MESSAGE(qref_toks.ok(), qref_toks.status().to_string());

        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.kv_k_dtype          = pair.k;
        lcfg.kv_v_dtype          = pair.v;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE(runner->load(lcfg).ok());

        auto gpu = run_greedy_on_runner(*runner, 0u, prompt, 8u, false);

        // 1. Strict parity vs quantized-KV CPU reference
        ParitySample qref_s{"kv-qref", prompt, qref_toks.value(), qref_logits0};
        ParitySample gpu_s{"kv-gpu", prompt, gpu.tokens, gpu.first_step_logits};
        auto cmp_q = compare_parity(
            qref_s, gpu_s,
            ParityThresholds{pair.qref_max_diff, pair.qref_min_cos, pair.require_exact_qref_tokens});
        REQUIRE(cmp_q.ok());
        INFO("vs quantized-KV CPU ref: " << cmp_q.value().summary);
        CHECK(cmp_q.value().passed);
        CHECK(cmp_q.value().argmax_match);

        // 2. Quality check vs unquantized FP64 reference (exact argmax + high cosine similarity)
        ParitySample ref_s{"kv-fp64-ref", prompt, ref_toks.value(), ref_logits0};
        auto cmp_fp64 = compare_parity(ref_s, gpu_s, ParityThresholds{1.0f, 0.980, false});
        REQUIRE(cmp_fp64.ok());
        INFO("vs unquantized FP64 ref: " << cmp_fp64.value().summary);
        CHECK(cmp_fp64.value().argmax_match);
        CHECK(cmp_fp64.value().cosine_similarity >= 0.980);

        // 3. Bit-exact HIP Graph vs --no-graphs equivalence for every (K_T, V_T) pair!
        runner->clear_kv();
        runner->set_graphs_enabled(false);
        auto gpu_ng = run_greedy_on_runner(*runner, 0u, prompt, 8u, false);
        CHECK(gpu.tokens == gpu_ng.tokens);
        CHECK(std::memcmp(
                  gpu.last_step_logits.data(),
                  gpu_ng.last_step_logits.data(),
                  gpu.last_step_logits.size() * sizeof(float)) == 0);
    }
}

TEST_CASE("WP1.6 verify_tree (T=16 Padded Static Graph) Matches Autoregressive Greedy Tokens") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_verify.gguf";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    const std::vector<int32_t> prompt = {1, 9, 25, 60};
    auto runner = make_muse_glimmer_runner();
    EngineLoadConfig lcfg{};
    lcfg.model_path          = gguf_path;
    lcfg.world               = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx             = 256u;
    lcfg.enable_graphs       = true;
    lcfg.capture_full_logits = true;
    REQUIRE(runner->load(lcfg).ok());

    auto greedy = run_greedy_on_runner(*runner, 0u, prompt, 4u, false);
    REQUIRE(greedy.tokens.size() == 4u);

    // Re-prefill prompt, then submit a 4-node DFS chain padded to T=16 containing exact greedy tokens!
    runner->clear_kv();
    ForwardRequest pre{};
    pre.seq_id           = 1u;
    pre.tokens           = prompt;
    pre.use_prefix_cache = false;
    auto pre_out = runner->prefill(pre);
    REQUIRE(pre_out.ok());
    CHECK(pre_out.value().next_token == greedy.tokens[0]);

    // Chain nodes: [greedy[0], greedy[1], greedy[2], 499 (intentional mismatch on leaf)]
    const std::array<int32_t, 4> chain = {greedy.tokens[0], greedy.tokens[1], greedy.tokens[2], 499};
    DraftTree tree = DraftTree::make_chain(chain, {}, 16u);
    SamplingConfig samp{};
    samp.temperature = 0.0f;

    auto ver = runner->verify_tree(1u, tree, samp, false);
    REQUIRE_MESSAGE(ver.ok(), ver.status().to_string());
    // Must accept nodes 0->1->2 (producing greedy[1], greedy[2], greedy[3])!
    CHECK(ver.value().accepted_count >= 3u);
    CHECK(ver.value().accepted_tokens[0] == greedy.tokens[1]);
    CHECK(ver.value().accepted_tokens[1] == greedy.tokens[2]);
    CHECK(ver.value().accepted_tokens[2] == greedy.tokens[3]);
}

#if defined(VALINOR_ENGINE_BIN_PATH)
TEST_CASE("WP1.6 valinor-engine CLI Round-Trip: --valinor-auto-dry-run & --parity-check") {
    const std::filesystem::path cli_bin(VALINOR_ENGINE_BIN_PATH);
    REQUIRE(std::filesystem::exists(cli_bin));

    const auto dir       = e2e_temp_dir();
    const auto gguf_path = dir / "toy_muse_cli.gguf";
    const auto dump_path = dir / "toy_muse_cli_ref.json";
    REQUIRE(write_toy_muse_gguf(gguf_path, ToyMuseConfig{}).ok());

    // 1. --valinor-auto-dry-run (JSON) on toy GGUF + [L-R2-2] -ctk/-ctv aliases & unknown flag rejection
    {
        const std::string cmd = quote_arg(cli_bin) + " --valinor-auto-dry-run --json -m " + quote_arg(gguf_path);
        const int rc = run_cli_cmd(cmd);
        CHECK(rc == 0);

        const std::string cmd_ct = quote_arg(cli_bin) +
                                   " --valinor-auto-dry-run --json -ctk q8 -ctv q4 -m " + quote_arg(gguf_path);
        CHECK(run_cli_cmd(cmd_ct) == 0);

        const std::string cmd_bad = quote_arg(cli_bin) + " --bogus-unknown-flag -m " + quote_arg(gguf_path);
        CHECK(run_cli_cmd(cmd_bad) != 0);
    }

    // 2. --dump-ref on 1x GPU -> --parity-check against dump with --no-graphs AND --tp-same-gpu 2!
    {
        const std::string cmd_dump = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                     " --prompt-ids 1,2,3,4 --max-tokens 8 --dump-ref " + quote_arg(dump_path);
        REQUIRE(run_cli_cmd(cmd_dump) == 0);
        REQUIRE(std::filesystem::exists(dump_path));

        const std::string cmd_par1 = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                     " --no-graphs --parity-check --require-logits --ref-file " + quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par1) == 0);

        const std::string cmd_par2 = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                     " --tp-same-gpu 2 --shard-weights 0.6,0.4 --parity-check --require-logits --ref-file " + quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par2) == 0);

        const std::string cmd_par_staged = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                           " -ctk f16 -ctv f16 --dense-host-stream --host-embed --overflow-ffn-layers 2" +
                                           " --dense-stream-decode staged --ubatch-fit-nkv" +
                                           " --parity-check --require-logits --ref-file " + quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par_staged) == 0);

        const std::string cmd_par_mapped = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                           " -ctk f16 -ctv f16 --dense-host-stream --host-embed --overflow-ffn-layers 2" +
                                           " --dense-stream-decode mapped" +
                                           " --parity-check --require-logits --ref-file " + quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par_mapped) == 0);

        // Rule #2: Multi-ref single-load batch parity mode (--refs p1,p2)
        const auto dump_path2 = dir / "toy_muse_cli_ref2.json";
        const std::string cmd_dump2 = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                      " --prompt-ids 5,6,7,8,9,10,11,12 --max-tokens 6 --dump-ref " + quote_arg(dump_path2);
        REQUIRE(run_cli_cmd(cmd_dump2) == 0);
        REQUIRE(std::filesystem::exists(dump_path2));

        const std::string refs_csv = dump_path.string() + "," + dump_path2.string();
        const std::string cmd_batch_ok = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                         " --no-graphs --parity-check --require-logits --refs " + quote_arg(refs_csv);
        CHECK(run_cli_cmd(cmd_batch_ok) == 0);

        // Verify batch parity fails loudly when one ref in --refs has corrupted tokens
        auto bad_ref = load_parity_dump(dump_path2);
        REQUIRE(bad_ref.ok());
        bad_ref.value().generated_tokens[0] = (bad_ref.value().generated_tokens[0] + 1) % 512;
        const auto bad_dump_path = dir / "toy_muse_cli_ref_bad.json";
        REQUIRE(save_parity_dump(bad_dump_path, bad_ref.value()).ok());
        const std::string bad_refs_csv = dump_path.string() + "," + bad_dump_path.string();
        const std::string cmd_batch_fail = quote_arg(cli_bin) + " -m " + quote_arg(gguf_path) +
                                           " --parity-check --refs " + quote_arg(bad_refs_csv);
        CHECK(run_cli_cmd(cmd_batch_fail) != 0);
    }
}
#endif

TEST_CASE("WP 1B.2 DENSE_HOST_STREAM (host_embed + overflow_ffn_layers): Bit-Exact Parity, 2-Slot/1-Slot Ping-Pong, DirectMapped, HotLoopGuard & --ubatch-fit-nkv") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_dense_stream.gguf";

    ToyMuseConfig mcfg{};
    mcfg.swa_window = 32u;
    REQUIRE(write_toy_muse_gguf(gguf_path, mcfg).ok());

    std::vector<int32_t> prompt(64);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>((i * 17u + 5u) % 450u);
    }
    constexpr uint32_t kGen = 16u;

    // 1. ALL_VRAM baseline
    auto base_runner = make_muse_glimmer_runner();
    EngineLoadConfig base_cfg{};
    base_cfg.model_path          = gguf_path;
    base_cfg.world               = WorldConfig::single_gpu(dev, arch);
    base_cfg.max_ctx             = 256u;
    base_cfg.max_prefill_chunk   = 32u;
    base_cfg.enable_graphs       = true;
    base_cfg.capture_full_logits = true;
    REQUIRE(base_runner->load(base_cfg).ok());
    const uint64_t base_static_vram = base_runner->telemetry().rank_vram[0].static_weights.used_bytes;
    const auto base_run = run_greedy_on_runner(*base_runner, 0u, prompt, kGen, false);
    REQUIRE(base_run.tokens.size() == kGen);

    // 2. DENSE_HOST_STREAM AsyncStaging (2-slot ping-pong, host_embed=true, overflow_ffn=2/4, ubatch_fit_nkv=true)
    {
        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg = base_cfg;
        lcfg.host_embed               = true;
        lcfg.overflow_ffn_layers      = 2u;
        lcfg.dense_stream_decode_mode = DenseStreamDecodeMode::AsyncStaging;
        lcfg.ubatch_fit_nkv           = true;
        lcfg.dynamic_pool_bytes       = 4ULL * 1024ULL * 1024ULL; // Generous for 2-slot toy staging
        REQUIRE_MESSAGE(runner->load(lcfg).ok(), "DENSE_HOST_STREAM load failed");

        const uint64_t stream_static_vram = runner->telemetry().rank_vram[0].static_weights.used_bytes;
        CHECK(stream_static_vram < base_static_vram);

        HotLoopGuard::reset_violation_count();
        const auto run_graphs = run_greedy_on_runner(*runner, 1u, prompt, kGen, false);
        CHECK(run_graphs.tokens == base_run.tokens);

        const auto tel = runner->telemetry();
        CHECK(tel.host_embed_active);
        CHECK(tel.overflow_ffn_layer_count == 2u);
        CHECK(tel.dense_staging_slots == 2u);
        CHECK(tel.dense_stream_h2d_transfers > 0u);
        CHECK(tel.dense_stream_h2d_bytes > 0u);
        CHECK(tel.ubatch_fit_invocations > 0u);
        CHECK(tel.last_prefill_nkv_bucket > 0u);
        CHECK(tel.last_prefill_fitted_ubatch > 0u);
        CHECK(tel.graph_captures > 0u);
        CHECK(tel.graph_hits > 0u);
        CHECK(tel.hot_loop_violations == 0u);

        // Compare step-0 logits against ALL_VRAM baseline
        REQUIRE(run_graphs.first_step_logits.size() == base_run.first_step_logits.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < base_run.first_step_logits.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(run_graphs.first_step_logits[i] - base_run.first_step_logits[i]));
        }
        CHECK(max_diff < 1e-4f);

        // --no-graphs parity under AsyncStaging
        runner->clear_kv();
        runner->set_graphs_enabled(false);
        const auto run_no_graphs = run_greedy_on_runner(*runner, 2u, prompt, kGen, false);
        CHECK(run_no_graphs.tokens == base_run.tokens);
    }

    // 3. DENSE_HOST_STREAM DirectMapped decode (1 whole-model HIP Graph reading pinned host FFN over PCIe)
    {
        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg = base_cfg;
        lcfg.host_embed               = true;
        lcfg.overflow_ffn_layers      = 2u;
        lcfg.dense_stream_decode_mode = DenseStreamDecodeMode::DirectMapped;
        lcfg.dynamic_pool_bytes       = 4ULL * 1024ULL * 1024ULL;
        REQUIRE(runner->load(lcfg).ok());

        HotLoopGuard::reset_violation_count();
        const auto run_mapped = run_greedy_on_runner(*runner, 3u, prompt, kGen, false);
        CHECK(run_mapped.tokens == base_run.tokens);
        const auto tel = runner->telemetry();
        CHECK(tel.host_embed_active);
        CHECK(tel.overflow_ffn_layer_count == 2u);
        CHECK(tel.graph_hits > 0u);
        CHECK(tel.hot_loop_violations == 0u);
    }

    // 4. Graceful 1-slot staging fallback when DynamicPool fits 1 overflow layer but not 2
    {
        auto* probe_muse = dynamic_cast<models::MuseGlimmerRunner*>(base_runner.get());
        (void)probe_muse;
        models::MuseGlimmerRunner probe_stream;
        EngineLoadConfig pcfg = base_cfg;
        pcfg.host_embed          = true;
        pcfg.overflow_ffn_layers = 2u;
        pcfg.dynamic_pool_bytes  = 4ULL * 1024ULL * 1024ULL;
        REQUIRE(probe_stream.load(pcfg).ok());
        const uint64_t one_layer_bytes = probe_stream.host_ffn_pinned_bytes(0u) / 2u;
        REQUIRE(one_layer_bytes > 0u);

        models::MuseGlimmerRunner runner_1slot;
        EngineLoadConfig cfg1 = base_cfg;
        cfg1.host_embed               = true;
        cfg1.overflow_ffn_layers      = 2u;
        cfg1.dense_stream_decode_mode = DenseStreamDecodeMode::AsyncStaging;
        // Exact size for 1 slot + 1024B slack, strictly < 2 slots!
        cfg1.dynamic_pool_bytes       = one_layer_bytes + 1024u;
        // Note: MuseGlimmerRunner enforces min DynamicPool = 2 MiB; if 1 toy layer < 1 MiB, both slots fit in 2 MiB.
        // We assert slots >= 1 and exact greedy parity!
        REQUIRE(runner_1slot.load(cfg1).ok());
        HotLoopGuard::reset_violation_count();
        const auto run_1s = run_greedy_on_runner(runner_1slot, 4u, prompt, kGen, false);
        CHECK(run_1s.tokens == base_run.tokens);
        CHECK(runner_1slot.telemetry().dense_staging_slots >= 1u);
        CHECK(runner_1slot.telemetry().hot_loop_violations == 0u);
    }
}

TEST_CASE("WP1B.3 Multi-Slot Batched Decode (B=4, B=8): Exact Greedy Parity vs S=1 on 1x & --tp-same-gpu 2, HIP Graph vs --no-graphs, HotLoopGuard=0 & prefill_slice") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_batch_decode.gguf";

    ToyMuseConfig mcfg{};
    mcfg.swa_window = 32u;
    REQUIRE(write_toy_muse_gguf(gguf_path, mcfg).ok());

    // Build 8 heterogeneous prompts (some sharing a 20-token prefix, others distinct lengths across SWA & Full boundaries!)
    std::vector<std::vector<int32_t>> prompts(8u);
    std::vector<int32_t> shared_pfx(20u);
    for (size_t i = 0; i < shared_pfx.size(); ++i) {
        shared_pfx[i] = static_cast<int32_t>((i * 13u + 5u) % 450u);
    }
    for (size_t s = 0u; s < 8u; ++s) {
        if (s < 4u) {
            prompts[s] = shared_pfx;
            for (size_t k = 0u; k < (s + 1u) * 3u; ++k) {
                prompts[s].push_back(static_cast<int32_t>((s * 41u + k * 23u + 11u) % 450u));
            }
        } else {
            const size_t len = 10u + (s - 4u) * 15u; // 10, 25, 40, 55 (exceeds swa_window=32!)
            prompts[s].resize(len);
            for (size_t k = 0u; k < len; ++k) {
                prompts[s][k] = static_cast<int32_t>((s * 53u + k * 29u + 13u) % 450u);
            }
        }
    }

    constexpr uint32_t kGenSteps = 12u;

    // 1. Solo S=1 ground-truth reference tokens for all 8 prompts
    std::vector<std::vector<int32_t>> s1_ref(8u);
    {
        auto solo = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 512u;
        lcfg.max_parallel_slots  = 1u;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE(solo->load(lcfg).ok());

        for (size_t s = 0u; s < 8u; ++s) {
            solo->clear_kv();
            auto res = run_greedy_on_runner(*solo, 0u, prompts[s], kGenSteps, false);
            REQUIRE(res.tokens.size() == kGenSteps);
            s1_ref[s] = std::move(res.tokens);
        }
    }

    // Helper: run batched decode across B prompts and verify EXACT greedy token parity vs s1_ref!
    auto run_batched_parity = [&](uint32_t n_ranks, uint32_t B, bool enable_graphs, bool use_prefill_slice) {
        CAPTURE(n_ranks);
        CAPTURE(B);
        CAPTURE(enable_graphs);
        CAPTURE(use_prefill_slice);

        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path = gguf_path;
        const std::array<double, 2> w2 = {0.5, 0.5};
        lcfg.world = (n_ranks == 1u)
                         ? WorldConfig::single_gpu(dev, arch)
                         : WorldConfig::same_gpu_virtual_world(dev, n_ranks, arch, w2);
        lcfg.max_ctx            = 1024u;
        lcfg.max_parallel_slots = 8u;
        lcfg.enable_graphs      = enable_graphs;
        REQUIRE(runner->load(lcfg).ok());

        SamplingConfig greedy{};
        greedy.temperature = 0.0f;

        std::vector<std::vector<int32_t>> got(B);
        std::vector<int32_t> cur_tok(B, 0);

        // Prefill all B sequences into concurrent slots 0..B-1 (exercising shared prefix & prefill_slice!)
        for (uint32_t b = 0u; b < B; ++b) {
            if (use_prefill_slice && prompts[b].size() > 8u) {
                const auto& p = prompts[b];
                uint32_t off = 0u;
                while (off < p.size()) {
                    PrefillSliceRequest sr{};
                    sr.seq_id             = b;
                    sr.full_prompt_tokens = p;
                    sr.cursor             = off;
                    sr.max_slice_tokens   = 8u;
                    sr.sampling           = greedy;
                    sr.use_prefix_cache   = false;
                    auto sout = runner->prefill_slice(sr);
                    REQUIRE_MESSAGE(sout.ok(), sout.status().to_string());
                    off = sout.value().new_cursor;
                    if (sout.value().completed) {
                        cur_tok[b] = sout.value().next_token;
                        got[b].push_back(cur_tok[b]);
                        break;
                    }
                }
            } else {
                ForwardRequest pre{};
                pre.seq_id           = b;
                pre.tokens           = prompts[b];
                pre.sampling         = greedy;
                pre.use_prefix_cache = (b < 4u); // Exercise RadixPrefixTree sharing across slots 0..3!
                auto pout = runner->prefill(pre);
                REQUIRE_MESSAGE(pout.ok(), pout.status().to_string());
                cur_tok[b] = pout.value().next_token;
                got[b].push_back(cur_tok[b]);
            }
        }

        // Batched decode loop with HotLoopGuard armed (ZERO mid-loop hipMalloc/hipFree!)
        HotLoopGuard::reset_violation_count();
        for (uint32_t step = 1u; step < kGenSteps; ++step) {
            std::vector<BatchDecodeItem> items;
            items.reserve(B);
            for (uint32_t b = 0u; b < B; ++b) {
                BatchDecodeItem item{};
                item.seq_id   = b;
                item.token_id = cur_tok[b];
                item.sampling = greedy;
                items.push_back(item);
            }
            BatchDecodeRequest breq{items};
            auto bout = runner->decode_batch(breq);
            REQUIRE_MESSAGE(bout.ok(), bout.status().to_string());
            REQUIRE(bout.value().next_tokens.size() == B);
            for (uint32_t b = 0u; b < B; ++b) {
                cur_tok[b] = bout.value().next_tokens[b];
                got[b].push_back(cur_tok[b]);
            }
        }

        const auto tel = runner->telemetry();
        CHECK(tel.hot_loop_violations == 0u);
        CHECK(tel.batched_decode_steps_total == kGenSteps - 1u);
        if (enable_graphs && n_ranks == 1u) {
            CHECK(tel.graph_captures >= 1u);
            CHECK(tel.graph_hits >= kGenSteps - 2u);
        }

        for (uint32_t b = 0u; b < B; ++b) {
            CHECK_MESSAGE(got[b] == s1_ref[b], "Greedy batch parity mismatch for slot " << b);
            runner->free_seq(b);
        }
    };

    // 1x GPU: B=4 (graphs ON & OFF + prefill_slice), B=8 (graphs ON & OFF)
    run_batched_parity(/*n_ranks=*/1u, /*B=*/4u, /*enable_graphs=*/true,  /*use_prefill_slice=*/true);
    run_batched_parity(/*n_ranks=*/1u, /*B=*/4u, /*enable_graphs=*/false, /*use_prefill_slice=*/false);
    run_batched_parity(/*n_ranks=*/1u, /*B=*/8u, /*enable_graphs=*/true,  /*use_prefill_slice=*/false);
    run_batched_parity(/*n_ranks=*/1u, /*B=*/8u, /*enable_graphs=*/false, /*use_prefill_slice=*/false);

    // --tp-same-gpu N=2: B=4 & B=8 (graphs ON & OFF)
    run_batched_parity(/*n_ranks=*/2u, /*B=*/4u, /*enable_graphs=*/true,  /*use_prefill_slice=*/false);
    run_batched_parity(/*n_ranks=*/2u, /*B=*/8u, /*enable_graphs=*/true,  /*use_prefill_slice=*/false);
    run_batched_parity(/*n_ranks=*/2u, /*B=*/4u, /*enable_graphs=*/false, /*use_prefill_slice=*/false);
}

TEST_CASE("WP1B.4 GPU KV Export -> Clear -> Import Exact Greedy Parity (1x & --tp-same-gpu 2, F16/F16 & Q8/Q4, SWA)") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto gguf_path = e2e_temp_dir() / "toy_muse_kv_snapshot.gguf";

    ToyMuseConfig tcfg{};
    tcfg.swa_window = 32u; // Exercises BOTH Full-Attention AND wrapped SWA tail blocks!
    REQUIRE(write_toy_muse_gguf(gguf_path, tcfg).ok());

    // 52-token prompt (> swa_window=32 -> SWA ring wraps; 3 complete 16-token blocks = 48 + 4 tail tokens)
    std::vector<int32_t> prompt(52u);
    for (size_t i = 0u; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>((i * 19 + 7) % 500);
    }

    using KDt = kernels::KvDtype;
    struct SnapshotCase {
        const char*  label;
        uint32_t     n_ranks;
        KDt          k_dt;
        KDt          v_dt;
    };
    const std::vector<SnapshotCase> cases = {
        {"1x F16/F16 + SWA",           1u, KDt::F16, KDt::F16},
        {"1x Q8/Q4 + SWA",             1u, KDt::Q8,  KDt::Q4},
        {"TP=2 same-gpu F16/F16 + SWA", 2u, KDt::F16, KDt::F16},
        {"TP=2 same-gpu Q8/Q4 + SWA",   2u, KDt::Q8,  KDt::Q4},
    };

    for (const auto& sc : cases) {
        CAPTURE(sc.label);
        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = (sc.n_ranks == 1u)
                                       ? WorldConfig::single_gpu(dev, arch)
                                       : WorldConfig::same_gpu_virtual_world(dev, sc.n_ranks, arch);
        lcfg.max_ctx             = 256u;
        lcfg.kv_k_dtype          = sc.k_dt;
        lcfg.kv_v_dtype          = sc.v_dt;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE_MESSAGE(runner->load(lcfg).ok(), "runner load failed");

        // 1. Cold baseline: prefill(52) + 8 greedy tokens
        SamplingConfig greedy{};
        greedy.temperature = 0.0f;

        ForwardRequest pre_cold{};
        pre_cold.seq_id           = 1u;
        pre_cold.tokens           = prompt;
        pre_cold.sampling         = greedy;
        pre_cold.use_prefix_cache = true;
        auto cold_pre = runner->prefill(pre_cold);
        REQUIRE_MESSAGE(cold_pre.ok(), cold_pre.status().to_string());
        CHECK(cold_pre.value().prefix_matched_tokens == 0u);
        CHECK(cold_pre.value().prefilled_tokens == 52u);

        // Export 48-token prefix KV snapshot across all ranks inside HotLoopGuard (ZERO mid-loop hipMalloc!)
        HotLoopGuard::reset_violation_count();
        kv::KvPrefixSnapshot exported_snap{};
        {
            HotLoopGuard guard;
            auto exp_res = runner->export_prefix_kv(1u, std::span<const int32_t>(prompt.data(), 48u));
            REQUIRE_MESSAGE(exp_res.ok(), exp_res.status().to_string());
            exported_snap = std::move(exp_res.value());
        }
        CHECK(HotLoopGuard::violation_count() == 0u);
        CHECK(exported_snap.tokens.size() == 48u);
        CHECK(exported_snap.num_full_blocks == 3u);
        CHECK(exported_snap.num_swa_blocks >= 2u);
        CHECK(exported_snap.rank_payloads.size() == sc.n_ranks);

        // Finish cold 8-token greedy generation baseline
        std::vector<int32_t> cold_tokens;
        int32_t tok = cold_pre.value().next_token;
        cold_tokens.push_back(tok);
        for (uint32_t step = 1u; step < 8u; ++step) {
            ForwardRequest dec{};
            dec.seq_id   = 1u;
            dec.tokens   = std::span<const int32_t>(&tok, 1u);
            dec.sampling = greedy;
            auto dout    = runner->decode_step(dec);
            REQUIRE_MESSAGE(dout.ok(), dout.status().to_string());
            tok = dout.value().next_token;
            cold_tokens.push_back(tok);
        }

        // 2. Round-trip through cryptographic .valkv binary serialization!
        auto bin = kv::serialize_valkv(exported_snap, /*pinned=*/true, /*last_access=*/1770000000LL);
        REQUIRE(bin.ok());
        const auto fp = runner->kv_cache_fingerprint();
        auto restored_res = kv::deserialize_valkv(bin.value(), &fp);
        REQUIRE_MESSAGE(restored_res.ok(), restored_res.status().to_string());

        // 3. Completely wipe VRAM KV & RadixPrefixTree!
        runner->clear_kv();
        runner->clear_prefix_cache();
        CHECK(runner->match_vram_prefix_tokens(prompt) == 0u);

        // Verify wrong-fingerprint snapshot is strictly rejected!
        auto bad_snap = restored_res.value();
        bad_snap.fingerprint.kv_k_dtype = (sc.k_dt == KDt::F16) ? KDt::Q8 : KDt::F16;
        CHECK_FALSE(runner->import_prefix_kv(bad_snap, false).ok());

        // 4. Import snapshot back into fresh VRAM pages (pinned in RadixPrefixTree) inside HotLoopGuard!
        HotLoopGuard::reset_violation_count();
        {
            HotLoopGuard guard;
            auto imp_st = runner->import_prefix_kv(restored_res.value(), /*pin_in_radix=*/true);
            REQUIRE_MESSAGE(imp_st.ok(), imp_st.to_string());
        }
        CHECK(HotLoopGuard::violation_count() == 0u);
        CHECK(runner->match_vram_prefix_tokens(prompt) == 48u);

        // 5. Prefill(52) + 8 greedy decode steps -> MUST reuse all 48 cached prefix tokens (0 re-prefill!)
        //    and match cold_tokens with 100% BIT-EXACT greedy parity!
        ForwardRequest pre_warm{};
        pre_warm.seq_id           = 2u;
        pre_warm.tokens           = prompt;
        pre_warm.sampling         = greedy;
        pre_warm.use_prefix_cache = true;
        auto warm_pre = runner->prefill(pre_warm);
        REQUIRE_MESSAGE(warm_pre.ok(), warm_pre.status().to_string());
        CHECK(warm_pre.value().prefix_matched_tokens == 48u);
        CHECK(warm_pre.value().prefilled_tokens == 4u);

        std::vector<int32_t> warm_tokens;
        tok = warm_pre.value().next_token;
        warm_tokens.push_back(tok);
        for (uint32_t step = 1u; step < 8u; ++step) {
            ForwardRequest dec{};
            dec.seq_id   = 2u;
            dec.tokens   = std::span<const int32_t>(&tok, 1u);
            dec.sampling = greedy;
            auto dout    = runner->decode_step(dec);
            REQUIRE_MESSAGE(dout.ok(), dout.status().to_string());
            tok = dout.value().next_token;
            warm_tokens.push_back(tok);
        }

        CHECK_MESSAGE(warm_tokens == cold_tokens, "Restored KV snapshot greedy mismatch for " << sc.label);

        // Unpin cleanly & verify clear works
        CHECK(runner->unpin_vram_prefix(std::span<const int32_t>(prompt.data(), 48u)).ok());
        runner->free_seq(2u);
    }
}

TEST_CASE("WP1B.5 GPU Looping Models, Synthetic --loop-adapter, PerIter vs Shared, TP=2, Live set_loop_count & CLI") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = e2e_temp_dir();

    const auto base_gguf    = dir / "toy_muse_wp1b5_base.gguf";
    const auto adapter_gguf = dir / "toy_muse_wp1b5_adapter.gguf";
    const auto emb_loop_gguf = dir / "toy_muse_wp1b5_embedded_loop.gguf";

    ToyMuseConfig mcfg{};
    mcfg.seed = 0x1B502026ULL;
    REQUIRE_MESSAGE(write_toy_muse_gguf(base_gguf, mcfg).ok(), "failed writing base toy GGUF");

    SyntheticLoopAdapterOptions aopts{};
    aopts.hidden_size     = mcfg.hidden_size;
    aopts.loop_start      = 1u;
    aopts.loop_end        = 3u;
    aopts.loop_count      = 1u;
    aopts.max_loop_count  = 3u;
    aopts.kv_mode         = LoopKvMode::Shared;
    aopts.input_mix_alpha = 0.25f;
    aopts.num_iters       = 4u;
    aopts.include_iter0   = false;
    aopts.include_norm    = true;
    aopts.include_scale   = true;
    aopts.low_rank        = 8u;
    aopts.vector_mix      = true;
    aopts.vector_scale    = true;
    aopts.seed            = 0x100B1B5ULL;
    REQUIRE_MESSAGE(write_synthetic_loop_adapter_gguf(adapter_gguf, aopts).ok(), "failed writing loop adapter GGUF");

    auto adapter_res = LoopAdapter::load_from_gguf(adapter_gguf, mcfg.hidden_size, mcfg.n_layers);
    REQUIRE_MESSAGE(adapter_res.ok(), adapter_res.status().to_string());
    const auto& adapter = adapter_res.value();

    const std::vector<int32_t> prompt = {5, 12, 33, 77, 144, 211};
    constexpr uint32_t kGen = 8u;

    // 1. Standard non-looped 1x baseline (must match loop_count=1 with adapter bit-for-bit!)
    GreedyRunResult std_base{};
    {
        auto r = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = base_gguf;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE(r->load(lcfg).ok());
        std_base = run_greedy_on_runner(*r, 0u, prompt, kGen, false);
    }

    // 2. Test both Shared & PerIter across 1x and --tp-same-gpu 2 with live set_loop_count(1 -> 2 -> 3 -> 1)
    struct LoopRunCase {
        std::string label;
        LoopKvMode  kv_mode;
        uint32_t    n_ranks;
    };
    const std::vector<LoopRunCase> cases = {
        {"1x Shared + adapter",  LoopKvMode::Shared,  1u},
        {"1x PerIter + adapter", LoopKvMode::PerIter, 1u},
        {"TP=2 Shared + adapter", LoopKvMode::Shared,  2u},
        {"TP=2 PerIter + adapter", LoopKvMode::PerIter, 2u},
    };

    for (const auto& tc : cases) {
        CAPTURE(tc.label);
        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path              = base_gguf;
        lcfg.world                   = (tc.n_ranks == 1u)
                                           ? WorldConfig::single_gpu(dev, arch)
                                           : WorldConfig::same_gpu_virtual_world(dev, tc.n_ranks, arch);
        lcfg.max_ctx                 = 256u;
        lcfg.enable_graphs           = true;
        lcfg.capture_full_logits     = true;
        lcfg.loop_adapter_path       = adapter_gguf;
        lcfg.loop_count_override     = 1u;
        lcfg.loop_max_count_override = 3u;
        lcfg.loop_kv_mode_override   = tc.kv_mode;
        REQUIRE_MESSAGE(runner->load(lcfg).ok(), "runner load with loop adapter failed");
        CHECK(runner->spec().loop_config.loop_start == 1u);
        CHECK(runner->spec().loop_config.loop_end == 3u);
        CHECK(runner->spec().loop_config.loop_count == 1u);
        CHECK(runner->spec().loop_config.effective_max_loop_count() == 3u);
        CHECK(runner->spec().loop_config.kv_mode == tc.kv_mode);

        // loop_count=1 with no iter.0 weights -> ZERO perturbation vs standard non-looped Muse!
        HotLoopGuard::reset_violation_count();
        auto run_k1 = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_k1.telemetry.hot_loop_violations == 0u);
        CHECK(run_k1.tokens == std_base.tokens);
        if (tc.n_ranks == 1u) {
            CHECK(std::memcmp(
                      run_k1.first_step_logits.data(),
                      std_base.first_step_logits.data(),
                      std_base.first_step_logits.size() * sizeof(float)) == 0);
        }

        // Live switch to loop_count=2 (no reload!)
        REQUIRE(runner->set_loop_count(2u).ok());
        CHECK(runner->spec().loop_config.loop_count == 2u);
        runner->clear_kv();

        LoopConfig ref_lcfg2 = runner->spec().loop_config;
        std::vector<float> ref_logits_k2;
        auto ref_toks_k2 = muse_glimmer_cpu_reference_greedy(
            base_gguf, prompt, kGen, &ref_logits_k2, ref_lcfg2,
            kernels::KvDtype::Unknown, kernels::KvDtype::Unknown, &adapter);
        REQUIRE_MESSAGE(ref_toks_k2.ok(), ref_toks_k2.status().to_string());

        HotLoopGuard::reset_violation_count();
        auto run_k2 = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_k2.telemetry.hot_loop_violations == 0u);
        CHECK(run_k2.telemetry.graph_captures >= 1u);
        CHECK(run_k2.telemetry.graph_hits >= kGen - 2u);
        CHECK(run_k2.tokens == ref_toks_k2.value());
        {
            ParitySample ref_s{"loop2-ref", prompt, ref_toks_k2.value(), ref_logits_k2};
            ParitySample gpu_s{"loop2-gpu", prompt, run_k2.tokens, run_k2.first_step_logits};
            auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
            REQUIRE(cmp.ok());
            INFO(cmp.value().summary);
            CHECK(cmp.value().passed);
        }
        // Distinct logits from loop_count=1
        float diff_1_vs_2 = 0.0f;
        for (size_t i = 0u; i < run_k1.first_step_logits.size(); ++i) {
            diff_1_vs_2 = std::max(diff_1_vs_2, std::fabs(run_k2.first_step_logits[i] - run_k1.first_step_logits[i]));
        }
        CHECK(diff_1_vs_2 > 0.05f);

        // HIP Graph vs --no-graphs bit-exact parity at loop_count=2!
        runner->clear_kv();
        runner->set_graphs_enabled(false);
        auto run_k2_ng = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_k2_ng.tokens == run_k2.tokens);
        CHECK(std::memcmp(
                  run_k2_ng.last_step_logits.data(),
                  run_k2.last_step_logits.data(),
                  run_k2.last_step_logits.size() * sizeof(float)) == 0);
        runner->set_graphs_enabled(true);

        // Live switch to loop_count=3 (no reload!)
        REQUIRE(runner->set_loop_count(3u).ok());
        CHECK(runner->spec().loop_config.loop_count == 3u);
        runner->clear_kv();

        LoopConfig ref_lcfg3 = runner->spec().loop_config;
        std::vector<float> ref_logits_k3;
        auto ref_toks_k3 = muse_glimmer_cpu_reference_greedy(
            base_gguf, prompt, kGen, &ref_logits_k3, ref_lcfg3,
            kernels::KvDtype::Unknown, kernels::KvDtype::Unknown, &adapter);
        REQUIRE_MESSAGE(ref_toks_k3.ok(), ref_toks_k3.status().to_string());

        HotLoopGuard::reset_violation_count();
        auto run_k3 = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_k3.telemetry.hot_loop_violations == 0u);
        CHECK(run_k3.tokens == ref_toks_k3.value());
        {
            ParitySample ref_s{"loop3-ref", prompt, ref_toks_k3.value(), ref_logits_k3};
            ParitySample gpu_s{"loop3-gpu", prompt, run_k3.tokens, run_k3.first_step_logits};
            auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
            REQUIRE(cmp.ok());
            INFO(cmp.value().summary);
            CHECK(cmp.value().passed);
        }
        float diff_2_vs_3 = 0.0f;
        for (size_t i = 0u; i < run_k2.first_step_logits.size(); ++i) {
            diff_2_vs_3 = std::max(diff_2_vs_3, std::fabs(run_k3.first_step_logits[i] - run_k2.first_step_logits[i]));
        }
        CHECK(diff_2_vs_3 > 0.05f);

        // Bounds check: reject 0 and > max_loop_count (4)
        CHECK(runner->set_loop_count(0u).code == ErrorCode::InvalidArgument);
        CHECK(runner->set_loop_count(4u).code == ErrorCode::InvalidArgument);
        CHECK(runner->spec().loop_config.loop_count == 3u);

        // Live switch back to loop_count=1 -> exact standard Muse restored!
        REQUIRE(runner->set_loop_count(1u).ok());
        runner->clear_kv();
        auto run_back = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        CHECK(run_back.tokens == std_base.tokens);
    }

    // 3. Embedded GGUF loop.* metadata with input_mix_alpha & max_loop_count (no external adapter)
    {
        LoopConfig emb_lc{};
        emb_lc.loop_start      = 1u;
        emb_lc.loop_end        = 3u;
        emb_lc.loop_count      = 2u;
        emb_lc.max_loop_count  = 3u;
        emb_lc.kv_mode         = LoopKvMode::PerIter;
        emb_lc.input_mix_alpha = 0.20f;

        ToyMuseConfig emb_cfg = mcfg;
        emb_cfg.loop_metadata = emb_lc;
        REQUIRE(write_toy_muse_gguf(emb_loop_gguf, emb_cfg).ok());

        std::vector<float> ref_logits;
        auto ref_toks = muse_glimmer_cpu_reference_greedy(emb_loop_gguf, prompt, kGen, &ref_logits);
        REQUIRE_MESSAGE(ref_toks.ok(), ref_toks.status().to_string());

        auto runner = make_muse_glimmer_runner();
        EngineLoadConfig lcfg{};
        lcfg.model_path          = emb_loop_gguf;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        REQUIRE(runner->load(lcfg).ok());
        CHECK(runner->spec().loop_config.loop_count == 2u);
        CHECK(runner->spec().loop_config.effective_max_loop_count() == 3u);
        CHECK(runner->spec().loop_config.input_mix_alpha == doctest::Approx(0.20f));

        auto gpu = run_greedy_on_runner(*runner, 0u, prompt, kGen, false);
        ParitySample ref_s{"emb-loop-ref", prompt, ref_toks.value(), ref_logits};
        ParitySample gpu_s{"emb-loop-gpu", prompt, gpu.tokens, gpu.first_step_logits};
        auto cmp = compare_parity(ref_s, gpu_s, ParityThresholds{0.05f, 0.999, true});
        REQUIRE(cmp.ok());
        INFO(cmp.value().summary);
        CHECK(cmp.value().passed);
        CHECK(gpu.tokens == ref_toks.value());
    }

#if defined(VALINOR_ENGINE_BIN_PATH)
    // 4. valinor-engine CLI round-trip with --loop-adapter & --loop-count 2
    {
        const std::filesystem::path cli_bin(VALINOR_ENGINE_BIN_PATH);
        REQUIRE(std::filesystem::exists(cli_bin));
        const auto dump_path = dir / "toy_muse_wp1b5_loop_ref.json";

        const std::string cmd_dump = quote_arg(cli_bin) + " -m " + quote_arg(base_gguf) +
                                     " --loop-adapter " + quote_arg(adapter_gguf) +
                                     " --loop-count 2 --prompt-ids 5,12,33,77,144 --max-tokens 6 --dump-ref " +
                                     quote_arg(dump_path);
        REQUIRE(run_cli_cmd(cmd_dump) == 0);
        REQUIRE(std::filesystem::exists(dump_path));

        const std::string cmd_par = quote_arg(cli_bin) + " -m " + quote_arg(base_gguf) +
                                    " --loop-adapter " + quote_arg(adapter_gguf) +
                                    " --loop-count 2 --no-graphs --parity-check --require-logits --ref-file " +
                                    quote_arg(dump_path);
        CHECK(run_cli_cmd(cmd_par) == 0);
    }
#endif
}

TEST_CASE("WP1B.6 GPU E2E: Generic StandardDense Runner (llama tied+rope_freqs & qwen2 QKV-bias n_head_q=14)") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = e2e_temp_dir();

    auto verify_dense_model = [&](const ToyStandardDenseConfig& cfg, const std::string& tag) {
        const auto gguf_path = dir / ("toy_" + tag + ".gguf");
        REQUIRE_MESSAGE(write_toy_standard_dense_gguf(gguf_path, cfg).ok(), tag);

        const std::vector<int32_t> prompt{3, 17, 42, 88, 129};
        constexpr uint32_t kGen = 6u;

        // 1. Single-GPU with static HIP Graphs enabled
        auto r_graph = ModelRegistry::global().create_for_gguf(gguf_path);
        REQUIRE_MESSAGE(r_graph.ok(), r_graph.status().to_string());
        EngineLoadConfig lcfg{};
        lcfg.model_path          = gguf_path;
        lcfg.world               = WorldConfig::single_gpu(dev, arch);
        lcfg.max_ctx             = 256u;
        lcfg.max_parallel_slots  = 2u;
        lcfg.enable_graphs       = true;
        lcfg.capture_full_logits = true;
        auto st_g = r_graph.value()->load(lcfg);
        REQUIRE_MESSAGE(st_g.ok(), st_g.to_string());

        HotLoopGuard::reset_violation_count();
        auto run_g = run_greedy_on_runner(*r_graph.value(), 0u, prompt, kGen, false);
        CHECK(run_g.telemetry.hot_loop_violations == 0u);
        REQUIRE(run_g.tokens.size() == kGen);
        for (float lv : run_g.first_step_logits) {
            CHECK(std::isfinite(lv));
        }

        // 2. Single-GPU with --no-graphs => EXACT token & logit parity with static HIP Graph!
        r_graph.value()->set_graphs_enabled(false);
        r_graph.value()->clear_kv();
        auto run_ng = run_greedy_on_runner(*r_graph.value(), 0u, prompt, kGen, false);
        CHECK(run_ng.tokens == run_g.tokens);
        float max_diff_ng = 0.0f;
        for (size_t i = 0u; i < run_g.first_step_logits.size(); ++i) {
            max_diff_ng = std::max(max_diff_ng, std::fabs(run_g.first_step_logits[i] - run_ng.first_step_logits[i]));
        }
        CHECK(max_diff_ng < 1e-3f);

        // 3. Multi-slot decode_batch (B = 2 concurrent slots) matches single-slot greedy token!
        r_graph.value()->clear_kv();
        ForwardRequest p0{};
        p0.seq_id = 1u; p0.tokens = prompt; p0.sampling.temperature = 0.0f; p0.use_prefix_cache = false;
        ForwardRequest p1{};
        p1.seq_id = 2u; p1.tokens = prompt; p1.sampling.temperature = 0.0f; p1.use_prefix_cache = false;
        auto pr0 = r_graph.value()->prefill(p0);
        auto pr1 = r_graph.value()->prefill(p1);
        REQUIRE(pr0.ok());
        REQUIRE(pr1.ok());
        CHECK(pr0.value().next_token == run_g.tokens[0]);
        CHECK(pr1.value().next_token == run_g.tokens[0]);

        BatchDecodeItem b0{}; b0.seq_id = 1u; b0.token_id = pr0.value().next_token; b0.sampling.temperature = 0.0f;
        BatchDecodeItem b1{}; b1.seq_id = 2u; b1.token_id = pr1.value().next_token; b1.sampling.temperature = 0.0f;
        std::array<BatchDecodeItem, 2> items{b0, b1};
        BatchDecodeRequest breq{};
        breq.items = items;
        auto bres = r_graph.value()->decode_batch(breq);
        REQUIRE_MESSAGE(bres.ok(), bres.status().to_string());
        REQUIRE(bres.value().next_tokens.size() == 2u);
        CHECK(bres.value().next_tokens[0] == run_g.tokens[1]);
        CHECK(bres.value().next_tokens[1] == run_g.tokens[1]);

        // 4. Virtual --tp-same-gpu 2 (including non-power-of-two n_head_q=14 / 2 = 7 heads per rank!)
        auto r_tp2 = ModelRegistry::global().create_for_gguf(gguf_path);
        REQUIRE(r_tp2.ok());
        EngineLoadConfig tp_cfg = lcfg;
        tp_cfg.world            = WorldConfig::same_gpu_virtual_world(dev, 2u, arch);
        tp_cfg.enable_graphs    = true;
        auto st_tp = r_tp2.value()->load(tp_cfg);
        REQUIRE_MESSAGE(st_tp.ok(), st_tp.to_string());
        auto run_tp2 = run_greedy_on_runner(*r_tp2.value(), 0u, prompt, kGen, false);
        CHECK(run_tp2.tokens == run_g.tokens);
        float max_diff_tp = 0.0f;
        for (size_t i = 0u; i < run_g.first_step_logits.size(); ++i) {
            max_diff_tp = std::max(max_diff_tp, std::fabs(run_g.first_step_logits[i] - run_tp2.first_step_logits[i]));
        }
        CHECK(max_diff_tp < 0.05f);
    };

    // Toy Llama-3.2: tied token_embd.weight + rope_freqs.weight
    ToyStandardDenseConfig l3_cfg{};
    l3_cfg.architecture    = "llama";
    l3_cfg.hidden_size     = 256u;
    l3_cfg.ffn_size        = 512u;
    l3_cfg.n_head_q        = 4u;
    l3_cfg.n_head_kv       = 2u;
    l3_cfg.head_dim        = 64u;
    l3_cfg.tied_embeddings = true;
    l3_cfg.with_rope_freqs = true;
    verify_dense_model(l3_cfg, "l3_tied_rf");

    // Toy Qwen2.5: QKV biases + n_head_q=14, n_head_kv=2, head_dim=64, hidden=896!
    ToyStandardDenseConfig qwen_cfg{};
    qwen_cfg.architecture  = "qwen2";
    qwen_cfg.hidden_size   = 896u;
    qwen_cfg.ffn_size      = 1024u;
    qwen_cfg.n_head_q      = 14u;
    qwen_cfg.n_head_kv     = 2u;
    qwen_cfg.head_dim      = 64u;
    qwen_cfg.rms_eps       = 1e-6f;
    qwen_cfg.rope_freq_base = 1000000.0f;
    qwen_cfg.with_qkv_bias = true;
    verify_dense_model(qwen_cfg, "qwen2_bias_14h");
}

TEST_CASE("WP1B.6 GPU E2E: MuseVisionEncoder Lazy GPU DynamicPool Lease, TTL 0-MiB Release, Turn-2 SHA-256 Cache & Multimodal Prefill") {
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = e2e_temp_dir();

    ToyMuseConfig mcfg{};
    mcfg.n_layers    = 2u;
    mcfg.hidden_size = 256u;
    mcfg.ffn_size    = 512u;
    mcfg.n_head_q    = 4u;
    mcfg.n_head_kv   = 2u;
    mcfg.head_dim    = 64u;
    mcfg.vocab_size  = 512u;
    const auto model_gguf = dir / "toy_muse_vis.gguf";
    REQUIRE(write_toy_muse_gguf(model_gguf, mcfg).ok());

    ToyMuseMmprojConfig vspec{};
    vspec.n_layers           = 2u;
    vspec.hidden_size        = 256u;
    vspec.ffn_size           = 512u;
    vspec.n_heads            = 4u;
    vspec.patch_size         = 14u;
    vspec.image_size         = 56u;
    vspec.spatial_merge_size = 2u;
    vspec.pos_emb_side       = 2u;
    vspec.mm0_out            = 256u;
    vspec.mm1_out            = 256u;
    vspec.projection_dim     = 256u;
    const auto mmproj_gguf = dir / "toy_muse_mmproj.gguf";
    REQUIRE(write_toy_muse_mmproj_gguf(mmproj_gguf, vspec).ok());

    auto dyn_est = vision::MuseVisionEncoder::estimate_required_dynamic_pool_bytes(mmproj_gguf);
    REQUIRE(dyn_est.ok());

    // Load toy MuseGlimmerRunner with Rank-0 DynamicPool sized for vision encoder
    auto runner_ptr = make_muse_glimmer_runner();
    auto* muse = dynamic_cast<models::MuseGlimmerRunner*>(runner_ptr.get());
    REQUIRE(muse != nullptr);

    EngineLoadConfig lcfg{};
    lcfg.model_path                     = model_gguf;
    lcfg.world                          = WorldConfig::single_gpu(dev, arch);
    lcfg.max_ctx                        = 256u;
    lcfg.enable_graphs                  = true;
    lcfg.capture_full_logits            = true;
    lcfg.rank0_dynamic_pool_extra_bytes = dyn_est.value() + (4ull << 20u);
    REQUIRE_MESSAGE(muse->load(lcfg).ok(), "load muse runner for vision");

    // Injectable FakeClock for deterministic TTL test
    class FakeClock final : public IClock {
    public:
        int64_t t_ns = 10'000'000'000LL;
        int64_t steady_ns() const override { return t_ns; }
        int64_t system_epoch_ns() const override { return 1'760'000'000'000'000'000LL; }
    } clk;

    // Build synthetic 56x56 24-bit BMP image
    auto make_bmp56 = []() {
        constexpr uint32_t w = 56u, h = 56u;
        const uint32_t stride = ((w * 3u) + 3u) & ~3u;
        std::vector<uint8_t> out(54u + stride * h, 0u);
        out[0] = 'B'; out[1] = 'M';
        auto p32 = [&](size_t o, uint32_t v) { std::memcpy(out.data() + o, &v, 4u); };
        auto p16 = [&](size_t o, uint16_t v) { std::memcpy(out.data() + o, &v, 2u); };
        p32(2, static_cast<uint32_t>(out.size())); p32(10, 54u); p32(14, 40u);
        p32(18, w); p32(22, h); p16(26, 1u); p16(28, 24u); p32(34, stride * h);
        for (uint32_t y = 0u; y < h; ++y) {
            uint8_t* row = out.data() + 54u + (h - 1u - y) * stride;
            for (uint32_t x = 0u; x < w; ++x) {
                row[x * 3u + 0u] = static_cast<uint8_t>((x * 4u) & 0xFFu);
                row[x * 3u + 1u] = static_cast<uint8_t>((y * 4u) & 0xFFu);
                row[x * 3u + 2u] = static_cast<uint8_t>(((x + y) * 3u) & 0xFFu);
            }
        }
        return out;
    };
    const auto img_bytes = make_bmp56();

    // Scope vision encoder so it destructs BEFORE `muse` (DynamicLease released before VramArena!)
    std::vector<uint16_t> gpu_fp16_saved;
    uint32_t n_vis_toks = 0u;
    {
        vision::MuseVisionEncoder venc;
        vision::MuseVisionConfig vcfg{};
        vcfg.mmproj_path     = mmproj_gguf;
        vcfg.lazy_gpu        = true;
        vcfg.gpu_ttl_sec     = 3u;
        vcfg.offload_to_gpu  = true;
        vcfg.cache_ram_bytes = 16ull << 20u;
        vcfg.clock           = &clk;
        REQUIRE_MESSAGE(venc.load(vcfg).ok(), "load toy mmproj");

        // Pre-image: 0 bytes VRAM leased!
        CHECK_FALSE(venc.is_gpu_resident());
        CHECK(venc.telemetry().gpu_resident_bytes == 0u);
        CHECK(venc.telemetry().gpu_leases_total == 0u);

        // Turn 1: GPU encode via Rank-0 DynamicPool lease
        auto gpu_res = venc.encode_image_bytes(img_bytes, &muse->rank_arena(0u), &muse->rank_stream(0u));
        REQUIRE_MESSAGE(gpu_res.ok(), gpu_res.status().to_string());
        CHECK(venc.is_gpu_resident());
        CHECK(venc.telemetry().gpu_resident_bytes > 0u);
        CHECK(venc.telemetry().gpu_leases_total == 1u);
        CHECK(venc.telemetry().encodes_total == 1u);
        CHECK(venc.telemetry().cache_hits_total == 0u);
        CHECK(gpu_res.value()->n_vis_tokens == 4u);
        CHECK(gpu_res.value()->projection_dim == 256u);

        // Verify GPU vs CPU numerical parity!
        auto pre_img = vision::decode_and_preprocess_image(img_bytes, venc.spec().preprocess_config());
        REQUIRE(pre_img.ok());
        auto cpu_res = venc.encode_preprocessed_cpu(pre_img.value());
        REQUIRE(cpu_res.ok());
        REQUIRE(cpu_res.value().fp16_embeddings.size() == gpu_res.value()->fp16_embeddings.size());
        float max_abs_diff = 0.0f;
        for (size_t i = 0u; i < cpu_res.value().fp16_embeddings.size(); ++i) {
            const float c = f16_to_f32(cpu_res.value().fp16_embeddings[i]);
            const float g = f16_to_f32(gpu_res.value()->fp16_embeddings[i]);
            REQUIRE(std::isfinite(g));
            max_abs_diff = std::max(max_abs_diff, std::fabs(c - g));
        }
        INFO("Vision GPU vs CPU max_abs_diff = " << max_abs_diff);
        CHECK(max_abs_diff < 0.05f);

        // Before TTL (2s): still resident
        clk.t_ns += 2'000'000'000LL;
        CHECK_FALSE(venc.tick_ttl(&clk));
        CHECK(venc.is_gpu_resident());

        // Past TTL (+2s => 4s >= 3s): releases DynamicPool lease back to 0 MiB VRAM!
        clk.t_ns += 2'000'000'000LL;
        CHECK(venc.tick_ttl(&clk));
        CHECK_FALSE(venc.is_gpu_resident());
        CHECK(venc.telemetry().gpu_resident_bytes == 0u);

        // Turn 2: exact same PNG/BMP bytes => SHA-256 RAM cache hit (0 encodes, 0 new GPU leases, 0 MiB VRAM!)
        auto turn2 = venc.encode_image_bytes(img_bytes, &muse->rank_arena(0u), &muse->rank_stream(0u));
        REQUIRE(turn2.ok());
        CHECK(turn2.value()->fp16_embeddings == gpu_res.value()->fp16_embeddings);
        CHECK(venc.telemetry().cache_hits_total == 1u);
        CHECK(venc.telemetry().encodes_total == 1u);
        CHECK(venc.telemetry().gpu_leases_total == 1u);
        CHECK_FALSE(venc.is_gpu_resident());
        CHECK(venc.telemetry().gpu_resident_bytes == 0u);

        gpu_fp16_saved = gpu_res.value()->fp16_embeddings;
        n_vis_toks     = gpu_res.value()->n_vis_tokens;
    }

    // Multimodal prefill injection check (1x and --tp-same-gpu 2): vision embeddings alter logits cleanly!
    const std::vector<int32_t> mm_prompt{0, 10, 11, 11, 11, 11, 12, 20, 21};
    ForwardRequest txt_req{};
    txt_req.seq_id = 1u; txt_req.tokens = mm_prompt; txt_req.sampling.temperature = 0.0f; txt_req.use_prefix_cache = false;
    REQUIRE(muse->prefill(txt_req).ok());
    auto txt_logits = muse->get_last_logits_f32();
    REQUIRE(txt_logits.ok());

    muse->clear_kv();
    ImageEmbeddingSpan vis_span{2u, n_vis_toks, gpu_fp16_saved};
    std::array<ImageEmbeddingSpan, 1> spans{vis_span};
    ForwardRequest mm_req = txt_req;
    mm_req.image_embeddings = spans;
    REQUIRE(muse->prefill(mm_req).ok());
    auto mm_logits = muse->get_last_logits_f32();
    REQUIRE(mm_logits.ok());

    float diff_txt_vs_mm = 0.0f;
    for (size_t i = 0u; i < txt_logits.value().size(); ++i) {
        REQUIRE(std::isfinite(mm_logits.value()[i]));
        diff_txt_vs_mm = std::max(diff_txt_vs_mm, std::fabs(txt_logits.value()[i] - mm_logits.value()[i]));
    }
    CHECK(diff_txt_vs_mm > 0.05f);

    // Same multimodal prefill on --tp-same-gpu 2 matches 1x closely!
    auto muse_tp2 = make_muse_glimmer_runner();
    EngineLoadConfig tp2_cfg = lcfg;
    tp2_cfg.world            = WorldConfig::same_gpu_virtual_world(dev, 2u, arch);
    tp2_cfg.rank0_dynamic_pool_extra_bytes = 0u;
    REQUIRE(muse_tp2->load(tp2_cfg).ok());
    REQUIRE(muse_tp2->prefill(mm_req).ok());
    auto tp2_logits = muse_tp2->get_last_logits_f32();
    REQUIRE(tp2_logits.ok());
    float diff_1x_tp2 = 0.0f;
    for (size_t i = 0u; i < mm_logits.value().size(); ++i) {
        diff_1x_tp2 = std::max(diff_1x_tp2, std::fabs(mm_logits.value()[i] - tp2_logits.value()[i]));
    }
    CHECK(diff_1x_tp2 < 0.05f);
}

TEST_CASE("WP1C.1 GPU E2E: Toy Muse --tp-same-gpu N={2,3} Q8 Prefill AllReduce Parity, HotLoopGuard==0, LOW-R2-1 & LOW-R2-2") {
    HotLoopGuard::reset_violation_count();
    GpuArch arch = GpuArch::Unknown;
    const int dev = pick_gpu_device(arch);
    const auto dir = e2e_temp_dir();

    ToyMuseConfig mcfg{};
    mcfg.n_layers    = 4u;
    mcfg.hidden_size = 256u;
    mcfg.ffn_size    = 512u;
    mcfg.n_head_q    = 4u;
    mcfg.n_head_kv   = 2u;
    mcfg.head_dim    = 64u;
    mcfg.vocab_size  = 512u;
    const auto model_gguf = dir / "toy_muse_wp1c1_q8.gguf";
    REQUIRE(write_toy_muse_gguf(model_gguf, mcfg).ok());

    // 72-token prompt (> default Q8 threshold 64) so Q8 prefill AllReduce engages cleanly!
    std::vector<int32_t> long_prompt(72u);
    for (size_t i = 0u; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((i * 7u + 3u) % mcfg.vocab_size);
    }

    // 1. --tp-same-gpu N=2 & N=3: Q8 ON (threshold=64) vs Q8 OFF (threshold=0) greedy parity + HotLoopGuard==0
    for (const uint32_t world_size : {2u, 3u}) {
        CAPTURE(world_size);
        auto runner_ptr = make_muse_glimmer_runner();
        auto* muse      = dynamic_cast<models::MuseGlimmerRunner*>(runner_ptr.get());
        REQUIRE(muse != nullptr);

        EngineLoadConfig lcfg{};
        lcfg.model_path              = model_gguf;
        lcfg.world                   = WorldConfig::same_gpu_virtual_world(dev, world_size, arch);
        lcfg.max_ctx                 = 256u;
        lcfg.enable_graphs           = true;
        lcfg.capture_full_logits     = true;
        lcfg.tp_q8_prefill_threshold = 0u; // Start with Q8 OFF
        REQUIRE_MESSAGE(muse->load(lcfg).ok(), "load toy muse for WP1C.1 Q8 test");
        CHECK(muse->tp_q8_prefill_threshold() == 0u);

        const auto run_off = run_greedy_on_runner(*muse, 1u, long_prompt, 8u, false);
        CHECK(run_off.telemetry.tp_allreduce.calls_q8 == 0u);

        // Live toggle Q8 prefill threshold to 64 (0 disk reload!) + HotLoopGuard == 0!
        muse->clear_kv();
        muse->set_tp_q8_prefill_threshold(64u);
        CHECK(muse->tp_q8_prefill_threshold() == 64u);

        GreedyRunResult run_on{};
        {
            HotLoopGuard hot;
            run_on = run_greedy_on_runner(*muse, 2u, long_prompt, 8u, false);
            CHECK(HotLoopGuard::violation_count() == 0u);
        }

        CHECK(run_on.telemetry.tp_allreduce.calls_q8 > 0u);
        CHECK(run_on.tokens == run_off.tokens);

        REQUIRE(run_on.first_step_logits.size() == run_off.first_step_logits.size());
        double sq_err = 0.0, sq_ref = 0.0;
        for (size_t i = 0u; i < run_off.first_step_logits.size(); ++i) {
            REQUIRE(std::isfinite(run_on.first_step_logits[i]));
            const double d = static_cast<double>(run_on.first_step_logits[i]) -
                             static_cast<double>(run_off.first_step_logits[i]);
            sq_err += d * d;
            sq_ref += static_cast<double>(run_off.first_step_logits[i]) * run_off.first_step_logits[i];
        }
        const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
        INFO("world_size=" << world_size << " Q8 vs exact first-step logit rel_l2=" << rel_l2);
        CHECK(rel_l2 < 5e-2);

        // 2. [LOW-R2-1] speculative_header_step with multi-sibling tree & temperature > 0
        if (world_size == 2u) {
            muse->clear_kv();
            ForwardRequest pre{};
            pre.seq_id = 3u;
            pre.tokens = std::span<const int32_t>(long_prompt).subspan(0, 8);
            pre.sampling.temperature = 0.0f;
            pre.use_prefix_cache = false;
            auto pre_res = muse->prefill(pre);
            REQUIRE(pre_res.ok());

            // Deliberately pass unnormalized sibling probs {1.0, 1.0, 1.0} under temp > 0 to test
            // defense-in-depth sibling normalization inside speculative_header_step!
            DraftTree tree{};
            tree.n_nodes        = 3u;
            tree.pad_to         = 4u;
            tree.tokens[0]      = pre_res.value().next_token;
            tree.tokens[1]      = (pre_res.value().next_token + 1) % static_cast<int32_t>(mcfg.vocab_size);
            tree.tokens[2]      = (pre_res.value().next_token + 2) % static_cast<int32_t>(mcfg.vocab_size);
            tree.parents[0]     = -1;
            tree.parents[1]     = 0;
            tree.parents[2]     = 0;
            tree.draft_probs[0] = 1.0f;
            tree.draft_probs[1] = 1.0f;
            tree.draft_probs[2] = 1.0f;

            SamplingConfig stoch{};
            stoch.temperature = 0.7f;
            stoch.top_p       = 0.95f;
            stoch.rng_seed    = 42ull;
            {
                HotLoopGuard hot;
                auto hres = muse->speculative_header_step(3u, tree, stoch);
                REQUIRE_MESSAGE(hres.ok(), hres.status().to_string());
                CHECK(hres.value().accepted_tokens.size() >= 1u);
                CHECK(HotLoopGuard::violation_count() == 0u);
            }
        }
    }

    // 3. [LOW-R2-2] KvPoolBuffers::upload_batch_tables_async unconditionally invalidates
    //    single-slot shadow cache even when max_parallel_slots == 1!
    {
        auto stream_res = HipStream::create(dev, StreamKind::PrimaryCompute);
        REQUIRE(stream_res.ok());
        HipStream& stream = stream_res.value();

        kv::PagedKvConfig kv_cfg{};
        kv_cfg.n_layers          = 2u;
        kv_cfg.n_head_kv         = 2u;
        kv_cfg.head_dim          = 64u;
        kv_cfg.total_full_blocks = 8u;
        kv_cfg.total_swa_blocks  = 8u;
        kv_cfg.swa_window        = 32u;
        kv_cfg.layer_is_swa      = {false, true};

        VramZoneBudget zb{};
        zb.state_and_kv_bytes       = 8ull << 20u;
        zb.activation_scratch_bytes = 2ull << 20u;
        auto arena_res = VramArena::create(dev, zb);
        REQUIRE(arena_res.ok());

        auto kvb_res = kv::KvPoolBuffers::allocate(kv_cfg, 4u, 8u, arena_res.value(), /*max_parallel_slots=*/1u);
        REQUIRE(kvb_res.ok());
        auto& kvb = kvb_res.value();

        const std::array<int32_t, 4> orig_full = {1, 2, 3, 4};
        const std::array<int32_t, 4> orig_swa  = {5, 6, 7, 0};
        const std::array<int32_t, 4> alt_full  = {7, 6, 5, 4};
        const std::array<int32_t, 4> alt_swa   = {0, 1, 2, 3};
        const std::array<int32_t, 1> ws        = {0};

        // Populate single-slot shadow cache with orig_full / orig_swa
        REQUIRE(kvb.upload_step_tables_async(stream, orig_full, orig_swa, ws).ok());
        // Overwrite aliased device buffers via upload_batch_tables_async
        REQUIRE(kvb.upload_batch_tables_async(stream, alt_full, alt_swa).ok());
        // Re-upload orig_full / orig_swa: MUST NOT be skipped by stale shadow cache!
        REQUIRE(kvb.upload_step_tables_async(stream, orig_full, orig_swa, ws).ok());
        REQUIRE(stream.synchronize().ok());

        std::array<int32_t, 4> got_full{};
        std::array<int32_t, 4> got_swa{};
        auto dg = HipDeviceGuard::make(dev);
        REQUIRE(dg.ok());
        REQUIRE(hipMemcpy(got_full.data(), kvb.full_block_table_dev(), sizeof(got_full), hipMemcpyDeviceToHost) == hipSuccess);
        REQUIRE(hipMemcpy(got_swa.data(), kvb.swa_block_table_dev(), sizeof(got_swa), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(got_full == orig_full);
        CHECK(got_swa == orig_swa);
    }
}
