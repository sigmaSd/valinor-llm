#include "valinor/core/autopilot.hpp"
#include "valinor/core/diagnostics.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/log.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/bench/auto_tuner.hpp"
#include "valinor/engine/bench/bench_runner.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/parity.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"
#include "valinor/engine/spec/grammar_sampler.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"

#include <httplib.h>
#include <minja/minja.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <timeapi.h>
#endif

namespace {

using namespace valinor;

#if defined(_WIN32)
class ScopedWinTimerPeriod {
public:
    explicit ScopedWinTimerPeriod(UINT period_ms = 1u) noexcept : period_ms_(period_ms) {
        active_ = (timeBeginPeriod(period_ms_) == TIMERR_NOERROR);
    }
    ~ScopedWinTimerPeriod() noexcept {
        if (active_) {
            (void)timeEndPeriod(period_ms_);
        }
    }
    ScopedWinTimerPeriod(const ScopedWinTimerPeriod&) = delete;
    ScopedWinTimerPeriod& operator=(const ScopedWinTimerPeriod&) = delete;

private:
    UINT period_ms_ = 1u;
    bool active_    = false;
};
#endif

struct CliOptions {
    bool                  show_help         = false;
    bool                  auto_dry_run      = false;
    bool                  dry_run_json      = false;
    bool                  valinor_auto      = true;
    std::filesystem::path model_path;
    std::filesystem::path draft_path;
    std::filesystem::path loop_adapter_path;
    std::optional<uint32_t> n_ctx;
    std::optional<uint32_t> n_ubatch;
    std::optional<engine::kernels::KvDtype> kv_k;
    std::optional<engine::kernels::KvDtype> kv_v;
    bool                  no_graphs         = false;
    uint32_t              tp_world_size     = 0u; // 0 = default (1 GPU unless VALINOR_TP set), >=1 = explicit physical TP
    uint32_t              tp_same_gpu       = 0u;
    std::optional<uint32_t> tp_q8_prefill_threshold;
    std::optional<core::TpDraftShardMode> tp_draft_shard_mode;
    std::optional<core::Gfx12NativeWmmaMode> gfx12_native_wmma_mode;
    std::optional<core::Gfx12TiledActMode> gfx12_tiled_act_mode;
    std::vector<double>   shard_weights;
    std::vector<int32_t>  prompt_ids;
    std::string           prompt_text;
    uint32_t              max_tokens        = 16u;
    bool                  max_tokens_explicit = false;
    float                 temperature       = 0.0f;
    int32_t               top_k             = 0;
    float                 top_p             = 1.0f;
    float                 min_p             = 0.0f;
    uint64_t              seed              = 42u;
    std::optional<uint32_t>            loop_count;
    std::optional<uint32_t>            loop_start;
    std::optional<uint32_t>            loop_end;
    std::optional<uint32_t>            loop_max_count;
    std::optional<engine::LoopKvMode>  loop_kv_mode;

    // DENSE_HOST_STREAM & dynamic prefill reclamation flags (WP 1B.2 / WP 1C.4)
    std::optional<bool>     dense_host_stream;
    std::optional<bool>     host_embed;
    std::optional<bool>     host_drafter_fc;
    std::optional<uint32_t> overflow_ffn_layers;
    engine::DenseStreamDecodeMode dense_stream_decode = engine::DenseStreamDecodeMode::Auto;
    std::optional<bool>     ubatch_fit_nkv;

    // Speculative decoding & XGrammar flags (WP 1.7)
    bool                  suffix_draft          = false;
    uint32_t              spec_draft_n_max      = 15u;
    bool                  spec_draft_n_max_explicit = false;
    std::filesystem::path spec_draft_vocab_path;
    float                 tree_alpha            = 0.7f;
    float                 tree_min_p            = 0.02f;
    uint32_t              suffix_depth          = 8u;
    uint32_t              gemm_split_k          = 0u;
    std::string           json_schema_arg;
    std::optional<uint32_t> spec_prefill_evict;
    std::optional<bool>     spec_skip_prefill_taps;

    // Built-in Benchmark, Roofline Profiler & Live Auto-Tuner flags (WP 1.9 / Tier 1)
    bool                    run_hw_cal            = false;
    std::filesystem::path   hw_cal_json_path;
    bool                    run_bench             = false;
    engine::bench::BenchScale bench_scale         = engine::bench::BenchScale::Standard;
    uint32_t                bench_decode_tokens   = 0u;
    bool                    bench_decode_tokens_explicit = false;
    std::vector<uint32_t>   bench_prefill_lens;
    std::filesystem::path   bench_json_path;
    bool                    bench_raw_prompts     = false;
    bool                    bench_pure_prefill    = false;
    bool                    bench_legacy          = false;
    std::optional<float>    bench_temp;
    std::optional<uint64_t> bench_seed;
    std::optional<uint32_t> bench_concurrency;
    bool                    no_bench_hw_cal       = false;
    std::filesystem::path   bench_compare_path;
    double                  bench_max_regress_pct = 2.0;
    bool                    profile_roofline      = false;
    bool                    run_auto_tune         = false;
    bool                    auto_tune_quick       = false;
    std::filesystem::path   auto_tune_dir;
    std::filesystem::path   auto_tune_json_path;

    // WP-H3 / WP-H4 / Quant-Slice / WP 1D.1 Shape-Aliasing bench flags
    bool                    run_bench_quants       = false;
    bool                    bench_quants_enforce   = false;
    std::filesystem::path   bench_quants_json_path;
    bool                    run_bench_shapes       = false;
    std::filesystem::path   bench_shapes_json_path;
    bool                    run_bench_long_ctx     = false;
    bool                    bench_long_ctx_enforce = false;
    std::filesystem::path   bench_long_ctx_json_path;
    bool                    run_bench_slice        = false;
    std::optional<uint32_t> l2_flush_mb;
    double                  calibrated_read_gbps   = 0.0;

    // Parity verification flags
    bool                               parity_check = false;
    std::vector<std::filesystem::path> ref_files;
    std::string                        ref_server_url;
    std::filesystem::path              dump_ref_file;
    engine::ParityThresholds           thresholds{};
};

void print_usage() {
    std::cout
        << "Valinor Native Engine CLI (valinor-engine)\n"
        << "Usage:\n"
        << "  valinor-engine --valinor-auto-dry-run [--json] -m <model.gguf> [-md <draft.gguf>]\n"
        << "  valinor-engine -m <model.gguf> [options]\n\n"
        << "Options:\n"
        << "  -m, --model <path>         Path to GGUF model file\n"
        << "  -md, --draft-model <path>  Optional DFlash2 drafter GGUF\n"
        << "  --suffix-draft             Enable always-on zero-VRAM suffix/n-gram drafter\n"
        << "  --spec-draft-n-max <N>     Max draft tree nodes (1..15, default: 15)\n"
        << "  --spec-draft-vocab <path>  Optional binary draft-to-target vocab ID table (.bin)\n"
        << "  --tree-alpha <f>           Speculative DFS tree depth discount alpha (default: 0.7)\n"
        << "  --tree-min-p <f>           Speculative DFS tree min-p pruning threshold (default: 0.02)\n"
        << "  --spec-prefill-evict <N>   Evict drafter DynamicPool lease during prefills >= N tokens\n"
        << "  --spec-skip-prefill-taps   Skip hidden-state taps on non-tail prefill chunks\n"
        << "  --no-spec-skip-prefill-taps Disable skipping non-tail prefill taps\n"
        << "  --ubatch-fit-nkv           Fit prefill ubatch dynamically to live n_kv bucket\n"
        << "  --no-ubatch-fit-nkv        Disable dynamic n_kv-bucketed ubatch fitting\n"
        << "  --dense-host-stream        Enable DENSE_HOST_STREAM (0 MiB WDDM Shared spill on 16 GiB)\n"
        << "  --no-dense-host-stream     Disable DENSE_HOST_STREAM (force ALL_VRAM)\n"
        << "  --host-embed               Place repacked token_embd.weight in GPU-mapped pinned host RAM\n"
        << "  --no-host-embed            Keep token_embd.weight in VRAM\n"
        << "  --host-drafter-fc          Place DFlash2 fc.weight in pinned host RAM (staged during decode tail)\n"
        << "  --no-host-drafter-fc       Keep DFlash2 fc.weight resident in VRAM\n"
        << "  --overflow-ffn-layers <N>  Stream N interleaved overflow FFN layers from pinned host RAM\n"
        << "  --dense-stream-decode <m>  Decode streaming mode: auto | mapped | staged (default: auto)\n"
        << "  -b, --batch-size <N>       Max prefill chunk / batch size\n"
        << "  -ub, --ubatch-size <N>     Max prefill micro-batch size\n"
        << "  --json-schema <file|str>   Constrain generation on GPU via XGrammar JSON Schema\n"
        << "  --valinor-auto <on|off>    Enable or disable Autopilot (default: on)\n"
        << "  --valinor-auto-dry-run     Run pre-HIP hardware probe + Autopilot (~20 ms) and exit\n"
        << "  --json                     Emit Autopilot dry-run output as JSON\n"
        << "  -c, --ctx, --ctx-size <N>  Context length (default: 4096)\n"
        << "  --kv-k, -ctk <dtype>       K cache dtype: f16|fp8|q8|q6|q5|q4 (default: f16)\n"
        << "  --kv-v, -ctv <dtype>       V cache dtype: f16|fp8|q8|q6|q5|q4 (default: f16)\n"
        << "  --no-graphs                Disable static HIP Graph capture\n"
        << "  --tp <N>                   Physical N-GPU tensor parallel (1..N, or env VALINOR_TP)\n"
        << "  --tp-same-gpu <N>          Virtual N-rank TP on 1 GPU (N >= 2)\n"
        << "  --tp-draft-shard <m>       TP-shard multi-layer drafters: auto | on | off (default: auto, n_layers>=3)\n"
        << "  --no-tp-draft-shard        Disable TP drafter sharding (Rank-0-only kill switch)\n"
        << "  --gfx12-native-wmma <m>    RDNA 4 (gfx12) native FP8 WMMA prefill: auto | on | off (default: auto)\n"
        << "  --no-gfx12-native-wmma     Disable gfx12 native WMMA prefill (FP16-unpack kill switch)\n"
        << "  --gfx12-tiled-act <m>      RDNA 4 (gfx12) contiguous-tiled x_fp8 prefill: auto | on | off (default: auto)\n"
        << "  --no-gfx12-tiled-act       Disable gfx12 tiled x_fp8 activation layout (row-major kill switch)\n"
        << "  --tp-q8-prefill-threshold <T> Token threshold for Q8 prefill AllReduce (default: 64, 0=off)\n"
        << "  --shard-weights <csv>      Calibrated asymmetric TP weights (e.g. 0.6,0.4)\n"
        << "  --prompt-ids <csv>         Comma-separated prompt token IDs (e.g. 1,2,3,4)\n"
        << "  --prompt <text>            Prompt text tokenized via GGUF tokenizer\n"
        << "  --max-tokens <N>           Tokens to generate (default: 16)\n"
        << "  --temp <f>                 Sampling temperature (0.0 = deterministic greedy)\n"
        << "  --top-k <N>                Top-K sampling filter\n"
        << "  --top-p <f>                Top-P nucleus filter\n"
        << "  --min-p <f>                Min-P filter\n"
        << "  --seed <u64>               Deterministic Philox RNG seed\n"
        << "  --loop-adapter <path>      Optional standalone looping adapter GGUF\n"
        << "  --loop-count <N>           Layer loop repetitions (default: model/adapter or 1)\n"
        << "  --loop-max-count <N>       Max pre-allocated loop iterations (PerIter/Shared)\n"
        << "  --loop-start <L>           Loop start layer index\n"
        << "  --loop-end <L>             Loop end layer index (exclusive)\n"
        << "  --loop-kv-mode <mode>      shared | per_iter (default: shared)\n"
        << "  --dump-ref <path>          Run greedy decode and save golden parity dump (.json/.bin)\n"
        << "  --parity-check             Run greedy temp=0 parity verifier (exits 0=PASS, 1=FAIL)\n"
        << "  --ref-file <path>          Golden parity dump file (.json or .bin; repeatable)\n"
        << "  --refs <p1,p2,...>         Comma-separated golden parity dumps (single model load batch mode)\n"
        << "  --ref-server <url>         External OpenAI/completion reference server URL\n"
        << "  --max-logit-diff <f>       Max allowed absolute logit difference (default: 0.05)\n"
        << "  --min-cosine <f>           Min allowed logit cosine similarity (default: 0.999)\n"
        << "  --require-logits           Fail --parity-check if ref lacks logits/top_logprobs\n"
        << "  --max-top-logprob-diff <f> Max allowed |logprob| diff for top-K logprobs (default: 0.5)\n"
        << "  --hw-cal                   Run live 512 MiB Read-Only vs D2D Copy + 224 MB H2D GPU calibration\n"
        << "  --hw-cal-json <path>       Export GPU hardware calibration JSON\n"
        << "  --bench                    Run built-in 8-category agentic_v1 decode + prefill + concurrency benchmark\n"
        << "  --bench-quick              Run quick built-in benchmark (8 categories by default; 6 with --legacy)\n"
        << "  --legacy, --bench-legacy   Use exact 6-category legacy_bb6 corpus & weights (ADR-0012) for historical comparison\n"
        << "  --bench-scale <mode>       Benchmark scale: standard | quick | toy\n"
        << "  --bench-max-tokens <N>     Override max decode tokens per benchmark category (default: 2048 agentic_v1, 128/64 --legacy)\n"
        << "  --bench-decode-tokens <N>  Alias for --bench-max-tokens\n"
        << "  --bench-prefill-lens <csv> Cold prefill lengths CSV (default: 1656,6024,11984,23648)\n"
        << "  --bench-raw-prompts        Skip GGUF chat-template prompt wrapping during --bench\n"
        << "  --bench-pure-prefill       Disable drafter tap capture/restore during --bench cold prefill sweep\n"
        << "  --bench-temp <f>           Sampling temperature during --bench (default: 0.0 greedy)\n"
        << "  --bench-seed <u64>         Deterministic Philox RNG seed during --bench (default: 42)\n"
        << "  --bench-concurrency [N]    Run N-slot x 32-step decode_batch bench (default: 8 for --bench, 0 for quick/toy)\n"
        << "  --no-bench-hw-cal          Skip startup 512 MiB read-only + 224 MiB H2D ceiling calibration\n"
        << "  --bench-compare <path>     Compare --bench against baseline JSON and exit 1 on regression\n"
        << "  --bench-max-regress-pct <f> Max allowed regression % for --bench-compare (default: 2.0)\n"
        << "  --bench-json <path>        Export machine-readable benchmark report JSON\n"
        << "  --bench-quants             Run WP-H3 all-33-quant + mixed-quant GPU micro-roofline sweep (~15-20s)\n"
        << "  --bench-quants-json <path> Export --bench-quants report JSON\n"
        << "  --bench-quants-enforce     Exit 1 if --bench-quants Gates A/B/C fail\n"
        << "  --bench-shapes             Run WP 1D.1 RDNA 4 stride-aliasing prefill shape sweep (T=2048)\n"
        << "  --bench-shapes-json <path> Export --bench-shapes report JSON\n"
        << "  --bench-long-ctx           Run WP-H4 Tier-1 512->32K KV decode scaling probe\n"
        << "  --bench-long-ctx-json <p>  Export --bench-long-ctx report JSON\n"
        << "  --bench-long-ctx-enforce   Exit 1 if --bench-long-ctx unified BW+WMMA gate or zero-thrash fails\n"
        << "  --bench-slice              Run 2-layer quant-slice Rule A/B/C roofline probe (T=1, T=16, T=512)\n"
        << "  --l2-flush-mb <N>          Flush N MiB GPU L2/MALL scratch between timed decode iterations (0=off)\n"
        << "  --calibrated-read-gbps <f> Override pre-calibrated sustained GPU read BW (GB/s)\n"
        << "  --profile-roofline         Enable live per-phase GPU/host Roofline Profiler\n"
        << "  --auto-tune                Run live coordinate-descent auto-tuner (0 disk reloads)\n"
        << "  --auto-tune-quick          Use fast mini-probes during --auto-tune\n"
        << "  --auto-tune-dir <dir>      Config directory for tuned-profiles/<sig>.json\n"
        << "  --auto-tune-json <path>    Export machine-readable auto-tune report JSON\n"
        << "  --config-dir <dir>         Alias for --auto-tune-dir (honored by --valinor-auto-dry-run)\n"
        << "  --gemm-split-k <N>         Explicit GEMM split-K override (0 = auto, 1..4)\n";
}

bool parse_args(int argc, char** argv, CliOptions& opts, std::vector<std::string>& raw_args, std::string& err) {
    raw_args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        raw_args.emplace_back(argv[i]);
    }

    auto require_next = [&](int& i, std::string_view flag) -> std::optional<std::string_view> {
        if (i + 1 >= argc) {
            err = "missing value for " + std::string(flag);
            return std::nullopt;
        }
        return std::string_view(argv[++i]);
    };

    auto try_parse_u32 = [&](std::string_view raw, std::string_view flag, uint32_t& out) -> bool {
        if (raw.empty() || raw.front() == '-' || raw.front() == '+') {
            err = "invalid unsigned integer for " + std::string(flag) + ": '" + std::string(raw) + "'";
            return false;
        }
        uint32_t parsed = 0u;
        const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), parsed);
        if (ec != std::errc{} || ptr != raw.data() + raw.size()) {
            err = "invalid or out-of-range uint32 for " + std::string(flag) + ": '" + std::string(raw) + "'";
            return false;
        }
        out = parsed;
        return true;
    };

    auto try_parse_u64 = [&](std::string_view raw, std::string_view flag, uint64_t& out) -> bool {
        if (raw.empty() || raw.front() == '-' || raw.front() == '+') {
            err = "invalid unsigned 64-bit integer for " + std::string(flag) + ": '" + std::string(raw) + "'";
            return false;
        }
        uint64_t parsed = 0u;
        const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), parsed);
        if (ec != std::errc{} || ptr != raw.data() + raw.size()) {
            err = "invalid or out-of-range uint64 for " + std::string(flag) + ": '" + std::string(raw) + "'";
            return false;
        }
        out = parsed;
        return true;
    };

    auto try_parse_i32 = [&](std::string_view raw, std::string_view flag, int32_t& out) -> bool {
        if (raw.empty() || raw.front() == '+') {
            err = "invalid integer for " + std::string(flag) + ": '" + std::string(raw) + "'";
            return false;
        }
        int32_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), parsed);
        if (ec != std::errc{} || ptr != raw.data() + raw.size()) {
            err = "invalid or out-of-range int32 for " + std::string(flag) + ": '" + std::string(raw) + "'";
            return false;
        }
        out = parsed;
        return true;
    };

    auto try_parse_f64 = [&](std::string_view raw, std::string_view flag, double& out) -> bool {
        if (raw.empty() || std::isspace(static_cast<unsigned char>(raw.front()))) {
            err = "invalid floating-point number for " + std::string(flag) + ": '" + std::string(raw) + "'";
            return false;
        }
        const std::string s(raw);
        errno = 0;
        char* end = nullptr;
        const double parsed = std::strtod(s.c_str(), &end);
        if (errno == ERANGE || end != s.c_str() + s.size() || !std::isfinite(parsed)) {
            err = "invalid or out-of-range floating-point number for " + std::string(flag) + ": '" + s + "'";
            return false;
        }
        out = parsed;
        return true;
    };

    auto try_parse_f32 = [&](std::string_view raw, std::string_view flag, float& out) -> bool {
        double d = 0.0;
        if (!try_parse_f64(raw, flag, d) || std::fabs(d) > static_cast<double>(std::numeric_limits<float>::max())) {
            if (err.empty()) {
                err = "out-of-range float for " + std::string(flag) + ": '" + std::string(raw) + "'";
            }
            return false;
        }
        out = static_cast<float>(d);
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return true;
        } else if (arg == "--valinor-auto") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.valinor_auto = (*v != "off" && *v != "0" && *v != "false");
        } else if (arg == "--no-valinor-auto") {
            opts.valinor_auto = false;
        } else if (arg == "--valinor-auto-dry-run") {
            opts.auto_dry_run = true;
        } else if (arg == "--json" || arg == "--valinor-auto-dry-run-json") {
            opts.dry_run_json = true;
        } else if (arg == "-m" || arg == "--model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.model_path = std::filesystem::path(*v);
        } else if (arg == "-md" || arg == "--draft-model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.draft_path = std::filesystem::path(*v);
        } else if (arg == "--ctx" || arg == "-c" || arg == "--ctx-size") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.n_ctx = val;
        } else if (arg == "-b" || arg == "--batch-size" || arg == "-ub" || arg == "--ubatch-size") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.n_ubatch = val;
        } else if (arg == "--kv-k" || arg == "-ctk" || arg == "--cache-type-k") {
            auto v = require_next(i, arg);
            if (!v) return false;
            const auto dt = engine::kernels::parse_kv_dtype(*v);
            if (!engine::kernels::is_valid_kv_dtype(dt)) {
                err = "invalid --kv-k dtype: " + std::string(*v);
                return false;
            }
            opts.kv_k = dt;
        } else if (arg == "--kv-v" || arg == "-ctv" || arg == "--cache-type-v") {
            auto v = require_next(i, arg);
            if (!v) return false;
            const auto dt = engine::kernels::parse_kv_dtype(*v);
            if (!engine::kernels::is_valid_kv_dtype(dt)) {
                err = "invalid --kv-v dtype: " + std::string(*v);
                return false;
            }
            opts.kv_v = dt;
        } else if (arg == "--no-graphs") {
            opts.no_graphs = true;
        } else if (arg == "--tp") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_u32(*v, arg, opts.tp_world_size)) return false;
        } else if (arg == "--tp-same-gpu") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_u32(*v, arg, opts.tp_same_gpu)) return false;
        } else if (arg == "--tp-q8-prefill-threshold") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.tp_q8_prefill_threshold = val;
        } else if (arg == "--tp-draft-shard") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = core::parse_tp_draft_shard_mode(*v);
            if (!m.has_value()) {
                err = "invalid --tp-draft-shard mode: " + std::string(*v) + " (expected auto|on|off)";
                return false;
            }
            opts.tp_draft_shard_mode = *m;
        } else if (arg == "--no-tp-draft-shard") {
            opts.tp_draft_shard_mode = core::TpDraftShardMode::Off;
        } else if (arg == "--gfx12-native-wmma") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = core::parse_gfx12_native_wmma_mode(*v);
            if (!m.has_value()) {
                err = "invalid --gfx12-native-wmma mode: " + std::string(*v) + " (expected auto|on|off)";
                return false;
            }
            opts.gfx12_native_wmma_mode = *m;
        } else if (arg == "--no-gfx12-native-wmma") {
            opts.gfx12_native_wmma_mode = core::Gfx12NativeWmmaMode::Off;
        } else if (arg == "--gfx12-tiled-act") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = core::parse_gfx12_tiled_act_mode(*v);
            if (!m.has_value()) {
                err = "invalid --gfx12-tiled-act mode: " + std::string(*v) + " (expected auto|on|off)";
                return false;
            }
            opts.gfx12_tiled_act_mode = *m;
        } else if (arg == "--no-gfx12-tiled-act") {
            opts.gfx12_tiled_act_mode = core::Gfx12TiledActMode::Off;
        } else if (arg == "--shard-weights") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto w = engine::parse_double_csv(*v);
            if (!w.ok()) {
                err = w.status().to_string();
                return false;
            }
            opts.shard_weights = std::move(w.value());
        } else if (arg == "--prompt-ids") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto ids = engine::parse_token_id_csv(*v);
            if (!ids.ok()) {
                err = ids.status().to_string();
                return false;
            }
            opts.prompt_ids = std::move(ids.value());
        } else if (arg == "--prompt") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.prompt_text = std::string(*v);
        } else if (arg == "--max-tokens" || arg == "-n") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_u32(*v, arg, opts.max_tokens)) return false;
            opts.max_tokens_explicit = true;
        } else if (arg == "--temp") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_f32(*v, arg, opts.temperature)) return false;
        } else if (arg == "--top-k") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_i32(*v, arg, opts.top_k)) return false;
        } else if (arg == "--top-p") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_f32(*v, arg, opts.top_p)) return false;
        } else if (arg == "--min-p") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_f32(*v, arg, opts.min_p)) return false;
        } else if (arg == "--seed") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_u64(*v, arg, opts.seed)) return false;
        } else if (arg == "--loop-adapter") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.loop_adapter_path = std::filesystem::path(*v);
        } else if (arg == "--loop-count") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.loop_count = val;
        } else if (arg == "--loop-max-count") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.loop_max_count = val;
        } else if (arg == "--loop-start") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.loop_start = val;
        } else if (arg == "--loop-end") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.loop_end = val;
        } else if (arg == "--loop-kv-mode") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = engine::parse_loop_kv_mode(*v);
            if (!m.has_value()) {
                err = "invalid --loop-kv-mode: " + std::string(*v);
                return false;
            }
            opts.loop_kv_mode = *m;
        } else if (arg == "--dump-ref") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.dump_ref_file = std::filesystem::path(*v);
        } else if (arg == "--parity-check") {
            opts.parity_check = true;
        } else if (arg == "--ref-file") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.ref_files.emplace_back(*v);
        } else if (arg == "--refs") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto parsed = engine::parse_path_csv(*v);
            if (!parsed.ok()) {
                err = "invalid --refs list: " + parsed.status().message;
                return false;
            }
            for (auto& p : parsed.value()) {
                opts.ref_files.push_back(std::move(p));
            }
        } else if (arg == "--ref-server") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.ref_server_url = std::string(*v);
        } else if (arg == "--max-logit-diff") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_f32(*v, arg, opts.thresholds.max_logit_diff)) return false;
        } else if (arg == "--min-cosine") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_f64(*v, arg, opts.thresholds.min_cosine)) return false;
        } else if (arg == "--require-logits") {
            opts.thresholds.require_logits = true;
        } else if (arg == "--max-top-logprob-diff") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_f32(*v, arg, opts.thresholds.max_top_logprob_diff)) return false;
        } else if (arg == "--suffix-draft") {
            opts.suffix_draft = true;
        } else if (arg == "--spec-draft-n-max") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.spec_draft_n_max          = val;
            opts.spec_draft_n_max_explicit = true;
        } else if (arg == "--spec-draft-vocab") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.spec_draft_vocab_path = std::filesystem::path(*v);
        } else if (arg == "--tree-alpha") {
            auto v = require_next(i, arg);
            if (!v) return false;
            float val = 0.0f;
            if (!try_parse_f32(*v, arg, val)) return false;
            opts.tree_alpha = val;
        } else if (arg == "--tree-min-p") {
            auto v = require_next(i, arg);
            if (!v) return false;
            float val = 0.0f;
            if (!try_parse_f32(*v, arg, val)) return false;
            opts.tree_min_p = val;
        } else if (arg == "--json-schema") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.json_schema_arg = std::string(*v);
        } else if (arg == "--spec-prefill-evict") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.spec_prefill_evict = val;
        } else if (arg == "--spec-skip-prefill-taps") {
            opts.spec_skip_prefill_taps = true;
        } else if (arg == "--no-spec-skip-prefill-taps") {
            opts.spec_skip_prefill_taps = false;
        } else if (arg == "--ubatch-fit-nkv") {
            opts.ubatch_fit_nkv = true;
        } else if (arg == "--no-ubatch-fit-nkv") {
            opts.ubatch_fit_nkv = false;
        } else if (arg == "--dense-host-stream") {
            opts.dense_host_stream = true;
        } else if (arg == "--no-dense-host-stream") {
            opts.dense_host_stream = false;
        } else if (arg == "--host-embed") {
            opts.host_embed = true;
        } else if (arg == "--no-host-embed") {
            opts.host_embed = false;
        } else if (arg == "--host-drafter-fc") {
            opts.host_drafter_fc = true;
        } else if (arg == "--no-host-drafter-fc") {
            opts.host_drafter_fc = false;
        } else if (arg == "--overflow-ffn-layers") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.overflow_ffn_layers = val;
        } else if (arg == "--dense-stream-decode") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto dm = engine::parse_dense_stream_decode_mode(*v);
            if (!dm.has_value()) {
                err = "invalid --dense-stream-decode mode: " + std::string(*v) + " (expected auto|mapped|staged)";
                return false;
            }
            opts.dense_stream_decode = *dm;
        } else if (arg == "--allow-token-mismatch") {
            opts.thresholds.require_exact_tokens = false;
        } else if (arg == "--hw-cal") {
            opts.run_hw_cal = true;
        } else if (arg == "--hw-cal-json") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.run_hw_cal       = true;
            opts.hw_cal_json_path = std::filesystem::path(*v);
        } else if (arg == "--bench") {
            opts.run_bench = true;
        } else if (arg == "--bench-quick") {
            opts.run_bench   = true;
            opts.bench_scale = engine::bench::BenchScale::Quick;
        } else if (arg == "--bench-scale") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto sc = engine::bench::parse_bench_scale(*v);
            if (!sc.has_value()) {
                err = "invalid --bench-scale: " + std::string(*v);
                return false;
            }
            opts.run_bench   = true;
            opts.bench_scale = *sc;
        } else if (arg == "--bench-decode-tokens" || arg == "--bench-max-tokens") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_u32(*v, arg, opts.bench_decode_tokens)) return false;
            opts.bench_decode_tokens_explicit = true;
        } else if (arg == "--bench-prefill-lens") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto lens = engine::bench::parse_prefill_lengths_csv(*v);
            if (!lens.ok()) {
                err = lens.status().to_string();
                return false;
            }
            opts.bench_prefill_lens = std::move(lens.value());
        } else if (arg == "--bench-json") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.bench_json_path = std::filesystem::path(*v);
        } else if (arg == "--bench-raw-prompts") {
            opts.bench_raw_prompts = true;
        } else if (arg == "--bench-pure-prefill") {
            opts.bench_pure_prefill = true;
        } else if (arg == "--legacy" || arg == "--bench-legacy") {
            opts.bench_legacy = true;
        } else if (arg == "--bench-temp") {
            auto v = require_next(i, arg);
            if (!v) return false;
            float val = 0.0f;
            if (!try_parse_f32(*v, arg, val)) return false;
            opts.bench_temp = val;
        } else if (arg == "--bench-seed") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint64_t val = 0u;
            if (!try_parse_u64(*v, arg, val)) return false;
            opts.bench_seed = val;
        } else if (arg == "--bench-concurrency") {
            if (i + 1 < argc) {
                const std::string_view next_sv(argv[i + 1]);
                const bool is_flag = !next_sv.empty() && next_sv.front() == '-';
                if (!is_flag) {
                    uint32_t val = 0u;
                    if (!try_parse_u32(next_sv, arg, val)) return false;
                    opts.bench_concurrency = val;
                    ++i;
                } else {
                    opts.bench_concurrency = 8u;
                }
            } else {
                opts.bench_concurrency = 8u;
            }
        } else if (arg == "--no-bench-hw-cal") {
            opts.no_bench_hw_cal = true;
        } else if (arg == "--bench-compare") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.run_bench          = true;
            opts.bench_compare_path = std::filesystem::path(*v);
        } else if (arg == "--bench-max-regress-pct") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_f64(*v, arg, opts.bench_max_regress_pct)) return false;
        } else if (arg == "--bench-quants") {
            opts.run_bench_quants = true;
        } else if (arg == "--bench-quants-json") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.run_bench_quants       = true;
            opts.bench_quants_json_path = std::filesystem::path(*v);
        } else if (arg == "--bench-quants-enforce") {
            opts.run_bench_quants     = true;
            opts.bench_quants_enforce = true;
        } else if (arg == "--bench-shapes") {
            opts.run_bench_shapes = true;
        } else if (arg == "--bench-shapes-json") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.run_bench_shapes       = true;
            opts.bench_shapes_json_path = std::filesystem::path(*v);
        } else if (arg == "--bench-long-ctx") {
            opts.run_bench_long_ctx = true;
        } else if (arg == "--bench-long-ctx-enforce") {
            opts.run_bench_long_ctx     = true;
            opts.bench_long_ctx_enforce = true;
        } else if (arg == "--bench-long-ctx-json") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.run_bench_long_ctx       = true;
            opts.bench_long_ctx_json_path = std::filesystem::path(*v);
        } else if (arg == "--bench-slice") {
            opts.run_bench_slice = true;
        } else if (arg == "--l2-flush-mb") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.l2_flush_mb = val;
        } else if (arg == "--calibrated-read-gbps") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!try_parse_f64(*v, arg, opts.calibrated_read_gbps)) return false;
        } else if (arg == "--profile-roofline") {
            opts.profile_roofline = true;
        } else if (arg == "--auto-tune") {
            opts.run_auto_tune = true;
        } else if (arg == "--auto-tune-quick") {
            opts.run_auto_tune   = true;
            opts.auto_tune_quick = true;
        } else if (arg == "--auto-tune-dir" || arg == "--config-dir") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.auto_tune_dir = std::filesystem::path(*v);
        } else if (arg == "--auto-tune-json") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.auto_tune_json_path = std::filesystem::path(*v);
        } else if (arg == "--suffix-depth") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.suffix_depth = val;
        } else if (arg == "--gemm-split-k") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t val = 0u;
            if (!try_parse_u32(*v, arg, val)) return false;
            opts.gemm_split_k = val;
        } else if (arg == "--no-suffix-draft") {
            opts.suffix_draft = false;
        } else {
            err = "unrecognized option: " + std::string(arg);
            return false;
        }
    }
    return true;
}

int run_autopilot_dry_run(const CliOptions& opts, const std::vector<std::string>& raw_args) {
    if (opts.model_path.empty()) {
        std::cerr << "[valinor-engine] error: -m <model.gguf> is required for --valinor-auto-dry-run\n";
        return 2;
    }

    const auto t0 = std::chrono::steady_clock::now();
    core::RealEnvProvider env;
    core::RealHwProbe     probe;
    auto hw_res = probe.probe(env);
    if (!hw_res.ok()) {
        std::cerr << "[valinor-engine] hardware probe failed: " << hw_res.status().to_string() << "\n";
        return 1;
    }

    auto model_res = core::read_gguf_summary(opts.model_path);
    if (!model_res.ok()) {
        std::cerr << "[valinor-engine] failed to read model GGUF: " << model_res.status().to_string() << "\n";
        return 1;
    }

    core::AutopilotInput inp{};
    inp.hw         = std::move(hw_res.value());
    inp.model      = std::move(model_res.value());
    inp.overrides  = core::parse_user_overrides(raw_args, env);
    inp.config_dir = opts.auto_tune_dir.empty() ? core::default_config_dir(env) : opts.auto_tune_dir;

    if (!opts.draft_path.empty()) {
        auto dr = core::read_gguf_summary(opts.draft_path);
        if (!dr.ok()) {
            std::cerr << "[valinor-engine] failed to read draft GGUF: " << dr.status().to_string() << "\n";
            return 1;
        }
        inp.drafter = std::move(dr.value());
    }

    const auto plan = core::plan_autopilot(inp);
    const auto t1   = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (opts.dry_run_json || inp.overrides.dry_run_json) {
        std::cout << core::format_autopilot_plan_json(plan) << "\n";
    } else {
        std::cout << core::format_autopilot_plan_text(plan);
        std::cout << "  dry_run_elapsed_ms : " << ms << "\n";
    }
    return 0;
}

core::Result<engine::ParitySample> fetch_ref_from_server(
    const std::string& server_url,
    std::span<const int32_t> prompt_ids,
    uint32_t max_tokens) {
    // Parse scheme://host:port
    std::string url = server_url;
    if (url.rfind("http://", 0) == 0) {
        url = url.substr(7);
    }
    std::string host = url;
    int         port = 80;
    if (const size_t slash = host.find('/'); slash != std::string::npos) {
        host = host.substr(0, slash);
    }
    if (const size_t colon = host.rfind(':'); colon != std::string::npos) {
        const std::string port_s = host.substr(colon + 1);
        uint32_t parsed_port = 0u;
        const auto [ptr, ec] = std::from_chars(port_s.data(), port_s.data() + port_s.size(), parsed_port);
        if (ec != std::errc{} || ptr != port_s.data() + port_s.size() || parsed_port == 0u || parsed_port > 65535u) {
            return core::Status::Error(
                core::ErrorCode::InvalidArgument,
                "invalid port in --ref-server URL: '" + server_url + "'");
        }
        port = static_cast<int>(parsed_port);
        host = host.substr(0, colon);
    }

    httplib::Client cli(host, port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(60);

    nlohmann::json body;
    body["prompt"]        = std::vector<int32_t>(prompt_ids.begin(), prompt_ids.end());
    body["n_predict"]     = max_tokens;
    body["temperature"]   = 0.0;
    body["top_k"]         = 1;
    body["return_tokens"] = true;
    body["n_probs"]       = 16;

    auto res = cli.Post("/completion", body.dump(), "application/json");
    if (!res) {
        return core::Status::Error(
            core::ErrorCode::IoError,
            "failed to connect to reference server at " + server_url);
    }
    if (res->status != 200) {
        return core::Status::Error(
            core::ErrorCode::IoError,
            "reference server returned HTTP " + std::to_string(res->status));
    }
    auto j = nlohmann::json::parse(res->body, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return core::Status::Error(core::ErrorCode::CorruptFormat, "invalid JSON from reference server");
    }

    engine::ParitySample ref{};
    ref.prompt_tokens.assign(prompt_ids.begin(), prompt_ids.end());
    if (j.contains("tokens") && j["tokens"].is_array()) {
        ref.generated_tokens = j["tokens"].get<std::vector<int32_t>>();
    } else if (j.contains("generated_tokens") && j["generated_tokens"].is_array()) {
        ref.generated_tokens = j["generated_tokens"].get<std::vector<int32_t>>();
    } else {
        return core::Status::Error(
            core::ErrorCode::CorruptFormat,
            "reference server response missing 'tokens' array");
    }
    if (j.contains("first_step_logits") && j["first_step_logits"].is_array()) {
        ref.first_step_logits = j["first_step_logits"].get<std::vector<float>>();
    }
    if (j.contains("completion_probabilities") &&
        j["completion_probabilities"].is_array() &&
        !j["completion_probabilities"].empty() &&
        j["completion_probabilities"][0].is_object() &&
        j["completion_probabilities"][0].contains("top_logprobs") &&
        j["completion_probabilities"][0]["top_logprobs"].is_array()) {
        for (const auto& item : j["completion_probabilities"][0]["top_logprobs"]) {
            if (item.is_object() &&
                item.contains("id") && item["id"].is_number_integer() &&
                item.contains("logprob") && item["logprob"].is_number()) {
                ref.first_step_top_logprobs.push_back(engine::TopLogprobEntry{
                    item["id"].get<int32_t>(),
                    item["logprob"].get<float>(),
                });
            }
        }
    }
    return ref;
}

core::Result<std::vector<std::string>> load_vocab_tokens_from_gguf(const std::filesystem::path& model_path) {
    core::RealFileSystem io;
    core::GgufReadOptions opts{};
    opts.skip_large_arrays      = false;
    opts.validate_tensor_bounds = false;
    auto gguf_res = core::read_gguf_sharded(model_path, opts, &io);
    if (!gguf_res.ok()) {
        return gguf_res.status();
    }
    const auto& gguf = gguf_res.value();
    if (!gguf.shards.empty()) {
        for (const auto& [k, v] : gguf.shards[0].kv) {
            if (k.size() >= 7u && k.compare(k.size() - 7u, 7u, ".tokens") == 0) {
                if (const auto* arr = v.as_array(); arr != nullptr && !arr->elements.empty()) {
                    std::vector<std::string> vocab;
                    vocab.reserve(arr->elements.size());
                    for (const auto& elem : arr->elements) {
                        if (auto sv = elem.as_string(); sv.has_value()) {
                            vocab.emplace_back(*sv);
                        } else {
                            vocab.emplace_back();
                        }
                    }
                    return vocab;
                }
            }
        }
    }
    return core::Status::Error(core::ErrorCode::NotFound, "GGUF missing tokenizer .tokens array");
}

std::string resolve_json_schema_text(const std::string& arg) {
    std::error_code ec;
    const std::filesystem::path p(arg);
    if (std::filesystem::exists(p, ec) && std::filesystem::is_regular_file(p, ec)) {
        std::ifstream ifs(p, std::ios::binary);
        if (ifs) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    return arg;
}

core::Result<engine::ParitySample> run_generation(
    engine::IModelRunner& runner,
    std::span<const int32_t> prompt_ids,
    uint32_t max_tokens,
    const engine::SamplingConfig& sampling,
    bool capture_logits,
    bool use_muse_high_level,
    bool use_prefix_cache = true) {
    engine::ParitySample out{};
    out.model_name = runner.spec().model_name;
    out.prompt_tokens.assign(prompt_ids.begin(), prompt_ids.end());

    if (use_muse_high_level && runner.is_gpu_runner()) {
        engine::IModelRunner::SimpleGenerateOptions gopts{};
        gopts.seq_id           = 0u;
        gopts.prompt_tokens    = prompt_ids;
        gopts.max_tokens       = max_tokens;
        gopts.sampling         = sampling;
        gopts.use_prefix_cache = use_prefix_cache;
        gopts.stop_on_eos      = (runner.grammar_matcher() != nullptr);
        if (capture_logits) {
            // Capture step-0 (prefill) logits on the very first emitted token before any
            // speculative verify_tree / decode_step overwrites last_logits_f32_!
            gopts.on_token = [&](int32_t) -> bool {
                if (out.first_step_logits.empty()) {
                    auto lg = runner.get_last_logits_f32();
                    if (lg.ok()) {
                        out.first_step_logits = std::move(lg.value());
                    }
                }
                return true;
            };
        }
        auto gr = runner.generate_simple(gopts);
        if (!gr.ok()) {
            return gr.status();
        }
        out.generated_tokens = std::move(gr.value().tokens);
        if (capture_logits && out.first_step_logits.empty()) {
            auto lg = runner.get_last_logits_f32();
            if (lg.ok()) {
                out.first_step_logits = std::move(lg.value());
            }
        }
        return out;
    }

    engine::ForwardRequest pre_req{};
    pre_req.seq_id           = 0u;
    pre_req.tokens           = prompt_ids;
    pre_req.sampling         = sampling;
    pre_req.use_prefix_cache = use_prefix_cache;

    auto pre_res = runner.prefill(pre_req);
    if (!pre_res.ok()) {
        return pre_res.status();
    }

    if (capture_logits) {
        auto lg = runner.get_last_logits_f32();
        if (!lg.ok()) {
            return lg.status();
        }
        out.first_step_logits = std::move(lg.value());
    }

    if (max_tokens == 0u) {
        return out;
    }

    int32_t cur_tok = pre_res.value().next_token;
    out.generated_tokens.push_back(cur_tok);

    engine::SamplingConfig dec_sampling = sampling;
    for (uint32_t step = 1u; step < max_tokens; ++step) {
        dec_sampling.rng_counter = sampling.rng_counter + step;
        engine::ForwardRequest dec_req{};
        dec_req.seq_id           = 0u;
        dec_req.tokens           = std::span<const int32_t>(&cur_tok, 1u);
        dec_req.sampling         = dec_sampling;
        dec_req.use_prefix_cache = use_prefix_cache;

        auto dec_res = runner.decode_step(dec_req);
        if (!dec_res.ok()) {
            return dec_res.status();
        }
        cur_tok = dec_res.value().next_token;
        out.generated_tokens.push_back(cur_tok);
    }

    return out;
}

engine::kernels::KvDtype map_core_kv_dtype(core::KvDtype dt) noexcept {
    switch (dt) {
        case core::KvDtype::F16: return engine::kernels::KvDtype::F16;
        case core::KvDtype::Fp8: return engine::kernels::KvDtype::Fp8;
        case core::KvDtype::Q8:  return engine::kernels::KvDtype::Q8;
        case core::KvDtype::Q6:  return engine::kernels::KvDtype::Q6;
        case core::KvDtype::Q5:  return engine::kernels::KvDtype::Q5;
        case core::KvDtype::Q4:  return engine::kernels::KvDtype::Q4;
    }
    return engine::kernels::KvDtype::F16;
}

std::string bench_to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string bench_preprocess_jinja_template(std::string_view raw) {
    // 1. Strip HuggingFace {%[-]? generation [-]?%} / {%[-]? endgeneration [-]?%} tags cleanly (zero regex).
    std::string s1;
    s1.reserve(raw.size());
    size_t pos = 0u;
    while (pos < raw.size()) {
        const size_t open = raw.find("{%", pos);
        if (open == std::string_view::npos) {
            s1.append(raw.substr(pos));
            break;
        }
        const size_t close = raw.find("%}", open + 2u);
        if (close == std::string_view::npos) {
            s1.append(raw.substr(pos));
            break;
        }
        std::string_view inner = raw.substr(open + 2u, close - (open + 2u));
        bool strip_left = false;
        if (!inner.empty() && inner.front() == '-') {
            strip_left = true;
            inner.remove_prefix(1u);
        }
        bool strip_right = false;
        if (!inner.empty() && inner.back() == '-') {
            strip_right = true;
            inner.remove_suffix(1u);
        }
        while (!inner.empty() && std::isspace(static_cast<unsigned char>(inner.front()))) inner.remove_prefix(1u);
        while (!inner.empty() && std::isspace(static_cast<unsigned char>(inner.back()))) inner.remove_suffix(1u);
        if (inner == "generation" || inner == "endgeneration") {
            std::string_view before = raw.substr(pos, open - pos);
            if (strip_left) {
                while (!before.empty() && std::isspace(static_cast<unsigned char>(before.back()))) before.remove_suffix(1u);
            }
            s1.append(before);
            pos = close + 2u;
            if (strip_right) {
                while (pos < raw.size() && std::isspace(static_cast<unsigned char>(raw[pos]))) ++pos;
            }
            continue;
        }
        s1.append(raw.substr(pos, (close + 2u) - pos));
        pos = close + 2u;
    }

    // 2. Rewrite `EXPR is [not] sameas (false|true|none)` cleanly via linear scan.
    struct SameasPat {
        std::string_view needle;
        const char*      prefix;
        const char*      mid;
        const char*      suffix;
    };
    static constexpr SameasPat kPats[] = {
        {" is not sameas false", "(", " is not boolean or ", ")"},
        {" is sameas false",     "(", " is boolean and not ", ")"},
        {" is not sameas true",  "(", " is not boolean or not ", ")"},
        {" is sameas true",      "(", " is boolean and ", ")"},
        {" is not sameas none",  "(", " is not none", ")"},
        {" is sameas none",      "(", " is none", ")"},
    };
    std::string cur = std::move(s1);
    for (const auto& pat : kPats) {
        std::string next;
        next.reserve(cur.size() + 32u);
        size_t p = 0u;
        while (p < cur.size()) {
            const size_t hit = cur.find(pat.needle, p);
            if (hit == std::string::npos) {
                next.append(cur, p, std::string::npos);
                break;
            }
            size_t expr_end = hit;
            while (expr_end > p && cur[expr_end - 1u] == ' ') --expr_end;
            size_t expr_start = expr_end;
            while (expr_start > p) {
                const char ch = cur[expr_start - 1u];
                const unsigned char uch = static_cast<unsigned char>(ch);
                if (std::isalnum(uch) == 0 && ch != '_' && ch != '.') break;
                --expr_start;
            }
            if (expr_start < expr_end) {
                next.append(cur, p, expr_start - p);
                const std::string_view expr(cur.data() + expr_start, expr_end - expr_start);
                next.append(pat.prefix);
                next.append(expr);
                next.append(pat.mid);
                if (pat.needle.find("none") == std::string_view::npos) {
                    next.append(expr);
                }
                next.append(pat.suffix);
            } else {
                next.append(cur, p, hit - p);
                next.append(pat.needle);
            }
            p = hit + pat.needle.size();
        }
        cur = std::move(next);
    }
    return cur;
}

engine::bench::ConversationFormatFn make_bench_chat_conversation_formatter(
    const engine::vocab::Tokenizer& tok,
    std::string_view                reasoning_effort = {}) {
    if (tok.chat_template().empty()) {
        return {};
    }
    const std::string bos_str =
        (tok.bos_token_id() >= 0) ? std::string(tok.token_text(tok.bos_token_id())) : std::string{};
    const std::string eos_str =
        (tok.eos_token_id() >= 0) ? std::string(tok.token_text(tok.eos_token_id())) : std::string{};

    std::shared_ptr<minja::TemplateNode> root;
    try {
        const std::string processed = bench_preprocess_jinja_template(tok.chat_template());
        root = minja::Parser::parse(processed, minja::Options{
            /* .trim_blocks = */ true,
            /* .lstrip_blocks = */ true,
            /* .keep_trailing_newline = */ false,
        });
    } catch (const std::exception& ex) {
        std::cerr << "[valinor-engine] warning: failed parsing GGUF chat_template for --bench ("
                  << ex.what() << "); falling back to raw prompts\n";
        return {};
    }

    // Fixed UTC timestamp keeps strftime_now() 100% deterministic across back-to-back A/B runs.
    constexpr int64_t kBenchDeterministicEpochSec = 1772000000LL;
    const std::string effort_str(reasoning_effort);
    return [root = std::move(root), bos_str, eos_str, effort_str](
               std::string_view /*category*/,
               const std::vector<engine::bench::BenchChatMessage>& messages) -> std::string {
        try {
            nlohmann::ordered_json vars = nlohmann::ordered_json::object();
            nlohmann::ordered_json arr  = nlohmann::ordered_json::array();
            for (const auto& m : messages) {
                arr.push_back({{"role", m.role}, {"content", m.content}});
            }
            vars["messages"]              = std::move(arr);
            vars["add_generation_prompt"] = true;
            vars["bos_token"]             = bos_str;
            vars["eos_token"]             = eos_str;
            if (!effort_str.empty()) {
                vars["reasoning_effort"] = effort_str;
            }

            auto ctx = minja::Context::make(std::move(vars));
            ctx->set("replace", minja::Value::callable(
                [](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) -> minja::Value {
                    if (args.args.size() < 3u) {
                        throw std::runtime_error("replace filter requires (text, old, new)");
                    }
                    std::string str        = args.args[0].to_str();
                    const std::string from = args.args[1].to_str();
                    const std::string to   = args.args[2].to_str();
                    int64_t max_repl       = -1;
                    if (args.args.size() >= 4u && !args.args[3].is_null()) {
                        max_repl = args.args[3].get<int64_t>();
                    }
                    if (from.empty()) return minja::Value(str);
                    size_t p = 0u;
                    while ((p = str.find(from, p)) != std::string::npos) {
                        if (max_repl == 0) break;
                        str.replace(p, from.size(), to);
                        p += to.size();
                        if (max_repl > 0) --max_repl;
                    }
                    return minja::Value(str);
                }));
            ctx->set("unique", minja::Value::callable(
                [](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) -> minja::Value {
                    if (args.args.empty() || !args.args[0].is_array()) {
                        throw std::runtime_error("unique: iterable required");
                    }
                    const auto& items = args.args[0];
                    const bool case_sensitive =
                        args.has_named("case_sensitive") && args.get_named("case_sensitive").to_bool();
                    std::unordered_set<std::string> seen;
                    auto result = minja::Value::array();
                    for (size_t i = 0u, n = items.size(); i < n; ++i) {
                        const auto& item = items.at(i);
                        std::string key  = item.is_string() ? item.get<std::string>() : item.dump();
                        if (!case_sensitive && item.is_string()) key = bench_to_lower_ascii(key);
                        if (seen.insert(key).second) result.push_back(item);
                    }
                    return result;
                }));
            ctx->set("sort", minja::Value::callable(
                [](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) -> minja::Value {
                    if (args.args.empty() || !args.args[0].is_array()) {
                        throw std::runtime_error("sort: iterable required");
                    }
                    const auto& items = args.args[0];
                    const bool reverse =
                        args.has_named("reverse") && args.get_named("reverse").to_bool();
                    const bool case_sensitive =
                        args.has_named("case_sensitive") && args.get_named("case_sensitive").to_bool();
                    std::string attr;
                    if (args.has_named("attribute") && args.get_named("attribute").is_string()) {
                        attr = args.get_named("attribute").get<std::string>();
                    }
                    struct Entry {
                        minja::Value val;
                        std::string  key;
                    };
                    std::vector<Entry> vec;
                    vec.reserve(items.size());
                    for (size_t i = 0u, n = items.size(); i < n; ++i) {
                        minja::Value item = items.at(i);
                        minja::Value k    = attr.empty() ? item : item.get(minja::Value(attr));
                        std::string ks    = k.to_str();
                        if (!case_sensitive) ks = bench_to_lower_ascii(ks);
                        vec.push_back(Entry{item, std::move(ks)});
                    }
                    std::stable_sort(vec.begin(), vec.end(), [&](const Entry& a, const Entry& b) {
                        return reverse ? (a.key > b.key) : (a.key < b.key);
                    });
                    auto result = minja::Value::array();
                    for (auto& e : vec) result.push_back(std::move(e.val));
                    return result;
                }));
            ctx->set("strftime_now", minja::Value::callable(
                [](const std::shared_ptr<minja::Context>&, minja::ArgumentsValue& args) -> minja::Value {
                    const std::string fmt =
                        (!args.args.empty() && args.args[0].is_string())
                            ? args.args[0].get<std::string>()
                            : std::string("%Y-%m-%d");
                    const std::time_t tt = static_cast<std::time_t>(kBenchDeterministicEpochSec);
                    std::tm tm_buf{};
#if defined(_WIN32)
                    gmtime_s(&tm_buf, &tt);
#else
                    gmtime_r(&tt, &tm_buf);
#endif
                    char out[256]{};
                    const size_t n = std::strftime(out, sizeof(out), fmt.c_str(), &tm_buf);
                    return minja::Value(std::string(out, n));
                }));
            return root->render(ctx);
        } catch (const std::exception& ex) {
            std::cerr << "[valinor-engine] warning: chat_template render failed during --bench ("
                      << ex.what() << "); falling back to raw prompt\n";
            return {};
        }
    };
}

} // namespace

int main(int argc, char** argv) {
    CliOptions               opts{};
    std::vector<std::string> raw_args;
    std::string              parse_err;
    if (!parse_args(argc, argv, opts, raw_args, parse_err)) {
        (void)core::log_diag_error(
            "engine",
            "cli",
            "Invalid command-line argument",
            parse_err,
            "Run 'valinor-engine --help' to inspect valid flags and numeric ranges.");
        return 2;
    }
    if (opts.show_help || argc == 1) {
        print_usage();
        return 0;
    }

    if (opts.auto_dry_run) {
        return run_autopilot_dry_run(opts, raw_args);
    }

#if defined(_WIN32)
    ScopedWinTimerPeriod win_timer_guard(1u);
#endif

    if (opts.run_hw_cal) {
        auto cal_devs = engine::runtime::query_hip_device_info();
        if (!cal_devs.ok()) {
            std::cerr << "[valinor-engine] --hw-cal HIP device query failed: "
                      << cal_devs.status().to_string() << "\n";
            return 1;
        }
        std::vector<int> target_ids;
        for (const auto& d : cal_devs.value()) {
            if (d.wave32_valid && core::is_m1_supported_gpu_arch(d.arch) && !d.is_integrated) {
                target_ids.push_back(d.device_id);
            }
        }
        if (target_ids.empty()) {
            auto pref_res = engine::runtime::select_preferred_hip_device(cal_devs.value());
            if (!pref_res.ok()) {
                std::cerr << "[valinor-engine] --hw-cal no supported Wave32 GPU found: "
                          << pref_res.status().to_string() << "\n";
                return 1;
            }
            target_ids.push_back(pref_res.value());
        }

        nlohmann::json root = nlohmann::json::object();
        nlohmann::json gpus_json = nlohmann::json::array();
        for (int dev_id : target_ids) {
            auto bw_res = engine::runtime::measure_gpu_bandwidth_512_mib(dev_id, 2u, 7u);
            if (!bw_res.ok()) {
                std::cerr << "[valinor-engine] --hw-cal GPU " << dev_id << " failed: "
                          << bw_res.status().to_string() << "\n";
                return 1;
            }
            const auto& bw = bw_res.value();
            std::cout << "[hw-cal] GPU " << bw.device_id << ": " << bw.name
                      << " (" << bw.gcn_arch_name << ")\n"
                      << "  read_only_512_mib_gbps : " << bw.read_only_512_mib_gbps
                      << " GB/s (median " << bw.read_median_ms << " ms for "
                      << (bw.read_buffer_bytes >> 20u) << " MiB)\n"
                      << "  d2d_copy_512_mib_gbps  : " << bw.d2d_copy_512_mib_gbps
                      << " GB/s (median " << bw.copy_median_ms << " ms for 2x"
                      << (bw.copy_buffer_bytes >> 20u) << " MiB)\n"
                      << "  pcie_h2d_224_mib_gbps  : " << bw.pcie_h2d_224_mib_gbps
                      << " GB/s (median " << bw.h2d_median_ms << " ms for "
                      << (static_cast<double>(bw.h2d_buffer_bytes) / (1024.0 * 1024.0)) << " MiB)\n";
            gpus_json.push_back({
                {"device_id", bw.device_id},
                {"name", bw.name},
                {"gcn_arch_name", bw.gcn_arch_name},
                {"read_buffer_bytes", bw.read_buffer_bytes},
                {"copy_buffer_bytes", bw.copy_buffer_bytes},
                {"h2d_buffer_bytes", bw.h2d_buffer_bytes},
                {"read_only_512_mib_gbps", bw.read_only_512_mib_gbps},
                {"calibrated_sustained_read_gbps", bw.read_only_512_mib_gbps},
                {"d2d_copy_512_mib_gbps", bw.d2d_copy_512_mib_gbps},
                {"pcie_h2d_224_mib_gbps", bw.pcie_h2d_224_mib_gbps},
                {"read_median_ms", bw.read_median_ms},
                {"copy_median_ms", bw.copy_median_ms},
                {"h2d_median_ms", bw.h2d_median_ms},
            });
        }
        if (!gpus_json.empty()) {
            root["read_only_512_mib_gbps"]         = gpus_json[0]["read_only_512_mib_gbps"];
            root["calibrated_sustained_read_gbps"] = gpus_json[0]["read_only_512_mib_gbps"];
            root["d2d_copy_512_mib_gbps"]          = gpus_json[0]["d2d_copy_512_mib_gbps"];
            root["pcie_h2d_224_mib_gbps"]          = gpus_json[0]["pcie_h2d_224_mib_gbps"];
        }
        root["gpus"] = std::move(gpus_json);

        if (!opts.hw_cal_json_path.empty()) {
            core::RealFileSystem io;
            const std::string jtext = root.dump(2) + "\n";
            if (auto st = io.write_all(
                    opts.hw_cal_json_path,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(jtext.data()), jtext.size())); !st.ok()) {
                std::cerr << "[valinor-engine] failed writing --hw-cal-json: " << st.to_string() << "\n";
                return 1;
            }
        } else if (opts.dry_run_json) {
            std::cout << root.dump(2) << "\n";
        }
        if (opts.model_path.empty() && !opts.run_bench_quants && !opts.run_bench_shapes) {
            return 0;
        }
    }

    auto resolve_bench_gfx12_wmma = [&]() -> bool {
        core::RealEnvProvider env_b;
        bool on = true;
        if (auto vgw = env_b.get("VALINOR_GFX12_NATIVE_WMMA"); vgw.has_value()) {
            if (auto m = core::parse_gfx12_native_wmma_mode(*vgw); m.has_value() && *m != core::Gfx12NativeWmmaMode::Auto) {
                on = (*m == core::Gfx12NativeWmmaMode::On);
            }
        }
        if (opts.gfx12_native_wmma_mode.has_value() && *opts.gfx12_native_wmma_mode != core::Gfx12NativeWmmaMode::Auto) {
            on = (*opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::On);
        }
        return on;
    };
    auto resolve_bench_gfx12_tiled = [&]() -> bool {
        core::RealEnvProvider env_b;
        bool on = true;
        if (auto vta = env_b.get("VALINOR_GFX12_TILED_ACT"); vta.has_value()) {
            if (auto m = core::parse_gfx12_tiled_act_mode(*vta); m.has_value() && *m != core::Gfx12TiledActMode::Auto) {
                on = (*m == core::Gfx12TiledActMode::On);
            }
        }
        if (opts.gfx12_tiled_act_mode.has_value() && *opts.gfx12_tiled_act_mode != core::Gfx12TiledActMode::Auto) {
            on = (*opts.gfx12_tiled_act_mode == core::Gfx12TiledActMode::On);
        }
        return on;
    };

    if (opts.run_bench_quants) {
        engine::bench::QuantBenchConfig qcfg{};
        qcfg.l2_flush_mb        = opts.l2_flush_mb.value_or(128u);
        qcfg.gfx12_wmma_on      = resolve_bench_gfx12_wmma();
        qcfg.gfx12_tiled_act_on = resolve_bench_gfx12_tiled();
        auto qres = engine::bench::run_quant_micro_roofline_bench(qcfg);
        if (!qres.ok()) {
            std::cerr << "[valinor-engine] --bench-quants failed: " << qres.status().to_string() << "\n";
            return 1;
        }
        const auto& qrep = qres.value();
        std::cout << engine::bench::format_quant_bench_text(qrep);
        if (!opts.bench_quants_json_path.empty()) {
            core::RealFileSystem io;
            if (opts.bench_quants_json_path.has_parent_path() && !opts.bench_quants_json_path.parent_path().empty()) {
                (void)io.create_directories(opts.bench_quants_json_path.parent_path());
            }
            const std::string jtext = engine::bench::quant_bench_report_to_json(qrep) + "\n";
            if (auto st = io.write_all(
                    opts.bench_quants_json_path,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(jtext.data()), jtext.size())); !st.ok()) {
                std::cerr << "[valinor-engine] failed writing --bench-quants-json: " << st.to_string() << "\n";
                return 1;
            }
        }
        if (opts.bench_quants_enforce && !qrep.gates.all_passed) {
            return 1;
        }
        if (opts.model_path.empty() && !opts.run_bench_shapes) {
            return 0;
        }
    }

    if (opts.run_bench_shapes) {
        engine::bench::ShapeBenchConfig scfg{};
        scfg.gfx12_wmma_on      = resolve_bench_gfx12_wmma();
        scfg.gfx12_tiled_act_on = resolve_bench_gfx12_tiled();
        auto sres = engine::bench::run_shape_aliasing_bench(scfg);
        if (!sres.ok()) {
            std::cerr << "[valinor-engine] --bench-shapes failed: " << sres.status().to_string() << "\n";
            return 1;
        }
        const auto& srep = sres.value();
        std::cout << engine::bench::format_shape_bench_text(srep);
        if (!opts.bench_shapes_json_path.empty()) {
            core::RealFileSystem io;
            if (opts.bench_shapes_json_path.has_parent_path() && !opts.bench_shapes_json_path.parent_path().empty()) {
                (void)io.create_directories(opts.bench_shapes_json_path.parent_path());
            }
            const std::string jtext = engine::bench::shape_bench_report_to_json(srep) + "\n";
            if (auto st = io.write_all(
                    opts.bench_shapes_json_path,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(jtext.data()), jtext.size())); !st.ok()) {
                std::cerr << "[valinor-engine] failed writing --bench-shapes-json: " << st.to_string() << "\n";
                return 1;
            }
        }
        if (opts.model_path.empty()) {
            return 0;
        }
    }

    if (opts.model_path.empty()) {
        std::cerr << "[valinor-engine] error: -m <model.gguf> is required\n";
        return 2;
    }

    // Select preferred GPU device
    int device_id = 0;
    core::GpuArch gpu_arch = core::GpuArch::Unknown;
    auto devs = engine::runtime::query_hip_device_info();
    if (!devs.ok()) {
        std::cerr << "[valinor-engine] HIP device query failed: " << devs.status().to_string() << "\n";
        return 1;
    }
    auto pref = engine::runtime::select_preferred_hip_device(devs.value());
    if (!pref.ok()) {
        std::cerr << "[valinor-engine] no supported Wave32 GPU found: " << pref.status().to_string() << "\n";
        return 1;
    }
    device_id = pref.value();
    for (const auto& d : devs.value()) {
        if (d.device_id == device_id) {
            gpu_arch = d.arch;
            break;
        }
    }

    // Load optional reference dump(s) upfront (fail fast before multi-GB model load; single load for --refs batch mode)
    struct LoadedRef {
        std::filesystem::path path;
        engine::ParitySample  sample;
    };
    std::vector<LoadedRef> ref_samples;
    uint32_t               max_ref_needed_ctx = 0u;
    if (opts.parity_check && !opts.ref_files.empty()) {
        ref_samples.reserve(opts.ref_files.size());
        for (const auto& rf : opts.ref_files) {
            auto r = engine::load_parity_dump(rf);
            if (!r.ok()) {
                std::cerr << "[valinor-engine] failed to load ref '" << rf.string()
                          << "': " << r.status().to_string() << "\n";
                return 1;
            }
            const auto& s = r.value();
            const uint32_t needed = static_cast<uint32_t>(
                s.prompt_tokens.size() + s.generated_tokens.size() + 64u);
            if (needed > max_ref_needed_ctx) {
                max_ref_needed_ctx = needed;
            }
            ref_samples.push_back(LoadedRef{rf, std::move(r.value())});
        }
        if (ref_samples.size() == 1u) {
            if (opts.prompt_ids.empty() && !ref_samples[0].sample.prompt_tokens.empty()) {
                opts.prompt_ids = ref_samples[0].sample.prompt_tokens;
            }
            if (!ref_samples[0].sample.generated_tokens.empty()) {
                opts.max_tokens = static_cast<uint32_t>(ref_samples[0].sample.generated_tokens.size());
            }
        }
    }

    if (opts.prompt_ids.empty() && !opts.prompt_text.empty()) {
        auto tr = engine::vocab::Tokenizer::load_from_gguf_path(opts.model_path);
        if (!tr.ok()) {
            std::cerr << "[valinor-engine] failed loading tokenizer for --prompt: " << tr.status().to_string() << "\n";
            return 1;
        }
        auto enc = tr.value().encode(opts.prompt_text, engine::vocab::EncodeOptions{true, false, false});
        if (!enc.ok() || enc.value().empty()) {
            std::cerr << "[valinor-engine] failed encoding --prompt text\n";
            return 1;
        }
        opts.prompt_ids = std::move(enc.value());
    }
    if (opts.prompt_ids.empty()) {
        opts.prompt_ids = {1, 2, 3, 4};
    }

    auto runner_res = engine::ModelRegistry::global().create_for_gguf(opts.model_path);
    if (!runner_res.ok()) {
        std::cerr << "[valinor-engine] runner lookup failed: " << runner_res.status().to_string() << "\n";
        return 1;
    }
    auto runner = std::move(runner_res.value());

    engine::EngineLoadConfig lcfg{};
    lcfg.model_path               = opts.model_path;
    lcfg.max_ctx                  = opts.n_ctx.value_or(4096u);
    if (!opts.n_ctx.has_value() && max_ref_needed_ctx > lcfg.max_ctx) {
        lcfg.max_ctx = ((max_ref_needed_ctx + 63u) / 64u) * 64u;
    }
    lcfg.max_prefill_chunk        = opts.n_ubatch.value_or(512u);
    lcfg.kv_k_dtype               = opts.kv_k.value_or(engine::kernels::KvDtype::F16);
    lcfg.kv_v_dtype               = opts.kv_v.value_or(engine::kernels::KvDtype::F16);
    lcfg.enable_graphs            = !opts.no_graphs;
    lcfg.capture_full_logits      = opts.parity_check || !opts.dump_ref_file.empty();
    lcfg.host_embed               = opts.host_embed.value_or(false);
    lcfg.overflow_ffn_layers      = opts.overflow_ffn_layers.value_or(0u);
    lcfg.dense_stream_decode_mode = opts.dense_stream_decode;
    lcfg.ubatch_fit_nkv           = opts.ubatch_fit_nkv.value_or(false);
    lcfg.spec_skip_prefill_taps   = opts.spec_skip_prefill_taps.value_or(false);
    lcfg.spec_prefill_evict_tokens = opts.spec_prefill_evict.value_or(0u);
    {
        core::RealEnvProvider env_q8;
        if (opts.tp_q8_prefill_threshold.has_value()) {
            lcfg.tp_q8_prefill_threshold = *opts.tp_q8_prefill_threshold;
        } else if (env_q8.is_set("VALINOR_TP_Q8_PREFILL_THRESHOLD")) {
            const int64_t ev = env_q8.get_int("VALINOR_TP_Q8_PREFILL_THRESHOLD", 64);
            lcfg.tp_q8_prefill_threshold = static_cast<uint32_t>(std::max<int64_t>(0, ev));
        }
        // Resolve RDNA 4 (gfx12) native FP8 WMMA prefill (CLI > Env > Autopilot > GPU arch auto)
        const bool default_g12 = (gpu_arch == core::GpuArch::Gfx12);
        lcfg.gfx12_native_wmma = default_g12;
        if (auto vgw = env_q8.get("VALINOR_GFX12_NATIVE_WMMA"); vgw.has_value()) {
            if (auto m = core::parse_gfx12_native_wmma_mode(*vgw); m.has_value()) {
                lcfg.gfx12_native_wmma = (*m == core::Gfx12NativeWmmaMode::Auto)
                                             ? default_g12
                                             : (*m == core::Gfx12NativeWmmaMode::On);
            }
        }
        if (opts.gfx12_native_wmma_mode.has_value()) {
            lcfg.gfx12_native_wmma = (*opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::Auto)
                                         ? default_g12
                                         : (*opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::On);
        }
        // Resolve RDNA 4 (gfx12) contiguous-tiled x_fp8 activation layout (CLI > Env > Autopilot > arch auto)
        const bool default_tiled = default_g12 && lcfg.gfx12_native_wmma;
        lcfg.gfx12_tiled_act = default_tiled;
        if (auto vta = env_q8.get("VALINOR_GFX12_TILED_ACT"); vta.has_value()) {
            if (auto m = core::parse_gfx12_tiled_act_mode(*vta); m.has_value()) {
                lcfg.gfx12_tiled_act = (*m == core::Gfx12TiledActMode::Auto)
                                           ? default_tiled
                                           : (*m == core::Gfx12TiledActMode::On);
            }
        }
        if (opts.gfx12_tiled_act_mode.has_value()) {
            lcfg.gfx12_tiled_act = (*opts.gfx12_tiled_act_mode == core::Gfx12TiledActMode::Auto)
                                       ? default_tiled
                                       : (*opts.gfx12_tiled_act_mode == core::Gfx12TiledActMode::On);
        }
    }

    // Validate --bench-compare baseline JSON early (fail fast before 30B model load!)
    std::optional<engine::bench::BenchReport> compare_baseline;
    if (!opts.bench_compare_path.empty()) {
        auto bl = engine::bench::load_bench_report_json(opts.bench_compare_path);
        if (!bl.ok()) {
            std::cerr << "[valinor-engine] failed loading --bench-compare baseline '"
                      << opts.bench_compare_path.string() << "': " << bl.status().to_string() << "\n";
            return 1;
        }
        const std::string base_wp = engine::bench::resolve_bench_weight_profile(bl.value());
        const std::string cur_wp(engine::bench::bench_weight_profile_name(opts.bench_legacy));
        if (!base_wp.empty() && base_wp != cur_wp) {
            std::cerr << "[valinor-engine] --bench-compare weight_profile mismatch: baseline '"
                      << opts.bench_compare_path.string() << "' uses '" << base_wp
                      << "', but current run uses '" << cur_wp << "'. "
                      << (base_wp == engine::bench::kWeightProfileLegacyBb6
                              ? "Pass --legacy (or --bench-legacy) to compare against legacy_bb6 baselines.\n"
                              : "Omit --legacy or provide a matching baseline JSON.\n");
            return 1;
        }
        compare_baseline = std::move(bl.value());
    }

    const uint32_t resolved_bench_concurrency = opts.run_bench
        ? opts.bench_concurrency.value_or(engine::bench::resolve_default_concurrency(opts.bench_scale))
        : 0u;
    if (resolved_bench_concurrency > 1u) {
        lcfg.max_parallel_slots = std::clamp<uint32_t>(
            resolved_bench_concurrency, 1u, engine::runtime::kMaxParallelSlots);
    }

    auto model_sum = core::read_gguf_summary(opts.model_path);
    std::optional<core::AutopilotPlan> active_plan;
    bool resolved_host_drafter_fc = false;
    {
        core::RealEnvProvider env_fc;
        if (auto vfc = env_fc.get("VALINOR_HOST_DRAFTER_FC"); vfc.has_value()) {
            resolved_host_drafter_fc = (*vfc != "0" && *vfc != "false" && *vfc != "off");
        }
    }
    if (opts.host_drafter_fc.has_value()) {
        resolved_host_drafter_fc = *opts.host_drafter_fc;
    }

    if (opts.valinor_auto) {
        core::RealEnvProvider env;
        core::RealHwProbe     probe;
        auto hw_res = probe.probe(env);
        if (hw_res.ok() && model_sum.ok()) {
            core::AutopilotInput inp{};
            inp.hw         = std::move(hw_res.value());
            inp.model      = model_sum.value();
            inp.overrides  = core::parse_user_overrides(raw_args, env);
            if (lcfg.max_parallel_slots > 1u) {
                inp.overrides.parallel_slots = static_cast<int32_t>(lcfg.max_parallel_slots);
            }
            inp.config_dir = opts.auto_tune_dir.empty() ? core::default_config_dir(env) : opts.auto_tune_dir;
            if (!opts.draft_path.empty()) {
                if (auto draft_sum = core::read_gguf_summary(opts.draft_path); draft_sum.ok()) {
                    inp.drafter = std::move(draft_sum.value());
                }
            }
            const auto plan = core::plan_autopilot(inp);
            for (const auto& w : plan.warnings) {
                std::cerr << "[valinor-engine] warning: " << w << "\n";
            }
            if (plan.active && plan.supported) {
                active_plan = plan;
                if (!opts.n_ctx.has_value() && plan.n_ctx > 0) {
                    lcfg.max_ctx = static_cast<uint32_t>(plan.n_ctx);
                }
                if (!opts.n_ubatch.has_value() && plan.n_ubatch > 0) {
                    lcfg.max_prefill_chunk = static_cast<uint32_t>(plan.n_ubatch);
                }
                if (!opts.kv_k.has_value()) {
                    lcfg.kv_k_dtype = map_core_kv_dtype(plan.kv_k_dtype);
                }
                if (!opts.kv_v.has_value()) {
                    lcfg.kv_v_dtype = map_core_kv_dtype(plan.kv_v_dtype);
                }
                if (!opts.host_embed.has_value()) {
                    lcfg.host_embed = plan.host_embed;
                }
                if (!opts.host_drafter_fc.has_value()) {
                    core::RealEnvProvider env_fc;
                    if (!env_fc.is_set("VALINOR_HOST_DRAFTER_FC")) {
                        resolved_host_drafter_fc = plan.host_drafter_fc;
                    }
                }
                if (!opts.overflow_ffn_layers.has_value()) {
                    lcfg.overflow_ffn_layers = plan.host_stream_ffn_layers;
                }
                if (plan.host_arena_mode == core::HostArenaMode::AllVram) {
                    lcfg.moe_vram_expert_budget_bytes = std::numeric_limits<uint64_t>::max(); // Unlimited ALL-VRAM placement (CAT3-R5-H2)
                } else {
                    lcfg.moe_vram_expert_budget_bytes =
                        plan.moe_vram_expert_budget_mib * 1024ull * 1024ull; // 0 = 100% host RAM
                }
                if (!opts.spec_draft_n_max_explicit && plan.draft_n_max > 0) {
                    opts.spec_draft_n_max = static_cast<uint32_t>(plan.draft_n_max);
                }
                if (!opts.ubatch_fit_nkv.has_value()) {
                    lcfg.ubatch_fit_nkv = plan.ubatch_fit_nkv;
                }
                if (!opts.spec_skip_prefill_taps.has_value()) {
                    lcfg.spec_skip_prefill_taps = plan.spec_skip_prefill_taps;
                }
                if (!opts.spec_prefill_evict.has_value() && plan.spec_prefill_evict_tokens > 0) {
                    lcfg.spec_prefill_evict_tokens = static_cast<uint32_t>(plan.spec_prefill_evict_tokens);
                }
                if (!opts.tp_q8_prefill_threshold.has_value()) {
                    lcfg.tp_q8_prefill_threshold = static_cast<uint32_t>(std::max<int32_t>(0, plan.tp_q8_prefill_threshold));
                }
                if (!opts.gfx12_native_wmma_mode.has_value() ||
                    *opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::Auto) {
                    lcfg.gfx12_native_wmma = plan.gfx12_native_wmma;
                }
                if (!opts.gfx12_tiled_act_mode.has_value() ||
                    *opts.gfx12_tiled_act_mode == core::Gfx12TiledActMode::Auto) {
                    lcfg.gfx12_tiled_act = plan.gfx12_tiled_act;
                }
                if (const auto orig_draft = opts.draft_path;
                    core::apply_autopilot_draft_decision(plan, opts.draft_path)) {
                    std::cerr << "[valinor-engine] Autopilot disabled drafter for local-VRAM fit; ignoring -md "
                              << orig_draft.string() << "\n";
                }
            }
        }
    }

    // If user explicitly passed --dense-host-stream with --valinor-auto off, enable host_embed if unset
    if (opts.dense_host_stream.has_value()) {
        if (!*opts.dense_host_stream) {
            if (!opts.host_embed.has_value())          lcfg.host_embed          = false;
            if (!opts.host_drafter_fc.has_value())     resolved_host_drafter_fc = false;
            if (!opts.overflow_ffn_layers.has_value()) lcfg.overflow_ffn_layers = 0u;
        } else if (!opts.valinor_auto && !opts.host_embed.has_value()) {
            lcfg.host_embed = true;
        }
    }

    // Ensure non-explicit context covers prompt + generation tokens (e.g. compact toy models)
    if (!opts.n_ctx.has_value()) {
        const uint32_t min_needed = static_cast<uint32_t>(opts.prompt_ids.size()) + opts.max_tokens + 64u;
        if (lcfg.max_ctx < min_needed) {
            lcfg.max_ctx = min_needed;
        }
    }

    uint32_t drafter_n_layers = 0u;
    if (!opts.draft_path.empty()) {
        auto dspec = engine::spec::read_dflash2_spec(opts.draft_path);
        if (!dspec.ok()) {
            std::cerr << "[valinor-engine] failed reading draft GGUF spec: " << dspec.status().to_string() << "\n";
            return 1;
        }
        drafter_n_layers = dspec.value().n_layers;
        lcfg.tap_layers  = dspec.value().resolved_tap_layers();
    }

    if (opts.tp_same_gpu >= 2u) {
        lcfg.world = engine::runtime::WorldConfig::same_gpu_virtual_world(
            device_id, opts.tp_same_gpu, gpu_arch, opts.shard_weights);
    } else {
        core::RealEnvProvider env;
        const bool preserve_order =
            env.is_set("HIP_VISIBLE_DEVICES") || env.is_set("ROCR_VISIBLE_DEVICES");
        const auto tp_devs = engine::runtime::filter_tp_hip_devices(devs.value(), preserve_order);

        uint32_t req_tp = opts.tp_world_size;
        bool tp_env_explicit = false;
        if (req_tp == 0u) {
            if (auto vtp = env.get("VALINOR_TP"); vtp.has_value()) {
                if (auto parsed = core::parse_valinor_tp_env(*vtp); parsed.has_value()) {
                    tp_env_explicit = true;
                    if (parsed->explicit_world_size.has_value()) {
                        req_tp = static_cast<uint32_t>(*parsed->explicit_world_size);
                    } else if (parsed->enabled) {
                        req_tp = (tp_devs.size() >= 2u) ? static_cast<uint32_t>(tp_devs.size()) : 1u;
                    } else {
                        req_tp = 1u;
                    }
                }
            }
        }
        if (req_tp == 0u && !tp_env_explicit && active_plan.has_value() &&
            !active_plan->is_same_gpu_tp && active_plan->world_size >= 2) {
            req_tp = static_cast<uint32_t>(active_plan->world_size);
        }
        if (req_tp >= 2u) {
            if (tp_devs.size() < req_tp) {
                std::cerr << "[valinor-engine] requested --tp " << req_tp
                          << " but only " << tp_devs.size() << " supported discrete Wave32 GPU(s) visible\n";
                return 1;
            }
            engine::runtime::WorldConfig wcfg{};
            wcfg.rank             = 0u;
            wcfg.world_size       = req_tp;
            wcfg.same_gpu_virtual = false;
            wcfg.ranks.reserve(req_tp);
            const bool use_custom_w = (opts.shard_weights.size() == req_tp);
            for (uint32_t r = 0u; r < req_tp; ++r) {
                const auto& d = tp_devs[r];
                engine::runtime::RankDeviceInfo rinfo{};
                rinfo.rank               = r;
                rinfo.device_id          = d.device_id;
                rinfo.arch               = d.arch;
                rinfo.gfx_target_version = d.gfx_target_version;
                rinfo.vram_total_bytes   = d.vram_total_bytes;
                rinfo.vram_free_bytes    = d.vram_free_bytes;
                rinfo.bandwidth_gbps     = core::estimate_gpu_bandwidth_gbps(
                    d.gfx_target_version, d.vram_total_bytes / (1024ull * 1024ull), d.is_unified);
                rinfo.shard_weight       = use_custom_w ? opts.shard_weights[r] : (1.0 / static_cast<double>(req_tp));
                rinfo.is_unified         = d.is_unified;
                rinfo.name               = d.name;
                rinfo.pci_bus_id         = d.pci_bus_id;
                wcfg.ranks.push_back(std::move(rinfo));
            }
            lcfg.world = std::move(wcfg);
            device_id  = lcfg.world.ranks[0].device_id;
            gpu_arch   = lcfg.world.ranks[0].arch;
        } else {
            lcfg.world = engine::runtime::WorldConfig::single_gpu(device_id, gpu_arch);
        }
    }

    lcfg.loop_adapter_path       = opts.loop_adapter_path;
    lcfg.loop_start_override     = opts.loop_start;
    lcfg.loop_end_override       = opts.loop_end;
    lcfg.loop_count_override     = opts.loop_count;
    lcfg.loop_max_count_override = opts.loop_max_count;
    lcfg.loop_kv_mode_override   = opts.loop_kv_mode;

    // Resolve optional TP-sharded multi-layer drafter policy (CLI > Env > Autopilot/TunedProfile > Auto n_layers>=3)
    bool use_tp_draft_shard = false;
    if (!opts.draft_path.empty() && lcfg.world.world_size >= 2u) {
        core::RealEnvProvider env_ds;
        core::TpDraftShardMode mode = core::TpDraftShardMode::Auto;
        if (opts.tp_draft_shard_mode.has_value()) {
            mode = *opts.tp_draft_shard_mode;
        } else if (auto v = env_ds.get("VALINOR_TP_DRAFT_SHARD"); v.has_value()) {
            if (auto pm = core::parse_tp_draft_shard_mode(*v); pm.has_value()) {
                mode = *pm;
            }
        }
        if (mode == core::TpDraftShardMode::On) {
            use_tp_draft_shard = true;
        } else if (mode == core::TpDraftShardMode::Off) {
            use_tp_draft_shard = false;
        } else if (active_plan.has_value() &&
                   static_cast<uint32_t>(active_plan->world_size) == lcfg.world.world_size) {
            use_tp_draft_shard = active_plan->tp_draft_shard;
        } else {
            use_tp_draft_shard = core::should_auto_tp_shard_drafter(lcfg.world.world_size, drafter_n_layers);
        }
    }

    const bool use_compact_drafter =
        (lcfg.world.world_size == 1u) && (lcfg.host_embed || lcfg.overflow_ffn_layers > 0u);
    const bool eff_host_drafter_fc =
        (lcfg.world.world_size == 1u) && resolved_host_drafter_fc;
    const uint32_t draft_max_ingest = use_compact_drafter ? 128u : 512u;

    uint64_t drafter_dyn_bytes = 0u;
    if (!opts.draft_path.empty()) {
        auto dyn_est = engine::spec::DFlash2Drafter::estimate_required_dynamic_pool_bytes(
            opts.draft_path, lcfg.world.world_size, use_tp_draft_shard,
            eff_host_drafter_fc, draft_max_ingest);
        if (!dyn_est.ok()) {
            std::cerr << "[valinor-engine] failed sizing drafter DynamicPool: " << dyn_est.status().to_string() << "\n";
            return 1;
        }
        drafter_dyn_bytes = dyn_est.value();
    }

    // Size DynamicPool accurately for DFlash2 + staging when DENSE_HOST_STREAM is active.
    // On tight-VRAM single-GPU with --spec-prefill-evict active (WP 1C.4), DFlash2 evicts during
    // prefill (giving DynamicPool to 2-slot staging) and decode reuses idle prefill_slab as Slot 0
    // -> DynamicPool needs only max(drafter, staging_2slot) instead of their sum (-435 MiB VRAM!).
    uint64_t staging_2slot_bytes = 0u;
    if (lcfg.overflow_ffn_layers > 0u) {
        const uint64_t raw_layer_b =
            (model_sum.ok() && model_sum.value().ffn_dense_bytes > 0u && model_sum.value().block_count > 0u)
                ? (model_sum.value().ffn_dense_bytes / model_sum.value().block_count)
                : (216ull << 20u);
        const uint64_t pad_b = std::min<uint64_t>(4ull << 20u, std::max<uint64_t>(65536ull, raw_layer_b / 16ull));
        const uint64_t per_rank_b =
            (raw_layer_b + pad_b + lcfg.world.world_size - 1u) / std::max<uint32_t>(1u, lcfg.world.world_size);
        staging_2slot_bytes = 2ull * ((per_rank_b + 255ull) & ~255ull) + (2ull << 20u);
    }
    const bool use_prefill_slab_staging =
        use_compact_drafter &&
        (lcfg.overflow_ffn_layers > 0u) &&
        (lcfg.spec_prefill_evict_tokens > 0u) &&
        (lcfg.max_parallel_slots == 1u) &&
        (drafter_dyn_bytes > 0u) &&
        ((active_plan.has_value() && active_plan->prefill_slab_decode_staging) ||
         (lcfg.max_prefill_chunk > 16u));
    if (!use_tp_draft_shard && lcfg.world.world_size >= 2u && drafter_dyn_bytes > 0u) {
        lcfg.dynamic_pool_bytes             = std::max<uint64_t>(lcfg.dynamic_pool_bytes, staging_2slot_bytes);
        lcfg.rank0_dynamic_pool_extra_bytes += drafter_dyn_bytes;
    } else if (use_prefill_slab_staging) {
        lcfg.dynamic_pool_bytes = std::max<uint64_t>(
            lcfg.dynamic_pool_bytes, std::max<uint64_t>(drafter_dyn_bytes, staging_2slot_bytes));
    } else {
        lcfg.dynamic_pool_bytes = std::max<uint64_t>(lcfg.dynamic_pool_bytes, drafter_dyn_bytes + staging_2slot_bytes);
    }

    if (lcfg.host_embed || lcfg.overflow_ffn_layers > 0u) {
        std::cerr << "[valinor-engine] DENSE_HOST_STREAM: host_embed=" << (lcfg.host_embed ? "on" : "off")
                  << " host_drafter_fc=" << (eff_host_drafter_fc ? "on" : "off")
                  << " prefill_slab_staging=" << (use_prefill_slab_staging ? "on" : "off")
                  << " overflow_ffn_layers=" << lcfg.overflow_ffn_layers
                  << " decode_mode=" << engine::dense_stream_decode_mode_name(lcfg.dense_stream_decode_mode)
                  << " ctx=" << lcfg.max_ctx
                  << " ubatch=" << lcfg.max_prefill_chunk
                  << " kv=" << engine::kernels::kv_dtype_name(lcfg.kv_k_dtype) << "/"
                  << engine::kernels::kv_dtype_name(lcfg.kv_v_dtype)
                  << " dyn_pool_mib=" << (lcfg.dynamic_pool_bytes >> 20u)
                  << " ubatch_fit_nkv=" << (lcfg.ubatch_fit_nkv ? "on" : "off")
                  << " skip_taps=" << (lcfg.spec_skip_prefill_taps ? "on" : "off")
                  << " spec_evict=" << lcfg.spec_prefill_evict_tokens << "\n";
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    if (auto st = runner->load(lcfg); !st.ok()) {
        std::cerr << "[valinor-engine] model load failed: " << st.to_string() << "\n";
        return 1;
    }
    const auto t_load1 = std::chrono::steady_clock::now();
    const double model_load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::cerr << "[valinor-engine] loaded model in " << model_load_ms
              << " ms | fp8_scales_finite=" << (runner->all_fp8_w_scales_finite() ? "true" : "false")
              << " | layer_weight_bytes=" << runner->layer_weight_bytes()
              << " | active_weight_bytes=" << runner->total_active_weight_bytes() << "\n";

    // Optional DFlash2 / Suffix / Composite drafter & XGrammar JSON Schema setup
    std::unique_ptr<engine::spec::DFlash2Drafter>   dflash_drafter;
    std::unique_ptr<engine::spec::SuffixDrafter>    suffix_drafter;
    std::unique_ptr<engine::spec::CompositeDrafter> composite_drafter;
    std::unique_ptr<engine::spec::GrammarCompilerCache> grammar_cache;
    std::unique_ptr<engine::spec::GrammarMatcher>       grammar_matcher;

    const bool want_high_level = (!opts.draft_path.empty() || opts.suffix_draft || !opts.json_schema_arg.empty());

    if (runner->is_gpu_runner()) {
        if (!opts.draft_path.empty()) {
            dflash_drafter = std::make_unique<engine::spec::DFlash2Drafter>();
            engine::spec::DFlash2LoadConfig dcfg{};
            dcfg.draft_path                = opts.draft_path;
            dcfg.device_id                 = device_id;
            dcfg.vram_arena                = runner->rank_arena_ptr(0u);
            dcfg.shared_token_embd         = runner->shared_token_embd_tensor(0u);
            dcfg.shared_lm_head            = runner->shared_lm_head_tensor(0u);
            if (!opts.spec_draft_vocab_path.empty()) {
                auto dv_res = engine::spec::load_draft_vocab_file(opts.spec_draft_vocab_path);
                if (!dv_res.ok()) {
                    std::cerr << "[valinor-engine] --spec-draft-vocab load failed: "
                              << dv_res.status().to_string() << "\n";
                    return 1;
                }
                dcfg.draft_to_target_vocab = std::move(dv_res.value());
            }
            if (runner->world_size() >= 2u) {
                dcfg.tp_lm_head_ranks.reserve(runner->world_size());
                dcfg.tp_ranks.reserve(runner->world_size());
                for (uint32_t r = 0u; r < runner->world_size(); ++r) {
                    engine::spec::DFlash2TpLmHeadRank tr{};
                    tr.device_id    = runner->rank_device_id(r);
                    tr.W_lm_head    = runner->shared_lm_head_tensor(r);
                    tr.vocab_offset = runner->shared_lm_head_vocab_offset(r);
                    tr.stream       = runner->rank_stream_ptr(r);
                    dcfg.tp_lm_head_ranks.push_back(tr);

                    engine::spec::DFlash2TpRankConfig rk{};
                    rk.rank                = r;
                    rk.device_id           = runner->rank_device_id(r);
                    rk.vram_arena          = runner->rank_arena_ptr(r);
                    rk.shared_token_embd   = runner->shared_token_embd_tensor(r);
                    rk.shared_lm_head      = runner->shared_lm_head_tensor(r);
                    rk.vocab_offset        = runner->shared_lm_head_vocab_offset(r);
                    rk.stream              = runner->rank_stream_ptr(r);
                    rk.tap_bufs_dev        = runner->tap_buffers_dev(r);
                    rk.header_tap_bufs_dev = runner->header_tap_buffers_dev(r);
                    dcfg.tp_ranks.push_back(std::move(rk));
                }
                dcfg.tp_world      = runner->tp_world_ptr();
                dcfg.tp_shard_body = use_tp_draft_shard;
            }
            // DFlash2 applies the raw shared lm_head projection without target logit_scale/softcap,
            // keeping unary logits on the exact same scale as the bilinear selector codebooks!
            dcfg.lm_logit_scale            = 1.0f;
            dcfg.lm_logit_softcap          = 0.0f;
            dcfg.evict_for_prefill_enabled = true;
            dcfg.enable_graphs             = !opts.no_graphs;
            dcfg.host_fc_weight            = eff_host_drafter_fc;
            dcfg.max_ingest_tokens         = draft_max_ingest;
            if (eff_host_drafter_fc && runner->decode_staging_slab_dev(0u) != nullptr) {
                dcfg.fc_stage_vram_ptr   = runner->decode_staging_slab_dev(0u);
                dcfg.fc_stage_vram_bytes = runner->decode_staging_slab_bytes(0u);
            }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP && !defined(_WIN32)
            // Promote selector codebooks (~395 MiB) into VRAM ONLY when the target fits natively
            // (zero DENSE_HOST_STREAM overflow) and >= 576 MiB free VRAM remains on rank 0.
            if (lcfg.overflow_ffn_layers == 0u && !lcfg.host_embed && !lcfg.world.same_gpu_virtual) {
                auto dg = engine::runtime::HipDeviceGuard::make(device_id);
                if (dg.ok()) {
                    size_t free_b = 0u, total_b = 0u;
                    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
                        free_b >= 576ull * 1024ull * 1024ull) {
                        dcfg.selector_codebooks_in_vram = true;
                    }
                }
            }
#endif
            if (auto st = dflash_drafter->load(dcfg); !st.ok()) {
                std::cerr << "[valinor-engine] DFlash2 load failed: " << st.to_string() << "\n";
                return 1;
            }
            if ((lcfg.host_embed || lcfg.overflow_ffn_layers > 0u) && runner->rank_arena_ptr(0u) != nullptr) {
                const auto& vt = runner->rank_arena_ptr(0u)->telemetry();
                const auto  ds = dflash_drafter->stats();
                const double m = 1.0 / (1024.0 * 1024.0);
                std::cerr << "[valinor-engine] VRAM Zones (rank 0): Static="
                          << (static_cast<double>(vt.static_weights.capacity_bytes) * m) << " MiB"
                          << " StateAndKv=" << (static_cast<double>(vt.state_and_kv.capacity_bytes) * m) << " MiB"
                          << " Scratch=" << (static_cast<double>(vt.activation_scratch.capacity_bytes) * m) << " MiB"
                          << " (prefill_slab=" << (static_cast<double>(runner->decode_staging_slab_bytes(0u)) * m) << " MiB"
                          << ", host_taps=" << (static_cast<double>(runner->prefill_tap_pinned_bytes(0u)) * m) << " MiB)"
                          << " DynamicPool=" << (static_cast<double>(vt.dynamic_pool.capacity_bytes) * m) << " MiB"
                          << " (dflash_vram=" << (static_cast<double>(dflash_drafter->resident_vram_bytes()) * m) << " MiB"
                          << ", dflash_host_fc=" << (static_cast<double>(ds.host_fc_bytes) * m) << " MiB)"
                          << " | ArenaTotal=" << (static_cast<double>(vt.total_vram_capacity_bytes) * m) << " MiB\n";
            }
        }
        if (opts.suffix_draft || opts.run_auto_tune) {
            engine::spec::SuffixDrafterConfig scfg{};
            scfg.max_draft_len = std::clamp<uint32_t>(opts.suffix_depth, 1u, engine::DraftTree::kMaxNodes - 1u);
            auto sdr = engine::spec::SuffixDrafter::create(scfg);
            if (!sdr.ok()) {
                std::cerr << "[valinor-engine] SuffixDrafter init failed: " << sdr.status().to_string() << "\n";
                return 1;
            }
            suffix_drafter = std::make_unique<engine::spec::SuffixDrafter>(std::move(sdr.value()));
        }

        if (dflash_drafter && suffix_drafter) {
            composite_drafter = std::make_unique<engine::spec::CompositeDrafter>(
                suffix_drafter.get(), dflash_drafter.get());
            runner->set_drafter(composite_drafter.get());
        } else if (dflash_drafter) {
            runner->set_drafter(dflash_drafter.get());
        } else if (suffix_drafter && opts.suffix_draft) {
            runner->set_drafter(suffix_drafter.get());
        }

        if (opts.gemm_split_k > 0u) {
            runner->set_gemm_split_k_override(opts.gemm_split_k);
        }
        if (opts.profile_roofline) {
            runner->set_profile_roofline(true);
        }

        engine::TreeConfig tcfg{};
        tcfg.alpha     = opts.tree_alpha;
        tcfg.min_p     = opts.tree_min_p;
        tcfg.max_nodes = std::clamp<uint32_t>(opts.spec_draft_n_max, 1u, engine::DraftTree::kMaxNodes);
        tcfg.pad_to    = (tcfg.max_nodes <= 7u) ? 8u : engine::DraftTree::kMaxNodes;
        runner->set_tree_config(tcfg);

        if (!opts.json_schema_arg.empty()) {
            auto vocab_res = load_vocab_tokens_from_gguf(opts.model_path);
            if (!vocab_res.ok()) {
                std::cerr << "[valinor-engine] --json-schema failed reading vocab: "
                          << vocab_res.status().to_string() << "\n";
                return 1;
            }
            auto cache_res = engine::spec::GrammarCompilerCache::create(
                vocab_res.value(),
                engine::spec::GrammarVocabKind::Raw,
                {runner->spec().eos_token_id});
            if (!cache_res.ok()) {
                std::cerr << "[valinor-engine] XGrammar init failed: " << cache_res.status().to_string() << "\n";
                return 1;
            }
            grammar_cache = std::make_unique<engine::spec::GrammarCompilerCache>(std::move(cache_res.value()));
            const std::string schema_str = resolve_json_schema_text(opts.json_schema_arg);
            auto m_res = grammar_cache->create_matcher(engine::spec::GrammarSpec::json_schema(schema_str));
            if (!m_res.ok()) {
                std::cerr << "[valinor-engine] XGrammar schema compile failed: " << m_res.status().to_string() << "\n";
                return 1;
            }
            grammar_matcher = std::make_unique<engine::spec::GrammarMatcher>(std::move(m_res.value()));
            runner->set_grammar_matcher(grammar_matcher.get());
        }
    }

    if (opts.run_auto_tune) {
        if (!runner->is_gpu_runner()) {
            std::cerr << "[valinor-engine] --auto-tune requires a GPU IModelRunner\n";
            return 1;
        }
        core::RealEnvProvider env;
        core::RealHwProbe     probe;
        std::string hw_sig = "unknown_hw";
        if (auto hw_res = probe.probe(env); hw_res.ok()) {
            hw_sig = core::compute_hardware_signature(hw_res.value());
        }
        uint64_t model_hash   = 0u;
        uint64_t drafter_hash = 0u;
        if (auto ms = core::read_gguf_summary(opts.model_path); ms.ok()) {
            model_hash = ms.value().header_hash;
        }
        if (!opts.draft_path.empty()) {
            if (auto ds = core::read_gguf_summary(opts.draft_path); ds.ok()) {
                drafter_hash = ds.value().header_hash;
            }
        }

        std::optional<engine::vocab::Tokenizer> tok_opt;
        if (auto tr = engine::vocab::Tokenizer::load_from_gguf_path(opts.model_path); tr.ok()) {
            tok_opt.emplace(std::move(tr.value()));
        }

        engine::bench::AutoTuneConfig acfg{};
        acfg.hardware_signature     = hw_sig;
        acfg.model_header_hash      = model_hash;
        acfg.drafter_header_hash    = drafter_hash;
        acfg.model_name             = runner->spec().model_name;
        acfg.world_size             = runner->world_size();
        acfg.has_drafter            = (runner->drafter() != nullptr);
        acfg.drafter_n_layers       = dflash_drafter ? dflash_drafter->spec().n_layers : 0u;
        acfg.has_suffix_drafter     = (suffix_drafter != nullptr && (composite_drafter != nullptr || opts.suffix_draft));
        acfg.quick_mode             = opts.auto_tune_quick;
        acfg.probe_decode_tokens    = opts.auto_tune_quick ? 12u : 24u;
        acfg.probe_prompt_tokens    = opts.auto_tune_quick ? 12u : 16u;
        acfg.config_dir             = opts.auto_tune_dir.empty() ? core::default_config_dir(env) : opts.auto_tune_dir;
        acfg.baseline.draft_n_max   = static_cast<int32_t>(opts.spec_draft_n_max);
        acfg.baseline.tree_alpha    = static_cast<double>(opts.tree_alpha);
        acfg.baseline.tree_min_p    = static_cast<double>(opts.tree_min_p);
        acfg.baseline.suffix_lookup_depth = static_cast<int32_t>(opts.suffix_depth);
        acfg.baseline.gemm_split_k            = static_cast<int32_t>(opts.gemm_split_k);
        acfg.baseline.tp_q8_prefill_threshold = static_cast<int32_t>(runner->tp_q8_prefill_threshold());
        acfg.baseline.tp_draft_shard          = dflash_drafter ? dflash_drafter->is_tp_sharded() : false;
        acfg.baseline.shard_weights           = lcfg.world.shard_weights();

        auto eval_fn = engine::bench::make_live_runner_evaluator(
            *runner, tok_opt ? &(*tok_opt) : nullptr, suffix_drafter.get(), composite_drafter.get(), acfg);
        auto at_res = engine::bench::run_auto_tune(acfg, eval_fn);
        if (!at_res.ok()) {
            std::cerr << "[valinor-engine] --auto-tune failed: " << at_res.status().to_string() << "\n";
            return 1;
        }
        engine::bench::apply_candidate_live(
            *runner, suffix_drafter.get(), composite_drafter.get(), at_res.value().winner.candidate);
        std::cout << engine::bench::format_auto_tune_report_text(at_res.value());
        if (!opts.auto_tune_json_path.empty()) {
            core::RealFileSystem io;
            const std::string jtext = engine::bench::auto_tune_report_to_json(at_res.value());
            if (auto st = io.write_all(
                    opts.auto_tune_json_path,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(jtext.data()), jtext.size())); !st.ok()) {
                std::cerr << "[valinor-engine] failed writing --auto-tune-json: " << st.to_string() << "\n";
                return 1;
            }
        }
        if (!opts.run_bench) {
            return 0;
        }
    }

    if (opts.run_bench_long_ctx) {
        std::string gpu_label;
        std::string gcn_arch;
        for (const auto& d : devs.value()) {
            if (d.device_id == device_id) {
                gpu_label = std::to_string(runner->world_size()) + "x " + d.name + " (" + d.gcn_arch_name + ")";
                gcn_arch  = d.gcn_arch_name;
                break;
            }
        }
        engine::bench::LongCtxBenchConfig lccfg{};
        lccfg.l2_flush_mb          = opts.l2_flush_mb.value_or(0u);
        lccfg.calibrated_read_gbps = opts.calibrated_read_gbps;
        lccfg.hardware_label       = gpu_label;
        lccfg.gcn_arch_name        = gcn_arch;

        auto lcres = engine::bench::run_long_ctx_benchmark(*runner, lccfg);
        if (!lcres.ok()) {
            std::cerr << "[valinor-engine] --bench-long-ctx failed: " << lcres.status().to_string() << "\n";
            return 1;
        }
        auto lcrep = std::move(lcres.value());

        if (lcrep.calibrated_read_gbps <= 0.0 && !opts.no_bench_hw_cal) {
            std::vector<int> cal_dev_ids;
            if (!lcfg.world.ranks.empty()) {
                for (const auto& rk : lcfg.world.ranks) {
                    if (std::find(cal_dev_ids.begin(), cal_dev_ids.end(), rk.device_id) == cal_dev_ids.end()) {
                        cal_dev_ids.push_back(rk.device_id);
                    }
                }
            } else {
                cal_dev_ids.push_back(device_id);
            }
            runner->set_drafter(nullptr);
            composite_drafter.reset();
            dflash_drafter.reset();
            suffix_drafter.reset();
            grammar_matcher.reset();
            grammar_cache.reset();
            runner.reset();

            double cal_read_gbps = 0.0;
            for (int cdev : cal_dev_ids) {
                auto bw_res = engine::runtime::measure_gpu_bandwidth_512_mib(cdev, 2u, 5u);
                if (bw_res.ok()) {
                    cal_read_gbps += bw_res.value().read_only_512_mib_gbps;
                }
            }
            if (cal_read_gbps > 0.0) {
                engine::bench::finalize_long_ctx_report(lcrep, cal_read_gbps);
            }
        }

        std::cout << engine::bench::format_long_ctx_report_text(lcrep);
        if (!opts.bench_long_ctx_json_path.empty()) {
            core::RealFileSystem io;
            if (opts.bench_long_ctx_json_path.has_parent_path() && !opts.bench_long_ctx_json_path.parent_path().empty()) {
                (void)io.create_directories(opts.bench_long_ctx_json_path.parent_path());
            }
            const std::string jtext = engine::bench::long_ctx_report_to_json(lcrep) + "\n";
            if (auto st = io.write_all(
                    opts.bench_long_ctx_json_path,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(jtext.data()), jtext.size())); !st.ok()) {
                std::cerr << "[valinor-engine] failed writing --bench-long-ctx-json: " << st.to_string() << "\n";
                return 1;
            }
        }
        if (opts.bench_long_ctx_enforce && (!lcrep.passed || lcrep.graph_thrash_captures > 0u)) {
            return 1;
        }
        return 0;
    }

    if (opts.run_bench_slice) {
        std::string gpu_label;
        for (const auto& d : devs.value()) {
            if (d.device_id == device_id) {
                gpu_label = std::to_string(runner->world_size()) + "x " + d.name + " (" + d.gcn_arch_name + ")";
                break;
            }
        }
        std::string quant_label = "Native";
        if (model_sum.ok()) {
            quant_label = std::string(core::get_quant_type_info(model_sum.value().dominant_weight_quant).name);
        }
        engine::bench::SliceBenchConfig scfg{};
        scfg.l2_flush_mb          = opts.l2_flush_mb.value_or(0u);
        scfg.calibrated_read_gbps = opts.calibrated_read_gbps;
        scfg.load_ms              = model_load_ms;
        scfg.hardware_label       = gpu_label;
        scfg.quant_label          = quant_label;

        auto sres = engine::bench::run_slice_benchmark(*runner, scfg);
        if (!sres.ok()) {
            std::cerr << "[valinor-engine] --bench-slice failed: " << sres.status().to_string() << "\n";
            return 1;
        }
        auto srep = std::move(sres.value());

        if (srep.calibrated_read_gbps <= 0.0 && !opts.no_bench_hw_cal) {
            std::vector<int> cal_dev_ids;
            if (!lcfg.world.ranks.empty()) {
                for (const auto& rk : lcfg.world.ranks) {
                    if (std::find(cal_dev_ids.begin(), cal_dev_ids.end(), rk.device_id) == cal_dev_ids.end()) {
                        cal_dev_ids.push_back(rk.device_id);
                    }
                }
            } else {
                cal_dev_ids.push_back(device_id);
            }
            runner->set_drafter(nullptr);
            composite_drafter.reset();
            dflash_drafter.reset();
            suffix_drafter.reset();
            grammar_matcher.reset();
            grammar_cache.reset();
            runner.reset();

            double cal_read_gbps = 0.0;
            for (int cdev : cal_dev_ids) {
                auto bw_res = engine::runtime::measure_gpu_bandwidth_512_mib(cdev, 2u, 5u);
                if (bw_res.ok()) {
                    cal_read_gbps += bw_res.value().read_only_512_mib_gbps;
                }
            }
            if (cal_read_gbps > 0.0) {
                engine::bench::apply_slice_calibrated_bw(srep, cal_read_gbps);
            }
        }

        std::cout << engine::bench::format_slice_bench_text(srep);
        if (!opts.bench_json_path.empty()) {
            core::RealFileSystem io;
            if (opts.bench_json_path.has_parent_path() && !opts.bench_json_path.parent_path().empty()) {
                (void)io.create_directories(opts.bench_json_path.parent_path());
            }
            const std::string jtext = engine::bench::slice_bench_report_to_json(srep) + "\n";
            if (auto st = io.write_all(
                    opts.bench_json_path,
                    std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(jtext.data()), jtext.size())); !st.ok()) {
                std::cerr << "[valinor-engine] failed writing --bench-json for --bench-slice: " << st.to_string() << "\n";
                return 1;
            }
        }
        return 0;
    }

    if (opts.run_bench) {
        std::optional<engine::vocab::Tokenizer> tok_opt;
        if (auto tr = engine::vocab::Tokenizer::load_from_gguf_path(opts.model_path); tr.ok()) {
            tok_opt.emplace(std::move(tr.value()));
        }

        std::string gpu_label;
        for (const auto& d : devs.value()) {
            if (d.device_id == device_id) {
                gpu_label = std::to_string(runner->world_size()) + "x " + d.name + " (" + d.gcn_arch_name + ")";
                break;
            }
        }
        std::string quant_label = "Native";
        if (auto ms = core::read_gguf_summary(opts.model_path); ms.ok()) {
            quant_label = std::string(core::get_quant_type_info(ms.value().dominant_weight_quant).name);
        }
        std::string drafter_label;
        if (dflash_drafter && suffix_drafter) {
            drafter_label = "DFlash2+Suffix";
        } else if (dflash_drafter) {
            drafter_label = "DFlash2";
        } else if (suffix_drafter && opts.suffix_draft) {
            drafter_label = "Suffix";
        }

        engine::bench::BenchConfig bcfg{};
        bcfg.scale                    = opts.bench_scale;
        if (opts.bench_decode_tokens_explicit) {
            bcfg.decode_tokens_override = opts.bench_decode_tokens;
            bcfg.decode_tokens_explicit = true;
        } else if (opts.max_tokens_explicit) {
            bcfg.decode_tokens_override = opts.max_tokens;
            bcfg.decode_tokens_explicit = true;
        }
        bcfg.prefill_lengths          = opts.bench_prefill_lens;
        bcfg.profile_roofline         = opts.profile_roofline;
        bcfg.raw_prompts              = opts.bench_raw_prompts;
        bcfg.pure_prefill             = opts.bench_pure_prefill;
        bcfg.legacy_weights           = opts.bench_legacy;
        bcfg.temperature              = opts.bench_temp.value_or(0.0f);
        bcfg.seed                     = opts.bench_seed.value_or(opts.seed);
        bcfg.concurrency              = resolved_bench_concurrency;
        // CLI runs ~0.3s 512 MiB read-only + 224 MiB H2D calibration cleanly after releasing model VRAM
        // so tight 16 GiB WDDM GPUs never incur pre-load CLR pool bloat or post-load OOM!
        bcfg.auto_hw_cal              = false;
        bcfg.hardware_label           = gpu_label;
        bcfg.quant_label              = quant_label;
        bcfg.drafter_label            = drafter_label;
        if (!opts.bench_raw_prompts && tok_opt.has_value()) {
            bcfg.conversation_formatter = make_bench_chat_conversation_formatter(
                *tok_opt,
                opts.bench_legacy ? std::string_view{} : std::string_view{"medium"});
        }

        auto bres = engine::bench::run_benchmark(*runner, tok_opt ? &(*tok_opt) : nullptr, bcfg);
        if (!bres.ok()) {
            std::cerr << "[valinor-engine] --bench failed: " << bres.status().to_string() << "\n";
            return 1;
        }
        auto report = std::move(bres.value());

        if (!opts.no_bench_hw_cal && opts.bench_scale != engine::bench::BenchScale::Toy) {
            std::vector<int> cal_dev_ids;
            if (!lcfg.world.ranks.empty()) {
                for (const auto& rk : lcfg.world.ranks) {
                    if (std::find(cal_dev_ids.begin(), cal_dev_ids.end(), rk.device_id) == cal_dev_ids.end()) {
                        cal_dev_ids.push_back(rk.device_id);
                    }
                }
            } else {
                cal_dev_ids.push_back(device_id);
            }
            // Release model + drafter VRAM cleanly in strict reverse dependency order before 2x512 MiB cal.
            runner->set_drafter(nullptr);
            composite_drafter.reset();
            dflash_drafter.reset();
            suffix_drafter.reset();
            grammar_matcher.reset();
            grammar_cache.reset();
            runner.reset();

            double cal_read_gbps = 0.0;
            double cal_h2d_gbps  = 0.0;
            for (int cdev : cal_dev_ids) {
                auto bw_res = engine::runtime::measure_gpu_bandwidth_512_mib(cdev, 2u, 5u);
                if (bw_res.ok()) {
                    cal_read_gbps += bw_res.value().read_only_512_mib_gbps;
                    if (cal_h2d_gbps <= 0.0) {
                        cal_h2d_gbps = bw_res.value().pcie_h2d_224_mib_gbps;
                    }
                } else {
                    std::cerr << "[valinor-engine] warning: --bench hw-cal on GPU " << cdev
                              << " skipped (" << bw_res.status().to_string() << ")\n";
                }
            }
            if (cal_read_gbps > 0.0) {
                engine::bench::apply_calibrated_bandwidth(report, cal_read_gbps, cal_h2d_gbps);
                std::cerr << "[valinor-engine] --bench hw-cal: read_only=" << cal_read_gbps
                          << " GB/s (" << cal_dev_ids.size() << " GPU(s)), pcie_h2d="
                          << cal_h2d_gbps << " GB/s\n";
            }
        }

        std::cout << engine::bench::format_bench_report_text(report) << "\n";
        std::cout << engine::bench::format_bench_report_markdown(report) << "\n";
        if (!opts.bench_json_path.empty()) {
            if (auto st = engine::bench::save_bench_report_json(opts.bench_json_path, report); !st.ok()) {
                std::cerr << "[valinor-engine] failed saving --bench-json: " << st.to_string() << "\n";
                return 1;
            }
        }
        if (compare_baseline.has_value()) {
            const auto cmp = engine::bench::compare_bench_reports(
                *compare_baseline, report, opts.bench_max_regress_pct);
            std::cout << engine::bench::format_bench_comparison_table(cmp) << "\n";
            if (!cmp.passed) {
                std::cerr << "[valinor-engine] --bench-compare FAILED ("
                          << cmp.regressions.size() << " regression(s) > "
                          << cmp.max_regress_pct << "%)\n";
                return 1;
            }
        }
        return 0;
    }

    engine::SamplingConfig sampling{};
    sampling.temperature = (opts.parity_check || !opts.dump_ref_file.empty()) ? 0.0f : opts.temperature;
    sampling.top_k       = opts.top_k;
    sampling.top_p       = opts.top_p;
    sampling.min_p       = opts.min_p;
    sampling.rng_seed    = opts.seed;

    // Multi-ref single-load batch parity mode (--refs p1,p2,... or repeated --ref-file)
    if (opts.parity_check && ref_samples.size() > 1u) {
        size_t passed_count = 0u;
        for (size_t idx = 0u; idx < ref_samples.size(); ++idx) {
            const auto& item = ref_samples[idx];
            runner->free_seq(0u);
            runner->clear_kv();
            runner->clear_prefix_cache();
            if (auto* dr = runner->drafter(); dr != nullptr) {
                dr->reset_state();
            }

            const std::span<const int32_t> p_ids = !item.sample.prompt_tokens.empty()
                                                       ? std::span<const int32_t>(item.sample.prompt_tokens)
                                                       : std::span<const int32_t>(opts.prompt_ids);
            const uint32_t n_gen = !item.sample.generated_tokens.empty()
                                       ? static_cast<uint32_t>(item.sample.generated_tokens.size())
                                       : opts.max_tokens;

            auto gen_res = run_generation(
                *runner, p_ids, n_gen, sampling, lcfg.capture_full_logits, want_high_level,
                /*use_prefix_cache=*/false);
            if (!gen_res.ok()) {
                std::cerr << "[valinor-engine] generation failed for ref '" << item.path.string()
                          << "': " << gen_res.status().to_string() << "\n";
                return 1;
            }
            auto cmp = engine::compare_parity(item.sample, gen_res.value(), opts.thresholds);
            if (!cmp.ok()) {
                std::cerr << "[valinor-engine] parity comparison error for ref '" << item.path.string()
                          << "': " << cmp.status().to_string() << "\n";
                return 1;
            }
            std::cout << "[parity-check] [" << (idx + 1u) << "/" << ref_samples.size() << "] "
                      << item.path.filename().string() << ": " << cmp.value().summary << "\n";
            if (cmp.value().passed) {
                ++passed_count;
            }
        }
        const bool all_passed = (passed_count == ref_samples.size());
        std::cout << "[parity-batch] " << (all_passed ? "PASS" : "FAIL")
                  << " | passed=" << passed_count << "/" << ref_samples.size() << "\n";
        return all_passed ? 0 : 1;
    }

    // Keep --dump-ref and single --ref-file chunking 100% consistent with --refs batch mode
    // (use_prefix_cache=false avoids 16-tok snap_target chunk splits distorting parity baselines).
    const bool single_use_prefix_cache = opts.dump_ref_file.empty() && !opts.parity_check;
    auto gen_res = run_generation(
        *runner, opts.prompt_ids, opts.max_tokens, sampling, lcfg.capture_full_logits, want_high_level,
        single_use_prefix_cache);
    if (!gen_res.ok()) {
        std::cerr << "[valinor-engine] generation failed: " << gen_res.status().to_string() << "\n";
        return 1;
    }
    const auto& actual = gen_res.value();

    if (!opts.dump_ref_file.empty()) {
        if (auto st = engine::save_parity_dump(opts.dump_ref_file, actual); !st.ok()) {
            std::cerr << "[valinor-engine] failed to save --dump-ref: " << st.to_string() << "\n";
            return 1;
        }
        std::cout << "[valinor-engine] wrote parity dump to " << opts.dump_ref_file.string()
                  << " (tokens=" << actual.generated_tokens.size()
                  << ", logits=" << actual.first_step_logits.size() << ")\n";
        if (!opts.parity_check) {
            return 0;
        }
    }

    if (opts.parity_check) {
        std::optional<engine::ParitySample> single_ref;
        if (!ref_samples.empty()) {
            single_ref = std::move(ref_samples[0].sample);
        } else if (!opts.ref_server_url.empty()) {
            auto srv_res = fetch_ref_from_server(opts.ref_server_url, opts.prompt_ids, opts.max_tokens);
            if (!srv_res.ok()) {
                std::cerr << "[valinor-engine] --ref-server failed: " << srv_res.status().to_string() << "\n";
                return 1;
            }
            single_ref = std::move(srv_res.value());
        } else {
            std::cerr << "[valinor-engine] --parity-check requires --ref-file <path>, --refs <p1,p2,...>, or --ref-server <url>\n";
            return 2;
        }

        auto cmp = engine::compare_parity(*single_ref, actual, opts.thresholds);
        if (!cmp.ok()) {
            std::cerr << "[valinor-engine] parity comparison error: " << cmp.status().to_string() << "\n";
            return 1;
        }
        std::cout << "[parity-check] " << cmp.value().summary << "\n";
        return cmp.value().passed ? 0 : 1;
    }

    // Standard CLI generation output
    std::cout << "[valinor-engine] model=" << runner->spec().model_name
              << " arch=" << runner->spec().architecture
              << " tokens=";
    for (size_t i = 0; i < actual.generated_tokens.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << actual.generated_tokens[i];
    }
    const auto tel = runner->telemetry();
    std::cout << " | graphs(hits=" << tel.graph_hits
              << ",cap=" << tel.graph_captures
              << ",direct=" << tel.graph_direct_launches
              << ") hot_loop_violations=" << tel.hot_loop_violations;
    if (tel.spec_steps > 0u) {
        std::cout << " | spec(steps=" << tel.spec_steps
                  << ",acc=" << tel.spec_accepted_tokens
                  << ",tok_per_upd=" << tel.spec_tok_per_update()
                  << ",spine=" << tel.spec_spine_accepts
                  << ",side=" << tel.spec_side_branch_accepts
                  << ",compacts=" << tel.kv_compact_launches << ")";
    }
    std::cout << "\n";
    return 0;
}
