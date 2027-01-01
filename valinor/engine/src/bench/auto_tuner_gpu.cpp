#include "valinor/engine/bench/auto_tuner.hpp"
#include "valinor/engine/bench/bench_runner.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <span>
#include <vector>

namespace valinor::engine::bench {

void apply_candidate_live(
    IModelRunner& runner,
    spec::SuffixDrafter* suffix_drafter,
    spec::CompositeDrafter* composite_drafter,
    const AutoTuneCandidate& cand) {
    TreeConfig tcfg = runner.tree_config();
    tcfg.max_nodes  = std::clamp<uint32_t>(
        static_cast<uint32_t>(std::max<int32_t>(1, cand.draft_n_max)), 1u, DraftTree::kMaxNodes);
    tcfg.alpha      = static_cast<float>(std::clamp(cand.tree_alpha, 0.05, 1.0));
    tcfg.min_p      = static_cast<float>(std::clamp(cand.tree_min_p, 0.0, 1.0));
    tcfg.pad_to     = (tcfg.max_nodes <= 7u) ? 8u : DraftTree::kMaxNodes;
    runner.set_tree_config(tcfg);

    runner.set_gemm_split_k_override(static_cast<uint32_t>(std::max<int32_t>(0, cand.gemm_split_k)));
    runner.set_tp_q8_prefill_threshold(static_cast<uint32_t>(std::max<int32_t>(0, cand.tp_q8_prefill_threshold)));

    if (suffix_drafter != nullptr) {
        const uint32_t depth = static_cast<uint32_t>(std::max<int32_t>(0, cand.suffix_lookup_depth));
        if (depth == 0u) {
            if (composite_drafter != nullptr) {
                composite_drafter->set_suffix_enabled(false);
            } else {
                suffix_drafter->set_max_draft_len(0u);
            }
        } else {
            if (composite_drafter != nullptr) {
                composite_drafter->set_suffix_enabled(true);
            }
            suffix_drafter->set_max_draft_len(depth);
        }
    }
}

AutoTuneEvalFn make_live_runner_evaluator(
    IModelRunner& runner,
    const vocab::Tokenizer* tokenizer,
    spec::SuffixDrafter* suffix_drafter,
    spec::CompositeDrafter* composite_drafter,
    const AutoTuneConfig& cfg) {
    const auto& sp = runner.spec();
    const uint32_t probe_tokens = std::max<uint32_t>(
        4u, std::min<uint32_t>(cfg.probe_decode_tokens, sp.max_ctx > 48u ? (sp.max_ctx - 32u) : 8u));
    const uint32_t prompt_len = std::max<uint32_t>(
        4u, std::min<uint32_t>(cfg.probe_prompt_tokens, sp.max_ctx > probe_tokens + 24u ? (sp.max_ctx - probe_tokens - 20u) : 8u));

    const auto all_prompts = builtin_bench_prompts();
    std::vector<std::vector<int32_t>> probe_prompts;
    const size_t n_probes = cfg.quick_mode ? 2u : 3u;
    for (size_t i = 0u; i < std::min(n_probes, all_prompts.size()); ++i) {
        probe_prompts.push_back(encode_bench_prompt(
            tokenizer, all_prompts[i].prompt_text, sp.vocab_size, prompt_len, prompt_len, static_cast<uint32_t>(i + 1u)));
    }

    return [&runner, suffix_drafter, composite_drafter, probe_prompts, probe_tokens](
               const AutoTuneCandidate& cand) -> AutoTuneProbeMetrics {
        AutoTuneProbeMetrics m{};
        apply_candidate_live(runner, suffix_drafter, composite_drafter, cand);

        SamplingConfig greedy{};
        greedy.temperature = 0.0f;

        uint32_t total_gen   = 0u;
        uint32_t total_upd   = 0u;
        double   total_dec   = 0.0;
        double   ttft_sum    = 0.0;
        std::vector<double> latencies;
        latencies.reserve(probe_prompts.size() * probe_tokens);

        const uint32_t max_ctx  = runner.spec().max_ctx;
        const uint32_t tree_pad = runner.tree_config().pad_to;

        for (size_t p_idx = 0u; p_idx < probe_prompts.size(); ++p_idx) {
            runner.clear_kv();
            runner.clear_prefix_cache();
            const uint32_t seq_id = static_cast<uint32_t>(500u + p_idx);

            ForwardRequest pre_req{};
            pre_req.seq_id           = seq_id;
            pre_req.tokens           = probe_prompts[p_idx];
            pre_req.sampling         = greedy;
            pre_req.capture_taps     = (runner.drafter() != nullptr);
            pre_req.use_prefix_cache = false;

            const auto tp0 = std::chrono::steady_clock::now();
            auto pr = runner.prefill(pre_req);
            const auto tp1 = std::chrono::steady_clock::now();
            if (!pr.ok()) {
                m.eval_error = pr.status().to_string();
                return m;
            }
            ttft_sum += std::chrono::duration<double, std::milli>(tp1 - tp0).count();

            int32_t cur_tok = pr.value().next_token;
            if (p_idx == 0u) {
                m.greedy_tokens.push_back(cur_tok);
            }
            if (runner.drafter() != nullptr) {
                const int32_t s0 = 0;
                (void)runner.drafter()->commit_accepted(
                    std::span<const int32_t>(&cur_tok, 1u), std::span<const int32_t>(&s0, 1u));
            }

            uint32_t gen     = 0u;
            uint32_t cur_len = pr.value().seq_len_after;
            const auto td0   = std::chrono::steady_clock::now();
            while (gen < probe_tokens) {
                const auto tu0 = std::chrono::steady_clock::now();
                if (runner.drafter() != nullptr && (cur_len + tree_pad <= max_ctx)) {
                    auto sr = runner.speculative_step(seq_id, cur_tok, greedy);
                    if (!sr.ok()) {
                        m.eval_error = sr.status().to_string();
                        return m;
                    }
                    const auto& out = sr.value();
                    const uint32_t acc = std::max<uint32_t>(1u, out.accepted_count);
                    const uint32_t take = std::min<uint32_t>(acc, probe_tokens - gen);
                    if (p_idx == 0u) {
                        for (uint32_t k = 0u; k < take; ++k) {
                            m.greedy_tokens.push_back(out.accepted_tokens[k]);
                        }
                    }
                    gen     += take;
                    cur_tok  = out.next_token;
                    cur_len  = out.seq_len_after;
                } else {
                    if (cur_len + 1u > max_ctx) {
                        break;
                    }
                    ForwardRequest dec{};
                    dec.seq_id           = seq_id;
                    dec.tokens           = std::span<const int32_t>(&cur_tok, 1u);
                    dec.sampling         = greedy;
                    dec.use_prefix_cache = false;
                    auto dr = runner.decode_step(dec);
                    if (!dr.ok()) {
                        m.eval_error = dr.status().to_string();
                        return m;
                    }
                    cur_tok = dr.value().next_token;
                    if (p_idx == 0u) {
                        m.greedy_tokens.push_back(cur_tok);
                    }
                    gen    += 1u;
                    cur_len = dr.value().seq_len_after;
                }
                const auto tu1 = std::chrono::steady_clock::now();
                latencies.push_back(std::chrono::duration<double, std::milli>(tu1 - tu0).count());
                ++total_upd;
            }
            const auto td1 = std::chrono::steady_clock::now();
            total_gen += gen;
            total_dec += std::max(1e-6, std::chrono::duration<double, std::milli>(td1 - td0).count());
            runner.free_seq(seq_id);
        }

        const auto tel = runner.telemetry();
        for (const auto& rv : tel.rank_vram) {
            m.vram_used_bytes  += rv.total_vram_used_bytes;
            m.vram_limit_bytes += rv.total_vram_capacity_bytes;
        }
        m.vram_safe      = (m.vram_limit_bytes == 0u) || (m.vram_used_bytes <= m.vram_limit_bytes);
        m.outputs_finite = (total_gen > 0u);
        m.decode_tok_s   = (total_dec > 0.0) ? (static_cast<double>(total_gen) * 1000.0) / total_dec : 0.0;
        m.tok_per_update = (total_upd > 0u) ? (static_cast<double>(total_gen) / static_cast<double>(total_upd)) : 1.0;
        m.ttft_ms        = probe_prompts.empty() ? 0.0 : (ttft_sum / static_cast<double>(probe_prompts.size()));
        if (!latencies.empty()) {
            std::sort(latencies.begin(), latencies.end());
            m.p50_ms = compute_percentile_ms(latencies, 50.0);
            m.p99_ms = compute_percentile_ms(latencies, 99.0);
        }
        return m;
    };
}

} // namespace valinor::engine::bench
