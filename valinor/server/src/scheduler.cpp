#include "valinor/server/scheduler.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace valinor::server {

namespace {

std::string make_request_id(ApiProtocol proto, uint64_t seq) {
    switch (proto) {
        case ApiProtocol::OpenAiCompletions:     return "cmpl-valinor-" + std::to_string(seq);
        case ApiProtocol::OpenAiChatCompletions: return "chatcmpl-valinor-" + std::to_string(seq);
        case ApiProtocol::AnthropicMessages:     return "msg_valinor_" + std::to_string(seq);
        case ApiProtocol::OpenAiResponses:       return "resp_valinor_" + std::to_string(seq);
    }
    return "req-valinor-" + std::to_string(seq);
}

int64_t now_steady_ns(const core::IClock* clk) {
    if (clk != nullptr) {
        return clk->steady_ns();
    }
    core::RealClock rc;
    return rc.steady_ns();
}

int64_t now_epoch_ms(const core::IClock* clk) {
    if (clk != nullptr) {
        return clk->system_epoch_ns() / 1'000'000LL;
    }
    core::RealClock rc;
    return rc.system_epoch_ns() / 1'000'000LL;
}

int64_t now_epoch_sec(const core::IClock* clk) {
    return now_epoch_ms(clk) / 1000LL;
}

void expand_vision_prompt_tokens(
    const engine::vocab::Tokenizer& tokenizer,
    const std::vector<int32_t>& raw_tokens,
    const std::vector<std::shared_ptr<const engine::vision::CachedVisionEmbedding>>& embeds,
    std::vector<int32_t>& out_tokens,
    std::vector<engine::ImageEmbeddingSpan>& out_spans) {
    out_tokens.clear();
    out_spans.clear();
    if (embeds.empty()) {
        out_tokens = raw_tokens;
        return;
    }

    const int32_t patch_id     = tokenizer.find_token_id("<|patch|>");
    const int32_t img_start_id = tokenizer.find_token_id("<|image_start|>");
    const int32_t img_end_id   = tokenizer.find_token_id("<|image_end|>");
    const int32_t fill_tok     = (patch_id >= 0) ? patch_id
                                                 : ((tokenizer.bos_token_id() >= 0) ? tokenizer.bos_token_id() : 0);

    size_t extra_tokens = 0u;
    for (const auto& e : embeds) {
        extra_tokens += e->n_vis_tokens + 2u;
    }
    out_tokens.reserve(raw_tokens.size() + extra_tokens);

    auto emit_image = [&](const engine::vision::CachedVisionEmbedding& emb, std::vector<int32_t>& dst) {
        if (img_start_id >= 0) {
            dst.push_back(img_start_id);
        }
        engine::ImageEmbeddingSpan sp{};
        sp.token_offset = static_cast<uint32_t>(dst.size());
        sp.n_tokens     = emb.n_vis_tokens;
        sp.fp16_data    = emb.fp16_embeddings;
        out_spans.push_back(sp);
        dst.insert(dst.end(), emb.n_vis_tokens, fill_tok);
        if (img_end_id >= 0) {
            dst.push_back(img_end_id);
        }
    };

    size_t img_idx = 0u;
    for (int32_t tok : raw_tokens) {
        if (patch_id >= 0 && tok == patch_id && img_idx < embeds.size()) {
            emit_image(*embeds[img_idx++], out_tokens);
        } else {
            out_tokens.push_back(tok);
        }
    }

    // If any images lacked a template placeholder (e.g. non-chat prompt or custom template),
    // prepend them cleanly right after optional leading BOS token.
    if (img_idx < embeds.size()) {
        std::vector<int32_t> prefix;
        const size_t bos_keep =
            (!out_tokens.empty() && tokenizer.bos_token_id() >= 0 && out_tokens[0] == tokenizer.bos_token_id())
                ? 1u
                : 0u;
        prefix.reserve(out_tokens.size() + extra_tokens);
        if (bos_keep == 1u) {
            prefix.push_back(out_tokens[0]);
        }
        std::vector<engine::ImageEmbeddingSpan> prefix_spans;
        while (img_idx < embeds.size()) {
            if (img_start_id >= 0) {
                prefix.push_back(img_start_id);
            }
            engine::ImageEmbeddingSpan sp{};
            sp.token_offset = static_cast<uint32_t>(prefix.size());
            sp.n_tokens     = embeds[img_idx]->n_vis_tokens;
            sp.fp16_data    = embeds[img_idx]->fp16_embeddings;
            prefix_spans.push_back(sp);
            prefix.insert(prefix.end(), embeds[img_idx]->n_vis_tokens, fill_tok);
            if (img_end_id >= 0) {
                prefix.push_back(img_end_id);
            }
            ++img_idx;
        }
        const uint32_t inserted = static_cast<uint32_t>(prefix.size() - bos_keep);
        for (auto& existing : out_spans) {
            existing.token_offset += inserted;
        }
        prefix.insert(prefix.end(), out_tokens.begin() + static_cast<ptrdiff_t>(bos_keep), out_tokens.end());
        prefix_spans.insert(prefix_spans.end(), out_spans.begin(), out_spans.end());
        out_tokens = std::move(prefix);
        out_spans  = std::move(prefix_spans);
    }
}

core::Result<engine::bench::BenchReport> run_generic_runner_benchmark(
    engine::IModelRunner& runner,
    const engine::vocab::Tokenizer* tokenizer,
    const engine::bench::BenchConfig& cfg,
    const core::IClock* clock) {
    const auto& sp = runner.spec();
    const uint32_t max_ctx = std::max<uint32_t>(64u, sp.max_ctx);
    const uint32_t decode_toks = engine::bench::resolve_decode_tokens(cfg, max_ctx);
    const auto prompts = engine::bench::builtin_bench_prompts();
    const uint32_t vocab_size = std::max<uint32_t>(32u, sp.vocab_size);

    engine::bench::BenchReport rep{};
    rep.model_name         = sp.model_name.empty() ? "valinor-model" : sp.model_name;
    rep.architecture       = sp.architecture.empty() ? "unknown" : sp.architecture;
    rep.hardware_label     = cfg.hardware_label.empty() ? "valinor-host" : cfg.hardware_label;
    rep.quant_label        = cfg.quant_label.empty() ? "generic" : cfg.quant_label;
    rep.drafter_label      = cfg.drafter_label.empty() ? "none" : cfg.drafter_label;
    rep.date_label         = cfg.date_label;
    rep.scale              = cfg.scale;
    rep.world_size         = runner.world_size();
    rep.max_ctx            = max_ctx;
    rep.speculative_active = false;

    engine::SamplingConfig samp{};
    samp.temperature = 0.0f;

    uint32_t seed_off = 0u;
    for (const auto& p : prompts) {
        runner.clear_kv();
        const uint32_t max_p = std::max<uint32_t>(4u, max_ctx - std::min<uint32_t>(decode_toks + 2u, max_ctx - 4u));
        auto ptoks = engine::bench::encode_bench_prompt(
            tokenizer, p.prompt_text, vocab_size, 8u, max_p, seed_off++);
        if (ptoks.empty()) {
            ptoks.push_back(1);
        }

        const int64_t t0 = now_steady_ns(clock);
        engine::ForwardRequest pre{};
        pre.seq_id           = 1u;
        pre.tokens           = ptoks;
        pre.sampling         = samp;
        pre.use_prefix_cache = false;
        auto pr = runner.prefill(pre);
        if (!pr.ok()) {
            return pr.status();
        }
        const int64_t t1 = now_steady_ns(clock);

        engine::bench::CategoryBenchResult cr{};
        cr.category      = std::string(p.category);
        cr.weight        = p.weight;
        cr.prompt_tokens = static_cast<uint32_t>(ptoks.size());
        cr.ttft_ms       = std::max(0.01, static_cast<double>(t1 - t0) / 1e6);

        int32_t cur_tok = pr.value().next_token;
        const int64_t td0 = now_steady_ns(clock);
        for (uint32_t d = 0u; d < decode_toks; ++d) {
            const int64_t s0 = now_steady_ns(clock);
            engine::ForwardRequest dec{};
            dec.seq_id           = 1u;
            dec.tokens           = std::span<const int32_t>(&cur_tok, 1u);
            dec.sampling         = samp;
            dec.use_prefix_cache = false;
            auto dr = runner.decode_step(dec);
            if (!dr.ok()) {
                return dr.status();
            }
            const int64_t s1 = now_steady_ns(clock);
            cr.update_latencies_ms.push_back(std::max(0.001, static_cast<double>(s1 - s0) / 1e6));
            cur_tok = dr.value().next_token;
            ++cr.generated_tokens;
            ++cr.updates;
        }
        const int64_t td1 = now_steady_ns(clock);
        cr.decode_ms      = std::max(0.01, static_cast<double>(td1 - td0) / 1e6);
        cr.decode_tok_s   = static_cast<double>(cr.generated_tokens) * 1000.0 / cr.decode_ms;
        cr.tok_per_update = (cr.updates > 0u) ? (static_cast<double>(cr.generated_tokens) / cr.updates) : 1.0;
        rep.categories.push_back(std::move(cr));
    }

    if (!cfg.skip_prefill_sweep) {
        const auto plen_list = engine::bench::resolve_prefill_lengths(cfg, max_ctx);
        for (uint32_t plen : plen_list) {
            if (plen == 0u || plen >= max_ctx) continue;
            runner.clear_kv();
            auto toks = engine::bench::build_cold_prefill_tokens(plen, vocab_size);
            const int64_t t0 = now_steady_ns(clock);
            engine::ForwardRequest pre{};
            pre.seq_id           = 1u;
            pre.tokens           = toks;
            pre.sampling         = samp;
            pre.use_prefix_cache = false;
            auto pr = runner.prefill(pre);
            if (!pr.ok()) {
                return pr.status();
            }
            const int64_t t1 = now_steady_ns(clock);
            const double ms = std::max(0.01, static_cast<double>(t1 - t0) / 1e6);
            rep.prefill.push_back(engine::bench::PrefillBenchResult{
                plen, ms, static_cast<double>(plen) * 1000.0 / ms});
        }
    }

    rep.summary = engine::bench::compute_weighted_bench_summary(rep.categories, 0u, 0.0);
    runner.clear_kv();
    return rep;
}

} // namespace

std::string_view async_task_state_name(AsyncTaskState state) noexcept {
    switch (state) {
        case AsyncTaskState::Idle:      return "idle";
        case AsyncTaskState::Running:   return "running";
        case AsyncTaskState::Completed: return "completed";
        case AsyncTaskState::Failed:    return "failed";
    }
    return "idle";
}

// ---------------------------------------------------------------------------
// Pure Zone 1 Scheduling Policies
// ---------------------------------------------------------------------------
uint32_t compute_adaptive_draft_n_max(
    uint32_t base_n_max,
    uint32_t active_decode_slots,
    uint32_t pressure_cap,
    const AdaptiveDraftCurve& curve) noexcept {
    if (base_n_max == 0u || pressure_cap == 0u || active_decode_slots == 0u) {
        return 0u;
    }
    uint32_t slot_cap = 0u;
    if (active_decode_slots == 1u) {
        slot_cap = std::min<uint32_t>(base_n_max, curve.single_slot_max);
    } else if (active_decode_slots == 2u) {
        slot_cap = std::min<uint32_t>(base_n_max, curve.two_slot_max);
    } else {
        slot_cap = std::min<uint32_t>(base_n_max, curve.high_concurrency_max);
    }
    return std::min<uint32_t>(slot_cap, pressure_cap);
}

uint32_t compute_interleave_prefill_chunk(
    uint32_t configured_chunk,
    uint32_t decode_deadline_ms,
    double last_slice_ms,
    uint32_t last_slice_tokens,
    double last_decode_ms) noexcept {
    const uint32_t base = (configured_chunk > 0u) ? configured_chunk : 128u;
    if (decode_deadline_ms == 0u) {
        return base;
    }
    const double deadline_d = static_cast<double>(decode_deadline_ms);
    const bool   has_decode = (last_decode_ms > 0.0) && std::isfinite(last_decode_ms);
    // Remaining budget inside decode_deadline_ms after accounting for the interleaved decode step + 3 ms slack.
    const double hi_budget       = std::max(1.0, deadline_d * 0.85);
    const double lo_budget       = std::min(8.0, hi_budget);
    const double slice_budget_ms = has_decode
                                       ? std::clamp(deadline_d - last_decode_ms - 3.0, lo_budget, hi_budget)
                                       : (deadline_d * 0.72);
    // Conservative cold-start fallback when no bounded slice has been timed yet:
    //   - Without decode telemetry: exact ~64 tok @ 50 ms
    //   - With fast decode telemetry (e.g. <= 35% of deadline leaving >= 65% for prefill): start at 128 tok
    if (!(last_slice_ms > 0.0) || !std::isfinite(last_slice_ms) || last_slice_tokens < 16u) {
        if (has_decode && last_decode_ms <= deadline_d * 0.35) {
            const uint64_t scaled = (static_cast<uint64_t>(decode_deadline_ms) * 128ULL) / 50ULL;
            const uint32_t snapped = static_cast<uint32_t>(std::clamp<uint64_t>(scaled & ~15ULL, 16ULL, 128ULL));
            return std::min<uint32_t>(base, snapped);
        }
        const uint64_t scaled  = (static_cast<uint64_t>(decode_deadline_ms) * 64ULL) / 50ULL;
        const uint32_t snapped = static_cast<uint32_t>(std::clamp<uint64_t>(scaled & ~15ULL, 16ULL, 128ULL));
        return std::min<uint32_t>(base, snapped);
    }

    // Closed-loop hysteresis control against actual bounded-slice duration vs slice_budget_ms:
    //   - < 90% of slice_budget_ms: grow smoothly (+32 tok up to 128)
    //   - > 105% of slice_budget_ms: shrink proportionally to fit inside slice_budget_ms
    //   - [90%, 105%] deadband: hold steady (zero oscillation)
    const uint32_t cur_snapped = std::clamp<uint32_t>(last_slice_tokens & ~15u, 16u, 128u);
    if (last_slice_ms < slice_budget_ms * 0.90) {
        const uint32_t grown = std::min<uint32_t>(128u, cur_snapped + 32u);
        return std::min<uint32_t>(base, grown);
    }
    if (last_slice_ms > slice_budget_ms * 1.05) {
        const double   scaled = std::clamp(static_cast<double>(cur_snapped) * (slice_budget_ms / last_slice_ms), 16.0, 128.0);
        uint32_t       shrunk = static_cast<uint32_t>(static_cast<uint64_t>(scaled) & ~15ULL);
        shrunk                = std::clamp<uint32_t>(shrunk, 16u, 128u);
        if (shrunk >= cur_snapped && cur_snapped > 16u) {
            shrunk = cur_snapped - 16u;
        }
        return std::min<uint32_t>(base, shrunk);
    }
    return std::min<uint32_t>(base, cur_snapped);
}

size_t select_next_prefill_slot_index(
    std::span<const PrefillCandidateInfo> candidates,
    uint32_t max_deferrals) noexcept {
    if (candidates.empty()) {
        return 0u;
    }
    size_t best_idx = 0u;
    for (size_t i = 1u; i < candidates.size(); ++i) {
        const auto& c    = candidates[i];
        const auto& best = candidates[best_idx];
        const bool  c_aged    = (max_deferrals > 0u) && (c.deferred_turns >= max_deferrals);
        const bool  best_aged = (max_deferrals > 0u) && (best.deferred_turns >= max_deferrals);
        if (c_aged != best_aged) {
            if (c_aged) {
                best_idx = i;
            }
            continue;
        }
        if (c_aged && best_aged) {
            if (c.deferred_turns > best.deferred_turns ||
                (c.deferred_turns == best.deferred_turns && c.t_start_ns < best.t_start_ns)) {
                best_idx = i;
            }
            continue;
        }
        if (c.remaining_tokens < best.remaining_tokens ||
            (c.remaining_tokens == best.remaining_tokens && c.t_start_ns < best.t_start_ns)) {
            best_idx = i;
        }
    }
    return best_idx;
}

size_t select_next_queued_job_index(
    std::span<const QueueCandidateInfo> candidates,
    int64_t now_ns,
    int64_t aging_step_ns) noexcept {
    if (candidates.empty()) {
        return 0u;
    }
    size_t  best_idx   = 0u;
    int64_t best_score = std::numeric_limits<int64_t>::min();
    int64_t best_enq   = std::numeric_limits<int64_t>::max();

    for (size_t i = 0u; i < candidates.size(); ++i) {
        const auto&   c       = candidates[i];
        const int64_t wait_ns = (now_ns > c.enqueue_ns) ? (now_ns - c.enqueue_ns) : 0LL;
        const int64_t boost   = (aging_step_ns > 0LL)
                                    ? std::min<int64_t>(4LL, wait_ns / aging_step_ns)
                                    : 0LL;
        const int64_t score   = static_cast<int64_t>(c.priority) + boost;
        if (score > best_score || (score == best_score && c.enqueue_ns < best_enq)) {
            best_score = score;
            best_enq   = c.enqueue_ns;
            best_idx   = i;
        }
    }
    return best_idx;
}

PreTtftHeaderCandidates probe_pre_ttft_header_candidates(
    const engine::vocab::Tokenizer& tokenizer,
    ParserFormat format) {
    PreTtftHeaderCandidates out{};
    if (!tokenizer.valid() || format == ParserFormat::Plain) {
        return out;
    }

    engine::vocab::EncodeOptions enc_opts{};
    enc_opts.add_bos       = false;
    enc_opts.add_eos       = false;
    enc_opts.parse_special = true;

    auto add_seq = [&](std::string_view text) {
        auto enc = tokenizer.encode(text, enc_opts);
        if (!enc.ok() || enc.value().size() < 2u || enc.value().size() > engine::DraftTree::kMaxNodes) {
            return;
        }
        if (std::find(out.sequences.begin(), out.sequences.end(), enc.value()) == out.sequences.end()) {
            out.sequences.push_back(std::move(enc.value()));
        }
    };

    if (format == ParserFormat::MuseAtem) {
        // Priority order: thinking/self header first so primary DFS spine skips KV compaction!
        constexpr std::array<std::string_view, 7> kMuseHeaders = {
            " to=self<|message|>",
            " to=user<|message|>",
            " to=commentary<|message|>",
            "to=self<|message|>",
            "to=user<|message|>",
            "<|start|>assistant to=self<|message|>",
            "<|start|>assistant to=user<|message|>",
        };
        for (std::string_view h : kMuseHeaders) {
            add_seq(h);
        }
    } else if (format == ParserFormat::GenericThink) {
        add_seq("<think>\n");
        add_seq("<think>");
    }
    return out;
}

engine::DraftTree build_pre_ttft_header_tree(
    int32_t anchor_token,
    const PreTtftHeaderCandidates& candidates,
    uint32_t pad_to) {
    struct TrieNode {
        int32_t               tok = 0;
        std::vector<uint32_t> children;
    };

    std::vector<TrieNode> trie;
    trie.push_back(TrieNode{anchor_token, {}});

    for (const auto& seq : candidates.sequences) {
        if (seq.size() < 2u || seq[0] != anchor_token) {
            continue;
        }
        uint32_t cur = 0u;
        for (size_t i = 1u; i < seq.size(); ++i) {
            const int32_t tok = seq[i];
            uint32_t next_idx = static_cast<uint32_t>(trie.size());
            for (uint32_t child : trie[cur].children) {
                if (trie[child].tok == tok) {
                    next_idx = child;
                    break;
                }
            }
            if (next_idx == static_cast<uint32_t>(trie.size())) {
                if (trie.size() >= engine::DraftTree::kMaxNodes) {
                    break;
                }
                trie.push_back(TrieNode{tok, {}});
                trie[cur].children.push_back(next_idx);
            }
            cur = next_idx;
        }
    }

    engine::DraftTree tree{};
    tree.tokens.fill(0);
    tree.parents.fill(-1);
    tree.draft_probs.fill(1.0f);

    uint32_t out_n = 0u;
    auto emit_dfs = [&](auto& self, uint32_t trie_idx, int32_t parent_slot) -> void {
        const uint32_t my_slot = out_n++;
        tree.tokens[my_slot]      = trie[trie_idx].tok;
        tree.parents[my_slot]     = parent_slot;
        // Pre-TTFT header trees are deterministic candidate sets (not stochastic samples from q);
        // point-mass 1.0f activates exact lossless sequential tree verification on temp > 0.
        tree.draft_probs[my_slot] = 1.0f;
        for (uint32_t child : trie[trie_idx].children) {
            self(self, child, static_cast<int32_t>(my_slot));
        }
    };
    emit_dfs(emit_dfs, 0u, -1);

    tree.n_nodes = out_n;
    tree.pad_to  = std::clamp<uint32_t>(pad_to, out_n, engine::DraftTree::kMaxNodes);
    (void)tree.finalize_and_validate();
    return tree;
}

// ---------------------------------------------------------------------------
// JobHandle
// ---------------------------------------------------------------------------
bool JobHandle::pop_event(StreamEvent& out) {
    if (!ch_) {
        return false;
    }
    std::unique_lock<std::mutex> lk(ch_->mu);
    ch_->cv.wait(lk, [&]() { return !ch_->events.empty() || ch_->closed; });
    if (ch_->events.empty()) {
        return false;
    }
    out = std::move(ch_->events.front());
    ch_->events.pop_front();
    return true;
}

core::Result<InferenceResult> JobHandle::wait_for_result() {
    StreamEvent ev{};
    while (pop_event(ev)) {
        if (ev.kind == StreamEvent::Kind::Completed) {
            return std::move(ev.result);
        }
        if (ev.kind == StreamEvent::Kind::Error) {
            return ev.error;
        }
    }
    return core::Status::Error(core::ErrorCode::InternalError, "request channel closed before completion");
}

void JobHandle::cancel() noexcept {
    if (!ch_) {
        return;
    }
    ch_->cancelled.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(ch_->mu);
    ch_->cv.notify_all();
}

// ---------------------------------------------------------------------------
// ScopedVisionLeaseGuard (Zone 1 Pure Host RAII)
// ---------------------------------------------------------------------------
ScopedVisionLeaseGuard::ScopedVisionLeaseGuard(
    engine::IModalityEncoder* encoder,
    engine::IDrafter* drafter,
    engine::runtime::VramArena* arena,
    const engine::runtime::HipStream* stream,
    std::function<void()> release_staging_cb) noexcept
    : encoder_(encoder),
      drafter_(drafter),
      arena_(arena),
      stream_(stream) {
    if (encoder_ == nullptr || arena_ == nullptr) {
        return;
    }
    const bool drafter_already_evicted = (drafter_ != nullptr && drafter_->is_evicted());
    if (encoder_->is_gpu_resident()) {
        gpu_ready_       = true;
        release_on_exit_ = drafter_already_evicted;
        return;
    }
    auto st = encoder_->acquire_gpu_lease(*arena_);
    if (st.ok()) {
        gpu_ready_       = true;
        release_on_exit_ = drafter_already_evicted;
        return;
    }
    if (st.code == core::ErrorCode::OutOfMemory) {
        if (drafter_ != nullptr && !drafter_already_evicted) {
            if (release_staging_cb) {
                release_staging_cb();
            }
            if (drafter_->evict_for_prefill().ok()) {
                evicted_drafter_ = true;
                st = encoder_->acquire_gpu_lease(*arena_);
                gpu_ready_ = st.ok();
            }
        } else if (release_staging_cb) {
            release_staging_cb();
            st = encoder_->acquire_gpu_lease(*arena_);
            if (st.ok()) {
                gpu_ready_       = true;
                release_on_exit_ = drafter_already_evicted;
            }
        }
    }
    if (!gpu_ready_) {
        (void)core::log_diag_warn(
            "server",
            "vision",
            "Vision encoder GPU lease unavailable; downgraded to CPU ViT fallback",
            "error=" + st.to_string() + " evicted_drafter=" + std::string(evicted_drafter_ ? "yes" : "no") +
                " fallback=cpu_vit",
            "Enable --mmproj-lazy-gpu, reduce --ctx-size for more VRAM headroom, or pass --no-mmproj-offload.");
    }
}

ScopedVisionLeaseGuard::~ScopedVisionLeaseGuard() noexcept {
    if (evicted_drafter_ || release_on_exit_) {
        encoder_->release_gpu_lease();
    }
    if (evicted_drafter_ && stream_ != nullptr) {
        if (auto st = drafter_->restore_after_prefill(*stream_, *arena_); !st.ok()) {
            (void)core::log_diag_warn(
                "server",
                "vision",
                "Failed to restore evicted drafter after vision GPU lease release",
                "error=" + st.to_string(),
                "Check GPU VRAM headroom / ROCm health or restart the server with --mmproj-lazy-gpu.");
        }
    }
}

bool release_vision_lease_if_drafter_evicted(
    engine::IModalityEncoder* encoder,
    bool encoder_lazy_gpu,
    const engine::IDrafter* drafter) noexcept {
    if (drafter != nullptr && drafter->is_evicted() &&
        encoder != nullptr && encoder_lazy_gpu && encoder->is_gpu_resident()) {
        encoder->release_gpu_lease();
        return true;
    }
    return false;
}

OomDiagnosticRoute classify_slot_oom_diagnostic(std::string_view err_msg) noexcept {
    const bool is_dyn_pool =
        (err_msg.find("DynamicPool") != std::string_view::npos) ||
        (err_msg.find("dynamic pool") != std::string_view::npos) ||
        (err_msg.find("drafter") != std::string_view::npos) ||
        (err_msg.find("vision") != std::string_view::npos);
    if (is_dyn_pool) {
        return OomDiagnosticRoute{
            "dynamic-pool",
            "DynamicPool VRAM lease exhausted",
            "Enable --mmproj-lazy-gpu, reduce --ctx-size (-c), or retry after active requests finish."};
    }
    const bool is_max_ctx =
        (err_msg.find("max_ctx") != std::string_view::npos) ||
        (err_msg.find("context length") != std::string_view::npos);
    if (is_max_ctx) {
        return OomDiagnosticRoute{
            "context",
            "Sequence exceeded configured max_ctx limit",
            "Shorten the prompt / max_tokens or restart valinor-server with a larger --ctx-size (-c)."};
    }
    return OomDiagnosticRoute{
        "kv-pool",
        "KV / SWA physical block pool exhausted",
        "Retry after active requests finish, or reduce --ctx-size (-c) / --parallel (-np) / use -ctk q8 -ctv q4."};
}

// ---------------------------------------------------------------------------
// ServerScheduler
// ---------------------------------------------------------------------------
ServerScheduler::ServerScheduler(
    SchedulerConfig cfg,
    std::unique_ptr<engine::IModelRunner> runner,
    std::unique_ptr<engine::IDrafter> drafter,
    engine::vocab::Tokenizer tokenizer,
    ChatTemplateEngine chat_template,
    RuntimeConfigStore* runtime_config,
    const core::IClock* clock,
    std::shared_ptr<core::SystemHealthGuard> health_guard,
    const ApiKeyStore* api_keys,
    std::shared_ptr<ConversationCacheManager> conversation_cache,
    ModelLoaderFn model_loader,
    std::shared_ptr<void> initial_aux_owner,
    std::shared_ptr<engine::vision::MuseVisionEncoder> initial_vision_encoder,
    MonitorStore* monitor_store,
    std::shared_ptr<engine::IModalityEncoder> initial_modality_encoder,
    std::shared_ptr<engine::hooks::LoraHook> initial_lora_hook)
    : cfg_(std::move(cfg)),
      tokenizer_(std::move(tokenizer)),
      chat_template_(std::move(chat_template)),
      lora_hook_(std::move(initial_lora_hook)),
      runner_(std::move(runner)),
      vision_encoder_(std::move(initial_vision_encoder)),
      modality_encoder_(vision_encoder_ ? std::static_pointer_cast<engine::IModalityEncoder>(vision_encoder_)
                                        : std::move(initial_modality_encoder)),
      modality_lazy_gpu_(vision_encoder_ ? vision_encoder_->config().lazy_gpu : true),
      aux_owner_(std::move(initial_aux_owner)),
      drafter_(std::move(drafter)),
      model_loader_(std::move(model_loader)),
      runtime_config_(runtime_config),
      clock_(clock),
      health_guard_(std::move(health_guard)),
      api_keys_(api_keys),
      cache_manager_(std::move(conversation_cache)),
      monitor_store_(monitor_store) {
    cfg_.num_slots = std::clamp<uint32_t>(cfg_.num_slots, 1u, engine::runtime::kMaxParallelSlots);
    if (cfg_.interleave_prefill_chunk == 0u) {
        cfg_.interleave_prefill_chunk = 128u;
    }

    const uint32_t n_slots = cfg_.num_slots;
    slots_.resize(n_slots);
    slot_snapshots_.resize(n_slots);
    for (uint32_t i = 0u; i < n_slots; ++i) {
        slots_[i].slot_id          = i;
        slots_[i].seq_id           = i + 1u;
        slot_snapshots_[i].slot_id = i;
    }

    if (runtime_config_ != nullptr) {
        auto snap = runtime_config_->snapshot();
        if (cfg_.idle_unload_sec > 0u && snap.idle_unload_sec == 0u) {
            snap.idle_unload_sec = cfg_.idle_unload_sec;
        }
        if (!cfg_.auto_reload_on_request) {
            snap.auto_reload_on_request = false;
        }
        if (!cfg_.enable_prompt_cache) {
            snap.enable_prompt_cache = false;
        }
        runtime_config_->reset(std::move(snap));
    }

    if (runner_) {
        std::string init_id = cfg_.model_id;
        if (init_id.empty()) {
            init_id = runner_->spec().model_name;
        }
        if (init_id.empty()) {
            init_id = "valinor-model";
        }
        last_load_spec_ = cfg_.initial_load_spec;
        if (last_load_spec_.model_path.empty()) {
            last_load_spec_.model_path = cfg_.model_path;
        }
        if (last_load_spec_.draft_model_path.empty()) {
            last_load_spec_.draft_model_path = cfg_.draft_model_path;
        }
        if (last_load_spec_.mmproj_path.empty()) {
            last_load_spec_.mmproj_path = cfg_.mmproj_path;
        }
        if (last_load_spec_.loop_adapter_path.empty()) {
            last_load_spec_.loop_adapter_path = cfg_.loop_adapter_path;
        }
        ever_loaded_      = true;
        idle_unloaded_    = false;
        last_activity_ns_ = now_steady_ns(clock_);
        install_active_model_locked_or_worker(
            std::move(init_id),
            cfg_.model_path,
            cfg_.draft_model_path,
            cfg_.mmproj_path,
            cfg_.loop_adapter_path,
            /*sync_cache_manager=*/false);
    } else {
        sync_cached_model_state();
    }
}

void ServerScheduler::rebuild_grammar_cache_for_tokenizer() {
    grammar_cache_ = engine::spec::GrammarCompilerCache{};
    if (cfg_.enable_grammar_cache && tokenizer_.valid()) {
        const auto vkind = tokenizer_.uses_gpt2_byte_encoding()
                               ? engine::spec::GrammarVocabKind::ByteLevel
                               : engine::spec::GrammarVocabKind::Raw;
        auto gc = engine::spec::GrammarCompilerCache::create(
            tokenizer_.raw_vocab(), vkind, tokenizer_.eog_token_ids(false), 2);
        if (gc.ok()) {
            grammar_cache_ = std::move(gc.value());
        }
    }
}

void ServerScheduler::install_active_model_locked_or_worker(
    std::string model_id,
    std::string model_path,
    std::string draft_model_path,
    std::string mmproj_path,
    std::string loop_adapter_path,
    bool sync_cache_manager) {
    cfg_.model_id          = std::move(model_id);
    cfg_.model_path        = std::move(model_path);
    cfg_.draft_model_path  = std::move(draft_model_path);
    cfg_.mmproj_path       = std::move(mmproj_path);
    cfg_.loop_adapter_path = std::move(loop_adapter_path);
    parser_format_         = cfg_.auto_detect_parser
                                 ? chat_template_.recommended_parser_format()
                                 : cfg_.forced_parser_format;
    pre_ttft_header_candidates_ = probe_pre_ttft_header_candidates(tokenizer_, parser_format_);

    if (runner_) {
        if (drafter_) {
            runner_->set_drafter(drafter_.get());
        }
        if (runtime_config_ != nullptr) {
            const auto rc = runtime_config_->snapshot();
            runner_->set_graphs_enabled(!rc.no_graphs);
            if (drafter_) {
                drafter_->set_graphs_enabled(!rc.no_graphs);
            }
            engine::TreeConfig tcfg{};
            tcfg.alpha     = rc.tree_alpha;
            tcfg.min_p     = rc.tree_min_p;
            tcfg.max_nodes = std::min<uint32_t>(rc.draft_n_max, engine::DraftTree::kMaxNodes);
            tcfg.pad_to    = engine::DraftTree::kMaxNodes;
            populate_tree_eog_exclusions(tcfg);
            runner_->set_tree_config(tcfg);
            last_applied_tree_n_ = tcfg.max_nodes;
            runner_->set_kernel_toggles(
                rc.disable_fusion, rc.dense_f16, rc.wres_fuse, rc.moe_shadow_patch);
            runner_->set_profile_roofline(rc.profile_roofline);
            runtime_config_->set_loop_count_silent(runner_->spec().loop_config.loop_count);
        }
    }

    rebuild_grammar_cache_for_tokenizer();

    const bool prompt_cache_on =
        (runtime_config_ != nullptr) ? runtime_config_->snapshot().enable_prompt_cache : cfg_.enable_prompt_cache;
    if (sync_cache_manager && cache_manager_ != nullptr && runner_) {
        (void)cache_manager_->initialize(runner_->kv_cache_fingerprint());
        cache_manager_->start();
        if (prompt_cache_on) {
            (void)cache_manager_->prewarm_learned_prefixes(*runner_);
        }
    }

    sync_cached_model_state();
    refresh_cached_telemetry();

    if (runner_) {
        const uint32_t base_n_max =
            (runtime_config_ != nullptr) ? runtime_config_->snapshot().draft_n_max : 0u;
        if (health_guard_) {
            uint64_t max_rank_used = 0u;
            const auto tel = runner_->telemetry();
            for (const auto& rv : tel.rank_vram) {
                max_rank_used = std::max<uint64_t>(max_rank_used, rv.total_vram_used_bytes);
            }
            (void)health_guard_->capture_baseline_vram_bytes(max_rank_used);
            const auto dec = health_guard_->evaluate(cfg_.num_slots, base_n_max, /*force_poll=*/true);
            const uint32_t init_n_max = compute_adaptive_draft_n_max(
                base_n_max, 1u, dec.draft_n_max_cap, cfg_.adaptive_draft_curve);
            std::lock_guard<std::mutex> lk(state_mu_);
            cached_health_      = dec;
            active_draft_n_max_ = init_n_max;
        } else {
            const uint32_t init_n_max = compute_adaptive_draft_n_max(
                base_n_max, 1u, base_n_max, cfg_.adaptive_draft_curve);
            std::lock_guard<std::mutex> lk(state_mu_);
            active_draft_n_max_ = init_n_max;
        }
    }
}

void ServerScheduler::sync_cached_model_state() {
    std::lock_guard<std::mutex> lk(state_mu_);
    if (runner_) {
        const auto& sp            = runner_->spec();
        cached_model_state_       = ModelState::Loaded;
        cached_idle_unloaded_     = false;
        cached_model_id_          = cfg_.model_id;
        cached_model_path_        = cfg_.model_path;
        cached_draft_model_path_  = cfg_.draft_model_path;
        cached_drafter_name_      = !cfg_.draft_model_path.empty()
                                        ? std::string("DFlash2")
                                        : (drafter_ ? std::string("Suffix") : std::string{});
        cached_mmproj_path_       = cfg_.mmproj_path;
        cached_loop_adapter_path_ = cfg_.loop_adapter_path;
        cached_vision_ref_        = vision_encoder_;
        cached_lora_ids_          = lora_hook_ ? lora_hook_->registry().list_ids() : std::vector<std::string>{};
        cached_architecture_      = sp.architecture.empty() ? std::string("unknown") : sp.architecture;
        cached_max_ctx_           = sp.max_ctx;
        cached_world_size_        = runner_->world_size();
        cached_loop_config_       = sp.loop_config;
        cached_loop_count_active_ = (sp.loop_config.loop_count > 0u) ? sp.loop_config.loop_count : 1u;
        cached_last_activity_ns_  = last_activity_ns_;
    } else {
        cached_model_state_       = ModelState::Unloaded;
        cached_idle_unloaded_     = idle_unloaded_;
        cached_model_id_.clear();
        cached_model_path_.clear();
        cached_draft_model_path_.clear();
        cached_drafter_name_.clear();
        cached_mmproj_path_.clear();
        cached_loop_adapter_path_.clear();
        cached_vision_ref_.reset();
        cached_lora_ids_.clear();
        cached_architecture_      = "none";
        cached_max_ctx_           = 0u;
        cached_world_size_        = 0u;
        cached_loop_config_       = engine::LoopConfig{};
        cached_loop_count_active_ = 1u;
        cached_last_activity_ns_  = 0;
        cached_tel_               = engine::RunnerTelemetry{};
        cached_roofline_          = std::nullopt;
    }
}

void ServerScheduler::enqueue_pending_idle_park(
    std::vector<int32_t> tokens,
    uint32_t l_full,
    uint32_t l_prompt,
    bool pinned,
    uint64_t lora_fingerprint) {
    if (l_full < engine::kernels::kKvBlockSize || tokens.size() < l_full) {
        return;
    }
    tokens.resize(l_full);

    // Replace any earlier pending snapshot in the SAME LoRA namespace that is superseded by this one
    // so rapid multi-turn sessions (Turn 1 -> 2 -> 3 -> 4 -> 5) never queue duplicate exports.
    // Never drop a queued pinned learned-prefix snapshot when enqueueing a newer unpinned turn!
    for (auto it = pending_idle_parks_.begin(); it != pending_idle_parks_.end();) {
        if (it->lora_fingerprint != lora_fingerprint) {
            ++it;
            continue;
        }
        if (pinned) {
            if (it->pinned && it->tokens == tokens) {
                it = pending_idle_parks_.erase(it);
                continue;
            }
        } else if (!it->pinned) {
            const bool is_prefix =
                (it->tokens.size() <= tokens.size()) &&
                std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin());
            if (is_prefix) {
                it = pending_idle_parks_.erase(it);
                continue;
            }
        }
        ++it;
    }
    constexpr size_t kMaxPendingParks = 8u;
    if (pending_idle_parks_.size() >= kMaxPendingParks) {
        auto evict_it = std::find_if(
            pending_idle_parks_.begin(),
            pending_idle_parks_.end(),
            [](const PendingIdlePark& e) { return !e.pinned; });
        pending_idle_parks_.erase(
            evict_it != pending_idle_parks_.end() ? evict_it : pending_idle_parks_.begin());
    }

    PendingIdlePark p{};
    p.tokens           = std::move(tokens);
    p.l_full           = l_full;
    p.l_prompt         = l_prompt;
    p.ready_at_ns      = now_steady_ns(clock_) +
                         static_cast<int64_t>(cfg_.idle_park_delay_ms) * 1'000'000LL;
    p.pinned           = pinned;
    p.lora_fingerprint = lora_fingerprint;
    pending_idle_parks_.push_back(std::move(p));
}

int64_t ServerScheduler::next_idle_park_due_ns() const noexcept {
    const int64_t delay_ns    = static_cast<int64_t>(cfg_.idle_park_delay_ms) * 1'000'000LL;
    const int64_t idle_due_ns = last_activity_ns_ + delay_ns;
    if (pending_idle_parks_.empty()) {
        return idle_due_ns;
    }
    return std::max(pending_idle_parks_.front().ready_at_ns, idle_due_ns);
}

void ServerScheduler::flush_pending_idle_parks(bool force_all) {
    if (pending_idle_parks_.empty()) {
        return;
    }
    if (cache_manager_ == nullptr || !cache_manager_->is_parking_enabled() || runner_ == nullptr) {
        pending_idle_parks_.clear();
        return;
    }

    constexpr uint32_t kBs = engine::kernels::kKvBlockSize;
    const uint64_t saved_runner_lora_fp = runner_->active_lora_fingerprint();

    while (!pending_idle_parks_.empty()) {
        if (!force_all) {
            const int64_t now_ns = now_steady_ns(clock_);
            if (next_idle_park_due_ns() > now_ns) {
                break;
            }
            bool incoming_work = false;
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                incoming_work = stop_requested_ || !control_queue_.empty() || !job_queue_.empty();
            }
            if (incoming_work) {
                // Yield immediately to incoming requests so warm Turn N+1 suffers ZERO D2H stall!
                break;
            }
        }

        PendingIdlePark item = std::move(pending_idle_parks_.front());
        pending_idle_parks_.erase(pending_idle_parks_.begin());

        runner_->set_active_lora_fingerprint(item.lora_fingerprint);
        const std::span<const int32_t> full_span(item.tokens.data(), item.l_full);
        if (item.pinned) {
            if (!cache_manager_->has_pinned_prefix(full_span, item.lora_fingerprint)) {
                if (auto snap = runner_->export_prefix_kv(0u, full_span); snap.ok()) {
                    cache_manager_->park_snapshot(std::move(snap.value()), /*pinned=*/true);
                } else if (snap.error_code() == core::ErrorCode::NotFound) {
                    (void)core::log_diag_info(
                        "server",
                        "kv-cache",
                        "Skipped deferred pinned prefix KV export after SWA/VRAM eviction",
                        "prefix_tokens=" + std::to_string(item.l_full));
                } else {
                    (void)core::log_diag_warn(
                        "server",
                        "kv-cache",
                        "Deferred pinned prefix KV export failed",
                        "prefix_tokens=" + std::to_string(item.l_full) +
                            " error=" + snap.status().to_string(),
                        "Prefix remains tracked in metadata and will re-export on future promotion.");
                }
            }
        } else if (!cache_manager_->has_exact_prefix(full_span, item.lora_fingerprint)) {
            const uint32_t swa_floor =
                (item.l_prompt >= kBs && item.l_prompt < item.l_full) ? item.l_prompt : 0u;
            if (auto snap = runner_->export_prefix_kv_with_swa_floor(0u, full_span, swa_floor);
                snap.ok()) {
                cache_manager_->park_snapshot(std::move(snap.value()), /*pinned=*/false);
            }
        }
    }
    runner_->set_active_lora_fingerprint(saved_runner_lora_fp);
}

void ServerScheduler::park_slot_kv_on_finish(SlotContext& slot) {
    if (!slot.should_park_on_finish || !slot.allow_prompt_cache ||
        slot.restored_loop || !slot.slot_image_spans.empty() ||
        cache_manager_ == nullptr || !cache_manager_->is_parking_enabled() || runner_ == nullptr) {
        return;
    }
    // Flush deferred learned-prefixes.json writes cleanly AFTER [DONE] (outside TTFT!)
    cache_manager_->flush_learned_prefixes();

    const uint64_t saved_runner_lora_fp = runner_->active_lora_fingerprint();
    runner_->set_active_lora_fingerprint(slot.lora_fingerprint);

    constexpr uint32_t kBs = engine::kernels::kKvBlockSize;

    // 1. Export & persist newly promoted learned system-prompt prefix (pinned = true) ONCE.
    //    On ALL_VRAM rigs, SWA tail is pinned in VRAM prefix_tree_ so we defer the ~183 MB D2H
    //    export until true server idle (or clean unload/shutdown). On tight-KV DENSE_HOST_STREAM
    //    rigs (overflow_ffn_layer_count > 0), SWA pin headroom is too small to pin the 2048-tok
    //    SWA tail, so export immediately AFTER [DONE] while slot.seq_id's SWA blocks are still live!
    uint32_t promoted_tokens = 0u;
    if (slot.pending_learned_prefix_tokens >= kBs &&
        slot.pending_learned_prefix_tokens <= slot.prompt_tokens_vec.size()) {
        const std::span<const int32_t> pspan(
            slot.prompt_tokens_vec.data(), slot.pending_learned_prefix_tokens);
        if (!cache_manager_->has_pinned_prefix(pspan, slot.lora_fingerprint)) {
            const bool immediate_pinned_export =
                (cfg_.idle_park_delay_ms == 0u) ||
                (runner_->telemetry().overflow_ffn_layer_count > 0u);
            if (immediate_pinned_export) {
                if (auto snap = runner_->export_prefix_kv(slot.seq_id, pspan); snap.ok()) {
                    cache_manager_->park_snapshot(std::move(snap.value()), /*pinned=*/true);
                } else {
                    (void)core::log_diag_warn(
                        "server",
                        "kv-cache",
                        "Pinned prefix KV export failed on turn completion",
                        "prefix_tokens=" + std::to_string(slot.pending_learned_prefix_tokens) +
                            " error=" + snap.status().to_string(),
                        "Prefix remains tracked in metadata and will retry on future promotion.");
                }
            } else {
                const uint32_t swa_window = std::max(
                    runner_->spec().swa_window, runner_->kv_cache_fingerprint().swa_window);
                bool can_defer_vram = true;
                if (swa_window > 0u && slot.prompt_tokens_vec.size() > slot.pending_learned_prefix_tokens) {
                    const std::span<const int32_t> probe_span(
                        slot.prompt_tokens_vec.data(),
                        static_cast<size_t>(slot.pending_learned_prefix_tokens) + 1u);
                    can_defer_vram =
                        (runner_->match_vram_prefix_tokens(probe_span) >= slot.pending_learned_prefix_tokens);
                }
                if (can_defer_vram) {
                    enqueue_pending_idle_park(
                        slot.prompt_tokens_vec,
                        slot.pending_learned_prefix_tokens,
                        slot.pending_learned_prefix_tokens,
                        /*pinned=*/true,
                        slot.lora_fingerprint);
                }
            }
        }
        promoted_tokens = slot.pending_learned_prefix_tokens;
    }

    // 2. Unpinned conversation snapshot (l_full):
    //    Blocks remain hot in VRAM prefix_tree_ for instant 0-copy Turn N+1 reuse!
    //    Defer the ~183 MB D2H export until idle_park_delay_ms of idle time (or clean stop/unload)
    //    so active multi-turn sessions incur ZERO worker-thread D2H stall between turns (CAT5-B1).
    const uint32_t seq_len = std::min<uint32_t>(
        slot.seq_len_current, static_cast<uint32_t>(slot.full_history.size()));
    const uint32_t l_full   = (seq_len / kBs) * kBs;
    const uint32_t l_prompt = (static_cast<uint32_t>(slot.prompt_tokens_vec.size()) / kBs) * kBs;

    if (l_full >= kBs && l_full != promoted_tokens) {
        if (cfg_.idle_park_delay_ms == 0u) {
            const std::span<const int32_t> full_span(slot.full_history.data(), l_full);
            if (!cache_manager_->has_exact_prefix(full_span, slot.lora_fingerprint)) {
                const uint32_t swa_floor = (l_prompt >= kBs && l_prompt < l_full) ? l_prompt : 0u;
                if (auto snap = runner_->export_prefix_kv_with_swa_floor(slot.seq_id, full_span, swa_floor);
                    snap.ok()) {
                    cache_manager_->park_snapshot(std::move(snap.value()), /*pinned=*/false);
                }
            }
        } else {
            enqueue_pending_idle_park(slot.full_history, l_full, l_prompt, /*pinned=*/false, slot.lora_fingerprint);
        }
    }
    runner_->set_active_lora_fingerprint(saved_runner_lora_fp);
}

ServerScheduler::~ServerScheduler() {
    stop();
}

void ServerScheduler::start() {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (running_) {
            return;
        }
    }
    if (cache_manager_ != nullptr) {
        if (!cache_manager_->is_initialized() && runner_) {
            (void)cache_manager_->initialize(runner_->kv_cache_fingerprint());
        }
        cache_manager_->start();
        const bool prompt_cache_on =
            (runtime_config_ != nullptr) ? runtime_config_->snapshot().enable_prompt_cache : cfg_.enable_prompt_cache;
        if (runner_ && prompt_cache_on) {
            (void)cache_manager_->prewarm_learned_prefixes(*runner_);
        }
        refresh_cached_telemetry();
    }
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (running_) {
        return;
    }
    stop_requested_ = false;
    running_        = true;
    worker_         = std::thread([this]() { worker_loop(); });
}

void ServerScheduler::stop() {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (!running_) {
            return;
        }
        stop_requested_ = true;
        for (auto& j : job_queue_) {
            j.ch->cancelled.store(true, std::memory_order_release);
            push_event(
                j.ch,
                StreamEvent{StreamEvent::Kind::Error, {}, {},
                            core::Status::Error(core::ErrorCode::InternalError, "server shutting down")},
                true);
        }
        job_queue_.clear();
        for (auto& cop : control_queue_) {
            std::lock_guard<std::mutex> dlk(cop->done_mu);
            cop->status = core::Status::Cancelled("server shutting down");
            cop->done   = true;
            cop->done_cv.notify_all();
        }
        control_queue_.clear();
    }
    queue_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    if (cache_manager_ != nullptr) {
        cache_manager_->stop();
    }
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        running_        = false;
        stop_requested_ = false;
    }
}

JobHandle ServerScheduler::submit(InferenceRequest req) {
    if (req.request_id.empty()) {
        const uint64_t seq = next_req_seq_.fetch_add(1u, std::memory_order_relaxed);
        req.request_id = make_request_id(req.protocol, seq);
    }
    auto ch = std::make_shared<JobHandle::Channel>();
    ch->request_id = req.request_id;
    const int64_t enq_ns = now_steady_ns(clock_);
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (!running_ || stop_requested_) {
            push_event(
                ch,
                StreamEvent{StreamEvent::Kind::Error, {}, {},
                            core::Status::Error(core::ErrorCode::InternalError, "scheduler is not running")},
                true);
            return JobHandle(std::move(ch));
        }
        job_queue_.push_back(QueuedJob{std::move(req), ch, enq_ns});
    }
    queue_cv_.notify_one();
    return JobHandle(std::move(ch));
}

core::Status ServerScheduler::enqueue_control_and_wait(std::shared_ptr<ControlOp> op) {
    bool run_inline = false;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (stop_requested_) {
            return core::Status::Cancelled("scheduler shutting down");
        }
        if (running_) {
            control_queue_.push_back(op);
        } else {
            run_inline = true;
        }
    }

    if (run_inline) {
        execute_control(*op);
        return op->status;
    }

    queue_cv_.notify_one();
    std::unique_lock<std::mutex> dlk(op->done_mu);
    op->done_cv.wait(dlk, [&]() { return op->done; });
    return op->status;
}

core::Status ServerScheduler::apply_reconfigure(const ReconfigureActions& actions) {
    auto op     = std::make_shared<ControlOp>();
    op->kind    = ControlOp::Kind::Reconfigure;
    op->actions = actions;
    return enqueue_control_and_wait(std::move(op));
}

core::Status ServerScheduler::load_model(const ModelLoadSpec& spec) {
    auto op       = std::make_shared<ControlOp>();
    op->kind      = ControlOp::Kind::LoadModel;
    op->load_spec = spec;
    op->force     = spec.force;
    return enqueue_control_and_wait(std::move(op));
}

core::Status ServerScheduler::unload_model(bool force) {
    auto op   = std::make_shared<ControlOp>();
    op->kind  = ControlOp::Kind::UnloadModel;
    op->force = force;
    return enqueue_control_and_wait(std::move(op));
}

core::Status ServerScheduler::start_benchmark(engine::bench::BenchConfig cfg) {
    if (!is_model_loaded()) {
        return core::Status::Error(
            core::ErrorCode::ServiceUnavailable,
            "model_unloaded: load a model before running benchmark");
    }
    auto op       = std::make_shared<ControlOp>();
    op->kind      = ControlOp::Kind::RunBench;
    op->bench_cfg = std::move(cfg);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (bench_status_.state == AsyncTaskState::Running) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "benchmark already running");
        }
        bench_status_.state = AsyncTaskState::Running;
        ++bench_status_.run_id;
        bench_status_.error.clear();
        bench_status_.report_json.clear();
        bench_status_.markdown.clear();
    }
    bool run_inline = false;
    bool cancelled  = false;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (stop_requested_) {
            cancelled = true;
        } else if (running_) {
            control_queue_.push_back(op);
        } else {
            run_inline = true;
        }
    }
    if (cancelled) {
        std::lock_guard<std::mutex> lk(state_mu_);
        bench_status_.state = AsyncTaskState::Failed;
        bench_status_.error = "scheduler shutting down";
        return core::Status::Cancelled("scheduler shutting down");
    }
    if (run_inline) {
        execute_control(*op);
    } else {
        queue_cv_.notify_one();
    }
    return core::Status::Ok();
}

BenchJobStatus ServerScheduler::benchmark_status() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return bench_status_;
}

core::Status ServerScheduler::start_auto_tune(engine::bench::AutoTuneConfig cfg) {
    if (!is_model_loaded()) {
        return core::Status::Error(
            core::ErrorCode::ServiceUnavailable,
            "model_unloaded: load a model before running auto-tune");
    }
    auto op          = std::make_shared<ControlOp>();
    op->kind         = ControlOp::Kind::RunAutoTune;
    op->autotune_cfg = std::move(cfg);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (autotune_status_.state == AsyncTaskState::Running) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "auto-tune already running");
        }
        autotune_status_.state = AsyncTaskState::Running;
        ++autotune_status_.run_id;
        autotune_status_.error.clear();
        autotune_status_.report_json.clear();
        autotune_status_.saved_profile_path.clear();
    }
    bool run_inline = false;
    bool cancelled  = false;
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (stop_requested_) {
            cancelled = true;
        } else if (running_) {
            control_queue_.push_back(op);
        } else {
            run_inline = true;
        }
    }
    if (cancelled) {
        std::lock_guard<std::mutex> lk(state_mu_);
        autotune_status_.state = AsyncTaskState::Failed;
        autotune_status_.error = "scheduler shutting down";
        return core::Status::Cancelled("scheduler shutting down");
    }
    if (run_inline) {
        execute_control(*op);
    } else {
        queue_cv_.notify_one();
    }
    return core::Status::Ok();
}

AutoTuneJobStatus ServerScheduler::auto_tune_status() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return autotune_status_;
}

void ServerScheduler::trigger_idle_check() noexcept {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        idle_check_requested_ = true;
    }
    queue_cv_.notify_one();
}

bool ServerScheduler::is_model_loaded() const noexcept {
    std::lock_guard<std::mutex> lk(state_mu_);
    return cached_model_state_ == ModelState::Loaded;
}

bool ServerScheduler::is_busy() const noexcept {
    if (active_slot_count_.load(std::memory_order_acquire) > 0u) {
        return true;
    }
    std::lock_guard<std::mutex> lk(queue_mu_);
    return !job_queue_.empty();
}

void ServerScheduler::push_event(
    const std::shared_ptr<JobHandle::Channel>& ch,
    StreamEvent ev,
    bool close_after) {
    std::lock_guard<std::mutex> lk(ch->mu);
    ch->events.push_back(std::move(ev));
    if (close_after) {
        ch->closed = true;
    }
    ch->cv.notify_all();
}

void ServerScheduler::update_slot_snapshot(const SlotContext& slot) {
    const double elapsed_s =
        (slot.phase != SlotPhase::Idle && slot.t_start_ns > 0)
            ? std::max(0.0, static_cast<double>(now_steady_ns(clock_) - slot.t_start_ns) / 1e9)
            : 0.0;
    std::lock_guard<std::mutex> lk(state_mu_);
    if (slot.slot_id < slot_snapshots_.size()) {
        auto& snap                = slot_snapshots_[slot.slot_id];
        snap.slot_id              = slot.slot_id;
        snap.phase                = slot.phase;
        snap.request_id           = slot.request_id;
        snap.api_key_name         = slot.api_key_name;
        snap.client_ip            = slot.req.client_ip;
        snap.client_via           = slot.req.client_via;
        snap.client_site          = slot.req.client_site;
        snap.client_country       = slot.req.client_country;
        snap.prompt_tokens        = slot.prompt_tokens;
        snap.prefix_cached_tokens = slot.prefix_cached_tokens;
        snap.prompt_processed     = slot.prompt_processed;
        snap.generated_tokens     = slot.generated_tokens;
        snap.prompt_tok_per_s     = slot.prompt_tok_per_s;
        snap.decode_tok_per_s     = slot.decode_tok_per_s;
        snap.spec_tok_per_upd     = slot.spec_tok_per_upd;
        snap.t_start_epoch_ms     = slot.t_start_epoch_ms;
        snap.elapsed_s            = elapsed_s;
        snap.ttft_s               = slot.ttft_s;
        snap.has_vision           = slot.has_vision;
        snap.vision_images        = slot.vision_images;
    }
}

void ServerScheduler::refresh_cached_telemetry() {
    if (!runner_) {
        std::lock_guard<std::mutex> lk(state_mu_);
        cached_tel_      = engine::RunnerTelemetry{};
        cached_roofline_ = std::nullopt;
        return;
    }
    const auto tel = runner_->telemetry();
    const auto rf  = runner_->roofline_snapshot();
    std::lock_guard<std::mutex> lk(state_mu_);
    cached_tel_      = tel;
    cached_roofline_ = rf;
}

uint32_t ServerScheduler::count_active_slots() const noexcept {
    uint32_t n = 0u;
    for (const auto& s : slots_) {
        if (s.phase != SlotPhase::Idle) {
            ++n;
        }
    }
    return n;
}

void ServerScheduler::reset_slot_idle(SlotContext& slot) {
    if (slot.restored_loop && runner_) {
        (void)runner_->set_loop_count(slot.restored_loop_base);
        std::lock_guard<std::mutex> lk(state_mu_);
        cached_loop_config_       = runner_->spec().loop_config;
        cached_loop_count_active_ = runner_->spec().loop_config.loop_count;
    }
    if (runner_ && runner_->is_gpu_runner()) {
        if (slot.matcher && runner_->grammar_matcher() == slot.matcher.get()) {
            runner_->set_grammar_matcher(nullptr);
        }
    }
    if (runner_) {
        runner_->free_seq(slot.seq_id);
    }
    if (drafter_owner_seq_id_ == slot.seq_id) {
        drafter_owner_seq_id_ = 0u;
    }
    slot.phase                = SlotPhase::Idle;
    slot.request_id.clear();
    slot.api_key_name.clear();
    slot.prompt_tokens        = 0u;
    slot.prefix_cached_tokens = 0u;
    slot.prompt_processed     = 0u;
    slot.generated_tokens     = 0u;
    slot.prompt_tok_per_s     = 0.0;
    slot.decode_tok_per_s     = 0.0;
    slot.spec_tok_per_upd     = 0.0;
    slot.t_start_epoch_ms     = 0;
    slot.ttft_s               = -1.0;
    slot.has_vision           = false;
    slot.vision_images        = 0u;
    slot.spec_steps_start          = 0u;
    slot.spec_accepted_start       = 0u;
    slot.spec_drafted_start        = 0u;
    slot.spec_accepted_draft_start = 0u;
    slot.req                  = InferenceRequest{};
    slot.ch.reset();
    slot.prompt_tokens_vec.clear();
    slot.rendered_prompt_text.clear();
    slot.raw_generated_text.clear();
    slot.raw_generated_tokens.clear();
    slot.slot_image_spans.clear();
    slot.slot_vision_embeds.clear();
    slot.prompt_cursor          = 0u;
    slot.prefill_deferred_turns = 0u;
    slot.effective_max_tokens   = 0u;
    slot.seq_len_current      = 0u;
    slot.full_history.clear();
    slot.cur_tok              = -1;
    slot.decode_step_counter  = 0u;
    slot.use_cpu_fallback     = false;
    slot.has_non_empty_stop   = false;
    slot.hit_stop_seq         = false;
    slot.hit_eog              = false;
    slot.stopped_on_grammar   = false;
    slot.has_emitted_visible_sse = false;
    slot.restored_loop        = false;
    slot.allow_prompt_cache   = true;
    slot.lora_fingerprint     = 0ull;
    slot.pending_learned_prefix_tokens = 0u;
    slot.should_park_on_finish = false;
    slot.skip_pre_ttft_header  = false;
    slot.forced_tokens_queue.clear();
    slot.effective_reasoning_budget = -1;
    slot.think_close_forced         = false;
    slot.think_close_started_pop    = false;
    slot.stop_pending.clear();
    slot.parser.reset();
    slot.detok.reset();
    slot.matcher.reset();
    slot.mask_buf.clear();
    slot.final_res            = InferenceResult{};
    slot.t_start_ns           = 0;
    slot.t_first_ns           = 0;
    update_slot_snapshot(slot);
    active_slot_count_.store(count_active_slots(), std::memory_order_release);
}

void ServerScheduler::fail_slot(SlotContext& slot, core::Status err) {
    const uint32_t    sid         = slot.slot_id;
    const std::string req_id      = slot.request_id;
    const std::string phase_name  = (slot.phase == SlotPhase::Prefill)
                                        ? "prefill"
                                        : ((slot.phase == SlotPhase::Decode) ? "decode" : "idle");
    const uint32_t    active_now  = count_active_slots();
    const uint32_t    n_kv        = std::max(slot.seq_len_current, slot.prompt_processed);
    const uint32_t    gen_toks    = slot.generated_tokens;

    if (err.code == core::ErrorCode::OutOfMemory) {
        const auto tel = runner_ ? runner_->telemetry() : engine::RunnerTelemetry{};
        const uint32_t swa_win = runner_ ? runner_->kv_cache_fingerprint().swa_window : 0u;
        const auto route = classify_slot_oom_diagnostic(err.message);
        const std::string ctx =
            "slot=" + std::to_string(sid) +
            " request_id=" + req_id +
            " active_slots=" + std::to_string(active_now) +
            " n_kv=" + std::to_string(n_kv) +
            " blocks_used=" + std::to_string(tel.kv_blocks_used) + "/" + std::to_string(tel.kv_blocks_total) +
            " swa_window=" + std::to_string(swa_win) +
            " detail=" + err.to_string();
        (void)core::log_diag_error(
            "server",
            route.subsystem,
            route.summary,
            ctx,
            route.fix_hint);
    } else if (err.code == core::ErrorCode::Cancelled) {
        (void)core::log_diag_info(
            "server",
            "slot",
            "Active request aborted/cancelled",
            "slot=" + std::to_string(sid) + " request_id=" + req_id + " phase=" + phase_name +
                " prompt_processed=" + std::to_string(slot.prompt_processed) +
                " generated_tokens=" + std::to_string(gen_toks) + " reason=" + err.message,
            "Slot and KV blocks were released cleanly.");
    } else {
        const bool is_hip =
            (err.message.find("hipError") != std::string::npos) ||
            (err.message.find("HIP") != std::string::npos);
        const bool is_gram =
            (err.message.find("XGrammar") != std::string::npos) ||
            (err.message.find("grammar") != std::string::npos);
        const std::string_view sub = is_hip ? "hip" : (is_gram ? "xgrammar" : "inference");
        const std::string_view fix = is_hip
                                         ? "GPU runtime/TDR failure; retry with --no-graphs, inspect ROCm driver/GPU thermals, or restart valinor-server."
                                         : (is_gram
                                                ? "Verify response_format JSON Schema/grammar syntax and retry."
                                                : "Inspect model/runtime error details above and retry or restart valinor-server.");
        (void)core::log_diag_error(
            "server",
            sub,
            "Inference slot failed during " + phase_name,
            "slot=" + std::to_string(sid) + " request_id=" + req_id +
                " n_kv=" + std::to_string(n_kv) + " generated_tokens=" + std::to_string(gen_toks) +
                " error=" + err.to_string(),
            fix);
    }

    last_activity_ns_ = now_steady_ns(clock_);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        cached_last_activity_ns_ = last_activity_ns_;
    }
    auto ch = slot.ch;
    reset_slot_idle(slot);
    if (ch) {
        push_event(ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, std::move(err)}, true);
    }
}

void ServerScheduler::dispatch_slot_deltas(SlotContext& slot, std::vector<OutputDelta>&& deltas) {
    for (auto& d : deltas) {
        if (d.is_commentary) {
            slot.final_res.commentary.append(d.text);
            if (!d.text.empty()) {
                slot.has_emitted_visible_sse = true;
            }
        } else if (d.kind == DeltaKind::Content) {
            slot.final_res.content.append(d.text);
            if (!d.text.empty()) {
                slot.has_emitted_visible_sse = true;
            }
        } else if (d.kind == DeltaKind::Reasoning) {
            slot.final_res.reasoning_content.append(d.text);
            if (!d.text.empty()) {
                slot.has_emitted_visible_sse = true;
            }
        } else if (d.kind == DeltaKind::ToolCall) {
            slot.final_res.tool_calls.push_back(d.tool_call);
            slot.has_emitted_visible_sse = true;
        }
        if (slot.req.stream && slot.ch && !slot.ch->cancelled.load(std::memory_order_acquire)) {
            push_event(slot.ch, StreamEvent{StreamEvent::Kind::Delta, std::move(d), {}, core::Status::Ok()}, false);
        }
    }
}

void ServerScheduler::feed_slot_stop_holdback(SlotContext& slot, std::string_view piece, bool is_final_flush) {
    if (!slot.has_non_empty_stop) {
        if (!piece.empty()) {
            dispatch_slot_deltas(slot, slot.parser->feed(piece));
        }
        return;
    }
    if (!piece.empty()) {
        slot.stop_pending.append(piece.data(), piece.size());
    }
    if (slot.stop_pending.empty()) {
        return;
    }

    size_t earliest_match = std::string::npos;
    for (const auto& stop : slot.req.stop_sequences) {
        if (stop.empty()) {
            continue;
        }
        const size_t pos = slot.stop_pending.find(stop);
        if (pos != std::string::npos && (earliest_match == std::string::npos || pos < earliest_match)) {
            earliest_match = pos;
        }
    }
    if (earliest_match != std::string::npos) {
        slot.hit_stop_seq = true;
        if (earliest_match > 0u) {
            dispatch_slot_deltas(slot, slot.parser->feed(std::string_view(slot.stop_pending.data(), earliest_match)));
        }
        slot.stop_pending.clear();
        return;
    }

    if (is_final_flush) {
        dispatch_slot_deltas(slot, slot.parser->feed(slot.stop_pending));
        slot.stop_pending.clear();
        return;
    }

    size_t holdback = 0u;
    for (const auto& stop : slot.req.stop_sequences) {
        if (stop.size() <= 1u) {
            continue;
        }
        const size_t max_k = std::min(slot.stop_pending.size(), stop.size() - 1u);
        for (size_t k = max_k; k > holdback; --k) {
            if (slot.stop_pending.compare(slot.stop_pending.size() - k, k, stop, 0u, k) == 0) {
                holdback = k;
                break;
            }
        }
    }
    const size_t safe_len = slot.stop_pending.size() - holdback;
    if (safe_len > 0u) {
        dispatch_slot_deltas(slot, slot.parser->feed(std::string_view(slot.stop_pending.data(), safe_len)));
        slot.stop_pending.erase(0u, safe_len);
    }
}

bool ServerScheduler::handle_slot_token(
    SlotContext& slot,
    int32_t tok_id,
    const engine::spec::CpuSampleResult* cpu_detail) {
    if (!slot.ch || slot.ch->cancelled.load(std::memory_order_acquire)) {
        return false;
    }
    const int64_t now_ns = now_steady_ns(clock_);
    if (slot.t_first_ns == 0) {
        slot.t_first_ns          = now_ns;
        slot.phase               = SlotPhase::Decode;
        slot.prompt_processed    = slot.prompt_tokens;
        slot.final_res.prompt_ms = static_cast<double>(slot.t_first_ns - slot.t_start_ns) / 1e6;
        slot.ttft_s              = slot.final_res.prompt_ms / 1000.0;
        const uint32_t cached    = std::max(slot.prefix_cached_tokens, slot.final_res.prefix_cached_tokens);
        const uint32_t uncached_prompt =
            (slot.prompt_tokens > cached) ? (slot.prompt_tokens - cached) : 0u;
        if (slot.final_res.prompt_ms > 0.0 && uncached_prompt > 0u) {
            slot.prompt_tok_per_s = static_cast<double>(uncached_prompt) * 1000.0 / slot.final_res.prompt_ms;
        } else {
            slot.prompt_tok_per_s = 0.0;
        }
    }

    if (tokenizer_.is_eog(tok_id, false)) {
        slot.hit_eog = true;
        return false;
    }

    ++slot.final_res.completion_tokens;
    slot.generated_tokens = slot.final_res.completion_tokens;

    if (slot.allow_prompt_cache && !slot.rendered_prompt_text.empty()) {
        slot.raw_generated_text.append(tokenizer_.decode_token_bytes(tok_id, /*skip_special=*/false));
        slot.raw_generated_tokens.push_back(tok_id);
    }

    if (cpu_detail != nullptr) {
        TokenLogprobEntry lpe{};
        lpe.token    = tokenizer_.decode_token_bytes(tok_id, false);
        lpe.token_id = tok_id;
        lpe.logprob  = cpu_detail->chosen_logprob;
        for (const auto& alt : cpu_detail->top_logprobs) {
            lpe.top_alternatives.emplace_back(tokenizer_.decode_token_bytes(alt.token_id, false), alt.logprob);
        }
        slot.final_res.logprobs.push_back(std::move(lpe));
    }

    const bool skip_special = (slot.effective_parser_fmt == ParserFormat::Plain);
    std::string piece       = slot.detok->push_token(tok_id, skip_special);

    // Emit the boundary token BEFORE latching reasoning_budget_exceeded_ when budget > 0 so the
    // N-th reasoning token is never dropped from client reasoning_content (preserving 100% exact
    // server-KV <-> client-history parity for multi-turn radix prefix caching). For budget == 0,
    // reasoning_budget_exceeded_ is already latched true at parser construction.
    if (!piece.empty()) {
        feed_slot_stop_holdback(slot, piece, false);
    }
    const bool budget_hit = slot.parser->note_token_generated();

    // Enforce positive GenericThink reasoning budgets actively by closing </think>\n into the model state
    // so the model transitions out of internal thought into its visible final answer (budget == 0 stays passive).
    if (budget_hit &&
        slot.effective_reasoning_budget > 0 &&
        slot.effective_parser_fmt == ParserFormat::GenericThink &&
        slot.parser->in_reasoning() &&
        !slot.think_close_forced) {
        slot.think_close_forced = true;
        engine::vocab::EncodeOptions close_opts{};
        close_opts.add_bos       = false;
        close_opts.add_eos       = false;
        close_opts.parse_special = true;
        auto close_enc = tokenizer_.encode("</think>\n", close_opts);
        if (!close_enc.ok() || close_enc.value().empty()) {
            close_enc = tokenizer_.encode("</think>", close_opts);
        }
        if (close_enc.ok()) {
            for (int32_t ctok : close_enc.value()) {
                slot.forced_tokens_queue.push_back(ctok);
            }
        }
    }

    const double dec_ms = static_cast<double>(now_ns - slot.t_first_ns) / 1e6;
    if (slot.final_res.completion_tokens > 1u && dec_ms > 0.0) {
        slot.decode_tok_per_s = static_cast<double>(slot.final_res.completion_tokens) * 1000.0 / dec_ms;
    }
    if ((slot.final_res.completion_tokens & 3u) == 1u) {
        update_slot_snapshot(slot);
    }

    return !slot.hit_stop_seq && (slot.final_res.completion_tokens < slot.effective_max_tokens);
}

void ServerScheduler::finish_slot_ok(SlotContext& slot) {
    const bool was_cancelled = (slot.ch && slot.ch->cancelled.load(std::memory_order_acquire));
    if (was_cancelled) {
        const std::string_view phase_name =
            (slot.phase == SlotPhase::Prefill) ? "prefill" : "decode";
        (void)core::log_diag_info(
            "server",
            "slot",
            "Client disconnected / request cancelled; releasing slot and KV blocks",
            "slot=" + std::to_string(slot.slot_id) +
                " request_id=" + slot.request_id +
                " phase=" + std::string(phase_name) +
                " prompt_processed=" + std::to_string(slot.prompt_processed) +
                " generated_tokens=" + std::to_string(slot.generated_tokens),
            "No action needed; slot and KV blocks freed cleanly.");
    } else if (slot.ch) {
        const std::string tail = slot.detok ? slot.detok->flush() : std::string{};
        if (!slot.hit_stop_seq) {
            feed_slot_stop_holdback(slot, tail, true);
        }
        if (slot.parser) {
            dispatch_slot_deltas(slot, slot.parser->finish());
        }
    }

    const int64_t t_end_ns = now_steady_ns(clock_);
    if (slot.t_first_ns == 0) {
        slot.final_res.prompt_ms    = static_cast<double>(t_end_ns - slot.t_start_ns) / 1e6;
        slot.final_res.predicted_ms = 0.0;
    } else if (slot.final_res.completion_tokens <= 1u) {
        slot.final_res.predicted_ms = 0.0;
    } else {
        slot.final_res.predicted_ms = static_cast<double>(t_end_ns - slot.t_first_ns) / 1e6;
    }

    if (!slot.final_res.tool_calls.empty()) {
        slot.final_res.finish_reason = "tool_calls";
    } else if (slot.hit_eog || slot.stopped_on_grammar || slot.hit_stop_seq) {
        slot.final_res.finish_reason = "stop";
    } else if (slot.final_res.completion_tokens >= slot.effective_max_tokens && slot.effective_max_tokens > 0u) {
        slot.final_res.finish_reason = "length";
    } else {
        slot.final_res.finish_reason = "stop";
    }

    const uint32_t prompt_toks = slot.final_res.prompt_tokens;
    const uint32_t cached_toks = slot.final_res.prefix_cached_tokens;
    const uint32_t gen_toks    = slot.final_res.completion_tokens;
    const bool     ephem_hint  = slot.req.has_ephemeral_cache_hint;
    const uint32_t sid         = slot.slot_id;
    auto           ch          = slot.ch;
    // Lossless multi-turn prefix token-ID retention (F-R3-KV-01):
    // Record the exact rendered prompt + generated raw token bytes & IDs so subsequent chat turns
    // that carry this exact byte prefix across a `<|...|>` control boundary retain the model's
    // exact KV-resident token IDs instead of suffering non-canonical BPE re-tokenization drift
    // (e.g. `"` + `Paged` re-encoding as `"P` + `aged` and invalidating thousands of KV tokens!).
    if (!was_cancelled && slot.allow_prompt_cache &&
        !slot.rendered_prompt_text.empty() && !slot.raw_generated_tokens.empty() &&
        !slot.prompt_tokens_vec.empty()) {
        RecentTurnTokens rec{};
        rec.exact_text.reserve(slot.rendered_prompt_text.size() + slot.raw_generated_text.size());
        rec.exact_text.append(slot.rendered_prompt_text);
        rec.exact_text.append(slot.raw_generated_text);
        rec.exact_tokens.reserve(slot.prompt_tokens_vec.size() + slot.raw_generated_tokens.size());
        rec.exact_tokens.insert(rec.exact_tokens.end(), slot.prompt_tokens_vec.begin(), slot.prompt_tokens_vec.end());
        rec.exact_tokens.insert(rec.exact_tokens.end(), slot.raw_generated_tokens.begin(), slot.raw_generated_tokens.end());

        // Replace superseded ancestor turn(s) of the same conversation in-place (bounded LRU <= 16).
        for (auto it = recent_turn_tokens_.begin(); it != recent_turn_tokens_.end();) {
            if (it->exact_text.size() <= rec.exact_text.size() &&
                rec.exact_text.compare(0u, it->exact_text.size(), it->exact_text) == 0) {
                it = recent_turn_tokens_.erase(it);
            } else {
                ++it;
            }
        }
        recent_turn_tokens_.push_back(std::move(rec));
        while (recent_turn_tokens_.size() > 16u) {
            recent_turn_tokens_.pop_front();
        }
    }

    InferenceResult result     = std::move(slot.final_res);

    // Restore per-request loop_count override BEFORE flushing Completed (instant CPU write;
    // preserves happens-before for callers inspecting runner/status immediately on completion).
    if (slot.restored_loop && runner_) {
        (void)runner_->set_loop_count(slot.restored_loop_base);
        slot.restored_loop = false;
        std::lock_guard<std::mutex> lk(state_mu_);
        cached_loop_config_       = runner_->spec().loop_config;
        cached_loop_count_active_ = runner_->spec().loop_config.loop_count;
    }

    last_activity_ns_ = now_steady_ns(clock_);
    const auto tel = runner_ ? runner_->telemetry() : engine::RunnerTelemetry{};
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        cached_tel_              = tel;
        cached_last_activity_ns_ = last_activity_ns_;
        ++requests_total_;
        prompt_tokens_total_    += prompt_toks;
        cached_tokens_total_    += cached_toks;
        generated_tokens_total_ += gen_toks;
        prompt_ms_total_        += result.prompt_ms;
        predicted_ms_total_     += result.predicted_ms;
        if (ephem_hint) {
            ++ephemeral_cache_hints_;
        }
        if (sid < slot_snapshots_.size()) {
            slot_snapshots_[sid].spec_tok_per_upd = tel.spec_tok_per_update();
        }
    }

    // What was guessed ahead for this answer (all slots' guesses, when several answer at once).
    if (tel.spec_drafted_tokens >= slot.spec_drafted_start &&
        tel.spec_accepted_draft_tokens >= slot.spec_accepted_draft_start) {
        result.draft_tokens   = tel.spec_drafted_tokens - slot.spec_drafted_start;
        result.draft_accepted = std::min<uint64_t>(tel.spec_accepted_draft_tokens - slot.spec_accepted_draft_start,
                                                   result.draft_tokens);
    }

    std::optional<CompletedRequestRecord> monitor_rec;
    if (monitor_store_ != nullptr) {
        CompletedRequestRecord rec{};
        rec.task_id           = result.request_id;
        rec.t_start           = static_cast<double>(slot.t_start_epoch_ms) / 1000.0;
        rec.t_end             = static_cast<double>(now_epoch_ms(clock_)) / 1000.0;
        rec.model             = result.model;
        rec.prompt_total      = result.prompt_tokens;
        rec.reused            = result.prefix_cached_tokens;
        rec.prompt_n          = (result.prompt_tokens > result.prefix_cached_tokens)
                                    ? (result.prompt_tokens - result.prefix_cached_tokens)
                                    : 0u;
        rec.prompt_ms         = result.prompt_ms;
        rec.has_prompt_timing = (result.prompt_ms > 0.0 || rec.prompt_n > 0u);
        rec.gen_n             = result.completion_tokens;
        rec.gen_ms            = result.predicted_ms;
        rec.has_gen_timing    = (result.completion_tokens > 1u && result.predicted_ms > 0.0) ||
                                (!was_cancelled && result.completion_tokens == 0u);
        rec.draft_steps          = (tel.spec_steps >= slot.spec_steps_start)
                                       ? (tel.spec_steps - slot.spec_steps_start)
                                       : 0u;
        rec.draft_emitted_tokens = (tel.spec_accepted_tokens >= slot.spec_accepted_start)
                                       ? (tel.spec_accepted_tokens - slot.spec_accepted_start)
                                       : 0u;
        rec.draft_generated      = (tel.spec_drafted_tokens >= slot.spec_drafted_start)
                                       ? (tel.spec_drafted_tokens - slot.spec_drafted_start)
                                       : 0u;
        const uint64_t raw_acc_d = (tel.spec_accepted_draft_tokens >= slot.spec_accepted_draft_start)
                                       ? (tel.spec_accepted_draft_tokens - slot.spec_accepted_draft_start)
                                       : 0u;
        rec.draft_accepted       = std::min(raw_acc_d, rec.draft_generated);
        rec.n_tokens          = result.prompt_tokens + result.completion_tokens;
        rec.vision_images     = slot.vision_images;
        rec.truncated         = (result.finish_reason == "length");
        rec.cancelled         = was_cancelled;
        rec.api_key_name      = slot.api_key_name;
        rec.finish_reason     = result.finish_reason;
        rec.client.ip         = slot.req.client_ip;
        rec.client.via        = slot.req.client_via;
        rec.client.site       = slot.req.client_site;
        rec.client.country    = slot.req.client_country;
        monitor_rec           = std::move(rec);
    }

    // Flush Completed/[DONE] to the HTTP client FIRST so monitor recording & KV parking add ZERO
    // latency to client completion (F-MEM-02 / CAT5-B1)!
    if (ch) {
        push_event(ch, StreamEvent{StreamEvent::Kind::Completed, {}, std::move(result), core::Status::Ok()}, true);
    }

    if (monitor_store_ != nullptr && monitor_rec.has_value()) {
        monitor_store_->record_request(std::move(*monitor_rec));
    }

    // Promote block-aligned decoded checkpoints for hybrid recurrent runners AFTER flushing [DONE]
    // (0 ms added to client completion; skipped on cancelled/failed slots) and BEFORE parking/free!
    // Cap at `prompt_tokens + completion_tokens` so speculative overshoot past max_tokens / EOS
    // never promotes unemitted tokens into the radix prefix tree.
    if (!was_cancelled && runner_) {
        const uint64_t saved_fp = runner_->active_lora_fingerprint();
        if (saved_fp != slot.lora_fingerprint) {
            runner_->set_active_lora_fingerprint(slot.lora_fingerprint);
        }
        const uint32_t valid_tokens = prompt_toks + gen_toks;
        runner_->promote_decoded_prefix(slot.seq_id, valid_tokens);
        if (saved_fp != slot.lora_fingerprint) {
            runner_->set_active_lora_fingerprint(saved_fp);
        }
    }

    // Export newly promoted pinned prefixes (and enqueue deferred idle park) BEFORE freeing seq_id!
    park_slot_kv_on_finish(slot);
    reset_slot_idle(slot);
}

void ServerScheduler::record_cancelled_slot(const SlotContext& slot) {
    if (slot.ch) {
        {
            std::lock_guard<std::mutex> lk(slot.ch->mu);
            slot.ch->closed = true;
        }
        slot.ch->cv.notify_all();
    }
    if (slot.phase == SlotPhase::Idle) {
        return;
    }
    const std::string_view phase_name =
        (slot.phase == SlotPhase::Prefill) ? "prefill" : "decode";
    (void)core::log_diag_info(
        "server",
        "slot",
        "Client disconnected / request cancelled; releasing slot and KV blocks",
        "slot=" + std::to_string(slot.slot_id) +
            " request_id=" + slot.request_id +
            " phase=" + std::string(phase_name) +
            " prompt_processed=" + std::to_string(slot.prompt_processed) +
            " generated_tokens=" + std::to_string(slot.generated_tokens),
        "No action needed; slot and KV blocks freed cleanly.");
    if (monitor_store_ == nullptr) {
        return;
    }
    CompletedRequestRecord rec{};
    rec.task_id        = slot.request_id;
    rec.t_start        = static_cast<double>(slot.t_start_epoch_ms) / 1000.0;
    rec.t_end          = static_cast<double>(now_epoch_ms(clock_)) / 1000.0;
    rec.model          = slot.final_res.model;
    rec.prompt_total   = slot.prompt_tokens;
    rec.reused         = slot.prefix_cached_tokens;
    rec.vision_images  = slot.vision_images;
    rec.cancelled      = true;
    rec.api_key_name   = slot.api_key_name;
    rec.client.ip      = slot.req.client_ip;
    rec.client.via     = slot.req.client_via;
    rec.client.site    = slot.req.client_site;
    rec.client.country = slot.req.client_country;
    monitor_store_->record_request(std::move(rec));
}

bool ServerScheduler::try_start_slot(SlotContext& slot, QueuedJob& job, const RuntimeConfigSnapshot& rc) {
    if (job.ch->cancelled.load(std::memory_order_acquire)) {
        (void)core::log_diag_info(
            "server",
            "slot",
            "Client disconnected / queued request cancelled before start",
            "slot=" + std::to_string(slot.slot_id) +
                " request_id=" + job.req.request_id +
                " phase=queued prompt_processed=0 generated_tokens=0",
            "No action needed; zero KV blocks were allocated.");
        push_event(
            job.ch,
            StreamEvent{StreamEvent::Kind::Error, {}, {},
                        core::Status::Cancelled("request cancelled before start")},
            true);
        return false;
    }
    if (!runner_) {
        (void)core::log_diag_warn(
            "server",
            "scheduler",
            "Rejected request because no model is currently loaded",
            "slot=" + std::to_string(slot.slot_id) + " request_id=" + job.req.request_id,
            "Load a model via POST /api/models/load or restart valinor-server with -m <model.gguf>.");
        push_event(
            job.ch,
            StreamEvent{StreamEvent::Kind::Error, {}, {},
                        core::Status::Error(core::ErrorCode::ServiceUnavailable, "model_unloaded: no model is currently loaded")},
            true);
        return false;
    }

    auto& req = job.req;
    if (!req.lora_explicit && !cfg_.default_lora_adapters.empty()) {
        req.lora_adapters = cfg_.default_lora_adapters;
    }
    uint64_t slot_lora_fp = 0ull;
    if (!req.lora_adapters.empty()) {
        if (!lora_hook_) {
            (void)core::log_diag_warn(
                "server",
                "lora",
                "Rejected request specifying LoRA adapter(s) because none are registered",
                "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                    " requested_count=" + std::to_string(req.lora_adapters.size()),
                "Start valinor-server with --lora <[id=]path[:scale]> or omit 'lora' from the request.");
            push_event(
                job.ch,
                StreamEvent{StreamEvent::Kind::Error, {}, {},
                            core::Status::Error(
                                core::ErrorCode::InvalidArgument,
                                "unknown LoRA adapter id '" + req.lora_adapters.front().adapter_id +
                                    "' (no --lora adapters are loaded on this server)")},
                true);
            return false;
        }
        if (auto vst = lora_hook_->validate_active_adapters(req.lora_adapters); !vst.ok()) {
            (void)core::log_diag_warn(
                "server",
                "lora",
                "Rejected request with invalid or unknown LoRA adapter",
                "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                    " error=" + vst.to_string(),
                "Verify every requested LoRA adapter id was registered via --lora <[id=]path[:scale]>.");
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, vst}, true);
            return false;
        }
        for (auto& ref : req.lora_adapters) {
            if (ref.use_default_scale) {
                const auto* adp = lora_hook_->registry().find(ref.adapter_id);
                ref.scale             = adp->spec.default_scale;
                ref.use_default_scale = false;
            }
        }
        slot_lora_fp = lora_hook_->registry().compute_lora_fingerprint(req.lora_adapters);
    }
    std::vector<int32_t> prompt_tokens;
    std::string          rendered_chat_prompt;
    if (req.is_chat) {
        ChatTemplateInput tmpl_in = req.chat_input;
        if (req.reasoning_budget_tokens == 0) {
            tmpl_in.reasoning_mode = "off";
        }
        if (req.tool_choice == "none") {
            tmpl_in.tools = nlohmann::ordered_json();
        } else if (req.tool_choice == "function" && !req.tool_choice_name.empty() &&
                   tmpl_in.tools.is_array() && !tmpl_in.tools.empty()) {
            nlohmann::ordered_json filtered = nlohmann::ordered_json::array();
            for (const auto& t : tmpl_in.tools) {
                if (!t.is_object()) continue;
                const nlohmann::ordered_json* fn =
                    (t.contains("function") && t["function"].is_object()) ? &t["function"] : &t;
                if (fn->contains("name") && (*fn)["name"].is_string() &&
                    (*fn)["name"].get_ref<const std::string&>() == req.tool_choice_name) {
                    filtered.push_back(t);
                }
            }
            if (!filtered.empty()) {
                tmpl_in.tools = std::move(filtered);
            }
        }
        auto rendered = chat_template_.render(tmpl_in);
        if (!rendered.ok()) {
            (void)core::log_diag_warn(
                "server",
                "chat-template",
                "Chat template render failed",
                "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                    " error=" + rendered.status().to_string() + " fallback=none",
                "Check chat message roles/content structure against the model's Jinja chat_template.");
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, rendered.status()}, true);
            return false;
        }
        rendered_chat_prompt = std::move(rendered.value());

        // Lossless multi-turn prefix token-ID retention: if a prior completed turn's exact
        // rendered+generated byte stream is an exact prefix of this turn ending on a special
        // control-tag boundary (`<|`), reuse its exact KV-resident token IDs and encode only
        // the new suffix! Guarantees 0 non-canonical BPE re-tokenization drift in multi-turn chats.
        const bool allow_turn_retain =
            rc.enable_prompt_cache && req.cache_prompt && req.images.empty() && !recent_turn_tokens_.empty();
        const RecentTurnTokens* best_turn = nullptr;
        size_t                  best_text_len = 0u;
        size_t                  best_tok_cnt  = 0u;
        if (allow_turn_retain) {
            auto has_control_boundary = [&](size_t pos) -> bool {
                const size_t rem = rendered_chat_prompt.size() - pos;
                return rem == 0u ||
                       (rem >= 2u && rendered_chat_prompt.compare(pos, 2u, "<|") == 0) ||
                       (rem >= 8u && rendered_chat_prompt.compare(pos, 8u, "</think>") == 0);
            };
            for (const auto& rec : recent_turn_tokens_) {
                if (rec.exact_text.size() <= rendered_chat_prompt.size() &&
                    rec.exact_text.size() > best_text_len &&
                    rendered_chat_prompt.compare(0u, rec.exact_text.size(), rec.exact_text) == 0 &&
                    has_control_boundary(rec.exact_text.size())) {
                    best_turn     = &rec;
                    best_text_len = rec.exact_text.size();
                    best_tok_cnt  = rec.exact_tokens.size();
                    continue;
                }
                // Templates like Cascade-3 apply `| trim` to the end of an assistant message, which
                // can strip 1-2 trailing whitespace tokens right before `<|im_end|>`. Trim trailing
                // pure-whitespace tokens so multi-turn KV token IDs remain lossless across turns!
                size_t tlen = rec.exact_text.size();
                size_t tcnt = rec.exact_tokens.size();
                uint32_t popped = 0u;
                while (tcnt > 0u && tlen > 0u && popped < 4u) {
                    const std::string piece = tokenizer_.decode_token_bytes(rec.exact_tokens[tcnt - 1u], false);
                    if (piece.empty() || piece.size() > tlen ||
                        rec.exact_text.compare(tlen - piece.size(), piece.size(), piece) != 0) {
                        break;
                    }
                    bool all_ws = true;
                    for (unsigned char ch : piece) {
                        if (ch != ' ' && ch != '\n' && ch != '\r' && ch != '\t') {
                            all_ws = false;
                            break;
                        }
                    }
                    if (!all_ws) {
                        break;
                    }
                    tlen -= piece.size();
                    --tcnt;
                    ++popped;
                    if (tlen > best_text_len && tlen <= rendered_chat_prompt.size() &&
                        rendered_chat_prompt.compare(0u, tlen, rec.exact_text, 0u, tlen) == 0 &&
                        has_control_boundary(tlen)) {
                        best_turn     = &rec;
                        best_text_len = tlen;
                        best_tok_cnt  = tcnt;
                        break;
                    }
                }
            }
        }
        if (best_turn != nullptr) {
            prompt_tokens.assign(
                best_turn->exact_tokens.begin(),
                best_turn->exact_tokens.begin() + static_cast<std::ptrdiff_t>(best_tok_cnt));
            if (best_text_len < rendered_chat_prompt.size()) {
                engine::vocab::EncodeOptions suf_opts{};
                suf_opts.add_bos       = false;
                suf_opts.add_eos       = false;
                suf_opts.parse_special = true;
                auto suf_res = tokenizer_.encode(
                    std::string_view(rendered_chat_prompt).substr(best_text_len),
                    suf_opts);
                if (!suf_res.ok()) {
                    (void)core::log_diag_error(
                        "server",
                        "tokenizer",
                        "Prompt suffix tokenization failed",
                        "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                            " error=" + suf_res.status().to_string(),
                        "Verify prompt text is valid UTF-8 and the model tokenizer loaded cleanly.");
                    push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, suf_res.status()}, true);
                    return false;
                }
                prompt_tokens.insert(prompt_tokens.end(), suf_res.value().begin(), suf_res.value().end());
            }
        } else {
            auto tok_res = tokenizer_.encode_prompt(rendered_chat_prompt, true);
            if (!tok_res.ok()) {
                (void)core::log_diag_error(
                    "server",
                    "tokenizer",
                    "Prompt tokenization failed",
                    "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                        " error=" + tok_res.status().to_string(),
                    "Verify prompt text is valid UTF-8 and the model tokenizer loaded cleanly.");
                push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, tok_res.status()}, true);
                return false;
            }
            prompt_tokens = std::move(tok_res.value());
        }
    } else if (!req.raw_prompt_tokens.empty()) {
        prompt_tokens = req.raw_prompt_tokens;
    } else {
        auto tok_res = tokenizer_.encode_prompt(req.raw_prompt, true);
        if (!tok_res.ok()) {
            (void)core::log_diag_error(
                "server",
                "tokenizer",
                "Raw prompt tokenization failed",
                "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                    " error=" + tok_res.status().to_string(),
                "Verify prompt text is valid UTF-8 and the model tokenizer loaded cleanly.");
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, tok_res.status()}, true);
            return false;
        }
        prompt_tokens = std::move(tok_res.value());
    }

    if (prompt_tokens.empty()) {
        const int32_t fallback_tok = (tokenizer_.bos_token_id() >= 0) ? tokenizer_.bos_token_id() : 0;
        prompt_tokens.push_back(fallback_tok);
    }

    // Encode attached multimodal images (SHA-256 RAM cache hit => 0 ms ViT, 0 GPU lease!)
    std::vector<std::shared_ptr<const engine::vision::CachedVisionEmbedding>> slot_vision_embeds;
    std::vector<engine::ImageEmbeddingSpan>                                   slot_image_spans;
    if (!req.images.empty()) {
        if (!vision_encoder_ || !vision_encoder_->loaded()) {
            (void)core::log_diag_error(
                "server",
                "vision",
                "Image input rejected because no vision projector (--mmproj) is loaded",
                "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                    " images=" + std::to_string(req.images.size()),
                "Restart valinor-server with --mmproj <mmproj.gguf> or omit image attachments.");
            push_event(
                job.ch,
                StreamEvent{StreamEvent::Kind::Error, {}, {},
                            core::Status::Error(
                                core::ErrorCode::InvalidArgument,
                                "image inputs provided but no --mmproj vision encoder is loaded")},
                true);
            return false;
        }
        engine::runtime::VramArena*        arena0  = nullptr;
        const engine::runtime::HipStream*  stream0 = nullptr;
        if (vision_encoder_->config().offload_to_gpu && runner_ && runner_->is_gpu_runner() &&
            runner_->world_size() >= 1u && runner_->rank_arena_ptr(0u) != nullptr &&
            runner_->rank_arena_ptr(0u)->device_id() >= 0) {
            arena0  = runner_->rank_arena_ptr(0u);
            stream0 = runner_->rank_stream_ptr(0u);
        }
        bool any_vision_cache_miss = false;
        for (const auto& img_bytes : req.images) {
            if (!vision_encoder_->is_image_cached(img_bytes)) {
                any_vision_cache_miss = true;
                break;
            }
        }
        // Acquire GPU lease via RAII guard; on 16 GiB GPUs where DFlash2 owns DynamicPool,
        // temporarily evicts DFlash2, runs streaming ViT, releases vision lease, and restores DFlash2!
        ScopedVisionLeaseGuard vis_guard(
            vision_encoder_.get(),
            drafter_.get(),
            any_vision_cache_miss ? arena0 : nullptr,
            stream0,
            std::bind(&engine::IModelRunner::release_dense_staging_leases, runner_.get()));
        if (vis_guard.evicted_drafter()) {
            drafter_owner_seq_id_ = 0u;
        }
        engine::runtime::VramArena*       use_arena  = vis_guard.acquired_gpu_lease() ? arena0 : nullptr;
        const engine::runtime::HipStream* use_stream = vis_guard.acquired_gpu_lease() ? stream0 : nullptr;
        slot_vision_embeds.reserve(req.images.size());
        for (const auto& img_bytes : req.images) {
            auto enc = vision_encoder_->encode_image_bytes(img_bytes, use_arena, use_stream);
            if (!enc.ok()) {
                (void)core::log_diag_error(
                    "server",
                    "vision",
                    "Vision image encoding failed",
                    "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                        " mmproj=" + cfg_.mmproj_path + " error=" + enc.status().to_string(),
                    "Verify the image is valid PNG/JPEG/BMP/WebP and compatible with --mmproj.");
                push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, enc.status()}, true);
                return false;
            }
            if (enc.value()->projection_dim != runner_->spec().hidden_size) {
                const std::string dim_msg =
                    "vision projection_dim (" + std::to_string(enc.value()->projection_dim) +
                    ") does not match model hidden_size (" +
                    std::to_string(runner_->spec().hidden_size) + ")";
                (void)core::log_diag_error(
                    "server",
                    "vision",
                    "Vision projector dimension mismatch with loaded LLM",
                    "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                        " mmproj=" + cfg_.mmproj_path + " detail=" + dim_msg,
                    "Load the matching --mmproj projector GGUF for this model architecture.");
                push_event(
                    job.ch,
                    StreamEvent{StreamEvent::Kind::Error, {}, {},
                                core::Status::Error(core::ErrorCode::InvalidArgument, dim_msg)},
                    true);
                return false;
            }
            slot_vision_embeds.push_back(std::move(enc.value()));
        }
        std::vector<int32_t> expanded;
        expand_vision_prompt_tokens(
            tokenizer_, prompt_tokens, slot_vision_embeds, expanded, slot_image_spans);
        prompt_tokens = std::move(expanded);
    }

    const uint32_t max_ctx_limit = runner_->spec().max_ctx;
    if (max_ctx_limit > 0u && prompt_tokens.size() >= max_ctx_limit) {
        (void)core::log_diag_warn(
            "server",
            "context",
            "Prompt exceeds model context length",
            "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                " prompt_tokens=" + std::to_string(prompt_tokens.size()) +
                " max_ctx=" + std::to_string(max_ctx_limit),
            "Shorten the prompt or restart valinor-server with a larger -c / --ctx-size value.");
        push_event(
            job.ch,
            StreamEvent{StreamEvent::Kind::Error, {}, {},
                        core::Status::Error(
                            core::ErrorCode::InvalidArgument,
                            "context_length_exceeded: prompt length (" + std::to_string(prompt_tokens.size()) +
                            " tokens) exceeds context limit (" + std::to_string(max_ctx_limit) +
                            " tokens); shorten the prompt or increase -c / --ctx-size")},
            true);
        return false;
    }

    bool restored_loop = false;
    if (req.loop_count_override.has_value() && *req.loop_count_override != rc.loop_count) {
        if (auto st = runner_->set_loop_count(*req.loop_count_override); !st.ok()) {
            (void)core::log_diag_warn(
                "server",
                "loop-lm",
                "Per-request loop_count override rejected",
                "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                    " loop_count=" + std::to_string(*req.loop_count_override) +
                    " error=" + st.to_string(),
                "Ensure loop_count is supported by the active model/adapter.");
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, st}, true);
            return false;
        }
        restored_loop = true;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            cached_loop_config_       = runner_->spec().loop_config;
            cached_loop_count_active_ = *req.loop_count_override;
        }
    }

    std::unique_ptr<engine::spec::GrammarMatcher> matcher;
    if (req.grammar_spec.has_value()) {
        auto rollback_loop_if_needed = [&]() {
            if (restored_loop) {
                (void)runner_->set_loop_count(rc.loop_count);
                std::lock_guard<std::mutex> lk(state_mu_);
                cached_loop_config_       = runner_->spec().loop_config;
                cached_loop_count_active_ = rc.loop_count;
            }
        };
        if (!grammar_cache_.valid()) {
            rollback_loop_if_needed();
            (void)core::log_diag_error(
                "server",
                "xgrammar",
                "XGrammar compiler cache is not initialized",
                "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) + " fallback=none",
                "Ensure the loaded model has a valid tokenizer vocabulary or omit response_format constraints.");
            push_event(
                job.ch,
                StreamEvent{StreamEvent::Kind::Error, {}, {},
                            core::Status::Error(core::ErrorCode::InternalError, "XGrammar cache not initialized")},
                true);
            return false;
        }
        auto m_res = grammar_cache_.create_matcher(*req.grammar_spec, false);
        if (!m_res.ok()) {
            rollback_loop_if_needed();
            (void)core::log_diag_warn(
                "server",
                "xgrammar",
                "XGrammar structured-output compilation failed",
                "request_id=" + req.request_id + " slot=" + std::to_string(slot.slot_id) +
                    " error=" + m_res.status().to_string() + " fallback=none",
                "Fix the response_format JSON Schema / regex / EBNF syntax and resend the request.");
            push_event(job.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, m_res.status()}, true);
            return false;
        }
        matcher = std::make_unique<engine::spec::GrammarMatcher>(std::move(m_res.value()));
    }

    const uint32_t max_allowed_gen =
        (max_ctx_limit > prompt_tokens.size())
            ? static_cast<uint32_t>(max_ctx_limit - prompt_tokens.size())
            : 1u;

    slot.phase                = SlotPhase::Prefill;
    slot.request_id           = req.request_id;
    slot.api_key_name         = req.api_key_name;
    slot.prompt_tokens        = static_cast<uint32_t>(prompt_tokens.size());
    slot.prefix_cached_tokens = 0u;
    slot.prompt_processed     = 0u;
    slot.generated_tokens     = 0u;
    slot.prompt_tok_per_s     = 0.0;
    slot.decode_tok_per_s     = 0.0;
    slot.t_start_epoch_ms     = now_epoch_ms(clock_);
    slot.ttft_s               = -1.0;
    slot.has_vision           = req.has_vision_inputs || !slot_image_spans.empty();
    slot.vision_images        = static_cast<uint32_t>(slot_vision_embeds.size());
    if (runner_) {
        const auto t0 = runner_->telemetry();
        slot.spec_steps_start          = t0.spec_steps;
        slot.spec_accepted_start       = t0.spec_accepted_tokens;
        slot.spec_drafted_start        = t0.spec_drafted_tokens;
        slot.spec_accepted_draft_start = t0.spec_accepted_draft_tokens;
    } else {
        slot.spec_steps_start          = 0u;
        slot.spec_accepted_start       = 0u;
        slot.spec_drafted_start        = 0u;
        slot.spec_accepted_draft_start = 0u;
    }
    slot.req                  = std::move(job.req);
    slot.ch                   = std::move(job.ch);
    if (!slot.req.has_explicit_seed) {
        const uint64_t mix = static_cast<uint64_t>(now_steady_ns(clock_)) ^
                             (next_req_seq_.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ULL) ^
                             (static_cast<uint64_t>(slot.slot_id) << 32u);
        slot.req.sampling.base.rng_seed = (mix != 0ULL) ? mix : 1ULL;
    }
    slot.prompt_tokens_vec    = std::move(prompt_tokens);
    slot.rendered_prompt_text = std::move(rendered_chat_prompt);
    slot.raw_generated_text.clear();
    slot.raw_generated_tokens.clear();
    slot.slot_vision_embeds   = std::move(slot_vision_embeds);
    slot.slot_image_spans     = std::move(slot_image_spans);
    slot.prompt_cursor        = 0u;
    slot.effective_max_tokens = std::min<uint32_t>(slot.req.max_tokens, max_allowed_gen);
    slot.seq_len_current      = 0u;
    slot.full_history.assign(slot.prompt_tokens_vec.begin(), slot.prompt_tokens_vec.end());
    slot.cur_tok              = -1;
    slot.decode_step_counter  = 0u;
    slot.use_cpu_fallback     = slot.req.sampling.requires_cpu_fallback();
    slot.has_non_empty_stop   = false;
    for (const auto& s : slot.req.stop_sequences) {
        if (!s.empty()) {
            slot.has_non_empty_stop = true;
            break;
        }
    }
    slot.hit_stop_seq         = false;
    slot.hit_eog              = false;
    slot.stopped_on_grammar   = false;
    slot.has_emitted_visible_sse = false;
    slot.restored_loop        = restored_loop;
    slot.restored_loop_base   = rc.loop_count;
    const bool server_cache_on =
        (runtime_config_ != nullptr) ? rc.enable_prompt_cache : cfg_.enable_prompt_cache;
    slot.allow_prompt_cache =
        server_cache_on && slot.req.cache_prompt && !slot.restored_loop &&
        slot.slot_image_spans.empty();
    slot.lora_fingerprint              = slot_lora_fp;
    slot.pending_learned_prefix_tokens = 0u;
    slot.should_park_on_finish         = false;
    slot.forced_tokens_queue.clear();
    slot.think_close_forced            = false;
    slot.think_close_started_pop       = false;
    slot.stop_pending.clear();
    slot.effective_parser_fmt = (slot.req.is_chat && !slot.req.grammar_spec.has_value())
                                    ? parser_format_
                                    : ParserFormat::Plain;

    // For GenericThink models whose GGUF Jinja template ignores `reasoning_effort` (e.g. Cascade-3,
    // which only supports boolean `enable_thinking`), leave thinking uncapped
    // (`effective_reasoning_budget == -1`) by default unless the client explicitly passes
    // `reasoning_effort` or `reasoning_budget` (or server `--reasoning-budget` is configured).
    int32_t effective_reasoning_budget = slot.req.reasoning_budget_tokens;
    if (effective_reasoning_budget < 0 &&
        slot.req.is_chat &&
        slot.req.has_explicit_reasoning_effort &&
        slot.effective_parser_fmt == ParserFormat::GenericThink &&
        !chat_template_.supports_reasoning_effort() &&
        !slot.req.chat_input.reasoning_effort.empty()) {
        const std::string& eff = slot.req.chat_input.reasoning_effort;
        const uint32_t max_tok = slot.effective_max_tokens;
        auto bounded_cap = [max_tok](uint32_t cap, uint32_t pct) -> int32_t {
            if (max_tok == 0u) {
                return static_cast<int32_t>(cap);
            }
            const uint32_t share = std::max<uint32_t>(1u, (max_tok * pct) / 100u);
            return static_cast<int32_t>(std::min<uint32_t>(cap, share));
        };
        if (eff == "none") {
            effective_reasoning_budget = 0;
        } else if (eff == "minimal") {
            effective_reasoning_budget = bounded_cap(128u, 25u);
        } else if (eff == "low") {
            effective_reasoning_budget = bounded_cap(384u, 45u);
        } else if (eff == "medium") {
            effective_reasoning_budget = bounded_cap(1024u, 55u);
        } else if (eff == "high" && max_tok > 0u) {
            effective_reasoning_budget = bounded_cap(2048u, 75u);
        }
    }

    const bool prefilled_user_body =
        slot.req.is_chat &&
        (slot.effective_parser_fmt == ParserFormat::MuseAtem) &&
        chat_template_.is_muse_atem() &&
        (slot.req.chat_input.reasoning_mode == "off" ||
         slot.req.chat_input.reasoning_effort == "none" ||
         effective_reasoning_budget == 0);
    const bool prefilled_think_tag =
        slot.req.is_chat &&
        (slot.effective_parser_fmt == ParserFormat::GenericThink) &&
        ((slot.rendered_prompt_text.size() >= 7u &&
          slot.rendered_prompt_text.compare(slot.rendered_prompt_text.size() - 7u, 7u, "<think>") == 0) ||
         (slot.rendered_prompt_text.size() >= 8u &&
          slot.rendered_prompt_text.compare(slot.rendered_prompt_text.size() - 8u, 8u, "<think>\n") == 0));
    slot.skip_pre_ttft_header = prefilled_user_body || prefilled_think_tag;

    slot.effective_reasoning_budget = effective_reasoning_budget;

    OutputParserConfig pcfg{};
    pcfg.format                       = slot.effective_parser_fmt;
    pcfg.reasoning_budget_tokens      = effective_reasoning_budget;
    pcfg.start_in_user_body           = prefilled_user_body;
    pcfg.start_in_think               = prefilled_think_tag;
    // Keep reasoning deltas lossless when active </think>\n injection enforces a positive
    // GenericThink budget so trailing speculative tokens from the budget-crossing verify tree
    // are never silently dropped (preserving 100% KV <-> client prefix continuity across turns).
    pcfg.suppress_reasoning_on_budget =
        !(effective_reasoning_budget > 0 && slot.effective_parser_fmt == ParserFormat::GenericThink);
    const bool has_tools =
        slot.req.chat_input.tools.is_array() && !slot.req.chat_input.tools.empty();
    const bool suppress_tools         = (slot.req.tool_choice == "none");
    pcfg.suppress_tool_calls          = suppress_tools;
    pcfg.allow_bare_xml_tool_calls    =
        (slot.effective_parser_fmt == ParserFormat::GenericThink) && has_tools && !suppress_tools;
    if (has_tools && !suppress_tools) {
        pcfg.tool_param_schemas = extract_tool_param_schemas(slot.req.chat_input.tools);
    }
    slot.parser                  = std::make_unique<StreamingOutputParser>(std::move(pcfg));
    slot.detok                   = std::make_unique<engine::vocab::StreamingDetokenizer>(&tokenizer_);
    slot.matcher                 = std::move(matcher);
    slot.mask_buf.clear();

    slot.final_res               = InferenceResult{};
    slot.final_res.request_id    = slot.req.request_id;
    slot.final_res.model         = slot.req.model.empty() ? cfg_.model_id : slot.req.model;
    slot.final_res.created_unix  = now_epoch_sec(clock_);
    slot.final_res.prompt_tokens = slot.prompt_tokens;
    slot.t_start_ns              = now_steady_ns(clock_);
    slot.t_first_ns              = 0;
    last_activity_ns_            = slot.t_start_ns;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        cached_last_activity_ns_ = last_activity_ns_;
    }

    update_slot_snapshot(slot);
    active_slot_count_.store(count_active_slots(), std::memory_order_release);
    return true;
}

void ServerScheduler::admit_queued_jobs(const RuntimeConfigSnapshot& rc, uint32_t max_allowed_slots) {
    RuntimeConfigSnapshot eff_rc = rc;
    // If no model is currently loaded, either transparently auto-reload after an idle unload
    // OR reject queued inference jobs cleanly with HTTP 503 ("model_unloaded").
    if (!runner_) {
        bool has_jobs = false;
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            has_jobs = !job_queue_.empty();
        }
        if (!has_jobs) {
            return;
        }
        if (idle_unloaded_ && eff_rc.auto_reload_on_request && model_loader_ &&
            !last_load_spec_.model_path.empty()) {
            const auto st = load_model_on_worker(last_load_spec_, /*is_auto_reload=*/true);
            if (!st.ok()) {
                std::deque<QueuedJob> failed;
                {
                    std::lock_guard<std::mutex> lk(queue_mu_);
                    failed.swap(job_queue_);
                }
                for (auto& j : failed) {
                    push_event(j.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, st}, true);
                }
                return;
            }
            if (runtime_config_ != nullptr) {
                eff_rc = runtime_config_->snapshot();
            }
        } else {
            std::deque<QueuedJob> rejected;
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                rejected.swap(job_queue_);
            }
            const auto err = core::Status::Error(
                core::ErrorCode::ServiceUnavailable,
                "model_unloaded: no model is currently loaded");
            (void)core::log_diag_warn(
                "server",
                "scheduler",
                "Rejected queued requests because no model is loaded",
                "rejected_count=" + std::to_string(rejected.size()),
                "Load a model via POST /api/models/load or restart valinor-server with -m <model.gguf>.");
            for (auto& j : rejected) {
                push_event(j.ch, StreamEvent{StreamEvent::Kind::Error, {}, {}, err}, true);
            }
            return;
        }
    }

    const uint32_t cap = std::min<uint32_t>(cfg_.num_slots, std::max<uint32_t>(1u, max_allowed_slots));

    bool active_has_loop_override = false;
    for (const auto& s : slots_) {
        if (s.phase != SlotPhase::Idle && s.restored_loop) {
            active_has_loop_override = true;
            break;
        }
    }

    while (count_active_slots() < cap) {
        if (active_has_loop_override) {
            break;
        }

        // KV block admission guard: when slots are already active and KV pool is tight, defer new admissions
        // cleanly until an active slot finishes rather than risking mid-generation KV OOM.
        const uint32_t active_now = count_active_slots();
        if (active_now > 0u && runner_) {
            const auto tel = runner_->telemetry();
            if (tel.kv_blocks_total > 0u) {
                const uint32_t avail_blocks =
                    (tel.kv_blocks_reclaimable > 0u)
                        ? tel.kv_blocks_reclaimable
                        : ((tel.kv_blocks_total > tel.kv_blocks_used)
                               ? (tel.kv_blocks_total - tel.kv_blocks_used)
                               : 0u);
                if (avail_blocks < 4u) {
                    break;
                }
            }
        }

        SlotContext* idle_slot = nullptr;
        for (auto& s : slots_) {
            if (s.phase == SlotPhase::Idle) {
                idle_slot = &s;
                break;
            }
        }
        if (idle_slot == nullptr) {
            break;
        }

        QueuedJob picked{};
        bool      found = false;
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            if (job_queue_.empty()) {
                break;
            }
            std::vector<QueueCandidateInfo> cands;
            cands.reserve(job_queue_.size());
            for (const auto& qj : job_queue_) {
                cands.push_back(QueueCandidateInfo{qj.req.priority, qj.enqueue_ns});
            }
            const size_t idx = select_next_queued_job_index(
                cands, now_steady_ns(clock_), cfg_.priority_aging_step_ns);

            const auto& cand_job = job_queue_[idx];
            if (cand_job.req.loop_count_override.has_value() &&
                *cand_job.req.loop_count_override != eff_rc.loop_count &&
                active_now > 0u) {
                break;
            }

            picked = std::move(job_queue_[idx]);
            job_queue_.erase(job_queue_.begin() + static_cast<ptrdiff_t>(idx));
            found = true;
        }
        if (!found) {
            break;
        }

        try {
            if (try_start_slot(*idle_slot, picked, eff_rc)) {
                if (idle_slot->restored_loop) {
                    active_has_loop_override = true;
                }
            }
        } catch (...) {
            if (picked.ch) {
                push_event(
                    picked.ch,
                    StreamEvent{StreamEvent::Kind::Error, {}, {},
                                core::Status::Error(
                                    core::ErrorCode::InternalError,
                                    "scheduler worker exception during request admission")},
                    true);
            }
            throw;
        }
    }
}

void ServerScheduler::populate_tree_eog_exclusions(engine::TreeConfig& tcfg) const {
    const auto eogs = tokenizer_.eog_token_ids(/*include_eom=*/false);
    tcfg.exclude_draft_token_count = 0u;
    for (int32_t id : eogs) {
        if (tcfg.exclude_draft_token_count >= engine::TreeConfig::kMaxExcludedDraftTokens) {
            break;
        }
        tcfg.exclude_draft_tokens[tcfg.exclude_draft_token_count++] = id;
    }
}

void ServerScheduler::try_recover_premature_think_eog(SlotContext& slot, int32_t& tok) {
    if (!tokenizer_.is_eog(tok, false) ||
        !slot.req.is_chat ||
        slot.effective_parser_fmt != ParserFormat::GenericThink ||
        slot.effective_reasoning_budget == 0 ||
        slot.think_close_forced ||
        !slot.parser || !slot.parser->in_reasoning() ||
        !slot.final_res.content.empty() ||
        !slot.final_res.tool_calls.empty() ||
        slot.effective_max_tokens < slot.final_res.completion_tokens + 16u) {
        return;
    }
    engine::vocab::EncodeOptions close_opts{};
    close_opts.add_bos       = false;
    close_opts.add_eos       = false;
    close_opts.parse_special = true;
    auto close_enc = tokenizer_.encode("</think>\n", close_opts);
    if (!close_enc.ok() || close_enc.value().empty()) {
        close_enc = tokenizer_.encode("</think>", close_opts);
    }
    if (close_enc.ok() && !close_enc.value().empty()) {
        slot.think_close_forced      = true;
        slot.think_close_started_pop = true;
        tok = close_enc.value()[0];
        for (size_t ci = 1u; ci < close_enc.value().size(); ++ci) {
            slot.forced_tokens_queue.push_back(close_enc.value()[ci]);
        }
    }
}

void ServerScheduler::step_prefill_slot(SlotContext& slot, bool use_bounded_slice, uint32_t slice_tokens) {
    if (!slot.ch || slot.ch->cancelled.load(std::memory_order_acquire)) {
        record_cancelled_slot(slot);
        park_slot_kv_on_finish(slot);
        reset_slot_idle(slot);
        return;
    }

    const bool has_grammar = (slot.matcher && slot.matcher->valid());
    std::span<const uint32_t> pre_mask;
    const uint32_t total_len = static_cast<uint32_t>(slot.prompt_tokens_vec.size());
    const bool will_finish_this_call =
        !use_bounded_slice || slice_tokens == 0u || (slot.prompt_cursor + slice_tokens >= total_len);

    if (will_finish_this_call && has_grammar && !slot.matcher->is_terminated()) {
        slot.mask_buf.assign(slot.matcher->bitmask_words(), 0xFFFFFFFFu);
        auto fm = slot.matcher->fill_next_token_bitmask(slot.mask_buf);
        if (!fm.ok()) {
            fail_slot(slot, fm.status());
            return;
        }
        pre_mask = slot.mask_buf;
    }

    const bool solo_slot = (count_active_slots() == 1u);
    const bool draft_enabled_now =
        (runtime_config_ == nullptr) || (runtime_config_->snapshot().draft_n_max > 0u);
    const bool attach_drafter =
        solo_slot && !use_bounded_slice && (drafter_ != nullptr) && draft_enabled_now &&
        !slot.use_cpu_fallback && (slot.effective_max_tokens > 1u);
    const bool is_gpu_runner = (runner_ != nullptr) && runner_->is_gpu_runner();

    bool     completed   = false;
    int32_t  first_tok   = -1;
    uint32_t matched_tok = 0u;
    uint32_t seq_after   = 0u;

    // Bind active LoRA + runner LoRA cache namespace BEFORE probing VRAM/RAM/Disk prefix caches
    // so prefix lookups, imports, and prefill all execute in the exact active LoRA namespace!
    if (auto lst = bind_active_lora(slot.req.lora_adapters); !lst.ok()) {
        fail_slot(slot, lst);
        return;
    }

    // Tier 2 (RAM) -> Tier 3 (Disk) KV prefix restoration BEFORE prefill runs!
    // Skip KV prefix restoration when prompt caching is disabled (--no-cache-prompt / cache_prompt: false),
    // when a per-request custom loop_count override is active, OR when multimodal images are present.
    const bool allow_prefix_cache = slot.allow_prompt_cache;
    if (allow_prefix_cache && slot.prompt_cursor == 0u && cache_manager_ != nullptr && runner_ != nullptr &&
        slot.prompt_tokens_vec.size() > engine::kernels::kKvBlockSize) {
        constexpr uint32_t kBs = engine::kernels::kKvBlockSize;
        const uint32_t vram_matched = runner_->match_vram_prefix_tokens(slot.prompt_tokens_vec);
        const uint32_t max_usable =
            static_cast<uint32_t>(((slot.prompt_tokens_vec.size() - 1u) / kBs) * kBs);
        if (should_import_external_prefix(vram_matched, max_usable)) {
            const uint32_t min_usable_floor =
                vram_matched + kDefaultMinExternalPrefixImportGain - 1u;
            if (auto restored = cache_manager_->lookup_best_prefix(
                    slot.prompt_tokens_vec, min_usable_floor, slot.lora_fingerprint);
                restored.has_value() &&
                should_import_external_prefix(vram_matched, restored->usable_tokens)) {
                (void)runner_->import_prefix_kv(restored->snapshot, restored->pinned);
            }
        }
    }

    std::span<const int32_t> fused_hdr_span{};
    if (slot.effective_parser_fmt != ParserFormat::Plain &&
        !slot.skip_pre_ttft_header &&
        !pre_ttft_header_candidates_.sequences.empty() &&
        !slot.use_cpu_fallback && !has_grammar &&
        slot.effective_max_tokens > pre_ttft_header_candidates_.sequences[0].size()) {
        fused_hdr_span = pre_ttft_header_candidates_.sequences[0];
    }

    uint32_t accepted_count = 0u;
    std::array<int32_t, engine::runtime::CoherentMailbox::kMaxAcceptedTokens> accepted_tokens{};

    // Defense-in-depth (STAGE-C-HIGH-1): release any lingering lazy modality lease when
    // the drafter is evicted so multi-chunk tail restore or overflow staging never hits DynamicPool OOM.
    release_lazy_vision_for_drafter_if_needed();

    if (!use_bounded_slice && slot.prompt_cursor == 0u) {
        if (drafter_ != nullptr && !is_gpu_runner && attach_drafter) {
            drafter_->reset_state();
            (void)drafter_->observe_prompt(slot.prompt_tokens_vec);
        }
        engine::ForwardRequest pre{};
        pre.seq_id                    = slot.seq_id;
        pre.tokens                    = slot.prompt_tokens_vec;
        pre.sampling                  = slot.req.sampling.base;
        pre.capture_taps              = attach_drafter;
        pre.use_prefix_cache          = allow_prefix_cache;
        pre.grammar_bitmask           = pre_mask;
        pre.history_tokens            = slot.prompt_tokens_vec;
        pre.image_embeddings          = slot.slot_image_spans;
        pre.speculative_header_tokens = fused_hdr_span;
        pre.on_prefill_progress       = [this, &slot](
                                      uint32_t cached_toks,
                                      uint32_t processed_new,
                                      uint32_t /*total_new*/,
                                      double elapsed_ms) {
            slot.prefix_cached_tokens           = cached_toks;
            slot.final_res.prefix_cached_tokens = cached_toks;
            slot.prompt_processed = std::min<uint32_t>(
                slot.prompt_tokens, cached_toks + processed_new);
            if (processed_new > 0u && elapsed_ms > 0.0) {
                slot.prompt_tok_per_s = static_cast<double>(processed_new) * 1000.0 / elapsed_ms;
            }
            update_slot_snapshot(slot);
        };

        auto pre_res = runner_->prefill(pre);
        if (!pre_res.ok()) {
            fail_slot(slot, pre_res.status());
            return;
        }
        completed             = true;
        first_tok             = pre_res.value().next_token;
        accepted_count        = pre_res.value().accepted_count;
        accepted_tokens       = pre_res.value().accepted_tokens;
        matched_tok           = pre_res.value().prefix_matched_tokens;
        seq_after             = pre_res.value().seq_len_after;
        slot.prompt_cursor    = total_len;
        slot.prompt_processed = total_len;
    } else {
        engine::PrefillSliceRequest sreq{};
        sreq.seq_id                    = slot.seq_id;
        sreq.full_prompt_tokens        = slot.prompt_tokens_vec;
        sreq.cursor                    = slot.prompt_cursor;
        sreq.max_slice_tokens          = use_bounded_slice ? slice_tokens : 0u;
        sreq.sampling                  = slot.req.sampling.base;
        sreq.capture_taps              = attach_drafter;
        sreq.use_prefix_cache          = allow_prefix_cache;
        sreq.grammar_bitmask           = pre_mask;
        sreq.history_tokens            = slot.prompt_tokens_vec;
        sreq.image_embeddings          = slot.slot_image_spans;
        sreq.speculative_header_tokens = fused_hdr_span;

        const int64_t t_slice_start_ns = now_steady_ns(clock_);
        auto sres = runner_->prefill_slice(sreq);
        if (!sres.ok()) {
            fail_slot(slot, sres.status());
            return;
        }
        const uint32_t prefilled_toks = sres.value().prefilled_tokens;
        if (use_bounded_slice && prefilled_toks >= 16u) {
            const double slice_ms = static_cast<double>(now_steady_ns(clock_) - t_slice_start_ns) / 1e6;
            if (slice_ms >= 0.5) {
                const uint32_t measured_toks = std::clamp<uint32_t>(prefilled_toks & ~15u, 16u, 128u);
                if (last_interleave_slice_tokens_ == measured_toks && ema_interleave_slice_ms_ > 0.0) {
                    ema_interleave_slice_ms_ = 0.5 * ema_interleave_slice_ms_ + 0.5 * slice_ms;
                } else {
                    ema_interleave_slice_ms_ = slice_ms;
                }
                last_interleave_slice_tokens_ = measured_toks;
            }
        }
        completed             = sres.value().completed;
        first_tok             = sres.value().next_token;
        accepted_count        = sres.value().accepted_count;
        accepted_tokens       = sres.value().accepted_tokens;
        matched_tok           = sres.value().prefix_matched_tokens;
        seq_after             = sres.value().seq_len_after;
        slot.prompt_cursor    = sres.value().new_cursor;
        slot.prompt_processed = slot.prompt_cursor;
    }

    if (matched_tok > 0u) {
        slot.prefix_cached_tokens           = matched_tok;
        slot.final_res.prefix_cached_tokens = matched_tok;
    }
    slot.seq_len_current = seq_after;

    if (!completed) {
        const double elapsed_ms = static_cast<double>(now_steady_ns(clock_) - slot.t_start_ns) / 1e6;
        const uint32_t newly_prefilled =
            (slot.prompt_processed > slot.prefix_cached_tokens)
                ? (slot.prompt_processed - slot.prefix_cached_tokens)
                : 0u;
        slot.prompt_tok_per_s =
            (elapsed_ms > 0.0 && newly_prefilled > 0u)
                ? (static_cast<double>(newly_prefilled) * 1000.0 / elapsed_ms)
                : 0.0;
        update_slot_snapshot(slot);
        return;
    }

    on_slot_prefill_complete(slot);

    if (attach_drafter) {
        drafter_owner_seq_id_ = slot.seq_id;
    } else if (drafter_owner_seq_id_ == slot.seq_id) {
        drafter_owner_seq_id_ = 0u;
    }

    if (slot.effective_max_tokens == 0u) {
        finish_slot_ok(slot);
        return;
    }

    // Optional CPU fallback sampling for first emitted token
    std::optional<engine::spec::CpuSampleResult> detail;
    int32_t chosen_tok = first_tok;
    if (slot.use_cpu_fallback) {
        core::Result<std::vector<float>> lg =
            is_gpu_runner ? runner_->fetch_current_logits_f32(1u) : runner_->get_last_logits_f32();
        if (lg.ok() && !lg.value().empty()) {
            auto ext             = slot.req.sampling;
            ext.base.rng_counter = slot.req.sampling.base.rng_counter;
            auto sr = engine::spec::CpuFallbackSampler::sample(lg.value(), ext, slot.full_history, pre_mask);
            if (sr.ok()) {
                detail     = std::move(sr.value());
                chosen_tok = detail->token_id;
            }
        }
    }

    if (slot.use_cpu_fallback || accepted_count == 0u) {
        accepted_count     = 1u;
        accepted_tokens[0] = chosen_tok;
    }

    // CAT5-H2 / CAT3-R4-HIGH-3: Complete fast in-VRAM tap ingestion & overlapped fc.weight
    // staging BEFORE emitting token #0 so single-stream decode gap[0] matches steady-state
    // latency. When the drafter was evicted during a long prefill (>= spec_prefill_evict_tokens),
    // keep the ~29 ms PCIe restore_after_prefill() lazy on the first speculative_step() so
    // user TTFT / prefill throughput is never blocked on reloading the drafter before token #0!
    if (attach_drafter && drafter_ != nullptr && drafter_owner_seq_id_ == slot.seq_id &&
        runner_ != nullptr && !drafter_->is_evicted()) {
        if (auto fst = runner_->flush_deferred_drafter_work(slot.seq_id); !fst.ok()) {
            fail_slot(slot, fst);
            return;
        }
    }

    slot.phase = SlotPhase::Decode;
    bool     keep_going = true;
    uint32_t emitted    = 0u;
    for (uint32_t ai = 0u; ai < accepted_count; ++ai) {
        int32_t tok = accepted_tokens[ai];
        if (ai + 1u == accepted_count) {
            try_recover_premature_think_eog(slot, tok);
            accepted_tokens[ai] = tok;
        }
        slot.cur_tok      = tok;
        slot.full_history.push_back(tok);
        ++emitted;
        keep_going = handle_slot_token(slot, tok, (ai == 0u && detail) ? &(*detail) : nullptr);
        if (!keep_going) {
            break;
        }
    }

    if (keep_going && has_grammar && !slot.matcher->is_terminated()) {
        auto acc = slot.matcher->accept_token(slot.cur_tok);
        if (!acc.ok()) {
            fail_slot(slot, acc.status());
            return;
        }
        if (slot.matcher->is_terminated()) {
            slot.stopped_on_grammar = true;
            keep_going              = false;
        }
    }

    if (keep_going && attach_drafter && drafter_ != nullptr && drafter_owner_seq_id_ == slot.seq_id) {
        std::array<int32_t, engine::runtime::CoherentMailbox::kMaxAcceptedTokens> slots_arr{};
        for (uint32_t ai = 0u; ai < emitted; ++ai) {
            slots_arr[ai] = static_cast<int32_t>(ai);
        }
        (void)drafter_->commit_accepted(
            std::span<const int32_t>(accepted_tokens.data(), emitted),
            std::span<const int32_t>(slots_arr.data(), emitted));
    }

    update_slot_snapshot(slot);
    if (!keep_going) {
        finish_slot_ok(slot);
    }
}

void ServerScheduler::on_slot_prefill_complete(SlotContext& slot) {
    slot.pending_learned_prefix_tokens = 0u;
    slot.should_park_on_finish         = false;
    if (!slot.allow_prompt_cache || slot.restored_loop || !slot.slot_image_spans.empty() ||
        cache_manager_ == nullptr || !cache_manager_->is_parking_enabled() ||
        runner_ == nullptr || slot.prompt_tokens_vec.empty()) {
        return;
    }
    constexpr uint32_t kBs = engine::kernels::kKvBlockSize;

    // 1. Pure-CPU shared system-prompt learning & VRAM Radix pin metadata (ZERO GPU D2H inside TTFT!)
    const auto learn = cache_manager_->observe_prompt(
        slot.prompt_tokens_vec, slot.req.has_ephemeral_cache_hint, slot.lora_fingerprint);
    for (size_t ei = 0u; ei < learn.unpinned_evictions.size(); ++ei) {
        const auto& [old_key, old_toks] = learn.unpinned_evictions[ei];
        const uint64_t ev_lora_fp       = learn.unpinned_eviction_lora_fingerprints[ei];
        runner_->set_active_lora_fingerprint(ev_lora_fp);
        (void)runner_->unpin_vram_prefix(old_toks);
        runner_->set_active_lora_fingerprint(slot.lora_fingerprint);
        cache_manager_->unpin_prefix_key(old_key);
        for (auto pit = pending_idle_parks_.begin(); pit != pending_idle_parks_.end();) {
            if (pit->pinned && pit->lora_fingerprint == ev_lora_fp && pit->tokens == old_toks) {
                pit = pending_idle_parks_.erase(pit);
            } else {
                ++pit;
            }
        }
    }

    if (learn.promote_prefix_tokens >= kBs &&
        learn.promote_prefix_tokens <= slot.prompt_tokens_vec.size()) {
        const std::span<const int32_t> pspan(slot.prompt_tokens_vec.data(), learn.promote_prefix_tokens);
        if (learn.should_promote_pin ||
            (learn.matched_pinned_prefix && !cache_manager_->has_pinned_prefix(pspan, slot.lora_fingerprint))) {
            const uint32_t swa_window = std::max(
                runner_->spec().swa_window, runner_->kv_cache_fingerprint().swa_window);
            bool swa_tail_resident = true;
            if (swa_window > 0u && slot.prompt_tokens_vec.size() > learn.promote_prefix_tokens) {
                const std::span<const int32_t> probe_span(
                    slot.prompt_tokens_vec.data(),
                    static_cast<size_t>(learn.promote_prefix_tokens) + 1u);
                swa_tail_resident =
                    (runner_->match_vram_prefix_tokens(probe_span) >= learn.promote_prefix_tokens);
            }
            if (swa_tail_resident) {
                (void)runner_->pin_vram_prefix(pspan);
                slot.pending_learned_prefix_tokens = learn.promote_prefix_tokens;
            }
        }
    }

    // 2. Defer ALL GPU D2H export_prefix_kv() calls until finish_slot_ok() AFTER [DONE] is flushed!
    slot.should_park_on_finish = true;
}

void ServerScheduler::step_decode_slots(
    const std::vector<uint32_t>& decode_indices,
    const RuntimeConfigSnapshot& rc,
    uint32_t effective_draft_n_max) {
    if (decode_indices.empty()) {
        return;
    }

    const bool is_gpu_runner = (runner_ != nullptr) && runner_->is_gpu_runner();
    const uint32_t max_ctx_limit = runner_->spec().max_ctx;

    // Solo decode fast path: preserves 100% of single-slot DFlash2 / Suffix speculative speed!
    if (decode_indices.size() == 1u) {
        auto& slot = slots_[decode_indices[0]];
        if (!slot.ch || slot.ch->cancelled.load(std::memory_order_acquire)) {
            record_cancelled_slot(slot);
            park_slot_kv_on_finish(slot);
            reset_slot_idle(slot);
            return;
        }

        const bool has_grammar = (slot.matcher && slot.matcher->valid());
        if (auto lst = bind_active_lora(slot.req.lora_adapters); !lst.ok()) {
            fail_slot(slot, lst);
            return;
        }
        ++slot.decode_step_counter;
        engine::SamplingConfig step_samp = slot.req.sampling.base;
        step_samp.rng_counter            = slot.req.sampling.base.rng_counter + slot.decode_step_counter;

        if (!slot.forced_tokens_queue.empty() && !slot.think_close_started_pop &&
            slot.parser && !slot.parser->in_reasoning()) {
            slot.forced_tokens_queue.clear();
        }
        const bool has_forced_tok = !slot.forced_tokens_queue.empty();

        const bool can_spec =
            !has_forced_tok &&
            (drafter_ != nullptr) &&
            !slot.use_cpu_fallback &&
            (effective_draft_n_max > 0u) &&
            (slot.generated_tokens + 1u < slot.effective_max_tokens) &&
            (drafter_owner_seq_id_ == slot.seq_id) &&
            (max_ctx_limit == 0u || slot.seq_len_current + engine::DraftTree::kMaxNodes <= max_ctx_limit);

        if (can_spec) {
            // Defense-in-depth (STAGE-C-HIGH-1): guarantee no lingering lazy vision TTL lease
            // collides with deferred drafter_->restore_after_prefill() inside speculative_step().
            release_lazy_vision_for_drafter_if_needed();

            // Pre-TTFT zero-drafter hidden-header fast path:
            // When the parser suppressed initial channel-header token(s) (0 visible SSE deltas
            // emitted yet) and the runner has deferred drafter restore / prompt-tail tap work,
            // verify the remaining header tokens + first visible token in ONE lightweight target
            // pass BEFORE running restore_after_prefill() + ingest_taps(2048)!
            if (!slot.has_emitted_visible_sse &&
                slot.generated_tokens <= 4u &&
                !has_grammar &&
                runner_->can_run_pre_ttft_header_step(slot.seq_id)) {
                const auto hdr_tree = build_pre_ttft_header_tree(
                    slot.cur_tok, pre_ttft_header_candidates_, engine::DraftTree::kMaxNodes);
                if (hdr_tree.n_nodes > 1u) {
                    auto h_res = runner_->speculative_header_step(
                        slot.seq_id, hdr_tree, step_samp, slot.full_history);
                    if (!h_res.ok()) {
                        fail_slot(slot, h_res.status());
                        return;
                    }
                    const auto& out = h_res.value();
                    slot.seq_len_current = out.seq_len_after;
                    bool keep_going = true;
                    for (uint32_t ai = 0u; ai < out.accepted_count; ++ai) {
                        const int32_t tok = out.accepted_tokens[ai];
                        slot.cur_tok = tok;
                        slot.full_history.push_back(tok);
                        keep_going = handle_slot_token(slot, tok, nullptr);
                        if (!keep_going) {
                            break;
                        }
                    }
                    if (!keep_going) {
                        finish_slot_ok(slot);
                    }
                    return;
                }
            }

            const uint32_t remaining_toks = slot.effective_max_tokens - slot.generated_tokens;
            const uint32_t target_nodes = std::clamp<uint32_t>(
                std::min(effective_draft_n_max, remaining_toks), 1u, engine::DraftTree::kMaxNodes);
            if (target_nodes != last_applied_tree_n_) {
                engine::TreeConfig tcfg{};
                tcfg.alpha     = rc.tree_alpha;
                tcfg.min_p     = rc.tree_min_p;
                tcfg.max_nodes = target_nodes;
                tcfg.pad_to    = (effective_draft_n_max <= 7u) ? 8u : engine::DraftTree::kMaxNodes;
                populate_tree_eog_exclusions(tcfg);
                runner_->set_tree_config(tcfg);
                last_applied_tree_n_ = target_nodes;
            }

            if (is_gpu_runner) {
                runner_->set_grammar_matcher(has_grammar ? slot.matcher.get() : nullptr);
                auto sp_res = runner_->speculative_step(slot.seq_id, slot.cur_tok, step_samp, slot.full_history);
                runner_->set_grammar_matcher(nullptr);
                if (!sp_res.ok()) {
                    fail_slot(slot, sp_res.status());
                    return;
                }
                const auto& out = sp_res.value();
                slot.seq_len_current = out.seq_len_after;
                bool keep_going = true;
                for (uint32_t ai = 0u; ai < out.accepted_count; ++ai) {
                    int32_t tok = out.accepted_tokens[ai];
                    if (ai + 1u == out.accepted_count) {
                        try_recover_premature_think_eog(slot, tok);
                    }
                    slot.cur_tok = tok;
                    slot.full_history.push_back(tok);
                    keep_going = handle_slot_token(slot, tok, nullptr);
                    if (!keep_going) {
                        break;
                    }
                }
                if (has_grammar && slot.matcher->is_terminated()) {
                    slot.stopped_on_grammar = true;
                    keep_going              = false;
                }
                if (!keep_going) {
                    finish_slot_ok(slot);
                }
                return;
            }

            // Generic / mock runner speculative path
            engine::TreeConfig tcfg{};
            tcfg.alpha     = rc.tree_alpha;
            tcfg.min_p     = rc.tree_min_p;
            tcfg.max_nodes = target_nodes;
            tcfg.pad_to    = engine::DraftTree::kMaxNodes;
            populate_tree_eog_exclusions(tcfg);
            const engine::runtime::HipStream dummy_stream{};
            engine::DraftTree tree{};
            const bool proposed = drafter_->propose_tree(dummy_stream, slot.cur_tok, nullptr, tcfg, tree).ok();
            if (proposed && tcfg.exclude_draft_token_count > 0u) {
                tree.prune_excluded_tokens(
                    std::span<const int32_t>(tcfg.exclude_draft_tokens.data(), tcfg.exclude_draft_token_count));
            }
            if (proposed && tree.n_nodes > 1u) {
                std::span<const uint32_t> tree_mask;
                if (has_grammar && !slot.matcher->is_terminated()) {
                    slot.mask_buf.assign(static_cast<size_t>(tree.pad_to) * slot.matcher->bitmask_words(), 0xFFFFFFFFu);
                    if (slot.matcher->fill_draft_tree_bitmasks(tree, slot.mask_buf).ok()) {
                        tree_mask = slot.mask_buf;
                    }
                }
                auto vr = runner_->verify_tree_with_constraints(
                    slot.seq_id, tree, step_samp, false, tree_mask, slot.full_history);
                if (!vr.ok()) {
                    fail_slot(slot, vr.status());
                    return;
                }
                const auto& vout = vr.value();
                slot.seq_len_current = vout.seq_len_after;
                uint32_t committed = 0u;
                bool keep_going    = true;
                for (uint32_t ai = 0u; ai < vout.accepted_count; ++ai) {
                    int32_t tok = vout.accepted_tokens[ai];
                    if (ai + 1u == vout.accepted_count) {
                        try_recover_premature_think_eog(slot, tok);
                    }
                    slot.cur_tok = tok;
                    slot.full_history.push_back(tok);
                    ++committed;
                    keep_going = handle_slot_token(slot, tok, nullptr);
                    if (has_grammar && !slot.matcher->is_terminated()) {
                        auto acc = slot.matcher->accept_token(tok);
                        if (!acc.ok()) {
                            fail_slot(slot, acc.status());
                            return;
                        }
                        if (slot.matcher->is_terminated()) {
                            slot.stopped_on_grammar = true;
                            keep_going              = false;
                        }
                    }
                    if (!keep_going) {
                        break;
                    }
                }
                if (committed > 0u) {
                    (void)drafter_->commit_accepted(
                        std::span<const int32_t>(vout.accepted_tokens.data(), committed),
                        std::span<const int32_t>(vout.accepted_slots.data(), committed));
                }
                if (!keep_going) {
                    finish_slot_ok(slot);
                }
                return;
            }
        }

        // Single-slot standard decode_step (no drafter, CPU fallback, or adaptive n_max == 0)
        std::span<const uint32_t> step_mask;
        if (has_grammar && !slot.matcher->is_terminated()) {
            slot.mask_buf.assign(slot.matcher->bitmask_words(), 0xFFFFFFFFu);
            auto fm = slot.matcher->fill_next_token_bitmask(slot.mask_buf);
            if (!fm.ok()) {
                fail_slot(slot, fm.status());
                return;
            }
            step_mask = slot.mask_buf;
        }
        const bool keep_drafter_synced =
            has_forced_tok && is_gpu_runner && drafter_ != nullptr && !slot.use_cpu_fallback &&
            drafter_owner_seq_id_ == slot.seq_id;
        if (keep_drafter_synced) {
            if (auto fst = runner_->flush_deferred_drafter_work(slot.seq_id); !fst.ok()) {
                fail_slot(slot, fst);
                return;
            }
        }
        engine::ForwardRequest dec{};
        dec.seq_id           = slot.seq_id;
        const int32_t in_tok = slot.cur_tok;
        dec.tokens           = std::span<const int32_t>(&in_tok, 1u);
        dec.sampling         = step_samp;
        dec.capture_taps     = keep_drafter_synced;
        dec.use_prefix_cache = slot.allow_prompt_cache;
        dec.grammar_bitmask  = step_mask;
        dec.history_tokens   = slot.full_history;
        auto dr = runner_->decode_step(dec);
        if (!dr.ok()) {
            fail_slot(slot, dr.status());
            return;
        }
        slot.seq_len_current = dr.value().seq_len_after;
        if (keep_drafter_synced) {
            const auto* strm = runner_->rank_stream_ptr(0u);
            const auto tptrs = runner_->tap_buffers_dev(0u);
            if (strm != nullptr && !tptrs.empty()) {
                const int32_t s0 = 0;
                (void)drafter_->ingest_taps(
                    *strm, tptrs.data(), static_cast<uint32_t>(tptrs.size()), 1u, &s0);
            }
        }

        std::optional<engine::spec::CpuSampleResult> detail;
        int32_t chosen_tok = dr.value().next_token;
        if (has_forced_tok) {
            chosen_tok = slot.forced_tokens_queue.front();
            slot.forced_tokens_queue.pop_front();
            slot.think_close_started_pop = true;
        } else if (slot.use_cpu_fallback) {
            core::Result<std::vector<float>> lg =
                is_gpu_runner ? runner_->fetch_current_logits_f32(1u) : runner_->get_last_logits_f32();
            if (lg.ok() && !lg.value().empty()) {
                auto ext             = slot.req.sampling;
                ext.base.rng_counter = step_samp.rng_counter;
                auto sr = engine::spec::CpuFallbackSampler::sample(lg.value(), ext, slot.full_history, step_mask);
                if (sr.ok()) {
                    detail     = std::move(sr.value());
                    chosen_tok = detail->token_id;
                }
            }
        }

        if (!has_forced_tok) {
            try_recover_premature_think_eog(slot, chosen_tok);
        }

        slot.cur_tok = chosen_tok;
        slot.full_history.push_back(chosen_tok);
        bool keep_going = handle_slot_token(slot, chosen_tok, detail ? &(*detail) : nullptr);
        if (keep_going && has_grammar && !slot.matcher->is_terminated()) {
            auto acc = slot.matcher->accept_token(chosen_tok);
            if (!acc.ok()) {
                fail_slot(slot, acc.status());
                return;
            }
            if (slot.matcher->is_terminated()) {
                slot.stopped_on_grammar = true;
                keep_going              = false;
            }
        }
        if (keep_going && drafter_ != nullptr && !slot.use_cpu_fallback && drafter_owner_seq_id_ == slot.seq_id) {
            const int32_t s0 = 0;
            (void)drafter_->commit_accepted(
                std::span<const int32_t>(&chosen_tok, 1u),
                std::span<const int32_t>(&s0, 1u));
        }
        if (!keep_going) {
            finish_slot_ok(slot);
        }
        return;
    }

    // Multi-slot batched decode path (B >= 2): invalidate single-slot stateful drafter ownership
    // and execute all GPU-batchable decode slots in ONE single GPU forward pass!
    drafter_owner_seq_id_ = 0u;

    std::vector<uint32_t> gpu_batch_indices;
    std::vector<uint32_t> cpu_fallback_indices;
    gpu_batch_indices.reserve(decode_indices.size());

    for (uint32_t sidx : decode_indices) {
        auto& slot = slots_[sidx];
        if (!slot.ch || slot.ch->cancelled.load(std::memory_order_acquire)) {
            record_cancelled_slot(slot);
            park_slot_kv_on_finish(slot);
            reset_slot_idle(slot);
            continue;
        }
        if (slot.use_cpu_fallback) {
            cpu_fallback_indices.push_back(sidx);
        } else {
            gpu_batch_indices.push_back(sidx);
        }
    }

    if (!gpu_batch_indices.empty()) {
        // Partition GPU-batchable decode slots by identical active LoRA adapter list so each
        // decode_batch executes with exact per-request LoRA composition (single batch when empty/identical).
        std::vector<std::vector<uint32_t>> lora_groups;
        for (uint32_t sidx : gpu_batch_indices) {
            const auto& slot_lora = slots_[sidx].req.lora_adapters;
            bool placed = false;
            for (auto& grp : lora_groups) {
                if (slots_[grp.front()].req.lora_adapters == slot_lora) {
                    grp.push_back(sidx);
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                lora_groups.push_back({sidx});
            }
        }

        for (const auto& grp : lora_groups) {
            if (auto lst = bind_active_lora(slots_[grp.front()].req.lora_adapters); !lst.ok()) {
                for (uint32_t sidx : grp) {
                    fail_slot(slots_[sidx], lst);
                }
                continue;
            }
            std::vector<engine::BatchDecodeItem> items;
            std::vector<uint32_t>                valid_indices;
            items.reserve(grp.size());
            valid_indices.reserve(grp.size());

            for (uint32_t sidx : grp) {
                auto& slot = slots_[sidx];
                const bool has_grammar = (slot.matcher && slot.matcher->valid());
                std::span<const uint32_t> slot_mask;
                if (has_grammar && !slot.matcher->is_terminated()) {
                    slot.mask_buf.assign(slot.matcher->bitmask_words(), 0xFFFFFFFFu);
                    auto fm = slot.matcher->fill_next_token_bitmask(slot.mask_buf);
                    if (!fm.ok()) {
                        fail_slot(slot, fm.status());
                        continue;
                    }
                    slot_mask = slot.mask_buf;
                }
                ++slot.decode_step_counter;
                engine::BatchDecodeItem item{};
                item.seq_id               = slot.seq_id;
                item.token_id             = slot.cur_tok;
                item.sampling             = slot.req.sampling.base;
                item.sampling.rng_counter = slot.req.sampling.base.rng_counter + slot.decode_step_counter;
                item.grammar_bitmask      = slot_mask;
                item.history_tokens       = slot.full_history;
                item.use_prefix_cache     = slot.allow_prompt_cache;
                items.push_back(item);
                valid_indices.push_back(sidx);
            }

            if (!items.empty()) {
                engine::BatchDecodeRequest breq{};
                breq.items = items;
                auto bres = runner_->decode_batch(breq);
                if (!bres.ok()) {
                    for (uint32_t sidx : valid_indices) {
                        fail_slot(slots_[sidx], bres.status());
                    }
                } else {
                    const auto& bout = bres.value();
                    for (size_t bi = 0u; bi < valid_indices.size(); ++bi) {
                        auto& slot = slots_[valid_indices[bi]];
                        if (bi >= bout.next_tokens.size()) {
                            fail_slot(slot, core::Status::Error(core::ErrorCode::InternalError, "decode_batch short output"));
                            continue;
                        }
                        if (!slot.forced_tokens_queue.empty() && !slot.think_close_started_pop &&
                            slot.parser && !slot.parser->in_reasoning()) {
                            slot.forced_tokens_queue.clear();
                        }
                        const bool has_forced_tok = !slot.forced_tokens_queue.empty();
                        int32_t tok = bout.next_tokens[bi];
                        if (has_forced_tok) {
                            tok = slot.forced_tokens_queue.front();
                            slot.forced_tokens_queue.pop_front();
                            slot.think_close_started_pop = true;
                        } else {
                            try_recover_premature_think_eog(slot, tok);
                        }
                        if (bi < bout.seq_lens_after.size()) {
                            slot.seq_len_current = bout.seq_lens_after[bi];
                        }
                        slot.cur_tok = tok;
                        slot.full_history.push_back(tok);
                        bool keep_going = handle_slot_token(slot, tok, nullptr);
                        const bool has_grammar = (slot.matcher && slot.matcher->valid());
                        if (keep_going && has_grammar && !slot.matcher->is_terminated()) {
                            auto acc = slot.matcher->accept_token(tok);
                            if (!acc.ok()) {
                                fail_slot(slot, acc.status());
                                continue;
                            }
                            if (slot.matcher->is_terminated()) {
                                slot.stopped_on_grammar = true;
                                keep_going              = false;
                            }
                        }
                        if (!keep_going) {
                            finish_slot_ok(slot);
                        }
                    }
                }
            }
        }
    }

    // Handle any rare CPU-fallback slots individually without blocking GPU batching of sibling slots
    for (uint32_t sidx : cpu_fallback_indices) {
        std::vector<uint32_t> single{sidx};
        step_decode_slots(single, rc, 0u);
    }
}

void ServerScheduler::unload_model_on_worker(bool force, bool is_idle_unload) {
    if (force) {
        for (auto& s : slots_) {
            if (s.phase != SlotPhase::Idle) {
                fail_slot(s, core::Status::Cancelled("model unloaded"));
            }
        }
    }

    flush_pending_idle_parks(/*force_all=*/true);

    if (cache_manager_ != nullptr) {
        cache_manager_->detach_model();
    }

    // Strict reverse-dependency destruction: 100% GPU VRAM released (0 MiB leaked)
    drafter_owner_seq_id_         = 0u;
    last_applied_tree_n_          = 0u;
    ema_interleave_slice_ms_      = 0.0;
    last_interleave_slice_tokens_ = 0u;
    ema_decode_step_ms_           = 0.0;
    if (runner_) {
        runner_->set_drafter(nullptr);
    }
    drafter_.reset();
    aux_owner_.reset();
    if (modality_encoder_) {
        modality_encoder_->release_gpu_lease();
    }
    modality_encoder_.reset();
    modality_lazy_gpu_ = true;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        cached_vision_ref_.reset();
        cached_lora_ids_.clear();
    }
    vision_encoder_.reset();
    runner_.reset();
    last_bound_lora_.clear();
    last_bound_lora_fp_ = 0ull;
    lora_hook_.reset();
    if (health_guard_) {
        health_guard_->set_baseline_vram_bytes(0u);
    }
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        active_draft_n_max_ = 0u;
    }
    grammar_cache_ = engine::spec::GrammarCompilerCache{};
    tokenizer_     = engine::vocab::Tokenizer{};
    chat_template_ = ChatTemplateEngine{};
    pre_ttft_header_candidates_.sequences.clear();
    recent_turn_tokens_.clear();

    idle_unloaded_ = is_idle_unload;
    if (is_idle_unload) {
        std::lock_guard<std::mutex> lk(state_mu_);
        ++idle_unload_count_;
    }
    sync_cached_model_state();
}

core::Status ServerScheduler::load_model_on_worker(const ModelLoadSpec& spec, bool is_auto_reload) {
    const bool        had_prior_model = (runner_ != nullptr);
    const std::string prior_model_id  = cfg_.model_id;

    if (!model_loader_) {
        const std::string prior_state =
            had_prior_model ? ("retained (" + prior_model_id + ")") : std::string("unloaded");
        (void)core::log_diag_error(
            "server",
            "hot-swap",
            "Model hot-swap load failed: loader not configured",
            "target_model=" + spec.model_path + " prior_model_state=" + prior_state,
            "Start valinor-server with hot-swap model loading configured.");
        return core::Status::Error(
            core::ErrorCode::UnsupportedFormat,
            "model hot-swap loader is not configured on this server (prior_model_state=" + prior_state + ")");
    }

    // CAT4-R5-H1: Preflight path/format/arch/LoRA checks BEFORE unloading the active model
    // so invalid or incompatible POST /api/models/load requests preserve the running model with 0 downtime!
    if (cfg_.model_preflight) {
        if (auto pst = cfg_.model_preflight(spec); !pst.ok()) {
            const std::string prior_state =
                had_prior_model ? ("retained (" + prior_model_id + ")") : std::string("unloaded");
            (void)core::log_diag_error(
                "server",
                "hot-swap",
                "Model hot-swap preflight rejected target model; active model retained",
                "target_model=" + spec.model_path + " error=" + pst.to_string() +
                    " prior_model_state=" + prior_state,
                "Verify the GGUF/LoRA path, format, and architecture compatibility, then retry POST /api/models/load.");
            return core::Status::Error(
                pst.code,
                pst.message + " (prior_model_state=" + prior_state + ")");
        }
    }

    // Unload active model FIRST: guaranteed 0 peak overlap VRAM!
    if (had_prior_model) {
        unload_model_on_worker(spec.force, /*is_idle_unload=*/false);
    }

    auto res = model_loader_(spec);
    if (!res.ok()) {
        // Leave state cleanly Unloaded with 0 leaked resources
        if (is_auto_reload) {
            idle_unloaded_ = true;
            sync_cached_model_state();
        }
        const std::string prior_state =
            had_prior_model
                ? ("unloaded (prior model '" + prior_model_id + "' was cleanly unloaded; 0 MiB VRAM retained)")
                : std::string("unloaded (no prior model was loaded)");
        (void)core::log_diag_error(
            "server",
            "hot-swap",
            "Model hot-swap load failed",
            "target_model=" + spec.model_path + " error=" + res.status().to_string() +
                " prior_model_state=" + prior_state,
            "Verify the GGUF path, format/architecture compatibility, and VRAM budget, then retry POST /api/models/load.");
        return core::Status::Error(
            res.error_code(),
            res.status().message + " (prior_model_state=" + prior_state + ")");
    }
    auto bundle = std::move(res.value());
    if (!bundle.runner) {
        const std::string prior_state =
            had_prior_model ? ("unloaded (prior model '" + prior_model_id + "' unloaded)") : std::string("unloaded");
        (void)core::log_diag_error(
            "server",
            "hot-swap",
            "Model hot-swap load failed: loader returned null runner",
            "target_model=" + spec.model_path + " prior_model_state=" + prior_state,
            "Inspect model loader configuration and retry POST /api/models/load.");
        return core::Status::Error(
            core::ErrorCode::InternalError,
            "model loader returned null runner (prior_model_state=" + prior_state + ")");
    }

    lora_hook_                    = std::move(bundle.lora_hook);
    if (bundle.default_lora_adapters.has_value()) {
        cfg_.default_lora_adapters = std::move(*bundle.default_lora_adapters);
    } else if (!lora_hook_) {
        cfg_.default_lora_adapters.clear();
    } else if (!cfg_.default_lora_adapters.empty()) {
        std::vector<engine::hooks::ActiveLoraRef> kept;
        kept.reserve(cfg_.default_lora_adapters.size());
        for (const auto& ref : cfg_.default_lora_adapters) {
            if (lora_hook_->registry().has_adapter(ref.adapter_id)) {
                kept.push_back(ref);
            }
        }
        cfg_.default_lora_adapters = std::move(kept);
    }
    ema_interleave_slice_ms_      = 0.0;
    last_interleave_slice_tokens_ = 0u;
    ema_decode_step_ms_           = 0.0;
    last_bound_lora_.clear();
    last_bound_lora_fp_ = 0ull;
    runner_             = std::move(bundle.runner);
    vision_encoder_    = std::move(bundle.vision_encoder);
    modality_encoder_  = vision_encoder_;
    modality_lazy_gpu_ = vision_encoder_ ? vision_encoder_->config().lazy_gpu : true;
    aux_owner_         = std::move(bundle.aux_owner);
    drafter_           = std::move(bundle.drafter);
    tokenizer_      = std::move(bundle.tokenizer);
    chat_template_  = std::move(bundle.chat_template);

    std::string next_id = bundle.model_id;
    if (next_id.empty()) {
        next_id = runner_->spec().model_name;
    }
    if (next_id.empty()) {
        next_id = "valinor-model";
    }
    const std::string next_model_path =
        bundle.model_path.empty() ? spec.model_path : bundle.model_path;
    const std::string next_draft_path =
        bundle.draft_model_path.empty() ? spec.draft_model_path : bundle.draft_model_path;
    const std::string next_mmproj_path =
        bundle.mmproj_path.empty() ? spec.mmproj_path : bundle.mmproj_path;
    const std::string next_adapter_path =
        bundle.loop_adapter_path.empty() ? spec.loop_adapter_path : bundle.loop_adapter_path;

    if (spec.idle_unload_sec.has_value() && runtime_config_ != nullptr) {
        auto rc_snap = runtime_config_->snapshot();
        rc_snap.idle_unload_sec = *spec.idle_unload_sec;
        runtime_config_->reset(std::move(rc_snap));
    }

    last_load_spec_ = bundle.load_options.model_path.empty() ? spec : bundle.load_options;
    if (last_load_spec_.model_path.empty()) {
        last_load_spec_.model_path = next_model_path;
    }
    idle_unloaded_    = false;
    last_activity_ns_ = now_steady_ns(clock_);

    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (is_auto_reload) {
            ++auto_reload_count_;
        } else if (ever_loaded_) {
            ++hot_swap_count_;
        }
        ever_loaded_                = true;
        spec_steps_offset_          = 0u;
        spec_accepted_offset_       = 0u;
        spec_drafted_offset_        = 0u;
        spec_accepted_draft_offset_ = 0u;
        batched_decode_offset_      = 0u;
    }

    install_active_model_locked_or_worker(
        std::move(next_id),
        next_model_path,
        next_draft_path,
        next_mmproj_path,
        next_adapter_path,
        /*sync_cache_manager=*/true);
    return core::Status::Ok();
}

void ServerScheduler::run_bench_on_worker(const engine::bench::BenchConfig& cfg) {
    if (!runner_) {
        std::lock_guard<std::mutex> lk(state_mu_);
        bench_status_.state = AsyncTaskState::Failed;
        bench_status_.error = "model_unloaded: no model is currently loaded";
        return;
    }
    release_lazy_vision_for_drafter_if_needed();
    (void)bind_active_lora({});

    const engine::vocab::Tokenizer* tok_ptr = tokenizer_.valid() ? &tokenizer_ : nullptr;
    core::Result<engine::bench::BenchReport> res =
        core::Status::Error(core::ErrorCode::InternalError, "bench uninitialized");
    if (runner_->is_gpu_runner()) {
        res = engine::bench::run_benchmark(*runner_, tok_ptr, cfg);
    } else {
        res = run_generic_runner_benchmark(*runner_, tok_ptr, cfg, clock_);
    }

    pending_idle_parks_.clear();
    runner_->clear_kv();
    drafter_owner_seq_id_ = 0u;
    if (drafter_) {
        drafter_->reset_state();
    }
    last_activity_ns_ = now_steady_ns(clock_);

    std::lock_guard<std::mutex> lk(state_mu_);
    cached_last_activity_ns_ = last_activity_ns_;
    if (!res.ok()) {
        (void)core::log_diag_warn(
            "server",
            "bench",
            "Built-in benchmark failed",
            "error=" + res.status().to_string(),
            "Verify model state and VRAM headroom, then retry POST /api/bench/run.");
        bench_status_.state = AsyncTaskState::Failed;
        bench_status_.error = res.status().to_string();
    } else {
        bench_status_.state       = AsyncTaskState::Completed;
        bench_status_.error.clear();
        bench_status_.report_json = engine::bench::bench_report_to_json(res.value());
        bench_status_.markdown    = engine::bench::format_bench_report_markdown(res.value());
    }
}

void ServerScheduler::run_autotune_on_worker(const engine::bench::AutoTuneConfig& in_cfg) {
    if (!runner_) {
        std::lock_guard<std::mutex> lk(state_mu_);
        autotune_status_.state = AsyncTaskState::Failed;
        autotune_status_.error = "model_unloaded: no model is currently loaded";
        return;
    }
    release_lazy_vision_for_drafter_if_needed();
    (void)bind_active_lora({});

    engine::bench::AutoTuneConfig cfg = in_cfg;
    if (cfg.model_name.empty()) {
        cfg.model_name = cfg_.model_id.empty() ? runner_->spec().model_name : cfg_.model_id;
    }
    if (cfg.hardware_signature.empty()) {
        cfg.hardware_signature = "valinor-live-ws" + std::to_string(runner_->world_size());
    }
    if (cfg.config_dir.empty() && !cfg_.config_dir.empty()) {
        cfg.config_dir = cfg_.config_dir;
    }
    cfg.world_size         = runner_->world_size();
    cfg.has_drafter        = (drafter_ != nullptr);
    auto* comp_drafter     = dynamic_cast<engine::spec::CompositeDrafter*>(drafter_.get());
    auto* suffix_drafter   = dynamic_cast<engine::spec::SuffixDrafter*>(drafter_.get());
    cfg.has_suffix_drafter = (suffix_drafter != nullptr) || (comp_drafter != nullptr);

    const engine::vocab::Tokenizer* tok_ptr = tokenizer_.valid() ? &tokenizer_ : nullptr;
    core::Result<engine::bench::AutoTuneReport> res =
        core::Status::Error(core::ErrorCode::InternalError, "auto-tune uninitialized");

    if (runner_->is_gpu_runner()) {
        auto eval = engine::bench::make_live_runner_evaluator(
            *runner_, tok_ptr, suffix_drafter, comp_drafter, cfg);
        res = engine::bench::run_auto_tune(cfg, eval);
        if (res.ok()) {
            engine::bench::apply_candidate_live(
                *runner_, suffix_drafter, comp_drafter, res.value().winner.candidate);
        }
    } else {
        if (cfg.grid_gemm_split_k.empty()) {
            cfg.grid_gemm_split_k = {0, 4};
        }
        if (cfg.probe_decode_tokens == 0u || cfg.probe_decode_tokens > 8u) {
            cfg.probe_decode_tokens = 4u;
        }
        auto eval = [this, &cfg](const engine::bench::AutoTuneCandidate&) -> engine::bench::AutoTuneProbeMetrics {
            engine::bench::AutoTuneProbeMetrics m{};
            runner_->clear_kv();
            std::vector<int32_t> ptoks{1, 2, 3, 4};
            engine::SamplingConfig samp{};
            samp.temperature = 0.0f;
            const int64_t t0 = now_steady_ns(clock_);
            engine::ForwardRequest pre{};
            pre.seq_id           = 1u;
            pre.tokens           = ptoks;
            pre.sampling         = samp;
            pre.use_prefix_cache = false;
            auto pr = runner_->prefill(pre);
            if (!pr.ok()) {
                m.eval_error = pr.status().to_string();
                return m;
            }
            const int64_t t1 = now_steady_ns(clock_);
            m.ttft_ms = std::max(0.01, static_cast<double>(t1 - t0) / 1e6);
            int32_t cur = pr.value().next_token;
            m.greedy_tokens.push_back(cur);
            const int64_t td0 = now_steady_ns(clock_);
            for (uint32_t d = 0u; d < cfg.probe_decode_tokens; ++d) {
                engine::ForwardRequest dec{};
                dec.seq_id           = 1u;
                dec.tokens           = std::span<const int32_t>(&cur, 1u);
                dec.sampling         = samp;
                dec.use_prefix_cache = false;
                auto dr = runner_->decode_step(dec);
                if (!dr.ok()) {
                    m.eval_error = dr.status().to_string();
                    return m;
                }
                cur = dr.value().next_token;
                m.greedy_tokens.push_back(cur);
            }
            const int64_t td1 = now_steady_ns(clock_);
            const double dec_ms = std::max(0.01, static_cast<double>(td1 - td0) / 1e6);
            m.decode_tok_s   = static_cast<double>(cfg.probe_decode_tokens) * 1000.0 / dec_ms;
            m.tok_per_update = 1.0;
            m.p50_ms         = dec_ms / std::max<uint32_t>(1u, cfg.probe_decode_tokens);
            m.p99_ms         = m.p50_ms;
            m.outputs_finite = true;
            m.vram_safe      = true;
            return m;
        };
        res = engine::bench::run_auto_tune(cfg, eval);
    }

    pending_idle_parks_.clear();
    runner_->clear_kv();
    drafter_owner_seq_id_ = 0u;
    if (drafter_) {
        drafter_->reset_state();
    }
    last_activity_ns_ = now_steady_ns(clock_);

    std::lock_guard<std::mutex> lk(state_mu_);
    cached_last_activity_ns_ = last_activity_ns_;
    if (!res.ok()) {
        (void)core::log_diag_warn(
            "server",
            "autotune",
            "Built-in auto-tune failed",
            "error=" + res.status().to_string(),
            "Verify model state and VRAM headroom, then retry POST /api/autotune/run.");
        autotune_status_.state = AsyncTaskState::Failed;
        autotune_status_.error = res.status().to_string();
    } else {
        autotune_status_.state              = AsyncTaskState::Completed;
        autotune_status_.error.clear();
        autotune_status_.report_json        = engine::bench::auto_tune_report_to_json(res.value());
        autotune_status_.saved_profile_path = res.value().saved_profile_path.string();
    }
}

void ServerScheduler::execute_control(ControlOp& op) {
    core::Status st = core::Status::Ok();

    if (op.kind == ControlOp::Kind::UnloadModel) {
        unload_model_on_worker(op.force, /*is_idle_unload=*/false);
    } else if (op.kind == ControlOp::Kind::LoadModel) {
        st = load_model_on_worker(op.load_spec, /*is_auto_reload=*/false);
    } else if (op.kind == ControlOp::Kind::RunBench) {
        run_bench_on_worker(op.bench_cfg);
        refresh_cached_telemetry();
    } else if (op.kind == ControlOp::Kind::RunAutoTune) {
        run_autotune_on_worker(op.autotune_cfg);
        refresh_cached_telemetry();
    } else {
        const auto rc = (runtime_config_ != nullptr) ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};

        if (runner_) {
            if (op.actions.kernel_toggles_changed) {
                runner_->set_kernel_toggles(
                    rc.disable_fusion, rc.dense_f16, rc.wres_fuse, rc.moe_shadow_patch);
            }
            if (op.actions.graphs_toggled) {
                runner_->set_graphs_enabled(!rc.no_graphs);
                if (drafter_) {
                    drafter_->set_graphs_enabled(!rc.no_graphs);
                }
            }
            if (op.actions.reset_graphs) {
                runner_->reset_graphs();
                if (drafter_) {
                    drafter_->reset_graphs();
                }
            }
            if (op.actions.clear_kv) {
                pending_idle_parks_.clear();
                recent_turn_tokens_.clear();
                runner_->clear_kv();
                drafter_owner_seq_id_ = 0u;
                if (drafter_) {
                    drafter_->reset_state();
                }
            } else if (op.actions.clear_prompt_cache) {
                pending_idle_parks_.clear();
                recent_turn_tokens_.clear();
                runner_->clear_prefix_cache();
            }
            if (op.actions.tree_config_changed) {
                engine::TreeConfig tcfg{};
                tcfg.alpha     = rc.tree_alpha;
                tcfg.min_p     = rc.tree_min_p;
                tcfg.max_nodes = std::min<uint32_t>(rc.draft_n_max, engine::DraftTree::kMaxNodes);
                tcfg.pad_to    = engine::DraftTree::kMaxNodes;
                populate_tree_eog_exclusions(tcfg);
                runner_->set_tree_config(tcfg);
                last_applied_tree_n_ = tcfg.max_nodes;
                std::lock_guard<std::mutex> lk(state_mu_);
                active_draft_n_max_ = compute_adaptive_draft_n_max(
                    rc.draft_n_max, 1u, rc.draft_n_max, cfg_.adaptive_draft_curve);
            }
            if (op.actions.loop_count_changed) {
                const uint32_t prev_lc = runner_->spec().loop_config.loop_count;
                st = runner_->set_loop_count(rc.loop_count);
                if (!st.ok()) {
                    if (runtime_config_ != nullptr) {
                        runtime_config_->set_loop_count_silent(prev_lc);
                    }
                } else {
                    pending_idle_parks_.clear();
                    if (cache_manager_ != nullptr) {
                        (void)cache_manager_->initialize(runner_->kv_cache_fingerprint());
                    }
                    sync_cached_model_state();
                }
            }
            if (op.actions.profile_roofline_changed) {
                runner_->set_profile_roofline(rc.profile_roofline);
            }
        }

        if (op.actions.reset_metrics) {
            if (runner_) {
                runner_->reset_roofline_profile();
            }
            const auto tel = runner_ ? runner_->telemetry() : engine::RunnerTelemetry{};
            const auto rf  = runner_ ? runner_->roofline_snapshot() : std::nullopt;
            std::lock_guard<std::mutex> lk(state_mu_);
            cached_tel_                = tel;
            cached_roofline_           = rf;
            requests_total_            = 0u;
            prompt_tokens_total_       = 0u;
            cached_tokens_total_       = 0u;
            generated_tokens_total_    = 0u;
            prompt_ms_total_           = 0.0;
            predicted_ms_total_        = 0.0;
            ephemeral_cache_hints_     = 0u;
            prefill_interleaves_total_ = 0u;
            spec_steps_offset_          = tel.spec_steps;
            spec_accepted_offset_       = tel.spec_accepted_tokens;
            spec_drafted_offset_        = tel.spec_drafted_tokens;
            spec_accepted_draft_offset_ = tel.spec_accepted_draft_tokens;
            batched_decode_offset_      = tel.batched_decode_steps_total;
        } else {
            refresh_cached_telemetry();
        }
    }

    {
        std::lock_guard<std::mutex> dlk(op.done_mu);
        op.status = std::move(st);
        op.done   = true;
    }
    op.done_cv.notify_all();
}

void ServerScheduler::worker_loop() {
#if defined(_WIN32)
    ULONG stack_guarantee = 65536u;
    (void)SetThreadStackGuarantee(&stack_guarantee);
#endif
    auto handle_worker_exception = [&](
        const std::string& ex_what,
        const std::vector<uint32_t>& target_slots,
        const std::shared_ptr<ControlOp>& active_ctrl) {
        if (runner_) {
            runner_->set_grammar_matcher(nullptr);
        }
        (void)core::log_diag_error(
            "server",
            "scheduler",
            "Unhandled exception in scheduler worker loop",
            "active_slots=" + std::to_string(count_active_slots()) + " error=" + ex_what,
            "Affected request(s) were failed cleanly and the scheduler remains running; inspect model/template/parser state.");
        const auto err = core::Status::Error(
            core::ErrorCode::InternalError,
            "scheduler worker exception: " + ex_what);
        if (active_ctrl) {
            std::lock_guard<std::mutex> dlk(active_ctrl->done_mu);
            active_ctrl->status = err;
            active_ctrl->done   = true;
            active_ctrl->done_cv.notify_all();
        }
        if (!target_slots.empty()) {
            for (uint32_t sidx : target_slots) {
                if (slots_[sidx].phase != SlotPhase::Idle) {
                    fail_slot(slots_[sidx], err);
                }
            }
        } else {
            for (auto& s : slots_) {
                if (s.phase != SlotPhase::Idle) {
                    fail_slot(s, err);
                }
            }
        }
    };

    while (true) {
        std::shared_ptr<ControlOp> ctrl;
        std::vector<uint32_t>      executing_slots;
        try {
            bool block_new_admissions = false;
            const bool has_active = (count_active_slots() > 0u);
            const auto rc_pre = (runtime_config_ != nullptr) ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};

            // Evaluate deferred idle conversation KV parking (runs ONLY after idle_park_delay_ms
            // with zero active slots and zero queued requests — eliminating active-turn D2H stalls!)
            if (!has_active && !pending_idle_parks_.empty()) {
                flush_pending_idle_parks(/*force_all=*/false);
            }

            // Evaluate lazy Vision GPU TTL whenever all slots are idle (releases VRAM back to 0 MiB!)
            if (!has_active && vision_encoder_ != nullptr && vision_encoder_->loaded() &&
                vision_encoder_->config().lazy_gpu && vision_encoder_->is_gpu_resident()) {
                (void)vision_encoder_->tick_ttl(clock_);
            }

            // Evaluate Idle Unload TTL whenever model is loaded and all slots are idle
            if (!has_active && runner_ != nullptr && rc_pre.idle_unload_sec > 0u) {
                const int64_t now_ns  = now_steady_ns(clock_);
                const int64_t ttl_ns  = static_cast<int64_t>(rc_pre.idle_unload_sec) * 1'000'000'000LL;
                const int64_t idle_ns = (now_ns > last_activity_ns_) ? (now_ns - last_activity_ns_) : 0LL;
                if (idle_ns >= ttl_ns) {
                    bool has_pending_work = false;
                    {
                        std::lock_guard<std::mutex> lk(queue_mu_);
                        has_pending_work = stop_requested_ || !control_queue_.empty() || !job_queue_.empty();
                    }
                    if (!has_pending_work) {
                        unload_model_on_worker(/*force=*/false, /*is_idle_unload=*/true);
                        continue;
                    }
                }
            }

            {
                std::unique_lock<std::mutex> lk(queue_mu_);
                if (!has_active) {
                    const bool idle_timer_armed = (runner_ != nullptr && rc_pre.idle_unload_sec > 0u);
                    const bool vision_ttl_armed =
                        (vision_encoder_ != nullptr && vision_encoder_->loaded() &&
                         vision_encoder_->config().lazy_gpu && vision_encoder_->is_gpu_resident());
                    const bool idle_park_armed  = !pending_idle_parks_.empty();
                    if (idle_timer_armed || vision_ttl_armed || idle_park_armed) {
                        int64_t wait_ms = 100LL;
                        if (idle_timer_armed) {
                            const int64_t now_ns  = now_steady_ns(clock_);
                            const int64_t ttl_ns  = static_cast<int64_t>(rc_pre.idle_unload_sec) * 1'000'000'000LL;
                            const int64_t rem_ns  = std::max<int64_t>(0LL, ttl_ns - std::max<int64_t>(0LL, now_ns - last_activity_ns_));
                            wait_ms = std::clamp<int64_t>(rem_ns / 1'000'000LL, 10LL, 250LL);
                        }
                        if (vision_ttl_armed) {
                            wait_ms = std::min<int64_t>(wait_ms, 100LL);
                        }
                        if (idle_park_armed) {
                            const int64_t now_ns = now_steady_ns(clock_);
                            const int64_t rem_ns = std::max<int64_t>(0LL, next_idle_park_due_ns() - now_ns);
                            wait_ms = std::min<int64_t>(wait_ms, std::clamp<int64_t>((rem_ns + 999'999LL) / 1'000'000LL, 5LL, 100LL));
                        }
                        queue_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&]() {
                            return stop_requested_ || idle_check_requested_ || !control_queue_.empty() || !job_queue_.empty();
                        });
                    } else {
                        queue_cv_.wait(lk, [&]() {
                            return stop_requested_ || idle_check_requested_ || !control_queue_.empty() || !job_queue_.empty();
                        });
                    }
                    idle_check_requested_ = false;
                }
                if (!control_queue_.empty()) {
                    const auto& front = control_queue_.front();
                    const bool is_lifecycle = (front->kind == ControlOp::Kind::LoadModel) ||
                                              (front->kind == ControlOp::Kind::UnloadModel);
                    const bool is_exclusive = (front->kind == ControlOp::Kind::RunBench) ||
                                              (front->kind == ControlOp::Kind::RunAutoTune);
                    const bool destructive  = is_lifecycle ||
                                              is_exclusive ||
                                              front->actions.clear_kv ||
                                              front->actions.loop_count_changed;
                    if (destructive) {
                        block_new_admissions = true;
                    }
                    if (!has_active || !destructive || (is_lifecycle && front->force)) {
                        ctrl = std::move(control_queue_.front());
                        control_queue_.pop_front();
                    }
                }
                if (stop_requested_ && !ctrl && !has_active && job_queue_.empty()) {
                    lk.unlock();
                    flush_pending_idle_parks(/*force_all=*/true);
                    break;
                }
            }

            if (ctrl) {
                execute_control(*ctrl);
                continue;
            }

            if (stop_requested_) {
                for (auto& s : slots_) {
                    if (s.phase != SlotPhase::Idle) {
                        fail_slot(s, core::Status::Error(core::ErrorCode::InternalError, "server shutting down"));
                    }
                }
                flush_pending_idle_parks(/*force_all=*/true);
                break;
            }

            const auto rc = (runtime_config_ != nullptr) ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};

            // 1. Evaluate Thermal & VRAM SystemHealthGuard
            core::HealthDecision health_dec{};
            health_dec.max_active_slots = cfg_.num_slots;
            health_dec.draft_n_max_cap  = rc.draft_n_max;
            if (health_guard_) {
                health_dec = health_guard_->evaluate(cfg_.num_slots, rc.draft_n_max);
                {
                    std::lock_guard<std::mutex> lk(state_mu_);
                    cached_health_ = health_dec;
                }
                if (health_dec.level != last_logged_throttle_level_) {
                    const std::string_view prev_name = core::throttle_level_name(last_logged_throttle_level_);
                    const std::string_view next_name = core::throttle_level_name(health_dec.level);
                    char ctx_buf[256];
                    std::snprintf(
                        ctx_buf,
                        sizeof(ctx_buf),
                        "transition=%.*s -> %.*s max_temp_c=%.1f vram_pressure_ratio=%.3f max_active_slots=%u draft_n_max_cap=%u",
                        static_cast<int>(prev_name.size()),
                        prev_name.data(),
                        static_cast<int>(next_name.size()),
                        next_name.data(),
                        health_dec.last_reading.max_temp_c,
                        health_dec.last_reading.vram_pressure_ratio,
                        static_cast<unsigned>(health_dec.max_active_slots),
                        static_cast<unsigned>(health_dec.draft_n_max_cap));
                    if (health_dec.level == core::ThrottleLevel::Normal) {
                        (void)core::log_diag_info(
                            "server",
                            "health-guard",
                            "SystemHealthGuard recovered to normal",
                            ctx_buf);
                    } else {
                        (void)core::log_diag_warn(
                            "server",
                            "health-guard",
                            "SystemHealthGuard throttle level changed",
                            ctx_buf,
                            "Check GPU cooling/fan curve or VRAM budget, or override with --thermal-soft-c / --thermal-hard-c / --no-health-guard.");
                    }
                    last_logged_throttle_level_ = health_dec.level;
                }
            }

            // 2. Admit highest-priority eligible queued jobs into idle slots (paused while draining for hot-swap/control)
            if (!block_new_admissions) {
                admit_queued_jobs(rc, health_dec.max_active_slots);
            }

            // 3. Classify active slots into Prefill vs Decode (reaping cancelled slots immediately)
            std::vector<uint32_t> prefill_indices;
            std::vector<uint32_t> decode_indices;
            prefill_indices.reserve(slots_.size());
            decode_indices.reserve(slots_.size());

            for (auto& s : slots_) {
                if (s.phase == SlotPhase::Idle) {
                    continue;
                }
                if (!s.ch || s.ch->cancelled.load(std::memory_order_acquire)) {
                    record_cancelled_slot(s);
                    reset_slot_idle(s);
                    continue;
                }
                if (s.phase == SlotPhase::Prefill) {
                    prefill_indices.push_back(s.slot_id);
                } else {
                    decode_indices.push_back(s.slot_id);
                }
            }

            if (prefill_indices.empty() && decode_indices.empty()) {
                continue;
            }

            // 4. Chunked Prefill + Decode Interleaving (--decode-deadline-ms)
            if (!prefill_indices.empty()) {
                const bool has_decoding      = !decode_indices.empty();
                const uint32_t deadline_ms   = rc.decode_deadline_ms;
                const int64_t  deadline_ns   = static_cast<int64_t>(deadline_ms) * 1'000'000LL;
                const int64_t  now_ns        = now_steady_ns(clock_);
                const bool     deadline_past = has_decoding && (deadline_ms > 0u) &&
                                               (last_decode_tick_ns_ > 0) &&
                                               ((now_ns - last_decode_tick_ns_) >= deadline_ns);

                if (!deadline_past) {
                    std::vector<PrefillCandidateInfo> p_cands;
                    p_cands.reserve(prefill_indices.size());
                    for (uint32_t sidx : prefill_indices) {
                        const auto& s = slots_[sidx];
                        const uint32_t total_len = static_cast<uint32_t>(s.prompt_tokens_vec.size());
                        const uint32_t rem = (total_len > s.prompt_cursor) ? (total_len - s.prompt_cursor) : 0u;
                        p_cands.push_back(PrefillCandidateInfo{rem, s.prefill_deferred_turns, s.t_start_ns});
                    }
                    const size_t chosen_pos = select_next_prefill_slot_index(p_cands);
                    const uint32_t p_slot_id = prefill_indices[chosen_pos];
                    for (size_t i = 0u; i < prefill_indices.size(); ++i) {
                        auto& s = slots_[prefill_indices[i]];
                        if (i == chosen_pos) {
                            s.prefill_deferred_turns = 0u;
                        } else {
                            ++s.prefill_deferred_turns;
                        }
                    }
                    ++prefill_rr_cursor_;
                    const bool use_bounded_slice = has_decoding && (deadline_ms > 0u);
                    const uint32_t eff_slice = use_bounded_slice
                                                   ? compute_interleave_prefill_chunk(
                                                         cfg_.interleave_prefill_chunk,
                                                         deadline_ms,
                                                         ema_interleave_slice_ms_,
                                                         last_interleave_slice_tokens_,
                                                         ema_decode_step_ms_)
                                                   : cfg_.interleave_prefill_chunk;
                    if (use_bounded_slice) {
                        std::lock_guard<std::mutex> lk(state_mu_);
                        ++prefill_interleaves_total_;
                    }
                    executing_slots.assign(1u, p_slot_id);
                    step_prefill_slot(slots_[p_slot_id], use_bounded_slice, eff_slice);
                    executing_slots.clear();
                    last_activity_ns_ = now_steady_ns(clock_);
                }
            }

            // 5. Re-collect decode slots (includes any slot that just finished prefill OR wait: if a slot
            //    just finished prefill and emitted its first token, existing decode slots still need their tick!)
            if (!decode_indices.empty()) {
                std::vector<uint32_t> active_decode;
                active_decode.reserve(decode_indices.size());
                for (uint32_t sidx : decode_indices) {
                    if (slots_[sidx].phase == SlotPhase::Decode) {
                        active_decode.push_back(sidx);
                    }
                }
                const uint32_t eff_n_max = compute_adaptive_draft_n_max(
                    rc.draft_n_max,
                    static_cast<uint32_t>(active_decode.size()),
                    health_dec.draft_n_max_cap,
                    cfg_.adaptive_draft_curve);
                {
                    std::lock_guard<std::mutex> lk(state_mu_);
                    active_draft_n_max_ = eff_n_max;
                }
                if (!active_decode.empty()) {
                    const int64_t t_dec_start_ns = now_steady_ns(clock_);
                    executing_slots = active_decode;
                    step_decode_slots(active_decode, rc, eff_n_max);
                    executing_slots.clear();
                    last_decode_tick_ns_ = now_steady_ns(clock_);
                    last_activity_ns_    = last_decode_tick_ns_;
                    const double dec_ms  = static_cast<double>(last_decode_tick_ns_ - t_dec_start_ns) / 1e6;
                    if (dec_ms >= 0.5) {
                        ema_decode_step_ms_ = (ema_decode_step_ms_ <= 0.0)
                                                  ? dec_ms
                                                  : (0.7 * ema_decode_step_ms_ + 0.3 * dec_ms);
                    }
                    refresh_cached_telemetry();
                }
            } else {
                // Update active_draft_n_max telemetry cleanly even while only prefilling
                const uint32_t n_dec_after = [&]() {
                    uint32_t c = 0u;
                    for (const auto& s : slots_) {
                        if (s.phase == SlotPhase::Decode) ++c;
                    }
                    return c;
                }();
                const uint32_t eff_n_max = compute_adaptive_draft_n_max(
                    rc.draft_n_max,
                    std::max<uint32_t>(1u, n_dec_after),
                    health_dec.draft_n_max_cap,
                    cfg_.adaptive_draft_curve);
                {
                    std::lock_guard<std::mutex> lk(state_mu_);
                    active_draft_n_max_ = eff_n_max;
                }
                if (n_dec_after > 0u) {
                    last_decode_tick_ns_ = now_steady_ns(clock_);
                }
            }

            // 6. Optional thermal/VRAM critical cool-down pacing (interruptible on stop)
            if (health_dec.cooldown_ms > 0u) {
                std::unique_lock<std::mutex> lk(queue_mu_);
                queue_cv_.wait_for(
                    lk,
                    std::chrono::milliseconds(health_dec.cooldown_ms),
                    [&]() { return stop_requested_; });
            }
        } catch (const std::exception& ex) {
            handle_worker_exception(ex.what(), executing_slots, ctrl);
        } catch (...) {
            handle_worker_exception("unknown non-std exception", executing_slots, ctrl);
        }
    }
}

ModelStatusSnapshot ServerScheduler::model_status() const {
    ModelStatusSnapshot out{};
    const auto rc = (runtime_config_ != nullptr) ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};
    out.idle_unload_sec        = rc.idle_unload_sec;
    out.auto_reload_on_request = rc.auto_reload_on_request;

    const int64_t now_ns  = now_steady_ns(clock_);
    const bool    busy    = (active_slot_count_.load(std::memory_order_acquire) > 0u);
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        out.state             = cached_model_state_;
        out.model_loaded      = (cached_model_state_ == ModelState::Loaded);
        out.idle_unloaded     = cached_idle_unloaded_;
        out.model_id          = cached_model_id_;
        out.model_path        = cached_model_path_;
        out.draft_model_path  = cached_draft_model_path_;
        out.mmproj_path       = cached_mmproj_path_;
        out.vision_loaded     = (cached_vision_ref_ != nullptr && cached_vision_ref_->loaded());
        out.loop_adapter_path = cached_loop_adapter_path_;
        out.architecture      = cached_architecture_;
        out.world_size        = cached_world_size_;
        out.loop_config       = cached_loop_config_;
        out.hot_swap_count    = hot_swap_count_;
        out.idle_unload_count = idle_unload_count_;
        out.auto_reload_count = auto_reload_count_;
        if (out.model_loaded && !busy && cached_last_activity_ns_ > 0 && now_ns > cached_last_activity_ns_) {
            out.idle_seconds = static_cast<double>(now_ns - cached_last_activity_ns_) / 1e9;
        }
        if (out.model_loaded) {
            for (const auto& rv : cached_tel_.rank_vram) {
                out.vram_used_bytes += rv.total_vram_used_bytes;
            }
        }
    }
    return out;
}

ServerMetricsSnapshot ServerScheduler::metrics_snapshot() const {
    ServerMetricsSnapshot m{};
    if (runtime_config_ != nullptr) {
        m.decode_deadline_ms = runtime_config_->snapshot().decode_deadline_ms;
    }
    if (api_keys_ != nullptr) {
        m.quota_rejections_total = api_keys_->quota_rejections_total();
    }

    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        m.queued_requests = job_queue_.size();
    }
    std::shared_ptr<engine::vision::MuseVisionEncoder> vis_ref;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        vis_ref                   = cached_vision_ref_;
        m.model_loaded            = (cached_model_state_ == ModelState::Loaded);
        m.model_id                  = cached_model_id_;
        m.architecture              = cached_architecture_;
        m.world_size                = cached_world_size_;
        m.max_ctx                   = cached_max_ctx_;
        m.drafter_name              = cached_drafter_name_;
        m.topology                  = (cached_world_size_ >= 2u)
                                          ? ("TP=" + std::to_string(cached_world_size_))
                                          : std::string("1x GPU");
        m.loop_count_active         = cached_loop_count_active_;
        m.hot_swap_count            = hot_swap_count_;
        m.idle_unload_count         = idle_unload_count_;
        m.auto_reload_count         = auto_reload_count_;
        m.roofline_profile          = cached_roofline_;
        m.requests_total            = requests_total_;
        m.prompt_tokens_total       = prompt_tokens_total_;
        m.cached_tokens_total       = cached_tokens_total_;
        m.generated_tokens_total    = generated_tokens_total_;
        m.prompt_ms_total           = prompt_ms_total_;
        m.predicted_ms_total        = predicted_ms_total_;
        m.ephemeral_cache_hints     = ephemeral_cache_hints_;
        m.prefill_interleaves_total = prefill_interleaves_total_;
        m.active_draft_n_max        = active_draft_n_max_;
        m.slots                     = slot_snapshots_;

        uint32_t act = 0u;
        double   agg_tps = 0.0;
        for (const auto& s : slot_snapshots_) {
            if (s.phase != SlotPhase::Idle) {
                ++act;
                if (s.phase == SlotPhase::Decode) {
                    agg_tps += s.decode_tok_per_s;
                }
            }
        }
        m.active_slots               = act;
        m.aggregate_decode_tok_per_s = agg_tps;

        m.thermal_throttle_level  = cached_health_.level;
        m.thermal_throttle_active = cached_health_.throttled();
        m.max_temp_c              = cached_health_.last_reading.max_temp_c;
        m.temp_available          = cached_health_.last_reading.temp_available;
        m.vram_pressure_ratio     = cached_health_.last_reading.vram_pressure_ratio;
        m.vram_pressure_available = cached_health_.last_reading.vram_available;
        m.os_vram_used_bytes      = cached_health_.last_reading.vram_used_bytes;
        m.os_vram_total_bytes     = cached_health_.last_reading.vram_total_bytes;
        m.vram_baseline_bytes     = health_guard_ ? health_guard_->baseline_vram_bytes() : 0u;

        const auto& tel = cached_tel_;
        m.spec_steps_total = (tel.spec_steps >= spec_steps_offset_)
                                 ? (tel.spec_steps - spec_steps_offset_)
                                 : tel.spec_steps;
        m.spec_accepted_tokens_total = (tel.spec_accepted_tokens >= spec_accepted_offset_)
                                           ? (tel.spec_accepted_tokens - spec_accepted_offset_)
                                           : tel.spec_accepted_tokens;
        m.spec_drafted_tokens_total = (tel.spec_drafted_tokens >= spec_drafted_offset_)
                                          ? (tel.spec_drafted_tokens - spec_drafted_offset_)
                                          : tel.spec_drafted_tokens;
        m.spec_accepted_draft_tokens_total =
            (tel.spec_accepted_draft_tokens >= spec_accepted_draft_offset_)
                ? (tel.spec_accepted_draft_tokens - spec_accepted_draft_offset_)
                : tel.spec_accepted_draft_tokens;
        m.batched_decode_steps_total = (tel.batched_decode_steps_total >= batched_decode_offset_)
                                           ? (tel.batched_decode_steps_total - batched_decode_offset_)
                                           : tel.batched_decode_steps_total;
        m.kv_blocks_used                 = tel.kv_blocks_used;
        m.kv_blocks_total                = tel.kv_blocks_total;
        m.prompt_cache_hits              = tel.prompt_cache_hits;
        m.prompt_cache_entries           = tel.prompt_cache_entries;
        m.prompt_cache_evictions         = tel.prompt_cache_evictions;
        m.elastic_kv_blocks_downquantized = tel.elastic_kv_blocks_downquantized;
        m.elastic_kv_bytes_saved          = tel.elastic_kv_bytes_saved;
        m.elastic_kv_active_far_blocks    = tel.elastic_kv_active_far_blocks;
        m.elastic_kv_pressure_events      = tel.elastic_kv_pressure_events;
        if (m.model_loaded) {
            for (const auto& rv : tel.rank_vram) {
                m.vram_used_bytes  += rv.total_vram_used_bytes;
                m.vram_total_bytes += rv.total_vram_capacity_bytes;
            }
        }
    }
    if (cache_manager_ != nullptr) {
        const auto cs = cache_manager_->stats();
        m.ram_used_bytes                   = cs.ram_used_bytes;
        m.cache_ram_used_bytes             = cs.ram_used_bytes;
        m.cache_ram_budget_bytes           = cs.ram_budget_bytes;
        m.cache_ram_entries                = cs.ram_entries;
        m.cache_ram_hits_total             = cs.ram_hits_total;
        m.cache_ram_evictions_total        = cs.ram_evictions_total;
        m.cache_disk_used_bytes            = cs.disk_used_bytes;
        m.cache_disk_budget_bytes          = cs.disk_budget_bytes;
        m.cache_disk_entries               = cs.disk_entries;
        m.cache_disk_hits_total            = cs.disk_hits_total;
        m.cache_disk_writes_bytes_total          = cs.disk_writes_bytes_total;
        m.cache_disk_pinned_writes_bytes_total   = cs.disk_pinned_writes_bytes_total;
        m.cache_disk_unpinned_writes_bytes_total = cs.disk_unpinned_writes_bytes_total;
        m.cache_disk_evictions_total             = cs.disk_evictions_total;
        m.cache_disk_corrupt_skipped_total       = cs.disk_corrupt_skipped_total;
        m.cache_disk_incompatible_skipped_total  = cs.disk_incompatible_skipped_total;
        m.learned_prefixes_pinned          = cs.learned_prefixes_pinned;
        m.learned_prefixes_prewarmed       = cs.learned_prefixes_prewarmed;
        m.learned_prefix_hits_total        = cs.learned_prefix_hits_total;
    }
    if (vis_ref != nullptr) {
        const auto vt = vis_ref->telemetry();
        m.vision_loaded              = vt.loaded;
        m.vision_encodes_total       = vt.encodes_total;
        m.vision_cache_hits_total    = vt.cache_hits_total;
        m.vision_gpu_resident_bytes  = vt.gpu_resident_bytes;
        m.vision_gpu_leases_total    = vt.gpu_leases_total;
        m.vision_cache_entries       = vt.cache_entries;
        m.vision_cache_used_bytes    = vt.cache_used_bytes;
        m.vision_cache_budget_bytes  = vt.cache_budget_bytes;
    }
    return m;
}

std::string ServerScheduler::model_id() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return cached_model_id_;
}

std::string ServerScheduler::architecture() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return cached_architecture_;
}

uint32_t ServerScheduler::max_ctx() const noexcept {
    std::lock_guard<std::mutex> lk(state_mu_);
    return cached_max_ctx_;
}

uint32_t ServerScheduler::world_size() const noexcept {
    std::lock_guard<std::mutex> lk(state_mu_);
    return cached_world_size_;
}

std::vector<std::string> ServerScheduler::registered_lora_ids() const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return cached_lora_ids_;
}

core::Status ServerScheduler::bind_active_lora(std::span<const engine::hooks::ActiveLoraRef> adapters) {
    if (!lora_hook_) {
        if (adapters.empty()) {
            last_bound_lora_fp_ = 0ull;
            if (runner_) {
                runner_->set_active_lora_fingerprint(0ull);
            }
            return core::Status::Ok();
        }
        return core::Status::Error(
            core::ErrorCode::InvalidArgument,
            "unknown LoRA adapter id '" + adapters.front().adapter_id +
                "' (no --lora adapters are loaded on this server)");
    }
    const uint64_t next_fp = lora_hook_->registry().compute_lora_fingerprint(adapters);
    const bool unchanged =
        (adapters.size() == last_bound_lora_.size()) &&
        std::equal(adapters.begin(), adapters.end(), last_bound_lora_.begin()) &&
        (last_bound_lora_fp_ == next_fp);
    if (unchanged) {
        if (runner_) {
            runner_->set_active_lora_fingerprint(next_fp);
        }
        return core::Status::Ok();
    }
    if (auto st = lora_hook_->set_active_adapters(adapters); !st.ok()) {
        return st;
    }
    last_bound_lora_.assign(adapters.begin(), adapters.end());
    last_bound_lora_fp_ = next_fp;
    if (runner_) {
        runner_->set_active_lora_fingerprint(next_fp);
        runner_->reset_graphs();
    }
    return core::Status::Ok();
}

void ServerScheduler::release_lazy_vision_for_drafter_if_needed() noexcept {
    (void)release_vision_lease_if_drafter_evicted(
        modality_encoder_.get(), modality_lazy_gpu_, drafter_.get());
}

} // namespace valinor::server
