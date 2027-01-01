#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sha256.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kv/kv_snapshot.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace valinor::test_server {

// ---------------------------------------------------------------------------
// Deterministic CPU-Only MockDrafter (Zero HIP Dependencies — Zone 1 / Layer 4)
// ---------------------------------------------------------------------------
class MockDrafter final : public engine::IDrafter {
public:
    explicit MockDrafter(std::vector<int32_t> draft_chain = {})
        : draft_chain_(std::move(draft_chain)) {}

    void set_draft_chain(std::vector<int32_t> chain) {
        std::lock_guard<std::mutex> lk(mu_);
        draft_chain_ = std::move(chain);
    }

    void set_enabled(bool enabled) noexcept {
        enabled_.store(enabled, std::memory_order_release);
    }

    void set_fail_propose(bool fail) noexcept {
        fail_propose_.store(fail, std::memory_order_release);
    }

    [[nodiscard]] std::span<const uint32_t> target_tap_layers() const noexcept override {
        return {};
    }

    void reset_state() noexcept override {
        reset_state_calls.fetch_add(1u, std::memory_order_relaxed);
    }

    [[nodiscard]] core::Status observe_prompt(std::span<const int32_t> prompt_tokens) override {
        observe_prompt_calls.fetch_add(1u, std::memory_order_relaxed);
        last_prompt_len.store(static_cast<uint32_t>(prompt_tokens.size()), std::memory_order_relaxed);
        return core::Status::Ok();
    }

    [[nodiscard]] core::Status propose_tree(
        const engine::runtime::HipStream& /*stream*/,
        int32_t anchor_token,
        const void* /*tapped_hidden_dev*/,
        const engine::TreeConfig& cfg,
        engine::DraftTree& out_tree) override {
        propose_calls.fetch_add(1u, std::memory_order_relaxed);
        if (fail_propose_.load(std::memory_order_acquire)) {
            return core::Status::Error(core::ErrorCode::InternalError, "mock propose fail");
        }
        std::vector<int32_t> chain;
        chain.push_back(anchor_token);
        if (enabled_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(mu_);
            const uint32_t max_add = (cfg.max_nodes > 1u) ? (cfg.max_nodes - 1u) : 0u;
            const size_t   n_add   = std::min<size_t>(draft_chain_.size(), max_add);
            for (size_t i = 0u; i < n_add; ++i) {
                chain.push_back(draft_chain_[i]);
            }
        }
        std::vector<float> probs(chain.size(), 0.9f);
        probs[0] = 1.0f;
        out_tree = engine::DraftTree::make_chain(chain, probs, cfg.pad_to);
        return out_tree.finalize_and_validate();
    }

    [[nodiscard]] core::Status commit_accepted(
        std::span<const int32_t> accepted_tokens,
        std::span<const int32_t> /*accepted_slots*/) override {
        commit_calls.fetch_add(1u, std::memory_order_relaxed);
        committed_tokens_total.fetch_add(accepted_tokens.size(), std::memory_order_relaxed);
        return core::Status::Ok();
    }

    [[nodiscard]] core::Status evict_for_prefill() override {
        evicted_.store(true, std::memory_order_release);
        return core::Status::Ok();
    }

    [[nodiscard]] core::Status restore_after_prefill(
        const engine::runtime::HipStream& /*stream*/,
        engine::runtime::VramArena& /*arena*/) override {
        evicted_.store(false, std::memory_order_release);
        return core::Status::Ok();
    }

    [[nodiscard]] bool     is_evicted() const noexcept override { return evicted_.load(std::memory_order_acquire); }
    [[nodiscard]] uint64_t resident_vram_bytes() const noexcept override { return 0u; }

    void set_graphs_enabled(bool enabled) noexcept override {
        graphs_enabled.store(enabled, std::memory_order_release);
    }

    void reset_graphs() noexcept override {
        reset_graphs_calls.fetch_add(1u, std::memory_order_relaxed);
    }

    std::atomic<uint64_t> reset_state_calls{0u};
    std::atomic<uint64_t> observe_prompt_calls{0u};
    std::atomic<uint64_t> propose_calls{0u};
    std::atomic<uint64_t> commit_calls{0u};
    std::atomic<uint64_t> committed_tokens_total{0u};
    std::atomic<uint64_t> reset_graphs_calls{0u};
    std::atomic<uint32_t> last_prompt_len{0u};
    std::atomic<bool>     graphs_enabled{true};

private:
    mutable std::mutex   mu_;
    std::vector<int32_t> draft_chain_;
    std::atomic<bool>    enabled_{true};
    std::atomic<bool>    fail_propose_{false};
    std::atomic<bool>    evicted_{false};
};

// ---------------------------------------------------------------------------
// Deterministic CPU-Only MockModelRunner (Zero HIP Dependencies — Zone 1 / Layer 4)
//   Implements the complete IModelRunner contract:
//     - prefill, decode_step, verify_tree, verify_tree_with_constraints
//     - XGrammar packed token-bitmask enforcement for real JSON Schema tests
//     - Deterministic logits for CPU logprobs fallback
//     - Multi-turn Radix prefix-cache matching
//     - RooflineProfiler snapshot reporting, loop_count, graph & KV controls
//     - Optional step delay & fault injection for busy/409, disconnect & error tests
// ---------------------------------------------------------------------------
class MockModelRunner final : public engine::IModelRunner {
public:
    explicit MockModelRunner(
        uint32_t vocab_size = 512u,
        uint32_t max_ctx = 2048u,
        int32_t eos_token_id = 269) {
        spec_.architecture = "muse-glimmer";
        spec_.model_name   = "Mock-Muse-CPU";
        spec_.n_layers     = 4u;
        spec_.hidden_size  = 256u;
        spec_.ffn_size     = 512u;
        spec_.n_head_q     = 4u;
        spec_.n_head_kv    = 2u;
        spec_.head_dim     = 64u;
        spec_.rope_dim     = 64u;
        spec_.vocab_size   = vocab_size;
        spec_.max_ctx      = max_ctx;
        spec_.bos_token_id = 268;
        spec_.eos_token_id = eos_token_id;
        roofline_.set_peak_gddr_gbps(640.0);

        engine::runtime::VramTelemetry vt{};
        vt.total_vram_used_bytes     = 64ull * 1024ull * 1024ull;
        vt.total_vram_capacity_bytes = 16384ull * 1024ull * 1024ull;
        rank_vram_.push_back(vt);

        kv_fp_.model_fingerprint    = core::Sha256::hash_hex("Mock-Muse-CPU-v1");
        kv_fp_.architecture         = spec_.architecture;
        kv_fp_.n_layers             = spec_.n_layers;
        kv_fp_.n_head_kv            = spec_.n_head_kv;
        kv_fp_.head_dim             = spec_.head_dim;
        kv_fp_.block_size           = engine::kernels::kKvBlockSize;
        kv_fp_.swa_window           = 0u;
        kv_fp_.kv_k_dtype           = engine::kernels::KvDtype::F16;
        kv_fp_.kv_v_dtype           = engine::kernels::KvDtype::F16;
        kv_fp_.world_size           = 1u;
        kv_fp_.tp_shard_hash        = core::Sha256::hash_hex("mock-tp-1");
        kv_fp_.cache_format_version = engine::kv::kValkvFormatVersion;
    }

    ~MockModelRunner() override {
        if (on_destroy_) {
            on_destroy_();
        }
    }

    void set_model_identity(std::string name, std::string arch = "muse-glimmer") {
        std::lock_guard<std::mutex> lk(mu_);
        spec_.model_name         = std::move(name);
        spec_.architecture       = std::move(arch);
        kv_fp_.model_fingerprint = core::Sha256::hash_hex(spec_.model_name + ":" + spec_.architecture);
        kv_fp_.architecture      = spec_.architecture;
    }

    void set_hidden_size(uint32_t h) {
        std::lock_guard<std::mutex> lk(mu_);
        spec_.hidden_size = h;
    }

    void set_swa_window(uint32_t swa_window) {
        std::lock_guard<std::mutex> lk(mu_);
        kv_fp_.swa_window = swa_window;
    }

    [[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>> exported_prefix_snapshots() const {
        std::lock_guard<std::mutex> lk(mu_);
        return exported_prefix_snapshots_;
    }

    void set_loop_config(engine::LoopConfig lc) {
        std::lock_guard<std::mutex> lk(mu_);
        spec_.loop_config = lc;
        loop_count.store(lc.loop_count, std::memory_order_release);
        kv_fp_.tp_shard_hash = core::Sha256::hash_hex("mock-tp-1-lc-" + std::to_string(lc.loop_count));
    }

    void set_on_destroy(std::function<void()> cb) {
        std::lock_guard<std::mutex> lk(mu_);
        on_destroy_ = std::move(cb);
    }

    void set_scripted_tokens(std::vector<int32_t> tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        scripted_ = std::move(tokens);
    }

    void set_scripted_tokens_for_loop(uint32_t lc, std::vector<int32_t> tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        scripted_by_loop_[lc] = std::move(tokens);
    }

    void set_step_delay_ms(uint32_t ms) noexcept {
        step_delay_ms_.store(ms, std::memory_order_release);
    }

    void set_fail_prefill(bool fail, core::ErrorCode code = core::ErrorCode::InternalError) noexcept {
        fail_prefill_code_.store(static_cast<uint8_t>(code), std::memory_order_release);
        fail_prefill_.store(fail, std::memory_order_release);
    }

    void set_fail_decode(bool fail) noexcept {
        fail_decode_.store(fail, std::memory_order_release);
    }

    void set_fail_decode_batch(bool fail) noexcept {
        fail_decode_batch_.store(fail, std::memory_order_release);
    }

    void set_fail_export_prefix(bool fail, core::ErrorCode code = core::ErrorCode::IoError) noexcept {
        fail_export_prefix_code_.store(static_cast<uint8_t>(code), std::memory_order_release);
        fail_export_prefix_.store(fail, std::memory_order_release);
    }

    void set_suppress_vram_prefix_match(bool suppress) noexcept {
        suppress_vram_prefix_match_.store(suppress, std::memory_order_release);
    }

    void set_overflow_ffn_layer_count(uint32_t n) noexcept {
        overflow_ffn_layer_count_.store(n, std::memory_order_release);
    }

    void set_fail_verify(bool fail) noexcept {
        fail_verify_.store(fail, std::memory_order_release);
    }

    void set_enable_pre_ttft_header_step(bool enable) noexcept {
        enable_header_step_.store(enable, std::memory_order_release);
    }

    void set_enable_fused_prefill_header(bool enable) noexcept {
        enable_fused_prefill_header_.store(enable, std::memory_order_release);
    }

    void set_fail_header_step(bool fail) noexcept {
        fail_header_step_.store(fail, std::memory_order_release);
    }

    void set_fail_loop_count(bool fail) noexcept {
        fail_loop_count_.store(fail, std::memory_order_release);
    }

    void set_fail_logits(bool fail) noexcept {
        fail_logits_.store(fail, std::memory_order_release);
    }

    void set_prefill_hook(std::function<void()> hook) {
        std::lock_guard<std::mutex> lk(mu_);
        on_prefill_hook_ = std::move(hook);
    }

    void set_export_prefix_hook(std::function<void()> hook) {
        std::lock_guard<std::mutex> lk(mu_);
        on_export_prefix_hook_ = std::move(hook);
    }

    void set_kv_block_override(uint32_t used, uint32_t total, uint32_t reclaimable) {
        std::lock_guard<std::mutex> lk(mu_);
        kv_override_active_      = true;
        kv_used_override_        = used;
        kv_total_override_       = total;
        kv_reclaimable_override_ = reclaimable;
    }

    void clear_kv_block_override() {
        std::lock_guard<std::mutex> lk(mu_);
        kv_override_active_ = false;
    }

    [[nodiscard]] core::Status load(const engine::EngineLoadConfig& cfg) override {
        std::lock_guard<std::mutex> lk(mu_);
        spec_.max_ctx = cfg.max_ctx;
        graphs_enabled_.store(cfg.enable_graphs, std::memory_order_release);
        return core::Status::Ok();
    }

    [[nodiscard]] core::Result<engine::StepOutput> prefill(const engine::ForwardRequest& req) override {
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> lk(mu_);
            hook = on_prefill_hook_;
        }
        if (hook) {
            hook();
        }
        if (fail_prefill_.load(std::memory_order_acquire)) {
            const auto ec = static_cast<core::ErrorCode>(fail_prefill_code_.load(std::memory_order_acquire));
            return core::Status::Error(ec, "mock prefill error");
        }

        const auto t_pre_start =
            req.on_prefill_progress ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const uint32_t delay = step_delay_ms_.load(std::memory_order_acquire);
        if (delay > 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        }

        uint32_t matched = 0u;
        uint32_t uncached_new = 0u;
        engine::StepOutput out{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            seq_cursors_[req.seq_id]      = 0u;
            seq_lens_[req.seq_id]         = static_cast<uint32_t>(req.tokens.size());
            seq_tokens_[req.seq_id].assign(req.tokens.begin(), req.tokens.end());
            seq_allow_prefix_[req.seq_id] = req.use_prefix_cache;

            // Compute multi-turn prefix reuse against vram_prefixes_ (at 16-token block granularity)
            if (req.use_prefix_cache) {
                matched = match_vram_prefix_locked(req.tokens);
                if (matched > 0u) {
                    ++prompt_cache_hits_;
                    prefix_reused_total_ += matched;
                }
            }
            uncached_new = static_cast<uint32_t>(req.tokens.size()) - matched;
            if (req.use_prefix_cache && req.tokens.size() >= 16u) {
                const size_t aligned = (req.tokens.size() / 16u) * 16u;
                insert_vram_prefix_locked(req.tokens.subspan(0u, aligned), false);
            }

            last_sampling_cfg_ = req.sampling;
            const int32_t next_tok = pick_next_token_locked(req.seq_id, req.grammar_bitmask, req.sampling.rng_seed, req.sampling.rng_counter);
            build_logits_locked(next_tok, req.grammar_bitmask);

            if (roofline_.is_enabled()) {
                roofline_.record_sample(engine::bench::Phase::Gemm, 0.25, 1024ull * 1024ull);
                roofline_.record_sample(engine::bench::Phase::Attention, 0.10, 256ull * 1024ull);
            }

            prefill_tokens_total_ += req.tokens.size();
            kv_blocks_used_        = static_cast<uint32_t>((req.tokens.size() + 15u) / 16u);
            last_prefilled_tokens.store(uncached_new, std::memory_order_release);
            last_prefix_matched.store(matched, std::memory_order_release);
            last_prefill_capture_taps.store(req.capture_taps, std::memory_order_release);
            uint32_t vis_toks = 0u;
            for (const auto& sp : req.image_embeddings) {
                vis_toks += sp.n_tokens;
            }
            last_image_embedding_spans.store(static_cast<uint32_t>(req.image_embeddings.size()), std::memory_order_release);
            last_image_tokens_total.store(vis_toks, std::memory_order_release);

            out.prefix_matched_tokens = matched;
            out.prefilled_tokens      = uncached_new;
            out.seq_len_after         = static_cast<uint32_t>(req.tokens.size());
            out.next_token            = next_tok;
            out.accepted_count        = 1u;
            out.accepted_tokens[0]    = next_tok;
            if (enable_fused_prefill_header_.load(std::memory_order_acquire) &&
                !req.speculative_header_tokens.empty()) {
                int32_t cur_t = next_tok;
                for (size_t hi = 0u; hi < req.speculative_header_tokens.size() &&
                                     out.accepted_count < engine::runtime::CoherentMailbox::kMaxAcceptedTokens; ++hi) {
                    if (cur_t != req.speculative_header_tokens[hi]) {
                        break;
                    }
                    ++seq_lens_[req.seq_id];
                    out.seq_len_after = seq_lens_[req.seq_id];
                    cur_t = pick_next_token_locked(req.seq_id, req.grammar_bitmask, req.sampling.rng_seed, req.sampling.rng_counter);
                    out.accepted_tokens[out.accepted_count++] = cur_t;
                    out.next_token = cur_t;
                }
            }
            out.step_seq              = ++step_seq_;
        }
        if (req.on_prefill_progress) {
            req.on_prefill_progress(matched, 0u, uncached_new, 0.0);
            const double elapsed_ms = std::max(
                0.01,
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_pre_start).count());
            req.on_prefill_progress(matched, uncached_new, uncached_new, elapsed_ms);
        }
        return out;
    }

    [[nodiscard]] core::Result<engine::PrefillSliceOutput> prefill_slice(
        const engine::PrefillSliceRequest& req) override {
        prefill_slice_calls.fetch_add(1u, std::memory_order_relaxed);
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> lk(mu_);
            hook = on_prefill_hook_;
        }
        if (hook) {
            hook();
        }
        if (fail_prefill_.load(std::memory_order_acquire)) {
            const auto ec = static_cast<core::ErrorCode>(fail_prefill_code_.load(std::memory_order_acquire));
            return core::Status::Error(ec, "mock prefill error");
        }
        const uint32_t delay = step_delay_ms_.load(std::memory_order_acquire);
        if (delay > 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        }

        std::lock_guard<std::mutex> lk(mu_);
        const uint32_t total_len = static_cast<uint32_t>(req.full_prompt_tokens.size());
        uint32_t cur = std::min(req.cursor, total_len);
        uint32_t matched = 0u;
        if (cur == 0u) {
            seq_cursors_[req.seq_id]      = 0u;
            seq_lens_[req.seq_id]         = 0u;
            seq_tokens_[req.seq_id].assign(req.full_prompt_tokens.begin(), req.full_prompt_tokens.end());
            seq_allow_prefix_[req.seq_id] = req.use_prefix_cache;
            if (req.use_prefix_cache) {
                matched = match_vram_prefix_locked(req.full_prompt_tokens);
                if (matched > 0u) {
                    ++prompt_cache_hits_;
                    prefix_reused_total_ += matched;
                    cur = matched;
                    seq_lens_[req.seq_id] = matched;
                }
            }
        }
        const uint32_t rem = (total_len > cur) ? (total_len - cur) : 0u;
        const uint32_t take = (req.max_slice_tokens == 0u || rem <= req.max_slice_tokens)
                                  ? rem
                                  : req.max_slice_tokens;
        const uint32_t new_cur = cur + take;
        seq_lens_[req.seq_id] = new_cur;
        prefill_tokens_total_ += take;

        const bool completed = (new_cur >= total_len);
        if (completed && req.use_prefix_cache && req.full_prompt_tokens.size() >= 16u) {
            const size_t aligned = (req.full_prompt_tokens.size() / 16u) * 16u;
            insert_vram_prefix_locked(req.full_prompt_tokens.subspan(0u, aligned), false);
        }

        engine::PrefillSliceOutput out{};
        out.new_cursor            = new_cur;
        out.prefix_matched_tokens = matched;
        out.prefilled_tokens      = take;
        out.completed             = completed;
        out.seq_len_after         = new_cur;
        if (completed) {
            const int32_t next_tok = pick_next_token_locked(
                req.seq_id, req.grammar_bitmask, req.sampling.rng_seed, req.sampling.rng_counter);
            build_logits_locked(next_tok, req.grammar_bitmask);
            out.next_token = next_tok;
            out.step_seq   = ++step_seq_;
        }
        return out;
    }

    [[nodiscard]] core::Result<engine::StepOutput> decode_step(const engine::ForwardRequest& req) override {
        if (fail_decode_.load(std::memory_order_acquire)) {
            return core::Status::Error(core::ErrorCode::InternalError, "mock decode error");
        }
        const uint32_t delay = step_delay_ms_.load(std::memory_order_acquire);
        if (delay > 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        }

        std::lock_guard<std::mutex> lk(mu_);
        const int32_t next_tok = pick_next_token_locked(req.seq_id, req.grammar_bitmask, req.sampling.rng_seed, req.sampling.rng_counter);
        build_logits_locked(next_tok, req.grammar_bitmask);

        if (roofline_.is_enabled()) {
            roofline_.record_sample(engine::bench::Phase::Gemm, 0.05, 256ull * 1024ull);
            roofline_.record_sample(engine::bench::Phase::Sample, 0.01, 4096ull);
        }

        ++decode_steps_total_;
        const uint32_t new_len = ++seq_lens_[req.seq_id];
        if (!req.tokens.empty()) {
            auto& stoks = seq_tokens_[req.seq_id];
            stoks.insert(stoks.end(), req.tokens.begin(), req.tokens.end());
            if (seq_allow_prefix_[req.seq_id] && stoks.size() >= 16u && (stoks.size() % 16u) == 0u) {
                insert_vram_prefix_locked(std::span<const int32_t>(stoks.data(), stoks.size()), false);
            }
        }
        engine::StepOutput out{};
        out.prefilled_tokens = 1u;
        out.seq_len_after    = new_len;
        out.next_token       = next_tok;
        out.step_seq         = ++step_seq_;
        return out;
    }

    [[nodiscard]] core::Result<engine::BatchDecodeOutput> decode_batch(
        const engine::BatchDecodeRequest& req) override {
        if (fail_decode_.load(std::memory_order_acquire) || fail_decode_batch_.load(std::memory_order_acquire)) {
            return core::Status::Error(core::ErrorCode::InternalError, "mock decode error");
        }
        const uint32_t delay = step_delay_ms_.load(std::memory_order_acquire);
        if (delay > 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        }

        const uint32_t bsz = static_cast<uint32_t>(req.items.size());
        decode_batch_calls.fetch_add(1u, std::memory_order_relaxed);
        uint32_t prev_max = max_batch_seen.load(std::memory_order_relaxed);
        while (bsz > prev_max && !max_batch_seen.compare_exchange_weak(prev_max, bsz)) {}

        std::lock_guard<std::mutex> lk(mu_);
        engine::BatchDecodeOutput out{};
        out.next_tokens.reserve(req.items.size());
        out.seq_lens_after.reserve(req.items.size());
        for (const auto& item : req.items) {
            const int32_t next_tok = pick_next_token_locked(
                item.seq_id, item.grammar_bitmask, item.sampling.rng_seed, item.sampling.rng_counter);
            build_logits_locked(next_tok, item.grammar_bitmask);
            out.next_tokens.push_back(next_tok);
            const uint32_t new_len = ++seq_lens_[item.seq_id];
            out.seq_lens_after.push_back(new_len);
        }
        ++batched_decode_steps_total_;
        decode_steps_total_ += req.items.size();
        out.step_seq = ++step_seq_;
        return out;
    }

    [[nodiscard]] core::Result<engine::StepOutput> verify_tree(
        uint32_t seq_id,
        const engine::DraftTree& tree,
        const engine::SamplingConfig& sampling,
        bool capture_taps = false) override {
        return verify_tree_with_constraints(seq_id, tree, sampling, capture_taps, {}, {});
    }

    [[nodiscard]] core::Result<engine::StepOutput> verify_tree_with_constraints(
        uint32_t seq_id,
        const engine::DraftTree& tree,
        const engine::SamplingConfig& sampling,
        bool /*capture_taps*/,
        std::span<const uint32_t> grammar_bitmask,
        std::span<const int32_t> /*history_tokens*/) override {
        if (fail_verify_.load(std::memory_order_acquire)) {
            return core::Status::Error(core::ErrorCode::InternalError, "mock verify error");
        }

        std::lock_guard<std::mutex> lk(mu_);
        const uint32_t mask_words = (spec_.vocab_size + 31u) / 32u;
        auto node_mask = [&](uint32_t node_idx) -> std::span<const uint32_t> {
            const size_t off = static_cast<size_t>(node_idx) * mask_words;
            if (mask_words > 0u && grammar_bitmask.size() >= off + mask_words) {
                return grammar_bitmask.subspan(off, mask_words);
            }
            return {};
        };

        // Deterministically accept matching spine nodes + 1 bonus token
        engine::StepOutput out{};
        uint32_t accepted = 0u;
        for (uint32_t node = 0u; node < tree.n_nodes && accepted < engine::runtime::CoherentMailbox::kMaxAcceptedTokens; ++node) {
            const int32_t target_tok = pick_next_token_locked(seq_id, node_mask(node), sampling.rng_seed, sampling.rng_counter + node);
            out.accepted_tokens[accepted] = target_tok;
            out.accepted_slots[accepted]  = static_cast<int32_t>(node);
            ++accepted;
            if (node + 1u >= tree.n_nodes || tree.tokens[node + 1u] != target_tok) {
                break;
            }
        }
        const uint32_t proposed = (tree.n_nodes > 1u) ? (tree.n_nodes - 1u) : 0u;
        const uint32_t accepted_draft =
            (accepted > 1u) ? std::min<uint32_t>(accepted - 1u, proposed) : 0u;
        out.accepted_count = accepted;
        out.next_token     = (accepted > 0u) ? out.accepted_tokens[accepted - 1u] : spec_.eos_token_id;
        out.step_seq       = ++step_seq_;
        ++spec_steps_;
        spec_accepted_tokens_       += accepted;
        spec_drafted_tokens_        += proposed;
        spec_accepted_draft_tokens_ += accepted_draft;
        ++decode_steps_total_;

        // Sync committed tokens and register newly completed 16-token blocks in VRAM prefix cache!
        auto& stoks = seq_tokens_[seq_id];
        const size_t prev_blocks = stoks.size() / 16u;
        for (uint32_t i = 0u; i < accepted; ++i) {
            const int32_t slot = out.accepted_slots[i];
            if (slot >= 0 && static_cast<uint32_t>(slot) < tree.n_nodes) {
                stoks.push_back(tree.tokens[static_cast<size_t>(slot)]);
            }
        }
        seq_lens_[seq_id] = static_cast<uint32_t>(stoks.size());
        out.seq_len_after = seq_lens_[seq_id];
        const bool allow_pc = (seq_allow_prefix_.find(seq_id) == seq_allow_prefix_.end())
                                  ? true
                                  : seq_allow_prefix_[seq_id];
        if (allow_pc && (stoks.size() / 16u) > prev_blocks) {
            const size_t aligned = (stoks.size() / 16u) * 16u;
            insert_vram_prefix_locked(std::span<const int32_t>(stoks.data(), aligned), false);
        }
        return out;
    }

    [[nodiscard]] bool can_run_pre_ttft_header_step(uint32_t seq_id) const noexcept override {
        if (!enable_header_step_.load(std::memory_order_acquire)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        return header_step_done_seqs_.find(seq_id) == header_step_done_seqs_.end();
    }

    [[nodiscard]] core::Result<engine::StepOutput> speculative_header_step(
        uint32_t seq_id,
        const engine::DraftTree& header_tree,
        const engine::SamplingConfig& sampling,
        std::span<const int32_t> history_tokens) override {
        header_step_calls.fetch_add(1u, std::memory_order_relaxed);
        if (fail_header_step_.load(std::memory_order_acquire)) {
            return core::Status::Error(core::ErrorCode::InternalError, "mock header step error");
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            header_step_done_seqs_[seq_id] = true;
        }
        return verify_tree_with_constraints(seq_id, header_tree, sampling, false, {}, history_tokens);
    }

    [[nodiscard]] core::Result<std::vector<float>> get_last_logits_f32() const override {
        if (fail_logits_.load(std::memory_order_acquire)) {
            return core::Status::Error(core::ErrorCode::InternalError, "mock logits fail");
        }
        std::lock_guard<std::mutex> lk(mu_);
        return last_logits_;
    }

    void reset_graphs() noexcept override {
        reset_graphs_calls.fetch_add(1u, std::memory_order_relaxed);
    }

    void clear_kv() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        vram_prefixes_.clear();
        seq_cursors_.clear();
        seq_lens_.clear();
        seq_tokens_.clear();
        prompt_cache_entries_ = 0u;
        kv_blocks_used_       = 0u;
        clear_kv_calls.fetch_add(1u, std::memory_order_relaxed);
    }

    void clear_prefix_cache() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        vram_prefixes_.clear();
        prompt_cache_entries_ = 0u;
        clear_prefix_calls.fetch_add(1u, std::memory_order_relaxed);
    }

    void free_seq(uint32_t seq_id) noexcept override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            seq_cursors_.erase(seq_id);
            seq_lens_.erase(seq_id);
            seq_tokens_.erase(seq_id);
        }
        free_seq_calls.fetch_add(1u, std::memory_order_relaxed);
    }

    void set_active_lora_fingerprint(uint64_t fingerprint) noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        kv_fp_.lora_fingerprint = fingerprint;
    }

    [[nodiscard]] uint64_t active_lora_fingerprint() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return kv_fp_.lora_fingerprint;
    }

    [[nodiscard]] engine::kv::KvCacheFingerprint kv_cache_fingerprint() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return kv_fp_;
    }

    [[nodiscard]] uint32_t match_vram_prefix_tokens(std::span<const int32_t> tokens) const override {
        if (suppress_vram_prefix_match_.load(std::memory_order_acquire)) {
            return 0u;
        }
        std::lock_guard<std::mutex> lk(mu_);
        return match_vram_prefix_locked(tokens);
    }

    [[nodiscard]] core::Result<engine::kv::KvPrefixSnapshot> export_prefix_kv(
        uint32_t seq_id,
        std::span<const int32_t> tokens) override {
        return export_prefix_kv_with_swa_floor(seq_id, tokens, 0u);
    }

    [[nodiscard]] core::Result<engine::kv::KvPrefixSnapshot> export_prefix_kv_with_swa_floor(
        uint32_t /*seq_id*/,
        std::span<const int32_t> tokens,
        uint32_t min_swa_prefix_tokens) override {
        if (fail_export_prefix_.load(std::memory_order_acquire)) {
            export_prefix_failed_calls.fetch_add(1u, std::memory_order_relaxed);
            const auto ec = static_cast<core::ErrorCode>(
                fail_export_prefix_code_.load(std::memory_order_acquire));
            return core::Status::Error(ec, "mock export_prefix_kv failure");
        }
        const size_t aligned = (tokens.size() / 16u) * 16u;
        if (aligned == 0u) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "mock export: shorter than 16 tokens");
        }
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> lk(mu_);
            hook = on_export_prefix_hook_;
        }
        if (hook) {
            hook();
        }
        std::lock_guard<std::mutex> lk(mu_);
        export_prefix_calls.fetch_add(1u, std::memory_order_relaxed);
        engine::kv::KvPrefixSnapshot snap{};
        snap.fingerprint           = kv_fp_;
        snap.tokens.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(aligned));
        snap.num_full_blocks       = static_cast<uint32_t>(aligned / 16u);
        if (kv_fp_.swa_window > 0u) {
            uint32_t first_tok =
                (aligned > kv_fp_.swa_window) ? static_cast<uint32_t>(aligned - kv_fp_.swa_window) : 0u;
            if (min_swa_prefix_tokens > 0u && min_swa_prefix_tokens < aligned) {
                const uint32_t min_aligned = (min_swa_prefix_tokens / 16u) * 16u;
                const uint32_t prompt_first_tok =
                    (min_aligned > kv_fp_.swa_window) ? (min_aligned - kv_fp_.swa_window) : 0u;
                first_tok = std::min(first_tok, prompt_first_tok);
            }
            snap.swa_start_logical_blk = first_tok / 16u;
            snap.num_swa_blocks        = snap.num_full_blocks - snap.swa_start_logical_blk;
        } else {
            snap.num_swa_blocks        = 0u;
            snap.swa_start_logical_blk = 0u;
        }
        exported_prefix_snapshots_.emplace_back(
            static_cast<uint32_t>(aligned), snap.swa_start_logical_blk);
        // Deterministic 64 bytes per KV block derived from token IDs
        std::vector<uint8_t> blob(static_cast<size_t>(snap.num_full_blocks) * 64u, 0u);
        for (size_t i = 0u; i < snap.tokens.size(); ++i) {
            const uint32_t t = static_cast<uint32_t>(snap.tokens[i]);
            blob[i * 4u + 0u] = static_cast<uint8_t>(t & 0xFFu);
            blob[i * 4u + 1u] = static_cast<uint8_t>((t >> 8u) & 0xFFu);
            blob[i * 4u + 2u] = static_cast<uint8_t>((t >> 16u) & 0xFFu);
            blob[i * 4u + 3u] = static_cast<uint8_t>((t >> 24u) & 0xFFu);
        }
        snap.rank_payloads.push_back(std::move(blob));
        return snap;
    }

    [[nodiscard]] core::Status import_prefix_kv(
        const engine::kv::KvPrefixSnapshot& snap,
        bool pin_in_radix = false) override {
        if (auto st = snap.validate(); !st.ok()) {
            return st;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (snap.fingerprint != kv_fp_) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "mock import: fingerprint mismatch");
        }
        insert_vram_prefix_locked(snap.tokens, pin_in_radix);
        import_prefix_calls.fetch_add(1u, std::memory_order_relaxed);
        return core::Status::Ok();
    }

    [[nodiscard]] core::Status pin_vram_prefix(std::span<const int32_t> tokens) override {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t aligned = (tokens.size() / 16u) * 16u;
        if (aligned == 0u) {
            return core::Status::Ok();
        }
        insert_vram_prefix_locked(tokens.subspan(0u, aligned), true);
        pin_vram_calls.fetch_add(1u, std::memory_order_relaxed);
        return core::Status::Ok();
    }

    [[nodiscard]] core::Status unpin_vram_prefix(std::span<const int32_t> tokens) override {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t aligned = (tokens.size() / 16u) * 16u;
        for (auto& entry : vram_prefixes_) {
            if (entry.lora_fp == kv_fp_.lora_fingerprint &&
                entry.tokens.size() == aligned &&
                std::equal(entry.tokens.begin(), entry.tokens.end(), tokens.begin())) {
                entry.pinned = false;
            }
        }
        return core::Status::Ok();
    }

    void set_graphs_enabled(bool enabled) noexcept override {
        graphs_enabled_.store(enabled, std::memory_order_release);
    }

    [[nodiscard]] core::Status set_loop_count(uint32_t lc) override {
        if (lc == 0u || fail_loop_count_.load(std::memory_order_acquire)) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid loop_count");
        }
        std::lock_guard<std::mutex> lk(mu_);
        const uint32_t max_lc = spec_.loop_config.effective_max_loop_count();
        if (lc > max_lc) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "loop_count exceeds max_loop_count");
        }
        spec_.loop_config.loop_count = lc;
        kv_fp_.tp_shard_hash = core::Sha256::hash_hex("mock-tp-1-lc-" + std::to_string(lc));
        loop_count.store(lc, std::memory_order_release);
        return core::Status::Ok();
    }

    void set_drafter(engine::IDrafter* d) noexcept override {
        drafter_attached.store(d != nullptr, std::memory_order_release);
    }

    void set_tree_config(const engine::TreeConfig& cfg) noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        last_tree_cfg_ = cfg;
        tree_config_updates.fetch_add(1u, std::memory_order_relaxed);
    }

    void set_kernel_toggles(
        bool disable_fusion,
        bool dense_f16,
        bool wres_fuse,
        bool moe_shadow_patch) noexcept override {
        last_disable_fusion.store(disable_fusion, std::memory_order_release);
        last_dense_f16.store(dense_f16, std::memory_order_release);
        last_wres_fuse.store(wres_fuse, std::memory_order_release);
        last_moe_shadow_patch.store(moe_shadow_patch, std::memory_order_release);
        kernel_toggles_calls.fetch_add(1u, std::memory_order_relaxed);
    }

    [[nodiscard]] engine::SamplingConfig last_sampling_cfg() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_sampling_cfg_;
    }

    void set_profile_roofline(bool enabled) override {
        roofline_.set_enabled(enabled);
    }

    void reset_roofline_profile() noexcept override {
        roofline_.reset();
    }

    [[nodiscard]] std::optional<engine::bench::RooflineSnapshot> roofline_snapshot() const override {
        const auto s = roofline_.snapshot();
        if (s.enabled || s.total_ms > 0.0) {
            return s;
        }
        return std::nullopt;
    }

    [[nodiscard]] const engine::ModelSpec& spec() const noexcept override { return spec_; }

    [[nodiscard]] engine::RunnerTelemetry telemetry() const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        engine::RunnerTelemetry t{};
        t.prefill_tokens_total       = prefill_tokens_total_;
        t.decode_steps_total         = decode_steps_total_;
        t.batched_decode_steps_total = batched_decode_steps_total_;
        t.prefix_reused_tokens_total = prefix_reused_total_;
        t.spec_steps                 = spec_steps_;
        t.spec_accepted_tokens       = spec_accepted_tokens_;
        t.spec_drafted_tokens        = spec_drafted_tokens_;
        t.spec_accepted_draft_tokens = spec_accepted_draft_tokens_;
        if (kv_override_active_) {
            t.kv_blocks_used        = kv_used_override_;
            t.kv_blocks_total       = kv_total_override_;
            t.kv_blocks_reclaimable = kv_reclaimable_override_;
        } else {
            t.kv_blocks_used        = kv_blocks_used_;
            t.kv_blocks_total       = 128u;
            t.kv_blocks_reclaimable = (128u > kv_blocks_used_) ? (128u - kv_blocks_used_) : 0u;
        }
        t.prompt_cache_entries       = prompt_cache_entries_;
        t.prompt_cache_hits          = prompt_cache_hits_;
        t.overflow_ffn_layer_count   = overflow_ffn_layer_count_.load(std::memory_order_acquire);
        t.rank_vram                  = rank_vram_;
        return t;
    }

    [[nodiscard]] uint32_t world_size() const noexcept override { return 1u; }
    [[nodiscard]] bool     graphs_enabled() const noexcept { return graphs_enabled_.load(std::memory_order_acquire); }

    std::atomic<uint64_t> reset_graphs_calls{0u};
    std::atomic<uint64_t> clear_kv_calls{0u};
    std::atomic<uint64_t> clear_prefix_calls{0u};
    std::atomic<uint64_t> free_seq_calls{0u};
    std::atomic<uint64_t> prefill_slice_calls{0u};
    std::atomic<uint64_t> decode_batch_calls{0u};
    std::atomic<uint32_t> max_batch_seen{0u};
    std::atomic<uint32_t> loop_count{1u};
    std::atomic<bool>     drafter_attached{false};
    std::atomic<uint64_t> tree_config_updates{0u};
    std::atomic<uint64_t> export_prefix_calls{0u};
    std::atomic<uint64_t> export_prefix_failed_calls{0u};
    std::atomic<uint64_t> import_prefix_calls{0u};
    std::atomic<uint64_t> pin_vram_calls{0u};
    std::atomic<uint32_t> last_prefilled_tokens{0u};
    std::atomic<uint32_t> last_prefix_matched{0u};
    std::atomic<bool>     last_prefill_capture_taps{false};
    std::atomic<uint32_t> last_image_embedding_spans{0u};
    std::atomic<uint32_t> last_image_tokens_total{0u};
    std::atomic<uint64_t> header_step_calls{0u};
    std::atomic<uint64_t> kernel_toggles_calls{0u};
    std::atomic<bool>     last_disable_fusion{false};
    std::atomic<bool>     last_dense_f16{false};
    [[nodiscard]] core::Status flush_deferred_drafter_work(
        uint32_t seq_id,
        bool /*force_sync*/ = false) override {
        flush_deferred_drafter_calls.fetch_add(1u, std::memory_order_relaxed);
        last_flushed_drafter_seq.store(seq_id, std::memory_order_relaxed);
        return core::Status::Ok();
    }

    std::atomic<uint64_t> flush_deferred_drafter_calls{0u};
    std::atomic<uint32_t> last_flushed_drafter_seq{0u};
    std::atomic<bool>     last_wres_fuse{true};
    std::atomic<bool>     last_moe_shadow_patch{false};

private:
    struct MockVramPrefix {
        uint64_t             lora_fp = 0ull;
        std::vector<int32_t> tokens;
        bool                 pinned  = false;
    };

    uint32_t match_vram_prefix_locked(std::span<const int32_t> tokens) const noexcept {
        if (tokens.size() <= 16u || vram_prefixes_.empty()) {
            return 0u;
        }
        uint32_t best = 0u;
        for (const auto& entry : vram_prefixes_) {
            if (entry.lora_fp != kv_fp_.lora_fingerprint) {
                continue;
            }
            const auto& cached = entry.tokens;
            const size_t lim = std::min(cached.size(), tokens.size());
            size_t i = 0u;
            while (i < lim && cached[i] == tokens[i]) {
                ++i;
            }
            uint32_t m = static_cast<uint32_t>((i / 16u) * 16u);
            if (m == tokens.size() && m >= 16u) {
                m -= 16u;
            }
            if (m > best) {
                best = m;
            }
        }
        return best;
    }

    void insert_vram_prefix_locked(std::span<const int32_t> aligned_tokens, bool pinned) {
        if (aligned_tokens.size() < 16u) {
            return;
        }
        for (auto& entry : vram_prefixes_) {
            if (entry.lora_fp == kv_fp_.lora_fingerprint &&
                entry.tokens.size() == aligned_tokens.size() &&
                std::equal(entry.tokens.begin(), entry.tokens.end(), aligned_tokens.begin())) {
                entry.pinned = entry.pinned || pinned;
                return;
            }
        }
        vram_prefixes_.push_back(MockVramPrefix{
            kv_fp_.lora_fingerprint,
            std::vector<int32_t>(aligned_tokens.begin(), aligned_tokens.end()),
            pinned});
        prompt_cache_entries_ = static_cast<uint64_t>(vram_prefixes_.size());
    }
    static bool bitmask_allows(std::span<const uint32_t> mask, int32_t tok_id) noexcept {
        if (mask.empty()) {
            return true;
        }
        if (tok_id < 0) {
            return false;
        }
        const size_t word = static_cast<size_t>(tok_id) >> 5u;
        const uint32_t bit = static_cast<uint32_t>(tok_id) & 31u;
        if (word >= mask.size()) {
            return false;
        }
        return ((mask[word] >> bit) & 1u) != 0u;
    }

    int32_t pick_next_token_locked(
        uint32_t seq_id,
        std::span<const uint32_t> mask,
        uint64_t seed,
        uint64_t counter) {
        size_t& cur = seq_cursors_[seq_id];
        const uint32_t cur_lc = loop_count.load(std::memory_order_acquire);
        const auto& active_script = [&]() -> const std::vector<int32_t>& {
            auto it = scripted_by_loop_.find(cur_lc);
            return (it != scripted_by_loop_.end()) ? it->second : scripted_;
        }();
        if (cur < active_script.size()) {
            const int32_t cand = active_script[cur++];
            if (bitmask_allows(mask, cand)) {
                return cand;
            }
        }
        if (!mask.empty()) {
            // Deterministic scan preferring valid JSON / ASCII printable tokens allowed by XGrammar bitmask
            std::vector<int32_t> allowed;
            allowed.reserve(64u);
            for (uint32_t tid = 0u; tid < spec_.vocab_size; ++tid) {
                if (bitmask_allows(mask, static_cast<int32_t>(tid))) {
                    allowed.push_back(static_cast<int32_t>(tid));
                }
            }
            if (!allowed.empty()) {
                // Prefer EOS when grammar allows termination so JSON finishes promptly
                for (int32_t tid : allowed) {
                    if (tid == spec_.eos_token_id) {
                        return tid;
                    }
                }
                const uint64_t mix = (seed * 6364136223846793005ULL + counter * 1442695040888963407ULL + 1u);
                return allowed[static_cast<size_t>(mix % allowed.size())];
            }
        }
        return spec_.eos_token_id;
    }

    void build_logits_locked(int32_t chosen_tok, std::span<const uint32_t> mask) {
        last_logits_.assign(spec_.vocab_size, -6.0f);
        if (chosen_tok >= 0 && static_cast<uint32_t>(chosen_tok) < spec_.vocab_size) {
            last_logits_[static_cast<size_t>(chosen_tok)] = 8.0f;
            if (static_cast<uint32_t>(chosen_tok + 1) < spec_.vocab_size &&
                bitmask_allows(mask, chosen_tok + 1)) {
                last_logits_[static_cast<size_t>(chosen_tok + 1)] = 3.0f;
            }
            if (chosen_tok > 0 && bitmask_allows(mask, chosen_tok - 1)) {
                last_logits_[static_cast<size_t>(chosen_tok - 1)] = 2.0f;
            }
        }
    }

    engine::ModelSpec                     spec_{};
    mutable std::mutex                    mu_;
    std::vector<int32_t>                  scripted_;
    std::unordered_map<uint32_t, std::vector<int32_t>> scripted_by_loop_;
    std::function<void()>                 on_destroy_;
    std::unordered_map<uint32_t, size_t>               seq_cursors_;
    std::unordered_map<uint32_t, uint32_t>             seq_lens_;
    std::unordered_map<uint32_t, std::vector<int32_t>> seq_tokens_;
    std::unordered_map<uint32_t, bool>                 seq_allow_prefix_;
    std::vector<MockVramPrefix>                        vram_prefixes_;
    std::vector<std::pair<uint32_t, uint32_t>>         exported_prefix_snapshots_;
    engine::kv::KvCacheFingerprint                     kv_fp_{};
    std::vector<float>                    last_logits_;
    std::vector<engine::runtime::VramTelemetry> rank_vram_;
    engine::TreeConfig                    last_tree_cfg_{};
    engine::SamplingConfig                last_sampling_cfg_{};
    engine::bench::RooflineProfiler       roofline_;
    uint64_t                              prefill_tokens_total_       = 0u;
    uint64_t                              decode_steps_total_         = 0u;
    uint64_t                              batched_decode_steps_total_ = 0u;
    uint64_t                              prefix_reused_total_        = 0u;
    uint64_t                              spec_steps_                 = 0u;
    uint64_t                              spec_accepted_tokens_       = 0u;
    uint64_t                              spec_drafted_tokens_        = 0u;
    uint64_t                              spec_accepted_draft_tokens_ = 0u;
    uint32_t                              kv_blocks_used_             = 0u;
    bool                                  kv_override_active_         = false;
    uint32_t                              kv_used_override_           = 0u;
    uint32_t                              kv_total_override_          = 128u;
    uint32_t                              kv_reclaimable_override_    = 128u;
    uint64_t                              prompt_cache_entries_ = 0u;
    uint64_t                              prompt_cache_hits_    = 0u;
    uint64_t                              step_seq_             = 0u;
    std::function<void()>                 on_prefill_hook_;
    std::function<void()>                 on_export_prefix_hook_;

    std::atomic<bool>                     graphs_enabled_{true};
    std::atomic<uint32_t>                 step_delay_ms_{0u};
    std::atomic<bool>                     fail_prefill_{false};
    std::atomic<uint8_t>                  fail_prefill_code_{static_cast<uint8_t>(core::ErrorCode::InternalError)};
    std::atomic<bool>                     fail_decode_{false};
    std::atomic<bool>                     fail_decode_batch_{false};
    std::atomic<bool>                     fail_export_prefix_{false};
    std::atomic<uint8_t>                  fail_export_prefix_code_{static_cast<uint8_t>(core::ErrorCode::IoError)};
    std::atomic<bool>                     suppress_vram_prefix_match_{false};
    std::atomic<uint32_t>                 overflow_ffn_layer_count_{0u};
    std::atomic<bool>                     fail_verify_{false};
    std::atomic<bool>                     fail_loop_count_{false};
    std::atomic<bool>                     fail_logits_{false};
    std::atomic<bool>                     enable_header_step_{false};
    std::atomic<bool>                     enable_fused_prefill_header_{false};
    std::atomic<bool>                     fail_header_step_{false};
    std::unordered_map<uint32_t, bool>    header_step_done_seqs_;
};

// Shared CPU byte-level BPE tokenizer builder (256 byte tokens + common merges + Muse ATEM specials)
inline engine::vocab::Tokenizer make_cpu_server_tokenizer() {
    using namespace engine::vocab;
    TokenizerSpec spec{};
    spec.model         = TokenizerModel::ByteBpe;
    spec.pre_tokenizer = PreTokenizerKind::Inkling2;

    for (int b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        spec.tokens.push_back(gpt2_bytes_to_unicode(std::string_view(&ch, 1u)));
        spec.token_types.push_back(static_cast<int32_t>(TokenType::Normal));
    }

    auto add_merged = [&](const std::string& a, const std::string& b) {
        spec.tokens.push_back(a + b);
        spec.token_types.push_back(static_cast<int32_t>(TokenType::Normal));
        spec.merges.push_back(a + " " + b);
    };
    const std::string g_sp = gpt2_bytes_to_unicode(" ");
    add_merged("h", "e");
    add_merged("l", "l");
    add_merged("he", "ll");
    add_merged("hell", "o");
    add_merged(g_sp, "w");
    add_merged(g_sp + "w", "o");
    add_merged(g_sp + "wo", "r");
    add_merged(g_sp + "wor", "l");
    add_merged(g_sp + "worl", "d");
    add_merged("'", "s");
    add_merged("1", "2");
    add_merged("12", "3");

    auto add_ctrl = [&](const std::string& s) -> int32_t {
        const int32_t id = static_cast<int32_t>(spec.tokens.size());
        spec.tokens.push_back(s);
        spec.token_types.push_back(static_cast<int32_t>(TokenType::Control));
        return id;
    };
    spec.bos_token_id     = add_ctrl("<|begin_of_text|>"); // 268
    spec.eos_token_id     = add_ctrl("<|end_of_text|>");   // 269
    spec.eom_token_id     = add_ctrl("<|eom|>");           // 270
    spec.eot_token_id     = add_ctrl("<|eot|>");           // 271
    (void)add_ctrl("<|start|>");                           // 272
    (void)add_ctrl("<|message|>");                         // 273
    spec.padding_token_id = add_ctrl("<|pad|>");           // 274
    spec.add_bos_token    = true;

    auto res = Tokenizer::from_spec(std::move(spec));
    return std::move(res.value());
}

} // namespace valinor::test_server
