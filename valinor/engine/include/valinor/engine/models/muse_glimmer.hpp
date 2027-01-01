#pragma once

#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/blocks/attention_block.hpp"
#include "valinor/engine/blocks/dense_ffn_block.hpp"
#include "valinor/engine/blocks/lm_head_block.hpp"
#include "valinor/engine/blocks/norm_block.hpp"
#include "valinor/engine/kv/elastic_kv.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/kv/radix_prefix_tree.hpp"
#include "valinor/engine/loop_adapter.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/spec/grammar_sampler.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace valinor::engine::models {

// ---------------------------------------------------------------------------
// MuseGlimmerRunner — Static Clean-Room Runner for Muse-Glimmer-1.5 (ADR-0004, ADR-0008)
//   - Streamed load-time repacking into per-rank VramArena::StaticWeights (zero peak VRAM bloat)
//   - Arbitrary N-GPU TP sharding with calibrated asymmetric splits + KV-head replication
//   - Paged Split-Scale KV (Full + SWA recycling) + Radix Prefix Tree reuse
//   - Static StepParams HIP Graph capture for T=1 decode & T=16 verify + --no-graphs parity
//   - Zero mid-loop hipMalloc/hipFree (HotLoopGuard enforced)
//   - Day-1 LoopConfig, ILoRAHook, KvBackingMode, and drafter tap hooks
// ---------------------------------------------------------------------------
class MuseGlimmerRunner : public IModelRunner {
public:
    MuseGlimmerRunner() = default;
    ~MuseGlimmerRunner() override;

protected:
    enum class DenseArchFlavor : uint8_t {
        MuseGlimmer   = 0,
        StandardDense = 1,
    };

    explicit MuseGlimmerRunner(DenseArchFlavor flavor) noexcept : flavor_(flavor) {}

public:

    MuseGlimmerRunner(const MuseGlimmerRunner&) = delete;
    MuseGlimmerRunner& operator=(const MuseGlimmerRunner&) = delete;

    [[nodiscard]] core::Status load(const EngineLoadConfig& cfg) override;

    [[nodiscard]] core::Result<StepOutput> prefill(const ForwardRequest& req) override;

    [[nodiscard]] core::Result<PrefillSliceOutput> prefill_slice(const PrefillSliceRequest& req) override;

    [[nodiscard]] core::Result<StepOutput> decode_step(const ForwardRequest& req) override;

    [[nodiscard]] core::Result<BatchDecodeOutput> decode_batch(const BatchDecodeRequest& req) override;

    [[nodiscard]] core::Result<StepOutput> verify_tree(
        uint32_t seq_id,
        const DraftTree& tree,
        const SamplingConfig& sampling,
        bool capture_taps = false) override;

    [[nodiscard]] core::Result<StepOutput> verify_tree_with_constraints(
        uint32_t seq_id,
        const DraftTree& tree,
        const SamplingConfig& sampling,
        bool capture_taps,
        std::span<const uint32_t> grammar_bitmask,
        std::span<const int32_t> history_tokens) override;

    [[nodiscard]] core::Result<std::vector<float>> get_last_logits_f32() const override;

    // On-demand full-vocab logit gather for per-slot CpuFallbackSampler (DRY/XTC/logit_bias/logprobs).
    [[nodiscard]] core::Result<std::vector<float>> fetch_current_logits_f32(uint32_t T_lm = 1u) override {
        if (auto st = gather_full_logits_from_ranks(T_lm); !st.ok()) {
            return st;
        }
        return last_logits_f32_;
    }

    [[nodiscard]] bool is_gpu_runner() const noexcept override { return true; }

    void reset_graphs() noexcept override;
    void clear_kv() noexcept override;
    void clear_prefix_cache() noexcept override;
    void free_seq(uint32_t seq_id) noexcept override;
    void set_graphs_enabled(bool enabled) noexcept override;
    void set_kernel_toggles(
        bool disable_fusion,
        bool dense_f16,
        bool wres_fuse,
        bool moe_shadow_patch) noexcept override;
    [[nodiscard]] core::Status set_loop_count(uint32_t loop_count) override;

    // Block-level KV snapshot export/import for --cache-ram, --cache-disk & prompt learning (WP 1B.4).
    void set_active_lora_fingerprint(uint64_t fingerprint) noexcept override {
        active_lora_fingerprint_         = fingerprint;
        kv_fingerprint_.lora_fingerprint = fingerprint;
        prefix_tree_.set_active_namespace(fingerprint);
    }
    [[nodiscard]] uint64_t active_lora_fingerprint() const noexcept override { return active_lora_fingerprint_; }
    [[nodiscard]] kv::KvCacheFingerprint kv_cache_fingerprint() const override { return kv_fingerprint_; }
    [[nodiscard]] uint32_t match_vram_prefix_tokens(std::span<const int32_t> tokens) const override;
    [[nodiscard]] core::Result<kv::KvPrefixSnapshot> export_prefix_kv(
        uint32_t seq_id,
        std::span<const int32_t> tokens) override;
    [[nodiscard]] core::Result<kv::KvPrefixSnapshot> export_prefix_kv_with_swa_floor(
        uint32_t seq_id,
        std::span<const int32_t> tokens,
        uint32_t min_swa_prefix_tokens) override;
    [[nodiscard]] core::Status import_prefix_kv(
        const kv::KvPrefixSnapshot& snap,
        bool pin_in_radix = false) override;
    [[nodiscard]] core::Status pin_vram_prefix(std::span<const int32_t> tokens) override;
    [[nodiscard]] core::Status unpin_vram_prefix(std::span<const int32_t> tokens) override;

    [[nodiscard]] const ModelSpec& spec() const noexcept override { return spec_; }
    [[nodiscard]] const LoopAdapter& loop_adapter() const noexcept { return loop_adapter_; }
    [[nodiscard]] LoraTpShardPlan build_lora_tp_shard_plan() const override;
    [[nodiscard]] RunnerTelemetry  telemetry() const noexcept override;
    [[nodiscard]] uint32_t         max_batch_tokens() const noexcept override { return max_batch_tokens_; }
    [[nodiscard]] uint32_t         world_size() const noexcept override {
        return std::max<uint32_t>(1u, static_cast<uint32_t>(ranks_.size()));
    }

    // Live Roofline Profiler & Auto-Tune live controls (WP 1.9 — zero overhead when disabled)
    void set_profile_roofline(bool enabled) override;
    [[nodiscard]] bool                           profile_roofline_enabled() const noexcept override { return roofline_profiler_.is_enabled(); }
    [[nodiscard]] bench::RooflineProfiler&       roofline_profiler() noexcept { return roofline_profiler_; }
    [[nodiscard]] const bench::RooflineProfiler& roofline_profiler() const noexcept { return roofline_profiler_; }
    [[nodiscard]] bench::RooflineProfiler*       roofline_profiler_ptr() noexcept override { return &roofline_profiler_; }
    void reset_roofline_profile() noexcept override { roofline_profiler_.reset(); }
    void set_dma_timing_enabled(bool enabled) noexcept override { dma_timing_enabled_ = enabled; }
    [[nodiscard]] bool dma_timing_enabled() const noexcept override { return dma_timing_enabled_; }
    void reset_dma_timing() noexcept override;
    void flush_dma_timing(bool wait_all = false) noexcept override;
    [[nodiscard]] std::optional<bench::RooflineSnapshot> roofline_snapshot() const override {
        const auto snap = roofline_profiler_.snapshot();
        if (snap.enabled || snap.total_ms > 0.0) {
            return snap;
        }
        return std::nullopt;
    }

    void set_gemm_split_k_override(uint32_t split_k) noexcept override;
    [[nodiscard]] uint32_t gemm_split_k_override() const noexcept override { return gemm_split_k_override_; }
    void set_tp_q8_prefill_threshold(uint32_t threshold) noexcept override { tp_q8_prefill_threshold_ = threshold; }
    [[nodiscard]] uint32_t tp_q8_prefill_threshold() const noexcept override { return tp_q8_prefill_threshold_; }
    [[nodiscard]] uint64_t total_active_weight_bytes() const noexcept override { return total_active_weight_bytes_; }
    [[nodiscard]] uint64_t layer_weight_bytes() const noexcept override { return layer_weight_bytes_; }
    [[nodiscard]] uint64_t layer_param_count() const noexcept override { return layer_param_count_; }
    [[nodiscard]] bool     all_fp8_w_scales_finite() const noexcept override { return all_fp8_w_scales_finite_; }
    [[nodiscard]] kernels::KvDtype kv_k_dtype() const noexcept override { return load_cfg_.kv_k_dtype; }
    [[nodiscard]] kernels::KvDtype kv_v_dtype() const noexcept override { return load_cfg_.kv_v_dtype; }
    [[nodiscard]] double   peak_gddr_bandwidth_gbps() const noexcept override { return roofline_profiler_.peak_gddr_gbps(); }
    void set_peak_gddr_bandwidth_gbps(double gbps) noexcept override { roofline_profiler_.set_peak_gddr_gbps(gbps); }
    [[nodiscard]] uint32_t max_parallel_slots() const noexcept override { return max_parallel_slots_; }
    [[nodiscard]] const EngineLoadConfig& load_config() const noexcept { return load_cfg_; }

    // Speculative decoding, XGrammar & DynamicPool integration (WP 1.7)
    void set_drafter(IDrafter* drafter) noexcept override {
        drafter_ = drafter;
        clear_pending_taps();
    }
    void set_grammar_matcher(spec::GrammarMatcher* grammar) noexcept override { grammar_matcher_ = grammar; }
    void set_tree_config(const TreeConfig& cfg) noexcept override { tree_cfg_ = cfg; }

    [[nodiscard]] IDrafter*             drafter() const noexcept override { return drafter_; }
    [[nodiscard]] spec::GrammarMatcher* grammar_matcher() const noexcept override { return grammar_matcher_; }
    [[nodiscard]] const TreeConfig&     tree_config() const noexcept override { return tree_cfg_; }
    [[nodiscard]] uint32_t              pending_prefill_tap_tokens() const noexcept { return pending_prefill_tap_tokens_; }
    [[nodiscard]] uint32_t              pending_header_tap_count() const noexcept { return pending_header_tap_count_; }
    [[nodiscard]] bool                  pending_drafter_restore() const noexcept { return pending_drafter_restore_; }
    [[nodiscard]] bool                  has_pending_prefill_taps(uint32_t seq_id) const noexcept {
        return pending_prefill_tap_tokens_ > 0u && pending_prefill_tap_seq_id_ == seq_id;
    }
    [[nodiscard]] bool                  has_pending_header_taps(uint32_t seq_id) const noexcept {
        return pending_header_tap_count_ > 0u && pending_header_tap_seq_id_ == seq_id;
    }
    [[nodiscard]] bool                  has_deferred_drafter_work(uint32_t seq_id) const noexcept {
        return has_pending_prefill_taps(seq_id) || pending_drafter_restore_;
    }
    [[nodiscard]] bool                  can_run_pre_ttft_header_step(uint32_t seq_id) const noexcept override {
        return has_deferred_drafter_work(seq_id) && !has_pending_header_taps(seq_id);
    }

    [[nodiscard]] const void* tap_buffer_dev(uint32_t rank, uint32_t tap_index) const noexcept;
    [[nodiscard]] std::vector<const void*> tap_buffers_dev(uint32_t rank) const override;
    [[nodiscard]] std::vector<const void*> header_tap_buffers_dev(uint32_t rank) const override;
    [[nodiscard]] runtime::TpWorld&        tp_world() noexcept { return tp_world_; }
    [[nodiscard]] const runtime::TpWorld&  tp_world() const noexcept { return tp_world_; }
    [[nodiscard]] runtime::TpWorld*        tp_world_ptr() noexcept override { return &tp_world_; }
    [[nodiscard]] uint32_t num_tap_layers() const noexcept { return static_cast<uint32_t>(tap_layer_to_slot_.size()); }
    [[nodiscard]] const kernels::WeightTensor& shared_lm_head(uint32_t rank) const noexcept;
    [[nodiscard]] kernels::WeightTensor        shared_lm_head_tensor(uint32_t rank) const noexcept override {
        return shared_lm_head(rank);
    }
    [[nodiscard]] uint32_t                     shared_lm_head_vocab_offset(uint32_t rank) const noexcept override {
        return ranks_.at(rank).lm_head.config().vocab_offset;
    }
    [[nodiscard]] int                          rank_device_id(uint32_t rank) const noexcept override {
        return ranks_.at(rank).device_id;
    }
    [[nodiscard]] const kernels::WeightTensor& shared_token_embd(uint32_t rank) const noexcept;
    [[nodiscard]] kernels::WeightTensor        shared_token_embd_tensor(uint32_t rank) const noexcept override {
        return shared_token_embd(rank);
    }
    [[nodiscard]] runtime::VramArena&          rank_arena(uint32_t rank) { return ranks_.at(rank).arena; }
    [[nodiscard]] runtime::VramArena*          rank_arena_ptr(uint32_t rank) noexcept override {
        return (rank < ranks_.size()) ? &ranks_[rank].arena : nullptr;
    }
    [[nodiscard]] const runtime::HipStream&    rank_stream(uint32_t rank) const { return tp_world_.stream(rank); }
    [[nodiscard]] const runtime::HipStream*    rank_stream_ptr(uint32_t rank) const noexcept override {
        return (rank < ranks_.size()) ? &tp_world_.stream(rank) : nullptr;
    }
    [[nodiscard]] uint64_t                     dense_staging_vram_bytes(uint32_t rank = 0u) const noexcept {
        return (rank < ranks_.size() && ranks_[rank].staging_lease_.active())
                   ? ranks_[rank].staging_lease_.size_bytes()
                   : 0u;
    }
    void                                       release_dense_staging_leases() noexcept override {
        for (auto& rs : ranks_) {
            release_staging_lease(rs);
        }
    }
    [[nodiscard]] uint64_t                     host_embed_pinned_bytes() const noexcept {
        return host_embd_pinned_.valid() ? host_embd_pinned_.size_bytes() : 0u;
    }
    [[nodiscard]] uint64_t                     host_ffn_pinned_bytes(uint32_t rank = 0u) const noexcept {
        return (rank < ranks_.size() && ranks_[rank].host_ffn_pinned_.valid())
                   ? ranks_[rank].host_ffn_pinned_.size_bytes()
                   : 0u;
    }
    [[nodiscard]] void*                        decode_staging_slab_dev(uint32_t rank = 0u) const noexcept override {
        return (rank < ranks_.size()) ? ranks_[rank].prefill_slab_dev_ : nullptr;
    }
    [[nodiscard]] uint64_t                     decode_staging_slab_bytes(uint32_t rank = 0u) const noexcept override {
        return (rank < ranks_.size()) ? ranks_[rank].prefill_slab_bytes_ : 0u;
    }
    [[nodiscard]] bool                         compact_dense_scratch_active() const noexcept {
        return !ranks_.empty() && ranks_[0].compact_dense_scratch;
    }
    [[nodiscard]] bool                         staging_uses_prefill_slab(uint32_t rank = 0u) const noexcept {
        return (rank < ranks_.size()) && ranks_[rank].staging_uses_prefill_slab_;
    }
    [[nodiscard]] uint64_t                     prefill_tap_pinned_bytes(uint32_t rank = 0u) const noexcept override {
        return (rank < ranks_.size() && ranks_[rank].prefill_tap_pinned_.valid())
                   ? ranks_[rank].prefill_tap_pinned_.size_bytes()
                   : 0u;
    }

    [[nodiscard]] core::Status flush_deferred_drafter_work(
        uint32_t seq_id,
        bool force_sync = false) override;

    // Executes one complete speculative step inside HotLoopGuard:
    //   propose_tree -> optional XGrammar tree mask -> verify_tree(T=16 static HIP Graph) ->
    //   skip/invoke k_kv_compact_tail -> ingest_taps -> commit_accepted.
    [[nodiscard]] core::Result<StepOutput> speculative_step(
        uint32_t seq_id,
        int32_t anchor_token,
        const SamplingConfig& sampling,
        std::span<const int32_t> history_tokens = {}) override;

    // Lightweight zero-drafter pre-TTFT speculative verification for hidden parser headers:
    // verifies `header_tree` in ONE compact target pass while keeping deferred prefill taps
    // (`tap_bufs_f16`) and drafter restoration untouched until the first visible token streams!
    [[nodiscard]] core::Result<StepOutput> speculative_header_step(
        uint32_t seq_id,
        const DraftTree& header_tree,
        const SamplingConfig& sampling,
        std::span<const int32_t> history_tokens = {}) override;

    struct GenerateOptions {
        uint32_t                     seq_id           = 0u;
        std::span<const int32_t>     prompt_tokens;
        uint32_t                     max_tokens       = 16u;
        spec::ExtendedSamplingConfig sampling{};
        bool                         use_prefix_cache = true;
        bool                         stop_on_eos      = false;
        std::function<bool(int32_t)> is_stop_token;
        std::function<bool(int32_t, const spec::CpuSampleResult*)> on_token;
    };

    struct GenerateResult {
        std::vector<int32_t>               tokens;
        std::vector<spec::CpuSampleResult> cpu_sample_details;
        uint32_t                           prefix_matched_tokens = 0u;
        uint32_t                           prefilled_tokens      = 0u;
        bool                               stopped_on_grammar    = false;
        bool                               stopped_on_eos        = false;
        bool                               stopped_by_callback   = false;
        bool                               used_cpu_fallback     = false;
    };

    // High-level end-to-end generation supporting standard GPU decode, speculative decoding
    // (DFlash2 / Suffix / Composite), XGrammar GPU bitmask, --spec-prefill-evict, and
    // automatic CpuFallbackSampler routing (DRY/XTC/logit_bias/logprobs).
    [[nodiscard]] core::Result<GenerateResult> generate(const GenerateOptions& opts);

    [[nodiscard]] core::Result<SimpleGenerateResult> generate_simple(const SimpleGenerateOptions& opts) override {
        GenerateOptions gopts{};
        gopts.seq_id           = opts.seq_id;
        gopts.prompt_tokens    = opts.prompt_tokens;
        gopts.max_tokens       = opts.max_tokens;
        gopts.sampling.base    = opts.sampling;
        gopts.use_prefix_cache = opts.use_prefix_cache;
        gopts.stop_on_eos      = opts.stop_on_eos;
        if (opts.on_token) {
            gopts.on_token = [&](int32_t tok, const spec::CpuSampleResult*) { return opts.on_token(tok); };
        }
        auto gr = generate(gopts);
        if (!gr.ok()) {
            return gr.status();
        }
        SimpleGenerateResult out{};
        out.tokens                = std::move(gr.value().tokens);
        out.prefix_matched_tokens = gr.value().prefix_matched_tokens;
        out.prefilled_tokens      = gr.value().prefilled_tokens;
        out.stopped_on_grammar    = gr.value().stopped_on_grammar;
        out.stopped_on_eos        = gr.value().stopped_on_eos;
        out.stopped_by_callback   = gr.value().stopped_by_callback;
        return out;
    }

private:
    struct LayerStep {
        uint32_t layer_idx = 0;
        uint32_t iter      = 0;
        uint32_t kv_slot   = 0;
    };

    struct RankLayerState {
        blocks::NormBlock      pre_attn_norm{};
        blocks::AttentionBlock attn{};
        blocks::NormBlock      post_attn_to_ffn{};
        blocks::DenseFfnBlock  ffn{};
        const float*           post_ffw_norm_w = nullptr;
    };

    struct RankLoopIterWeights {
        bool         present          = false;
        bool         has_input_mix    = false;
        float        input_mix_scalar = 0.0f;
        const float* input_mix_vec    = nullptr;
        bool         has_scale        = false;
        float        scale_scalar     = 1.0f;
        const float* scale_vec        = nullptr;
        const float* norm_weight      = nullptr;
        uint32_t     low_rank         = 0u;
        const float* down_weight      = nullptr;
        const float* up_weight        = nullptr;
    };

    struct OverflowFfnMeta {
        uint32_t                layer_idx    = 0u;
        uint64_t                host_offset  = 0u; // Byte offset into host_ffn_pinned_
        uint64_t                total_bytes  = 0u; // Contiguous aligned size of (W_gate + W_up + W_down)
        uint64_t                gate_rel_off = 0u;
        uint64_t                up_rel_off   = 0u;
        uint64_t                down_rel_off = 0u;
        blocks::DenseFfnWeights mapped_weights{};  // Direct GPU-mapped PCIe zero-copy view
    };

    struct RankState {
        uint32_t                                rank            = 0;
        int                                     device_id       = 0;
        runtime::RankKvHeadAssignment           kv_assign{};
        runtime::ShardRange                     ffn_shard{};
        runtime::ShardRange                     vocab_shard{};
        runtime::VramArena                      arena{};
        kv::KvPoolBuffers                       kv_pools{};
        runtime::StepParamsBuffer               step_params{};
        runtime::BatchStepParamsBuffer          batch_step_params{};
        runtime::GraphCache                     graph_cache{};

        // Repacked model weights inside VramArena::StaticWeights
        kernels::WeightTensor                   W_embd{};
        const float*                            output_norm_w   = nullptr;
        const float*                            rope_freqs_f32  = nullptr;
        std::vector<RankLayerState>             layers;
        std::vector<RankLoopIterWeights>        loop_iters;
        blocks::LmHeadBlock                     lm_head{};

        // Fixed-address ActivationScratch buffers (bound once into static HIP Graphs!)
        float*                                  residual_f32    = nullptr; // [max_batch, H]
        float*                                  loop_entry_f32  = nullptr; // Optional [max_batch, H] when loop input mixing active
        void*                                   h_norm_f16      = nullptr; // [max_batch, H]
        void*                                   q_f16           = nullptr; // [max_batch, q_dim_local]
        void*                                   k_f16           = nullptr; // [max_batch, kv_dim_local]
        void*                                   v_f16           = nullptr; // [max_batch, kv_dim_local]
        void*                                   gate_f16        = nullptr; // [max_batch, q_dim_local]
        void*                                   attn_out_f16    = nullptr; // [max_batch, q_dim_local]
        float*                                  sublayer_f32        = nullptr; // [max_batch, H] (W_o partial, or shared)
        float*                                  sublayer_ffn_f32    = nullptr; // [max_batch, H] (W_down partial for race-free TP=2 P2P)
        void*                                   local_q8_slab_dev   = nullptr; // [max_batch * H] symmetric Q8 local slab (TP=2 prefill)
        float*                                  peer_inbox_attn_f32 = nullptr; // [max_batch, H] (posted BAR1 write inbox for peer W_o)
        float*                                  peer_inbox_ffn_f32  = nullptr; // [max_batch, H] (posted BAR1 write inbox for peer W_down)
        void*                                   ffn_hidden_f16  = nullptr; // [max_batch, ffn_local]
        float*                                  logits_f32      = nullptr; // [max_lm_t, vocab_local]
        void*                                   gemm_scratch    = nullptr;
        size_t                                  gemm_scratch_b  = 0;
        size_t                                  attn_dead_slab_b = 0; // Contiguous p_q..p_ao bytes (dead during FFN)
        size_t                                  ffn_dead_slab_b  = 0; // p_ffn bytes (dead during Attention)
        void*                                   fa2_scratch     = nullptr;
        size_t                                  fa2_scratch_b   = 0;
        void*                                   vtopk_scratch   = nullptr;
        size_t                                  vtopk_scratch_b = 0;

        // Drafter tap buffers [max_decode_t or max_lm_t, H] FP16 per configured tap layer
        std::vector<void*>                      tap_bufs_f16;
        // Secondary pre-TTFT header tap buffers [max_lm_t, H] FP16 (rank 0 only, ~1 MiB total)
        std::vector<void*>                      header_tap_bufs_f16;
        // Tight-VRAM compact scratch (WP 1C.4): prefill_slab disjoint from decode buffers + pinned prefill taps
        bool                                    compact_dense_scratch = false;
        void*                                   prefill_slab_dev_     = nullptr;
        uint64_t                                prefill_slab_bytes_   = 0u;
        runtime::DensePrefillSlabLayout         prefill_slab_layout_{};
        runtime::HipPinnedBuffer                prefill_tap_pinned_{};
        std::vector<void*>                      prefill_tap_bufs_f16;

        // Per-step dynamic metadata buffers (fixed static device ptrs + pinned staging)
        int32_t*                                active_tokens_dev  = nullptr; // [max_batch]
        int32_t*                                positions_dev      = nullptr; // [max_batch]
        int32_t*                                tree_parent_dev    = nullptr; // [16]
        uint32_t*                               tree_mask_dev      = nullptr; // [16]
        float*                                  draft_probs_dev    = nullptr; // [16]
        uint32_t*                               grammar_mask_dev   = nullptr; // [max_lm_t * ceil(vocab/32)]
        int32_t*                                history_tokens_dev = nullptr; // [max_ctx]
        int32_t*                                compact_slots_dev  = nullptr; // [16] dedicated async compact slots
        kernels::KvCompactLayerDesc*            compact_layers_dev = nullptr; // [n_layers] static layer descriptors for 1-launch compaction
        runtime::BatchSlotSampleMeta*           batch_sample_meta_dev = nullptr; // [kMaxParallelSlots] per-slot sampling metadata
        runtime::HipPinnedBuffer                meta_pinned{};
        runtime::HipPinnedBuffer                compact_slots_pinned{};       // Dedicated 64B pinned staging (zero sync!)
        runtime::HipPinnedBuffer                kv_xfer_pinned_{};            // Pre-allocated KV snapshot D2H/H2D staging (0 mid-loop hipMalloc!)

        // Coherent mapped VTopK local rows [16] for zero-copy rank-0 merge
        runtime::HipPinnedBuffer                vtopk_local_pinned{};
        runtime::HipEvent                       vtopk_ready_event{};
        runtime::HipEvent                       tp_attn_ready_event{};
        runtime::HipEvent                       tp_ffn_ready_event{};
        runtime::HipEvent                       meta_upload_done_event{};
        bool                                    meta_upload_pending   = false;
        // Pre-allocated Elastic KV staging (allocated ONLY when elastic_kv.enabled == true; 0 B when disabled!)
        kv::ElasticBlockPair*                   elastic_pairs_dev      = nullptr;
        uint32_t                                elastic_pairs_capacity = 0u;
        runtime::HipPinnedBuffer                elastic_pairs_pinned{};
        runtime::HipEvent                       elastic_upload_done_event{};
        bool                                    elastic_upload_pending = false;
        runtime::HipDeviceBuffer                peer_inbox_attn_buf{};     // Uncached VRAM for BAR1 P2P coherency
        runtime::HipDeviceBuffer                peer_inbox_ffn_buf{};      // Uncached VRAM for BAR1 P2P coherency
        runtime::HipDeviceBuffer                peer_signal_buf{};         // Uncached VRAM for BAR1 P2P barrier
        uint64_t*                               peer_signal_dev       = nullptr; // Alias into peer_signal_buf (offset 0)
        uint32_t*                               push_done_counter_dev = nullptr; // Alias into peer_signal_buf (offset 64)

        // DENSE_HOST_STREAM overflow FFN pinned storage & async ping-pong H2D staging (WP 1B.2)
        // Declared after `arena` so `staging_lease_` always releases before `arena` destructs!
        std::vector<uint8_t>                    layer_is_overflow_ffn;
        std::vector<int32_t>                    layer_to_overflow_idx;
        std::vector<OverflowFfnMeta>            overflow_ffn_meta;
        uint64_t                                max_overflow_ffn_layer_bytes = 0u;
        runtime::HipPinnedBuffer                host_ffn_pinned_{};
        runtime::HipStream                      dma_stream_{};
        std::array<runtime::HipEvent, 2>        dma_done_events_{};
        std::array<runtime::HipEvent, 2>        compute_done_events_{};
        std::array<bool, 2>                     staging_slot_busy_{false, false};
        struct DmaTimingSlot {
            std::atomic<int64_t> start_ns{0};
            std::atomic<int64_t> end_ns{0};
            uint64_t             bytes  = 0u;
            bool                 is_fc  = false;
            bool                 active = false;
        };
        static constexpr size_t                 kMaxDmaTimingSlots  = 64u;
        static constexpr uint32_t               kMaxDenseSyncSlots  = 16u;
        struct alignas(64) DenseStreamSync {
            alignas(64) uint64_t comp_done[kMaxDenseSyncSlots]{};
            alignas(64) uint64_t dma_done_host[kMaxDenseSyncSlots]{};
            alignas(64) uint64_t seq_copy_src[kMaxDenseSyncSlots]{};
            alignas(64) uint64_t target_seq = 0u;
        };
        std::unique_ptr<DmaTimingSlot[]>        dma_timing_slots_{};
        size_t                                  dma_timing_cursor_   = 0u;
        runtime::HipPinnedBuffer                dense_sync_pinned_{};
        runtime::HipDeviceBuffer                dma_done_dev_buf_{};
        uint64_t*                               dma_done_dev_        = nullptr;
        uint64_t                                dense_sync_seq_      = 0u;
        uint64_t                                prefetched_dense_seq_ = 0u;
        uint64_t                                fc_staged_dense_seq_  = 0u;
        uint32_t                                fc_staged_dense_slot_ = 0u;
        runtime::DynamicLease                   staging_lease_{};
        uint32_t                                staging_slots_               = 0u; // 0 = direct mapped, 1 = 1-slot, 2 = 2-slot ping-pong
        uint64_t                                staging_slot_stride_         = 0u;
        void*                                   staging_base_cached_         = nullptr;
        bool                                    prefetched_first_ov_         = false;
        bool                                    staging_uses_prefill_slab_   = false;
        bool                                    fc_staged_in_slot0_          = false;
        void*                                   fc_staged_ptr_               = nullptr;

        [[nodiscard]] void* staging_slot_ptr(uint32_t slot) const noexcept {
            if (staging_uses_prefill_slab_) {
                return (slot == 0u) ? prefill_slab_dev_ : nullptr;
            }
            if (!staging_lease_.active() || slot >= staging_slots_) {
                return nullptr;
            }
            return static_cast<uint8_t*>(staging_lease_.data()) +
                   static_cast<uint64_t>(slot) * staging_slot_stride_;
        }
    };

    struct ActiveScratchView {
        float* residual_f32    = nullptr;
        float* loop_entry_f32  = nullptr;
        void*  h_norm_f16      = nullptr;
        void*  q_f16           = nullptr;
        void*  k_f16           = nullptr;
        void*  v_f16           = nullptr;
        void*  gate_f16        = nullptr;
        void*  attn_out_f16    = nullptr;
        float* sublayer_f32    = nullptr;
        void*  ffn_hidden_f16  = nullptr;
        void*  attn_gs         = nullptr;
        size_t attn_gs_b       = 0u;
        void*  ffn_swiglu_gs   = nullptr;
        size_t ffn_swiglu_gs_b = 0u;
        void*  ffn_down_gs     = nullptr;
        size_t ffn_down_gs_b   = 0u;
        bool   use_prefill_taps = false;
    };

    [[nodiscard]] ActiveScratchView active_scratch_view(
        const RankState& rs,
        uint32_t T,
        const runtime::DensePrefillSlabLayout* layout_override = nullptr) const noexcept;

    struct SeqTokenHistory {
        std::vector<int32_t> tokens;
        bool                 allow_prefix_cache = true;
    };

    [[nodiscard]] core::Status execute_forward_batch(
        uint32_t seq_id,
        std::span<const int32_t> tokens,
        std::span<const int32_t> write_slots,
        std::span<const int32_t> full_bt,
        std::span<const int32_t> swa_bt,
        uint32_t start_pos,
        uint32_t n_kv_total,
        const SamplingConfig& sampling,
        bool use_static_graph,
        bool run_lm_head,
        bool is_tree_verify,
        const DraftTree* tree_opt,
        bool capture_taps,
        std::span<const uint32_t> grammar_bitmask,
        std::span<const int32_t> history_tokens,
        StepOutput& out_step,
        bool use_header_tap_bufs = false);

    [[nodiscard]] core::Status record_single_gpu_forward(
        RankState& rs,
        uint32_t T,
        uint32_t T_lm,
        uint32_t pos_base,
        uint32_t n_kv,
        bool use_step_params,
        bool run_lm_head,
        bool is_tree_verify,
        uint32_t n_tree_nodes,
        bool capture_taps,
        const SamplingConfig& sampling,
        uint32_t history_len,
        bool has_grammar_mask,
        uint32_t grammar_stride_words,
        uint64_t step_seq,
        bool use_header_tap_bufs = false);

    [[nodiscard]] core::Status execute_single_gpu_staged_forward(
        RankState& rs,
        uint32_t T,
        uint32_t T_lm,
        uint32_t pos_base,
        uint32_t n_kv,
        bool allow_static_graph,
        bool run_lm_head,
        bool is_tree_verify,
        uint32_t n_tree_nodes,
        bool capture_taps,
        const SamplingConfig& sampling,
        uint32_t history_len,
        bool has_grammar_mask,
        uint32_t grammar_stride_words,
        uint32_t graph_aux,
        uint64_t step_seq,
        bool use_header_tap_bufs = false);

    [[nodiscard]] core::Status execute_single_gpu_tail_staged_prefill(
        RankState& rs,
        const runtime::PrefillSlabTailStagePlan& plan,
        uint32_t T,
        uint32_t T_lm,
        uint32_t pos_base,
        uint32_t n_kv,
        bool run_lm_head,
        bool is_tree_verify,
        uint32_t n_tree_nodes,
        bool capture_taps,
        const SamplingConfig& sampling,
        uint32_t history_len,
        bool has_grammar_mask,
        uint32_t grammar_stride_words,
        uint64_t step_seq,
        bool use_header_tap_bufs = false);

    [[nodiscard]] bool         use_async_staging_for_decode() const noexcept;
    void                       ensure_staging_lease(RankState& rs, bool for_decode = false) noexcept;
    void                       release_staging_lease(RankState& rs) noexcept;
    [[nodiscard]] core::Status enqueue_overflow_ffn_h2d(
        RankState& rs,
        const OverflowFfnMeta& meta,
        uint32_t slot,
        uint64_t dense_signal_seq = 0u,
        uint32_t dense_signal_idx = 0u,
        bool wait_compute_event = true,
        bool record_done_event = true);
    [[nodiscard]] core::Status pre_prefetch_overflow_ffn_for_decode(RankState& rs);
    static void                dma_timing_start_cb(void* user_data) noexcept;
    static void                dma_timing_end_cb(void* user_data) noexcept;

    [[nodiscard]] core::Status gather_full_logits_from_ranks(uint32_t T_lm);
    [[nodiscard]] core::Status maybe_run_elastic_kv_downquant();
    [[nodiscard]] core::Result<kv::SlotAllocationResult> allocate_slots_with_pin_reclaim(
        uint32_t seq_id,
        uint32_t n_tokens);
    [[nodiscard]] core::Status apply_kv_cow_copies(std::span<const kv::BlockCopyOp> copies);
    void                       rebuild_schedule();
    void                       rebuild_kv_fingerprint();
    void                       recompute_active_weight_bytes() noexcept;
    [[nodiscard]] bool         needs_loop_conditioning_before_step(size_t s) const noexcept;
    [[nodiscard]] core::Status emit_loop_conditioning_before_step(
        RankState& rs,
        const runtime::HipStream& stream,
        size_t s,
        uint32_t T,
        const ActiveScratchView* sv_opt = nullptr);
    [[nodiscard]] core::Status record_single_gpu_batch_decode(
        RankState& rs,
        uint32_t B,
        uint32_t max_n_kv_hint);

    [[nodiscard]] core::Status inject_image_embeddings_after_lookup(
        RankState& rs,
        const runtime::HipStream& stream,
        uint32_t T,
        float* residual_override = nullptr);
    [[nodiscard]] bool uses_muse_embed_norm() const noexcept {
        return flavor_ == DenseArchFlavor::MuseGlimmer;
    }

    DenseArchFlavor                             flavor_              = DenseArchFlavor::MuseGlimmer;
    bool                                        loaded_              = false;
    std::span<const ImageEmbeddingSpan>         active_image_embeddings_{};
    uint32_t                                    active_chunk_prompt_offset_ = 0u;
    EngineLoadConfig                            load_cfg_{};
    ModelSpec                                   spec_{};
    LoopAdapter                                 loop_adapter_{};
    bool                                        needs_loop_entry_save_ = false;
    uint64_t                                    loop_adapter_hash_     = 0u;
    std::vector<LayerStep>                      schedule_;
    std::unordered_map<uint32_t, uint32_t>      tap_layer_to_slot_;

    runtime::TpWorld                            tp_world_{};
    std::vector<RankState>                      ranks_;
    kv::PagedKvManager                          kv_manager_{};
    kv::ElasticKvController                     elastic_kv_ctrl_{};
    kv::RadixPrefixTree                         prefix_tree_{};
    kv::KvCacheFingerprint                      kv_fingerprint_{};
    uint64_t                                    active_lora_fingerprint_ = 0ull;
    std::string                                 model_fingerprint_sha256_;
    std::unordered_map<uint32_t, SeqTokenHistory> seq_tokens_;

    // Rank-0 sampling & multi-rank VTopK merge handles
    runtime::CoherentMailboxBuffer              mailbox_{};
    runtime::BatchDecodeMailboxBuffer           batch_mailbox_{};
    runtime::HipPinnedBuffer                    host_embd_pinned_{}; // Shared GPU-mapped pinned token_embd.weight (--host-embed)
    runtime::HipPinnedBuffer                    vtopk_merged_pinned_{};
    runtime::HipPinnedBuffer                    vtopk_ptr_table_pinned_{};
    std::vector<float>                          last_logits_f32_;

    uint64_t                                    prefill_tokens_total_      = 0;
    uint64_t                                    decode_steps_total_        = 0;
    uint64_t                                    batched_decode_steps_total_ = 0;
    uint64_t                                    prefix_reused_total_       = 0;
    uint64_t                                    spec_steps_                 = 0;
    uint64_t                                    spec_accepted_tokens_       = 0;
    uint64_t                                    spec_drafted_tokens_        = 0;
    uint64_t                                    spec_accepted_draft_tokens_ = 0;
    uint64_t                                    spec_spine_accepts_        = 0;
    uint64_t                                    spec_side_branch_accepts_  = 0;
    uint64_t                                    kv_compact_launches_       = 0;
    uint64_t                                    dense_stream_h2d_bytes_    = 0;
    uint64_t                                    dense_stream_h2d_transfers_ = 0;
    bool                                        dma_timing_enabled_        = false;
    uint64_t                                    dma_timed_ffn_transfers_   = 0;
    uint64_t                                    dma_timed_ffn_bytes_       = 0;
    double                                      dma_timed_ffn_ms_          = 0.0;
    uint64_t                                    dma_timed_fc_transfers_    = 0;
    uint64_t                                    dma_timed_fc_bytes_        = 0;
    double                                      dma_timed_fc_ms_           = 0.0;
    uint64_t                                    prefill_taps_skipped_chunks_ = 0;
    uint64_t                                    ubatch_fit_invocations_    = 0;
    uint32_t                                    last_prefill_nkv_bucket_   = 0;
    uint32_t                                    last_prefill_fitted_ubatch_ = 0;
    uint64_t                                    spec_prefill_evict_cycles_ = 0;
    runtime::PrefillScratchConfig               prefill_scratch_cfg_{};
    uint32_t                                    max_batch_tokens_          = 512u;
    uint32_t                                    max_lm_tokens_             = 16u;
    uint32_t                                    max_parallel_slots_        = 1u;
    std::vector<int32_t>                        batch_tokens_host_;
    std::vector<int32_t>                        batch_full_bt_host_;
    std::vector<int32_t>                        batch_swa_bt_host_;
    std::vector<int32_t>                        batch_history_host_;
    std::vector<uint32_t>                       batch_grammar_host_;
    std::vector<runtime::BatchSlotSampleMeta>   batch_sample_meta_host_;

    IDrafter*                                   drafter_                  = nullptr;
    spec::GrammarMatcher*                       grammar_matcher_          = nullptr;
    TreeConfig                                  tree_cfg_{};
    bench::RooflineProfiler                     roofline_profiler_{};
    uint32_t                                    gemm_split_k_override_    = 0u;
    uint32_t                                    tp_q8_prefill_threshold_  = 64u;
    bool                                        disable_fusion_           = false;
    bool                                        dense_f16_                = false;
    bool                                        wres_fuse_                = true;
    bool                                        moe_shadow_patch_         = false;
    uint64_t                                    total_active_weight_bytes_ = 0u;
    uint64_t                                    layer_weight_bytes_        = 0u;
    uint64_t                                    layer_param_count_         = 0u;
    bool                                        all_fp8_w_scales_finite_   = true;
    std::vector<uint32_t>                       grammar_mask_scratch_;
    [[nodiscard]] core::Status flush_deferred_drafter_work_impl(uint32_t seq_id, bool sync_stream);
    [[nodiscard]] core::Result<StepOutput> verify_tree_with_constraints_impl(
        uint32_t seq_id,
        const DraftTree& tree,
        const SamplingConfig& sampling,
        bool capture_taps,
        std::span<const uint32_t> grammar_bitmask,
        std::span<const int32_t> history_tokens,
        bool defer_prefix_insert);

    void clear_pending_taps() noexcept {
        pending_prefill_tap_tokens_    = 0u;
        pending_prefill_tap_seq_id_    = 0u;
        pending_prefill_tap_uses_host_ = false;
        pending_header_tap_count_      = 0u;
        pending_header_tap_seq_id_     = 0u;
        pending_drafter_restore_       = false;
    }

    std::vector<const void*>                    rank0_tap_ptrs_cache_;
    std::vector<const void*>                    rank0_prefill_tap_ptrs_cache_;
    std::vector<const void*>                    rank0_header_tap_ptrs_cache_;
    uint32_t                                    pending_prefill_tap_tokens_    = 0u;
    uint32_t                                    pending_prefill_tap_seq_id_    = 0u;
    bool                                        pending_prefill_tap_uses_host_ = false;
    uint32_t                                    pending_header_tap_count_   = 0u;
    uint32_t                                    pending_header_tap_seq_id_  = 0u;
    std::array<int32_t, DraftTree::kMaxNodes>   pending_header_tap_slots_{};
    std::array<int32_t, DraftTree::kMaxNodes>   pending_header_accepted_tokens_{};
    bool                                        pending_drafter_restore_    = false;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint64_t                                    step_seq_             = 0;
    uint32_t                                    max_full_blocks_seq_  = 256u;
    uint32_t                                    grammar_mask_words_   = 0u;
#endif
};

// Pure Zone 1 helper building per-rank LoRA TP shard plan for dense models (MuseGlimmer / StandardDense).
struct DenseRankShardGeometry {
    int                           device_id = 0;
    runtime::RankKvHeadAssignment kv_assign{};
    runtime::ShardRange           ffn_shard{};
    runtime::ShardRange           vocab_shard{};
};

[[nodiscard]] LoraTpShardPlan build_dense_lora_tp_shard_plan(
    std::span<const DenseRankShardGeometry> ranks,
    uint32_t head_dim);

} // namespace valinor::engine::models
