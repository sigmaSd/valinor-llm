#pragma once

#include "valinor/core/dynamic_expert_cache.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/blocks/attention_block.hpp"
#include "valinor/engine/blocks/lm_head_block.hpp"
#include "valinor/engine/blocks/moe_block.hpp"
#include "valinor/engine/blocks/norm_block.hpp"
#include "valinor/engine/blocks/recurrent_block.hpp"
#include "valinor/engine/kv/elastic_kv.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/kv/radix_prefix_tree.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/spec/grammar_sampler.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <vector>

namespace valinor::engine::models {

// ---------------------------------------------------------------------------
// Zone-1 Pure Helpers Shared by NemotronHMoeRunner (Eviction, Penalties, Checkpoints)
// ---------------------------------------------------------------------------
enum class Cascade3PrefillDrafterAction : uint8_t {
    None               = 0, // No drafter or not capturing taps (leave eviction state unchanged)
    UseResident        = 1, // Drafter is already resident and does not need eviction
    RestoreNow         = 2, // Drafter was left evicted from an earlier turn; restore before taps
    EvictNow           = 3, // Drafter is resident and prompt meets eviction threshold; evict now
    KeepAlreadyEvicted = 4, // Drafter is already evicted and prompt meets eviction threshold
};

[[nodiscard]] inline Cascade3PrefillDrafterAction plan_cascade3_prefill_drafter_action(
    bool want_taps,
    bool drafter_present,
    bool drafter_currently_evicted,
    uint32_t evict_threshold_tokens,
    uint32_t new_prefill_tokens) noexcept {
    if (!want_taps || !drafter_present) {
        return Cascade3PrefillDrafterAction::None;
    }
    const bool needs_evict = (evict_threshold_tokens > 0u) && (new_prefill_tokens >= evict_threshold_tokens);
    if (needs_evict) {
        return drafter_currently_evicted
                   ? Cascade3PrefillDrafterAction::KeepAlreadyEvicted
                   : Cascade3PrefillDrafterAction::EvictNow;
    }
    return drafter_currently_evicted
               ? Cascade3PrefillDrafterAction::RestoreNow
               : Cascade3PrefillDrafterAction::UseResident;
}

struct PenaltyHistorySlice {
    std::span<const int32_t> tokens{};
    float                    repeat_penalty    = 1.0f;
    float                    presence_penalty  = 0.0f;
    float                    frequency_penalty = 0.0f;
    bool                     active            = false;
};

[[nodiscard]] inline PenaltyHistorySlice resolve_penalty_history_window(
    const SamplingConfig& sampling,
    std::span<const int32_t> history_tokens,
    uint32_t max_gpu_history_tokens,
    bool enabled = true) noexcept {
    PenaltyHistorySlice out{};
    const bool has_penalties =
        enabled && (sampling.repeat_last_n != 0) &&
        ((sampling.repeat_penalty != 1.0f) ||
         (sampling.presence_penalty != 0.0f) ||
         (sampling.frequency_penalty != 0.0f));
    if (!has_penalties) {
        return out;
    }
    out.active            = true;
    out.repeat_penalty    = sampling.repeat_penalty;
    out.presence_penalty  = sampling.presence_penalty;
    out.frequency_penalty = sampling.frequency_penalty;
    if (history_tokens.empty() || max_gpu_history_tokens == 0u) {
        return out;
    }
    size_t window = history_tokens.size();
    if (sampling.repeat_last_n > 0) {
        window = std::min<size_t>(window, static_cast<size_t>(sampling.repeat_last_n));
    }
    window     = std::min<size_t>(window, static_cast<size_t>(max_gpu_history_tokens));
    out.tokens = history_tokens.subspan(history_tokens.size() - window, window);
    return out;
}

[[nodiscard]] inline bool should_save_recurrent_block_checkpoint(
    uint32_t n_mamba_layers,
    bool allow_prefix_cache,
    uint32_t new_seq_len,
    uint32_t max_existing_ckpt_len,
    uint32_t last_snap_len = 0u,
    uint32_t block_size = kernels::kKvBlockSize) noexcept {
    if (n_mamba_layers == 0u || !allow_prefix_cache || block_size == 0u || new_seq_len == 0u) {
        return false;
    }
    if ((new_seq_len % block_size) != 0u) {
        return false;
    }
    return new_seq_len > max_existing_ckpt_len && new_seq_len > last_snap_len;
}

struct PrefillSliceSnapshotPolicy {
    uint32_t snap_target   = 0u;
    bool     sync_snapshot = false; // true => synchronous host snapshot_recurrent_prefix; false => async VRAM checkpoint on natural block boundaries
};

[[nodiscard]] PrefillSliceSnapshotPolicy plan_prefill_slice_snapshot_policy(
    bool     use_prefix_cache,
    uint32_t total_n,
    uint32_t matched_tokens,
    uint32_t max_slice_tokens,
    uint32_t n_mamba_layers) noexcept;

// ---------------------------------------------------------------------------
// NemotronHMoeRunner — Clean-Room Hybrid Mamba-2 + NoPE GQA + ReLU² MoE Runner
//   Target architecture: "nemotron_h_moe" (Nemotron-Labs-Cascade-3-30B-A3B & 3L slices)
//   - Composes verified clean-room NormBlock, RecurrentBlock + RecurrentStatePool,
//     MoeBlock + MoeExpertPointerTable, AttentionBlock + PagedKvManager, LmHeadBlock
//   - Unified per-expert VRAM + GPU-mapped pinned host overflow (0.000 MiB WDDM spill!)
//   - Optional sibling moe-cache-ranking*.bin hot-expert VRAM prioritization
//   - Exact NoPE (RopeMode::None) KV pools allocated ONLY for attention layers
//   - Static HIP Graph capture for T=1 decode, T=8/16 verify, and B=1..32 decode_batch
//   - O(1) K-tail speculative commit/rollback on Mamba-2 recurrent states + KV compaction
//   - Safe hybrid prefix caching & --cache-disk .valkv (Attention KV + VALREC01 states)
//   - Full arbitrary N-GPU TP support (with BAR1 P2P fused peer-push on TP=2)
// ---------------------------------------------------------------------------
class NemotronHMoeRunner final : public IModelRunner {
public:
    NemotronHMoeRunner() = default;
    ~NemotronHMoeRunner() override;

    NemotronHMoeRunner(const NemotronHMoeRunner&)            = delete;
    NemotronHMoeRunner& operator=(const NemotronHMoeRunner&) = delete;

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

    [[nodiscard]] core::Result<std::vector<float>> fetch_current_logits_f32(uint32_t T_lm = 1u) override {
        if (auto st = gather_full_logits_from_ranks(T_lm); !st.ok()) {
            return st;
        }
        return last_logits_f32_;
    }

    [[nodiscard]] core::Result<SimpleGenerateResult> generate_simple(const SimpleGenerateOptions& opts) override;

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

    // Hybrid KV + VALREC01 snapshot export/import for --cache-ram / --cache-disk.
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
    void promote_decoded_prefix(uint32_t seq_id, uint32_t max_valid_tokens = 0u) noexcept override;

    [[nodiscard]] const ModelSpec& spec() const noexcept override { return spec_; }
    [[nodiscard]] LoraTpShardPlan  build_lora_tp_shard_plan() const override;
    [[nodiscard]] RunnerTelemetry  telemetry() const noexcept override;
    [[nodiscard]] uint32_t         world_size() const noexcept override {
        return std::max<uint32_t>(1u, static_cast<uint32_t>(ranks_.size()));
    }

    // Roofline profiler & auto-tune live controls
    void set_profile_roofline(bool enabled) override;
    [[nodiscard]] bool                           profile_roofline_enabled() const noexcept override { return roofline_profiler_.is_enabled(); }
    [[nodiscard]] bench::RooflineProfiler*       roofline_profiler_ptr() noexcept override { return &roofline_profiler_; }
    void reset_roofline_profile() noexcept override { roofline_profiler_.reset(); }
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

    // Speculative decoding, XGrammar & DynamicPool integration
    void set_drafter(IDrafter* drafter) noexcept override {
        drafter_ = drafter;
        clear_pending_taps();
    }
    void set_grammar_matcher(spec::GrammarMatcher* grammar) noexcept override { grammar_matcher_ = grammar; }
    void set_tree_config(const TreeConfig& cfg) noexcept override { tree_cfg_ = cfg; }

    [[nodiscard]] IDrafter*             drafter() const noexcept override { return drafter_; }
    [[nodiscard]] spec::GrammarMatcher* grammar_matcher() const noexcept override { return grammar_matcher_; }
    [[nodiscard]] const TreeConfig&     tree_config() const noexcept override { return tree_cfg_; }

    [[nodiscard]] bool can_run_pre_ttft_header_step(uint32_t seq_id) const noexcept override {
        return has_deferred_drafter_work(seq_id) && !has_pending_header_taps(seq_id);
    }

    [[nodiscard]] runtime::VramArena*       rank_arena_ptr(uint32_t rank = 0u) noexcept override {
        return (rank < ranks_.size()) ? &ranks_[rank].arena : nullptr;
    }
    [[nodiscard]] const runtime::HipStream* rank_stream_ptr(uint32_t rank = 0u) const noexcept override {
        return (rank < ranks_.size()) ? &tp_world_.stream(rank) : nullptr;
    }
    [[nodiscard]] runtime::TpWorld*         tp_world_ptr() noexcept override { return &tp_world_; }
    [[nodiscard]] int                       rank_device_id(uint32_t rank) const noexcept override {
        return (rank < ranks_.size()) ? ranks_[rank].device_id : 0;
    }
    [[nodiscard]] kernels::WeightTensor     shared_token_embd_tensor(uint32_t rank = 0u) const noexcept override;
    [[nodiscard]] kernels::WeightTensor     shared_lm_head_tensor(uint32_t rank = 0u) const noexcept override;
    [[nodiscard]] uint32_t                  shared_lm_head_vocab_offset(uint32_t rank = 0u) const noexcept override {
        return (rank < ranks_.size()) ? ranks_[rank].lm_head.config().vocab_offset : 0u;
    }
    [[nodiscard]] std::vector<const void*>  tap_buffers_dev(uint32_t rank = 0u) const override;
    [[nodiscard]] std::vector<const void*>  header_tap_buffers_dev(uint32_t rank = 0u) const override;
    [[nodiscard]] uint64_t                  prefill_tap_pinned_bytes(uint32_t rank = 0u) const noexcept override {
        return (rank < ranks_.size() && ranks_[rank].prefill_tap_pinned_.valid())
                   ? ranks_[rank].prefill_tap_pinned_.size_bytes()
                   : 0u;
    }

    [[nodiscard]] core::Status flush_deferred_drafter_work(
        uint32_t seq_id,
        bool force_sync = false) override;

    [[nodiscard]] core::Result<StepOutput> speculative_step(
        uint32_t seq_id,
        int32_t anchor_token,
        const SamplingConfig& sampling,
        std::span<const int32_t> history_tokens = {}) override;

    [[nodiscard]] core::Result<StepOutput> speculative_header_step(
        uint32_t seq_id,
        const DraftTree& header_tree,
        const SamplingConfig& sampling,
        std::span<const int32_t> history_tokens = {}) override;

private:
    enum class LayerKind : uint8_t {
        Mamba2    = 0,
        Moe       = 1,
        Attention = 2,
    };

    struct LayerMeta {
        LayerKind kind      = LayerKind::Mamba2;
        uint32_t  sub_index = 0u; // Index in mamba / moe / attn sublayer pool
    };

    struct RankLayerState {
        LayerKind                       kind      = LayerKind::Mamba2;
        uint32_t                        sub_index = 0u;
        const float*                    pre_norm_w_f32 = nullptr; // blk.<l>.attn_norm.weight
        blocks::RecurrentBlock          recurrent{};
        blocks::MoeExpertPointerTable   moe_table{};
        blocks::MoeBlock                moe{};
        blocks::AttentionBlock          attn{};
    };

    struct RankState {
        uint32_t                           rank             = 0u;
        int                                device_id        = 0;
        uint32_t                           device_wgp_count = 0u;
        runtime::RankKvHeadAssignment      kv_assign{};
        blocks::Mamba2TpShard              mamba_shard{};
        runtime::ShardRange                vocab_shard{};
        runtime::VramArena                 arena{};
        kv::KvPoolBuffers                  kv_pools{};
        blocks::RecurrentStatePool         rec_pool{};
        runtime::StepParamsBuffer          step_params{};
        runtime::BatchStepParamsBuffer     batch_step_params{};
        runtime::GraphCache                graph_cache{};

        // Static weights & pinned host overflow
        kernels::WeightTensor              W_embd{};
        const float*                       output_norm_w = nullptr;
        std::vector<RankLayerState>        layers;
        blocks::LmHeadBlock                lm_head{};
        runtime::HipPinnedBuffer           host_moe_pinned_{};
        uint32_t                           moe_vram_experts = 0u;
        uint32_t                           moe_host_experts = 0u;

        // Clean-room dynamic VRAM expert cache (active only when moe_host_experts > 0 and full pinned shadow fits)
        bool                               dynamic_moe_cache_active = false;
        core::DynamicExpertCache           dynamic_moe_cache{};
        std::vector<uint64_t>              moe_up_expert_bytes;
        std::vector<uint64_t>              moe_dn_expert_bytes;
        std::vector<std::vector<void*>>       moe_vram_slot_up_dev;
        std::vector<std::vector<void*>>       moe_vram_slot_dn_dev;
        std::vector<std::vector<const void*>> moe_host_up_host;
        std::vector<std::vector<const void*>> moe_host_dn_host;
        std::vector<std::vector<const void*>> moe_host_up_dev;
        std::vector<std::vector<const void*>> moe_host_dn_dev;
        runtime::HipPinnedBuffer           router_ids_mirror_pinned_{};
        runtime::HipPinnedBuffer           moe_ptr_stage_pinned_{};
        uint32_t                           router_mirror_max_t = 0u;

        // ActivationScratch (fixed-address static device pointers)
        float*                             residual_f32        = nullptr; // [max_batch, H]
        void*                              h_norm_f16          = nullptr; // [max_batch, H]
        float*                             sublayer_f32        = nullptr; // [max_batch, H]
        void*                              local_q8_slab_dev   = nullptr; // Optional TP=2 Q8 prefill staging
        void*                              sublayer_work_slab  = nullptr; // Aliased max(attn, mamba, moe)
        size_t                             sublayer_work_bytes = 0u;
        float*                             logits_f32          = nullptr; // [max_lm_t, vocab_local]
        void*                              lm_gemm_scratch     = nullptr;
        size_t                             lm_gemm_scratch_b   = 0u;
        void*                              vtopk_scratch       = nullptr;
        size_t                             vtopk_scratch_b     = 0u;
        uint8_t*                           prefill_x_fp8       = nullptr; // Optional gfx12 fused pre-norm FP8 [max_batch, H]
        float*                             prefill_sx_tok      = nullptr; // Optional gfx12 fused pre-norm scale [max_batch]

        // Drafter tap buffers
        std::vector<void*>                 tap_bufs_f16;
        std::vector<void*>                 header_tap_bufs_f16;
        runtime::HipPinnedBuffer           prefill_tap_pinned_{};
        std::vector<void*>                 prefill_tap_bufs_f16;

        // Per-step dynamic metadata buffers + pinned staging
        // Contiguous verify metadata block [active_tokens, positions, tree_parents, draft_probs, tree_masks]
        // allows a single hipMemcpyAsync per decode/verify step (eliminating 5-7 copyBuffer calls/step!).
        uint8_t*                           step_meta_block_dev = nullptr;
        size_t                             off_positions_b     = 0u;
        size_t                             off_tree_parent_b   = 0u;
        size_t                             off_draft_probs_b   = 0u;
        size_t                             off_tree_mask_b     = 0u;
        size_t                             verify_pack_bytes   = 0u;
        int32_t*                           active_tokens_dev  = nullptr;
        int32_t*                           positions_dev      = nullptr;
        int32_t*                           tree_parent_dev    = nullptr;
        float*                             draft_probs_dev    = nullptr;
        uint32_t*                          tree_mask_dev      = nullptr;
        uint32_t*                          grammar_mask_dev   = nullptr;
        int32_t*                           history_tokens_dev = nullptr;
        int32_t*                           accepted_slots_dev = nullptr;
        kernels::KvCompactLayerDesc*       kv_compact_descs_dev = nullptr;
        runtime::BatchSlotSampleMeta*      batch_meta_dev       = nullptr;
        uint32_t                           max_history_tokens   = 256u;
        uint32_t                           bitmask_words        = 0u;
        runtime::HipPinnedBuffer           step_staging_pinned_{};
        runtime::HipPinnedBuffer           compact_slots_pinned_{};
        runtime::HipPinnedBuffer           batch_staging_pinned_{};
        runtime::HipPinnedBuffer           rec_state_pinned_{};
        runtime::HipEvent                  meta_upload_done_event{};
        bool                               meta_upload_pending  = false;
        // Pre-allocated Elastic KV staging (allocated ONLY when elastic_kv.enabled == true; 0 B when disabled!)
        kv::ElasticBlockPair*              elastic_pairs_dev      = nullptr;
        uint32_t                           elastic_pairs_capacity = 0u;
        runtime::HipPinnedBuffer           elastic_pairs_pinned_{};
        runtime::HipEvent                  elastic_upload_done_event{};
        bool                               elastic_upload_pending = false;
        kernels::VTopKRow*                 vtopk_local_dev      = nullptr;
        runtime::HipPinnedBuffer           vtopk_local_pinned_{};
        runtime::HipPinnedBuffer           vtopk_staging_pinned_{};

        // TP=2 BAR1 P2P buffers (uncached VRAM + double-buffered inbox to eliminate L2 deadlock & WAR race!)
        std::array<float*, 2>              peer_inbox_f32{nullptr, nullptr};
        std::array<runtime::HipDeviceBuffer, 2> peer_inbox_buf{};
        uint64_t*                          peer_signal_dev      = nullptr;
        runtime::HipDeviceBuffer           peer_signal_buf{};
        uint32_t*                          local_done_ctr_dev   = nullptr;
        runtime::HipDeviceBuffer           local_done_ctr_buf{};
        runtime::HipEvent                  vtopk_ready_event{};
    };

    // Recurrent slot allocation helpers (maps arbitrary user seq_id <-> RecurrentStatePool slot [0..max_parallel_slots))
    [[nodiscard]] core::Result<uint32_t> get_or_alloc_rec_slot(uint32_t seq_id);
    [[nodiscard]] std::optional<uint32_t> find_rec_slot(uint32_t seq_id) const noexcept;
    [[nodiscard]] core::Status reset_rec_slot_all_ranks(uint32_t rec_slot);

    [[nodiscard]] core::Status execute_cow_copies(std::span<const kv::BlockCopyOp> copies);
    [[nodiscard]] core::Status maybe_run_elastic_kv_downquant();
    [[nodiscard]] core::Result<kv::SlotAllocationResult> allocate_slots_with_pin_reclaim(
        uint32_t seq_id,
        uint32_t n_tokens);
    [[nodiscard]] core::Status execute_forward_batch(
        uint32_t seq_id,
        uint32_t rec_slot,
        std::span<const int32_t> tokens,
        uint32_t pos_base,
        uint32_t n_kv_after,
        std::span<const int32_t> full_bt,
        std::span<const int32_t> write_slots,
        std::span<const int32_t> positions,
        std::span<const int32_t> tree_parents,
        std::span<const float> draft_probs,
        std::span<const uint32_t> tree_masks,
        const SamplingConfig& sampling,
        bool is_verify,
        bool capture_taps,
        std::span<const uint32_t> grammar_bitmask,
        std::span<const int32_t> history_tokens,
        uint32_t active_tree_nodes,
        bool compute_logits,
        uint32_t forced_lm_rows = 0u,
        bool capture_header_taps = false,
        bool use_prefill_pinned_taps = false,
        uint32_t prefill_tap_row_offset = 0u,
        uint32_t mid_rec_ckpt_offset = 0u,
        uint32_t mid_rec_ckpt_slot = UINT32_MAX);

    [[nodiscard]] void* resolve_tap_dst(
        const RankState& rs,
        uint32_t layer_idx,
        uint32_t T,
        bool capture_taps,
        bool capture_header_taps,
        bool use_prefill_pinned_taps,
        uint32_t prefill_tap_row_offset) const noexcept;

    [[nodiscard]] core::Status record_single_gpu_forward(
        RankState& rs,
        runtime::HipStream& stream,
        uint32_t rec_slot,
        uint32_t T,
        uint32_t T_lm,
        uint32_t pos_base,
        uint32_t n_kv,
        uint32_t n_kv_hint,
        uint32_t fa2_splits_override,
        bool is_verify,
        bool compute_logits,
        bool capture_taps,
        bool capture_header_taps,
        bool use_prefill_pinned_taps,
        uint32_t prefill_tap_row_offset,
        const SamplingConfig& sampling,
        uint32_t active_tree_nodes,
        uint32_t history_len,
        bool use_grammar,
        uint32_t mid_rec_ckpt_offset = 0u,
        uint32_t mid_rec_ckpt_slot = UINT32_MAX);

    [[nodiscard]] core::Status record_tp2_p2p_rank(
        uint32_t r,
        runtime::HipStream& stream,
        uint32_t rec_slot,
        uint32_t T,
        uint32_t T_lm,
        uint32_t pos_base,
        uint32_t n_kv,
        uint32_t n_kv_hint,
        uint32_t fa2_splits_override,
        bool is_verify,
        bool compute_logits,
        bool capture_taps,
        bool capture_header_taps,
        bool use_prefill_pinned_taps,
        uint32_t prefill_tap_row_offset,
        const SamplingConfig& sampling,
        uint32_t active_tree_nodes,
        uint32_t history_len,
        bool use_grammar,
        uint32_t mid_rec_ckpt_offset = 0u,
        uint32_t mid_rec_ckpt_slot = UINT32_MAX);

    [[nodiscard]] core::Status record_tp2_p2p_prefill_rank(
        uint32_t r,
        runtime::HipStream& stream,
        uint32_t rec_slot,
        uint32_t T,
        uint32_t T_lm,
        uint32_t pos_base,
        uint32_t n_kv,
        bool compute_logits,
        bool capture_taps,
        bool capture_header_taps,
        bool use_prefill_pinned_taps,
        uint32_t prefill_tap_row_offset,
        const SamplingConfig& sampling,
        uint32_t history_len,
        bool use_grammar,
        uint32_t mid_rec_ckpt_offset = 0u,
        uint32_t mid_rec_ckpt_slot = UINT32_MAX);

    [[nodiscard]] core::Status record_single_gpu_batched_decode(
        RankState& rs,
        runtime::HipStream& stream,
        uint32_t B,
        uint32_t max_n_kv_hint,
        uint32_t fa2_splits_override);

    [[nodiscard]] core::Status record_tp2_p2p_batched_decode_rank(
        uint32_t r,
        runtime::HipStream& stream,
        uint32_t B,
        uint32_t max_n_kv_hint,
        uint32_t fa2_splits_override);

    [[nodiscard]] core::Result<StepOutput> verify_tree_with_constraints_impl(
        uint32_t seq_id,
        const DraftTree& tree,
        const SamplingConfig& sampling,
        bool capture_taps,
        std::span<const uint32_t> grammar_bitmask,
        std::span<const int32_t> history_tokens,
        bool capture_header_taps,
        bool defer_rec_commit);

    [[nodiscard]] core::Status gather_full_logits_from_ranks(uint32_t T_lm);
    [[nodiscard]] core::Status compact_kv_tail_all_ranks(
        uint32_t base_slot,
        std::span<const int32_t> full_bt,
        std::span<const int32_t> accepted_slots);
    [[nodiscard]] core::Status commit_rec_tail_all_ranks(
        uint32_t rec_slot,
        std::span<const int32_t> accepted_slots,
        bool clear_spec_tail = true);
    [[nodiscard]] core::Status save_rec_checkpoint_all_ranks(
        uint32_t seq_id,
        uint32_t rec_slot,
        uint32_t token_len,
        bool pin_prompt_slot = false);
    [[nodiscard]] core::Status commit_rec_tail_and_checkpoint_all_ranks(
        uint32_t seq_id,
        uint32_t rec_slot,
        uint32_t base_len,
        std::span<const int32_t> accepted_slots,
        uint32_t max_ckpt_acc = UINT32_MAX);
    [[nodiscard]] core::Status snapshot_recurrent_prefix(
        uint32_t rec_slot,
        std::span<const int32_t> prefix_tokens);
    [[nodiscard]] core::Status snapshot_recurrent_checkpoint(
        uint32_t rec_slot,
        uint32_t ckpt_slot,
        std::span<const int32_t> prefix_tokens);
    void rebuild_kv_fingerprint();
    void clear_pending_taps() noexcept;
    void update_dynamic_expert_caches_async(uint32_t n_tokens);

    [[nodiscard]] bool has_pending_prefill_taps(uint32_t seq_id) const noexcept {
        return pending_prefill_tap_tokens_ > 0u && pending_prefill_tap_seq_id_ == seq_id;
    }
    [[nodiscard]] bool has_pending_header_taps(uint32_t seq_id) const noexcept {
        return pending_header_tap_count_ > 0u && pending_header_tap_seq_id_ == seq_id;
    }
    [[nodiscard]] bool has_deferred_drafter_work(uint32_t seq_id) const noexcept {
        return has_pending_prefill_taps(seq_id) || pending_drafter_restore_ ||
               (drafter_ != nullptr && drafter_->is_evicted());
    }

    // Model & runtime state
    bool                                        loaded_                  = false;
    EngineLoadConfig                            load_cfg_{};
    ModelSpec                                   spec_{};
    kernels::Mamba2Config                       global_mamba_cfg_{};
    uint32_t                                    n_mamba_layers_          = 0u;
    uint32_t                                    n_attn_layers_           = 0u;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint32_t                                    n_moe_layers_            = 0u;
    uint32_t                                    n_experts_               = 0u;
    uint32_t                                    expert_used_count_       = 0u;
    uint32_t                                    expert_ffn_              = 0u;
    uint32_t                                    shared_ffn_              = 0u;
    bool                                        expert_weights_norm_     = true;
    float                                       expert_weights_scale_    = 2.5f;
    std::vector<LayerMeta>                      layer_metas_;
    runtime::HipPinnedBuffer                    host_embd_pinned_{};
#endif
    std::string                                 model_fingerprint_;
    kv::KvCacheFingerprint                      kv_fingerprint_{};
    uint64_t                                    active_lora_fingerprint_ = 0ull;
    runtime::TpWorld                            tp_world_{};
    std::vector<RankState>                      ranks_;
    [[nodiscard]] size_t max_recurrent_snapshots() const noexcept {
        return std::max<size_t>(8u, static_cast<size_t>(max_parallel_slots_) * 2u);
    }
    [[nodiscard]] std::vector<std::vector<uint8_t>> acquire_recurrent_blob_set(const std::string& key);
    void recycle_recurrent_blob_set(std::vector<std::vector<uint8_t>> rank_blobs) noexcept;
    void put_recurrent_prefix_cache(std::string key, std::vector<std::vector<uint8_t>> rank_blobs);

    struct RecurrentPrefixEntry {
        std::vector<std::vector<uint8_t>> rank_blobs;
        uint64_t                          lru_tick = 0u;
    };

    struct SeqCheckpointRing {
        std::array<uint32_t, 2> slot_len{0u, 0u}; // slot 0 = prompt_end (when pinned); slot 1 = decode checkpoint
        uint32_t                next_slot          = 0u;
        bool                    prompt_slot_pinned = false;
        [[nodiscard]] uint32_t  max_len() const noexcept { return std::max(slot_len[0], slot_len[1]); }
    };

    kv::PagedKvManager                          kv_mgr_{};
    kv::ElasticKvController                     elastic_kv_ctrl_{};
    kv::RadixPrefixTree                         prefix_tree_{};
    std::unordered_map<uint32_t, uint32_t>      seq_to_rec_slot_;
    std::unordered_map<std::string, RecurrentPrefixEntry> recurrent_prefix_cache_;
    std::vector<std::vector<std::vector<uint8_t>>>        recurrent_blob_freelist_;
    uint64_t                                    recurrent_prefix_lru_clock_ = 0u;
    std::unordered_map<uint32_t, std::vector<int32_t>> seq_tokens_;
    std::unordered_map<uint32_t, bool>          seq_allow_prefix_cache_;
    std::unordered_map<uint32_t, SeqCheckpointRing> seq_ckpt_ring_;
    std::unordered_map<uint32_t, uint32_t>      seq_last_snap_len_;
    std::unordered_map<uint32_t, uint32_t>      seq_initial_matched_tokens_;

    // Shared coherent mailboxes & TP VTopK merge buffers
    runtime::CoherentMailboxBuffer              mailbox_{};
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    runtime::BatchDecodeMailboxBuffer           batch_mailbox_{};
    kernels::VTopKRow*                          merged_vtopk_dev_        = nullptr;
    const kernels::VTopKRow**                   rank_vtopk_ptrs_dev_     = nullptr;
    runtime::HipPinnedBuffer                    rank_vtopk_ptrs_pinned_{};
#endif

    // Speculative / Grammar / Profiling hooks
    IDrafter*                                   drafter_                 = nullptr;
    spec::GrammarMatcher*                       grammar_matcher_         = nullptr;
    TreeConfig                                  tree_cfg_{};
    std::unordered_map<uint32_t, uint32_t>      tap_layer_to_slot_;
    uint32_t                                    max_tap_tokens_          = 16u;
    uint32_t                                    pending_prefill_tap_tokens_ = 0u;
    uint32_t                                    pending_prefill_tap_seq_id_ = 0u;
    uint32_t                                    pending_header_tap_count_   = 0u;
    uint32_t                                    pending_header_tap_seq_id_  = 0u;
    bool                                        pending_drafter_restore_    = false;
    bool                                        pending_prefill_taps_in_pinned_ = false;
    std::vector<uint32_t>                       grammar_mask_scratch_;
    std::vector<float>                          last_logits_f32_;

    // Runtime configuration & counters
    uint32_t                                    max_batch_               = 512u;
    uint32_t                                    max_lm_t_                = 16u;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint32_t                                    mamba_slab_chunks_       = kernels::kMamba2DefaultSlabChunks;
    uint32_t                                    moe_slab_tokens_         = kernels::kDefaultMoePrefillSlabToks;
    std::vector<uint32_t>                       moe_layer_indices_;
#endif
    uint32_t                                    max_parallel_slots_      = 1u;
    uint32_t                                    gemm_split_k_override_   = 0u;
    uint32_t                                    tp_q8_prefill_threshold_ = 64u;
    bool                                        graphs_enabled_          = true;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    bool                                        tp_p2p_active_           = false;
#endif
    bool                                        all_fp8_w_scales_finite_ = true;
    uint64_t                                    layer_weight_bytes_      = 0u;
    uint64_t                                    total_active_weight_bytes_ = 0u;
    uint64_t                                    layer_param_count_       = 0u;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    std::atomic<uint64_t>                       step_seq_{0u};
#endif

    // Telemetry counters
    uint64_t                                    prefill_tokens_total_      = 0u;
    uint64_t                                    decode_steps_total_        = 0u;
    uint64_t                                    batched_decode_steps_total_ = 0u;
    uint64_t                                    prefix_reused_tokens_total_ = 0u;
    uint64_t                                    spec_steps_                 = 0u;
    uint64_t                                    spec_accepted_tokens_       = 0u;
    uint64_t                                    spec_drafted_tokens_        = 0u;
    uint64_t                                    spec_accepted_draft_tokens_ = 0u;
    uint64_t                                    spec_spine_accepts_         = 0u;
    uint64_t                                    spec_side_branch_accepts_   = 0u;
    uint64_t                                    kv_compact_launches_        = 0u;
    uint64_t                                    prefill_taps_skipped_chunks_ = 0u;
    uint64_t                                    ubatch_fit_invocations_     = 0u;
    uint32_t                                    last_prefill_nkv_bucket_    = 0u;
    uint32_t                                    last_prefill_fitted_ubatch_ = 0u;
    uint64_t                                    spec_prefill_evict_cycles_  = 0u;
    uint64_t                                    hot_loop_violations_        = 0u;
    bench::RooflineProfiler                     roofline_profiler_{};
};

// Pure Zone 1 helper building per-rank LoRA TP shard plan for NemotronHMoeRunner
// (Attention Q/K/V/O, Mamba-2 5-span gathered SsmIn + row-parallel SsmOut, MoE shared-expert Up/Down, LmHead).
struct NemotronSharedFfnLayerShard {
    uint32_t layer_idx        = 0u;
    uint32_t shared_ffn_start = 0u;
    uint32_t shared_ffn_local = 0u;
};

struct NemotronRankShardGeometry {
    int                                      device_id = 0;
    runtime::RankKvHeadAssignment            kv_assign{};
    blocks::Mamba2TpShard                    mamba_shard{};
    runtime::ShardRange                      vocab_shard{};
    std::vector<NemotronSharedFfnLayerShard> shared_ffn_layers;
};

[[nodiscard]] LoraTpShardPlan build_nemotron_h_moe_lora_tp_shard_plan(
    std::span<const NemotronRankShardGeometry> ranks,
    uint32_t head_dim,
    const kernels::Mamba2Config* global_mamba_cfg_opt = nullptr);

} // namespace valinor::engine::models
