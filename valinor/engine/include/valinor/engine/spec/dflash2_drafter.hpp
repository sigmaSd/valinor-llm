#pragma once

#if !defined(__HIP_DEVICE_COMPILE__)
#include "valinor/core/gguf.hpp"
#include "valinor/core/result.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/fused_ops.hpp"
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/runtime/graph_cache.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/engine/runtime/tp_world.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"
#include "valinor/engine/spec/tree_builder.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>
#else
#include "valinor/engine/kernels/tp_sampler.hpp"
#include "valinor/engine/runtime/step_params.hpp"

#include <cstdint>
#endif

namespace valinor::engine::spec {

#if !defined(__HIP_DEVICE_COMPILE__)
// ---------------------------------------------------------------------------
// 1. DFlash2 GGUF Specification (Zone 1 Pure C++20)
// ---------------------------------------------------------------------------
struct DFlash2Spec {
    std::string           model_name;
    uint32_t              n_layers           = 0u;
    uint32_t              hidden_size        = 0u;
    uint32_t              ffn_size           = 0u;
    uint32_t              n_head_q           = 0u;
    uint32_t              n_head_kv          = 0u;
    uint32_t              head_dim           = 0u;
    uint32_t              rope_dim           = 0u;
    uint32_t              vocab_size         = 0u;
    uint32_t              sliding_window     = 2048u;
    float                 rope_freq_base     = 500000.0f;
    float                 rms_eps            = 1e-5f;
    bool                  causal             = false;
    uint32_t              block_size         = 16u;
    uint32_t              conv_kernel_size   = 2u;
    uint32_t              conv_group_size    = 16u;
    uint32_t              selector_rank      = 0u;
    uint32_t              selector_top_k     = 16u;
    int32_t               mask_token_id      = 0;
    std::vector<uint32_t> target_layers;
    bool                  has_selector       = false;
    bool                  has_standalone_head = false;
    bool                  has_standalone_embd = false;

    [[nodiscard]] core::Status          validate() const;
    [[nodiscard]] std::vector<uint32_t> resolved_tap_layers() const;
    [[nodiscard]] uint32_t              n_conv_groups() const noexcept {
        return (conv_group_size > 0u) ? (hidden_size / conv_group_size) : 0u;
    }
    [[nodiscard]] uint32_t              swa_ring_blocks() const noexcept;
};

[[nodiscard]] core::Result<DFlash2Spec> parse_dflash2_spec_from_gguf(
    const core::GgufShardedModel& gguf);

[[nodiscard]] core::Result<DFlash2Spec> read_dflash2_spec(
    const std::filesystem::path& path,
    const core::IFileSystem* fs = nullptr);

// Loads a raw little-endian int32_t[] draft-to-target vocabulary ID map (--spec-draft-vocab).
[[nodiscard]] core::Result<std::vector<int32_t>> load_draft_vocab_file(
    const std::filesystem::path& path,
    const core::IFileSystem* fs = nullptr);
#endif // !defined(__HIP_DEVICE_COMPILE__)

// ---------------------------------------------------------------------------
// 2. Clean-Room DFlash2 GPU Kernel Launchers & FP64 CPU References (Layer 2 Testable)
// ---------------------------------------------------------------------------
struct DFlash2DynConvParams {
    const float*               stream0_f32          = nullptr; // [B, H] FP32 (e.g. residual stream)
    const void*                stream0_f16          = nullptr; // Optional [B, H] FP16 stream0 input (takes precedence over stream0_f32)
    const float*               stream1_f32          = nullptr; // Optional [B, H] FP32 (e.g. attn/ffn branch output)
    const void*                stream1_local_f16    = nullptr; // Optional [B, H] FP16 local partial (fused TP=2 BAR1 P2P!)
    const void*                stream1_peer_f16     = nullptr; // Optional [B, H] FP16 peer partial from BAR1 inbox
    const float*               conv_base_f32        = nullptr; // [2, 2, H] FP32 static base weights [stream][tap][c]
    const float*               conv_delta_f32       = nullptr; // [B, 4 * n_groups] FP32 dynamic group deltas
    const void*                delta_lo_f16         = nullptr; // Optional [B, delta_lo_cols] FP16 row-sharded conv_delta lo half
    const void*                delta_hi_f16         = nullptr; // Optional [B, 4*n_groups - delta_lo_cols] FP16 row-sharded hi half
    float*                     delta_merged_out_f32 = nullptr; // Optional [B, 4 * n_groups] FP32 merged deltas for subsequent stream_mode==1
    float*                     out_f32              = nullptr; // [B, H] FP32 output (must not alias inputs)
    void*                      out_f16              = nullptr; // Optional [B, H] FP16 output
    const uint64_t*            wait_signal_dev      = nullptr; // Optional uncached BAR1 peer signal to acquire-wait before reading peer
    const runtime::StepParams* step_params_dev      = nullptr; // Optional StepParams providing step_seq for BAR1 signal wait
    uint32_t                   wait_phase_id        = 0u;      // Phase ID paired with step_params_dev->step_seq (<< 12u)
    uint32_t                   delta_lo_cols        = 0u;      // Row split point between delta_lo_f16 and delta_hi_f16
    uint32_t                   B                    = 0u;      // Block length (e.g. 16)
    uint32_t                   H                    = 0u;      // Hidden dim
    uint32_t                   group_size           = 16u;
    uint32_t                   stream_mode          = 2u;      // 0 = stream0 only, 1 = stream1 only, 2 = stream0 + stream1
    bool                       peer_first_order     = false;   // true on Rank 1 => peer + local (bit-identical r0 == r1!)
};

#if !defined(__HIP_DEVICE_COMPILE__)
[[nodiscard]] core::Status launch_dflash2_dyn_conv(
    const runtime::HipStream& stream,
    const DFlash2DynConvParams& params);

// FP64-accumulated CPU reference for k_dflash2_dyn_conv (Zone 1 / Layer 2 verification).
[[nodiscard]] core::Result<std::vector<float>> dflash2_dyn_conv_cpu_ref(
    std::span<const float> stream0_f32,
    std::span<const float> stream1_f32,
    std::span<const float> conv_base_f32,
    std::span<const float> conv_delta_f32,
    uint32_t B,
    uint32_t H,
    uint32_t group_size,
    uint32_t stream_mode = 2u);
#endif // !defined(__HIP_DEVICE_COMPILE__)

struct DFlash2SelectorScoreParams {
    const kernels::VTopKRow*   unary_vtopk_dev   = nullptr; // [n_slots] unary top-K candidates
    const float*               selector_proj_f32 = nullptr; // [n_slots, R] FP32 hidden projection p_t
    const uint16_t*            pred_codebook_dev = nullptr; // [V, R] BF16 or F16 (host-mapped or VRAM)
    const uint16_t*            succ_codebook_dev = nullptr; // [V, R] BF16 or F16 (host-mapped or VRAM)
    float*                     scores_out_f32    = nullptr; // [n_slots, K, K] FP32 transition scores
    const runtime::StepParams* step_params_dev   = nullptr; // Optional: reads anchor_token from seq_id
    int32_t                    anchor_token      = 0;       // Fallback when step_params_dev == nullptr
    uint32_t                   n_slots           = 0u;      // Draft slots = B - 1
    uint32_t                   top_k             = 16u;     // K
    uint32_t                   rank              = 0u;      // R
    uint32_t                   vocab_size        = 0u;      // V
    bool                       codebook_is_bf16  = true;    // true => BF16, false => F16
};

#if !defined(__HIP_DEVICE_COMPILE__)
[[nodiscard]] core::Status launch_dflash2_selector_score(
    const runtime::HipStream& stream,
    const DFlash2SelectorScoreParams& params);

// FP64-accumulated CPU reference for k_dflash2_selector_score (Zone 1 / Layer 2 verification).
[[nodiscard]] core::Result<std::vector<float>> dflash2_selector_score_cpu_ref(
    std::span<const kernels::VTopKRow> unary_vtopk,
    std::span<const float> selector_proj_f32,
    std::span<const uint16_t> pred_codebook,
    std::span<const uint16_t> succ_codebook,
    int32_t anchor_token,
    uint32_t top_k,
    uint32_t rank,
    uint32_t vocab_size,
    bool codebook_is_bf16 = true);

// ---------------------------------------------------------------------------
// 3. DFlash2Drafter — Clean-Room GPU Block-Diffusion Drafter (ADR-0006)
// ---------------------------------------------------------------------------
struct DFlash2TpLmHeadRank {
    int                       device_id    = 0;
    kernels::WeightTensor     W_lm_head{};
    uint32_t                  vocab_offset = 0u;
    const runtime::HipStream* stream       = nullptr;
};

struct DFlash2TpRankConfig {
    uint32_t                  rank          = 0u;
    int                       device_id     = 0;
    runtime::VramArena*       vram_arena    = nullptr;
    kernels::WeightTensor     shared_token_embd{};
    kernels::WeightTensor     shared_lm_head{};
    uint32_t                  vocab_offset  = 0u;
    const runtime::HipStream* stream        = nullptr;
    std::vector<const void*>  tap_bufs_dev;
    std::vector<const void*>  header_tap_bufs_dev;
};

struct DFlash2LoadConfig {
    std::filesystem::path   draft_path;
    int                     device_id                  = 0;
    runtime::VramArena*     vram_arena                 = nullptr; // Optional target VramArena::DynamicPool to lease from
    kernels::WeightTensor   shared_token_embd{};                  // Borrowed target token_embd.weight (0 MiB dup VRAM!)
    kernels::WeightTensor   shared_lm_head{};                     // Borrowed target output.weight (0 MiB dup VRAM!)
    std::vector<DFlash2TpLmHeadRank> tp_lm_head_ranks;            // Optional multi-rank split-row LM head for TP>=2!
    bool                    tp_shard_body              = false;   // Optional TP-sharded multi-layer drafter body across N ranks
    runtime::TpWorld*       tp_world                   = nullptr; // Borrowed target TpWorld when tp_shard_body == true
    std::vector<DFlash2TpRankConfig> tp_ranks;                    // Per-rank arenas, streams, shared embeddings/LM head & tap buffers
    float                   lm_logit_scale             = 1.0f;
    float                   lm_logit_softcap           = 0.0f;
    bool                    selector_codebooks_in_vram = false;   // Default false: 0 MiB VRAM via HipPinnedBuffer!
    bool                    host_fc_weight             = false;   // Tight-VRAM (WP 1C.4): keep fc.weight in pinned host RAM (0 MiB VRAM!)
    void*                   fc_stage_vram_ptr          = nullptr; // Optional idle VRAM slot (prefill_slab) for tail-overlapped W_fc H2D
    uint64_t                fc_stage_vram_bytes        = 0u;
    uint32_t                max_ingest_tokens          = 512u;    // Chunk cap for prefill tap ingestion (128 in tight-VRAM mode, 512 default)
    bool                    evict_for_prefill_enabled  = true;    // Keep pinned host weight shadow for DynamicPool eviction
    bool                    enable_graphs              = true;
    kernels::RopeMode       rope_mode                  = kernels::RopeMode::NeoX;
    bool                    apply_embed_norm           = false;
    std::vector<int32_t>    draft_to_target_vocab;                // Optional compact draft-vocab ID mapping
};

struct DFlash2Stats {
    uint64_t propose_calls          = 0u;
    uint64_t context_tokens_ingested = 0u;
    uint64_t evictions              = 0u;
    uint64_t restorations           = 0u;
    uint64_t graph_hits             = 0u;
    uint64_t graph_captures         = 0u;
    uint64_t graph_direct_launches  = 0u;
    uint64_t weights_vram_bytes     = 0u;
    uint64_t workspace_vram_bytes   = 0u;
    uint64_t host_codebook_bytes    = 0u;
    uint64_t host_fc_bytes          = 0u;
};

class DFlash2Drafter final : public IDrafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter() override = default;

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Estimates exact per-rank DynamicPool bytes needed for weights + workspace slabs (for sizing target's arena).
    // When tp_shard == true && world_size >= 2, returns the conservative per-rank sharded footprint.
    [[nodiscard]] static core::Result<uint64_t> estimate_required_dynamic_pool_bytes(
        const std::filesystem::path& draft_path,
        uint32_t world_size = 1u,
        bool tp_shard = false,
        bool host_fc_weight = false,
        uint32_t max_ingest_tokens = 512u);

    [[nodiscard]] core::Status load(const DFlash2LoadConfig& cfg);

    // IDrafter contract
    void reset_state() noexcept override;

    [[nodiscard]] std::span<const uint32_t> target_tap_layers() const noexcept override {
        return resolved_tap_layers_;
    }

    [[nodiscard]] uint32_t tap_tail_window() const noexcept override {
        return (spec_.sliding_window > 0u) ? spec_.sliding_window : 2048u;
    }

    [[nodiscard]] core::Status ingest_taps(
        const runtime::HipStream& stream,
        const void* const* tap_ptrs_dev,
        uint32_t n_taps,
        uint32_t n_tokens,
        const int32_t* accepted_slots_opt = nullptr) override;

    [[nodiscard]] core::Status propose_tree(
        const runtime::HipStream& stream,
        int32_t anchor_token,
        const void* tapped_hidden_dev,
        const TreeConfig& cfg,
        DraftTree& out_tree) override;

    [[nodiscard]] core::Status commit_accepted(
        std::span<const int32_t> accepted_tokens,
        std::span<const int32_t> accepted_slots) override;

    [[nodiscard]] core::Status evict_for_prefill() override;

    [[nodiscard]] core::Status restore_after_prefill(
        const runtime::HipStream& stream,
        runtime::VramArena& arena) override;

    [[nodiscard]] bool     is_evicted() const noexcept override { return evicted_; }
    [[nodiscard]] uint64_t resident_vram_bytes() const noexcept override;

    [[nodiscard]] const void* host_fc_src_ptr() const noexcept override;
    [[nodiscard]] void*       host_fc_stage_dst_ptr() const noexcept override;
    [[nodiscard]] uint64_t    host_fc_bytes() const noexcept override;
    void                      set_fc_staged_ready(bool ready) noexcept override;
    void                      set_fc_staged_ptr(void* dev_ptr) noexcept override;

    void set_graphs_enabled(bool enabled) noexcept override;
    void reset_graphs() noexcept override;

    [[nodiscard]] const DFlash2Spec& spec() const noexcept { return spec_; }
    [[nodiscard]] DFlash2Stats       stats() const noexcept;
    [[nodiscard]] bool               loaded() const noexcept { return loaded_; }
    [[nodiscard]] uint32_t           context_len() const noexcept { return ctx_len_; }
    [[nodiscard]] bool               is_tp_sharded() const noexcept { return tp_shard_active_; }
    [[nodiscard]] uint32_t           tp_world_size() const noexcept { return tp_shard_active_ ? tp_world_size_ : 1u; }

private:
    struct TensorSpan {
        uint64_t         offset      = 0u;
        uint32_t         rows        = 0u;
        uint32_t         cols        = 0u;
        kernels::QuantId quant       = kernels::QuantId::Unknown;
        float            fp8_w_scale = 1.0f;
        bool             present     = false;
    };

    struct LayerLayout {
        uint64_t   attn_norm_off      = 0u;
        uint64_t   q_norm_off         = 0u;
        uint64_t   k_norm_off         = 0u;
        uint64_t   ffn_norm_off       = 0u;
        uint64_t   attn_conv_base_off = 0u;
        uint64_t   ffn_conv_base_off  = 0u;
        bool       has_q_norm         = false;
        bool       has_k_norm         = false;
        bool       has_attn_conv      = false;
        bool       has_ffn_conv       = false;
        TensorSpan W_q{};
        TensorSpan W_k{};
        TensorSpan W_v{};
        TensorSpan W_o{};
        TensorSpan W_attn_conv_proj{};
        TensorSpan W_ffn_gate{};
        TensorSpan W_ffn_up{};
        TensorSpan W_ffn_down{};
        TensorSpan W_ffn_conv_proj{};
    };

    struct LayerRuntimePtrs {
        const float*          attn_norm_w     = nullptr;
        const float*          q_norm_w        = nullptr;
        const float*          k_norm_w        = nullptr;
        const float*          ffn_norm_w      = nullptr;
        const float*          attn_conv_base  = nullptr;
        const float*          ffn_conv_base   = nullptr;
        kernels::WeightTensor W_q{};
        kernels::WeightTensor W_k{};
        kernels::WeightTensor W_v{};
        kernels::WeightTensor W_o{};
        kernels::WeightTensor W_attn_conv_proj{};
        kernels::WeightTensor W_ffn_gate{};
        kernels::WeightTensor W_ffn_up{};
        kernels::WeightTensor W_ffn_down{};
        kernels::WeightTensor W_ffn_conv_proj{};
        void*                 k_pool_dev      = nullptr;
        void*                 v_pool_dev      = nullptr;
    };

    struct TpShardRank {
        uint32_t                      rank                  = 0u;
        int                           device_id             = 0;
        runtime::VramArena            owned_arena{};
        runtime::VramArena*           active_arena          = nullptr;
        const runtime::HipStream*     stream                = nullptr;
        kernels::WeightTensor         shared_token_embd{};
        kernels::WeightTensor         shared_lm_head{};
        uint32_t                      vocab_offset          = 0u;
        std::vector<const void*>      tap_bufs_dev;
        std::vector<const void*>      header_tap_bufs_dev;

        runtime::ShardRange           fc_col_shard{};
        runtime::RankKvHeadAssignment kv_assign{};
        runtime::ShardRange           ffn_shard{};
        runtime::ShardRange           conv_row_shard{};
        runtime::ShardRange           standalone_head_shard{};

        runtime::DynamicLease         weights_lease{};
        runtime::DynamicLease         workspace_lease{};
        runtime::HipPinnedBuffer      weights_shadow_pinned{};
        uint64_t                      weights_slab_bytes    = 0u;
        uint64_t                      workspace_slab_bytes  = 0u;

        TensorSpan                    fc_span{};
        uint64_t                      enc_output_norm_off   = 0u;
        uint64_t                      output_norm_off       = 0u;
        TensorSpan                    selector_hidden_span{};
        TensorSpan                    standalone_embd_span{};
        TensorSpan                    standalone_head_span{};
        std::vector<LayerLayout>      layer_layouts;

        kernels::WeightTensor         W_fc{};
        const float*                  enc_output_norm_w     = nullptr;
        const float*                  output_norm_w         = nullptr;
        kernels::WeightTensor         W_selector_hidden{};
        kernels::WeightTensor         W_embd_active{};
        kernels::WeightTensor         W_lm_head_active{};
        std::vector<LayerRuntimePtrs> layers;

        uint64_t                      kv_pool_bytes_per_layer = 0u;
        int32_t*                      bt_dev                  = nullptr;
        int32_t*                      block_tokens_dev        = nullptr;
        int32_t*                      ingest_slots_dev        = nullptr;
        void*                         concat_taps_f16         = nullptr;
        float*                        ctx_f32                 = nullptr;
        void*                         ctx_norm_f16            = nullptr;
        float*                        res_a_f32               = nullptr;
        float*                        res_b_f32               = nullptr;
        void*                         h_norm_f16              = nullptr;
        void*                         h_conv_f16              = nullptr;
        void*                         q_f16                   = nullptr;
        void*                         k_f16                   = nullptr;
        void*                         v_f16                   = nullptr;
        void*                         attn_out_f16            = nullptr;
        float*                        branch_f32              = nullptr;
        void*                         ffn_hidden_f16          = nullptr;
        float*                        conv_delta_f32          = nullptr;
        float*                        conv_delta_local_f32    = nullptr;
        float*                        draft_logits_f32        = nullptr;
        float*                        selector_proj_f32       = nullptr;
        void*                         gemm_scratch            = nullptr;
        size_t                        gemm_scratch_b          = 0u;
        void*                         fa2_scratch             = nullptr;
        size_t                        fa2_scratch_b           = 0u;
        void*                         vtopk_scratch           = nullptr;
        size_t                        vtopk_scratch_b         = 0u;

        runtime::StepParamsBuffer     step_params{};
        runtime::StepParamsBuffer     ingest_step_params{};
        runtime::HipPinnedBuffer      ingest_meta_pinned{};
        runtime::GraphCache           graph_cache{};

        // Persistent uncached BAR1 P2P buffers (allocated only for physical TP=2 P2P, < 0.9 MiB/rank)
        runtime::HipDeviceBuffer      draft_peer_inbox_buf[2]{};
        runtime::HipDeviceBuffer      ingest_peer_inbox_buf[2]{};
        runtime::HipDeviceBuffer      peer_signal_buf{};
        uint64_t*                     draft_signal_dev   = nullptr;
        uint32_t*                     draft_counter_dev  = nullptr;
        uint64_t*                     ingest_signal_dev  = nullptr;
        uint32_t*                     ingest_counter_dev = nullptr;
    };

    void bind_weight_pointers(uint8_t* base) noexcept;
    void bind_workspace_pointers(uint8_t* base) noexcept;
    void bind_tp_rank_weight_pointers(TpShardRank& rk, uint8_t* base) noexcept;
    void bind_tp_rank_workspace_pointers(TpShardRank& rk, uint8_t* base) noexcept;
    [[nodiscard]] core::Status init_workspace_static_tables(const runtime::HipStream* stream_opt);
    [[nodiscard]] core::Status init_tp_rank_static_tables(TpShardRank& rk, const runtime::HipStream* stream_opt);
    [[nodiscard]] core::Status load_tp_sharded(const core::GgufShardedModel& gguf, const core::IFileSystem& io);
    [[nodiscard]] core::Status ingest_taps_tp_sharded(
        const runtime::HipStream& stream,
        const void* const* tap_ptrs_dev,
        uint32_t n_taps,
        uint32_t n_tokens,
        const int32_t* accepted_slots_opt);
    [[nodiscard]] core::Status record_tp_ingest_rank_p2p(
        uint32_t r,
        runtime::HipStream& stream,
        const uint16_t* const* tap_table_dev,
        const int32_t* slots_dev,
        const runtime::StepParams* sp_dev,
        uint32_t chunk,
        uint32_t inbox_slot);
    [[nodiscard]] core::Status propose_tree_tp_sharded(
        const runtime::HipStream& stream,
        int32_t anchor_token,
        uint32_t B);
    [[nodiscard]] core::Status record_tp2_p2p_draft_rank(
        uint32_t r,
        runtime::HipStream& stream,
        uint32_t B,
        bool short_kv);
    [[nodiscard]] core::Status run_tp_generic_draft(uint32_t B, bool short_kv);
    [[nodiscard]] core::Status record_ingest_chunk(
        const runtime::HipStream& stream,
        const uint16_t* const* tap_table_dev,
        const int32_t* slots_dev,
        const runtime::StepParams* sp_dev,
        uint32_t chunk,
        uint32_t cursor,
        uint32_t pos_base);
    [[nodiscard]] core::Status record_draft_graph(
        const runtime::HipStream& stream,
        uint32_t B,
        bool include_head_tail = true,
        bool short_kv = false);
    [[nodiscard]] core::Status launch_tp_lm_head_and_selector(const runtime::HipStream& stream, uint32_t B);

    struct TpPeerLmState {
        int                       device_id       = 0;
        kernels::WeightTensor     W_lm_head{};
        uint32_t                  vocab_offset    = 0u;
        const runtime::HipStream* stream          = nullptr;
        runtime::HipDeviceBuffer  scratch_slab{};
        void*                     hidden_f16_dev  = nullptr;
        float*                    logits_f32_dev  = nullptr;
        void*                     gemm_scratch    = nullptr;
        size_t                    gemm_scratch_b  = 0u;
        void*                     vtopk_scratch   = nullptr;
        size_t                    vtopk_scratch_b = 0u;
        runtime::HipEvent         done_event{};
    };

    bool                          loaded_                 = false;
    bool                          evicted_                = false;
    DFlash2LoadConfig             cfg_{};
    DFlash2Spec                   spec_{};
    std::vector<uint32_t>         resolved_tap_layers_;

    // DynamicPool leasing (either borrowing target's VramArena or using owned_arena_)
    runtime::VramArena            owned_arena_{};
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    runtime::VramArena*           active_arena_           = nullptr;
#endif
    runtime::DynamicLease         weights_lease_{};
    runtime::DynamicLease         workspace_lease_{};
    runtime::HipPinnedBuffer      weights_shadow_pinned_{};
    runtime::HipPinnedBuffer      fc_weight_pinned_{};
    uint64_t                      fc_weight_bytes_        = 0u;
    bool                          host_fc_active_         = false;
    bool                          fc_staged_ready_        = false;
    uint32_t                      max_ingest_tokens_      = 512u;

    // Host-mapped (default, 0 MiB VRAM) or optional VRAM selector codebooks
    runtime::HipPinnedBuffer      pred_codebook_pinned_{};
    runtime::HipPinnedBuffer      succ_codebook_pinned_{};
    runtime::HipDeviceBuffer      pred_codebook_vram_{};
    runtime::HipDeviceBuffer      succ_codebook_vram_{};
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    bool                          codebook_is_bf16_       = true;
#endif

    // Weight slab layout offsets
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint64_t                      weights_slab_bytes_     = 0u;
#endif
    uint64_t                      workspace_slab_bytes_   = 0u;
    TensorSpan                    fc_span_{};
    uint64_t                      enc_output_norm_off_    = 0u;
    uint64_t                      output_norm_off_        = 0u;
    TensorSpan                    selector_hidden_span_{};
    TensorSpan                    standalone_embd_span_{};
    TensorSpan                    standalone_head_span_{};
    std::vector<LayerLayout>      layer_layouts_;

    // Bound runtime pointers (updated cleanly on load & restore_after_prefill!)
    kernels::WeightTensor         W_fc_{};
    kernels::WeightTensor         W_fc_host_mapped_{};
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    kernels::WeightTensor         W_fc_staged_{};
#endif
    const float*                  enc_output_norm_w_      = nullptr;
    const float*                  output_norm_w_          = nullptr;
    kernels::WeightTensor         W_selector_hidden_{};
    kernels::WeightTensor         W_embd_active_{};
    kernels::WeightTensor         W_lm_head_active_{};
    std::vector<LayerRuntimePtrs> layers_;

    // Workspace pointers (inside workspace_lease_)
    uint64_t                      kv_pool_bytes_per_layer_ = 0u;
    uint32_t                      swa_ring_blocks_         = 0u;
    int32_t*                      bt_dev_                  = nullptr;
    int32_t*                      block_tokens_dev_        = nullptr;
    int32_t*                      ingest_slots_dev_        = nullptr;
    void*                         concat_taps_f16_         = nullptr;
    float*                        ctx_f32_                 = nullptr;
    void*                         ctx_norm_f16_            = nullptr;
    void*                         ingest_k_f16_            = nullptr;
    void*                         ingest_v_f16_            = nullptr;
    void*                         ingest_gemm_scratch_     = nullptr;
    size_t                        ingest_gemm_scratch_b_   = 0u;
    float*                        res_a_f32_               = nullptr;
    float*                        res_b_f32_               = nullptr;
    void*                         h_norm_f16_              = nullptr;
    void*                         h_conv_f16_              = nullptr;
    void*                         q_f16_                   = nullptr;
    void*                         k_f16_                   = nullptr;
    void*                         v_f16_                   = nullptr;
    void*                         attn_out_f16_            = nullptr;
    float*                        branch_f32_              = nullptr;
    void*                         ffn_hidden_f16_          = nullptr;
    float*                        conv_delta_f32_          = nullptr;
    float*                        draft_logits_f32_        = nullptr;
    float*                        selector_proj_f32_       = nullptr;
    void*                         gemm_scratch_            = nullptr;
    size_t                        gemm_scratch_b_          = 0u;
    void*                         fa2_scratch_             = nullptr;
    size_t                        fa2_scratch_b_           = 0u;
    void*                         vtopk_scratch_           = nullptr;
    size_t                        vtopk_scratch_b_         = 0u;

    // Static StepParams, CoherentMailbox, pinned readback & HIP Graph cache
    runtime::StepParamsBuffer     step_params_{};
    runtime::StepParamsBuffer     ingest_step_params_{};
    runtime::CoherentMailboxBuffer mailbox_{};
    runtime::HipPinnedBuffer      unary_vtopk_pinned_{};
    runtime::HipPinnedBuffer      selector_scores_pinned_{};
    runtime::HipPinnedBuffer      ingest_meta_pinned_{};
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint32_t                      ingest_meta_slot_        = 0u;
#endif
    runtime::HipPinnedBuffer      bt_staging_pinned_{};
    runtime::GraphCache           graph_cache_{};

    // Multi-rank TP>=2 split-row LM head state (0 MiB duplicate weight VRAM!)
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    bool                          tp_lm_active_            = false;
    uint32_t                      tp_rank0_vocab_offset_   = 0u;
#endif
    std::vector<TpPeerLmState>    tp_peer_lm_ranks_;
    runtime::HipEvent             tp_hidden_ready_event_{};
    runtime::HipPinnedBuffer      tp_vtopk_partials_pinned_{};
    runtime::HipPinnedBuffer      tp_vtopk_ptrs_pinned_{};

    // Multi-rank TP-sharded drafter body state (ADR-0011 WP 1C.2, n_layers >= 3)
    bool                          tp_shard_active_         = false;
    uint32_t                      tp_world_size_           = 1u;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    bool                          tp_p2p_active_           = false;
    bool                          tp_conv_sharded_         = false;
    uint64_t                      ingest_step_seq_         = 0u;
    runtime::TpWorld*             tp_world_                = nullptr;
#endif
    std::vector<TpShardRank>      tp_ranks_;
    runtime::HipPinnedBuffer      tp_conv_gather_pinned_{};

    uint32_t                      ctx_len_                 = 0u;
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
    uint64_t                      draft_step_seq_          = 0u;
#endif
    uint64_t                      propose_calls_           = 0u;
    uint64_t                      ctx_tokens_ingested_     = 0u;
    uint64_t                      evictions_               = 0u;
    uint64_t                      restorations_            = 0u;
    std::vector<CandidateSlot>    candidate_slots_scratch_;
};
#endif // !defined(__HIP_DEVICE_COMPILE__)

} // namespace valinor::engine::spec
