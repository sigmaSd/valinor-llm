#pragma once

#include "valinor/core/gguf.hpp"
#include "valinor/core/result.hpp"
#include "valinor/engine/bench/roofline_profiler.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kernels/weight_tensor.hpp"
#include "valinor/engine/kv/elastic_kv.hpp"
#include "valinor/engine/kv/kv_snapshot.hpp"
#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/engine/runtime/tp_world.hpp"
#include "valinor/engine/runtime/vram_allocator.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace valinor::engine {

namespace spec {
class GrammarMatcher;
}

// ---------------------------------------------------------------------------
// Architecture-Agnostic Model Specification & Load/Forward Contracts (ADR-0004, ADR-0008)
// ---------------------------------------------------------------------------
struct ModelSpec {
    std::string       architecture;
    std::string       model_name;
    uint32_t          n_layers            = 0;
    uint32_t          hidden_size         = 0;
    uint32_t          ffn_size            = 0;
    uint32_t          n_head_q            = 0;
    uint32_t          n_head_kv           = 0;
    uint32_t          head_dim            = 0;
    uint32_t          rope_dim            = 0;
    uint32_t          vocab_size          = 0;
    uint32_t          max_ctx             = 0;
    uint32_t          swa_window          = 0;
    std::vector<bool> sliding_window_pattern; // Length n_layers (true = SWA, false = Full)
    float             rms_eps             = 1e-5f;
    float             rope_freq_base      = 500000.0f;
    float             rope_freq_base_swa  = 500000.0f;
    float             logit_scale         = 1.0f;
    float             final_logit_softcap = 0.0f;
    LoopConfig        loop_config{};
    int32_t           bos_token_id        = 0;
    int32_t           eos_token_id        = 1;
};

struct SamplingConfig {
    float    temperature       = 0.0f; // <= 0.0 => exact deterministic greedy
    int32_t  top_k             = 0;
    float    top_p             = 1.0f;
    float    min_p             = 0.0f;
    float    typical_p         = 1.0f; // >= 1.0 => disabled
    float    repeat_penalty    = 1.0f;
    int32_t  repeat_last_n     = 64;   // 0 => disabled, -1 => full history, >0 => last N tokens
    float    presence_penalty  = 0.0f;
    float    frequency_penalty = 0.0f;
    uint64_t rng_seed          = 0;
    uint64_t rng_counter       = 0;
};

enum class DenseStreamDecodeMode : uint8_t {
    Auto         = 0, // Runtime default (benchmarked zero-spill winner)
    DirectMapped = 1, // Zero-copy PCIe reads from HipPinnedBuffer::device_ptr() (whole-model HIP Graph)
    AsyncStaging = 2, // Overlapped SDMA ping-pong H2D into DynamicPool staging slots + per-segment HIP Graphs
};

[[nodiscard]] inline std::string_view dense_stream_decode_mode_name(DenseStreamDecodeMode m) noexcept {
    switch (m) {
        case DenseStreamDecodeMode::Auto:         return "auto";
        case DenseStreamDecodeMode::DirectMapped: return "mapped";
        case DenseStreamDecodeMode::AsyncStaging: return "staged";
    }
    return "auto";
}

[[nodiscard]] inline std::optional<DenseStreamDecodeMode> parse_dense_stream_decode_mode(std::string_view s) noexcept {
    if (s == "auto") return DenseStreamDecodeMode::Auto;
    if (s == "mapped" || s == "direct" || s == "direct_mapped") return DenseStreamDecodeMode::DirectMapped;
    if (s == "staged" || s == "async" || s == "async_staging" || s == "pingpong") return DenseStreamDecodeMode::AsyncStaging;
    return std::nullopt;
}

struct EngineLoadConfig {
    std::filesystem::path model_path;
    runtime::WorldConfig  world               = runtime::WorldConfig::single_gpu(0);
    uint32_t              max_ctx             = 4096u;
    uint32_t              max_prefill_chunk   = 512u;
    uint32_t              max_parallel_slots  = 1u; // Pre-allocated concurrent slots in [1, 32] (ZERO mid-loop hipMalloc!)
    kernels::KvDtype      kv_k_dtype          = kernels::KvDtype::F16;
    kernels::KvDtype      kv_v_dtype          = kernels::KvDtype::F16;
    KvBackingMode         kv_backing          = KvBackingMode::Vram;
    bool                  enable_graphs       = true;
    bool                  capture_full_logits = false; // Opt-in raw full-vocab gather ONLY for --parity-check
    bool                  use_loop_override   = false;
    LoopConfig            loop_override{};
    std::filesystem::path loop_adapter_path;           // Optional standalone --loop-adapter GGUF
    std::optional<uint32_t>   loop_start_override;     // Optional partial override (merges with GGUF/adapter metadata)
    std::optional<uint32_t>   loop_end_override;
    std::optional<uint32_t>   loop_count_override;
    std::optional<uint32_t>   loop_max_count_override;
    std::optional<LoopKvMode> loop_kv_mode_override;
    std::vector<uint32_t> tap_layers;                  // Optional drafter hidden-state tap layers
    ILoRAHook*            lora_hook           = nullptr;
    uint64_t              dynamic_pool_bytes  = 2ull * 1024ull * 1024ull; // Borrowable DynamicPool slab (drafter/vision/staging)
    uint64_t              rank0_dynamic_pool_extra_bytes = 0ull;          // Extra DynamicPool bytes reserved on Rank 0 only (e.g. vision encoder)
    bool                  host_embed                 = false; // DENSE_HOST_STREAM: repacked token_embd in GPU-mapped pinned host RAM
    uint32_t              overflow_ffn_layers        = 0u;    // DENSE_HOST_STREAM: interleaved overflow FFN layer count
    DenseStreamDecodeMode dense_stream_decode_mode   = DenseStreamDecodeMode::Auto;
    bool                  ubatch_fit_nkv             = false; // Dynamically fit prefill ubatch to live n_kv bucket
    bool                  spec_skip_prefill_taps     = false; // Skip k_m_turn taps on non-tail prefill chunks
    uint32_t              spec_prefill_evict_tokens  = 0u;    // >0: evict drafter DynamicLease during prefills >= N tokens
    uint32_t              tp_q8_prefill_threshold    = 64u;   // >=N tokens uses symmetric Q8 prefill AllReduce (0 = disabled)
    bool                  gfx12_native_wmma          = false; // RDNA 4 (gfx12) native OCP FP8 WMMA prefill fast path (T >= 128)
    bool                  gfx12_tiled_act            = false; // RDNA 4 (gfx12) contiguous-tiled x_fp8 activation layout (WP 1D.2)
    uint64_t              moe_vram_expert_budget_bytes = std::numeric_limits<uint64_t>::max(); // UINT64_MAX => unlimited ALL-VRAM; 0 => 0 VRAM experts (100% host RAM); >0 => per-rank VRAM cap
    std::filesystem::path moe_ranking_path;                   // Optional sibling moe-cache-ranking*.bin for hot-expert VRAM prioritization
    kv::ElasticKvConfig   elastic_kv{};                       // Opt-in near/far KV precision tiering (default enabled = false, 0 overhead)
};

struct ImageEmbeddingSpan {
    uint32_t                  token_offset = 0u; // Start index in the prompt token stream
    uint32_t                  n_tokens     = 0u; // Number of consecutive vision patch tokens
    std::span<const uint16_t> fp16_data;         // [n_tokens * hidden_size] FP16 host embeddings
};

struct ForwardRequest {
    uint32_t                           seq_id           = 0;
    std::span<const int32_t>           tokens;
    SamplingConfig                     sampling{};
    bool                               capture_taps     = false;
    bool                               use_prefix_cache = true;
    std::span<const uint32_t>          grammar_bitmask;            // Optional packed allowed-token bitmask
    std::span<const int32_t>           history_tokens;             // Optional recent tokens for penalties
    std::span<const ImageEmbeddingSpan> image_embeddings;          // Optional multimodal FP16 embeddings (prefill)
    std::span<const int32_t>           speculative_header_tokens;  // Optional pre-TTFT hidden header chain verified causally in final prefill chunk
    // Optional prefill progress callback: (cached_tokens, processed_new_tokens, total_new_tokens, elapsed_ms).
    // Zero overhead when empty (e.g. --bench).
    std::function<void(uint32_t, uint32_t, uint32_t, double)> on_prefill_progress;
};

struct StepOutput {
    uint32_t                                                    accepted_count = 0;
    std::array<int32_t, runtime::CoherentMailbox::kMaxAcceptedTokens> accepted_tokens{};
    std::array<int32_t, runtime::CoherentMailbox::kMaxAcceptedTokens> accepted_slots{};
    int32_t                                                     next_token            = -1;
    uint32_t                                                    prefix_matched_tokens = 0;
    uint32_t                                                    prefilled_tokens      = 0;
    uint32_t                                                    seq_len_after         = 0;
    uint64_t                                                    step_seq              = 0;
};

struct BatchDecodeItem {
    uint32_t                  seq_id           = 0;
    int32_t                   token_id         = 0;
    SamplingConfig            sampling{};
    std::span<const uint32_t> grammar_bitmask; // Optional per-slot allowed-token bitmask
    std::span<const int32_t>  history_tokens;  // Optional per-slot recent tokens for penalties
    bool                      use_prefix_cache = true;
};

struct BatchDecodeRequest {
    std::span<const BatchDecodeItem> items;
};

struct BatchDecodeOutput {
    std::vector<int32_t>  next_tokens;
    std::vector<uint32_t> seq_lens_after;
    uint64_t              step_seq = 0;
};

struct PrefillSliceRequest {
    uint32_t                           seq_id           = 0;
    std::span<const int32_t>           full_prompt_tokens;
    uint32_t                           cursor           = 0;    // Starting token index into full_prompt_tokens
    uint32_t                           max_slice_tokens = 512u; // 0 => full remaining prompt
    SamplingConfig                     sampling{};
    bool                               capture_taps     = false;
    bool                               use_prefix_cache = true;
    std::span<const uint32_t>          grammar_bitmask;
    std::span<const int32_t>           history_tokens;
    std::span<const ImageEmbeddingSpan> image_embeddings;          // Optional multimodal FP16 embeddings
    std::span<const int32_t>           speculative_header_tokens;  // Optional pre-TTFT hidden header chain verified causally in final chunk
};

struct PrefillSliceOutput {
    uint32_t new_cursor            = 0;
    uint32_t prefix_matched_tokens = 0;
    uint32_t prefilled_tokens      = 0;
    bool     completed             = false;
    int32_t  next_token            = -1;
    uint32_t accepted_count        = 0;
    std::array<int32_t, runtime::CoherentMailbox::kMaxAcceptedTokens> accepted_tokens{};
    uint32_t seq_len_after         = 0;
    uint64_t step_seq              = 0;
};

struct RunnerTelemetry {
    uint64_t                           prefill_tokens_total      = 0;
    uint64_t                           decode_steps_total        = 0;
    uint64_t                           prefix_reused_tokens_total = 0;
    uint64_t                           swa_blocks_recycled_total = 0;
    uint64_t                           graph_hits                = 0;
    uint64_t                           graph_misses              = 0;
    uint64_t                           graph_captures            = 0;
    uint64_t                           graph_direct_launches     = 0;
    uint64_t                           hot_loop_violations       = 0;
    uint64_t                           spec_steps                 = 0;
    uint64_t                           spec_accepted_tokens       = 0;
    uint64_t                           spec_drafted_tokens        = 0; // Draft tokens proposed (excluding anchor/bonus)
    uint64_t                           spec_accepted_draft_tokens = 0; // Proposed draft tokens accepted (<= spec_drafted_tokens)
    uint64_t                           spec_spine_accepts         = 0; // Primary DFS spine -> k_kv_compact_tail skipped!
    uint64_t                           spec_side_branch_accepts  = 0; // Side branch -> k_kv_compact_tail invoked!
    uint64_t                           kv_compact_launches       = 0;
    uint32_t                           kv_blocks_used            = 0;
    uint32_t                           kv_blocks_total           = 0;
    uint32_t                           kv_blocks_reclaimable     = 0;
    uint64_t                           batched_decode_steps_total = 0;
    uint64_t                           prompt_cache_entries      = 0;
    uint64_t                           prompt_cache_hits         = 0;
    uint64_t                           prompt_cache_evictions    = 0;
    bool                               host_embed_active         = false;
    uint32_t                           overflow_ffn_layer_count  = 0;
    uint32_t                           dense_staging_slots       = 0;
    uint64_t                           dense_stream_h2d_bytes    = 0;
    uint64_t                           dense_stream_h2d_transfers = 0;
    uint64_t                           in_engine_h2d_timed_transfers = 0;
    uint64_t                           in_engine_h2d_timed_bytes     = 0;
    double                             in_engine_h2d_timed_ms        = 0.0;
    double                             in_engine_h2d_transfer_gbps   = 0.0;
    uint64_t                           in_engine_h2d_ffn_transfers   = 0;
    uint64_t                           in_engine_h2d_ffn_bytes       = 0;
    double                             in_engine_h2d_ffn_ms          = 0.0;
    double                             in_engine_h2d_ffn_gbps        = 0.0;
    uint64_t                           in_engine_h2d_fc_transfers    = 0;
    uint64_t                           in_engine_h2d_fc_bytes        = 0;
    double                             in_engine_h2d_fc_ms           = 0.0;
    double                             in_engine_h2d_fc_gbps         = 0.0;
    uint64_t                           prefill_taps_skipped_chunks = 0;
    uint64_t                           ubatch_fit_invocations    = 0;
    uint32_t                           last_prefill_nkv_bucket   = 0;
    uint32_t                           last_prefill_fitted_ubatch = 0;
    uint64_t                           spec_prefill_evict_cycles = 0;
    uint32_t                           moe_vram_experts          = 0;
    uint32_t                           moe_host_experts          = 0;
    uint64_t                           elastic_kv_blocks_downquantized = 0;
    uint64_t                           elastic_kv_bytes_saved          = 0;
    uint64_t                           elastic_kv_pressure_events      = 0;
    uint32_t                           elastic_kv_active_far_blocks    = 0;
    runtime::TpAllReduceStats          tp_allreduce{};
    std::vector<runtime::VramTelemetry> rank_vram;

    [[nodiscard]] double spec_tok_per_update() const noexcept {
        return (spec_steps > 0u)
                   ? (static_cast<double>(spec_accepted_tokens) / static_cast<double>(spec_steps))
                   : 0.0;
    }
};

// ---------------------------------------------------------------------------
// IModelRunner — Explicit Static Model Runner Contract (ADR-0004, ADR-0008)
// ---------------------------------------------------------------------------
class IModelRunner {
public:
    virtual ~IModelRunner() = default;

    [[nodiscard]] virtual core::Status load(const EngineLoadConfig& cfg) = 0;

    [[nodiscard]] virtual core::Result<StepOutput> prefill(const ForwardRequest& req) = 0;

    [[nodiscard]] virtual core::Result<StepOutput> decode_step(const ForwardRequest& req) = 0;

    // Batched multi-slot decode across B = 1..32 sequences in a single forward pass.
    // Default implementation provides a clean sequential fallback for CPU/mock runners.
    [[nodiscard]] virtual core::Result<BatchDecodeOutput> decode_batch(const BatchDecodeRequest& req) {
        BatchDecodeOutput out;
        out.next_tokens.reserve(req.items.size());
        out.seq_lens_after.reserve(req.items.size());
        for (const auto& item : req.items) {
            ForwardRequest f{};
            f.seq_id           = item.seq_id;
            const int32_t tok  = item.token_id;
            f.tokens           = std::span<const int32_t>(&tok, 1);
            f.sampling         = item.sampling;
            f.capture_taps     = false;
            f.use_prefix_cache = false;
            f.grammar_bitmask  = item.grammar_bitmask;
            f.history_tokens   = item.history_tokens;
            auto step = decode_step(f);
            if (!step.ok()) {
                return step.status();
            }
            out.next_tokens.push_back(step.value().next_token);
            out.seq_lens_after.push_back(step.value().seq_len_after);
            out.step_seq = step.value().step_seq;
        }
        return out;
    }

    // Bounded chunked prefill slice for prefill/decode interleaving (--decode-deadline-ms).
    // Default implementation executes full prefill in one call; GPU runners override for true chunked slicing.
    [[nodiscard]] virtual core::Result<PrefillSliceOutput> prefill_slice(const PrefillSliceRequest& req) {
        if (req.full_prompt_tokens.empty()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "prefill_slice: empty prompt");
        }
        ForwardRequest f{};
        f.seq_id           = req.seq_id;
        f.tokens           = req.full_prompt_tokens;
        f.sampling         = req.sampling;
        f.capture_taps     = req.capture_taps;
        f.use_prefix_cache = req.use_prefix_cache;
        f.grammar_bitmask  = req.grammar_bitmask;
        f.history_tokens   = req.history_tokens;
        f.image_embeddings = req.image_embeddings;
        auto res = prefill(f);
        if (!res.ok()) {
            return res.status();
        }
        PrefillSliceOutput out{};
        out.new_cursor            = static_cast<uint32_t>(req.full_prompt_tokens.size());
        out.prefix_matched_tokens = res.value().prefix_matched_tokens;
        out.prefilled_tokens      = res.value().prefilled_tokens;
        out.completed             = true;
        out.next_token            = res.value().next_token;
        out.seq_len_after         = res.value().seq_len_after;
        out.step_seq              = res.value().step_seq;
        return out;
    }

    [[nodiscard]] virtual core::Result<StepOutput> verify_tree(
        uint32_t seq_id,
        const DraftTree& tree,
        const SamplingConfig& sampling,
        bool capture_taps = false) = 0;

    [[nodiscard]] virtual core::Result<StepOutput> verify_tree_with_constraints(
        uint32_t seq_id,
        const DraftTree& tree,
        const SamplingConfig& sampling,
        bool capture_taps,
        std::span<const uint32_t> /*grammar_bitmask*/,
        std::span<const int32_t> /*history_tokens*/) {
        return verify_tree(seq_id, tree, sampling, capture_taps);
    }

    [[nodiscard]] virtual core::Result<std::vector<float>> get_last_logits_f32() const = 0;

    // On-demand full-vocab logit gather (e.g. per-slot CpuFallbackSampler).
    [[nodiscard]] virtual core::Result<std::vector<float>> fetch_current_logits_f32(uint32_t /*T_lm*/ = 1u) {
        return get_last_logits_f32();
    }

    struct SimpleGenerateOptions {
        uint32_t                     seq_id           = 0u;
        std::span<const int32_t>     prompt_tokens;
        uint32_t                     max_tokens       = 16u;
        SamplingConfig               sampling{};
        bool                         use_prefix_cache = true;
        bool                         stop_on_eos      = false;
        std::function<bool(int32_t)> on_token;
    };

    struct SimpleGenerateResult {
        std::vector<int32_t> tokens;
        uint32_t             prefix_matched_tokens = 0u;
        uint32_t             prefilled_tokens      = 0u;
        bool                 stopped_on_grammar    = false;
        bool                 stopped_on_eos        = false;
        bool                 stopped_by_callback   = false;
    };

    // High-level generation hook supporting drafter + grammar + prefix caching (overridden by GPU runners).
    [[nodiscard]] virtual core::Result<SimpleGenerateResult> generate_simple(const SimpleGenerateOptions& /*opts*/) {
        return core::Status::Error(core::ErrorCode::UnsupportedHardware, "generate_simple not implemented");
    }

    // Architecture-agnostic GPU runner control & drafter attachment hooks
    [[nodiscard]] virtual bool is_gpu_runner() const noexcept { return false; }
    virtual void set_grammar_matcher(spec::GrammarMatcher* /*grammar*/) noexcept {}
    [[nodiscard]] virtual spec::GrammarMatcher* grammar_matcher() const noexcept { return nullptr; }
    virtual void set_gemm_split_k_override(uint32_t /*split_k*/) noexcept {}
    [[nodiscard]] virtual uint32_t gemm_split_k_override() const noexcept { return 0u; }
    virtual void set_tp_q8_prefill_threshold(uint32_t /*threshold*/) noexcept {}
    [[nodiscard]] virtual uint32_t tp_q8_prefill_threshold() const noexcept { return 64u; }
    [[nodiscard]] virtual runtime::VramArena* rank_arena_ptr(uint32_t /*rank*/ = 0u) noexcept { return nullptr; }
    [[nodiscard]] virtual const runtime::HipStream* rank_stream_ptr(uint32_t /*rank*/ = 0u) const noexcept { return nullptr; }
    [[nodiscard]] virtual runtime::TpWorld* tp_world_ptr() noexcept { return nullptr; }
    [[nodiscard]] virtual kernels::WeightTensor shared_token_embd_tensor(uint32_t /*rank*/ = 0u) const noexcept { return {}; }
    [[nodiscard]] virtual kernels::WeightTensor shared_lm_head_tensor(uint32_t /*rank*/ = 0u) const noexcept { return {}; }
    [[nodiscard]] virtual uint32_t shared_lm_head_vocab_offset(uint32_t /*rank*/ = 0u) const noexcept { return 0u; }
    [[nodiscard]] virtual std::vector<const void*> tap_buffers_dev(uint32_t /*rank*/ = 0u) const { return {}; }
    [[nodiscard]] virtual std::vector<const void*> header_tap_buffers_dev(uint32_t /*rank*/ = 0u) const { return {}; }
    [[nodiscard]] virtual void* decode_staging_slab_dev(uint32_t /*rank*/ = 0u) const noexcept { return nullptr; }
    [[nodiscard]] virtual uint64_t decode_staging_slab_bytes(uint32_t /*rank*/ = 0u) const noexcept { return 0u; }
    [[nodiscard]] virtual uint64_t prefill_tap_pinned_bytes(uint32_t /*rank*/ = 0u) const noexcept { return 0u; }

    virtual void reset_graphs() noexcept = 0;
    virtual void clear_kv() noexcept = 0;
    virtual void clear_prefix_cache() noexcept {}
    virtual void free_seq(uint32_t seq_id) noexcept = 0;
    virtual void set_graphs_enabled(bool enabled) noexcept = 0;
    virtual void set_kernel_toggles(
        bool /*disable_fusion*/,
        bool /*dense_f16*/,
        bool /*wres_fuse*/,
        bool /*moe_shadow_patch*/) noexcept {}
    [[nodiscard]] virtual core::Status set_loop_count(uint32_t loop_count) {
        (void)loop_count;
        return core::Status::Ok();
    }

    // Optional control-plane hooks (implemented by GPU runners and mock CPU runners)
    virtual void set_drafter(IDrafter* /*drafter*/) noexcept {}
    [[nodiscard]] virtual IDrafter* drafter() const noexcept { return nullptr; }
    virtual void set_tree_config(const TreeConfig& /*cfg*/) noexcept {}
    [[nodiscard]] virtual const TreeConfig& tree_config() const noexcept {
        static const TreeConfig kDefault{};
        return kDefault;
    }
    virtual void set_profile_roofline(bool /*enabled*/) {}
    [[nodiscard]] virtual bool profile_roofline_enabled() const noexcept { return false; }
    virtual void reset_roofline_profile() noexcept {}
    [[nodiscard]] virtual bench::RooflineProfiler* roofline_profiler_ptr() noexcept { return nullptr; }
    [[nodiscard]] virtual std::optional<bench::RooflineSnapshot> roofline_snapshot() const {
        return std::nullopt;
    }
    virtual void set_dma_timing_enabled(bool /*enabled*/) noexcept {}
    [[nodiscard]] virtual bool dma_timing_enabled() const noexcept { return false; }
    virtual void reset_dma_timing() noexcept {}
    virtual void flush_dma_timing(bool /*wait_all*/ = false) noexcept {}
    [[nodiscard]] virtual uint64_t total_active_weight_bytes() const noexcept { return 0u; }
    [[nodiscard]] virtual uint64_t layer_weight_bytes() const noexcept { return 0u; }
    [[nodiscard]] virtual uint64_t layer_param_count() const noexcept { return 0u; }
    [[nodiscard]] virtual bool     all_fp8_w_scales_finite() const noexcept { return true; }
    [[nodiscard]] virtual kernels::KvDtype kv_k_dtype() const noexcept { return kernels::KvDtype::F16; }
    [[nodiscard]] virtual kernels::KvDtype kv_v_dtype() const noexcept { return kernels::KvDtype::F16; }
    [[nodiscard]] virtual double peak_gddr_bandwidth_gbps() const noexcept { return 0.0; }
    virtual void set_peak_gddr_bandwidth_gbps(double /*gbps*/) noexcept {}
    [[nodiscard]] virtual uint32_t max_parallel_slots() const noexcept { return 1u; }
    [[nodiscard]] virtual int rank_device_id(uint32_t /*rank*/) const noexcept { return 0; }
    [[nodiscard]] virtual core::Status flush_deferred_drafter_work(
        uint32_t /*seq_id*/,
        bool /*force_sync*/ = false) {
        return core::Status::Ok();
    }
    [[nodiscard]] virtual core::Result<StepOutput> speculative_step(
        uint32_t /*seq_id*/,
        int32_t /*anchor_token*/,
        const SamplingConfig& /*sampling*/,
        std::span<const int32_t> /*history_tokens*/ = {}) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedHardware, "speculative_step not implemented");
    }

    // Optional zero-drafter pre-TTFT speculative verification for hidden parser headers:
    // verifies a compact header tree while keeping deferred prefill taps & drafter restore
    // untouched until the first visible token streams.
    [[nodiscard]] virtual bool can_run_pre_ttft_header_step(uint32_t /*seq_id*/) const noexcept {
        return false;
    }
    [[nodiscard]] virtual core::Result<StepOutput> speculative_header_step(
        uint32_t /*seq_id*/,
        const DraftTree& /*header_tree*/,
        const SamplingConfig& /*sampling*/,
        std::span<const int32_t> /*history_tokens*/ = {}) {
        return core::Status::Error(
            core::ErrorCode::UnsupportedHardware, "speculative_header_step not implemented");
    }

    // Block-level KV snapshot export/import for --cache-ram, --cache-disk & prompt learning (WP 1B.4).
    virtual void set_active_lora_fingerprint(uint64_t /*fingerprint*/) noexcept {}
    [[nodiscard]] virtual uint64_t active_lora_fingerprint() const noexcept { return 0ull; }
    [[nodiscard]] virtual kv::KvCacheFingerprint kv_cache_fingerprint() const {
        return kv::KvCacheFingerprint{};
    }
    [[nodiscard]] virtual uint32_t match_vram_prefix_tokens(std::span<const int32_t> /*tokens*/) const {
        return 0u;
    }
    [[nodiscard]] virtual core::Result<kv::KvPrefixSnapshot> export_prefix_kv(
        uint32_t /*seq_id*/,
        std::span<const int32_t> /*tokens*/) {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "export_prefix_kv not implemented");
    }
    // Exports a single block-aligned KV snapshot for `tokens`, optionally extending the
    // SWA block range back to cover the SWA window ending at `min_swa_prefix_tokens`
    // (when those ring slots are still intact) so one snapshot serves both prompt replay
    // and full-turn continuation without duplicating full-attention layers.
    [[nodiscard]] virtual core::Result<kv::KvPrefixSnapshot> export_prefix_kv_with_swa_floor(
        uint32_t seq_id,
        std::span<const int32_t> tokens,
        uint32_t /*min_swa_prefix_tokens*/) {
        return export_prefix_kv(seq_id, tokens);
    }
    [[nodiscard]] virtual core::Status import_prefix_kv(
        const kv::KvPrefixSnapshot& /*snap*/,
        bool /*pin_in_radix*/ = false) {
        return core::Status::Error(core::ErrorCode::UnsupportedFormat, "import_prefix_kv not implemented");
    }
    [[nodiscard]] virtual core::Status pin_vram_prefix(std::span<const int32_t> /*tokens*/) {
        return core::Status::Ok();
    }
    [[nodiscard]] virtual core::Status unpin_vram_prefix(std::span<const int32_t> /*tokens*/) {
        return core::Status::Ok();
    }

    // Optional post-completion hook called after client [DONE] flush (and before free_seq) so
    // hybrid recurrent runners can promote block-aligned decoded checkpoints into prefix cache
    // without adding latency to client completion or caching failed/cancelled sequences.
    // `max_valid_tokens` (when > 0) caps the promoted prefix length to exclude speculative
    // overshoot tokens past max_tokens / EOS / stop sequences.
    virtual void promote_decoded_prefix(uint32_t /*seq_id*/, uint32_t /*max_valid_tokens*/ = 0u) noexcept {}

    virtual void release_dense_staging_leases() noexcept {}

    // Builds per-rank TP shard descriptors for LoRA adapter upload (populated after load()).
    // Returns an empty plan on CPU/mock runners or unloaded runners.
    [[nodiscard]] virtual LoraTpShardPlan build_lora_tp_shard_plan() const {
        return LoraTpShardPlan{};
    }

    [[nodiscard]] virtual const ModelSpec& spec() const noexcept = 0;
    [[nodiscard]] virtual RunnerTelemetry  telemetry() const noexcept = 0;
    [[nodiscard]] virtual uint32_t         world_size() const noexcept { return 1u; }
    // The most tokens one forward pass takes, which load() may raise above max_prefill_chunk (0 = as configured).
    [[nodiscard]] virtual uint32_t         max_batch_tokens() const noexcept { return 0u; }
};

// ---------------------------------------------------------------------------
// ModelRegistry — Maps GGUF general.architecture to Runner Factories (ADR-0008)
// ---------------------------------------------------------------------------
class ModelRegistry {
public:
    using RunnerFactory = std::function<std::unique_ptr<IModelRunner>()>;

    ModelRegistry() = default;

    static ModelRegistry& global();

    [[nodiscard]] core::Status register_architecture(
        std::string architecture,
        RunnerFactory factory);

    [[nodiscard]] bool has_architecture(std::string_view architecture) const noexcept;

    [[nodiscard]] core::Result<std::unique_ptr<IModelRunner>> create_for_architecture(
        std::string_view architecture) const;

    [[nodiscard]] core::Result<std::unique_ptr<IModelRunner>> create_for_gguf(
        const std::filesystem::path& model_path,
        const core::IFileSystem* fs = nullptr) const;

    [[nodiscard]] std::vector<std::string> supported_architectures() const;

private:
    std::unordered_map<std::string, RunnerFactory> factories_;
};

// Factory for the Muse-Glimmer runner (auto-registered in ModelRegistry::global()).
[[nodiscard]] std::unique_ptr<IModelRunner> make_muse_glimmer_runner();

// Factory for the generic standard dense runner ("llama", "qwen2", "qwen3", "mistral").
[[nodiscard]] std::unique_ptr<IModelRunner> make_standard_dense_runner();

// Factory for the Nemotron-H / Cascade-3 hybrid Mamba-2 + NoPE GQA + ReLU² MoE runner ("nemotron_h_moe").
[[nodiscard]] std::unique_ptr<IModelRunner> make_nemotron_h_moe_runner();

} // namespace valinor::engine
