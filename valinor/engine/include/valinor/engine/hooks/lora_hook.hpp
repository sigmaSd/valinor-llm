#pragma once

#include "valinor/core/gguf.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace valinor::engine::hooks {

// ---------------------------------------------------------------------------
// Clean-Room Per-Request LoRA Adapter Loader, Registry & ILoRAHook (ADR-0009, M2 WP 2.3)
//   - Zero mid-loop hipMalloc / hipFree (static RAII HipDeviceBuffer weights & scratch)
//   - Zero overhead when inactive (empty active list => immediate Status::Ok() no-op)
//   - Linear multi-adapter composition + TP output-row slicing + HIP Graph parity
// ---------------------------------------------------------------------------

inline constexpr uint32_t kMaxLoraRank   = 256u;
inline constexpr float    kMaxLoraScale  = 100.0f;

struct ParsedLoraTensorName {
    uint32_t       layer_idx = 0u;
    ProjectionKind proj      = ProjectionKind::AttnQ;
    bool           is_b      = false; // false => .lora_a, true => .lora_b
};

// Pure Zone 1 GGUF LoRA tensor name parser:
// Supports blk.<L>.{attn_q,attn_k,attn_v,attn_gate,attn_output,ffn_gate,ffn_up,ffn_down,
//                   ssm_in,ssm_out,ffn_up_shexp,ffn_down_shexp}.weight.lora_{a,b},
// output.weight.lora_{a,b} (LmHead), and token_embd.weight.lora_{a,b} (TokenEmbd).
[[nodiscard]] std::optional<ParsedLoraTensorName> parse_lora_tensor_name(std::string_view name) noexcept;

struct LoraCliSpec {
    std::string           id;
    std::filesystem::path path;
    float                 scale = 1.0f;
};

// Pure Zone 1 CLI parser for `--lora <[id=]path[:scale]>` (Windows drive-letter safe!).
// When `<id=>` is omitted, derives canonical adapter id from the filename stem.
[[nodiscard]] core::Result<LoraCliSpec> parse_lora_cli_spec(std::string_view raw);

struct LoraDefaultCliSpec {
    std::string id;
    float       scale              = 1.0f;
    bool        has_explicit_scale = false;
    bool        is_all             = false;
};

// Pure Zone 1 CLI parser for `--lora-default <id|id:scale|all>`.
[[nodiscard]] core::Result<LoraDefaultCliSpec> parse_lora_default_cli_spec(std::string_view raw);

struct LoraKey {
    uint32_t       layer_idx = 0u;
    ProjectionKind proj      = ProjectionKind::AttnQ;

    bool operator==(const LoraKey&) const noexcept = default;
};

struct LoraKeyHash {
    size_t operator()(const LoraKey& k) const noexcept {
        return (static_cast<size_t>(k.layer_idx) << 8u) | static_cast<size_t>(k.proj);
    }
};

struct LoraTensorPairHost {
    uint32_t              layer_idx = 0u;
    ProjectionKind        proj      = ProjectionKind::AttnQ;
    uint32_t              in_dim    = 0u; // vocab_size for TokenEmbd
    uint32_t              out_dim   = 0u; // hidden_size for TokenEmbd
    uint32_t              rank      = 0u;
    std::vector<uint16_t> a_f16; // Row-major [rank, in_dim] FP16 (or [vocab_size, rank] for TokenEmbd)
    std::vector<uint16_t> b_f16; // Row-major [out_dim, rank] FP16 (or [hidden_size, rank] for TokenEmbd)
};

struct LoraAdapterSpec {
    std::string           id;
    std::filesystem::path path;
    std::string           name;
    std::string           architecture;
    float                 alpha            = 0.0f; // 0 => defaults to per-tensor rank (alpha/rank = 1.0)
    float                 default_scale    = 1.0f;
    uint32_t              max_rank         = 0u;
    uint64_t              total_fp16_bytes = 0u;
    uint64_t              content_hash     = 0u; // Deterministic SHA-256-derived hash over loaded weights
};

struct LoraAdapterWeights {
    LoraAdapterSpec spec{};
    std::unordered_map<LoraKey, LoraTensorPairHost, LoraKeyHash> pairs;

    [[nodiscard]] const LoraTensorPairHost* find(uint32_t layer_idx, ProjectionKind proj) const noexcept;
    [[nodiscard]] float effective_scale(uint32_t rank, float request_scale) const noexcept;
};

struct ActiveLoraRef {
    std::string adapter_id;
    float       scale             = 1.0f;
    bool        use_default_scale = false;

    bool operator==(const ActiveLoraRef&) const noexcept = default;
};

// Pure Zone 1 validator/resolver for startup `--lora` + `--lora-default` CLI specs (fail-fast before model load).
[[nodiscard]] core::Result<std::vector<ActiveLoraRef>> resolve_default_lora_cli_specs(
    std::span<const LoraCliSpec> lora_specs,
    std::span<const LoraDefaultCliSpec> default_specs);

// Clean-room GGUF LoRA parser (supports F32, F16, BF16 LoRA tensors -> aligned FP16 host weights).
[[nodiscard]] core::Result<LoraAdapterWeights> load_lora_adapter_host(
    const std::filesystem::path& path,
    std::string adapter_id = {},
    float default_scale = 1.0f,
    const core::IFileSystem* fs = nullptr);

// Fast Zone-1 GGUF header/tensor-table scan (zero bulk tensor data reads) computing exact
// per-rank GPU FP16 weight slab bytes (256 B aligned per tensor) matching LoraHook::init_gpu_ranks().
[[nodiscard]] core::Result<uint64_t> estimate_lora_gguf_vram_bytes(
    const std::filesystem::path& path,
    const core::IFileSystem* fs = nullptr);

// Computes total per-rank GPU VRAM bytes across a list of LoRA GGUF paths:
// sums estimate_lora_gguf_vram_bytes() for each adapter plus per-rank activation scratch
// max(max_batch, 32) * kMaxLoraRank * sizeof(float) when at least 1 adapter is present.
[[nodiscard]] core::Result<uint64_t> estimate_lora_list_vram_bytes(
    std::span<const std::filesystem::path> paths,
    uint32_t max_batch = 2048u,
    const core::IFileSystem* fs = nullptr);

// Clean-room synthetic LoRA GGUF writer for fast deterministic Layer 1/2/3 tests.
struct SyntheticLoraPairSpec {
    uint32_t            layer_idx = 0u;
    ProjectionKind      proj      = ProjectionKind::AttnQ;
    uint32_t            in_dim    = 0u;
    uint32_t            out_dim   = 0u;
    uint32_t            rank      = 0u;
    core::GgufQuantType qtype     = core::GgufQuantType::F16; // F32, F16, or BF16
    std::vector<float>  a_f32; // Optional explicit [rank, in_dim]; auto-generated from seed if empty
    std::vector<float>  b_f32; // Optional explicit [out_dim, rank]; auto-generated from seed if empty
};

struct SyntheticLoraSpec {
    std::string                        name         = "Synthetic-LoRA";
    std::string                        architecture = "muse-glimmer";
    float                              alpha        = 16.0f;
    uint64_t                           seed         = 0x56414C4F5241ULL;
    std::vector<SyntheticLoraPairSpec> pairs;
};

[[nodiscard]] core::Status write_synthetic_lora_gguf(
    const std::filesystem::path& path,
    const SyntheticLoraSpec& spec,
    const core::IFileSystem* fs = nullptr);

// Validates a single LoRA adapter's `general.architecture` against the loaded model architecture (M8).
// Empty adapter or model architecture is allowed for legacy/minimal adapters; explicit mismatches
// emit an actionable `log_diag_error` (arch_mismatch) and return `ErrorCode::InvalidArgument`.
[[nodiscard]] core::Status validate_lora_adapter_arch(
    const LoraAdapterSpec& spec,
    std::string_view model_arch);

// Returns true for projections that require an explicit TP shard plan when world_size > 1:
// row-parallel projections (AttnO, FfnDown, SsmOut, MoeDown) and gathered col-parallel (SsmIn).
[[nodiscard]] bool projection_requires_tp_shard_plan(ProjectionKind proj) noexcept;

struct LoraTensorPairShardHost {
    uint32_t              layer_idx             = 0u;
    ProjectionKind        proj                  = ProjectionKind::AttnQ;
    uint32_t              in_dim                = 0u; // Local A column count
    uint32_t              out_dim               = 0u; // Local B row count
    uint32_t              rank                  = 0u;
    uint32_t              expected_out_row_base = 0u; // Global row base for contiguous B slice (0 if unsharded/gathered)
    bool                  b_is_presliced        = false;
    bool                  b_is_gathered         = false;
    std::vector<uint16_t> a_f16; // Local [rank, in_dim] FP16 (or [vocab_size, rank] for TokenEmbd)
    std::vector<uint16_t> b_f16; // Local [out_dim, rank] FP16
};

// Pure Zone 1 host weight slicer/gatherer used by BOTH GPU rank upload and CPU TP equivalence tests.
[[nodiscard]] core::Result<LoraTensorPairShardHost> slice_lora_pair_for_rank(
    const LoraTensorPairHost& pair,
    const LoraRankShardPlan* rank_plan,
    uint32_t world_size);

// Pure Zone 1 apply_delta dimension & row-offset validator/translator shared by CPU and GPU paths.
// Returns the translated local B row offset to index into `b_f16_dev`.
[[nodiscard]] core::Result<uint32_t> resolve_lora_apply_b_row_offset(
    uint32_t pair_in_dim,
    uint32_t pair_out_dim,
    uint32_t expected_out_row_base,
    bool b_is_gathered,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t out_row_offset,
    std::string_view adapter_id,
    uint32_t layer_idx,
    ProjectionKind proj);

// ---------------------------------------------------------------------------
// LoraRegistry — Named Host Adapter Store & Request Validator (Zone 1)
// ---------------------------------------------------------------------------
class LoraRegistry {
public:
    LoraRegistry() = default;

    [[nodiscard]] core::Status register_adapter(LoraAdapterWeights adapter);
    [[nodiscard]] core::Status load_from_gguf(
        const std::filesystem::path& path,
        std::string adapter_id = {},
        float default_scale = 1.0f,
        const core::IFileSystem* fs = nullptr,
        std::string_view expected_model_arch = {});
    bool unregister_adapter(std::string_view adapter_id) noexcept;
    void clear() noexcept;

    [[nodiscard]] bool                      has_adapter(std::string_view adapter_id) const noexcept;
    [[nodiscard]] const LoraAdapterWeights* find(std::string_view adapter_id) const noexcept;
    [[nodiscard]] std::vector<std::string>  list_ids() const;
    [[nodiscard]] uint32_t                  max_rank() const noexcept;
    [[nodiscard]] size_t                    size() const noexcept { return adapters_.size(); }
    [[nodiscard]] bool                      empty() const noexcept { return adapters_.empty(); }

    // Validates every registered adapter's general.architecture against `model_arch` (M8).
    [[nodiscard]] core::Status validate_against_model_arch(std::string_view model_arch) const;

    // Validates that every ActiveLoraRef references a registered adapter with finite scale in [0, kMaxLoraScale].
    [[nodiscard]] core::Status validate_active_adapters(std::span<const ActiveLoraRef> active) const;

    // Canonical deterministic 64-bit fingerprint over active (adapter_id, content_hash, scale).
    // CRITICAL INVARIANT: empty active list or all-zero scales ALWAYS returns 0ull (base-model parity).
    [[nodiscard]] uint64_t compute_lora_fingerprint(std::span<const ActiveLoraRef> active) const noexcept;

private:
    std::unordered_map<std::string, LoraAdapterWeights> adapters_;
};

// Resolves `--lora-default` specs against a populated LoraRegistry (fails fast on unknown adapter IDs).
[[nodiscard]] core::Result<std::vector<ActiveLoraRef>> resolve_default_lora_specs(
    const LoraRegistry& registry,
    std::span<const LoraDefaultCliSpec> default_specs);

// Exact FP64-accumulated CPU reference for linear multi-adapter LoRA composition + TP row slicing.
// Accumulates into `output_f32` (if non-empty) and/or `output_f16` (if non-empty).
[[nodiscard]] core::Status lora_reference_cpu(
    const LoraRegistry& registry,
    std::span<const ActiveLoraRef> active,
    uint32_t layer_idx,
    ProjectionKind proj,
    std::span<const uint16_t> input_f16,
    std::span<float> output_f32,
    std::span<uint16_t> output_f16,
    uint32_t T,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t out_row_offset = 0u);

// Exact FP64-accumulated CPU reference for linear multi-adapter TokenEmbd LoRA composition.
// Accumulates delta into `residual_f32` ([T, hidden_size], FP32); out-of-range token IDs are skipped safely.
[[nodiscard]] core::Status lora_embedding_reference_cpu(
    const LoraRegistry& registry,
    std::span<const ActiveLoraRef> active,
    std::span<const int32_t> token_ids,
    std::span<float> residual_f32,
    uint32_t hidden_size,
    uint32_t vocab_size);

// Exact FP64-accumulated CPU reference executing the sharded TP rank path
// (slice_lora_pair_for_rank + resolve_lora_apply_b_row_offset + local A/B matmul).
[[nodiscard]] core::Status lora_sharded_reference_cpu(
    const LoraRegistry& registry,
    std::span<const ActiveLoraRef> active,
    const LoraRankShardPlan* rank_plan,
    uint32_t world_size,
    uint32_t layer_idx,
    ProjectionKind proj,
    std::span<const uint16_t> input_f16,
    std::span<float> output_f32,
    std::span<uint16_t> output_f16,
    uint32_t T,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t out_row_offset = 0u);

// ---------------------------------------------------------------------------
// LoraAdapterGpu — Per-Rank Static RAII GPU Resident Weights
// ---------------------------------------------------------------------------
struct LoraTensorPairGpu {
    uint32_t    in_dim                = 0u;
    uint32_t    out_dim               = 0u;
    uint32_t    rank                  = 0u;
    const void* a_f16_dev             = nullptr; // [rank, in_dim] FP16
    const void* b_f16_dev             = nullptr; // [out_dim, rank] FP16
    uint32_t    expected_out_row_base = 0u;      // Global row base represented by b_f16_dev[0]
    bool        b_is_presliced        = false;
    bool        b_is_gathered         = false;
};

struct LoraAdapterGpu {
    LoraAdapterSpec spec{};
    int             device_id = -1;
    runtime::HipDeviceBuffer weight_slab; // Single 256B-aligned slab holding all A/B FP16 matrices
    std::unordered_map<LoraKey, LoraTensorPairGpu, LoraKeyHash> pairs;

    [[nodiscard]] const LoraTensorPairGpu* find(uint32_t layer_idx, ProjectionKind proj) const noexcept;
};

// ---------------------------------------------------------------------------
// LoraHook — Concrete ILoRAHook Implementation (Per-Request Active Adapters)
// ---------------------------------------------------------------------------
class LoraHook final : public ILoRAHook {
public:
    LoraHook() = default;
    ~LoraHook() override = default;

    LoraHook(const LoraHook&) = delete;
    LoraHook& operator=(const LoraHook&) = delete;
    LoraHook(LoraHook&&) noexcept = default;
    LoraHook& operator=(LoraHook&&) noexcept = default;

    [[nodiscard]] LoraRegistry&       registry() noexcept { return registry_; }
    [[nodiscard]] const LoraRegistry& registry() const noexcept { return registry_; }

    // Allocates per-rank static intermediate scratch [max_T, max_rank] FP32 (plus static FP16
    // FfnUp scratch only when any registered adapter targets FfnGate/FfnUp) and uploads all
    // currently registered adapters to each TP rank's GPU (ONCE at load time; 0 mid-loop hipMalloc!).
    // When `rank_device_ids.size() > 1`, `shard_plan` supplies per-rank A-column and B-row
    // slice/gather descriptors from `runner->build_lora_tp_shard_plan()`.
    [[nodiscard]] core::Status init_gpu_ranks(
        std::span<const int> rank_device_ids,
        uint32_t max_T,
        uint32_t max_rank_override = 0u,
        const LoraTpShardPlan* shard_plan = nullptr);

    // Uploads a newly registered adapter onto already-initialized GPU ranks (outside HotLoopGuard).
    [[nodiscard]] core::Status upload_adapter_to_gpu(std::string_view adapter_id);

    // Validates and binds the active adapter list for the current request/batch.
    // Empty span disables LoRA with zero per-projection overhead.
    [[nodiscard]] core::Status set_active_adapters(std::span<const ActiveLoraRef> active);
    void                       clear_active_adapters() noexcept;

    [[nodiscard]] core::Status validate_active_adapters(std::span<const ActiveLoraRef> active) const {
        return registry_.validate_active_adapters(active);
    }

    [[nodiscard]] core::Status validate_against_model_arch(std::string_view model_arch) const override {
        return registry_.validate_against_model_arch(model_arch);
    }

    [[nodiscard]] bool has_active_pair(uint32_t layer_idx, ProjectionKind proj) const noexcept override;

    [[nodiscard]] void* ffn_up_scratch_f16(
        uint32_t rank,
        uint32_t T,
        uint32_t ffn_local_size) const noexcept override;

    [[nodiscard]] std::span<const ActiveLoraRef> active_adapters() const noexcept { return active_refs_; }
    [[nodiscard]] bool                           has_active_adapters() const noexcept { return !active_refs_.empty(); }
    [[nodiscard]] bool                           gpu_initialized() const noexcept { return !rank_states_.empty(); }
    [[nodiscard]] uint32_t                       max_T() const noexcept { return max_T_; }
    [[nodiscard]] uint32_t                       max_rank() const noexcept { return max_rank_; }

    // ILoRAHook override: accumulates delta directly into output_buf ([T, out_dim], FP32 or FP16).
    [[nodiscard]] core::Status apply_delta(
        const runtime::HipStream& stream,
        uint32_t rank,
        uint32_t layer_idx,
        ProjectionKind proj,
        const void* input_f16,
        void* output_buf,
        bool output_is_f32,
        uint32_t T,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t out_row_offset) override;

    // ILoRAHook override: accumulates token_embd LoRA delta into residual_f32_dev ([T, hidden_size], FP32).
    [[nodiscard]] core::Status apply_embedding_delta(
        const runtime::HipStream& stream,
        const int32_t* token_ids_dev,
        uint32_t T,
        float* residual_f32_dev,
        uint32_t hidden_size,
        uint32_t vocab_size) override;

    // ILoRAHook override: accumulates token_embd LoRA delta on host into residual_f32 ([T, hidden_size], FP32).
    [[nodiscard]] core::Status apply_embedding_delta_host(
        std::span<const int32_t> token_ids,
        std::span<float> residual_f32,
        uint32_t hidden_size,
        uint32_t vocab_size) override;

private:
    struct RankGpuState {
        int                      device_id = -1;
        runtime::HipDeviceBuffer scratch_f32;        // Static [max_T, max_rank] FP32
        runtime::HipDeviceBuffer ffn_up_scratch_f16; // Optional static [max_T, max_ffn_local] FP16 for FfnGate/FfnUp LoRA
        uint32_t                 ffn_up_scratch_max_out = 0u;
        std::unordered_map<std::string, LoraAdapterGpu> adapters;
    };

    struct ResolvedActiveEntry {
        std::string adapter_id;
        float       scale = 1.0f;
    };

    [[nodiscard]] core::Status upload_adapter_to_rank(
        RankGpuState& rs,
        const LoraAdapterWeights& host,
        const LoraRankShardPlan* rank_plan,
        uint32_t world_size);

    LoraRegistry                     registry_{};
    std::optional<LoraTpShardPlan>   shard_plan_;
    std::vector<RankGpuState>        rank_states_;
    std::vector<ActiveLoraRef>       active_refs_;
    std::vector<ResolvedActiveEntry> resolved_active_;
    uint32_t                         max_T_    = 0u;
    uint32_t                         max_rank_ = 0u;
};

// ---------------------------------------------------------------------------
// Direct GPU Kernel Launchers (Wave32, Zero-Spill, Zero-Atomic, Graph-Safe)
// ---------------------------------------------------------------------------
struct LoraProjAParams {
    const void* input_f16 = nullptr; // [T, in_dim] FP16
    const void* a_f16     = nullptr; // [rank, in_dim] FP16
    float*      mid_f32   = nullptr; // [T, rank] FP32
    uint32_t    T         = 0u;
    uint32_t    in_dim    = 0u;
    uint32_t    rank      = 0u;
};

struct LoraProjBAddParams {
    const float* mid_f32        = nullptr; // [T, rank] FP32
    const void*  b_f16          = nullptr; // [full_out_dim, rank] FP16
    void*        output_buf     = nullptr; // [T, out_dim] FP32 or FP16
    bool         output_is_f32  = true;
    uint32_t     T              = 0u;
    uint32_t     rank           = 0u;
    uint32_t     out_dim        = 0u;
    uint32_t     out_row_offset = 0u;
    float        eff_scale      = 1.0f;
};

struct LoraEmbedAddParams {
    const int32_t* token_ids    = nullptr; // [T] int32 device token IDs
    const void*    a_f16        = nullptr; // [vocab_size, rank] FP16
    const void*    b_f16        = nullptr; // [hidden_size, rank] FP16
    float*         residual_f32 = nullptr; // [T, hidden_size] FP32
    uint32_t       T            = 0u;
    uint32_t       rank         = 0u;
    uint32_t       hidden_size  = 0u;
    uint32_t       vocab_size   = 0u;
    float          eff_scale    = 1.0f;
};

namespace detail {
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP
[[nodiscard]] core::Status hip_launch_lora_proj_a(
    const runtime::HipStream& stream,
    const LoraProjAParams& params);

[[nodiscard]] core::Status hip_launch_lora_proj_b_add(
    const runtime::HipStream& stream,
    const LoraProjBAddParams& params);

[[nodiscard]] core::Status hip_launch_lora_embed_add_f32(
    const runtime::HipStream& stream,
    const LoraEmbedAddParams& params);
#endif
} // namespace detail

} // namespace valinor::engine::hooks
