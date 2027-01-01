#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace valinor::core {

// Public GGUF v2/v3 metadata value types (0..12).
enum class GgufValueType : uint32_t {
    Uint8   = 0,
    Int8    = 1,
    Uint16  = 2,
    Int16   = 3,
    Uint32  = 4,
    Int32   = 5,
    Float32 = 6,
    Bool    = 7,
    String  = 8,
    Array   = 9,
    Uint64  = 10,
    Int64   = 11,
    Float64 = 12,
};

// Public GGUF tensor data / quantization wire IDs.
// Active Tier-A matrix + non-weight metadata types + explicitly dropped legacy formats (ADR-0008).
enum class GgufQuantType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,  // Internal activation format (not a weight quant)
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15, // Internal activation format
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28, // Dropped legacy
    IQ1_M   = 29,
    BF16    = 30,
    TQ1_0   = 34, // Dropped legacy
    TQ2_0   = 35, // Dropped legacy
    MXFP4   = 39,
    NVFP4   = 40,
    Q1_0    = 41, // Dropped legacy
    Q2_0    = 42,
    IQ3_K   = 43,
    IQ3_KS  = 44,
    IQ4_K   = 45,
    IQ5_K   = 46,
    IQ6_K   = 47,
    IQ4_KS  = 48, // Valinor canonical IQ4_KS wire ID
    FP8     = 49, // E4M3FN
    IQ2_M   = 50, // Tier-A recipe / extended wire ID
    IQ3_XS  = 51, // Tier-A recipe / extended wire ID
    Unknown = 0xFFFFFFFFu,
};

static_assert(static_cast<uint32_t>(GgufQuantType::IQ3_K) == 43,
              "IQ3_K must carry canonical GGUF wire ID 43");
static_assert(static_cast<uint32_t>(GgufQuantType::IQ4_KS) == 48,
              "IQ4_KS must carry canonical GGUF wire ID 48");

enum class QuantSupportClass : uint8_t {
    ActiveTierA         = 0,
    NonWeightFloatOrInt = 1,
    DroppedLegacy       = 2,
    Unknown             = 3,
};

struct QuantTypeInfo {
    GgufQuantType     type            = GgufQuantType::Unknown;
    std::string_view  name            = "UNKNOWN";
    uint32_t          block_size      = 0;
    uint32_t          block_bytes     = 0;
    uint32_t          row_extra_bytes = 0;
    QuantSupportClass support         = QuantSupportClass::Unknown;
};

[[nodiscard]] QuantTypeInfo get_quant_type_info(GgufQuantType type) noexcept;
[[nodiscard]] QuantTypeInfo get_quant_type_info_raw(uint32_t raw_id) noexcept;
[[nodiscard]] GgufQuantType parse_quant_type_name(std::string_view name) noexcept;
[[nodiscard]] bool is_active_tier_a_quant(GgufQuantType type) noexcept;
[[nodiscard]] bool is_dropped_legacy_quant(GgufQuantType type) noexcept;

// Canonical list of all 33 active Tier-A quantization types (ADR-0008).
inline constexpr std::array<GgufQuantType, 33> kActiveTierAQuants = {
    GgufQuantType::Q4_K,    GgufQuantType::Q2_K,    GgufQuantType::Q3_K,
    GgufQuantType::Q5_K,    GgufQuantType::Q6_K,    GgufQuantType::Q2_0,
    GgufQuantType::Q4_0,    GgufQuantType::Q4_1,    GgufQuantType::Q5_0,
    GgufQuantType::Q5_1,    GgufQuantType::Q8_0,    GgufQuantType::MXFP4,
    GgufQuantType::NVFP4,   GgufQuantType::FP8,     GgufQuantType::BF16,
    GgufQuantType::F16,     GgufQuantType::IQ1_S,   GgufQuantType::IQ1_M,
    GgufQuantType::IQ2_XXS, GgufQuantType::IQ2_XS,  GgufQuantType::IQ2_S,
    GgufQuantType::IQ2_M,   GgufQuantType::IQ3_XXS, GgufQuantType::IQ3_XS,
    GgufQuantType::IQ3_S,   GgufQuantType::IQ3_K,   GgufQuantType::IQ3_KS,
    GgufQuantType::IQ4_NL,  GgufQuantType::IQ4_XS,  GgufQuantType::IQ4_K,
    GgufQuantType::IQ4_KS,  GgufQuantType::IQ5_K,   GgufQuantType::IQ6_K,
};

// Explicitly dropped legacy formats (ADR-0008).
inline constexpr std::array<GgufQuantType, 4> kDroppedLegacyQuants = {
    GgufQuantType::Q1_0, GgufQuantType::TQ1_0, GgufQuantType::TQ2_0, GgufQuantType::F64,
};

struct GgufValue;

struct GgufArray {
    GgufValueType          element_type  = GgufValueType::Uint8;
    uint64_t               element_count = 0;
    bool                   skipped       = false; // True when large array body was validated/skipped in summary mode
    std::vector<GgufValue> elements;
};

struct GgufValue {
    using Storage = std::variant<
        uint8_t,
        int8_t,
        uint16_t,
        int16_t,
        uint32_t,
        int32_t,
        float,
        bool,
        std::string,
        GgufArray,
        uint64_t,
        int64_t,
        double
    >;

    GgufValueType type = GgufValueType::Uint8;
    Storage       data = uint8_t{0};

    [[nodiscard]] std::optional<uint64_t> as_uint() const noexcept;
    [[nodiscard]] std::optional<int64_t> as_int() const noexcept;
    [[nodiscard]] std::optional<double> as_double() const noexcept;
    [[nodiscard]] std::optional<bool> as_bool() const noexcept;
    [[nodiscard]] std::optional<std::string_view> as_string() const noexcept;
    [[nodiscard]] const GgufArray* as_array() const noexcept;
};

struct GgufTensorInfo {
    std::string               name;
    uint32_t                  n_dims      = 0;
    std::array<uint64_t, 4>   dims        = {1, 1, 1, 1};
    uint32_t                  raw_type    = 0;
    GgufQuantType             quant_type  = GgufQuantType::Unknown;
    uint64_t                  offset      = 0; // Offset relative to shard's data_offset
    uint64_t                  file_offset = 0; // Absolute byte offset inside shard file
    uint64_t                  byte_size   = 0;
    uint32_t                  shard_index = 0;
};

struct GgufFile {
    std::filesystem::path                             path;
    uint32_t                                          version      = 0;
    uint32_t                                          alignment    = 32;
    uint64_t                                          file_size    = 0;
    int64_t                                           mtime_ns     = 0;
    uint64_t                                          data_offset  = 0;
    uint64_t                                          header_hash  = 0; // FNV-1a over header, tensor table, file_size & sampled weight bytes
    std::unordered_map<std::string, GgufValue>        kv;
    std::vector<GgufTensorInfo>                       tensors;
    std::unordered_map<std::string, size_t>           tensor_index;

    [[nodiscard]] const GgufValue* find_kv(std::string_view key) const noexcept;
    [[nodiscard]] const GgufTensorInfo* find_tensor(std::string_view name) const noexcept;
};

struct GgufShardedModel {
    std::vector<GgufFile>                   shards;
    std::vector<GgufTensorInfo>             tensors;
    std::unordered_map<std::string, size_t> tensor_index;

    [[nodiscard]] const GgufValue* find_kv(std::string_view key) const noexcept;
    [[nodiscard]] const GgufTensorInfo* find_tensor(std::string_view name) const noexcept;
};

enum class DraftKind : uint8_t {
    None    = 0,
    DFlash2 = 1,
    DSpine  = 2,
    DSpine2 = 3,
    DFly2   = 4,
    Mtp     = 5,
    Other   = 6,
};

[[nodiscard]] std::string_view draft_kind_name(DraftKind kind) noexcept;

struct GgufLoopMetadata {
    bool        present          = false;
    uint32_t    start            = 0;
    uint32_t    end              = 0;
    uint32_t    count            = 1;
    uint32_t    max_count        = 1;
    std::string kv_mode;         // Canonicalized: "shared" or "per_iter" (empty if unset)
    bool        has_input_mixing = false;
    float       input_mixing     = 0.0f;
    uint32_t    conditioning_dim = 0;
    float       halt_threshold   = 0.0f;
};

struct GgufModelSummary {
    std::string                        architecture;
    std::string                        model_name;
    std::string                        general_type;
    uint32_t                           file_type             = 0;
    uint32_t                           gguf_version          = 0;
    uint32_t                           shard_count           = 1;
    std::vector<std::filesystem::path> shard_paths;

    // Core model dimensions
    uint32_t block_count         = 0;
    uint32_t embedding_length    = 0;
    uint32_t feed_forward_length = 0;
    uint32_t head_count          = 0;
    uint32_t head_count_kv       = 0;
    uint32_t key_length          = 0;
    uint32_t value_length        = 0;
    uint32_t context_length      = 0;
    uint32_t vocab_size          = 0;
    uint32_t expert_count        = 0;
    uint32_t expert_used_count   = 0;

    // Hybrid / MoE / Recurrent (Mamba-2 / SSM) metadata
    uint32_t n_attn_layers                    = 0;
    uint32_t n_moe_layers                     = 0;
    uint32_t n_mamba_layers                   = 0;
    uint32_t expert_feed_forward_length       = 0;
    uint32_t expert_shared_feed_forward_length = 0;
    bool     expert_weights_norm              = false;
    double   expert_weights_scale             = 1.0;
    uint32_t ssm_conv_kernel                  = 0;
    uint32_t ssm_state_size                   = 0;
    uint32_t ssm_group_count                  = 0;
    uint32_t ssm_inner_size                   = 0;
    uint32_t ssm_time_step_rank               = 0;

    // Attention / RoPE / Softcap metadata
    uint32_t sliding_window         = 0;
    double   rope_freq_base         = 0.0;
    uint32_t rope_dimension_count   = 0;
    double   logit_scale            = 0.0;
    double   final_logit_softcap    = 0.0;
    double   attn_logit_softcap     = 0.0;
    double   rms_norm_eps           = 0.0;

    // Day-1 + Full Native Looping Models/Adapters metadata (ADR-0009, WP 1B.5)
    GgufLoopMetadata loop{};
    bool             has_loop_metadata  = false;
    uint32_t         loop_start         = 0;
    uint32_t         loop_end           = 0;
    uint32_t         loop_default_count = 1;
    std::string      loop_kv_mode;

    // Drafter metadata
    DraftKind             draft_kind = DraftKind::None;
    std::string           dflash_kind;
    bool                  dflash_causal = false;
    std::vector<uint32_t> dflash_target_layers;
    bool                  dfly_has_confidence_head = false;

    // Quantization histogram & validation
    std::map<GgufQuantType, uint64_t> quant_tensor_counts;
    std::map<GgufQuantType, uint64_t> quant_byte_counts;
    std::vector<GgufQuantType>        dropped_legacy_quants;
    bool                              has_unknown_quant = false;
    GgufQuantType                     dominant_weight_quant = GgufQuantType::Unknown;

    // Byte accounting & fingerprinting
    uint64_t total_tensor_bytes = 0;
    uint64_t dense_bytes        = 0;
    uint64_t moe_expert_bytes   = 0;
    uint64_t ple_bytes          = 0;
    uint64_t q4k_dense_bytes    = 0;
    uint64_t embed_bytes             = 0;
    uint64_t ffn_dense_bytes         = 0;
    uint64_t selector_codebook_bytes = 0;
    uint64_t dflash_fc_bytes         = 0;

    uint64_t primary_file_size  = 0;
    int64_t  primary_mtime_ns   = 0;
    uint64_t header_hash        = 0; // Combined content-sensitive hash across all shard header_hash values

    [[nodiscard]] bool is_moe() const noexcept { return expert_count > 0 || moe_expert_bytes > 0; }
    [[nodiscard]] bool has_dropped_legacy_quants() const noexcept { return !dropped_legacy_quants.empty(); }
};

struct GgufReadOptions {
    bool     skip_large_arrays        = false;
    uint64_t large_array_threshold    = 1024;
    bool     validate_tensor_bounds   = true;
};

[[nodiscard]] Result<uint64_t> compute_tensor_byte_size(
    GgufQuantType type, std::span<const uint64_t> dims);

[[nodiscard]] Result<GgufFile> read_gguf_file(
    const std::filesystem::path& path,
    const GgufReadOptions& options = {},
    const IFileSystem* fs = nullptr);

[[nodiscard]] Result<GgufShardedModel> read_gguf_sharded(
    const std::filesystem::path& path,
    const GgufReadOptions& options = {},
    const IFileSystem* fs = nullptr);

[[nodiscard]] GgufModelSummary summarize_gguf_model(const GgufShardedModel& model);

[[nodiscard]] Result<GgufModelSummary> read_gguf_summary(
    const std::filesystem::path& path,
    const IFileSystem* fs = nullptr);

} // namespace valinor::core
