#pragma once

#include "valinor/core/result.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/loop_adapter.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace valinor::test_e2e {

struct ToyMuseConfig {
    uint32_t          n_layers               = 4u;
    uint32_t          hidden_size            = 256u;
    uint32_t          ffn_size               = 512u;
    uint32_t          n_head_q               = 4u;
    uint32_t          n_head_kv              = 2u;
    uint32_t          head_dim               = 64u;
    uint32_t          vocab_size             = 512u;
    uint32_t          context_length         = 2048u;
    uint32_t          swa_window             = 32u;
    std::vector<bool> sliding_window_pattern = {true, true, true, false};
    float             rms_eps                = 1e-5f;
    float             rope_freq_base         = 500000.0f;
    float             rope_freq_base_swa     = 500000.0f;
    float             logit_scale            = 0.5f;
    float             final_logit_softcap    = 20.0f;
    bool              mixed_quants           = false; // false => homogeneous Q4_K; true => Q4_K/Q5_K/Q6_K/Q8_0/BF16/F16 mix
    uint64_t          seed                   = 0x20261227ULL;
    std::optional<engine::LoopConfig> loop_metadata;
};

struct CpuReferenceOutput {
    std::vector<float>   all_logits_f32; // [T, vocab_size]
    std::vector<float>   last_logits_f32; // [vocab_size]
    std::vector<int32_t> argmax_per_pos;  // [T]
};

struct ToyDFlash2Config {
    uint32_t              n_layers         = 2u;
    uint32_t              hidden_size      = 256u;
    uint32_t              ffn_size         = 512u;
    uint32_t              n_head_q         = 4u;
    uint32_t              n_head_kv        = 2u;
    uint32_t              head_dim         = 64u;
    uint32_t              vocab_size       = 512u;
    uint32_t              sliding_window   = 256u;
    uint32_t              block_size       = 16u;
    uint32_t              conv_kernel_size = 2u;
    uint32_t              conv_group_size  = 16u;
    uint32_t              selector_rank    = 32u;
    uint32_t              selector_top_k   = 8u;
    std::vector<uint32_t> target_layers    = {0u, 2u};
    uint32_t              mask_token_id    = 511u;
    float                 rms_eps          = 1e-5f;
    float                 rope_freq_base   = 500000.0f;
    bool                  use_f16_codebooks  = false; // false => BF16 (matching real Muse DFlash2), true => F16
    bool                  use_q4_0_codebooks = false; // true => Q4_0 selector codebooks (matching quantized Cascade-3 DFlash2)
    bool                  causal             = false; // true => causal DFlash2 / DSpine (Cascade-3)
    uint64_t              seed               = 0xDF1A542ULL;
};

struct ToyCascade3Config {
    uint32_t hidden_size      = 256u;
    uint32_t vocab_size       = 512u;
    uint32_t context_length   = 2048u;
    uint32_t ssm_n_heads      = 4u;
    uint32_t ssm_head_dim     = 64u;
    uint32_t ssm_n_groups     = 2u;
    uint32_t ssm_d_state      = 16u;
    uint32_t ssm_d_conv       = 4u;
    uint32_t moe_n_experts    = 8u;
    uint32_t moe_top_k        = 2u;
    uint32_t moe_expert_ffn   = 128u;
    uint32_t moe_shared_ffn   = 256u;
    float    moe_weight_scale = 2.5f;
    uint32_t attn_n_head_q    = 4u;
    uint32_t attn_n_head_kv   = 2u;
    uint32_t attn_head_dim    = 64u;
    float    rms_eps          = 1e-5f;
    bool     mixed_quants     = false;
    bool     use_4d_dims      = true;
    uint64_t seed             = 0xCA5CADE3ULL;
};

struct ToyStandardDenseConfig {
    std::string architecture     = "llama"; // "llama" | "qwen2" | "qwen3" | "mistral"
    uint32_t    n_layers         = 2u;
    uint32_t    hidden_size      = 256u;
    uint32_t    ffn_size         = 512u;
    uint32_t    n_head_q         = 4u;
    uint32_t    n_head_kv        = 2u;
    uint32_t    head_dim         = 64u;
    uint32_t    vocab_size       = 512u;
    uint32_t    context_length   = 1024u;
    float       rms_eps          = 1e-5f;
    float       rope_freq_base   = 500000.0f;
    bool        tied_embeddings  = false;
    bool        with_rope_freqs  = false;
    bool        with_qkv_bias    = false;
    bool        with_qk_norm     = false;
    uint64_t    seed             = 0x57DA2D1B6ULL;
};

struct ToyMuseMmprojConfig {
    uint32_t n_layers           = 2u;
    uint32_t hidden_size        = 256u;
    uint32_t ffn_size           = 512u;
    uint32_t n_heads            = 4u;
    uint32_t patch_size         = 14u;
    uint32_t image_size         = 56u;
    uint32_t spatial_merge_size = 2u;
    uint32_t pos_emb_side       = 2u;
    uint32_t mm0_out            = 256u;
    uint32_t mm1_out            = 256u;
    uint32_t projection_dim     = 256u;
    float    layer_norm_eps     = 1e-5f;
    uint64_t seed               = 0x71510A1B6ULL;
};

// Clean-room GGUF v3 binary writer emitting a ~1–2 MiB valid muse-glimmer model file.
[[nodiscard]] core::Status write_toy_muse_gguf(
    const std::filesystem::path& path,
    const ToyMuseConfig& cfg = {});

// Clean-room GGUF v3 binary writer emitting a valid standard dense model (llama/qwen2/qwen3/mistral).
[[nodiscard]] core::Status write_toy_standard_dense_gguf(
    const std::filesystem::path& path,
    const ToyStandardDenseConfig& cfg = {});

// Clean-room GGUF v3 binary writer emitting a valid Muse-1.5 vision projector (mmproj).
[[nodiscard]] core::Status write_toy_muse_mmproj_gguf(
    const std::filesystem::path& path,
    const ToyMuseMmprojConfig& cfg = {});

// Clean-room GGUF v3 binary writer emitting a ~512 KiB valid DFlash2 drafter matching ToyMuseConfig.
[[nodiscard]] core::Status write_toy_dflash2_gguf(
    const std::filesystem::path& path,
    const ToyDFlash2Config& cfg = {});

// Returns the exact vocabulary token strings embedded in write_toy_muse_gguf (printable ASCII on IDs 2..96).
[[nodiscard]] std::vector<std::string> toy_muse_vocab(uint32_t vocab_size = 512u);

// Pure C++20 FP64-accumulated CPU reference forward pass reading exact quantized weights
// directly from the GGUF file (verifying end-to-end GPU output against ground truth).
// Optional (kv_k_dtype, kv_v_dtype) simulates exact split-scale KV cache quantization round-trip.
// Optional fp16_wmma_input_rounding rounds GEMM operands and FP16 intermediate buffers to IEEE
// binary16, matching the unified T=1..16 Wave32 FP16-input WMMA GPU contract.
[[nodiscard]] core::Result<CpuReferenceOutput> muse_glimmer_cpu_reference_forward(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> tokens,
    const std::optional<engine::LoopConfig>& loop_override = std::nullopt,
    engine::kernels::KvDtype kv_k_dtype = engine::kernels::KvDtype::Unknown,
    engine::kernels::KvDtype kv_v_dtype = engine::kernels::KvDtype::Unknown,
    const engine::LoopAdapter* loop_adapter = nullptr,
    bool fp16_wmma_input_rounding = false);

// Autoregressive greedy decode using the exact FP64 CPU reference (with optional FP16-WMMA rounding).
[[nodiscard]] core::Result<std::vector<int32_t>> muse_glimmer_cpu_reference_greedy(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> prompt_tokens,
    uint32_t n_generate,
    std::vector<float>* out_first_step_logits = nullptr,
    const std::optional<engine::LoopConfig>& loop_override = std::nullopt,
    engine::kernels::KvDtype kv_k_dtype = engine::kernels::KvDtype::Unknown,
    engine::kernels::KvDtype kv_v_dtype = engine::kernels::KvDtype::Unknown,
    const engine::LoopAdapter* loop_adapter = nullptr,
    bool fp16_wmma_input_rounding = false);

// Clean-room GGUF v3 binary writer emitting a ~1 MiB 3-layer toy nemotron_h_moe (Mamba2 + MoE + NoPE Attn).
[[nodiscard]] core::Status write_toy_cascade3_gguf(
    const std::filesystem::path& path,
    const ToyCascade3Config& cfg = {});

// Pure C++20 FP64-accumulated CPU reference forward & greedy decode for nemotron_h_moe.
[[nodiscard]] core::Result<CpuReferenceOutput> nemotron_h_moe_cpu_reference_forward(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> tokens);

[[nodiscard]] core::Result<std::vector<int32_t>> nemotron_h_moe_cpu_reference_greedy(
    const std::filesystem::path& gguf_path,
    std::span<const int32_t> prompt_tokens,
    uint32_t n_generate,
    std::vector<float>* out_first_step_logits = nullptr);

} // namespace valinor::test_e2e
