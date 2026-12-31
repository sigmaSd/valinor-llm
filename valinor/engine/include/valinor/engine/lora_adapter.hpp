#pragma once

#include "valinor/core/gguf.hpp"
#include "valinor/core/result.hpp"
#include "valinor/engine/hooks.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace valinor::engine {

// The target model's sizes a LoRA is checked against before anything reaches the card.
struct LoraModelDims {
    uint32_t n_layers    = 0u;
    uint32_t hidden_size = 0u;
    uint32_t attn_out_in = 0u; // attn_output's input: n_head_q * head_dim
    uint32_t ffn_size    = 0u;
    uint32_t vocab_size  = 0u;
};

// ---------------------------------------------------------------------------
// LoraAdapter — a llama.cpp LoRA GGUF (general.type=adapter, adapter.type=lora) applied at run time.
//   Applies: blk.N.attn_output, blk.N.ffn_down, token_embd. Any other tensor in the file is refused at load,
//   never skipped. Single card only. The model's weights stay as they are.
// ---------------------------------------------------------------------------
class LoraAdapter final : public ILoRAHook {
public:
    static constexpr uint32_t kMaxRank = 64u;

    [[nodiscard]] static core::Result<std::unique_ptr<LoraAdapter>> load(
        const std::filesystem::path& path,
        float user_scale,
        const LoraModelDims& dims,
        int device_id,
        const core::IFileSystem& io);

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

    [[nodiscard]] core::Status apply_embedding_delta(
        const runtime::HipStream& stream,
        const int32_t* token_ids_dev,
        float* out_f32,
        uint32_t T,
        uint32_t hidden_size) override;

    // Of the matrices and the scale: a saved conversation of another LoRA must never be reused.
    [[nodiscard]] uint64_t content_hash() const noexcept { return content_hash_; }
    [[nodiscard]] size_t   n_sites() const noexcept { return n_sites_; }
    [[nodiscard]] size_t   device_bytes() const noexcept { return slab_.size_bytes(); }

private:
    struct Site {
        const float* a       = nullptr; // [rank, in_dim]; the word table's: [vocab, rank]
        const float* b       = nullptr; // [out_dim, rank]
        uint32_t     in_dim  = 0u;
        uint32_t     out_dim = 0u;
        uint32_t     rank    = 0u;
        float        scale   = 0.0f;
        [[nodiscard]] bool valid() const noexcept { return a != nullptr && b != nullptr; }
    };

    runtime::HipDeviceBuffer slab_{};
    std::vector<Site>        attn_out_;
    std::vector<Site>        ffn_down_;
    Site                     token_embd_{};
    uint64_t                 content_hash_ = 0u;
    size_t                   n_sites_      = 0u;
};

} // namespace valinor::engine
