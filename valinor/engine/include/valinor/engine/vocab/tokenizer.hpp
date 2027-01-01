#pragma once

#include "valinor/core/gguf.hpp"
#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace valinor::engine::vocab {

// ---------------------------------------------------------------------------
// Clean-Room DFA UTF-8 BPE Tokenizer & Streaming Detokenizer (ADR-0002, ADR-0007)
//   - Zero regex engine dependencies (linear-time hand-written DFA UTF-8 pre-tokenizer)
//   - Exact public GPT-2 bytes-to-unicode bijection table
//   - O(N log N) linked-list + priority-queue BPE merge engine (fast on 202k/440k vocabs)
//   - Special-token prefix trie splitter (parse_special=true vs false)
//   - SentencePiece/Unigram Viterbi fallback hook for model == "llama"
//   - UTF-8-aware StreamingDetokenizer (never splits multi-byte codepoints across SSE frames)
// ---------------------------------------------------------------------------

enum class TokenizerModel : uint8_t {
    ByteBpe       = 0, // "gpt2" (Muse inkling2, Llama3/4, Qwen2, etc.)
    SentencePiece = 1, // "llama" / "spm" / "unigram"
    Unknown       = 2,
};

enum class PreTokenizerKind : uint8_t {
    Inkling2    = 0, // Muse-Glimmer-1.5 (uses o200k_base pre-tokenization rules)
    Llama3      = 1, // llama3 / llama-bpe / smaug-bpe
    Qwen2       = 2, // qwen2 / deepseek-r1-qwen
    DefaultGpt2 = 3, // default / gpt2
    O200k       = 4, // llama4 / gpt-4o / o200k / o200k_base / inkling2
    Tekken      = 5, // Mistral Tekken V7 / Nemotron-H Cascade-3 (single-digit \p{N}, no contraction suffix)
};

enum class TokenType : int32_t {
    Undefined   = 0,
    Normal      = 1,
    Unknown     = 2,
    Control     = 3,
    UserDefined = 4,
    Unused      = 5,
    Byte        = 6,
};

struct TokenizerSpec {
    TokenizerModel           model          = TokenizerModel::ByteBpe;
    PreTokenizerKind         pre_tokenizer  = PreTokenizerKind::DefaultGpt2;
    std::string              model_name;
    std::string              pre_name;
    std::vector<std::string> tokens;
    std::vector<int32_t>     token_types; // Optional; defaults to Normal (1)
    std::vector<float>       scores;      // Optional (used by SentencePiece/Unigram)
    std::vector<std::string> merges;      // Optional ("left right" BPE merge ranks)
    std::string              chat_template;
    int32_t                  bos_token_id     = -1;
    int32_t                  eos_token_id     = -1;
    int32_t                  eot_token_id     = -1;
    int32_t                  eom_token_id     = -1;
    int32_t                  padding_token_id = -1;
    int32_t                  mask_token_id    = -1;
    int32_t                  unk_token_id     = -1;
    bool                     add_bos_token    = false;
    bool                     add_eos_token    = false;
};

struct EncodeOptions {
    bool add_bos       = true;  // Prepends BOS (when bos_token_id >= 0 and not already present)
    bool add_eos       = false; // Appends EOS (when eos_token_id >= 0)
    bool parse_special = true;  // Splits Control/UserDefined special tokens before BPE
};

// Public UTF-8 & GPT-2 byte-unicode helpers (Zone 1 testable)
struct Utf8DecodeResult {
    uint32_t codepoint = 0u;
    size_t   length    = 0u;
    bool     valid     = false;
};

[[nodiscard]] Utf8DecodeResult decode_utf8_at(std::string_view text, size_t pos) noexcept;
[[nodiscard]] std::string gpt2_bytes_to_unicode(std::string_view raw_bytes);
[[nodiscard]] std::string gpt2_unicode_to_bytes(std::string_view encoded_utf8);
[[nodiscard]] std::vector<std::string_view> pretokenize_dfa(
    std::string_view text,
    PreTokenizerKind kind);

class Tokenizer {
public:
    Tokenizer() = default;

    [[nodiscard]] static core::Result<Tokenizer> from_spec(TokenizerSpec spec);
    [[nodiscard]] static core::Result<Tokenizer> from_gguf_file(const core::GgufFile& gguf);
    [[nodiscard]] static core::Result<Tokenizer> from_gguf_sharded(const core::GgufShardedModel& gguf);
    [[nodiscard]] static core::Result<Tokenizer> load_from_gguf_path(
        const std::filesystem::path& path,
        const core::IFileSystem* fs = nullptr);

    [[nodiscard]] core::Result<std::vector<int32_t>> encode(
        std::string_view text,
        const EncodeOptions& opts = {}) const;

    // Convenience overload using model's add_bos_token default for prompt encoding.
    [[nodiscard]] core::Result<std::vector<int32_t>> encode_prompt(
        std::string_view text,
        bool parse_special = true) const;

    [[nodiscard]] std::string decode(
        std::span<const int32_t> tokens,
        bool skip_special = false) const;

    [[nodiscard]] std::string decode_token_bytes(
        int32_t token_id,
        bool skip_special = false) const;

    [[nodiscard]] bool     valid() const noexcept { return !tokens_.empty(); }
    [[nodiscard]] uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(tokens_.size()); }
    [[nodiscard]] TokenizerModel   model_type() const noexcept { return model_; }
    [[nodiscard]] PreTokenizerKind pre_tokenizer() const noexcept { return pre_tokenizer_; }
    [[nodiscard]] bool             uses_gpt2_byte_encoding() const noexcept { return uses_gpt2_byte_encoding_; }

    [[nodiscard]] const std::vector<std::string>& raw_vocab() const noexcept { return tokens_; }
    [[nodiscard]] std::string_view token_text(int32_t token_id) const noexcept;
    [[nodiscard]] TokenType        token_type(int32_t token_id) const noexcept;
    [[nodiscard]] int32_t          find_token_id(std::string_view token_str) const noexcept;

    [[nodiscard]] int32_t bos_token_id() const noexcept { return bos_token_id_; }
    [[nodiscard]] int32_t eos_token_id() const noexcept { return eos_token_id_; }
    [[nodiscard]] int32_t eot_token_id() const noexcept { return eot_token_id_; }
    [[nodiscard]] int32_t eom_token_id() const noexcept { return eom_token_id_; }
    [[nodiscard]] int32_t padding_token_id() const noexcept { return padding_token_id_; }
    [[nodiscard]] int32_t mask_token_id() const noexcept { return mask_token_id_; }
    [[nodiscard]] int32_t unk_token_id() const noexcept { return unk_token_id_; }
    [[nodiscard]] bool    default_add_bos() const noexcept { return add_bos_token_; }
    [[nodiscard]] bool    default_add_eos() const noexcept { return add_eos_token_; }
    [[nodiscard]] const std::string& chat_template() const noexcept { return chat_template_; }

    // Turn-ending EOG check: returns true for EOS, EOT, <|end_of_text|>, <|eot|>, etc.
    // By default stop_on_eom=false so <|eom|> flows through to the ATEM output parser!
    [[nodiscard]] bool is_eog(int32_t token_id, bool stop_on_eom = false) const noexcept;
    [[nodiscard]] bool is_special(int32_t token_id) const noexcept;
    [[nodiscard]] std::vector<int32_t> eog_token_ids(bool include_eom = false) const;

private:
    struct MergeEntry {
        uint32_t rank      = 0u;
        int32_t  merged_id = -1;
    };

    struct TrieNode {
        std::vector<std::pair<uint8_t, uint32_t>> edges;
        int32_t token_id = -1;
    };

    void build_special_trie();
    void encode_bpe_piece(std::string_view piece, std::vector<int32_t>& out) const;
    void encode_spm_segment(std::string_view segment, std::vector<int32_t>& out) const;

    TokenizerModel                              model_                   = TokenizerModel::ByteBpe;
    PreTokenizerKind                            pre_tokenizer_           = PreTokenizerKind::DefaultGpt2;
    bool                                        uses_gpt2_byte_encoding_ = true;
    std::vector<std::string>                    tokens_;
    std::vector<TokenType>                      token_types_;
    std::vector<float>                          scores_;
    std::unordered_map<std::string, int32_t>    token_to_id_;
    std::unordered_map<uint64_t, MergeEntry>    merge_ranks_;
    std::array<int32_t, 256>                    byte_fallback_ids_{};
    std::array<int32_t, 256>                    gpt2_byte_tid_{};
    std::array<uint8_t, 256>                    special_first_byte_{};
    std::vector<TrieNode>                       special_trie_;
    bool                                        has_user_defined_tokens_ = false;
    std::unordered_set<int32_t>                 eog_ids_;
    std::string                                 chat_template_;

    int32_t                                     bos_token_id_     = -1;
    int32_t                                     eos_token_id_     = -1;
    int32_t                                     eot_token_id_     = -1;
    int32_t                                     eom_token_id_     = -1;
    int32_t                                     padding_token_id_ = -1;
    int32_t                                     mask_token_id_    = -1;
    int32_t                                     unk_token_id_     = -1;
    bool                                        add_bos_token_    = false;
    bool                                        add_eos_token_    = false;
};

// ---------------------------------------------------------------------------
// UTF-8-Aware Streaming Detokenizer (ADR-0007)
//   Buffers incomplete trailing multi-byte UTF-8 sequences across token boundaries
//   so SSE frames NEVER emit truncated characters, emitting U+FFFD on invalid bytes
//   or trailing truncated sequences at flush().
// ---------------------------------------------------------------------------
class StreamingDetokenizer {
public:
    explicit StreamingDetokenizer(const Tokenizer* tokenizer = nullptr) noexcept
        : tokenizer_(tokenizer) {}

    void reset() noexcept { pending_.clear(); }

    [[nodiscard]] std::string push_token(int32_t token_id, bool skip_special = false);
    [[nodiscard]] std::string push_bytes(std::string_view raw_bytes);
    [[nodiscard]] std::string flush();

    [[nodiscard]] bool has_pending_bytes() const noexcept { return !pending_.empty(); }

private:
    const Tokenizer* tokenizer_ = nullptr;
    std::string      pending_;
};

} // namespace valinor::engine::vocab
